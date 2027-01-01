"""``run_router``: the HTTP routes over a ``Worker``.

Each route reads its request, calls one method of the worker and answers with what it gave back. The worker does the
real work: it keeps runs in the store, resumes them, and takes over the runs of a worker that died.
"""

from collections.abc import AsyncIterable, AsyncIterator, Callable, Coroutine
from operator import attrgetter
from typing import Annotated, Any

from conductor import (
    Graph,
    GraphDescription,
    GraphRecord,
    InvalidCallError,
    ProblemKind,
    RegistryDescription,
    RunProgress,
    read_json,
)
from conductor.events import Event
from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import JsonValue

from conductor_providers.fastapi.bodies import (
    Again,
    Answers,
    Cancel,
    Decline,
    Refusal,
    Resume,
    StartRun,
)
from conductor_providers.problems import new_item_limit_not_taken, unknown_run
from conductor_providers.state import RunView
from conductor_providers.store import M
from conductor_providers.worker import Worker, X

#: The largest number a follower may give as its last event: what an ``INTEGER`` column holds in every SQL database. A
#: larger one would be an error of the store's, a 500.
_LAST_EVENT = 2**31 - 1

#: The HTTP status a ``RefusalRoute`` answers a refused call with, by the type of the first problem. Every other type,
#: conductor's own among them, is a 422. ``raised_outside_a_node`` refuses no call, so it has none: a run's view has it.
STATUS: dict[str, int] = {
    unknown_run.type: 404,
    new_item_limit_not_taken.type: 409,
}


def _refusals(*kinds: ProblemKind) -> dict[int | str, dict[str, Any]]:
    """The ``responses`` a route declares for the worker's own problems it can refuse with, each at the status
    ``STATUS`` gives it: ``_refusals(unknown_run, new_item_limit_not_taken)`` declares a 404 and a 409.

    Args:
        kinds: The worker's own kinds of problem the route can refuse with.
    """
    return {STATUS[kind.type]: {"model": Refusal} for kind in kinds}


def _part_of(request: Request, loc: tuple[str | int, ...]) -> str:
    """The part of ``request`` that has the argument ``loc`` starts with, as FastAPI names it: ``path``, else ``query``,
    else ``body``."""
    argument = next(iter(loc), None)
    if argument in request.path_params:
        return "path"
    return "query" if argument in request.query_params else "body"


def _refusal(request: Request, refused: InvalidCallError) -> HTTPException:
    """The answer to a call conductor refused: its problems, each at its place in ``request``, at the status of the
    first one's type."""
    detail = [
        problem.model_copy(
            update={"loc": (_part_of(request, problem.loc), *problem.loc)}
        ).model_dump(mode="json")
        for problem in refused.problems
    ]
    return HTTPException(STATUS.get(refused.problems[0].type, 422), detail)


class _Request(Request):
    """A request whose JSON body is read by conductor's ``read_json``, so a key written twice is refused."""

    _read: JsonValue

    async def json(self) -> Any:
        """The body as plain data, read once, as Starlette's own ``json`` reads it.

        Raises:
            HTTPException: It isn't JSON, or writes a key twice. FastAPI answers any other error raised here with a
                400 that doesn't say what is wrong.
        """
        if not hasattr(self, "_read"):
            try:
                self._read = read_json(await self.body())
            except InvalidCallError as refused:
                raise _refusal(self, refused) from None
        return self._read


class _EventStream(EventSourceResponse):
    """The events route's response class: a stream of server-sent events, whose refusals are JSON.

    FastAPI lists what a route refuses with under its response class's media type. The stream itself it always sends
    and lists as ``text/event-stream``.
    """

    media_type = "application/json"


class RefusalRoute(APIRoute):
    """A FastAPI route class that answers conductor's ``InvalidCallError`` with its problems, and FastAPI's 422
    without the value it refused.

    An ``InvalidCallError`` raised by the route or by one of its dependencies is answered with its problems as the
    ``detail``. The first problem's type picks the status: 404 for ``unknown_run``, 409 for
    ``new_item_limit_not_taken``, and 422 for every other type. Each problem's ``loc`` starts with the part of the
    request, as in FastAPI's own errors: ``("body", "inputs", "text")``, or ``("path", "run_id")``. That part is
    where the request has the name of the argument that was refused: in its path, else in its query, else in its body.
    So name each parameter, and each field of the body, as the argument you hand it to: ``run_id`` for the one of
    ``worker.read``, never ``id``. And name no parameter of a prefix you mount the route under as a key of its body.

    A request FastAPI refuses, such as a header that isn't a number, is FastAPI's own 422, each error without the
    ``input`` pydantic keeps the refused value in: a refusal never quotes what the request sent
    (``python -m conductor.about errors``).

    A JSON body is read by conductor's ``read_json``. So a body that writes a key twice, such as a graph record with
    two nodes of one id, is refused as ``repeated_key``, where Python's own reader drops the first. FastAPI reads the
    body before it calls your dependencies, so text that isn't JSON, or a key written twice, is a 422 also where your
    login would answer 401. A route that calls ``await request.json()`` itself has the same reader. What it refuses is
    an ``HTTPException`` with the 422, not a ``JSONDecodeError``, so leave it to FastAPI.

    On the OpenAPI page, each route has a 422 with a list of ``Problem`` as its ``detail``.

    A ``RunError``, as when a route reads the outputs of a run whose node failed, is no refusal: it is a 500, as any
    other error of the server.

    ``run_router``'s routes use it. Give it to a router of your own, ``APIRouter(route_class=RefusalRoute)``, and a
    route that calls the ``Worker`` or conductor needs no ``try`` of its own.
    """

    def __init__(
        self,
        path: str,
        endpoint: Callable[..., Any],
        *,
        responses: dict[int | str, dict[str, Any]] | None = None,
        **options: Any,
    ) -> None:
        declared = dict(responses or {})
        # the description is FastAPI's own for a 422
        declared.setdefault(422, {"model": Refusal, "description": "Validation Error"})
        super().__init__(path, endpoint, responses=declared, **options)

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def handled(request: Request) -> Response:
            try:
                return await handler(_Request(request.scope, request.receive))
            except RequestValidationError as refused:
                errors = [
                    {key: value for key, value in error.items() if key != "input"}
                    for error in refused.errors()
                ]
                raise RequestValidationError(errors) from None
            except InvalidCallError as refused:
                raise _refusal(request, refused) from None

        return handled


def run_router(
    worker: Worker[M, X],
    *,
    metadata: Callable[..., M],
    run_filter: Callable[..., Callable[[M], bool]],
) -> APIRouter:
    """The runs routes over ``worker``; mount them with ``app.include_router(...)``.

    Who may reach the routes that take any graph (``POST /runs``, ``/estimate``, ``/compile``, ``/nodes``) is your
    call, made the usual FastAPI way: ``app.include_router(router, dependencies=[Depends(is_author)])``.

    Args:
        worker: The worker the routes call: where runs are kept, the nodes and context a run gets from its
            metadata, and the settings of its leases.
        metadata: A FastAPI dependency giving the metadata for this request, of the worker's ``metadata_type``.
            A run started by the request keeps it, as it is then, and its nodes and context are built from it on
            every resume. On the routes that store no run (``/nodes``, ``/compile``, ``/estimate``, and ``again``'s
            check of the new run), it picks the nodes this request may use. Let it hold what identifies the
            request, such as a user and a team, and nothing that changes.
        run_filter: A FastAPI dependency giving, for this request, a test of a run's metadata: whether the
            request may read and act on that run. ``lambda metadata: metadata["user"] == user.id`` lets a person
            see only their own runs. A run it turns away is a 404, as one that isn't there.

    Returns:
        The router, whose lifespan runs the worker.
    """
    router = APIRouter(
        lifespan=lambda _: worker.serving(),
        generate_unique_id_function=attrgetter("name"),
        route_class=RefusalRoute,
    )

    async def followed(
        response: Response,
        run_id: str,
        allows: Annotated[Callable[[M], bool], Depends(run_filter)],
        last_event_id: Annotated[int, Header(ge=-1, le=_LAST_EVENT)] = -1,
    ) -> AsyncIterator[tuple[int, str]] | None:
        """The run's events, checked before the stream starts, so a run the request may not see is a 404.

        A browser opens a stream that ended again, until it gets a 204, which a run with no more events to come is.
        """
        events = await worker.events(run_id, last_event_id, allows=allows)
        if events is None:
            response.status_code = 204
        return events

    # a plain def, so FastAPI calls it on a thread, and nodes_for may read a database
    @router.get("/nodes")
    def list_nodes(requester: Annotated[M, Depends(metadata)]) -> RegistryDescription:
        """The nodes this request may use, as an editor's palette reads them."""
        return worker.nodes_for(requester).describe()

    @router.post("/compile")
    def compile_graph(
        record: GraphRecord, requester: Annotated[M, Depends(metadata)]
    ) -> GraphDescription:
        """Compile the graph record and describe the result: each node's inputs and outputs, how often it is called,
        and every problem. Nothing is run or stored."""
        return Graph.compile(record, worker.nodes_for(requester)).describe()

    @router.post("/runs", status_code=202, responses=_refusals(unknown_run))
    async def start_run(
        body: StartRun,
        requester: Annotated[M, Depends(metadata)],
        allows: Annotated[Callable[[M], bool], Depends(run_filter)],
    ) -> RunView:
        """Start a run of any graph. This is an author's route, so guard it with a dependency of your own."""
        return await worker.create(
            body.graph, body.inputs, requester, previous=body.previous, allows=allows
        )

    @router.post("/estimate", responses=_refusals(unknown_run))
    async def estimate_run(
        body: StartRun,
        requester: Annotated[M, Depends(metadata)],
        allows: Annotated[Callable[[M], bool], Depends(run_filter)],
    ) -> RunProgress:
        """How many calls the run ``POST /runs`` would start will make: the nodes whose ``Policy`` says
        ``costs_nothing`` are called, and nothing is stored. A node's ``total`` is ``null`` where it depends on a
        call that costs something."""
        return await worker.estimate(
            body.graph, body.inputs, requester, previous=body.previous, allows=allows
        )

    @router.get("/runs/{run_id}", responses=_refusals(unknown_run))
    async def read_run(
        run_id: str, allows: Annotated[Callable[[M], bool], Depends(run_filter)]
    ) -> RunView:
        """The run as of when it last stopped, or its last checkpoint while it runs: its status, what waits for a
        person, its outputs once complete, the answers that were refused, and why it ended early if it did."""
        return await worker.read(run_id, allows=allows)

    @router.get(
        "/runs/{run_id}/events",
        response_class=_EventStream,
        responses={
            204: {"description": "The run ended for good, and no event is left"},
            **_refusals(unknown_run),
        },
    )
    async def follow_run(
        events: Annotated[AsyncIterator[tuple[int, str]] | None, Depends(followed)],
    ) -> AsyncIterable[Event]:
        """The run's events, from whichever worker runs it, until it stops running. ``Last-Event-ID`` goes on after
        a reconnect, and a 204 ends the reconnecting once the run has ended for good."""
        if events is None:
            return
        async for number, body in events:
            # FastAPI sends a ServerSentEvent as it is, and lists the type above on the OpenAPI page as its data
            yield ServerSentEvent(raw_data=body, id=str(number))  # type: ignore[misc]

    @router.post("/runs/{run_id}/answers", status_code=202, responses=_refusals(unknown_run))
    async def answer_run(
        run_id: str,
        allows: Annotated[Callable[[M], bool], Depends(run_filter)],
        body: Answers,
    ) -> RunView:
        """Answer what waits by its ids, whatever the run's status: the run goes on with them, and an answer it refuses
        is a 422, such as any answer to a ``cancelled`` or ``declined`` run; while the run is running, the answers are queued until it
        stops, and one it refuses then is in its ``refused``."""
        return await worker.answer(run_id, body.answers, allows=allows)

    @router.post("/runs/{run_id}/declines", status_code=202, responses=_refusals(unknown_run))
    async def decline_run(
        run_id: str,
        allows: Annotated[Callable[[M], bool], Depends(run_filter)],
        body: Decline,
    ) -> RunView:
        """Decline to answer what waits under ``waiting_id``: a run that takes it ends ``declined`` with
        ``answer_declined``, for good, and one that refuses it is a 422. While a worker resumes the run, the decline is
        queued until it stops, and a refusal then is in its ``refused``; a decline of a question that waits stops it
        before its next node call, as a cancel does."""
        return await worker.decline(run_id, body.waiting_id, reason=body.reason, allows=allows)

    @router.post(
        "/runs/{run_id}/resume",
        status_code=202,
        responses=_refusals(unknown_run, new_item_limit_not_taken),
    )
    async def resume_run(
        run_id: str,
        allows: Annotated[Callable[[M], bool], Depends(run_filter)],
        body: Resume = Resume(),
    ) -> RunView:
        """Resume a run that ended early; no node call that finished is made again, and ``{"max_items": ...}`` gives a
        run that stopped at its item limit a new one, ``null`` for none. A running run is left as it is, but one no worker holds yet, and
        that isn't held for the host to admit, is started. A run that waits, or that is ``complete``, ``cancelled``
        or ``declined``, which ended it for good, is answered as it is. Only a run that ended early takes a
        ``max_items``, and any other refuses it."""
        return await worker.resume(run_id, body.max_items, allows=allows)

    @router.post("/runs/{run_id}/again", status_code=202, responses=_refusals(unknown_run))
    async def run_again(
        run_id: str,
        allows: Annotated[Callable[[M], bool], Depends(run_filter)],
        body: Again,
        requester: Annotated[M, Depends(metadata)],
    ) -> RunView:
        """A new run with these inputs changed, of this request's own and on its own nodes. A call that gets what it
        got before isn't made again, unless ``forget`` names its node."""
        return await worker.again(run_id, body.inputs, requester, forget=body.forget, allows=allows)

    @router.post("/runs/{run_id}/cancel", status_code=202, responses=_refusals(unknown_run))
    async def cancel_run(
        run_id: str,
        allows: Annotated[Callable[[M], bool], Depends(run_filter)],
        body: Cancel = Cancel(),
    ) -> RunView:
        """Cancel a run that hasn't ended for good, so that it ends ``cancelled`` before its next node call, for good: nothing
        waits in it, and an answer or a decline is refused. The calls already made are kept, for a new run to
        reuse. A run no worker holds, with nothing queued, ends ``cancelled`` at once: a waiting run, one that ended
        early, a held one, and a running one no worker has taken. A run that answers ``running`` ends ``cancelled``, however its last calls go,
        unless it takes a decline sent before the cancel. A run that has already ended for good is answered as it is.
        ``{"reason": ...}`` says why, which the run's ``run_cancelled`` keeps in ``ctx.reason``; while a cancel is
        pending, the first one's reason is kept. The body may be left out."""
        return await worker.cancel(run_id, allows=allows, reason=body.reason)

    return router
