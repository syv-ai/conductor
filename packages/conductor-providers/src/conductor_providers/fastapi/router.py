"""``run_router``: the HTTP routes over a ``Worker``.

Each route reads its request, calls one method of the worker and answers with what it gave back. ``POST /runs`` and
``/again`` call two: they store the run, then resume it. The worker does
the real work: it keeps runs in the store, resumes them, and takes over the runs of a worker that died.
"""

import asyncio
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
)
from fastapi import APIRouter, Body, Depends, Header, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from fastapi.sse import EventSourceResponse, ServerSentEvent

from conductor_providers.fastapi.bodies import Cancel, Decline, Resume, StartRun, declared
from conductor_providers.fastapi.problems import STATUS, no_such_run, run_not_resumable
from conductor_providers.fastapi.state import RunView
from conductor_providers.fastapi.store import M
from conductor_providers.fastapi.worker import Worker, X
from conductor_providers.fastapi.writes import cancel_reason

#: A refusal's body: FastAPI's own ``HTTPValidationError``, the shape of a 422, which a conductor ``Problem`` fits, so
#: a client reads every refusal one way.
_REFUSED: dict[str, Any] = {
    "content": {
        "application/json": {"schema": {"$ref": "#/components/schemas/HTTPValidationError"}}
    }
}


def _refusals(*kinds: ProblemKind) -> dict[int | str, dict[str, Any]]:
    """The ``responses`` a route declares for the worker's own codes it can refuse with, each at the status
    ``STATUS`` gives it: ``_refusals(no_such_run, run_not_resumable)`` declares a 404 and a 409.

    The 422 for what conductor or FastAPI refuses is declared where a route's input is: FastAPI declares it for every
    parameter it reads, and ``_body`` for a body read as text.

    Args:
        kinds: The worker's own kinds of problem the route can refuse with.
    """
    return {STATUS[kind.code]: _REFUSED for kind in kinds}


def _body(schema: dict[str, Any], *, required: bool = True) -> dict[str, Any]:
    """The ``openapi_extra`` of a route that reads its body as text: a JSON body of ``schema``, required unless
    ``required`` is false, and the 422 a body conductor refuses is answered with, which FastAPI doesn't declare for a
    body it doesn't read."""
    return {
        "requestBody": {"required": required, "content": {"application/json": {"schema": schema}}},
        # FastAPI's own words for the 422 it declares for a parameter, so every 422 reads alike
        "responses": {"422": {"description": "Validation Error", **_REFUSED}},
    }


class RefusalRoute(APIRoute):
    """A FastAPI route class that answers conductor's ``InvalidCallError`` with its problems, and FastAPI's 422
    without the value it refused.

    An ``InvalidCallError`` raised by the route or by one of its dependencies is answered with its problems as the
    ``detail``. The first problem's code picks the status: 404 for ``no_such_run``, 409 for ``run_not_resumable``,
    and 422 for every other code. A request FastAPI refuses, such as a header that isn't a number, is FastAPI's own
    422, each error without the ``input`` pydantic keeps the refused value in: a refusal never quotes what the
    request sent (``python -m conductor.about errors``).

    ``run_router``'s routes use it. Give it to a router of your own, ``APIRouter(route_class=RefusalRoute)``, and a
    route that calls the ``Worker`` or conductor needs no ``try`` of its own.
    """

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def handled(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError as refused:
                errors = [
                    {key: value for key, value in error.items() if key != "input"}
                    for error in refused.errors()
                ]
                raise RequestValidationError(errors) from None
            except InvalidCallError as refused:
                status = STATUS.get(refused.problems[0].type, 422)
                detail = [problem.model_dump(mode="json") for problem in refused.problems]
                raise HTTPException(status, detail) from None

        return handled


def run_router(
    worker: Worker[M, X],
    *,
    metadata: Callable[..., M],
    run_filter: Callable[..., Callable[[M], bool]],
    start: bool = True,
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
        start: Whether the routes start the runs they make running. ``False`` stores every one held: ``POST /runs``,
            ``again``, ``answers`` and ``resume`` pass it on, so no route starts a run, and you admit each with
            ``worker.admit`` under limits of your own (provisional).

    Returns:
        The router, whose lifespan runs the worker.
    """
    router = APIRouter(
        lifespan=lambda _: worker.serving(),
        generate_unique_id_function=attrgetter("name"),
        route_class=RefusalRoute,
    )
    start_body = _body(declared(StartRun))

    async def followed(
        run_id: str,
        allows: Annotated[Callable[[M], bool], Depends(run_filter)],
        last_event_id: Annotated[int, Header()] = -1,
    ) -> AsyncIterator[tuple[int, str]]:
        """The run's events, checked before the stream starts, so a run the request may not see is a 404."""
        return await worker.events(run_id, last_event_id, allows=allows)

    # a plain def, so FastAPI calls it on a thread, and nodes_for may read a database
    @router.get("/nodes")
    def list_nodes(requester: Annotated[M, Depends(metadata)]) -> RegistryDescription:
        """The nodes this request may use, as an editor's palette reads them."""
        return worker.nodes_for(requester).describe()

    @router.post("/compile", openapi_extra=_body(declared(GraphRecord)))
    async def compile_graph(
        request: Request, requester: Annotated[M, Depends(metadata)]
    ) -> GraphDescription:
        """Compile the graph record and describe the result: each node's inputs and outputs, how often it is called,
        and every problem. Nothing is run or stored."""
        body = await request.body()
        return await asyncio.to_thread(
            lambda: Graph.compile(body, worker.nodes_for(requester)).describe()
        )

    @router.post(
        "/runs", status_code=202, openapi_extra=start_body, responses=_refusals(no_such_run)
    )
    async def start_run(
        request: Request,
        requester: Annotated[M, Depends(metadata)],
        allows: Annotated[Callable[[M], bool], Depends(run_filter)],
    ) -> RunView:
        """Start a run of any graph. This is an author's route, so guard it with a dependency of your own."""
        sent = StartRun.read(await request.body())
        created = await worker.create(
            sent.graph, sent.inputs, requester, previous=sent.previous, allows=allows, start=start
        )
        return await worker.resume(created.id, allows=allows, start=start)

    @router.post("/estimate", openapi_extra=start_body, responses=_refusals(no_such_run))
    async def estimate_run(
        request: Request,
        requester: Annotated[M, Depends(metadata)],
        allows: Annotated[Callable[[M], bool], Depends(run_filter)],
    ) -> RunProgress:
        """How many calls the run ``POST /runs`` would start will make: the nodes whose ``Policy`` says
        ``costs_nothing`` are called, and nothing is stored. A node's ``total`` is ``null`` where it depends on a
        call that costs something."""
        sent = StartRun.read(await request.body())
        return await worker.estimate(
            sent.graph, sent.inputs, requester, previous=sent.previous, allows=allows
        )

    @router.get("/runs/{run_id}", responses=_refusals(no_such_run))
    async def read_run(
        run_id: str, allows: Annotated[Callable[[M], bool], Depends(run_filter)]
    ) -> RunView:
        """The run as of when it last stopped, or its last checkpoint while it runs: its status, what waits for a
        person, its outputs once complete, the answers that were refused, and why it ended early if it did."""
        return await worker.read(run_id, allows=allows)

    @router.get(
        "/runs/{run_id}/events",
        response_class=EventSourceResponse,
        responses=_refusals(no_such_run),
    )
    async def follow_run(
        events: Annotated[AsyncIterator[tuple[int, str]], Depends(followed)],
    ) -> AsyncIterable[ServerSentEvent]:
        """The run's events, from whichever worker runs it, until it stops running. ``Last-Event-ID`` goes on after
        a reconnect."""
        async for number, body in events:
            yield ServerSentEvent(raw_data=body, id=str(number))

    @router.post("/runs/{run_id}/answers", status_code=202, responses=_refusals(no_such_run))
    async def answer_run(
        run_id: str,
        allows: Annotated[Callable[[M], bool], Depends(run_filter)],
        answers: Annotated[
            dict[str, Any],
            Body(
                description="An answer for each waiting call, by its `id` in the run's `waiting`."
            ),
        ],
    ) -> RunView:
        """Answer what waits by its ids, whatever the run's status: the run goes on with them, and an answer it refuses
        is a 422, such as any answer to a ``cancelled`` or ``declined`` run; while the run is running, the answers are queued until it
        stops, and one it refuses then is in its ``refused``."""
        return await worker.answer(run_id, answers, allows=allows, start=start)

    @router.post("/runs/{run_id}/declines", status_code=202, responses=_refusals(no_such_run))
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
        responses=_refusals(no_such_run, run_not_resumable),
    )
    async def resume_run(
        run_id: str,
        allows: Annotated[Callable[[M], bool], Depends(run_filter)],
        body: Resume = Resume(),
    ) -> RunView:
        """Resume a run that ended early; no node call that finished is made again, and ``{"max_items": ...}`` raises
        the item limit of a run that stopped at it. A running run is left as it is, but one no worker holds yet is
        started. A ``cancelled`` or ``declined`` run has ended for good, and is refused."""
        return await worker.resume(run_id, body.max_items, allows=allows, start=start)

    @router.post("/runs/{run_id}/again", status_code=202, responses=_refusals(no_such_run))
    async def run_again(
        run_id: str,
        allows: Annotated[Callable[[M], bool], Depends(run_filter)],
        inputs: Annotated[
            dict[str, Any],
            Body(
                description="The inputs to change, each by its name; the rest stay as the run had them."
            ),
        ],
        requester: Annotated[M, Depends(metadata)],
    ) -> RunView:
        """A new run with these inputs changed, of this request's own and on its own nodes. A call that gets what it
        got before isn't made again."""
        again = await worker.again(run_id, inputs, requester, allows=allows, start=start)
        return await worker.resume(again.id, allows=allows, start=start)

    @router.post(
        "/runs/{run_id}/cancel",
        openapi_extra=_body(declared(Cancel), required=False),
        responses=_refusals(no_such_run),
    )
    async def cancel_run(
        run_id: str,
        allows: Annotated[Callable[[M], bool], Depends(run_filter)],
        request: Request,
    ) -> RunView:
        """Cancel a running or waiting run, so that it ends ``cancelled`` before its next node call, for good: nothing
        waits in it, and an answer, a decline or a resume is refused. The calls already made are kept, for a new run to
        reuse. A run no worker holds, with nothing queued, ends ``cancelled`` at once: a waiting run, a held one, and a
        running one no worker has taken. A run that answers ``running`` ends ``cancelled``, unless it ends early first,
        even if its calls all finish first. A run that has already ended is answered as it is. ``{"reason": ...}`` says why, which the run's
        ``run_cancelled`` keeps in ``ctx.reason``; while a cancel is pending, the first one's reason is kept. A body
        that gives no ``reason`` cancels with none, whatever else it is, and a ``reason`` that isn't text JSON can
        write is a 422, ``invalid_argument``."""
        reason = cancel_reason(Cancel.reason_of(await request.body()))
        return await worker.cancel(run_id, allows=allows, reason=reason)

    return router
