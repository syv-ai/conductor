"""``Worker``: starts, answers, declines, resumes and cancels stored runs, on any number of processes sharing one store.

A worker keeps runs in your store. To go on with a run, it takes the run's lease and starts a ``HeldRun``, which
makes the resume calls in the background and writes a checkpoint every few seconds. Another worker takes over a run
whose lease ran out, from its last checkpoint, and a worker that shuts down hands its runs back. Every write is at the
``rev`` the writer read, so of two workers acting on one run, one goes on and the other reads the run again.

Nothing here knows HTTP: ``run_router`` makes its routes over one worker, and a host with routes of its own calls a
worker the same way.
"""

import asyncio
import time
import uuid
from asyncio import Event as AsyncioEvent
from asyncio import Task
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from threading import Event
from types import MappingProxyType
from typing import Any, Generic

from conductor import Graph, GraphRecord, InvalidCallError, NodeRegistry, Run, RunProgress
from pydantic import TypeAdapter
from pydantic_core import from_json
from typing_extensions import TypeVar

from conductor_providers.fastapi.held_run import HeldRun, ResumeSettings
from conductor_providers.fastapi.log import log, tag_records_with_run_id
from conductor_providers.fastapi.problems import (
    RESUMABLE,
    no_such_run,
    run_not_resumable,
)
from conductor_providers.fastapi.state import RunOutcome, RunState, RunView
from conductor_providers.fastapi.store import GuardedStore, M, RunRow, RunStore

#: The class of the run's context, the registry's ``context_type``.
X = TypeVar("X", default=None)


class Worker(Generic[M, X]):
    """Starts, answers, declines, resumes and cancels the runs kept in one store, on as many processes as share it.

    ``run_router`` is a thin layer of routes over one worker. With routes of your own, you call the worker as the
    routes do: ``create`` a run (or ``estimate`` one first) and ``resume`` it to start it, ``read`` it, ``answer``,
    ``decline``, ``resume`` or ``cancel`` it, follow its ``events``, or store it ``again`` with some inputs changed and
    ``resume`` that. Each method that acts on a run takes its id, reads the run itself, and returns the run as it is
    after the call. When another call writes the run between this call's read and its write, the run is read again,
    and the call goes by what it is then.

    Each method that acts on a run also takes ``allows``, the request's run filter: a test of a run's metadata. The
    row is read once, its metadata goes to ``allows``, and the call acts on the same row. A run the filter turns away
    is refused as ``no_such_run``, as one that isn't there. Pass ``lambda metadata: True`` to let every run through.

    How a run takes answers and declines, while it runs and after, is in the reference:
    ``python -m conductor.about answers-and-declines``.

    ``create``, ``again`` and ``decline`` only write to the store. So do ``answer`` and ``cancel`` with
    ``resume=False``: each writes the answers or the cancel into the run's row and does nothing else, so it fits in a
    database transaction of the host's own. Call ``resume`` once the transaction commits, or leave the run to the
    next sweep of any serving worker, within a third of a lease. ``answer(..., resume=False)`` and then ``resume``
    does what ``answer`` does, and so does ``cancel``. So a transaction that rolls back, or is tried again, never
    resumes a run twice, nor on a reply that was not stored.

    Every run keeps some metadata, of type ``M``: what you want to know about the run, such as who started it. It is
    a ``dict[str, str]`` unless you name a pydantic model with ``metadata_type``. It is written once, when the run
    starts. Each time any worker resumes the run, it builds the run's registry and context from it, so keep in it
    nothing that changes. ``X`` is the class of the run's context, the registry's ``context_type``.

    A worker works only inside ``serving()``, which your server's lifespan enters. While this worker resumes a run, it
    holds a lease on it and saves it every few seconds. When a worker dies, another one takes the run over once the
    lease runs out.
    """

    def __init__(
        self,
        store: RunStore,
        *,
        nodes_for: Callable[[M], NodeRegistry[X]],
        context: Callable[[M, Event], X] | None = None,
        # mypy can't tie a parameter's default to the TypeVar's default, so it asks for this one ignore
        metadata_type: type[M] = dict[str, str],  # type: ignore[assignment]
        max_items: int | None = None,
        lease: float = 30.0,
        checkpoint_every: float = 5.0,
        resume_timeout: float | None = 300.0,
        poll: float = 0.1,
    ) -> None:
        """A worker on ``store``.

        Args:
            store: Where runs and their events are kept.
            nodes_for: The registry a run's graph compiles on, from the run's metadata: ``lambda metadata:
                registry`` for one registry, or one per team. It is called on every call and every resume, so let it
                cache what it builds. It is called on a thread, so it may read a database; several calls can run at
                once, so a cache it keeps must be safe to use from several threads.
            context: The run's context, an instance of the registry's ``context_type``, from the run's metadata and
                a stop event. It is called on a thread on every resume, so it may read a database, and
                ``current_run_id()`` gives it the run's id there. The worker sets the stop event when that resume
                call stops early: the run was cancelled, another worker took it over, or the store failed. A slow
                node reads it and raises; it is not set when the worker shuts down, since the calls going on then
                are kept. Leave it out for a registry with no ``context_type``.
            metadata_type: The type of a run's metadata: a pydantic model of yours, or ``dict[str, str]``.
            max_items: The item limit a run starts with, for any one Series; ``None`` for none. A resume may raise
                it for one run.
            lease: The seconds this worker holds a run between renewals.
            checkpoint_every: The seconds between saves of a running run.
            resume_timeout: The seconds one resume call may take before the run ends ``timed_out``; ``None`` for no
                limit.
            poll: The seconds between a follower's reads of new events.
        """
        tag_records_with_run_id()
        self._metadata = TypeAdapter(metadata_type)
        self._store = GuardedStore(store, self._metadata, worker_id=uuid.uuid4().hex, lease=lease)
        self._settings = ResumeSettings(
            nodes_for=nodes_for,
            context=context,
            checkpoint_every=checkpoint_every,
            resume_timeout=resume_timeout,
            handing_back=AsyncioEvent(),
        )
        self._max_items = max_items
        self._poll = poll
        self._served = False
        # every run this worker holds, by id, with the task that resumes it
        self._held: dict[str, tuple[HeldRun, Task[None]]] = {}

    @property
    def nodes_for(self) -> Callable[[M], NodeRegistry[X]]:
        """The function that gives the registry for a run's metadata.

        It is the ``nodes_for`` the worker was made with. ``/nodes`` describes what it gives, and ``/compile``
        compiles on it. It is read-only: make a new worker to give it another.
        """
        return self._settings.nodes_for

    # -- what a host calls ------------------------------------------------------------------------

    async def read(self, run_id: str, *, allows: Callable[[M], bool]) -> RunView:
        """The run as a reader sees it: its status, what waits in it, its outputs once complete.

        Args:
            run_id: The run's id.
            allows: The request's run filter.

        Returns:
            The run's view, as it was when the run last stopped running.

        Raises:
            InvalidCallError: No run has the id (``no_such_run``).
            StoreFailedError: A method of the host's store raised.
        """
        return self._view(await self._row(run_id, allows))

    async def create(
        self,
        graph: GraphRecord | str | bytes | Mapping[str, object],
        inputs: Mapping[str, object],
        metadata: M,
        *,
        previous: str | None = None,
        allows: Callable[[M], bool],
    ) -> RunView:
        """Store a new run, ready for its first resume call; ``resume`` starts it.

        Nothing else happens, so a host can call it inside a database transaction of its own: a retried
        transaction leaves no run behind and starts none. Call ``resume`` once the run is stored for good, such as
        after the commit. A run nobody resumes is started by the next sweep of any serving worker, within a third of
        a lease, so a forgotten ``resume`` only delays it.

        Args:
            graph: The graph record, as a ``GraphRecord``, as its JSON text or as the plain data a caller sent.
            inputs: Values for the graph's inputs, by name, every one the graph needs.
            metadata: The run's metadata, stored with it; the graph is compiled on its nodes.
            previous: The id of a run of this graph, or of an earlier version of it, that lends its work as
                ``graph.with_inputs(previous=...)`` takes it: a call that receives what a call of the same node
                received there is not made again. It is loaded on ``metadata``'s nodes. The new run starts at this
                worker's ``max_items``, not at a ceiling ``previous`` was resumed with; ``again`` keeps that one.
            allows: The run filter of the request, which ``previous`` must pass: a run it turns away is refused as
                ``no_such_run``. It is required, as on every other method, so a host's own route can't leave the
                access check out by accident; ``lambda metadata: True`` lets every run through.

        Returns:
            The new run, as written: ``running``, since a worker is about to resume it.

        Raises:
            InvalidCallError: The graph can't run on ``metadata``'s nodes, or refuses the inputs, each with
                conductor's problems. Else no run has the id ``previous`` (``no_such_run``, at ``loc`` ``("previous",)``). Or the previous run
                can't be loaded on those nodes, with the problems ``Run.from_json`` gives for its saved run, such as
                ``saved_run_unreadable``. Start without ``previous`` then.
            StoreFailedError: A method of the host's store raised.
        """
        metadata = self._checked(metadata)
        run = await self._ready(graph, inputs, metadata, previous, allows)
        return await self._store_new(run.graph.record.model_dump_json(), metadata, run)

    async def estimate(
        self,
        graph: GraphRecord | str | bytes | Mapping[str, object],
        inputs: Mapping[str, object],
        metadata: M,
        *,
        previous: str | None = None,
        allows: Callable[[M], bool],
    ) -> RunProgress:
        """How many calls the run ``create`` would start will make, from ``run.resume(only_costs_nothing=True)``,
        which calls only the nodes that cost nothing; nothing is stored.

        The call is made as a stored run's is: with the metadata's context and this worker's ``resume_timeout`` and
        ``max_items``. The context is given a stop event that is never set, since nothing cancels an estimate.

        Args:
            graph: The graph record, as a ``GraphRecord``, as its JSON text or as the plain data a caller sent.
            inputs: Values for the graph's inputs, by name.
            metadata: The metadata the run would have, on whose nodes the graph is compiled.
            previous: The id of a run whose work the run would reuse, as ``create`` takes it.
            allows: The run filter ``previous`` must pass, as ``create`` takes it.

        Returns:
            The run's progress after that call.

        Raises:
            InvalidCallError: As ``create`` refuses the same call.
            StoreFailedError: A method of the host's store raised.
        """
        metadata = self._checked(metadata)
        run = await self._ready(graph, inputs, metadata, previous, allows)

        def estimated() -> RunProgress:
            context = self._settings.context_for(metadata, Event())
            return run.resume(
                context=context, timeout=self._settings.resume_timeout, only_costs_nothing=True
            ).progress

        return await asyncio.to_thread(estimated)

    async def again(
        self,
        run_id: str,
        inputs: Mapping[str, object],
        metadata: M,
        *,
        allows: Callable[[M], bool],
    ) -> RunView:
        """Store a run of a run's graph with some inputs changed, as ``run.with_inputs`` makes one; a call that
        receives what it received before isn't made again. ``resume`` starts it, as it starts a run ``create`` stores.

        The new run has the run's graph, the inputs it had except those given, and its ceiling on items, a raised
        one included. To start another graph, such as an edited one, from a run's work, ``create`` with
        ``previous``.

        Args:
            run_id: The id of the run to start from.
            inputs: The inputs to change, by name; the rest stay as the run had them.
            metadata: The new run's metadata, stored with it; the run is loaded on its nodes.
            allows: The request's run filter.

        Returns:
            The new run, as written: ``running``, since a worker is about to resume it.

        Raises:
            InvalidCallError: No run has the id (``no_such_run``), or the graph can't run on ``metadata``'s nodes,
                or refuses the inputs.
            StoreFailedError: A method of the host's store raised.
        """
        metadata = self._checked(metadata)
        row = await self._row(run_id, allows)
        loaded = await self._settings.load(row, metadata)
        again = await asyncio.to_thread(loaded.with_inputs, inputs)
        return await self._store_new(row.stored.graph, metadata, again)

    async def answer(
        self,
        run_id: str,
        answers: Mapping[str, object],
        *,
        allows: Callable[[M], bool],
        resume: bool = True,
    ) -> RunView:
        """Answer what waits in a run, by waiting id.

        A running run queues the answers until its resume call ends. A run that isn't running takes them as
        ``run.with_answers`` does, whatever its status, and is resumed. A ``declined`` run waits on nothing, so it
        refuses every answer as ``not_waiting``. No answers at all change nothing. The queue's rules are in
        ``python -m conductor.about answers-and-declines``.

        Args:
            run_id: The run's id.
            answers: An answer for each waiting call, by its waiting id.
            allows: The request's run filter.
            resume: Whether to resume a run that isn't running here. With ``False``, the answered run is only
                stored, running and held by no worker, for ``resume`` or the next sweep to start, as ``create``
                stores a run.

        Returns:
            The run as written: ``running``.

        Raises:
            InvalidCallError: No run has the id (``no_such_run``), or an answer is refused, and nothing is written.
                An answer is read by the row's graph, running or not, so ``SKIPPED`` on an output that isn't a branch
                is refused (``invalid_answer``, ``skipped_not_a_branch``), and so is every answer when the row's graph
                no longer compiles on its metadata's nodes, with the problems it has.
            RuntimeError: The answers would resume the run, and the worker has never served.
            StoreFailedError: A method of the host's store raised.
        """
        if not answers:
            return await self.read(run_id, allows=allows)
        row = await self._row(run_id, allows)
        return self._view(
            await self._store.change(
                row, lambda row: self._reply(row, answers=answers, resume=resume)
            )
        )

    async def decline(
        self,
        run_id: str,
        waiting_id: str,
        *,
        reason: str | None = None,
        allows: Callable[[M], bool],
    ) -> RunView:
        """Decline to answer a question that waits in a run, so the run ends for good, as ``run.with_decline`` ends it.

        A run that takes the decline is ``declined``, with ``answer_declined``: nothing more is called, and a later
        answer, decline or resume is refused. A running run queues the decline as it queues an answer, and takes it
        when its resume call ends. A run that isn't running takes it here, with no resume call, so this needs no
        serving worker. Either way it only writes to the store, so it fits in a host's transaction as it is. To stop
        a running run's calls at once too, ``cancel`` it as well. The queue's rules are in
        ``python -m conductor.about answers-and-declines``.

        Args:
            run_id: The run's id.
            waiting_id: The id of the waiting call, as the run's ``waiting`` lists it.
            reason: Why the person declined, which the run's cause keeps in ``ctx.reason``.
            allows: The request's run filter.

        Returns:
            The run as written: ``declined`` when it took the decline, else ``running``.

        Raises:
            InvalidCallError: No run has the id (``no_such_run``), ``reason`` can't be written as JSON
                (``invalid_decline_reason``), a run that isn't running refuses the decline (``not_waiting``,
                ``answer_stale``), or it can't be loaded on its metadata's nodes. Nothing is written then. A decline
                to a running run is queued without its graph, so it is refused only for its reason.
            StoreFailedError: A method of the host's store raised.
        """

        async def declined(row: RunRow[M]) -> RunRow[M] | None:
            state = row.state
            if state.is_running:
                reasons = Run.declines_as_json({waiting_id: reason})
                return await self._store.update(row, state=state.with_queued(declines=reasons))
            run = await self._settings.load(row, row.metadata)

            def ended() -> tuple[RunState, str | None, RunOutcome]:
                declined = run.with_decline(waiting_id, reason=reason)
                return state.ended_with(declined, saved=declined.to_json())

            stopped, saved, outcome = await asyncio.to_thread(ended)
            return await self._store.update(row, state=stopped, run=saved, outcome=outcome)

        row = await self._row(run_id, allows)
        return self._view(await self._store.change(row, declined))

    async def resume(
        self,
        run_id: str,
        max_items: int | None = None,
        *,
        allows: Callable[[M], bool],
    ) -> RunView:
        """Start a run ``create`` or ``again`` stored, or resume one that ended early; no node call that finished is
        made again.

        A ``running`` run is taken by this worker and resumed only when no worker holds it: its ``owner`` is ``None``,
        since it was just stored or handed back. Any other ``running`` run is left as it is. That covers a run a sweep
        took after it was stored, so a late resume changes nothing. It covers a run whose worker died too: that run
        still names its owner, and the sweep takes it once its lease runs out. A ``waiting`` or ``complete`` run
        didn't end early, and a ``declined`` one has ended for good, so each is refused. A run this worker resumes
        whose row asks it to stop, as ``cancel(..., resume=False)`` writes, stops before its next node call.

        Args:
            run_id: The run's id.
            max_items: A higher ceiling on the items of any one Series, for a run that stopped at its ceiling. The
                run is stored with it as the run is claimed, so every later resume call has it. A ``running`` run
                hasn't stopped, so it takes no new limit.
            allows: The request's run filter.

        Returns:
            The run as written: ``running``.

        Raises:
            InvalidCallError: No run has the id (``no_such_run``), the run did not end early or was declined
                (``run_not_resumable``), or, with ``max_items``, the run is running (``run_not_resumable``) or the
                stored run can't be loaded to raise its ceiling.
            RuntimeError: The run would be resumed, and the worker has never served.
            StoreFailedError: A method of the host's store raised.
        """

        async def resumed(row: RunRow[M]) -> RunRow[M] | None:
            state = row.state
            if state.is_running and max_items is None:
                if row.stored.owner is None:
                    return await self._start(row, state, resume=True)
                self._stop_if_asked(row)
                return row
            if state.status not in RESUMABLE:
                raise InvalidCallError([run_not_resumable(status=state.status)])
            return await self._reply(row, max_items=max_items, resume=True)

        row = await self._row(run_id, allows)
        return self._view(await self._store.change(row, resumed))

    async def cancel(
        self, run_id: str, *, allows: Callable[[M], bool], resume: bool = True
    ) -> RunView:
        """Ask a running or waiting run to stop before its next node call, so that it ends ``cancelled``.

        A running run is asked to stop: at once when this worker resumes it, at its next checkpoint or lease renewal
        when another does. The cancel is written to the row's state. This worker then stops its own resume call here,
        and another worker reads the cancel when its next checkpoint or renewal finds the row changed. A run that
        completes before its worker hears the cancel still ends ``cancelled``, since the worker reads the row again
        as it writes the run's end. Every call's outcome is kept, so a ``resume`` then makes no call and completes
        it.

        A waiting run is claimed with the cancel already asked, as ``resume`` takes a run, and resumed: its resume
        call ends ``cancelled`` before it calls any node, as ``run.stream(cancel=...)`` ends a waiting run, and its
        questions still wait. Like any resume call it loads the run with its metadata's registry and context, so a
        run that can't be resumed ends ``failed`` instead, as it would on its next answer.

        A run that is complete or already ended early has nothing to cancel, and is left as it is.

        Args:
            run_id: The run's id.
            allows: The request's run filter.
            resume: Whether to act on the cancel here. With ``False``, the cancel is only written: a waiting run is
                stored running and held by no worker, for ``resume`` or the next sweep to start, and a running run
                this worker resumes hears it at its next checkpoint or lease renewal, or at once on ``resume``.

        Returns:
            The run as written: ``running`` when the cancel was asked, else the run as it is.

        Raises:
            InvalidCallError: No run has the id (``no_such_run``).
            RuntimeError: The run is waiting, so the cancel would resume it, and the worker has never served.
            StoreFailedError: A method of the host's store raised.
        """

        async def cancelled(row: RunRow[M]) -> RunRow[M] | None:
            if row.state.status == "waiting":
                return await self._start(row, row.state.running().asked_to_stop(), resume=resume)
            if not row.state.is_running:
                return row
            written = await self._store.update(row, state=row.state.asked_to_stop())
            if written is not None and resume:
                self._stop_if_asked(written)
            return written

        row = await self._row(run_id, allows)
        return self._view(await self._store.change(row, cancelled))

    async def events(
        self, run_id: str, after: int = -1, *, allows: Callable[[M], bool]
    ) -> AsyncIterator[tuple[int, str]]:
        """A run's events as they are stored, from whichever worker resumes it, until the run isn't running.

        The run is read, and checked with ``allows``, when this is awaited, so a run that isn't there is refused
        before any event is given. ``async for number, body in await worker.events(run_id)`` follows it.

        Args:
            run_id: The run's id.
            after: The number of the last event the follower has; ``-1`` for none.
            allows: The request's run filter.

        Returns:
            Each event numbered above ``after``, in order, as ``(number, body)``.

        Raises:
            InvalidCallError: No run has the id, or ``allows`` turns it away (``no_such_run``).
            StoreFailedError: A method of the host's store raised.
        """
        row = await self._row(run_id, allows)
        return self._events_from(row, after)

    async def _events_from(self, row: RunRow[M], after: int) -> AsyncGenerator[tuple[int, str]]:
        """The events of the run in ``row`` above ``after``, until the run isn't running.

        A row stops saying ``running`` in the same write that stores its ``run_end``. So once a read of the row says
        the run stopped, the events stored then are all there will be. The row is read again only when a ``run_end``
        was the last event, or there was no event yet; otherwise events alone are read.
        """
        run_id, ended = row.stored.id, not row.state.is_running
        may_have_ended = True
        while True:
            new = await self._store.events(run_id, after)
            for number, body in new:
                after = number
                yield number, body
            if ended:
                return
            if new:
                may_have_ended = from_json(new[-1][1])["type"] == "run_end"
                continue
            if may_have_ended:
                ended = not (await self._row(run_id)).state.is_running
            if not ended:
                await asyncio.sleep(self._poll)

    async def _sweep(self) -> None:
        """Go on with every run whose lease ran out: its worker died or handed it back, or it was just stored and
        nobody resumed it. A run that can't be taken (its row can't be read, the store fails) is logged and left for
        the next call, and the others are taken."""
        for row in await self._store.expired(time.time()):
            if row.stored.id not in self._held:
                try:
                    await self._start(row, row.state, resume=True)
                except Exception:
                    log.exception(
                        "run %s, whose lease ran out, was not taken over; the next sweep tries again",
                        row.stored.id,
                        extra={"run_id": row.stored.id},
                    )

    @asynccontextmanager
    async def serving(self) -> AsyncGenerator[None]:
        """The time the worker serves: your server's lifespan enters it.

        While it is entered, the worker takes over the runs whose lease ran out, three times a lease. On leaving, it
        hands back every run it is resuming: no more nodes are started, the calls going on are waited for and kept,
        and another worker that serves goes on with the run. A run taken while it leaves is handed back too.

        A worker that has never served raises ``RuntimeError`` from any call that would resume a run here, since it
        would hand no run back and take over none: a ``resume``, an ``answer`` to a run that isn't running, or a
        ``cancel`` of a waiting one. The calls that only write to the store (``create``, ``again``, ``decline``, and
        ``answer`` and ``cancel`` with ``resume=False``) don't raise, and a serving worker's sweep starts the run
        later. One that served and left takes such a call and hands the run back at
        once. A server with ``run_router`` starts serving when FastAPI starts it, and FastAPI's ``TestClient``
        starts it only inside ``with TestClient(app) as client:``.

        Yields:
            Nothing; the worker serves until the context is left.
        """

        async def keep_sweeping() -> None:
            while True:
                try:
                    await self._sweep()
                except Exception:
                    log.exception(
                        "the sweep for runs whose lease ran out failed; the next one tries again"
                    )
                await asyncio.sleep(self._store.lease / 3)

        self._settings.handing_back.clear()
        self._served = True
        sweeping = asyncio.create_task(keep_sweeping())
        try:
            yield
        finally:
            self._settings.handing_back.set()
            sweeping.cancel()
            # a run taken while the others were handed back is handed back too
            while self._held:
                await asyncio.gather(*(task for _, task in self._held.values()))

    # -- taking a run -----------------------------------------------------------------------------

    def _check_served(self) -> None:
        """Refuse to make a run running on a worker that never entered ``serving()``. A worker that served and left
        it takes the run and hands it back at once, for a worker that serves to take over.

        Raises:
            RuntimeError: The worker has never served.
        """
        if not self._served:
            raise RuntimeError(
                "the worker isn't serving, so it would hand no run back when it stops, and take over none whose "
                "worker stopped. Enter `async with worker.serving():` first. run_router does that when FastAPI starts the "
                "server, so with FastAPI's TestClient write `with TestClient(app) as client:`, since a TestClient "
                "without `with` never starts it"
            )

    async def _ready(
        self,
        graph: GraphRecord | str | bytes | Mapping[str, object],
        inputs: Mapping[str, object],
        metadata: M,
        previous: str | None,
        allows: Callable[[M], bool],
    ) -> Run[Any]:
        """The run ``create`` starts and ``estimate`` counts: the graph compiled on the metadata's nodes, with its
        inputs, and the work of ``previous`` lent to it.

        The graph's own problems and the inputs' are refused before the previous run is loaded.

        Raises:
            InvalidCallError: The graph or the inputs are refused, no run has the id ``previous``
                (``no_such_run``), or it can't be loaded on these nodes (conductor's problems, as they are).
        """
        lends = None if previous is None else await self._row(previous, allows, "previous")

        def checked() -> tuple[Graph[Any], Run[Any]]:
            compiled = Graph.compile(graph, self.nodes_for(metadata))
            return compiled, compiled.with_inputs(inputs, max_items=self._max_items)

        compiled, run = await asyncio.to_thread(checked)
        if lends is None:
            return run
        previous_run = await self._settings.load(lends, metadata)
        return await asyncio.to_thread(
            compiled.with_inputs, inputs, max_items=self._max_items, previous=previous_run
        )

    async def _row(
        self, run_id: str, allows: Callable[[M], bool] | None = None, *loc: str
    ) -> RunRow[M]:
        """A run's row, as the store has it, if ``allows`` lets it through.

        Args:
            run_id: The run's id.
            allows: The request's run filter, or ``None`` for the worker's own reads.
            loc: Where the id was given, for the problem: ``"previous"``, or nothing for the route's own run.

        Raises:
            InvalidCallError: No run has the id, or ``allows`` turns its metadata away (``no_such_run``). The two
                read the same, so a request learns nothing about a run it may not see.
        """
        row = await self._store.get(run_id)
        if row is None or (allows is not None and not allows(row.metadata)):
            raise InvalidCallError([no_such_run(*loc)])
        return row

    def _view(self, row: RunRow[M]) -> RunView:
        """The run in ``row`` as a reader sees it, from its state, its outcome and its metadata."""
        state, outcome = row.state, row.outcome
        return RunView(
            id=row.stored.id,
            metadata=from_json(row.stored.metadata),
            status=state.status,
            cause=state.cause,
            waiting=outcome.waiting,
            outputs=outcome.outputs,
            progress=outcome.progress,
            refused=state.refused,
        )

    def _checked(self, metadata: M) -> M:
        """The metadata for a new run, checked once against the worker's ``metadata_type`` before anything is stored.

        It comes from the host's own code, a dependency or a call, never from the client, so a value of another type
        is a bug in that code: pydantic's ``ValidationError`` is raised as it is, a 500, as a ``nodes_for`` that
        raises is.
        """
        return self._metadata.validate_python(metadata)

    async def _store_new(self, graph: str, metadata: M, run: Run[Any]) -> RunView:
        """Store a new run as a run handed back is stored: ``running``, held by no worker, its lease already out.

        The store's ``create`` is all that happens, so a host's transaction around it leaves nothing behind when it
        rolls back. ``resume`` takes the row at once, and the next sweep of any serving worker takes it otherwise.

        Args:
            graph: The run's graph, as JSON.
            metadata: The run's metadata.
            run: The run with its inputs, ready.

        Returns:
            The run, as written.
        """
        state = RunState.new()
        saved, outcome = await asyncio.to_thread(
            lambda: (run.to_json(), RunOutcome.of(run, state.status))
        )
        row = await self._store.create(
            uuid.uuid4().hex, graph, metadata, state=state, run=saved, outcome=outcome
        )
        return self._view(row)

    async def _start(
        self, row: RunRow[M], state: RunState, *, changed: str | None = None, resume: bool
    ) -> RunRow[M] | None:
        """Make a run running, if it is still at the ``rev`` read: taken by this worker and resumed in the background,
        or only stored for any worker to take. Of two calls, one wins.

        Args:
            row: The run's row as read.
            state: The state the row takes; its ``status`` and ``state`` are written from it.
            changed: The run as the call changed it, as JSON (answers given, or its ceiling raised); the row's
                ``run`` then. Left out, the row keeps the run it has.
            resume: Whether this worker takes the run and resumes it. ``False`` stores it held by no worker, its
                lease already out, as ``create`` stores a run, for ``resume`` or the next sweep to take.

        Returns:
            The row as written; ``None`` when another call wrote it first.

        Raises:
            RuntimeError: The run would be resumed, and the worker has never served.
        """
        if resume:
            self._check_served()
        written = await self._store.update(row, holds=resume, state=state, run=changed)
        if resume and written is not None:
            self._resume_in_background(written)
        return written

    def _stop_if_asked(self, row: RunRow[M]) -> None:
        """Stop this worker's resume call of the run in ``row`` before its next node call, if the row asks it to.

        It is how a cancel is heard at once by the worker that holds the run. Another worker hears it at its next
        checkpoint or lease renewal.
        """
        if row.state.cancel_asked and row.stored.id in self._held:
            held, _ = self._held[row.stored.id]
            held.cancel()

    async def _reply(
        self,
        row: RunRow[M],
        *,
        answers: Mapping[str, object] = MappingProxyType({}),
        max_items: int | None = None,
        resume: bool,
    ) -> RunRow[M] | None:
        """One try at giving a run this call's answers, or its higher ceiling: ``answer`` and ``resume`` both come
        here.

        A running run queues the answers. Otherwise they go to ``run.with_answers``, and the run is made running
        (``_start``). A row that isn't running holds no queue. The rules are in
        ``python -m conductor.about answers-and-declines``.

        Args:
            row: The run's row as read.
            answers: This call's answers, by waiting id.
            max_items: A higher ceiling on the items of any one Series, written as the run is made running.
            resume: Whether this worker resumes a run it makes running, as ``_start`` takes it.

        Returns:
            The row as written; ``None`` when another call wrote it first.

        Raises:
            InvalidCallError: The run refuses an answer of this call, with every problem it gave them, such as
                ``skipped_not_a_branch``. Or the row's graph no longer compiles on its metadata's nodes, running or
                not, since an answer is read by it, or the run can't be loaded on them.
            RuntimeError: The run would be resumed, and the worker has never served.
        """
        state = row.state
        graph = await self._settings.graph(row, row.metadata) if answers else None
        queued = state if graph is None else state.with_queued(graph.answers_as_json(answers))
        if state.is_running:
            return await self._store.update(row, state=queued)
        changed = None
        if answers or max_items is not None:
            run = await self._settings.load(row, row.metadata, graph)

            def given() -> str:
                answered = run.with_answers(answers)
                return (
                    answered if max_items is None else answered.with_max_items(max_items)
                ).to_json()

            changed = await asyncio.to_thread(given)
        running = state.answered(answers.keys()).running()
        return await self._start(row, running, changed=changed, resume=resume)

    def _resume_in_background(self, row: RunRow[M]) -> None:
        """Start the task that resumes a run this worker has just taken.

        Args:
            row: The row as this worker wrote it to take the run.
        """
        held = HeldRun(self._store, row, self._settings)

        async def hold() -> None:
            try:
                await held.run()
            finally:
                # The run may have been taken again while this task wrote that it lets the run go. Then the entry
                # is the newer task's, and that task removes it.
                if self._held.get(row.stored.id, (None,))[0] is held:
                    del self._held[row.stored.id]

        self._held[row.stored.id] = (held, asyncio.get_running_loop().create_task(hold()))
