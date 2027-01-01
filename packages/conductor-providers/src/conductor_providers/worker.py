"""``Worker``: starts, answers, declines, resumes and cancels stored runs, on any number of processes sharing one store.

A worker keeps runs in your store. To go on with a run, it takes the run's lease and starts a ``HeldRun``, which
makes the resume calls in the background and writes a checkpoint every few seconds. Another worker takes over a run
whose lease ran out, from its last checkpoint, and a worker that shuts down hands its runs back. Every write is at the
``rev`` the writer read, so of two workers acting on one run, one goes on and the other reads the run again.

Nothing here knows HTTP: ``run_router`` makes its routes over one worker, and a host with routes of its own calls a
worker the same way.
"""

import asyncio
import math
import time
import uuid
from asyncio import Event as AsyncioEvent
from asyncio import Task
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Collection, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager, suppress
from dataclasses import replace
from functools import partial
from threading import Event
from typing import Generic

from conductor import (
    RUN_ENDED_EARLY,
    RUN_ENDED_FOR_GOOD,
    GraphRecord,
    InvalidCallError,
    NodeRegistry,
    Run,
    RunProgress,
    check_limits,
)
from pydantic import MISSING, TypeAdapter
from pydantic_core import from_json
from typing_extensions import TypeVar

from conductor_providers.held_run import (
    HeldRun,
    ResumeSettings,
    refuse_a_context_without_a_run_id,
)
from conductor_providers.log import log
from conductor_providers.problems import (
    new_item_limit_not_taken,
    unknown_run,
)
from conductor_providers.state import RunState, RunView
from conductor_providers.store import (
    ANY_WORKER,
    HELD,
    GuardedStore,
    M,
    RunRow,
    RunStore,
    RunWrite,
    StoredRun,
    StoreFailedError,
    new_run_id,
)
from conductor_providers.writes import HostWrites, new_run

#: The class of the run's context, the registry's ``context_type``.
X = TypeVar("X", default=None)


class Worker(Generic[M, X]):
    """Starts, answers, declines, resumes and cancels the runs kept in one store, on as many processes as share it.

    ``run_router`` is a thin layer of routes over one worker. With routes of your own, you call the worker as the
    routes do: ``create`` a run (or ``estimate`` one first), ``read`` it or ``load`` it whole, ``answer``,
    ``decline``, ``resume`` or ``cancel`` it, follow its ``events``, or start a new run from it with ``again``. Each method that acts on a run
    takes its id, reads the run itself, and returns the run as it is after the call. When another call writes the run
    between this call's read and its write, the run is read again, and the call goes by what it is then.

    Each method that acts on a run also takes ``allows``, the request's run filter: a test of a run's metadata. The
    row is read once, its metadata goes to ``allows``, and the call acts on the same row. A run the filter turns away
    is refused as ``unknown_run``, as one that isn't there. Pass ``lambda metadata: True`` to let every run through.

    How a run takes answers and declines, while it runs and after, is in the reference:
    ``python -m conductor.about answers-and-declines``.

    Each method that changes a run writes the change, and then goes on with the run: this worker takes it, if no other
    has, and resumes it in the background. When another worker's sweep takes the run between the two, the call returns
    the run as that worker left it, stopped or still running. When the store fails between the two, the call returns
    the run as written, and a sweep takes it.

    ``writes`` only works a change out, for a host that writes a run in a database transaction of its own. The host
    applies the write, commits, and then calls ``resume`` with the run's id, or leaves the run to the next sweep of
    any serving worker, within a third of a lease. So a transaction that rolls back, or is tried again, never resumes
    a run twice, nor on a reply that was not stored.

    With ``hold_runs=True``, the host decides when each run starts. Every run that would start is stored held, and no
    worker takes it until ``admit`` lets it go.

    Every run keeps some metadata, of type ``M``: what you want to know about the run, such as who started it. It is
    a ``dict[str, str]`` unless you name a pydantic model with ``metadata_type``. It is written once, when the run
    starts. Each time any worker resumes the run, it builds the run's registry and context from it, so keep in it
    nothing that changes. ``X`` is the class of the run's context, the registry's ``context_type``.

    A worker works only inside ``serving()``, which your server's lifespan enters. While this worker resumes a run, it
    holds a lease on it and saves it every few seconds. When a worker dies, another one takes the run over once the
    lease runs out.

    Several workers can share one store, such as one per web replica. ``max_runs`` caps the runs each resumes at
    once, so they share the load rather than the first sweep taking every run that is due.
    """

    def __init__(
        self,
        store: RunStore,
        *,
        nodes_for: Callable[[M], NodeRegistry[X]],
        context: Callable[[str, M, Event], AbstractAsyncContextManager[X]] | None = None,
        # mypy can't tie a parameter's default to the TypeVar's default, so it asks for this one ignore
        metadata_type: type[M] = dict[str, str],  # type: ignore[assignment]
        max_items: int | None = None,
        max_runs: int | None = None,
        lease: float = 30.0,
        checkpoint_every: float = 5.0,
        timeout: float | None = None,
        poll: float = 0.1,
        hold_runs: bool = False,
    ) -> None:
        """A worker on ``store``.

        Args:
            store: Where runs and their events are kept.
            nodes_for: The registry a run's graph compiles on, from the run's metadata: ``lambda metadata:
                registry`` for one registry, or one per team. It is called on every call and every resume, so let it
                cache what it builds. It is called on a thread, so it may read a database; several calls can run at
                once, so a cache it keeps must be safe to use from several threads.
            context: The run's context, an instance of the registry's ``context_type``. It is a function that returns an
                async context manager, as FastAPI's ``lifespan`` is: an ``async def`` that yields the context, with
                ``contextlib.asynccontextmanager`` above it. It is called as ``context(run_id, metadata, stop)``: the
                run's id, as ``RunView.id`` has it, its metadata and a stop event. The worker enters it on its event
                loop on every resume, and leaves it once the resume call's nodes are done with it. So it can open a
                session for the call and close it after. For I/O that blocks, use ``asyncio.to_thread`` in it. With
                nothing to close, a plain function may return ``contextlib.nullcontext(HostContext(...))``.

                The worker sets the stop event when that resume call stops early: the run was cancelled, a decline of a
                question that waits was queued, another worker took it over, or the store failed. The calls of
                ``async def`` nodes are cancelled then, and a slow ``def`` node reads the event and raises. It is not set
                when the worker shuts down, since the calls going on then are kept. Leave ``context`` out for a registry
                with no ``context_type``.
            metadata_type: The type of a run's metadata: a pydantic model of yours, or ``dict[str, str]``.
            max_items: The item limit a run starts with, for any one Series; ``None`` for none. A resume may raise
                it for one run.
            max_runs: The most runs this worker resumes at once; ``None`` for no cap. While it resumes that many,
                neither its sweep nor any of its methods takes another. A run left
                untaken stays due, for another worker, or for this one as soon as one of its runs stops. The sweep
                takes the runs whose lease ran out longest ago first, so none waits for ever.
            lease: The seconds this worker holds a run between renewals.
            checkpoint_every: The fewest seconds from when one save of a running run landed to the next; ``0`` saves
                after every outcome recorded. A run with an outcome since its last save is saved once they have
                passed, also while a long call runs. A save writes the whole run, and while one is being written no
                other is made, so a slow store gets fewer saves. A crash makes again the calls going on and those since
                the last save that landed was made: about this many seconds of them at most, and the time your store
                takes on top (``python -m conductor.about retries-and-timeouts``). ``0`` suits a few calls that cost
                money. For many quick calls, pass a number above 0.
            timeout: The seconds one resume call may take before the run ends ``timed_out``, as ``run.resume`` takes
                it. ``None``, the default, is no limit, so a long healthy run goes on until it is done.
            poll: The seconds between a follower's reads of new events.
            hold_runs: Whether a run waits for the host to let it start. With ``True``, every run this worker or its
                ``writes`` would start is stored held: a new run, a run that takes an answer after it stopped, and a
                run that ended early and is resumed. No worker takes a held run until ``admit`` lets it go. Give
                every worker on one store the same value, since each one holds only the runs started through it.

        Raises:
            InvalidCallError: ``max_items``, ``checkpoint_every`` or ``timeout`` is a limit a run refuses, as
                ``check_limits`` checks it: ``invalid_limit``.
            ValueError: ``max_runs`` isn't a whole number of 1 or more, or ``lease`` or ``poll`` isn't a finite
                number of seconds above 0; a ``bool`` is neither. Or ``hold_runs`` isn't a ``bool``.
            TypeError: ``context`` can't be called as ``context(run_id, metadata, stop)``, or the store's ``update``
                can't be given ``event`` as its fourth argument.
        """
        check_limits(max_items=max_items, timeout=timeout, checkpoint_every=checkpoint_every)
        # the worker's own settings, which no run has, are checked here
        if max_runs is not None and (type(max_runs) is not int or max_runs < 1):
            raise ValueError("max_runs must be a whole number of 1 or more, or None for no cap")
        for name, seconds in (("lease", lease), ("poll", poll)):
            # a lease or poll of 0 would make the sweep, the renewals or a follower spin
            if type(seconds) not in (int, float) or not 0 < seconds < math.inf:
                raise ValueError(f"{name} must be a finite number of seconds above 0")
        # a setting read as None would let every run start, without a word
        if type(hold_runs) is not bool:
            raise ValueError("hold_runs must be True or False")
        if context is not None:
            refuse_a_context_without_a_run_id(context)
        self._metadata = TypeAdapter(metadata_type)
        self._store = GuardedStore(store, self._metadata, lease=lease)
        self._settings = ResumeSettings(
            nodes_for=nodes_for,
            context=context,
            checkpoint_every=checkpoint_every,
            timeout=timeout,
            handing_back=AsyncioEvent(),
        )
        self._max_items = max_items
        self._hold_runs = hold_runs
        self._writes = HostWrites(self._settings, self._metadata, max_items, hold_runs)
        self._poll = poll
        self._served = False
        # every take of a run this worker is resuming, by the ``owner`` it wrote, with the task that resumes the run
        self._held: dict[str, tuple[HeldRun, Task[None]]] = {}
        self._max_runs = max_runs
        # the takes whose write is in flight: each has a slot of max_runs before it writes, so two takes at once
        # never both fill the last one
        self._taking = 0
        # set when a run this worker resumed stops, under max_runs, so the sweep fills the slot at once
        self._slot_freed = AsyncioEvent()

    @property
    def nodes_for(self) -> Callable[[M], NodeRegistry[X]]:
        """The function that gives the registry for a run's metadata.

        It is the ``nodes_for`` the worker was made with. ``/nodes`` describes what it gives, and ``/compile``
        compiles on it. It is read-only: make a new worker to give it another.
        """
        return self._settings.nodes_for

    @property
    def writes(self) -> HostWrites[M]:
        """The writes a host makes in a transaction of its own, worked out with no I/O, on this worker's settings.

        Each of ``create``, ``again``, ``answer``, ``decline``, ``cancel`` and ``admit`` takes what this worker's
        method of the same name takes, but the row the host read in place of a run's id, and returns what to write,
        which the host applies itself. This worker's methods of the same names call them, so both write the same row,
        held under ``hold_runs`` too.
        """
        return self._writes

    # -- what a host calls ------------------------------------------------------------------------

    async def read(self, run_id: str, *, allows: Callable[[M], bool]) -> RunView:
        """The run as a reader sees it: its status, what waits in it, its outputs once complete.

        Args:
            run_id: The run's id.
            allows: The request's run filter.

        Returns:
            The run's view, as of when the run last stopped, or its last checkpoint while it runs.

        Raises:
            InvalidCallError: No run has the id (``unknown_run``).
            StoreFailedError: A method of the host's store raised.
        """
        return RunView.of_row((await self._row(run_id, allows)).stored)

    async def load(self, run_id: str, *, allows: Callable[[M], bool]) -> Run[X]:
        """The run itself, as the store has it, for what its view leaves out: what each node gave, and every answer.

        ``(await worker.load(run_id, allows=allows)).results`` shows what the nodes gave so far, whatever the run's
        status, and ``.asked`` who was asked what and what they replied. The run is compiled on the nodes of its
        metadata and read whole, which can be megabytes. ``read`` costs far less, so call that for a run's status, what
        waits in it and its outputs.

        It is a copy to read. While a worker resumes the run it is as of its last checkpoint, without the replies
        queued since. Its ``status`` says what calls are left to it, so that of a run going on is ``ready`` or
        ``waiting``: ``read`` says where the stored run is. To change the stored run, call the worker. A ``resume()`` of
        the copy calls nodes, and stores nothing.

        Args:
            run_id: The run's id.
            allows: The request's run filter.

        Returns:
            The run, a ``cancelled`` or ``declined`` one with its cause. One exception: a run that was cancelled while
            its last call went on has every outcome, so the ``Run`` is ``complete``. The stored run is ``cancelled``,
            as ``read`` says.

        Raises:
            InvalidCallError: No run has the id (``unknown_run``), or the run can't be loaded on its metadata's nodes,
                with the problems of its graph or the ones ``Run.from_json`` gives, at ``("run_id", ...)``.
            StoreFailedError: A method of the host's store raised.
        """
        row = await self._row(run_id, allows)
        return await self._settings.load(row, row.metadata)

    async def create(
        self,
        graph: GraphRecord | str | bytes | Mapping[str, object],
        inputs: Mapping[str, object],
        metadata: M,
        *,
        previous: str | None = None,
        allows: Callable[[M], bool],
        run_id: str | None = None,
    ) -> RunView:
        """Start a new run: store it, then resume it here.

        To store a run in a database transaction of your own, or on a process that doesn't serve, use
        ``writes.create``.

        Args:
            graph: The graph record, as a ``GraphRecord``, as its JSON text or as the plain data a caller sent.
            inputs: Values for the graph's inputs, by name, every one the graph needs.
            metadata: The run's metadata, stored with it; the graph is compiled on its nodes.
            previous: The id of a run of this graph, or of an earlier version of it, that lends its work as
                ``Run(graph, inputs, previous=...)`` takes it: a call that receives what a call of the same node
                received there is not made again. It is loaded on ``metadata``'s nodes. The new run starts at this
                worker's ``max_items``, not at the limit of ``previous``; ``again`` keeps that one.
            allows: The run filter of the request, which ``previous`` must pass: a run it turns away is refused as
                ``unknown_run``. It is required, as on every other method, so a host's own route can't leave the
                access check out by accident; ``lambda metadata: True`` lets every run through.
            run_id: The new run's id, such as the id of a row of the host's own; ``None`` for a new random one.

        Returns:
            The new run: ``running``, or as another worker left it, when its sweep took the run first. Held, under
            ``hold_runs``.

        Raises:
            InvalidCallError: The graph can't run on ``metadata``'s nodes, or refuses the inputs, each with
                conductor's problems, those of the graph at ``("graph", ...)``. Else no run has the id ``previous``
                (``unknown_run``, at ``("previous",)``). Or the previous run can't be loaded on those nodes, with the
                problems ``Run.from_json`` gives for its saved run, such as ``saved_run_unreadable``, at
                ``("previous", ...)``. Start without ``previous`` then.
            RuntimeError: The worker has never served, so it can't start the run. Nothing is stored then.
            StoreFailedError: The store failed to read ``previous`` or to store the run. It may have stored the run
                before it raised, so a host that tries again gives a ``run_id`` of its own to tell.
        """
        lends = await self._previous(previous, allows)
        stored = await asyncio.to_thread(
            self._writes.create,
            graph,
            inputs,
            metadata,
            run_id=new_run_id() if run_id is None else run_id,
            previous=lends,
        )
        return await self._started(stored)

    async def estimate(
        self,
        graph: GraphRecord | str | bytes | Mapping[str, object],
        inputs: Mapping[str, object],
        metadata: M,
        *,
        previous: str | None = None,
        allows: Callable[[M], bool],
    ) -> RunProgress:
        """How many calls the run ``create`` would start will make, as ``graph.estimate`` counts them. It calls only
        the nodes that cost nothing, and stores nothing.

        The run has this worker's ``timeout`` and ``max_items``, and its calls are made on this event loop, as a stored
        run's are. ``context`` isn't entered, since no such node takes one.

        Args:
            graph: The graph record, as a ``GraphRecord``, as its JSON text or as the plain data a caller sent.
            inputs: Values for the graph's inputs, by name.
            metadata: The metadata the run would have, on whose nodes the graph is compiled.
            previous: The id of a run whose work the run would reuse, as ``create`` takes it.
            allows: The run filter ``previous`` must pass, as ``create`` takes it.

        Returns:
            The run's progress after those calls.

        Raises:
            InvalidCallError: As ``create`` refuses the same call.
            StoreFailedError: A method of the host's store raised.
        """
        lends = await self._previous(previous, allows)

        _, run = await asyncio.to_thread(
            new_run, self._settings, self._metadata, self._max_items, graph, inputs, metadata, lends
        )
        return await run.estimate(timeout=self._settings.timeout)

    async def again(
        self,
        run_id: str,
        inputs: Mapping[str, object],
        metadata: M,
        *,
        forget: Collection[str] = (),
        allows: Callable[[M], bool],
    ) -> RunView:
        """Start a new run of a run's graph with some inputs changed, as ``run.again`` does; a call that receives what
        it received before isn't made again. The new run is stored, then resumed here, as ``create`` starts one.

        The new run has the run's graph, the inputs it had except those given, and its item limit, a raised one
        included. To start another graph, such as an edited one, from a run's work, ``create`` with
        ``previous``.

        Args:
            run_id: The id of the run to start from.
            inputs: The inputs to change, by name; the rest stay as the run had them.
            metadata: The new run's metadata, stored with it; the run is loaded on its nodes.
            forget: The ids of the nodes to call again though nothing they receive changed, as ``run.again`` takes
                them. A node inside a subgraph is named by its path, ``"round/notes"``.
            allows: The request's run filter.

        Returns:
            The new run, as ``create`` returns one.

        Raises:
            InvalidCallError: No run has the id (``unknown_run``), or the graph can't run on ``metadata``'s nodes,
                at ``("run_id", ...)``, or refuses the inputs, or has no node by an id in ``forget``
                (``node_not_in_graph``).
            RuntimeError: The worker has never served, so it can't start the run. Nothing is stored then.
            StoreFailedError: A method of the host's store raised.
        """
        row = await self._row(run_id, allows)
        stored = await asyncio.to_thread(
            self._writes.again, row.stored, inputs, metadata, run_id=new_run_id(), forget=forget
        )
        return await self._started(stored)

    async def answer(
        self,
        run_id: str,
        answers: Mapping[str, object],
        *,
        allows: Callable[[M], bool],
    ) -> RunView:
        """Answer what waits in a run, by waiting id.

        A running run a worker holds, or one handed back with replies queued, queues the answers until its resume
        call ends. Any other run takes them as ``run.answer`` does, whatever its status, and is resumed; its
        outcome is written from the answered run, so an answered question no longer shows as waiting. A ``cancelled``
        or ``declined`` run waits on nothing, so it refuses every answer as ``not_waiting``. No answers at all change
        nothing. An id the run's view lists is taken also after a deploy has changed the code of the node that asked,
        by a run that isn't running. The queue's rules are in ``python -m conductor.about answers-and-declines``.

        Args:
            run_id: The run's id.
            answers: An answer for each waiting call, by its waiting id.
            allows: The request's run filter.

        Returns:
            The run: ``running``, or as another worker left it, when its sweep took the answered run first. Under
            ``hold_runs``, a run that wasn't running is held; one that was goes on as it was, held or admitted.

        Raises:
            InvalidCallError: No run has the id (``unknown_run``), or an answer is refused, and nothing is written.
                An answer is read by the row's graph, running or not, so ``SKIPPED`` on an output that isn't a branch
                is refused, with ``skipped_not_a_branch`` in ``ctx.errors``, and so is every answer when the row's graph
                no longer compiles on its metadata's nodes, with the problems it has, at ``("run_id", ...)``.
            RuntimeError: The answers would resume the run, and the worker has never served.
            StoreFailedError: A method of the host's store raised.
        """
        if not answers:
            return await self.read(run_id, allows=allows)
        return await self._act(run_id, allows, partial(self._writes.answer, answers=answers))

    async def decline(
        self,
        run_id: str,
        waiting_id: str,
        *,
        reason: str | None = None,
        allows: Callable[[M], bool],
    ) -> RunView:
        """Decline to answer a question that waits in a run, so the run ends for good, as ``run.decline`` ends it.

        A run that takes the decline is ``declined``, with ``answer_declined``: nothing more is called, and a later
        answer or decline is refused. A running run a worker holds, or one handed back with replies queued,
        queues the decline as it queues an answer, and takes it when its resume call ends. When the question waits,
        the decline also stops that call before its next node call, as a cancel does: at once when this worker
        resumes it, at its next checkpoint or lease renewal when another does. So a host sends no ``cancel`` beside
        it. Any other run takes it here, with no resume call, so that needs no serving worker. The queue's rules are in
        ``python -m conductor.about answers-and-declines``.

        Args:
            run_id: The run's id.
            waiting_id: The id of the waiting call, as the run's ``waiting`` lists it.
            reason: Why the person declined, which the run's cause keeps in ``ctx.reason``.
            allows: The request's run filter.

        Returns:
            The run: ``declined`` when it took the decline, else ``running``, or as another worker left it, when its
            sweep took the run first.

        Raises:
            InvalidCallError: No run has the id (``unknown_run``), ``reason`` isn't ``None`` or text JSON
                can write (``invalid_argument`` at ``("reason",)``, naming ``decline`` and the waiting id), a run that isn't running refuses the decline (``not_waiting``,
                ``answer_stale``), or it can't be loaded on its metadata's nodes, at ``("run_id", ...)``. Nothing is written then. A decline
                to a running run is queued without its graph, so it is refused only for its reason, or
                as ``not_waiting`` while a cancel is pending, since the cancel came first.
            RuntimeError: The run is running, free for any worker, with replies queued, so the decline would resume
                it, and the worker has never served. Nothing is written then.
            StoreFailedError: A method of the host's store raised.
        """
        declined = partial(self._writes.decline, waiting_id=waiting_id, reason=reason)
        return await self._act(run_id, allows, declined)

    async def resume(
        self,
        run_id: str,
        max_items: int | None | MISSING = MISSING,
        *,
        allows: Callable[[M], bool],
    ) -> RunView:
        """Resume a run that ended early, or go on with one the host wrote in its own transaction; no node call that
        finished is made again.

        A ``running`` run is taken by this worker and resumed only when no worker holds it: its ``owner`` is ``None``,
        since a host applied one of ``writes``' writes to it, or a worker handed it back. Any other ``running`` run is
        left as it is. That covers a run a sweep has taken since the host's commit. It covers a run whose worker died
        too: that run still names its owner, and the sweep takes it once its lease runs out. And it covers a held run,
        which no worker takes until ``admit`` lets it go. A run this worker resumes whose row asks it to stop, as
        ``writes.cancel`` or ``writes.decline`` writes it, stops before its next node call.

        A run that is ``waiting``, ``complete``, ``cancelled`` or ``declined`` needs no resume, and is given as it is:
        nothing is called or written. So a host calls this after the commit of any write, and it doesn't matter if a
        sweep of another worker took the run in between and brought it there, or if the write itself ended it. When
        ``writes.answer`` or ``writes.admit`` gave ``None``, nothing was written, so the host calls ``read`` instead.

        A run that ended early before this call is resumed again, also when that was after the host's commit: in a
        sweep's resume call, or in that of a worker that held the run while the host's write was queued. A node call
        that failed there is then made once more, with all its retries. A host whose failed calls must not be made
        again on their own leaves the run to the sweep, and calls no ``resume`` after its commit.

        A worker that already resumes ``max_runs`` runs takes none. A running run is then left as it is, and a run
        that ended early is written running and held by no worker, as ``writes.answer`` writes one. Either
        way the run is returned running and unclaimed, and it is due: this worker's sweep takes it as soon as one of
        its runs stops, unless another worker's sweep takes it first. The sweep takes the run whose lease ran out
        longest ago first.

        Under ``hold_runs``, a run that ended early is written running and held, for ``admit`` to let go. A running run
        that no worker holds and that isn't held was admitted already, so it is taken.

        Args:
            run_id: The run's id.
            max_items: A new item limit, for a run that stopped at its own; ``None``
                for no limit, as ``run.resume`` takes it. Left out, the run keeps the one it has. The run is
                stored with it as the run is claimed, so every later resume call has it. Only a run that
                ended early takes one, and any other is refused.
            allows: The request's run filter.

        Returns:
            The run: ``running``, held, or as it is when it waits or has ended for good.

        Raises:
            InvalidCallError: No run has the id (``unknown_run``). With ``max_items``, also when the run didn't end
                early (``new_item_limit_not_taken``), or can't be loaded to take it, at
                ``("run_id", ...)``, and when it is no limit a run takes (``invalid_limit``).
            RuntimeError: The run would be resumed, and the worker has never served.
            StoreFailedError: A method of the host's store raised.
        """

        async def resumed(row: RunRow[M]) -> RunRow[M] | None:
            state = row.state
            if state.status not in RUN_ENDED_EARLY:
                if max_items is not MISSING:
                    raise InvalidCallError(
                        [new_item_limit_not_taken("max_items", status=state.status)]
                    )
                return await self._taken(row) if state.is_running else row
            changed = None
            if max_items is not MISSING:
                check_limits(max_items=max_items)
                run = await self._settings.load(row, row.metadata, max_items=max_items)
                changed = await asyncio.to_thread(run.to_json)
            if self._hold_runs:
                return await self._store.update(row, lease=HELD, state=state.running(), run=changed)
            return await self._claim(row, state.running(), changed=changed)

        row = await self._row(run_id, allows)
        return RunView.of_row((await self._store.change(row, resumed)).stored)

    async def cancel(
        self,
        run_id: str,
        *,
        allows: Callable[[M], bool],
        reason: str | None = None,
    ) -> RunView:
        """Cancel a run that hasn't ended for good, so that it ends ``cancelled`` before its next node call, for good.

        A cancelled run keeps every call's outcome, and nothing waits in it: a later answer or decline is
        refused, as a declined run refuses it, and a resume gives the run as it is. ``again``, or ``create`` with
        ``previous``, starts a new run from it.

        A run that no worker holds, with nothing queued, ends ``cancelled`` at once, with its ``run_end`` in the same
        write: a waiting run, one that ended early (``failed``, ``stopped`` or ``timed_out``), a held one, and a running
        one free for any worker to take, such as after a host's own ``writes.answer``. No resume call is
        made, so this needs no serving worker.

        Any other running run is asked to stop: one a worker holds, its lease running or run out, and a free one
        that holds replies queued while a worker held it, which only a resume call can give it. The cancel is written
        to the row's state. A run this worker resumes stops here, at once. Another worker hears the cancel at its
        next checkpoint or lease renewal, when it finds the row changed. A free run is taken here, and its resume call
        ends ``cancelled`` before any node call. A run that completes or ends early before its worker
        hears the cancel still ends ``cancelled``, since the worker reads the row again as it writes the run's end.
        Only a decline sent before the cancel wins over it.

        The run's ``run_cancelled`` keeps ``reason`` in ``ctx.reason``, so its cause, its ``run_end`` and its events
        say why. A cancel sent again while one is pending keeps the first one's reason, as the first reply to a
        question wins.

        A run that has already ended for good has nothing to cancel, and is left as it is.

        Args:
            run_id: The run's id.
            allows: The request's run filter.
            reason: Why the run is cancelled, such as ``"The run's time ran out"``: text, or ``None`` for none.

        Returns:
            The run: ``cancelled`` when the cancel ended it at once, ``running`` when the cancel was asked, or as
            another worker left it, when its sweep took the run first. A run that had already ended for good, as it is.

        Raises:
            InvalidCallError: No run has the id (``unknown_run``), or ``reason`` isn't ``None`` or text JSON can
                write (``invalid_argument`` at ``("reason",)``, naming ``cancel``, as ``writes.cancel`` refuses it).
            RuntimeError: The run is running, free for any worker, with replies queued, so the cancel would resume
                it, and the worker has never served.
            StoreFailedError: A method of the host's store raised.
        """
        return await self._act(run_id, allows, partial(self._writes.cancel, reason=reason))

    async def admit(self, run_id: str, *, allows: Callable[[M], bool]) -> RunView:
        """Let a held run go, and resume it here.

        A run stored under ``hold_runs`` is held: ``running``, with no lease, so no worker takes it until it is
        admitted. Admitting a run that isn't held writes nothing, so a host can admit a run twice. Admit runs under
        limits of your own, such as so many running runs per user.

        Args:
            run_id: The run's id.
            allows: The request's run filter.

        Returns:
            The run: ``running``, or as another worker left it, when its sweep took the admitted run first.

        Raises:
            InvalidCallError: No run has the id (``unknown_run``).
            RuntimeError: The run would be resumed, and the worker has never served.
            StoreFailedError: A method of the host's store raised.
        """
        return await self._act(run_id, allows, self._writes.admit)

    async def events(
        self, run_id: str, after: int = -1, *, allows: Callable[[M], bool]
    ) -> AsyncIterator[tuple[int, str]] | None:
        """A run's events as they are stored, from whichever worker resumes it, until the run isn't running.

        The run is read, and checked with ``allows``, when this is awaited, so a run that isn't there is refused
        before any event is given. ``async for number, body in events`` then follows it.

        A run that waits or ended early may go on later, and a follower that asks again then gets what came since. A
        run that ended for good never does, so once its follower has the last event there is nothing to follow.

        Args:
            run_id: The run's id.
            after: The number of the last event the follower has; ``-1`` for none.
            allows: The request's run filter.

        Returns:
            Each event numbered above ``after``, in order, as ``(number, body)``. ``None`` when there is none and
            never will be, since the run ended for good (``RUN_ENDED_FOR_GOOD``).

        Raises:
            InvalidCallError: No run has the id, or ``allows`` turns it away (``unknown_run``).
            StoreFailedError: A method of the host's store raised.
        """
        row = await self._row(run_id, allows)
        new = await self._store.events(run_id, after)
        if not new and row.state.status in RUN_ENDED_FOR_GOOD:
            return None
        return self._events_from(row, new, after)

    async def _events_from(
        self, row: RunRow[M], new: list[tuple[int, str]], after: int
    ) -> AsyncGenerator[tuple[int, str]]:
        """The events of the run in ``row`` above ``after``, until the run isn't running. ``new`` is the first of
        them, read after the row.

        A row stops saying ``running`` in the same write that stores its ``run_end``. So once a read of the row says
        the run stopped, the events stored then are all there will be. The row is read again only when a ``run_end``
        was the last event, or there was no event yet; otherwise events alone are read.
        """
        run_id, ended = row.stored.id, not row.state.is_running
        may_have_ended = True
        while True:
            for number, body in new:
                after = number
                yield number, body
            if ended:
                return
            if new:
                may_have_ended = from_json(new[-1][1])["type"] == "run_end"
            else:
                if may_have_ended:
                    ended = not (await self._row(run_id)).state.is_running
                if not ended:
                    await asyncio.sleep(self._poll)
            new = await self._store.events(run_id, after)

    async def _sweep(self) -> None:
        """Go on with every run whose lease ran out: its worker died or handed it back, or a host wrote it in its own
        transaction and nobody resumed it. A run that can't be taken (its row can't be read, the store fails) is logged
        and left for the next call, and the others are taken. A run taken from a worker that held it is
        logged at INFO. Once this worker resumes ``max_runs`` runs, the rest are left due, and a full worker doesn't ask the store at all."""
        if self._full:
            return
        for row in await self._due():
            if self._full:
                break
            owner = row.stored.owner
            try:
                taken = await self._claim(row, row.state)
                # a run with no owner was handed back or just stored, which is no takeover
                if owner is not None and taken is not None and taken.stored.owner != owner:
                    log.info(
                        "run %s was taken over from a worker whose lease ran out, and goes on from its last checkpoint",
                        row.stored.id,
                        extra={"run_id": row.stored.id},
                    )
            except Exception:
                log.exception(
                    "run %s, whose lease ran out, was not taken over; the next sweep tries again",
                    row.stored.id,
                    extra={"run_id": row.stored.id},
                )

    async def _resume_here(self, run_id: str) -> None:
        """Take one run as the sweep takes it, and resume it in the caller's own task until it is let go or taken.

        It is ``testing.resume_here``'s: no background task, no sweep and no lease renewal, so a test whose store
        never commits can run a run end to end. A run the sweep wouldn't take is left as it is. It needs no
        ``serving()``, since it hands nothing back and leaves no run behind it.

        Raises:
            StoreFailedError: A method of the host's store raised.
        """
        due = next((row for row in await self._due() if row.stored.id == run_id), None)
        taken = None if due is None else await self._take(due, due.state)
        if taken is not None:
            await HeldRun(self._store, taken, self._settings).make_resume_calls()

    async def _due(self) -> list[RunRow[M]]:
        """The runs a sweep takes: those whose lease ran out, that this worker isn't resuming and that aren't held.

        The run whose lease ran out longest ago comes first, so a worker that takes only some of them leaves none
        waiting for ever.
        """
        due = [
            row
            for row in await self._store.expired(time.time())
            # a held run is never expired; this guards against a store whose expired gives one anyway
            if row.stored.owner not in self._held and not row.held
        ]
        # a row that isn't held has a lease_until
        return sorted(due, key=lambda row: row.stored.lease_until or 0.0)

    @property
    def _full(self) -> bool:
        """Whether this worker resumes ``max_runs`` runs, counting the takes whose write is in flight."""
        return self._max_runs is not None and len(self._held) + self._taking >= self._max_runs

    @asynccontextmanager
    async def serving(self) -> AsyncGenerator[None]:
        """The time the worker serves: your server's lifespan enters it.

        While it is entered, the worker takes over the runs whose lease ran out, three times a lease, as many as
        ``max_runs`` lets it. Under ``max_runs`` it sweeps at once too, each time one of its runs stops. On leaving,
        it hands back every run it is resuming: no more nodes are started, the calls going on are waited for and
        kept, and another worker that serves goes on with the run. A run taken while it leaves is handed back too.

        A worker that has never served raises ``RuntimeError`` from any call that would resume a run here, since it
        would hand no run back and take over none: a ``create``, an ``again``, a ``resume``, an ``answer`` to a run
        that isn't running, a ``cancel`` or a ``decline`` of a free running run that holds a queue, or an ``admit``.
        Nothing is written then. A process that only stores runs, for the workers of others to resume, uses ``writes``
        and its own store. One that served and left takes such a call and hands the run back at once. A server with
        ``run_router`` starts serving when FastAPI starts it, and FastAPI's ``TestClient`` starts it only inside
        ``with TestClient(app) as client:``.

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
                # a slot freed under max_runs is filled at once, rather than at the next sweep
                with suppress(TimeoutError):
                    async with asyncio.timeout(self._store.lease / 3):
                        await self._slot_freed.wait()
                self._slot_freed.clear()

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
                "without `with` never starts it. To only write a run, for a worker that serves to resume, use "
                "`worker.writes`"
            )

    async def _previous(self, run_id: str | None, allows: Callable[[M], bool]) -> StoredRun | None:
        """The row of the run ``create`` and ``estimate`` lend the work of, if the request may see it.

        Raises:
            InvalidCallError: No run has the id, or ``allows`` turns it away (``unknown_run``, at ``loc``
                ``("previous",)``).
        """
        return None if run_id is None else (await self._row(run_id, allows, "previous")).stored

    async def _row(
        self,
        run_id: str,
        allows: Callable[[M], bool] | None = None,
        argument: str = "run_id",
    ) -> RunRow[M]:
        """A run's row, as the store has it, if ``allows`` lets it through.

        Args:
            run_id: The run's id.
            allows: The request's run filter, or ``None`` for the worker's own reads.
            argument: The argument the id was given in, for the problem.

        Raises:
            InvalidCallError: No run has the id, or ``allows`` turns its metadata away (``unknown_run``). The two
                read the same, so a request learns nothing about a run it may not see.
        """
        row = await self._store.get(run_id)
        if row is None or (allows is not None and not allows(row.metadata)):
            raise InvalidCallError([unknown_run(argument)])
        return row

    async def _started(self, stored: StoredRun) -> RunView:
        """Store a new run, then go on with it as ``_act`` goes on with one it wrote.

        Raises:
            RuntimeError: A worker is to take the run at once, and this one has never served. Nothing is stored then.
        """
        row = RunRow.of(stored, self._metadata)
        if row.free:
            self._check_served()
        await self._store.create(stored)
        return await self._go_on_with(row)

    async def _act(
        self,
        run_id: str,
        allows: Callable[[M], bool],
        write: Callable[[StoredRun], RunWrite | None],
    ) -> RunView:
        """Make one of ``writes``' writes to a run's row, then go on with the run: ``answer``, ``decline``, ``cancel``
        and ``admit`` each come here.

        The write is worked out from the row as read, and worked out again from the row read again each time another
        writer moved its ``rev`` on first.

        Args:
            run_id: The run's id.
            allows: The request's run filter.
            write: One of ``writes``' methods, given all its arguments but the row.

        Returns:
            The run as the call leaves it.

        Raises:
            InvalidCallError: No run has the id (``unknown_run``), or the write refuses the call.
            RuntimeError: The write makes the run one a worker takes, and this one has never served. Nothing is
                written then.
        """

        async def written(row: RunRow[M]) -> RunRow[M] | None:
            change = await asyncio.to_thread(write, row.stored)
            if change is None:
                return row
            if RunRow.of(replace(row.stored, **change.changes), self._metadata).free:
                self._check_served()
            return await self._store.write(row, change)

        return await self._go_on_with(
            await self._store.change(await self._row(run_id, allows), written)
        )

    async def _go_on_with(self, row: RunRow[M]) -> RunView:
        """The run in ``row``, which this call has just written, once this worker has gone on with it.

        Another worker's sweep may take the run after the write, and may have finished it by now. The run is then
        returned as that worker left it: the call did what it was asked to, so nothing is refused.

        Nor is it an error when the store fails as this worker takes the run. The write has landed, and an error would
        hide the id of a run that was stored. The run is returned as written, as by a worker that is full. It is due,
        so the next sweep takes it. A take the store made before it raised leaves this take's lease on the row, and a
        sweep takes the run once that runs out.
        """
        try:
            row = await self._store.change(row, self._taken)
        except StoreFailedError:
            log.exception(
                "run %s was written, but was not taken here, since the store failed; a sweep takes it",
                row.stored.id,
                extra={"run_id": row.stored.id},
            )
        return RunView.of_row(row.stored)

    async def _taken(self, row: RunRow[M]) -> RunRow[M] | None:
        """One try at going on with a run, whatever its status: take it and resume it here when it is free (no worker
        holds it, and it isn't held), else stop this worker's resume call if the row asks it to.

        Returns:
            The row as written, or as given when nothing is written; ``None`` when another call wrote it first.

        Raises:
            RuntimeError: The run would be resumed, and the worker has never served.
        """
        if row.free:
            return await self._claim(row, row.state)
        self._stop_if_asked(row)
        return row

    async def _claim(
        self, row: RunRow[M], state: RunState, *, changed: str | None = None
    ) -> RunRow[M] | None:
        """Take a run and resume it in the background, if it is still at the ``rev`` read. Of two calls, one wins.

        Every run this worker resumes in the background is taken here, so the cap of ``max_runs`` is kept here. A
        worker that is full takes nothing: it writes only the ``state`` and ``changed`` the call gives, with the run
        free for any worker, so the run stays due. A slot is counted from before the store's write, so two takes in
        flight never both fill the last one.

        Args:
            row: The run's row as read.
            state: The state the row takes; its ``status`` and ``state`` are written from it.
            changed: The run as the call changed it, as JSON (its new item limit); the row's ``run`` then. Left
                out, the row keeps the run it has.

        Returns:
            The row as written, or as given when a full worker has nothing to write; ``None`` when another call wrote
            it first.

        Raises:
            RuntimeError: The worker has never served.
        """
        self._check_served()
        if self._full:
            if state == row.state and changed is None:
                return row
            return await self._store.update(row, lease=ANY_WORKER, state=state, run=changed)
        self._taking += 1
        try:
            written = await self._take(row, state, changed=changed)
        finally:
            self._taking -= 1
        if written is not None:
            self._resume_in_background(written)
        return written

    async def _take(
        self, row: RunRow[M], state: RunState, *, changed: str | None = None
    ) -> RunRow[M] | None:
        """Write that this worker holds a run, if it is still at the ``rev`` read: the one way a run is taken, for a
        resume call in the background (``_claim``) or in the caller's task (``_resume_here``). ``max_runs`` caps only
        the first, so ``resume_here`` drives a run whatever the cap.

        The row's ``owner`` is a new id for each take, never one id for the worker. A worker can lose a run and take it
        again while its first resume call still waits for a node, and the two must not both write the row.

        Args:
            row: The run's row as read.
            state: The state the row takes; its ``status`` and ``state`` are written from it.
            changed: The run as the call changed it, as JSON; the row's ``run`` then. Left out, the row keeps the
                run it has.

        Returns:
            The row as written; ``None`` when another call wrote it first.
        """
        lease = self._store.lease_of(uuid.uuid4().hex)
        return await self._store.update(row, lease=lease, state=state, run=changed)

    def _stop_if_asked(self, row: RunRow[M]) -> None:
        """Stop this worker's resume call of the run in ``row`` before its next node call, if the row asks it to
        (``HeldRun.stop_if_asked``): a cancel, or a decline of a question that waits.

        It is how a cancel or a decline is heard at once by the worker that holds the run. Another worker hears it at
        its next checkpoint or lease renewal.
        """
        if (taken := row.stored.owner) in self._held:
            held, _ = self._held[taken]
            held.stop_if_asked(row)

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
                del self._held[held.take]
                if self._max_runs is not None:
                    self._slot_freed.set()

        self._held[held.take] = (held, asyncio.get_running_loop().create_task(hold()))
