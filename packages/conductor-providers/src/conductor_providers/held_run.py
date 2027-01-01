"""``HeldRun``: one worker's lease on one run, while the worker resumes it.

When a worker takes a run, it starts ``HeldRun.run()`` as a task. That makes one resume call after another: it loads
the run from its row, calls ``run.stream()``, and stores the events and a checkpoint every few seconds. A checkpoint
is the run and its progress, and the row's outcome too when what waits may have changed. The worker writes each one
before it asks the stream for the next event, and the stream makes no copy of the run until then. The seconds to the
next one count from then too. So a slow store gets fewer checkpoints, and no copies pile up.
Meanwhile it renews the lease, so no other worker takes the run. When a resume call ends, it writes how it ended, and
lets the run go unless an answer queued meanwhile means it should go on at once.

Each time a worker takes a run it writes a new id as the row's ``owner``, the id of that take, and the ``HeldRun`` goes
by it. So one that lost its run stays without it, also when its own worker has taken the run again since: it writes
nothing more to the row, and the store refuses its events.

A held run only ever gets a ``GuardedStore``, so anything the host's store raises comes out as
``StoreFailedError``. That is an outage, never the run's fault: the worker gives the run up and lets the lease run
out, and another worker goes on from the last checkpoint.
"""

from __future__ import annotations

import asyncio
import contextlib
from asyncio import Event as AsyncioEvent
from asyncio import Lock
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from threading import Event
from typing import Any

from conductor import (
    Graph,
    GraphRecord,
    InvalidCallError,
    NodeRegistry,
    Problem,
    Run,
    RunError,
    RunProgress,
)
from conductor.events import NodeFailed, RunCheckpoint, RunEnd

from conductor_providers.log import RUN_ID, log
from conductor_providers.problems import raised_outside_a_node
from conductor_providers.state import (
    RunOutcome,
    RunState,
    Stopped,
    listed_waiting_ids,
    outcome_of,
    reason_in,
)
from conductor_providers.store import (
    ANY_WORKER,
    GuardedStore,
    RunRow,
    StoredRun,
    StoreFailedError,
    can_be_called_with,
)


def refuse_a_context_without_a_run_id(context: Callable[..., Any]) -> None:
    """Refuse a host's ``context`` that can't be called as ``context(run_id, metadata, stop)``.

    Every resume call would raise, and so fail its run. So the function is refused once, before any run is taken.

    Raises:
        TypeError: ``context`` can't be called with the three arguments.
    """
    if not can_be_called_with(context, "run_id", {}, Event()):
        raise TypeError(
            "the worker's context can't be called as context(run_id, metadata, stop); give it a function that takes the "
            "run's id, the run's metadata and a stop event, in that order, and returns an async context manager"
        )


@dataclass(frozen=True)
class ResumeSettings:
    """What every resume call of one worker is made with.

    The worker loads every stored run through ``loaded``, for a resume call and for any other call that needs the run
    itself, so a run is compiled and read in one place.

    Attributes:
        nodes_for: The registry for a run's metadata.
        context: The run's context, as an async context manager, from its id, its metadata and the resume call's stop
            event; ``None`` for no context.
        checkpoint_every: The fewest seconds from when one save of a running run landed to the next.
        timeout: The seconds one resume call may take; ``None`` for no limit.
        handing_back: Set when the worker shuts down, so every resume call hands its run back.
    """

    nodes_for: Callable[[Any], NodeRegistry[Any]]
    context: Callable[[str, Any, Event], AbstractAsyncContextManager[Any]] | None
    checkpoint_every: float
    timeout: float | None
    handing_back: AsyncioEvent

    def graph(self, stored: StoredRun, metadata: Any) -> Graph[Any]:
        """The graph ``stored`` keeps, compiled on the registry for ``metadata``. Call it on a thread.

        An answer to a run is read by it (``graph.answers_as_json``), and ``loaded`` reads the row's run on it.

        Raises:
            InvalidCallError: The row's graph isn't a graph record, or doesn't compile on that registry. Each problem's
                ``loc`` is ``"run_id"``, the argument that names the run, and then the place in the graph.
        """
        return compiled_in("run_id", stored.graph, self.nodes_for(metadata))

    def loaded(
        self,
        stored: StoredRun,
        metadata: Any,
        *,
        graph: Graph[Any] | None = None,
        argument: str = "run_id",
    ) -> Run[Any]:
        """The run ``stored`` keeps, loaded on the registry for ``metadata``. Call it on a thread.

        A resume call, an answer and a decline load a row on its own metadata. ``again`` and ``create`` with
        ``previous`` load it on the metadata of the run they start.

        Args:
            stored: The row.
            metadata: The metadata whose registry the row's graph is compiled on.
            graph: The row's graph, when the caller has compiled it already (``graph``), so it isn't compiled twice.
            argument: The argument of the worker's call that names the run: ``previous`` of a ``create``.

        Raises:
            InvalidCallError: The row's graph doesn't compile on that registry, or its saved run can't be read. Each
                problem's ``loc`` is ``argument``, and then the place in the run it names.
        """
        if graph is None:
            graph = compiled_in(argument, stored.graph, self.nodes_for(metadata))
        with _refused_in(argument):
            run = Run.from_json(stored.run, graph)
        # a cancel leaves the row's run as it stopped, and only the row's state says that it was cancelled, and why
        state = RunState.model_validate_json(stored.state)
        if state.status != "cancelled":
            return run
        return run.with_cancel(reason=reason_in(state.cause))

    async def load(self, row: RunRow[Any], metadata: Any) -> Run[Any]:
        """``loaded``, on a thread."""
        return await asyncio.to_thread(self.loaded, row.stored, metadata)

    @contextlib.asynccontextmanager
    async def context_for(self, run_id: str, metadata: Any, stop: Event) -> AsyncGenerator[Any]:
        """The time of a resume call, with its context: what ``context(run_id, metadata, stop)`` gives as it is entered,
        or ``None`` when the worker has none. The host closes what it opened as it is left.

        Raises:
            TypeError: The host's ``context`` returned something else than an async context manager.
        """
        if self.context is None:
            yield None
            return
        entered = self.context(run_id, metadata, stop)
        # a plain function that returns the context itself is told what to write
        if not isinstance(entered, AbstractAsyncContextManager):
            raise TypeError(
                f"the worker's context returned a {type(entered).__name__}, not an async context manager. Write it as an "
                "async def that yields the context, with contextlib.asynccontextmanager above it, or return "
                "contextlib.nullcontext(...) with the context when there is nothing to close"
            )
        async with entered as context:
            yield context


@contextlib.contextmanager
def _refused_in(argument: str) -> Iterator[None]:
    """Puts ``argument`` in front of the ``loc`` of each problem raised inside.

    A ``loc`` starts with the argument a call was given. So a fault in a run is at the argument that names the run, and
    then at its place in that run.
    """
    try:
        yield
    except InvalidCallError as refused:
        problems = refused.problems
    else:
        return
    raise InvalidCallError(
        problem.model_copy(update={"loc": (argument, *problem.loc)}) for problem in problems
    )


def compiled_in(
    argument: str,
    graph: GraphRecord | str | bytes | Mapping[str, object],
    nodes: NodeRegistry[Any],
) -> Graph[Any]:
    """The graph ``graph`` compiled on ``nodes``, for a call that was given it, or the run it is of, in ``argument``.

    Raises:
        InvalidCallError: It isn't a graph record, or has problems, each at ``(argument, *its place in the record)``.
    """
    with _refused_in(argument):
        compiled = Graph.compile(graph, nodes)
        if compiled.problems:
            raise InvalidCallError(compiled.problems)
        return compiled


class _HandBack(Event):
    """A stream's ``hand_back``: set once the resume call is to stop, or the worker shuts down.

    Attributes:
        heard: Whether the stream has seen it set, so it hands the run back whatever comes after.
    """

    def __init__(self, stop: Event, shutting_down: AsyncioEvent) -> None:
        super().__init__()
        self._events = (stop, shutting_down)
        self.heard = False

    def is_set(self) -> bool:
        self.heard = self.heard or any(event.is_set() for event in self._events)
        return self.heard


class _CancelCalls(Event):
    """A stream's ``cancel``: set once the resume call is to stop and the stream has heard the ``hand_back``.

    So the stream still hands the run back, going on, and cancels the calls of ``async def`` nodes it would wait for. Set
    any sooner, it would end the run ``cancelled``, which takes no replies any more. A worker that shuts down never sets
    it, since it keeps what the calls going on give.
    """

    def __init__(self, stop: Event, hand_back: _HandBack) -> None:
        super().__init__()
        self._stop, self._hand_back = stop, hand_back

    def is_set(self) -> bool:
        return self._hand_back.heard and self._stop.is_set()


class _HostFailedError(Exception):
    """A function the host gave the worker raised, whatever it raised. That exception is the ``__cause__``.

    It may be conductor's own, as when the function reads another run. Its problem is about that run then, and may name
    what this one's reader mustn't see.
    """


class HeldRun:
    """One worker's lease on one run, while the worker resumes it.

    The worker starts ``run()`` as a task, and calls ``stop_if_asked()`` with a row it has read or written, such as
    one it has just written a cancel into.
    ``Worker._resume_here``, for the testing helper ``resume_here``, calls ``make_resume_calls()`` in its caller's
    task instead of ``run()``.
    Nothing else of it is used from outside.

    Args:
        store: The worker's store, guarded.
        row: The run's row, as the worker just wrote it to take the run, with the take's id as its ``owner``.
        settings: The worker's settings for resume calls.

    Attributes:
        run_id: The run's id.
        take: The id of this take of the run, which the row names as its ``owner`` for as long as this holds the run.
    """

    def __init__(
        self, store: GuardedStore[Any], row: RunRow[Any], settings: ResumeSettings
    ) -> None:
        self.run_id = row.stored.id
        # what each of its log records carries, so a host's handler can show the run's id
        self._log_extra = {"run_id": self.run_id}
        self._store = store
        self._settings = settings
        assert row.stored.owner is not None
        self.take = row.stored.owner
        # the row as last read or written
        self._row = row
        # the rev of the row the current resume call started from: a decline in an older row was for an earlier call
        self._call_rev = row.stored.rev
        # set to end the resume call before its next node call: the row asks it (a cancel, or a decline of a question
        # that waits), another worker took the run, or the store failed. The same event goes to the host's
        # ``context``, so a node can stop a slow call too.
        self._stop = Event()
        # the last outcome a queued decline was checked against, and the ids it lists as waiting: a renewal never
        # changes the outcome, nor does a checkpoint with no new question, so it is read again only when it is another
        self._listed: tuple[str, frozenset[str]] = ("", frozenset())
        # the last row the worker gave ``stop_if_asked``, newer than any this run wrote since: heard again once the end
        # of a call swaps in a new stop event, and let go once a write moves past it
        self._asked: RunRow[Any] | None = None
        # held for each write to the row, so this worker's writes land one at a time
        self._lock = Lock()
        # sets whether the run was let go or taken by another worker (nothing more
        # is written then), and the stop event when the row asks it
        self._take_in(row)

    async def run(self) -> None:
        """Make one resume call after another, renewing the lease, until the run is let go or taken.

        A ``StoreFailedError`` is the host's outage and never fails the run. It is logged, the stop event is set so
        that a node call still going on can stop, and the run is left as the store has it, ``running``. Once its
        lease runs out, a worker resumes it from the last checkpoint; a node call still on a thread may then be made
        again while it runs.

        Anything else that raises here is a fault the run can't be failed with, such as a row whose JSON the worker
        can't read. It is logged with the run's id, and the run is left as the store has it.

        The run's id is set for ``current_run_id`` first. The worker runs this as a task of its own, which has its own
        copy of the context variables, so the id is set for this task and what it starts alone.
        """
        RUN_ID.set(self.run_id)
        renewing = asyncio.create_task(self._renew())
        try:
            await self.make_resume_calls()
        except StoreFailedError:
            log.exception(
                "the store raised while run %s was resumed; a worker resumes the run once its lease runs out",
                self.run_id,
                extra=self._log_extra,
            )
        except Exception:
            log.exception(
                "the worker stopped resuming run %s, and left it as the store has it; read its row to see why",
                self.run_id,
                extra=self._log_extra,
            )
        finally:
            renewing.cancel()

    async def make_resume_calls(self) -> None:
        """Make one resume call after another, in the caller's own task, until the run is let go or taken.

        It renews no lease and catches nothing: ``run()`` adds both for a worker. Whatever raises sets the stop event
        first, so a node call still going on can stop. A test that drives a run to rest in
        its own task, ``resume_here``, calls it alone. The run's id is set for ``current_run_id`` while it runs, and
        set back after, so the caller's task keeps its own.

        Raises:
            StoreFailedError: The store failed.
        """
        token = RUN_ID.set(self.run_id)
        try:
            while not self._released:
                await self._finish(await self._resume_call())
        except BaseException:
            # a node call still on its thread stops before its next step, whoever catches this
            self._stop.set()
            raise
        finally:
            RUN_ID.reset(token)

    def stop_if_asked(self, row: RunRow[Any]) -> None:
        """End the resume call before its next node call, if ``row`` asks it to, as ``_hear`` says.

        The worker calls it with a row it has just read or written. A row older than the one the current resume call
        started from may hold a decline an earlier call stopped for and the run refused, so it is ignored.

        It takes no lock, so a cancel or a decline is answered at once, even while the end of a resume call is being
        written. The row itself is taken in by the next write, whose compare-and-set finds the cancel there.
        """
        self._asked = row
        if row.stored.rev >= self._call_rev:
            self._hear(row)

    def _hear(self, row: RunRow[Any]) -> None:
        """Set the stop event if ``row`` asks the resume call to stop before its next node call.

        It does when a cancel was asked, and when the first reply queued to a question that waits in the row's
        outcome, as of the run's last checkpoint, is a decline under the id that outcome lists. The run takes that
        decline once the call stops, and ends ``declined``, so no call made meanwhile would count. A decline of a
        question the run asks later stops nothing until a checkpoint shows the question waiting, and one after an
        answer to the same question stops nothing, since the run takes the answer and refuses it.
        """
        state = row.state
        if state.cancel_asked:
            self._stop.set()
            return
        declined = state.declined_first
        if declined and declined & self._waiting_ids(row.stored.outcome):
            self._stop.set()

    def _waiting_ids(self, outcome: str) -> frozenset[str]:
        """The ids ``outcome`` lists as waiting, read again only when it differs from the last one read."""
        if outcome != self._listed[0]:
            self._listed = (outcome, listed_waiting_ids(outcome))
        return self._listed[1]

    async def _resume_call(self) -> Callable[[RunState], Stopped]:
        """Make one resume call and store its events and checkpoints.

        The worker never cancels the run. It stops the call with ``hand_back``, whatever it stops it for, so the run comes
        back going on, and can still take the replies queued for it. The row's state then says whether it was
        cancelled. Unless the worker shuts down, the calls of ``async def`` nodes are cancelled then (``_CancelCalls``).

        The host's context is entered on the event loop before the stream starts, and left once the stream has ended and
        no call on the loop uses it any more.

        Returns:
            What the row takes now that the call is over, worked out from the state it has by then, for ``_finish``: of
            a call that ended on its own, one that failed, or one the worker stopped. A run handed back only because
            the worker shuts down keeps its state, its queue included.

        Raises:
            StoreFailedError: The store failed. Anything else that raises fails the run: conductor's own error with
                its first problem, and anything else with ``raised_outside_a_node``.
        """
        settings, row = self._settings, self._row
        # the run as the row has it, which a failed run lists and is given its queue; nothing, until it is loaded
        last: Run[Any] | None = None
        # ``last`` as JSON once it is newer than the row has it: the run as the stream ended it
        saved: str | None = None
        # how many calls waited, and had failed and been skipped, at this call's last checkpoint; none is written yet
        listed: tuple[int, int] | None = None
        # why calls failed: a run handed back keeps no cause, so only the log and the events tell of them
        failures: list[Problem] = []
        told_of_stop = False
        try:
            nodes = await self._from_host(settings.nodes_for, row.metadata)
            graph = await asyncio.to_thread(compiled_in, "run_id", row.stored.graph, nodes)
            run = await asyncio.to_thread(settings.loaded, row.stored, row.metadata, graph=graph)
            last = run
            hand_back = _HandBack(self._stop, settings.handing_back)
            async with (
                self._context(row) as context,
                # leaving the stream ends the call before its next node call
                contextlib.aclosing(
                    run.stream(
                        context=context,
                        timeout=settings.timeout,
                        hand_back=hand_back,
                        cancel=_CancelCalls(self._stop, hand_back),
                        checkpoint_every=settings.checkpoint_every,
                    )
                ) as stream,
            ):
                async for event in stream:
                    if isinstance(event, RunCheckpoint):
                        # written before the next event is asked for, so the stream makes no new copy meanwhile
                        listed = await self._write_checkpoint(event.run, listed)
                        last = event.run  # the run as the row has it, once the write lands
                    elif isinstance(event, RunEnd):
                        # written here, so a run that can't be written fails this call (run_unwritable)
                        written = await asyncio.to_thread(event.run.to_json)
                        # so a context that raises as it closes loses no call the run made
                        last, saved = event.run, written
                        return lambda state: state.ended_with(event, written)
                    else:
                        if isinstance(event, NodeFailed):
                            failures.append(event.cause)
                            if self._stop.is_set():
                                if told_of_stop:
                                    continue  # calls that read the stop event all fail for it, so one tells of them
                                told_of_stop = True
                        if not await self._store.add_event(
                            self.run_id, self.take, event.model_dump_json()
                        ):
                            self._stop.set()  # the run was taken again
            if not self._stop.is_set():
                # a failure the run went on without has its outcome, and isn't made again
                skipped = {failure.loc for failure in last.failed_calls}
                for failure in failures:
                    if failure.loc in skipped:
                        continue
                    log.warning(
                        "a call of run %s failed as the worker shut down, and the next worker makes it again unless it "
                        "still returned: %s at %s",
                        self.run_id,
                        failure.type,
                        ".".join(map(str, failure.loc)),
                        extra=self._log_extra,
                    )
            stopped = last  # the stream's last checkpoint
            return lambda state: (
                state.stopped_at(stopped)
                if self._stop.is_set()
                else Stopped(state, None, None, None)
            )
        except StoreFailedError:
            raise
        except (InvalidCallError, RunError) as refusal:
            every = "; ".join(
                f"{problem.type} at {'.'.join(map(str, problem.loc))}: {problem.msg}"
                for problem in refusal.problems
            )
            log.error(
                "resuming run %s was refused: %s",
                self.run_id,
                every,
                exc_info=True,
                extra=self._log_extra,
            )
            cause: Problem = refusal.problems[0]  # a cause is one problem; the log has them all
        except Exception as error:
            log.exception("resuming run %s failed", self.run_id, extra=self._log_extra)
            raised = error.__cause__ if isinstance(error, _HostFailedError) else error
            cause = raised_outside_a_node(error=type(raised).__name__)
        return lambda state: state.failed(cause, last, saved)

    @contextlib.asynccontextmanager
    async def _context(self, row: RunRow[Any]) -> AsyncGenerator[Any]:
        """The time of this resume call, with the context the host gives it (``ResumeSettings.context_for``).

        What the resume call raises inside it comes out as it is, whatever the host's context manager does: also when it
        swallows it, or raises something else as it closes. That is logged then.

        Raises:
            StoreFailedError: The host's code read the worker's store, and the store failed.
            _HostFailedError: The host's code raised anything else, as it opened the context or as it closed it.
        """
        inside: BaseException | None = None
        try:
            async with self._settings.context_for(
                row.stored.id, row.metadata, self._stop
            ) as context:
                try:
                    yield context
                except BaseException as error:
                    inside = error
                    raise
        except Exception as error:
            if inside is None:
                if isinstance(error, StoreFailedError):
                    raise
                raise _HostFailedError from error
            if error is not inside:
                log.exception(
                    "the context of run %s raised as it closed, after what had ended the resume call",
                    self.run_id,
                    extra=self._log_extra,
                )
        if inside is not None:
            raise inside

    async def _from_host[**Params, T](
        self, function: Callable[Params, T], *args: Params.args, **kwargs: Params.kwargs
    ) -> T:
        """Calls a function the host gave the worker, on a thread, and returns what it gives.

        Raises:
            StoreFailedError: The function read the worker's store, and the store failed.
            _HostFailedError: It raised anything else.
        """
        try:
            return await asyncio.to_thread(function, *args, **kwargs)
        except StoreFailedError:
            raise
        except Exception as error:
            raise _HostFailedError from error

    async def _write_checkpoint(
        self, checkpoint: Run[Any], listed: tuple[int, int] | None
    ) -> tuple[int, int]:
        """Write a checkpoint: the run and its progress, and the row's ``outcome`` when what it lists may have changed.

        The outcome is far larger than the rest of the write when many questions wait, since each carries its call's
        inputs. Within one resume call what waits only grows, and so does what failed and was skipped: a run is given
        replies only between resume calls, and a waiting call waits until then. So while as many calls wait and failed
        as at the call's last checkpoint, they are the same ones. The row still lists them too, since only the take
        that holds a run writes its ``outcome``: a reply or a cancel sent meanwhile writes ``state`` alone. So the
        outcome is neither built nor written.

        A resume call's first checkpoint always writes it. Before that the row may list a question as the code before
        a deploy asked it, or none, for a run that couldn't be loaded.

        Args:
            checkpoint: The run as the checkpoint saves it, still going on.
            listed: How many calls waited, and how many had failed and been skipped, at the resume call's last
                checkpoint; ``None`` for its first.

        Returns:
            The two numbers of this one.
        """

        def written() -> tuple[str, RunProgress, tuple[int, int], RunOutcome | None]:
            saved, progress = checkpoint.to_json(), checkpoint.progress
            now = progress.waiting, len(checkpoint.failed_calls)
            if listed == now:
                return saved, progress, now, None
            # the row stays running, so its outcome is the checkpoint's as a running row shows it
            return saved, progress, now, outcome_of(checkpoint, "running")

        saved, progress, now, outcome = await asyncio.to_thread(written)
        await self._write(
            lambda row: self._store.update(
                row, state=row.state.with_progress(progress), run=saved, outcome=outcome
            )
        )
        return now

    async def _finish(self, ended: Callable[[RunState], Stopped]) -> None:
        """Write how a resume call ended.

        What is written is worked out from the row's state on each try of the write, so a cancel or an answer
        written meanwhile is never written over. It is worked out under the lock, so no renewal lands between
        working it out and writing it. It runs on a thread, so other runs on this worker go on meanwhile. The call's
        ``run_end``, as ``RunState.ended_with`` keeps it, goes to ``GuardedStore.update``, which writes it with the
        row in one ``update``, so it lands once, with the write that lands. When the run stops another way than the
        call ended, the store writes the state's own instead: a decline queued meanwhile ends the run ``declined``, though the call's own ``run_end``
        said ``waiting``. A run another worker took is left as it is. A run that is to go on as the worker shuts
        down is handed back for another worker, and its call keeps no ``run_end``.

        Args:
            ended: What the row takes, from its state, as ``_resume_call`` returns it.
        """
        handing_back = self._settings.handing_back

        async def end(row: RunRow[Any]) -> RunRow[Any] | None:
            stopped = await asyncio.to_thread(ended, row.state)
            state = stopped.state
            goes_on = state.is_running and not handing_back.is_set()
            written = await self._store.update(
                row,
                lease=self._store.lease_of(self.take) if goes_on else ANY_WORKER,
                state=state,
                run=stopped.run,
                outcome=stopped.outcome,
                call_end=stopped.call_end,
            )
            if written is not None:
                self._released = not goes_on
                self._call_rev = written.stored.rev
                # what stopped this resume call doesn't stop the next; a call of this one still on its thread past
                # its attempt_timeout goes on seeing the old event set
                self._stop = Event()
                # a cancel or a decline written after this end, while it was being written, set the old event
                if self._asked is not None and self._asked.stored.rev > written.stored.rev:
                    self._hear(self._asked)
                self._asked = None
            return written

        # read first: this worker's own calls may have queued an answer, and the end is the largest write
        await self._write(end, read_first=True)

    async def _renew(self) -> None:
        """Renew the lease three times a lease, until the run is let go or taken.

        A renewal the store fails is logged, and the next one is tried, so one failed statement doesn't cost the
        run. A write of the lease the store hasn't answered within a third of a lease is given up, and the next
        renewal is made at once. Only the store's answer is timed, not the wait for another write of this worker,
        such as the end of a resume call. A renewal doesn't hold up the other writes, so a worker whose run was taken
        meanwhile learns it at its next checkpoint or event.
        """
        lease = self._store.lease

        async def renewed(row: RunRow[Any]) -> RunRow[Any] | None:
            async with asyncio.timeout(lease / 3):
                return await self._store.update(row, lease=self._store.lease_of(self.take))

        wait = lease / 3
        while not self._released:
            await asyncio.sleep(wait)
            wait = lease / 3
            try:
                await self._write(renewed)
            except TimeoutError:
                log.error(
                    "the store did not answer a renewal of the lease of run %s; the next is made at once",
                    self.run_id,
                    extra=self._log_extra,
                )
                wait = 0.0
            except StoreFailedError:
                log.exception(
                    "the lease of run %s was not renewed; the next renewal tries again",
                    self.run_id,
                    extra=self._log_extra,
                )

    async def _write(
        self,
        write: Callable[[RunRow[Any]], Awaitable[RunRow[Any] | None]],
        *,
        read_first: bool = False,
    ) -> None:
        """Write to the run's row by ``write``, under the lock, as ``GuardedStore.change`` writes: again on the row
        read again, each time another writer moved its ``rev`` on first.

        Each try first takes in the row it is given, so a cancel asked meanwhile, or a decline queued of a question
        that waits, stops the resume call, and a run that was let go or taken by another worker is left as it is. The
        row as written is heard too, so a checkpoint that first lists a question stops the call for a decline of it
        queued before.

        Args:
            write: One try, as ``GuardedStore.change`` takes it: it writes with ``GuardedStore.update`` and returns
                what that returns.
            read_first: Whether the first try is given the row as the store has it now, read under the same hold of
                the lock, rather than the row as this worker last read or wrote it (``GuardedStore.change``).

        Raises:
            InvalidCallError: The row is gone from the store (``unknown_run``), as ``GuardedStore.change`` says.
        """

        async def one_try(row: RunRow[Any]) -> RunRow[Any] | None:
            self._take_in(row)
            return row if self._released else await write(row)

        async with self._lock:
            self._row = await self._store.change(self._row, one_try, read_first=read_first)
            # the row as written, such as a checkpoint that first lists a question a decline is queued for
            if not self._released:
                self._hear(self._row)
            # a row asked of before this write is superseded by it, and need not be kept
            if self._asked is not None and self._asked.stored.rev <= self._row.stored.rev:
                self._asked = None

    def _take_in(self, row: RunRow[Any]) -> None:
        """Take in the row as read: what another writer changed in its state, whether it asks the resume call to
        stop, and whether another worker took it."""
        self._row = row
        self._released = row.stored.owner != self.take
        if self._released:
            self._stop.set()
        self._hear(row)
