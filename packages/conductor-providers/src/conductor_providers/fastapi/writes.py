"""``HostWrites``: the writes a host makes to a run's row in a transaction of its own, worked out with no I/O.

A host that keeps runs in a table of its own makes some writes to them in its own transaction, beside rows of its
own: it creates a run, answers or declines what waits in one, cancels one, or admits a held one. ``worker.writes``
has a function for each. Each is plain, sync Python. It takes the action's arguments and, but for a new run, the row
the host read, as a ``StoredRun``. It returns what to write: the ``StoredRun`` to insert, or a ``RunWrite`` to apply.
It reads and writes nothing itself, and the same arguments always give the same write, so a transaction that is tried
again just calls it again. The worker's own ``create``, ``answer``, ``decline``, ``cancel`` and ``admit`` call the same
functions, so each rule is written once.

A run is held when the host stores it with ``start=False``: it is ``running``, with no lease at all, so no worker
takes it until the host admits it. That is how a host starts runs under limits of its own, such as so many at once
per user.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Generic

from conductor import PROBLEMS, RUN_GOING_ON, Graph, GraphRecord, InvalidCallError, Run
from pydantic import TypeAdapter

from conductor_providers.fastapi.held_run import ResumeSettings
from conductor_providers.fastapi.state import RunOutcome, RunState, outcome_once_cancelled
from conductor_providers.fastapi.store import (
    ANY_WORKER,
    HELD,
    M,
    RunRow,
    RunWrite,
    StoredRun,
    run_write,
)

_KINDS = {kind.code: kind for kind in PROBLEMS}

#: conductor's refusal of an argument of the wrong type, which names the function the caller called.
_INVALID_ARGUMENT = _KINDS["invalid_argument"]

#: conductor's refusal of a reply to a question that isn't waiting, which says the run's status.
_NOT_WAITING = _KINDS["not_waiting"]


class HostWrites(Generic[M]):
    """The writes a host makes to a run's row in its own transaction, as functions with no I/O (provisional).

    The worker makes it, with its own ``nodes_for``, ``metadata_type`` and ``max_items``, and gives it as
    ``worker.writes``. A host gets it there and never makes one itself: what it is made with is the worker's own. Each method takes the action's arguments and, but for ``create``, the row the host read, and
    returns the write:

    - ``create`` and ``again`` return the ``StoredRun`` to insert.
    - ``answer``, ``decline``, ``cancel`` and ``admit`` return a ``RunWrite`` to apply at the row's ``rev``, or
      ``None`` when the action changes nothing.

    A call the row refuses raises conductor's ``InvalidCallError``, as the worker's method of the same name does, and
    nothing is to be written. A ``RunWrite`` that no row takes, because another writer moved the row on first, is
    worked out again: read the row again and call the method again. ``create`` and ``again`` compile the run's graph,
    and the others but ``cancel`` and ``admit`` may too, so call them off the event loop in an async host.

    Args:
        settings: What the worker's resume calls are made with; its ``nodes_for`` gives a run's registry.
        metadata: Reads and writes a run's metadata: the worker's ``metadata_type``.
        max_items: The item limit a new run starts with.
    """

    def __init__(
        self, settings: ResumeSettings, metadata: TypeAdapter[M], max_items: int | None
    ) -> None:
        self._settings = settings
        self._metadata = metadata
        self._max_items = max_items

    def create(
        self,
        graph: GraphRecord | str | bytes | Mapping[str, object],
        inputs: Mapping[str, object],
        metadata: M,
        *,
        run_id: str,
        previous: StoredRun | None = None,
        start: bool = True,
    ) -> StoredRun:
        """The row of a new run, ready for its first resume call, as ``Worker.create`` stores it.

        Args:
            graph: The graph record, as a ``GraphRecord``, as its JSON text or as the plain data a caller sent.
            inputs: Values for the graph's inputs, by name, every one the graph needs.
            metadata: The run's metadata, stored with it; the graph is compiled on its nodes.
            run_id: The new run's id, which no run has yet.
            previous: The row of a run whose work the new run reuses, as ``Worker.create`` takes its id. Check that
                the request may see it before you pass it.
            start: Whether a worker may take the run at once. ``False`` stores it held, for ``admit`` to let go.

        Returns:
            The row to insert: ``running``, at ``rev`` 0, held by no worker.

        Raises:
            InvalidCallError: As ``Worker.create`` refuses the same call.
        """
        metadata, run = new_run(
            self._settings, self._metadata, self._max_items, graph, inputs, metadata, previous
        )
        return self._stored(run_id, run.graph.record.model_dump_json(), metadata, run, start)

    def again(
        self,
        stored: StoredRun,
        inputs: Mapping[str, object],
        metadata: M,
        *,
        run_id: str,
        start: bool = True,
    ) -> StoredRun:
        """The row of a run of ``stored``'s graph with some inputs changed, as ``Worker.again`` stores it.

        Args:
            stored: The row of the run to start from.
            inputs: The inputs to change, by name; the rest stay as the run had them.
            metadata: The new run's metadata, stored with it; the run is loaded on its nodes.
            run_id: The new run's id, which no run has yet.
            start: Whether a worker may take the run at once. ``False`` stores it held, for ``admit`` to let go.

        Returns:
            The row to insert: ``running``, at ``rev`` 0, held by no worker.

        Raises:
            InvalidCallError: As ``Worker.again`` refuses the same call.
        """
        metadata = self._metadata.validate_python(metadata)
        again = self._settings.loaded(stored, metadata).with_inputs(inputs)
        return self._stored(run_id, stored.graph, metadata, again, start)

    def answer(
        self, stored: StoredRun, answers: Mapping[str, object], *, start: bool = True
    ) -> RunWrite | None:
        """The write that answers what waits in the run ``stored`` is, as ``Worker.answer`` writes it.

        A run a worker holds, or one that already holds replies, queues the answers (``RunRow.queues``). Any other run
        takes them at once, and is written running with the outcome of the answered run, so no answered question
        shows as waiting. A run that was already running keeps its lease, so a held run stays held and an admitted
        one stays admitted.

        Args:
            stored: The run's row as read.
            answers: An answer for each waiting call, by its waiting id.
            start: Whether a worker may take a run the answers make running, one that was waiting. ``False`` writes
                it held.

        Returns:
            The write; ``None`` for no answers at all, which change nothing.

        Raises:
            InvalidCallError: As ``Worker.answer`` refuses the same answers.
        """
        if not answers:
            return None
        row = RunRow.of(stored, self._metadata)
        graph = self._settings.graph(stored, row.metadata)
        queued = row.state.with_queued(graph.answers_as_json(answers))
        if row.queues:
            return run_write(stored.rev, state=queued)
        with _refused_as_the_row_says(row.state):
            answered = self._settings.loaded(stored, row.metadata, graph).with_answers(answers)
        running = row.state.answered(answers.keys()).running()
        held = row.held if row.state.is_running else not start
        return run_write(
            stored.rev,
            state=running,
            run=answered.to_json(),
            outcome=RunOutcome.of(answered, running.status),
            lease=HELD if held else ANY_WORKER,
        )

    def decline(self, stored: StoredRun, waiting_id: str, *, reason: str | None = None) -> RunWrite:
        """The write that declines a question that waits in the run ``stored`` is, as ``Worker.decline`` writes it.

        A run a worker holds, or one that already holds replies, queues the decline (``RunRow.queues``). Any other
        run, a held one included, takes it at once, and ends ``declined``, with its ``run_end`` in the same write.

        A decline and a cancel both end a run for good, so the one asked first wins. A run with a cancel pending
        refuses a decline as the cancelled run it is about to be does, whoever holds it.

        Args:
            stored: The run's row as read.
            waiting_id: The id of the waiting call, as the run's ``waiting`` lists it.
            reason: Why the person declined, which the run's cause keeps in ``ctx.reason``.

        Raises:
            InvalidCallError: As ``Worker.decline`` refuses the same decline.
        """
        row = RunRow.of(stored, self._metadata)
        state = row.state
        if state.cancel_asked:
            state = state.cancelled_at_once(None)
            stored = dataclasses.replace(stored, state=state.model_dump_json())
        elif row.queues:
            reasons = Run.declines_as_json({waiting_id: reason})
            return run_write(stored.rev, state=state.with_queued(declines=reasons))
        with _refused_as_the_row_says(state):
            declined = self._settings.loaded(stored, row.metadata).with_decline(
                waiting_id, reason=reason
            )
        stopped = state.ended_at_once(declined)
        return run_write(stored.rev, state=stopped.state, run=stopped.run, outcome=stopped.outcome)

    def cancel(self, stored: StoredRun, *, reason: str | None = None) -> RunWrite | None:
        """The write that cancels the run ``stored`` is, as ``Worker.cancel`` writes it.

        A run that no worker holds, with nothing queued, ends ``cancelled`` at once, with its ``run_end`` in the same
        write: a waiting run, a held one, and a running one that is free for any worker to take. Any other running
        run is asked to stop: one a worker holds, its lease running or run out, and a free one that holds a queue,
        which only a resume call can give it. It ends ``cancelled`` when the worker that holds it, or takes it next,
        hears the cancel, unless it takes a decline queued first. Its ``run_cancelled`` keeps ``reason`` in
        ``ctx.reason``: the first cancel's, when a second comes while the first is pending. A cancelled run has ended
        for good, as a declined one has: nothing waits in it, and nothing resumes it.

        Args:
            stored: The run's row as read.
            reason: Why the run is cancelled, such as ``"The run's time ran out"``; ``None`` for none.

        Returns:
            The write; ``None`` for a run that has ended, early or for good, which has nothing to cancel.

        Raises:
            InvalidCallError: ``reason`` isn't ``None`` or text JSON can write, whatever the row: conductor's
                ``invalid_argument`` at ``("reason",)``, with ``ctx.function`` ``cancel`` and the ``ctx.errors`` of
                ``Run.reason_as_json``.
        """
        reason = _cancel_reason(reason)
        row = RunRow.of(stored, self._metadata)
        if row.state.status not in RUN_GOING_ON:
            return None
        if row.queues:
            return run_write(stored.rev, state=row.state.asked_to_stop(reason))
        return run_write(
            stored.rev,
            state=row.state.cancelled_at_once(reason),
            outcome=outcome_once_cancelled(stored.outcome),
        )

    def admit(self, stored: StoredRun) -> RunWrite | None:
        """The write that lets a held run go, for the next sweep of any worker or a ``resume`` to take.

        Returns:
            The write; ``None`` for a run that isn't held, so admitting a run twice changes nothing.
        """
        if not RunRow.of(stored, self._metadata).held:
            return None
        return run_write(stored.rev, lease=ANY_WORKER)

    def _stored(
        self, run_id: str, graph: str, metadata: M, run: Run[Any], start: bool
    ) -> StoredRun:
        """The row of a new run: ``running``, with nothing queued, held by no worker, held for the host unless
        ``start``."""
        state = RunState.new()
        written = run_write(
            0,
            state=state,
            run=run.to_json(),
            outcome=RunOutcome.of(run, state.status),
            lease=ANY_WORKER if start else HELD,
        )
        return StoredRun(
            id=run_id,
            graph=graph,
            metadata=self._metadata.dump_json(metadata, by_alias=True).decode(),
            rev=0,
            **written.changes,
        )


@contextmanager
def _refused_as_the_row_says(state: RunState) -> Iterator[None]:
    """Lets a run refuse a reply, and says ``cancelled`` in a ``not_waiting`` when its row, in ``state``, is.

    A run that completed as its cancel came is ``complete`` itself, and only its row says ``cancelled``. A reader sees
    the row, so the refusal says what the row says.
    """
    try:
        yield
    except InvalidCallError as refused:
        if state.status != "cancelled":
            raise
        raise InvalidCallError(
            [
                _NOT_WAITING(*problem.loc, **{**problem.ctx, "status": state.status})
                if problem.type == _NOT_WAITING.code
                else problem
                for problem in refused.problems
            ]
        ) from None


def _cancel_reason(reason: object) -> str | None:
    """``reason`` as ``Run.reason_as_json`` checks it, refused in the name of ``cancel``, the method the host called.

    Raises:
        InvalidCallError: ``invalid_argument`` at ``("reason",)``, with ``ctx.function`` ``cancel``.
    """
    try:
        return Run.reason_as_json(reason)
    except InvalidCallError as refused:
        (problem,) = refused.problems
        raise InvalidCallError(
            [
                _INVALID_ARGUMENT(
                    "reason",
                    function="cancel",
                    reason=problem.ctx["reason"],
                    errors=problem.ctx["errors"],
                )
            ]
        ) from None


def new_run[T](
    settings: ResumeSettings,
    metadata_type: TypeAdapter[T],
    max_items: int | None,
    graph: GraphRecord | str | bytes | Mapping[str, object],
    inputs: Mapping[str, object],
    metadata: T,
    previous: StoredRun | None,
) -> tuple[T, Run[Any]]:
    """The run ``create`` stores and ``estimate`` counts: the graph compiled on the metadata's nodes, with its inputs,
    and the work of ``previous`` lent to it.

    The metadata is checked against its type first. It comes from the host's own code, never from the client, so a
    value of another type is a bug there: pydantic's ``ValidationError`` is raised as it is. The graph's own problems
    and the inputs' are refused before the previous run is loaded.

    Returns:
        The metadata as checked, and the run.

    Raises:
        InvalidCallError: The graph or the inputs are refused, or ``previous`` can't be loaded on these nodes
            (conductor's problems, as they are).
    """
    metadata = metadata_type.validate_python(metadata)
    compiled = Graph.compile(graph, settings.nodes_for(metadata))
    run = compiled.with_inputs(inputs, max_items=max_items)
    if previous is None:
        return metadata, run
    lent = settings.loaded(previous, metadata)
    return metadata, compiled.with_inputs(inputs, max_items=max_items, previous=lent)
