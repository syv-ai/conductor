"""``HostWrites``: the writes a host makes to a run's row in a transaction of its own, worked out with no I/O.

A host that keeps runs in a table of its own makes some writes to them in its own transaction, beside rows of its
own: it creates a run, answers or declines what waits in one, cancels one, or admits a held one. ``worker.writes``
has a function for each. Each is plain, sync Python. It takes the action's arguments and, but for a new run, the row
the host read, as a ``StoredRun``. It returns what to write: the ``StoredRun`` to insert, or a ``RunWrite`` to apply.
It reads and writes nothing itself, and the same arguments always give the same write, but for when its ``run_end``
was made (``at``). So a transaction that is tried again just calls it again. The worker's own ``create``, ``answer``,
``decline``, ``cancel`` and ``admit`` call the same functions, so each rule is written once.

With the worker's ``hold_runs``, each write that would start a run holds it instead: the run is ``running``, with no
lease at all, so no worker takes it until the host admits it. That is how a host starts runs under limits of its own,
such as so many at once per user.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Generic

from conductor import (
    PROBLEMS,
    RUN_ENDED_FOR_GOOD,
    Graph,
    GraphRecord,
    InvalidCallError,
    NodeRegistry,
    Problem,
    Run,
    make_graph,
)
from pydantic import TypeAdapter

from conductor_providers.held_run import ResumeSettings
from conductor_providers.state import (
    RunState,
    listed_waiting_ids,
    outcome_of,
    reason_in,
)
from conductor_providers.store import (
    ANY_WORKER,
    HELD,
    M,
    RunRow,
    RunWrite,
    StoredRun,
    run_write,
)

#: Each of conductor's kinds of problem, by its type. Calling one makes the problem, from its ``loc`` and its ``ctx``.
_KINDS = {kind.type: kind for kind in PROBLEMS}

#: conductor's refusal of an argument of the wrong type, which names the function the caller called.
_INVALID_ARGUMENT = _KINDS["invalid_argument"]

_NODES = NodeRegistry()


@_NODES.node("unused", title="Unused", description="Is never called.")
def _unused(text: str) -> str:
    return text


#: A run that is never resumed. Cancelling it checks a reason as conductor checks any, with no graph of the host's.
_UNUSED_RUN = Graph.compile(make_graph(_unused), _NODES).with_inputs({"text": ""})

#: A cancelled run, which refuses a reply for any run whose row says ``cancelled``: every id is ``not_waiting`` there,
#: whatever the graph. So the row's own graph isn't compiled, nor its run loaded, only to refuse.
_CANCELLED_RUN = _UNUSED_RUN.with_cancel()


class HostWrites(Generic[M]):
    """The writes a host makes to a run's row in its own transaction, as functions with no I/O.

    The worker makes it, with its own ``nodes_for``, ``metadata_type``, ``max_items`` and ``hold_runs``, and gives it
    as ``worker.writes``. A host gets it there and never makes one itself: what it is made with is the worker's own.
    Each method takes the action's arguments and, but for ``create``, the row the host read, and returns the write:

    - ``create`` and ``again`` return the ``StoredRun`` to insert.
    - ``answer``, ``decline``, ``cancel`` and ``admit`` return a ``RunWrite`` to apply at the row's ``rev``, or
      ``None`` when the action changes nothing.

    A call the row refuses raises conductor's ``InvalidCallError``, as the worker's method of the same name does, and
    nothing is to be written. No method takes a run filter, so check the metadata of the row before you call one, as
    ``allows=`` does on the worker's. A ``RunWrite`` that no row takes, because another writer moved the row on first, is
    worked out again: read the row again and call the method again. ``create`` and ``again`` compile the run's graph,
    and the others but ``cancel`` and ``admit`` may too, so call them off the event loop in an async host.

    Nothing here resumes a run. Once the host has committed, ``Worker.resume`` with the run's id goes on with it, or the
    next sweep of any serving worker does. When ``answer`` or ``admit`` gave ``None``, nothing was written, so call
    ``Worker.read`` instead: a ``resume`` would try a run that ended early again.

    Args:
        settings: What the worker's resume calls are made with; its ``nodes_for`` gives a run's registry.
        metadata: Reads and writes a run's metadata: the worker's ``metadata_type``.
        max_items: The item limit a new run starts with.
        hold_runs: Whether a run these writes would start is held for the host to admit.
    """

    def __init__(
        self,
        settings: ResumeSettings,
        metadata: TypeAdapter[M],
        max_items: int | None,
        hold_runs: bool,
    ) -> None:
        self._settings = settings
        self._metadata = metadata
        self._max_items = max_items
        # the owner and lease of a run a write makes running: held for the host, or free for any worker
        self._started_lease = HELD if hold_runs else ANY_WORKER

    def create(
        self,
        graph: GraphRecord | str | bytes | Mapping[str, object],
        inputs: Mapping[str, object],
        metadata: M,
        *,
        run_id: str,
        previous: StoredRun | None = None,
    ) -> StoredRun:
        """The row of a new run, ready for its first resume call, as ``Worker.create`` stores it.

        Args:
            graph: The graph record, as a ``GraphRecord``, as its JSON text or as the plain data a caller sent.
            inputs: Values for the graph's inputs, by name, every one the graph needs.
            metadata: The run's metadata, stored with it; the graph is compiled on its nodes.
            run_id: The new run's id, which no run has yet.
            previous: The row of a run whose work the new run reuses, as ``Worker.create`` takes its id. Check that
                the request may see it before you pass it.

        Returns:
            The row to insert: ``running``, at ``rev`` 0, with no ``owner``. It is free for any worker to take, or,
            under the worker's ``hold_runs``, held for ``admit`` to let go.

        Raises:
            InvalidCallError: As ``Worker.create`` refuses the same call.
        """
        metadata, run = new_run(
            self._settings, self._metadata, self._max_items, graph, inputs, metadata, previous
        )
        return self._stored(run_id, run.graph.record.model_dump_json(), metadata, run)

    def again(
        self,
        stored: StoredRun,
        inputs: Mapping[str, object],
        metadata: M,
        *,
        run_id: str,
        forget: Collection[str] = (),
    ) -> StoredRun:
        """The row of a run of ``stored``'s graph with some inputs changed, as ``Worker.again`` stores it.

        Args:
            stored: The row of the run to start from.
            inputs: The inputs to change, by name; the rest stay as the run had them.
            metadata: The new run's metadata, stored with it; the run is loaded on its nodes.
            run_id: The new run's id, which no run has yet.
            forget: The ids of the nodes to call again, as ``Worker.again`` takes them.

        Returns:
            The row to insert, as ``create`` returns one.

        Raises:
            InvalidCallError: As ``Worker.again`` refuses the same call.
        """
        metadata = self._metadata.validate_python(metadata)
        again = self._settings.loaded(stored, metadata).with_inputs(inputs, forget=forget)
        return self._stored(run_id, stored.graph, metadata, again)

    def answer(self, stored: StoredRun, answers: Mapping[str, object]) -> RunWrite | None:
        """The write that answers what waits in the run ``stored`` is, as ``Worker.answer`` writes it.

        A run a worker holds, or one that already holds replies, queues the answers (``RunRow.queues``). Any other run
        takes them at once, and is written running with the outcome of the answered run, so no answered question
        shows as waiting. Under the worker's ``hold_runs`` it is held then. A run that was already running keeps its
        lease, so a held run stays held and an admitted one stays admitted.

        Args:
            stored: The run's row as read.
            answers: An answer for each waiting call, by its waiting id.

        Returns:
            The write; ``None`` for no answers at all, which change nothing.

        Raises:
            InvalidCallError: As ``Worker.answer`` refuses the same answers.
        """
        if not answers:
            return None
        row = RunRow.of(stored, self._metadata)
        if row.state.status == "cancelled":
            _CANCELLED_RUN.with_answers(answers)  # it refuses every one
        graph = self._settings.graph(stored, row.metadata)
        queued = row.state.with_queued(graph.answers_as_json(answers))
        if row.queues:
            return run_write(stored.rev, state=queued)
        run = self._settings.loaded(stored, row.metadata, graph)
        answered = _replied_to(
            stored,
            answers.keys(),
            lambda now: run.with_answers({now.get(key, key): one for key, one in answers.items()}),
        )
        running = row.state.answered(answers.keys()).running().with_progress(answered.progress)
        return run_write(
            stored.rev,
            state=running,
            run=answered.to_json(),
            outcome=outcome_of(answered, running.status),
            # a run that takes its answer at once has no owner, so one that is running keeps the lease it has
            lease=None if row.state.is_running else self._started_lease,
        )

    def decline(self, stored: StoredRun, waiting_id: str, *, reason: str | None = None) -> RunWrite:
        """The write that declines a question that waits in the run ``stored`` is, as ``Worker.decline`` writes it.

        A run a worker holds, or one that already holds replies, queues the decline (``RunRow.queues``). Any other
        run, a held one included, takes it at once, and ends ``declined``, with its ``run_end`` in the same write.

        A decline and a cancel both end a run for good, so the one asked first wins. A run with a cancel pending
        refuses a decline as a cancelled run does, whoever holds it.

        Args:
            stored: The run's row as read.
            waiting_id: The id of the waiting call, as the run's ``waiting`` lists it.
            reason: Why the person declined, which the run's cause keeps in ``ctx.reason``.

        Raises:
            InvalidCallError: As ``Worker.decline`` refuses the same decline. First of all, whatever the row,
                ``invalid_argument`` at ``("waiting_id",)`` for an id that isn't text.
        """
        waiting_id = _checked_waiting_id(waiting_id)
        row = RunRow.of(stored, self._metadata)
        if row.state.cancel_asked or row.state.status == "cancelled":
            _CANCELLED_RUN.with_decline(waiting_id, reason=reason)  # it refuses every one
        reason = _checked_reason("decline", reason, waiting_id)
        if row.queues:
            return run_write(stored.rev, state=row.state.with_queued(declines={waiting_id: reason}))
        run = self._settings.loaded(stored, row.metadata)
        declined = _replied_to(
            stored,
            [waiting_id],
            lambda now: run.with_decline(now.get(waiting_id, waiting_id), reason=reason),
        )
        stopped = row.state.ended_at_once(declined)
        return run_write(stored.rev, state=stopped.state, run=stopped.run, outcome=stopped.outcome)

    def cancel(self, stored: StoredRun, *, reason: str | None = None) -> RunWrite | None:
        """The write that cancels the run ``stored`` is, as ``Worker.cancel`` writes it.

        A run that no worker holds, with nothing queued, ends ``cancelled`` at once, with its ``run_end`` in the same
        write: a waiting run, one that ended early, a held one, and a running one that is free for any worker to take.
        So no resume after a cancel makes a failed call again. Any other running run is asked to stop: one a worker
        holds, its lease running or run out, and a free one that holds a queue, which only a resume call can give it.
        It ends ``cancelled`` when the worker that holds it, or takes it next, hears the cancel, unless it takes a
        decline queued first. Its ``run_cancelled`` keeps ``reason`` in
        ``ctx.reason``: the first cancel's, when a second comes while the first is pending. A cancelled run has ended
        for good, as a declined one has: nothing waits in it, and nothing resumes it.

        Args:
            stored: The run's row as read.
            reason: Why the run is cancelled, such as ``"The run's time ran out"``; ``None`` for none.

        Returns:
            The write; ``None`` for a run that has ended for good (``complete``, ``cancelled`` or ``declined``), which has
            nothing to cancel.

        Raises:
            InvalidCallError: ``reason`` isn't ``None`` or text JSON can write, whatever the row: conductor's
                ``invalid_argument`` at ``("reason",)``, as ``run.with_cancel`` refuses it, but with ``ctx.function``
                ``cancel``.
        """
        reason = _checked_reason("cancel", reason)
        row = RunRow.of(stored, self._metadata)
        if row.state.status in RUN_ENDED_FOR_GOOD:
            return None
        if row.queues:
            return run_write(stored.rev, state=row.state.asked_to_stop(reason))
        stopped = row.state.cancelled_at_once(reason, stored.outcome)
        return run_write(stored.rev, state=stopped.state, outcome=stopped.outcome)

    def admit(self, stored: StoredRun) -> RunWrite | None:
        """The write that lets a held run go, for the next sweep of any worker or a ``resume`` to take.

        Returns:
            The write; ``None`` for a run that isn't held, so admitting a run twice changes nothing.
        """
        if not RunRow.of(stored, self._metadata).held:
            return None
        return run_write(stored.rev, lease=ANY_WORKER)

    def _stored(self, run_id: str, graph: str, metadata: M, run: Run[Any]) -> StoredRun:
        """The row of a new run: ``running``, with nothing queued and no owner, held for the host under
        ``hold_runs``."""
        state = RunState.new(run.progress)
        written = run_write(
            0,
            state=state,
            run=run.to_json(),
            outcome=outcome_of(run, state.status),
            lease=self._started_lease,
        )
        return StoredRun(
            id=run_id,
            graph=graph,
            metadata=self._metadata.dump_json(metadata, by_alias=True).decode(),
            rev=0,
            **written.changes,
        )


def _replied_to(
    stored: StoredRun, waiting_ids: Collection[str], reply: Callable[[Mapping[str, str]], Run[Any]]
) -> Run[Any]:
    """The run in ``stored`` once it takes a reply, which may name its questions by the ids the row lists.

    A waiting id covers the code of the node that asked. So once a deploy changes that code, a run waits under other
    ids than its row lists, and conductor refuses those as ``answer_stale``. But a host reads the row, not the run. What
    it lists is of the run it keeps, so the question a listed id was shown for is the one that waits at that call now,
    with the same inputs. So a reply by a listed id is given to that question. Any other id is refused as conductor
    refuses it.

    Args:
        stored: The run's row as read.
        waiting_ids: The ids the reply was sent under.
        reply: Gives the run the reply. It takes the ids to give in place of those sent, by the id sent.

    Raises:
        InvalidCallError: The run refuses the reply, each problem under the id the reply was sent under.
    """
    try:
        return reply({})
    except InvalidCallError as refused:
        now = {
            str(problem.ctx["waiting_id"]): str(problem.ctx["current"])
            for problem in refused.problems
            if problem.type == "answer_stale"
        }
        if not now:
            raise
        listed = listed_waiting_ids(stored.outcome)
        # a question sent two answers, under its listed id and its id now, takes neither
        now = {
            sent: current
            for sent, current in now.items()
            if sent in listed and current not in waiting_ids
        }
        if not now:
            raise
    try:
        return reply(now)
    except InvalidCallError as refused:
        sent_as = {current: sent for sent, current in now.items()}
        problems = [_under_the_id_sent(problem, sent_as) for problem in refused.problems]
    raise InvalidCallError(problems)


def _under_the_id_sent(problem: Problem, sent_as: Mapping[str, str]) -> Problem:
    """``problem`` with the waiting id the host sent, so it finds the question it is about in what it read.

    Args:
        problem: conductor's refusal of an answer or a decline.
        sent_as: The id the host sent, by the id the reply was given to the run under.
    """
    sent = sent_as.get(str(problem.ctx.get("waiting_id")))
    if sent is None:
        return problem
    # an answer's loc has the id too, after the argument
    loc = (sent if step == problem.ctx["waiting_id"] else step for step in problem.loc)
    return _KINDS[problem.type](*loc, **{**problem.ctx, "waiting_id": sent})


def _checked_waiting_id(waiting_id: str) -> str:
    """The id a decline was given for, as ``run.with_decline`` reads it, refused in the name of ``decline``.

    A cancelled run refuses every decline, and looks at the id first. So a refusal that says nothing waits under the id
    has the id as conductor read it, and any other is why the id was refused.

    Raises:
        InvalidCallError: ``invalid_argument`` at ``("waiting_id",)`` if it isn't text.
    """
    try:
        _CANCELLED_RUN.with_decline(waiting_id)
    except InvalidCallError as refused:
        (problem,) = refused.problems
        if problem.type == _INVALID_ARGUMENT.type:
            raise _refused_argument("waiting_id", "decline", problem) from None
        return str(problem.ctx["waiting_id"])
    raise AssertionError("a cancelled run took a decline")


def _checked_reason(function: str, reason: Any, waiting_id: str | None = None) -> str | None:
    """``reason`` as the text a run keeps of it, refused in the name of the method the host called.

    ``run.with_cancel`` and ``run.with_decline`` check a reason by one rule, and the run's cause keeps it as text.

    Args:
        function: The method, ``decline`` or ``cancel``.
        reason: The reason it was given.
        waiting_id: The id a decline was given for.

    Raises:
        InvalidCallError: ``invalid_argument`` at ``("reason",)``, with ``ctx.function`` the method, and a decline's
            ``ctx.waiting_id``.
    """
    try:
        return reason_in(_UNUSED_RUN.with_cancel(reason=reason).cause)
    except InvalidCallError as refused:
        (problem,) = refused.problems
        raise _refused_argument("reason", function, problem, waiting_id) from None


def _refused_argument(
    argument: str, function: str, problem: Problem, waiting_id: str | None = None
) -> InvalidCallError:
    """Conductor's refusal of an argument, ``problem``, in the name of the method the host called."""
    return InvalidCallError(
        [
            _INVALID_ARGUMENT(
                argument,
                function=function,
                reason=problem.ctx["reason"],
                errors=problem.ctx["errors"],
                waiting_id=waiting_id,
            )
        ]
    )


@contextmanager
def _refused_in(argument: str) -> Iterator[None]:
    """Puts ``argument`` in front of the ``loc`` of each problem raised inside, since the call that takes it takes others too."""
    try:
        yield
    except InvalidCallError as refused:
        problems = refused.problems
    else:
        return
    raise InvalidCallError(
        problem.model_copy(update={"loc": (argument, *problem.loc)}) for problem in problems
    )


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
        InvalidCallError: The graph or the inputs are refused, or ``previous`` can't be loaded on these nodes. They are
            conductor's problems, those of the graph and of ``previous`` with that argument in front of their ``loc``.
    """
    metadata = metadata_type.validate_python(metadata)
    nodes = settings.nodes_for(metadata)
    with _refused_in("graph"):
        compiled = Graph.compile(graph, nodes)
        if compiled.problems:
            raise InvalidCallError(compiled.problems)
    run = compiled.with_inputs(inputs, max_items=max_items)
    if previous is None:
        return metadata, run
    with _refused_in("previous"):
        lent = settings.loaded(previous, metadata)
    return metadata, compiled.with_inputs(inputs, max_items=max_items, previous=lent)
