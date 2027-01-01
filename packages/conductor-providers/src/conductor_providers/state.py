"""The two JSON columns the worker keeps in a run's row, and what a reader is shown.

A row's ``state`` is ``RunState``: where the run is, how far it is, the replies queued while it runs, and a cancel
asked of it, with its reason. It grows with the graph's nodes, since the progress has one count per node, and not with
the run's calls or their values. So queuing an answer or asking a cancel writes only it and the row's ``status``,
though the read before the write fetches the whole row. A row's ``outcome`` is ``RunOutcome``: what waits for a
person, the failed calls the run went on without, and the outputs. It can be megabytes, so it is written only when what
it lists may have changed, and when the run stops. A checkpoint that finds no new question or failure writes
``state``, with the new progress, and leaves ``outcome`` as it is. A store keeps both as text. It never reads
``state``, which is the worker's own and may change in any release; it may read ``outcome``, as a ``RunOutcome``, which
is public.

The two columns describe one run, the one in the row's ``run``. So whatever writes a new ``outcome`` writes the
progress of the same run into ``state``, in the same ``update``.

Every change of a state is a method here that returns a new state, so a test can call it on a ``Run`` with no store
at all. Those that stop a run, ``cancelled_at_once``, ``ended_with``, ``stopped_at``, ``ended_at_once`` and ``failed``,
return a ``Stopped``: the state with the row's ``run`` and ``outcome`` to write with it, and the ``run_end`` a resume
call keeps. ``listed_waiting_ids`` reads only the waiting ids of a row's outcome, which a worker checks a queued
decline against.
``RunView`` is what a reader sees: the run's status, progress and outcome, without the worker's own bookkeeping. It is
made from a row with no I/O by ``RunView.of_row``.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Any, Literal, NamedTuple

from conductor import (
    PROBLEMS,
    InvalidCallError,
    Problem,
    Run,
    RunProgress,
    RunStatus,
    Waiting,
)
from conductor.events import RunEnd
from pydantic import MISSING, BaseModel, ConfigDict, Field, JsonValue
from pydantic_core import from_json

from conductor_providers.log import log
from conductor_providers.problems import raised_outside_a_node

if TYPE_CHECKING:
    # the row's module reads this one's types, so the row is named here for the type checker alone
    from conductor_providers.store import StoredRun

#: The cause of a run a cancel ended: conductor's own ``run_cancelled``, the cause ``run.cancel`` gives.
_RUN_CANCELLED = {kind.type: kind for kind in PROBLEMS}["run_cancelled"]


def reason_in(cancelled: Problem | None) -> str | None:
    """The reason a cancelled run's cause keeps in ``ctx.reason``; ``None`` when it has none.

    Args:
        cancelled: The run's ``cause``, a ``run_cancelled``.
    """
    reason = None if cancelled is None else cancelled.ctx.get("reason")
    return None if reason is None else str(reason)


class RunOutcome(BaseModel):
    """What waits in a run, what failed in it and what it gave, read without loading the run: a row's ``outcome``, as
    JSON.

    A host's store may read it, as ``RunOutcome.model_validate_json(changes["outcome"])`` in its ``update``, such as
    to note when each question started waiting. An ``update`` that gives no ``outcome`` leaves it as it is, so read it
    only when ``changes`` has it.

    It is written when the run is stored, when the run stops, when it takes an answer, by the first checkpoint of each
    resume call, and by a later checkpoint only when a call has asked, or failed and been skipped, since. So while the
    run is running, the row's ``outcome`` is what waits in the run's last checkpoint, whichever write it came with. How
    far the run is changes with every call, so it isn't here: ``RunView.of_row(row).progress`` gives it.

    Attributes:
        waiting: What waits for a person.
        outputs: The graph's outputs by name once the row's status is ``complete``; ``None`` until then.
        failed_calls: Why each call failed that the run went on without, as ``run.failed_calls`` lists them: those of
            nodes whose ``Policy`` says ``on_failure="skip"``. A ``complete`` run may have some. A row whose outcome has
            no such key reads as ``[]``.
    """

    waiting: list[Waiting]
    outputs: dict[str, object] | None
    failed_calls: list[Problem] = Field(default_factory=list[Problem])


def outcome_of(run: Run[Any], status: RunStatus) -> RunOutcome:
    """Returns the outcome of a run: what waits in it and, once its row says it is complete, its outputs.

    A row's status can differ from its run's: a run that completes or waits after a cancel was asked ends
    ``cancelled``, as does a run no worker holds that a cancel ends at once, and one given its queue as its
    resume call fails ends ``failed``. Its outputs show only once the row says ``complete``, so a reader never
    sees outputs beside another status.

    Args:
        run: The run.
        status: The status of the row the outcome is written with.

    Returns:
        Its outcome, each output written by its type as the run writes it.

    Raises:
        RunError: An output can't be written as JSON (``run_unwritable``).
    """
    outputs = from_json(run.outputs_to_json()) if status == "complete" else None
    return RunOutcome(waiting=run.waiting, outputs=outputs, failed_calls=run.failed_calls)


#: The outcome of a run that ends as its saved run can't be loaded. It isn't complete, so it has no outputs.
_NOTHING_WAITING = RunOutcome(waiting=[], outputs=None)


def _with_nothing_waiting(progress: RunProgress | None) -> RunProgress | None:
    """A row's ``progress`` with no question counted as waiting, as ``run.cancel().progress`` gives it. It goes
    with ``_NOTHING_WAITING``."""
    if progress is None:
        return None
    nodes = {
        name: count.model_copy(update={"waiting": 0}) for name, count in progress.nodes.items()
    }
    return progress.model_copy(update={"waiting": 0, "nodes": nodes})


class _WaitingId(BaseModel):
    """One entry of an outcome's ``waiting``, of which only the id is read."""

    id: str


class _ListedFailures(BaseModel):
    """An outcome's ``failed_calls``, read without the rest of the outcome."""

    failed_calls: list[Problem] = Field(default_factory=list[Problem])


class _ListedWaiting(BaseModel):
    """An outcome's ``waiting``, read for its ids alone, so a large outcome is read without checking each call."""

    waiting: list[_WaitingId]


def listed_waiting_ids(outcome: str) -> frozenset[str]:
    """The ids of the questions a row's outcome lists as waiting, read without the rest of the outcome.

    Args:
        outcome: A row's ``outcome``, as JSON.
    """
    return frozenset(each.id for each in _ListedWaiting.model_validate_json(outcome).waiting)


class QueuedAnswer(BaseModel):
    """An answer to one question of a running run, kept in the run's state until the run stops.

    It reads ``{"kind": "answer", "waiting_id": "approve~3fa2c0d1", "answer": true}``.

    Attributes:
        kind: ``"answer"``, which tells it from a ``QueuedDecline`` in the row's JSON. A key it doesn't have, such
            as a ``reason``, is refused, so a row written wrong fails when it is read.
        waiting_id: The question it answers, as the run's ``waiting`` lists it.
        answer: The answer, as the JSON data ``run.answer`` reads it from.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["answer"] = "answer"
    waiting_id: str
    answer: Any


class QueuedDecline(BaseModel):
    """A decline of one question of a running run, kept in the run's state until the run stops.

    It reads ``{"kind": "decline", "waiting_id": "approve~3fa2c0d1", "reason": "Over budget"}``.

    Attributes:
        kind: ``"decline"``, which tells it from a ``QueuedAnswer`` in the row's JSON. A key it doesn't have, such
            as an ``answer``, is refused, so a row written wrong fails when it is read.
        waiting_id: The question it declines, as the run's ``waiting`` lists it.
        reason: Why the person declined, as ``run.decline`` keeps it; ``None`` for no reason given.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["decline"] = "decline"
    waiting_id: str
    reason: str | None


class RunState(BaseModel):
    """Where a run is, and what was asked of it while it was running: a row's ``state``, as JSON.

    For a running run that one answer was sent to, it reads ``{"status": "running", "cause": null,
    "queued": [{"kind": "answer", "waiting_id": "approve~3fa2c0d1", "answer": true}], "refused": {},
    "cancel_asked": false, "cancel_reason": null, "progress": {"finished": 1, "waiting": 1, ...}}``.

    ``status`` and ``cause`` repeat the run's own, so a route reads them without loading a run that can be
    megabytes. Three values are the worker's own, which no saved run can hold: ``running``, while a worker resumes the
    run or is about to; ``failed`` with a cause of the worker's, when a resume call raised and returned no run; and
    ``cancelled``, since a cancel leaves the row's run as it stopped: complete, waiting, or with calls left to make
    (``ResumeSettings.loaded`` loads it cancelled).

    Attributes:
        status: ``running`` while a worker resumes the run or is about to; else the run's status as it was stored.
        cause: Why the run ended before it was complete; ``None`` for any other run.
        queued: The replies that came for the run's questions while it was running, one entry per reply, each to
            one waiting id, in the order they came. The run is given them when it stops.
        refused: By waiting id, the problems of the last answer or decline to that question, when the run refused
            it.
        cancel_asked: Whether someone asked the running run to stop. A cancel of a run that no worker holds, with
            nothing queued, asks nothing: it ends the run at once (``cancelled_at_once``).
        cancel_reason: Why the first cancel asked of the running run was asked, which the run's ``run_cancelled``
            keeps in ``ctx.reason`` once it ends; ``None`` for no reason given, and with no cancel asked. It is a
            field beside ``cancel_asked``, not one field for both, because a worker of 2.9.0 or earlier reads
            ``cancel_asked`` as a required ``bool`` and ignores this key, so a row of either release reads on the
            other. A row whose state has no such key reads as ``None``.
        progress: ``run.progress`` of the run in the row: how many calls of each node have an outcome, and how many
            there will be. ``None`` for a row conductor 2.x saved, which has it elsewhere, until the run's next
            checkpoint, stop or answer.
        max_items: The last item limit ``Worker.resume`` gave the run, which each resume call goes on with; ``None`` for
            no limit. With no such key, the run keeps the limit it was saved with.
    """

    status: RunStatus
    cause: Problem | None
    queued: list[Annotated[QueuedAnswer | QueuedDecline, Field(discriminator="kind")]]
    refused: dict[str, list[Problem]]
    cancel_asked: bool
    cancel_reason: str | None = None
    progress: RunProgress | None = None
    max_items: int | None | MISSING = MISSING

    @classmethod
    def new(cls, progress: RunProgress) -> RunState:
        """The state of a run just stored: running, since a worker is about to resume it, and nothing queued, refused
        or asked.

        Args:
            progress: The run's ``progress``.
        """
        return cls(
            status="running",
            cause=None,
            queued=[],
            refused={},
            cancel_asked=False,
            progress=progress,
        )

    @property
    def is_running(self) -> bool:
        """Whether a worker resumes the run, or is about to."""
        return self.status == "running"

    def is_held(self, lease_until: float | None) -> bool:
        """Whether a run in this state is held, given its row's ``lease_until``: running, with no lease at all, so no
        worker takes it until the host admits it.

        In a host's SQL it is ``status = 'running' AND lease_until IS NULL``, since a row's ``status`` is its state's.
        """
        return self.is_running and lease_until is None

    def running(self) -> RunState:
        """This state with the run running again, for a worker to resume."""
        return self.model_copy(update={"status": "running", "cause": None})

    def with_max_items(self, max_items: int | None) -> RunState:
        """This state with a new item limit for the run to go on with."""
        return self.model_copy(update={"max_items": max_items})

    def with_progress(self, progress: RunProgress) -> RunState:
        """This state beside a row's new ``run``, whose progress is ``progress``."""
        return self.model_copy(update={"progress": progress})

    def with_queued(
        self,
        answers: Mapping[str, JsonValue] = MappingProxyType({}),
        /,
        *,
        declines: Mapping[str, str | None] = MappingProxyType({}),
    ) -> RunState:
        """This state with more replies queued after what was queued before: one per answer, then one per decline.

        What is queued is the JSON data the run will be given, which the worker makes first: the answers by
        ``graph.answers_as_json``, and the reasons as ``run.decline`` keeps them. Each refuses what the run would
        refuse without its question, such as a value JSON can't write.

        Args:
            answers: Answers by waiting id, as ``graph.answers_as_json`` returns them.
            declines: Reasons by waiting id, each as text, or ``None``.
        """
        added = [
            *(QueuedAnswer(waiting_id=key, answer=value) for key, value in answers.items()),
            *(QueuedDecline(waiting_id=key, reason=reason) for key, reason in declines.items()),
        ]
        return self.model_copy(update={"queued": [*self.queued, *added]})

    @property
    def declined_first(self) -> set[str]:
        """The waiting ids whose first queued reply is a decline: the declines the run takes once it stops, if their
        questions wait then. A reply after the first to one question is refused, as ``_stopped`` says."""
        first: dict[str, QueuedAnswer | QueuedDecline] = {}
        for reply in self.queued:
            first.setdefault(reply.waiting_id, reply)
        return {key for key, reply in first.items() if isinstance(reply, QueuedDecline)}

    def asked_to_stop(self, reason: str | None) -> RunState:
        """This state with a cancel asked, for ``reason``.

        Args:
            reason: Why the cancel is asked, as text; ``None`` for none.
        """
        return self.model_copy(
            update={"cancel_asked": True, "cancel_reason": self._first_reason(reason)}
        )

    def cancelled_at_once(self, reason: str | None, outcome: str) -> Stopped:
        """This state once a run that no worker holds, with nothing queued, is cancelled: ``cancelled`` at once,
        with conductor's ``run_cancelled``, which keeps ``reason`` in ``ctx.reason``.

        That is a waiting run, one that ended early, a held one, which the host stored to start later, or a running
        one free for any worker to take. There is no resume call to stop, and none is made.

        Args:
            reason: Why the run is cancelled; ``None`` for none.
            outcome: The row's ``outcome``, as JSON. The run isn't loaded, so its failed calls are read from here.

        Returns:
            What the row takes: its ``run`` is left as it is, and nothing waits in its outcome.
        """
        # a row that takes a cancel at once queues nothing, so no cancel is pending here; the first reason is read
        # all the same, so the rule holds wherever a cancel ends a run
        state = self.model_copy(
            update={
                "status": "cancelled",
                "cause": _RUN_CANCELLED(reason=self._first_reason(reason)),
                "cancel_asked": False,
                "cancel_reason": None,
                "progress": _with_nothing_waiting(self.progress),
            }
        )
        failed_calls = _ListedFailures.model_validate_json(outcome).failed_calls
        return Stopped(
            state, None, RunOutcome(waiting=[], outputs=None, failed_calls=failed_calls), None
        )

    def _first_reason(self, reason: str | None) -> str | None:
        """The reason a cancel for ``reason`` is kept with: the pending cancel's, when one is pending.

        The first cancel wins, as the first reply to a question does (``declined_first``): a host that asks again,
        with another reason or none, doesn't change why the run was cancelled.
        """
        return self.cancel_reason if self.cancel_asked else reason

    def answered(self, waiting_ids: Collection[str]) -> RunState:
        """This state once the run took answers to some questions: nothing is refused for them any more.

        Args:
            waiting_ids: The waiting ids the run took answers to.

        Returns:
            The state without them in ``refused``.
        """
        refused = {key: value for key, value in self.refused.items() if key not in waiting_ids}
        return self.model_copy(update={"refused": refused})

    def ended_with(self, end: RunEnd, saved: str) -> Stopped:
        """This state once a resume call ends on its own, given what was queued meanwhile, as ``_stopped`` says.

        Args:
            end: The resume call's own ``run_end``, which carries the run it returned.
            saved: That run, as JSON.

        Returns:
            What the row takes, with the ``run_end`` the call keeps.
        """
        return self._stopped(end.run, saved, None, end)

    def stopped_at(self, checkpoint: Run[Any]) -> Stopped:
        """This state once the worker stopped a resume call, for a cancel or for a decline of a question that waits,
        given what was queued meanwhile, as ``_stopped`` says.

        Args:
            checkpoint: The call's last checkpoint, which the row has: a run going on, with every call's outcome.

        Returns:
            What the row takes. A call the worker stopped has no ``run_end`` of its own.
        """
        return self._stopped(checkpoint, None, None, None)

    def ended_at_once(self, run: Run[Any]) -> Stopped:
        """This state once a run that no worker holds stops outside any resume call, as a decline ends it.

        Args:
            run: The run as the call left it, such as one that took a decline.

        Returns:
            What the row takes; there is no call, so no call's ``run_end``.
        """
        return self._stopped(run, run.to_json(), None, None)

    def failed(self, cause: Problem, run: Run[Any] | None, saved: str | None) -> Stopped:
        """This state once a resume call raised, or conductor refused it.

        The run is the last one the call has: its last checkpoint, which the row has, or the run as it ended, when the
        host's context raised as it closed. It is given what was queued meanwhile, as ``_stopped`` says.
        When the row's run can't be loaded, there is no run to give the queue to, so each queued reply is refused
        with ``cause``, in ``refused`` by its waiting id. A cancel asked ends the run ``cancelled`` even so: the host's
        code may raise every time, and a run kept for another try would never end.

        Args:
            cause: Why the resume call failed.
            run: The last run the call has, or ``None`` when the row's couldn't be loaded.
            saved: ``run`` as JSON when the row doesn't have it yet; ``None`` when it does.

        Returns:
            What the row takes: ``run`` is ``None`` to keep the row's.
        """
        if run is None:
            refused = {**self.refused, **{reply.waiting_id: [cause] for reply in self.queued}}
            unloaded = self.model_copy(update={"queued": [], "refused": refused})
            return unloaded._stopped(None, None, cause, None)
        return self._stopped(run, saved, cause, None)

    def _stopped(
        self,
        run: Run[Any] | None,
        saved: str | None,
        cause: Problem | None,
        call_end: RunEnd | None,
    ) -> Stopped:
        """This state once the run has stopped, given what was queued meanwhile, in the order it came.

        ``python -m conductor.about answers-and-declines`` has the queue's rules. A reply whose check raises
        something other than a refusal is logged and refused as ``raised_outside_a_node``.
        So a row that stops never holds a queue, and never a cancel asked.

        A run that takes a decline has ended for good: it is ``declined``, and a reply queued after the decline is
        refused, as the run refuses it. No decline is queued behind a cancel (``HostWrites.decline``), so a decline here
        was sent before any cancel asked, and the first of the two wins.

        Else a cancel asked wins: the run ends ``cancelled`` here, for good, its ``run_cancelled`` keeping the
        cancel's reason. Every answer it took is kept, whether it came before the cancel or after it, and however the
        call ended: it heard the cancel, or it ended ``waiting``, complete or early, or raised, first. No resume call
        is made only to end it. The cancel came before the run's end was written, so the run ends as the cancel's
        answer said it would: another worker hears a cancel only at its next checkpoint or lease renewal. The row's
        ``run`` keeps every call's outcome, for a new run to reuse.

        Else a call that raised leaves the run ``failed`` with ``cause``. An answer to a question the run asked after
        its last checkpoint is then refused as ``not_waiting``, and that question waits again on the next resume.

        Else a run that takes any answer is running again, for the worker to resume at once. So is a run whose call
        the worker stopped for a decline the run then refuses, such as one whose id is out of date: it never ended. A
        node call that read the stop event and stopped is made again by the next resume call.

        The row shows the outcome of the run it keeps, the one given the queue, so a question the run took an answer
        to never shows as waiting, also while the run is running again. A run that couldn't be loaded shows nothing
        waiting, and keeps the row's progress.

        Args:
            run: The run that stopped; ``None`` when the row's run couldn't be loaded, for ``failed``.
            saved: ``run`` as JSON when the row doesn't keep it yet; ``None`` when it does.
            cause: Why the resume call raised; ``None`` for one that didn't.
            call_end: The resume call's own ``run_end``; ``None`` for no call, one that failed, or one the worker
                stopped.

        Returns:
            What the row takes.
        """
        given, taken, refused = run, False, self.refused
        if given is not None:
            given, taken, refused = _given_to(given, self.queued, refused)
        status: RunStatus
        if given is not None and given.status == "declined":
            status, why = given.status, given.cause
        elif self.cancel_asked:
            status, why = "cancelled", _RUN_CANCELLED(reason=self.cancel_reason)
        elif cause is not None or given is None:
            status, why = "failed", cause
        elif taken:
            status, why = "running", None
        else:
            status, why = given.status, given.cause
        if given is None:
            outcome, progress = _NOTHING_WAITING, _with_nothing_waiting(self.progress)
        else:
            shown = given.cancel() if status == "cancelled" else given
            outcome, progress = outcome_of(shown, status), shown.progress
            saved = given.to_json() if taken else saved
        state = self.model_copy(
            update={
                "status": status,
                "cause": why,
                "queued": [],
                "refused": refused,
                "cancel_asked": False,
                "cancel_reason": None,
                "progress": progress,
            }
        )
        return Stopped(state, saved, outcome, call_end)


class Stopped(NamedTuple):
    """What a run's row takes once its run stops, or a resume call ends with the run going on.

    Attributes:
        state: The row's new state.
        run: The row's new ``run``, as JSON; ``None`` to keep the row's.
        outcome: The row's new outcome; ``None`` to keep the row's, as for a run handed back.
        call_end: The ``run_end`` of the resume call that ended, which the write appends when the run goes on, or
            stops as the call ended; a run that stops otherwise gets its state's own. ``None`` for no call, a call that failed, and one the worker
            stopped.
    """

    state: RunState
    run: str | None
    outcome: RunOutcome | None
    call_end: RunEnd | None


def _given_to(
    run: Run[Any], replies: list[QueuedAnswer | QueuedDecline], refused: dict[str, list[Problem]]
) -> tuple[Run[Any], bool, dict[str, list[Problem]]]:
    """``run`` once it is given ``replies``, in the order they came.

    Args:
        run: The run to give them to.
        replies: Replies queued for it.
        refused: The problems of the replies refused so far, by waiting id; a copy is changed.

    Returns:
        The run given them, whether it took any of them, and ``refused`` with what it refused.
    """
    given, taken, refused = run, False, dict(refused)
    for reply in replies:
        try:
            given = (
                given.decline(reply.waiting_id, reason=reply.reason)
                if isinstance(reply, QueuedDecline)
                else given.answer(reply.waiting_id, reply.answer)
            )
        except InvalidCallError as error:
            refused[reply.waiting_id] = error.problems
        except Exception as error:
            log.exception(
                "the answer or decline queued for %s could not be checked", reply.waiting_id
            )
            refused[reply.waiting_id] = [raised_outside_a_node(error=type(error).__name__)]
        else:
            taken = True
            refused.pop(reply.waiting_id, None)
    return given, taken, refused


class RunView(RunOutcome):
    """A run as a reader sees it, as of its row's last write, read without loading the run.

    ``Worker.read`` gives it, and every route under ``/runs`` but the events route answers with it, so an action
    answers with the run as it wrote it. It shows only what a reader needs: the replies a running run has queued, and a cancel asked of it, are the worker's own business and aren't shown.

    Attributes:
        id: The run's id.
        metadata: The run's metadata, as the JSON object the row keeps: what the host gave when the run started,
            written by alias. The worker reads it back by its ``metadata_type`` for the host's own code.
        status: Where the run is: ``running`` while a worker resumes it or is about to, or while it is held (see
            ``admitted``), ``waiting`` for answers,
            ``complete``, how it ended early (``failed``, ``stopped``, ``timed_out``), which ``Worker.resume`` goes
            on from, or how it was ended for good (``cancelled``, or ``declined`` by a person).
        cause: Why the run ended early, was cancelled or was declined; ``None`` while it runs, waits or once complete.
        progress: How many calls of each node have an outcome, and how many there will be, as ``run.progress``
            says it, as of the same run as ``waiting``. ``None`` for a run conductor 2.x saved, until
            its next checkpoint, stop or answer.
        waiting: What waits for a person, as of when the run last stopped, its last checkpoint while it runs, or an
            answer it took while no worker held it, which drops the answered question at once. An answer queued for a
            worker changes it only when the run stops again. Each ``id`` is what ``Worker.answer`` takes. When the
            worker raised while resuming the run, what waits in the run's last checkpoint.
        outputs: The graph's outputs by name once the run is complete, each as its type writes it (a table as its
            columns); ``None`` until then.
        failed_calls: Why each call failed that the run went on without, as of the same run as ``waiting``.
        refused: By waiting id, the problems of the last answer or decline sent to that question while the run
            was running, when the run refused it once it stopped.
        admitted: ``False`` for a held run: one stored under the worker's ``hold_runs``, which no worker takes
            until the host admits it. ``True`` for every other run.
    """

    progress: RunProgress | None
    id: str
    metadata: dict[str, object]
    status: RunStatus
    cause: Problem | None
    refused: dict[str, list[Problem]]
    admitted: bool = True

    @classmethod
    def of_row(cls, stored: StoredRun) -> RunView:
        """The run in the row ``stored`` as a reader sees it, from its state, its outcome and its metadata.

        It is plain, sync Python and does no I/O. ``Worker.read`` and every action of the worker answer with it, so a
        host that reads a row from its own table, such as in a sync route, gets the same view, with the run's
        ``cause`` and ``admitted``, and never reads the worker's own ``state``.

        It reads five columns: ``id``, ``metadata``, ``state``, ``outcome`` and ``lease_until``. So a host that lists
        many runs may leave ``graph`` and ``run``, which can be megabytes, out of its query, and give ``""`` for each.

        Args:
            stored: The run's row as read.

        Returns:
            The run's view.

        Raises:
            ValidationError: The row's ``state`` or ``outcome`` can't be read, or its ``metadata`` isn't a JSON
                object.
        """
        state = RunState.model_validate_json(stored.state)
        outcome = RunOutcome.model_validate_json(stored.outcome)
        return cls(
            id=stored.id,
            metadata=from_json(stored.metadata),
            status=state.status,
            cause=state.cause,
            waiting=outcome.waiting,
            outputs=outcome.outputs,
            failed_calls=outcome.failed_calls,
            progress=state.progress,
            refused=state.refused,
            admitted=not state.is_held(stored.lease_until),
        )
