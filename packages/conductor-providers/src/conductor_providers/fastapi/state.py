"""The two JSON columns the worker keeps in a run's row, and what a reader is shown.

A row's ``state`` is ``RunState``: where the run is, the replies queued while it runs, and a cancel asked of it,
with its reason. It is small however large the run is. So queuing an answer or asking a cancel writes only it and
the row's ``status``, though the read before the write fetches the whole row. A row's ``outcome`` is ``RunOutcome``:
what waits for a person, the outputs, and how far the run is. It can be megabytes, so it is written only when the
run stops and with each checkpoint. A store keeps both as text. It never reads ``state``, which is the worker's own
and may change in any release; it may read ``outcome``, as a ``RunOutcome``, which is public.

Every change of a state is a method here that returns a new state, so a test can call it on a ``Run`` with no store
at all. Those that stop a run, ``ended_with``, ``stopped_at``, ``ended_at_once`` and ``failed``, return a ``Stopped``:
the state with the row's ``run`` and ``outcome`` to write with it, and the ``run_end`` a resume call keeps.
``listed_waiting_ids``
reads only the waiting ids of a row's outcome, which a worker checks a queued decline against.
``RunView`` is what a reader sees: the run's status and outcome, without the worker's own bookkeeping, made from a
row with no I/O by ``RunView.of_row``.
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
from pydantic import BaseModel, ConfigDict, Field, JsonValue
from pydantic_core import from_json

from conductor_providers.fastapi.log import log
from conductor_providers.fastapi.problems import raised_outside_a_node

if TYPE_CHECKING:
    # the row's module reads this one's types, so the row is named here for the type checker alone
    from conductor_providers.fastapi.store import StoredRun

#: The cause of a run a cancel ended: conductor's own ``run_cancelled``, the cause ``run.with_cancel`` gives.
_RUN_CANCELLED = {kind.code: kind for kind in PROBLEMS}["run_cancelled"]


class RunOutcome(BaseModel):
    """What a reader gets of a run without loading it: a row's ``outcome``, as JSON.

    A host's store may read it, as ``RunOutcome.model_validate_json(changes["outcome"])`` in its ``update``, such as
    to note when each question started waiting.

    ``of`` makes every one the worker writes: when the run stops, and with each checkpoint while it runs, through
    ``outcome_at_checkpoint``. So while the run is running, it is the run as of its last checkpoint, as a running row
    shows it.

    Attributes:
        waiting: What waits for a person.
        outputs: The graph's outputs by name once the row's status is ``complete``; ``None`` until then.
        progress: ``run.progress``: how many calls of each node have an outcome, and how many there will be. A run
            that can't be loaded keeps what its row had, so it is ``None`` only where the row's was.
    """

    waiting: list[Waiting]
    outputs: dict[str, object] | None
    progress: RunProgress | None

    @classmethod
    def of(cls, run: Run[Any], status: RunStatus) -> RunOutcome:
        """The outcome of a run: what waits in it, its progress and, once its row says it is complete, its outputs.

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
            InvalidCallError: An output can't be written as JSON (``run_unwritable``).
        """
        outputs = from_json(run.outputs_to_json()) if status == "complete" else None
        return cls(waiting=run.waiting, outputs=outputs, progress=run.progress)


def outcome_with_nothing_waiting(outcome: str) -> RunOutcome:
    """The outcome of a run that ends with nothing waiting and isn't loaded, from the row's own: one a cancel ends at
    once, and one whose saved run can't be loaded.

    It is the row's outcome with no question left in ``waiting`` and none counted in ``progress``, as ``RunOutcome.of``
    gives it for ``run.with_cancel()``. The questions are dropped unread, since each carries its inputs and there can
    be many.

    Args:
        outcome: The row's ``outcome``, as JSON.
    """
    kept = RunOutcome.model_validate({**from_json(outcome), "waiting": []})
    if (progress := kept.progress) is None:
        return kept
    nodes = {
        name: count.model_copy(update={"waiting": 0}) for name, count in progress.nodes.items()
    }
    return kept.model_copy(
        update={"progress": progress.model_copy(update={"waiting": 0, "nodes": nodes})}
    )


def outcome_at_checkpoint(checkpoint: Run[Any], last: RunOutcome | None) -> RunOutcome:
    """``RunOutcome.of(checkpoint, "running")``, reusing what waits in ``last`` while no call has asked since.

    A checkpoint can come after every outcome (``checkpoint_every=0``), and ``run.waiting`` is costly: each call in it
    carries its inputs, rebuilt from the outcomes upstream, so it can be far larger than the run itself. Within one
    resume call what waits only grows: a run is given answers and declines only between resume calls, and a waiting
    call keeps its outcome until then. So while the checkpoint's ``progress.waiting`` equals ``last``'s, what waits in
    it is what waits in ``last``, and only the progress is new.

    Args:
        checkpoint: The run as the checkpoint saves it.
        last: The outcome written with the last checkpoint of the same resume call; ``None`` for its first. Never
            the row's outcome from before the call, which the run's last stop wrote.

    Returns:
        The outcome to write with the checkpoint.
    """
    progress = checkpoint.progress
    if last is not None and last.progress is not None and last.progress.waiting == progress.waiting:
        return last.model_copy(update={"progress": progress})
    return RunOutcome.of(checkpoint, "running")


class _WaitingId(BaseModel):
    """One entry of an outcome's ``waiting``, of which only the id is read."""

    id: str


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
        answer: The answer, as the JSON data ``run.with_answers`` reads it from.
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
        reason: Why the person declined, as ``run.with_decline`` keeps it; ``None`` for no reason given.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["decline"] = "decline"
    waiting_id: str
    reason: str | None


class RunState(BaseModel):
    """Where a run is, and what was asked of it while it was running: a row's ``state``, as JSON.

    For a running run that one answer was sent to, it reads ``{"status": "running", "cause": null,
    "queued": [{"kind": "answer", "waiting_id": "approve~3fa2c0d1", "answer": true}], "refused": {},
    "cancel_asked": false, "cancel_reason": null}``.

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
    """

    status: RunStatus
    cause: Problem | None
    queued: list[Annotated[QueuedAnswer | QueuedDecline, Field(discriminator="kind")]]
    refused: dict[str, list[Problem]]
    cancel_asked: bool
    cancel_reason: str | None = None

    @classmethod
    def new(cls) -> RunState:
        """The state of a run just stored: running, since a worker is about to resume it, and nothing queued, refused
        or asked."""
        return cls(status="running", cause=None, queued=[], refused={}, cancel_asked=False)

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

    def with_queued(
        self,
        answers: Mapping[str, JsonValue] = MappingProxyType({}),
        /,
        *,
        declines: Mapping[str, str | None] = MappingProxyType({}),
    ) -> RunState:
        """This state with more replies queued after what was queued before: one per answer, then one per decline.

        What is queued is the JSON data the run will be given, which the worker makes first: the answers by
        ``graph.answers_as_json``, and the reasons by ``Run.declines_as_json``. Each refuses what the run would
        refuse without its question, such as a value JSON can't write.

        Args:
            answers: Answers by waiting id, as ``graph.answers_as_json`` returns them.
            declines: Reasons by waiting id, as ``Run.declines_as_json`` returns them.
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
            reason: Why the cancel is asked, as ``Run.reason_as_json`` returns it; ``None`` for none.
        """
        return self.model_copy(
            update={"cancel_asked": True, "cancel_reason": self._first_reason(reason)}
        )

    def cancelled_at_once(self, reason: str | None) -> RunState:
        """This state once a run that no worker holds, with nothing queued, is cancelled: ``cancelled`` at once,
        with conductor's ``run_cancelled``, which keeps ``reason`` in ``ctx.reason``.

        That is a waiting run, a held one, which the host stored to start later, or a running one free for any worker
        to take. There is no resume call to stop, and none is made. The row's ``run`` is left as it is, and its
        ``outcome`` becomes ``outcome_with_nothing_waiting``.
        """
        # a row that takes a cancel at once queues nothing, so no cancel is pending here; the first reason is read
        # all the same, so the rule holds wherever a cancel ends a run
        return self.model_copy(
            update={
                "status": "cancelled",
                "cause": _RUN_CANCELLED(reason=self._first_reason(reason)),
                "cancel_asked": False,
                "cancel_reason": None,
            }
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

    def failed(self, cause: Problem, run: Run[Any] | None, outcome: str) -> Stopped:
        """This state once a resume call raised, or conductor refused it, so it returned no run.

        The run as the row has it, its last checkpoint, is given what was queued meanwhile, as ``_stopped`` says.
        When the row's run can't be loaded, there is no run to give the queue to, so each queued reply is refused
        with ``cause``, in ``refused`` by its waiting id. A cancel asked ends the run ``cancelled`` even so: the host's
        code may raise every time, and a run kept for another try would never end.

        Args:
            cause: Why the resume call failed.
            run: The run as the row has it, or ``None`` when it couldn't be loaded.
            outcome: The row's outcome, as JSON, whose progress a run that couldn't be loaded keeps.

        Returns:
            What the row takes: ``run`` is ``None`` to keep the row's, and the outcome has nothing waiting when the
            run couldn't be loaded.
        """
        if run is None:
            refused = {**self.refused, **{reply.waiting_id: [cause] for reply in self.queued}}
            stopped = self.model_copy(update={"queued": [], "refused": refused})._stopped(
                None, None, cause, None
            )
            return stopped._replace(outcome=outcome_with_nothing_waiting(outcome))
        return self._stopped(run, None, cause, None)

    def _stopped(
        self,
        run: Run[Any] | None,
        saved: str | None,
        cause: Problem | None,
        call_end: RunEnd | None,
    ) -> Stopped:
        """This state once the run has stopped, given what was queued meanwhile, in the order it came.

        ``python -m conductor.about answers-and-declines`` has the queue's rules. A reply whose check raises
        something other than a refusal (a fault in a host's type) is logged and refused as ``raised_outside_a_node``.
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
        to never shows as waiting, also while the run is running again.

        Args:
            run: The run that stopped; ``None`` when the row's run couldn't be loaded, for ``failed``.
            saved: ``run`` as JSON when the row doesn't keep it yet; ``None`` when it does.
            cause: Why the resume call raised; ``None`` for one that didn't.
            call_end: The resume call's own ``run_end``; ``None`` for no call, one that failed, or one the worker
                stopped.

        Returns:
            What the row takes: no outcome for no run, which ``failed`` makes from the row's.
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
        state = self.model_copy(
            update={
                "status": status,
                "cause": why,
                "queued": [],
                "refused": refused,
                "cancel_asked": False,
                "cancel_reason": None,
            }
        )
        if given is None:
            return Stopped(state, None, None, call_end)
        written = given.to_json() if taken else saved
        shown = given.with_cancel() if status == "cancelled" else given
        return Stopped(state, written, RunOutcome.of(shown, status), call_end)


class Stopped(NamedTuple):
    """What a run's row takes once its run stops, or a resume call ends with the run going on.

    Attributes:
        state: The row's new state.
        run: The row's new ``run``, as JSON; ``None`` to keep the row's.
        outcome: The row's new outcome; ``None`` to keep the row's, as for a run handed back.
        call_end: The ``run_end`` of the resume call that ended, which the write appends when the run goes on; a
            run that stops gets its state's own. ``None`` for no call, a call that failed, and one the worker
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
                given.with_decline(reply.waiting_id, reason=reply.reason)
                if isinstance(reply, QueuedDecline)
                else given.with_answers(reply.waiting_id, reply.answer)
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
    """A run as a reader sees it, as of the last write of its outcome, read without loading the run.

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
        waiting: What waits for a person, as of the last write of the run's outcome: when the run last stopped, its
            last checkpoint while it runs, or an answer it took while no worker held it, which drops the answered
            question at once. An answer queued for a worker changes it only when the run stops again. Each ``id`` is
            what ``Worker.answer`` takes. When the worker raised while resuming the run, what waits in the run's last
            checkpoint.
        outputs: The graph's outputs by name once the run is complete, each as its type writes it (a table as its
            columns); ``None`` until then.
        progress: How many calls of each node have an outcome, and how many there will be, as ``run.progress``
            says it, as of the same write as ``waiting``.
        refused: By waiting id, the problems of the last answer or decline sent to that question while the run
            was running, when the run refused it once it stopped.
        admitted: ``False`` for a held run: one the host stored with ``start=False``, which no worker takes until
            the host admits it. ``True`` for every other run (provisional).
    """

    id: str
    metadata: dict[str, object]
    status: RunStatus
    cause: Problem | None
    refused: dict[str, list[Problem]]
    admitted: bool = True

    @classmethod
    def of_row(cls, stored: StoredRun) -> RunView:
        """The run in the row ``stored`` as a reader sees it, from its state, its outcome and its metadata (provisional).

        It is plain, sync Python and does no I/O. ``Worker.read`` and every action of the worker answer with it, so a
        host that reads a row from its own table, such as in a sync route, gets the same view, with the run's
        ``cause`` and ``admitted``, and never reads the worker's own ``state``.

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
            progress=outcome.progress,
            refused=state.refused,
            admitted=not state.is_held(stored.lease_until),
        )
