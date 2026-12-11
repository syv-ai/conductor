"""The two JSON columns the worker keeps in a run's row, and what a reader is shown.

A row's ``state`` is ``RunState``: where the run is, the replies queued while it runs, and a cancel asked of it. It is
small however large the run is. So queuing an answer or asking a cancel writes only it and the row's ``status``,
though the read before the write fetches the whole row. A row's ``outcome`` is ``RunOutcome``: what waits for a
person, the outputs, and how far the run is. It can be megabytes, so it is written only when the run stops and with
each checkpoint. A store keeps both as text. It never reads ``state``, which is the worker's own and may change in any
release; it may read ``outcome``, as a ``RunOutcome``, which is public.

Every change of a state is a method here that returns a new state, so a test can call it on a ``Run`` with no store
at all. The two that take a run, ``ended_with`` and ``failed``, also return the row's ``run`` and ``outcome`` to write
with it.
``RunView`` is what a reader sees: the run's status and outcome, without the worker's own bookkeeping, made from a
row with no I/O by ``RunView.of_row``.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Any, Literal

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

#: The cause of a run a cancel ended: conductor's own ``run_cancelled``, the cause ``run.stream(cancel=)`` gives.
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
        progress: ``run.progress``: how many calls of each node have an outcome, and how many there will be. ``None``
            for a run whose row couldn't be read as a run.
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
    "cancel_asked": false, "queued_before_cancel": 0}``.

    ``status`` and ``cause`` repeat the run's own, so a route reads them without loading a run that can be
    megabytes. Three values are the worker's own, which no saved run can hold: ``running``, while a worker resumes the
    run or is about to; ``failed`` with a cause of the worker's, when a resume call raised and returned no run; and
    ``cancelled`` over a run that completed, waits, or is held or free with nothing queued: a cancel ended it without
    a resume call that heard it (see ``ended_with`` and ``cancelled_at_once``).

    Attributes:
        status: ``running`` while a worker resumes the run or is about to; else the run's status as it was stored.
        cause: Why the run ended early; ``None`` for a running run, and for one that didn't end early.
        queued: The replies that came for the run's questions while it was running, one entry per reply, each to
            one waiting id, in the order they came. The run is given them when it stops.
        refused: By waiting id, the problems of the last answer or decline to that question, when the run refused
            it.
        cancel_asked: Whether someone asked the running run to stop. A cancel of a run that no worker holds, with
            nothing queued, asks nothing: it ends the run at once (``cancelled_at_once``).
        queued_before_cancel: How many of ``queued`` came before the cancel asked, so an answer queued before a
            cancel doesn't undo it, while one queued after it resumes the cancelled run (see ``_stopped``). ``0`` with no cancel asked,
            and in a row an earlier release wrote.
    """

    status: RunStatus
    cause: Problem | None
    queued: list[Annotated[QueuedAnswer | QueuedDecline, Field(discriminator="kind")]]
    refused: dict[str, list[Problem]]
    cancel_asked: bool
    queued_before_cancel: int = 0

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

    def asked_to_stop(self) -> RunState:
        """This state with a cancel asked, after the replies queued so far."""
        return self.model_copy(
            update={"cancel_asked": True, "queued_before_cancel": len(self.queued)}
        )

    def cancelled_at_once(self) -> RunState:
        """This state once a run that no worker holds, with nothing queued, is cancelled: ``cancelled`` at once,
        with conductor's ``run_cancelled``.

        That is a waiting run, a held one, which the host stored to start later, or a running one free for any worker
        to take. There is no resume call to stop, and none is made. Its run is left as it is: as it stopped, or as the
        checkpoint or the answer that left it free wrote it, so a ``resume`` goes on from it. Its questions still
        wait, and take an answer or a decline as a cancelled run's do.
        """
        return self.model_copy(
            update={
                "status": "cancelled",
                "cause": _RUN_CANCELLED(),
                "cancel_asked": False,
                "queued_before_cancel": 0,
            }
        )

    def answered(self, waiting_ids: Collection[str]) -> RunState:
        """This state once the run took answers to some questions: nothing is refused for them any more.

        Args:
            waiting_ids: The waiting ids the run took answers to.

        Returns:
            The state without them in ``refused``.
        """
        refused = {key: value for key, value in self.refused.items() if key not in waiting_ids}
        return self.model_copy(update={"refused": refused})

    def ended_with(
        self, run: Run[Any], saved: str, call_end: RunEnd | None = None
    ) -> tuple[RunState, str | None, RunOutcome, RunEnd | None]:
        """This state once a resume call ends, or a run that isn't running takes a person's decline.

        The run is given what was queued meanwhile, as ``_stopped`` says. A call a queued decline stopped, which the
        run then refused, keeps no ``run_end``: the run goes on, as after a hand-back, and nobody cancelled it.

        Args:
            run: The run the resume call returned, or the run that took the decline.
            saved: ``run``, as JSON.
            call_end: The resume call's own ``run_end``; ``None`` for a decline taken outside a resume call.

        Returns:
            The new state, the row's ``run`` (as JSON) and ``outcome`` to write with it, and the ``run_end`` the
            call keeps, which the write appends if the run goes on.
        """
        state, written, outcome = self._stopped(run, saved, None)
        return state, written, outcome, None if self._stopped_with_no_cancel(run) else call_end

    def failed(
        self, cause: Problem, run: Run[Any] | None
    ) -> tuple[RunState, str | None, RunOutcome]:
        """This state once a resume call raised, or conductor refused it, so it returned no run.

        The run as the row has it, its last checkpoint, is given what was queued meanwhile, as ``_stopped`` says.
        When the row's run can't be loaded, there is no run to give the queue to, so each queued reply is refused
        with ``cause``, in ``refused`` by its waiting id.

        Args:
            cause: Why the resume call failed.
            run: The run as the row has it, or ``None`` when it couldn't be loaded.

        Returns:
            The new state, the row's ``run`` (as JSON) to write with it, ``None`` to keep the row's, and its
            ``outcome``, with nothing waiting when the run couldn't be loaded.
        """
        if run is None:
            refused = {**self.refused, **{reply.waiting_id: [cause] for reply in self.queued}}
            return self.model_copy(update={"queued": [], "refused": refused})._stopped(
                None, None, cause
            )
        return self._stopped(run, None, cause)

    def _stopped(
        self, run: Run[Any] | None, saved: str | None, cause: Problem | None
    ) -> tuple[RunState, str | None, RunOutcome]:
        """This state once the run has stopped, given what was queued meanwhile, in the order it came.

        ``python -m conductor.about answers-and-declines`` has the queue's rules. A reply whose check raises
        something other than a refusal (a fault in a host's type) is logged and refused as ``raised_outside_a_node``.
        So a row that stops never holds a queue.

        A run that takes a decline has ended for good: it is ``declined``, and a reply queued after the decline is
        refused, as the run refuses it. Else a call that raised leaves the run ``failed`` with ``cause``. An answer
        to a question the run asked after its last checkpoint is then refused as ``not_waiting``, and that question
        waits again on the next resume.

        Else a run that takes any answer is running again, for the worker to resume at once. So is a run whose call a
        queued decline stopped, when the run then refuses the decline, such as one whose id is out of date: no cancel
        was asked, so it goes on as if the decline had never come. A cancel the run ended on is cleared when every
        answer it took was queued after the cancel, so those answers resume the cancelled run; one queued after an
        answer the run took wins, and the run ends ``cancelled`` here, with that answer kept. A cancel the run didn't
        end on stays asked, and ends the next resume call before any node call. A run that ends ``waiting`` or
        completes with a cancel asked ends ``cancelled`` here, as a cancel of a waiting run that no worker holds
        does, so no resume call is made only to end it. The cancel came before the run's end was
        written, so the run ends as the cancel's answer said it would, even though its last calls were made: another
        worker hears a cancel only at its next checkpoint or lease renewal. Its questions still wait, and every
        call's outcome is kept, so a resume makes no call and completes a run that completed. Like any row that isn't
        complete, it shows no outputs until then. A run that ended early keeps how it ended, and any other cancel is
        cleared.

        The row shows the outcome of the run it keeps, the one given the queue, so a question the run took an answer
        to never shows as waiting, also while the run is running again.

        Args:
            run: The run that stopped; ``None`` when the row's run couldn't be loaded, for ``failed``.
            saved: ``run`` as JSON when the row doesn't keep it yet; ``None`` when it does.
            cause: Why the resume call raised; ``None`` for one that didn't.

        Returns:
            The new state, the row's ``run`` (as JSON) to write with it, ``None`` to keep the row's, and its
            ``outcome``.
        """
        before_cancel = self.queued_before_cancel if self.cancel_asked else 0
        given, taken_before_cancel, refused = run, False, dict(self.refused)
        taken = False
        if given is not None:
            given, taken_before_cancel, refused = _given_to(
                given, self.queued[:before_cancel], refused
            )
            given, taken, refused = _given_to(given, self.queued[before_cancel:], refused)
            taken = taken or taken_before_cancel
        # a cancel asked that the run didn't end on: this resume call heard it too late, or not at all
        unheard = self.cancel_asked and run is not None and run.status != "cancelled"
        status: RunStatus
        if given is not None and given.status == "declined":
            status, why, cancel_asked = given.status, given.cause, False
        elif cause is not None or given is None:
            status, why, cancel_asked = "failed", cause, False
        elif taken_before_cancel and not unheard:
            # the call ended on a cancel sent after an answer the run took, so the cancel wins
            status, why, cancel_asked = "cancelled", _RUN_CANCELLED(), False
        elif taken or self._stopped_with_no_cancel(run):
            status, why, cancel_asked = "running", None, unheard
        elif unheard and given.status in ("waiting", "complete"):
            status, why, cancel_asked = "cancelled", _RUN_CANCELLED(), False
        else:
            status, why, cancel_asked = given.status, given.cause, False
        state = self.model_copy(
            update={
                "status": status,
                "cause": why,
                "queued": [],
                "refused": refused,
                "cancel_asked": cancel_asked,
                "queued_before_cancel": 0,
            }
        )
        if run is None or given is None:
            return state, None, RunOutcome(waiting=[], outputs=None, progress=None)
        return state, given.to_json() if taken else saved, RunOutcome.of(given, status)

    def _stopped_with_no_cancel(self, run: Run[Any] | None) -> bool:
        """Whether a resume call ended ``cancelled`` with no cancel asked: a queued decline stopped it. When the run
        goes on after it, it refused that decline."""
        return run is not None and run.status == "cancelled" and not self.cancel_asked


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
            ``complete``, how it ended early (``failed``, ``stopped``, ``cancelled``, ``timed_out``), which
            ``Worker.resume`` goes on from, or ``declined``, which a person's decline ended for good.
        cause: Why the run ended early or was declined; ``None`` while it runs, waits or once complete.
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
