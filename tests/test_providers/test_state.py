"""The tests of ``state`` that read names ``conductor_providers.fastapi`` doesn't make public.

Everything else ``RunState`` does is tested through the worker, in ``test_worker.py``. Which queued replies would stop a
resume call (``declined_first``, ``RunRow.asks_to_stop``) is pinned here too, case by case. A decline that clears a
cancel asked is the one thing nothing outside a row's state shows: a declined run is never resumed, so the cancel left asked
would never act. It is tested here, on ``RunState`` itself, until that line of production code is looked at again.
So is whether a checkpoint's outcome reuses the last one's ``waiting``, which no reader can tell from building it.
"""

from __future__ import annotations

from typing import Any

from conductor import Graph
from conductor_providers.fastapi import StoredRun
from conductor_providers.fastapi.state import RunOutcome, RunState, outcome_at_checkpoint
from conductor_providers.fastapi.store import RunRow
from pydantic import TypeAdapter

from tests.test_providers.in_memory import asking


def _waiting() -> tuple[Any, str]:
    """Returns a run of the ``asking`` graph that waits on its question, and the question's waiting id."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    return Graph.compile(graph, registry).run(inputs), waiting_id


def test_a_decline_the_run_takes_clears_a_cancel_asked_since_the_run_has_ended() -> None:
    """The run is declined and never resumed, so a cancel left asked would mean nothing."""
    run, waiting_id = _waiting()

    asked = RunState.new().asked_to_stop().with_queued(declines={waiting_id: None})

    state, _, _, _ = asked.ended_with(run, run.to_json())

    assert (state.status, state.cancel_asked) == ("declined", False)


def _asked_after(items: int) -> Any:
    """Returns a run of the ``asking`` graph with items, stopped at an item limit of ``items``, its question waiting."""
    registry, graph, gate, inputs, _ = asking(items=True)
    gate.set()
    return Graph.compile(graph, registry).run(inputs, max_items=items)


def test_a_checkpoint_where_no_call_asked_since_the_last_reuses_its_waiting_with_the_new_progress() -> (
    None
):
    earlier, later = _asked_after(1), _asked_after(3)
    assert earlier.progress != later.progress and len(later.waiting) == 1
    last = outcome_at_checkpoint(earlier, None)

    reused = outcome_at_checkpoint(later, last)

    assert reused.waiting is last.waiting and reused.progress == later.progress
    assert reused == RunOutcome.of(later, "running")


def test_a_checkpoint_where_a_call_asked_since_the_last_builds_its_outcome_again() -> None:
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    compiled = Graph.compile(graph, registry)
    last = outcome_at_checkpoint(compiled.with_inputs(inputs), None)
    asked = compiled.run(inputs)
    assert last.waiting == [] and len(asked.waiting) == 1

    rebuilt = outcome_at_checkpoint(asked, last)

    assert rebuilt == RunOutcome.of(asked, "running")


def test_declined_first_names_each_question_whose_first_queued_reply_is_a_decline() -> None:
    state = (
        RunState.new()
        .with_queued({"a": True}, declines={"a": None, "b": None})
        .with_queued({"b": False, "c": True})
    )

    assert state.declined_first == {"b"}


def _row(state: RunState, run: Any) -> RunRow[dict[str, str]]:
    """A running row in ``state`` whose outcome is ``run``'s, as a checkpoint writes it."""
    stored = StoredRun(
        id="run",
        graph="{}",
        metadata="{}",
        run="{}",
        status=state.status,
        state=state.model_dump_json(),
        outcome=RunOutcome.of(run, "running").model_dump_json(),
        rev=1,
        owner="worker-a",
        lease_until=0.0,
    )
    return RunRow.of(stored, TypeAdapter(dict[str, str]))


def test_a_row_asks_its_resume_call_to_stop_for_a_cancel_or_a_first_decline_of_a_question_its_outcome_lists() -> (
    None
):
    run, waiting_id = _waiting()
    new = RunState.new()
    asks = {
        "nothing": new,
        "a cancel": new.asked_to_stop(),
        "a decline": new.with_queued(declines={waiting_id: None}),
        "a decline after an answer": new.with_queued(
            {waiting_id: True}, declines={waiting_id: None}
        ),
        "a decline of a question not listed": new.with_queued(declines={"other~00000000": None}),
        "an answer": new.with_queued({waiting_id: True}),
    }

    stops = {name: _row(state, run).asks_to_stop for name, state in asks.items()}

    assert stops == {
        "nothing": False,
        "a cancel": True,
        "a decline": True,
        "a decline after an answer": False,
        "a decline of a question not listed": False,
        "an answer": False,
    }
