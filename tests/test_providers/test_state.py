"""The tests of ``state`` that read names ``conductor_providers.fastapi`` doesn't make public.

Everything else ``RunState`` does is tested through the worker, in ``test_worker.py``. Which questions' first
queued reply is a decline (``declined_first``) is pinned here too. A decline that clears a cancel asked is the one
thing nothing outside a row's state shows: a declined run is never resumed, so the cancel left asked
would never act. It is tested here, on ``RunState`` itself, until that line of production code is looked at again.
So is whether a checkpoint's outcome reuses the last one's ``waiting``, which no reader can tell from building it.
"""

from __future__ import annotations

from typing import Any

from conductor import Graph
from conductor_providers.fastapi.state import RunOutcome, RunState, outcome_at_checkpoint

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

    state = asked.ended_at_once(run).state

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
