"""The tests of ``state`` that read names ``conductor_providers.fastapi`` doesn't make public.

Everything else ``RunState`` does is tested through the worker, in ``test_worker.py``. Two things are tested here,
on ``state`` itself: which questions' first queued reply is a decline (``declined_first``), and whether a
checkpoint's outcome reuses the last one's ``waiting``, which no reader can tell from building it.
"""

from __future__ import annotations

from typing import Any

from conductor import Graph
from conductor_providers.fastapi.state import RunOutcome, RunState, outcome_at_checkpoint

from tests.test_providers.in_memory import asking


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
