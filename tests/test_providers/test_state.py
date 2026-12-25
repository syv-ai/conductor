"""The tests of ``state`` that read names ``conductor_providers.fastapi`` doesn't make public.

Everything else ``RunState`` does is tested through the worker, in ``test_worker.py``. Here it is tested on ``state``
itself which questions' first queued reply is a decline (``declined_first``).
"""

from __future__ import annotations

from conductor import Graph
from conductor_providers.fastapi.state import RunState

from tests.test_providers.in_memory import asking


def test_declined_first_names_each_question_whose_first_queued_reply_is_a_decline() -> None:
    registry, graph, _, inputs, _ = asking()
    state = (
        RunState.new(Graph.compile(graph, registry).with_inputs(inputs).progress)
        .with_queued({"a": True}, declines={"a": None, "b": None})
        .with_queued({"b": False, "c": True})
    )

    assert state.declined_first == {"b"}
