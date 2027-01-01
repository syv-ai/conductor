"""Nodes under the ``CodeMode`` of pydantic-ai-harness, where the model calls its tools from Python it writes."""

import pytest
from conductor import Ask, Graph, NodeRegistry, Run, make_graph
from conductor_pydantic_ai import NodeToolset, tool_result
from pydantic_ai import DeferredToolRequests
from pydantic_ai_harness.code_mode import CodeMode

from tests.test_pydantic_ai.scripted import Call, agent_of, told

done: list[str] = []
registry = NodeRegistry()


@pytest.fixture(autouse=True)
def nothing_done() -> None:
    done.clear()


@registry.node("reserve")
def reserve(order: str) -> str:
    done.append(f"reserved {order}")
    return order


@registry.node("approve", asks=True)
def approve(order: str) -> bool:
    raise Ask(f"Pay {order} back?")


@registry.node("pay")
def pay(order: str, ok: bool) -> str:
    done.append(f"paid {order}" if ok else f"kept {order}")
    return order


registry.subgraph(
    "refund",
    make_graph(
        approve,
        pay,
        edges=[("approve.result", "pay.ok")],
        inputs={"order": ["approve.order", "pay.order"]},
    ),
)


def code(text: str) -> Call:
    return ("run_code", {"code": text})


@pytest.mark.parametrize("asking", ["approve", "refund"])
def test_a_node_that_asks_stops_the_agent_and_nothing_is_done_twice(asking: str) -> None:
    """The model's code can't call it, and is refused before any of it runs. So the model calls it as a tool.

    A question inside the code would end as an error there, and the model would write it all again.
    """
    agent = agent_of(
        NodeToolset(registry, ["reserve", asking]),
        [code(f"await reserve(order='A1')\nawait {asking}(order='A1')")],
        [code("await reserve(order='A1')")],
        [(asking, {"order": "A1"})],
        capabilities=[CodeMode()],
    )
    stopped = agent.run_sync("x")
    assert isinstance(stopped.output, DeferredToolRequests)
    assert done == ["reserved A1"]

    [call] = stopped.output.calls
    held = stopped.output.metadata[call.tool_call_id]
    run = Run.from_json(held["run"], Graph.compile(held["graph"], registry))
    assert run.waiting[0].prompt == "Pay A1 back?"

    run = run.with_answers(run.waiting[0], True).resume_sync()
    results = stopped.output.build_results(calls={call.tool_call_id: tool_result(run)})
    last = agent.run_sync(message_history=stopped.all_messages(), deferred_tool_results=results)
    assert last.output == "done"
    assert told(last)[-1][0] == "success"
    assert done == (["reserved A1"] if asking == "approve" else ["reserved A1", "paid A1"])
