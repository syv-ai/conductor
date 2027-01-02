"""Nodes under the ``CodeMode`` of pydantic-ai-harness, where the model calls its tools from Python it writes."""

import pytest
from conductor import Ask, Graph, NodeRegistry, Run, RunError, make_graph
from conductor_ai import GraphToolset, NodeToolset, tool_result
from pydantic_ai import DeferredToolRequests, RunContext
from pydantic_ai_harness.code_mode import CodeMode

from tests.test_ai.scripted import Call, EndsOnFailure, agent_of, told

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

    run = run.answer(run.waiting[0], True).resume_sync()
    results = stopped.output.build_results(calls={call.tool_call_id: tool_result(run)})
    last = agent.run_sync(message_history=stopped.all_messages(), deferred_tool_results=results)
    assert last.output == "done"
    assert told(last)[-1][0] == "success"
    assert done == (["reserved A1"] if asking == "approve" else ["reserved A1", "paid A1"])


def test_the_models_code_reads_a_result_by_the_shape_every_tool_has() -> None:
    agent = agent_of(
        NodeToolset(registry, ["reserve"]),
        [code("held = await reserve(order='A1')\nheld['outputs']['result'] + '!'")],
        capabilities=[CodeMode()],
    )
    assert told(agent.run_sync("x")) == [("success", "A1!")]


def test_the_two_tools_for_any_graph_are_kept_out_of_the_code() -> None:
    """Any graph may ask, and a mistake of the host's in ``find`` ends the agent's run."""
    graph = Graph.compile(make_graph(registry["approve"]), registry)

    async def find(ctx: RunContext[object], id: str) -> Graph[None]:
        return graph

    toolset = GraphToolset(find)
    assert all(tool.metadata == {"native_in_code_mode": True} for tool in toolset.tools.values())
    agent = agent_of(
        toolset,
        [("run_graph", {"id": "1", "inputs": {"order": "A1"}})],
        capabilities=[CodeMode()],
    )
    stopped = agent.run_sync("x")
    assert isinstance(stopped.output, DeferredToolRequests)
    assert [stopped.output.kind(call.tool_call_id) for call in stopped.output.calls] == ["question"]


def test_a_tool_a_person_approves_is_kept_out_of_the_code_by_its_metadata() -> None:
    toolset = NodeToolset(registry, ["reserve"]).approval_required()
    agent = agent_of(
        toolset.with_metadata(native_in_code_mode=True),
        [("reserve", {"order": "A1"})],
        capabilities=[CodeMode()],
    )
    stopped = agent.run_sync("x")
    assert isinstance(stopped.output, DeferredToolRequests)
    assert [call.tool_name for call in stopped.output.approvals] == ["reserve"]
    assert done == []


@registry.node("bug")
def bug(order: str) -> str:
    raise KeyError(order)


def test_an_error_of_the_hosts_ends_the_agents_run_only_outside_the_models_code() -> None:
    ends = EndsOnFailure(NodeToolset(registry, ["bug"]))
    in_code = agent_of(ends, [code("await bug(order='A1')")], capabilities=[CodeMode()])
    assert in_code.run_sync("x").output == "done"

    kept_out = agent_of(
        ends.with_metadata(native_in_code_mode=True),
        [("bug", {"order": "A1"})],
        capabilities=[CodeMode()],
    )
    with pytest.raises(RunError):
        kept_out.run_sync("x")
