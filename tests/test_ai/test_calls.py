"""How a call of a node's tool ends, and what the model is told of it."""

import asyncio
import json
import time
from asyncio import CancelledError, Event
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import Lock
from typing import Annotated, Any, cast

import pytest
from conductor import (
    Context,
    ExternalError,
    Graph,
    InvalidCallError,
    NodeError,
    NodeRegistry,
    Param,
    Policy,
    Run,
    RunError,
    Series,
    emit,
    make_graph,
)
from conductor_ai import NodeToolset, tool_result
from jsonschema import Draft202012Validator
from pydantic import BaseModel
from pydantic_ai import (
    Agent,
    CustomEvent,
    RunContext,
    ToolDefinition,
    ToolFailed,
    UserError,
    WrapperToolset,
)
from pydantic_ai.exceptions import ToolRetriesExceeded
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from tests.test_ai.scripted import agent_of, calling, succeeded, told

SECRET = "S3CRET-4711"

failing = NodeRegistry()


@failing.node("declared")
def declared(customer: str) -> str:
    raise NodeError(
        "The customer has no open invoice.", type="no_invoice", ctx={"customer": customer}
    )


@failing.node("quoting")
def quoting(customer: str) -> str:
    raise NodeError(f"No invoice for {customer}.")


@failing.node("external", policy=Policy(retries=1, retry_delay=0))
def external(customer: str) -> str:
    raise ExternalError("The register is down.")


@failing.node("bug")
def bug(customer: str) -> str:
    raise KeyError(customer)


@failing.node("wrong-output")
def wrong_output(customer: str) -> int:
    return cast(int, customer)


@failing.node("slow", policy=Policy(attempt_timeout=0.05))
async def slow(customer: str) -> str:
    await asyncio.sleep(5)
    return customer


@failing.node("skipping", policy=Policy(on_failure="skip"))
def skipping(customer: str) -> str:
    raise ValueError(customer)


def message_of(node_id: str) -> str:
    """Returns the message conductor gives the failure, as a host of a run reads it."""
    graph = Graph.compile(make_graph(failing[node_id]), failing)
    run = graph.run_sync({"customer": SECRET})
    [problem] = [run.cause] if run.cause else run.failed_calls
    return problem.msg


@pytest.mark.parametrize(
    "node_id", ["declared", "quoting", "external", "bug", "wrong-output", "slow"]
)
def test_a_run_that_failed_is_a_failed_call_with_the_message_of_its_cause(node_id: str) -> None:
    result = agent_of(NodeToolset(failing, failing), [(node_id, {"customer": SECRET})]).run_sync(
        "x"
    )

    [(outcome, content)] = told(result)
    assert outcome == "failed"
    assert content == message_of(node_id)
    # Only a message its developer wrote the value into has it. The declared error's ctx has it too.
    assert (SECRET in content) == (node_id == "quoting")
    assert result.output == "done"


@pytest.mark.parametrize("node_id", ["declared", "external", "bug", "slow"])
def test_a_toolset_around_it_can_read_why_the_run_failed_and_end_the_agents_run(
    node_id: str,
) -> None:
    class Ends(WrapperToolset[None]):
        async def call_tool(self, *args: Any) -> Any:
            try:
                return await super().call_tool(*args)
            except ToolFailed as failed:
                assert isinstance(failed.__cause__, RunError)
                raise failed.__cause__ from None

    graph = Graph.compile(make_graph(failing[node_id]), failing)
    agent = agent_of(Ends(NodeToolset(failing, failing)), [(node_id, {"customer": SECRET})])
    with pytest.raises(RunError) as raised:
        agent.run_sync("x")
    assert raised.value.problems == [graph.run_sync({"customer": SECRET}).cause]


def test_a_failure_the_node_skips_is_told_beside_the_outputs() -> None:
    result = agent_of(NodeToolset(failing, failing), [("skipping", {"customer": SECRET})]).run_sync(
        "x"
    )

    assert told(result) == [
        ("success", {"outputs": {"result": None}, "failed_calls": [message_of("skipping")]})
    ]
    assert SECRET not in message_of("skipping")


def test_a_wrong_argument_goes_back_to_the_model_with_no_value_quoted() -> None:
    registry = NodeRegistry()

    @registry.node("double")
    def double(number: int) -> int:
        return number * 2

    wrong = [("double", {"number": SECRET, "extra": SECRET})]
    agent = agent_of(NodeToolset(registry, registry), wrong, [("double", {"number": 2})])
    (first, problems), last = told(agent.run_sync("x"))

    assert first == "retried"
    assert [(problem["type"], problem["loc"]) for problem in problems] == [
        ("unknown_graph_input", ["inputs", "extra"]),
        ("invalid_input", ["inputs", "number"]),
    ]
    assert SECRET not in str(problems)
    assert last == succeeded({"result": 4})


def test_wrong_arguments_count_against_the_agents_retries() -> None:
    registry = NodeRegistry()
    registry.node("double")(same_number)
    wrong = [("double", {"number": "2"})]

    with pytest.raises(ToolRetriesExceeded):
        agent_of(NodeToolset(registry, registry), wrong, wrong).run_sync("x")
    result = agent_of(NodeToolset(registry, registry), wrong, wrong, retries={"tools": 2}).run_sync(
        "x"
    )
    assert result.output == "done"


def same_number(number: int) -> int:
    return number


def test_every_output_is_told_by_its_name_as_json() -> None:
    registry = NodeRegistry()

    @dataclass(frozen=True)
    class Parts:
        head: str
        sizes: list[float]

    def split(text: str) -> Parts:
        return Parts(text[:1], [1.5, float("inf")])

    registry.node("split")(split)
    result = agent_of(NodeToolset(registry, registry), [("split", {"text": "ab"})]).run_sync("x")
    assert told(result) == [succeeded({"head": "a", "sizes": [1.5, "Infinity"]})]


def test_a_graph_is_a_tool_that_runs_per_item() -> None:
    registry = NodeRegistry()

    @registry.node("lines")
    def lines(text: str) -> Series[str]:
        return text.splitlines()

    @registry.node("shout")
    def shout(line: str) -> str:
        return line.upper()

    registry.subgraph("shout-all", make_graph(lines, shout))
    result = agent_of(NodeToolset(registry, registry), [("shout-all", {"text": "a\nb"})]).run_sync(
        "x"
    )
    assert told(result) == [succeeded({"result": ["A", "B"]})]


def test_there_is_nothing_to_tell_of_a_run_with_calls_left() -> None:
    with pytest.raises(RunError):
        tool_result(Run(Graph.compile(make_graph(failing["bug"]), failing), {"customer": "a"}))


# --- the context -------------------------------------------------------------


@dataclass(frozen=True)
class Services:
    user: str


def signing() -> NodeRegistry[Services]:
    registry = NodeRegistry(context_type=Services)

    @registry.node("sign")
    def sign(ctx: Context[Services], text: str) -> str:
        return f"{text}, {ctx.user}"

    return registry


def test_the_agents_deps_is_the_runs_context() -> None:
    agent = Agent(
        calling([("sign", {"text": "Done"})]),
        deps_type=Services,
        toolsets=[NodeToolset(signing(), ["sign"])],
    )
    result = agent.run_sync("x", deps=Services("Ida"))
    assert told(result) == [succeeded({"result": "Done, Ida"})]


def test_a_registry_with_no_context_is_for_an_agent_with_any_deps() -> None:
    registry = NodeRegistry()
    registry.node("double")(same_number)
    agent = Agent(
        calling([("double", {"number": 2})]),
        deps_type=Services,
        toolsets=[NodeToolset(registry, registry)],
    )
    result = agent.run_sync("x", deps=Services("Ida"))
    assert told(result) == [succeeded({"result": 2})]


@pytest.mark.parametrize("deps", [None, "Ida"])
def test_deps_of_another_class_are_the_hosts_mistake_and_not_the_models(deps: Any) -> None:
    agent = agent_of(NodeToolset(signing(), ["sign"]), [("sign", {"text": "Done"})])
    with pytest.raises(UserError) as raised:
        agent.run_sync("x", deps=deps)
    assert isinstance(raised.value.__cause__, InvalidCallError)


# --- calls at once, and calls given up -----------------------------------------


@pytest.mark.parametrize("concurrency", [1, 2])
def test_a_nodes_concurrency_holds_across_the_calls_of_one_response(concurrency: int) -> None:
    registry = NodeRegistry()
    lock = Lock()
    going = most = 0

    @contextmanager
    def counted() -> Iterator[None]:
        nonlocal going, most
        with lock:
            going += 1
            most = max(most, going)
        yield
        with lock:
            going -= 1

    @registry.node("read", policy=Policy(concurrency=concurrency))
    def read(page: int) -> int:
        with counted():
            time.sleep(0.03)
        return page

    calls = [("read", {"page": page}) for page in range(4)]
    result = agent_of(NodeToolset(registry, registry), calls).run_sync("x")
    assert told(result) == [succeeded({"result": page}) for page in range(4)]
    assert most == concurrency


async def test_an_async_node_is_cancelled_with_the_agents_run() -> None:
    registry = NodeRegistry()
    started, cancelled = Event(), Event()

    @registry.node("wait")
    async def wait(text: str) -> str:
        started.set()
        try:
            await asyncio.sleep(30)
        except CancelledError:
            cancelled.set()
            raise
        return text

    agent = agent_of(NodeToolset(registry, registry), [("wait", {"text": "a"})])
    run = asyncio.create_task(agent.run("x"))
    await started.wait()
    run.cancel()
    with pytest.raises(CancelledError):
        await run
    assert cancelled.is_set()


async def test_a_timeout_of_pydantic_ais_asks_the_model_to_try_again() -> None:
    """So the guide says to use ``Policy(attempt_timeout=)``, which is a failed call and no second one."""
    registry = NodeRegistry()

    @registry.node("wait")
    async def wait(text: str) -> str:
        await asyncio.sleep(30)
        return text

    def hurried(ctx: RunContext[Any], tools: list[ToolDefinition]) -> list[ToolDefinition]:
        return [replace(tool, timeout=0.05) for tool in tools]

    agent = agent_of(NodeToolset(registry, registry).prepared(hurried), [("wait", {"text": "a"})])
    [(outcome, _)] = told(await agent.run("x"))
    assert outcome == "retried"


# --- emit --------------------------------------------------------------------


@dataclass(kw_only=True)
class StepDone(CustomEvent):
    step: int


class Note(BaseModel):
    text: str


async def test_a_custom_event_a_node_emits_is_in_the_agents_stream() -> None:
    registry = NodeRegistry(event_type=StepDone | Note)

    @registry.node("read")
    def read(pages: Annotated[int, Param(ge=2)]) -> int:
        emit(Note(text="Not for the agent."))
        for step in range(pages):
            emit(StepDone(step=step))
        return pages

    agent = Agent(TestModel(), toolsets=[NodeToolset(registry, registry)])
    async with agent.run_stream_events("x") as stream:
        events = [event async for event in stream]
    emitted = [event for event in events if isinstance(event, CustomEvent)]
    assert [(type(event), event.tool_name) for event in emitted] == [(StepDone, "read")] * 2
    assert [event.step for event in emitted if isinstance(event, StepDone)] == [0, 1]


# --- Pydantic AI's own wrappers ------------------------------------------------


def shop() -> NodeRegistry[None]:
    registry = NodeRegistry()

    @registry.node("look-up", tags=["read"])
    def look_up(order: str) -> int:
        """Finds what an order costs."""
        return 250

    @registry.node("refund", tags=["write"])
    def refund(amount: Annotated[int, Param(ge=1)]) -> str:
        """Pays an amount back."""
        return f"paid {amount}"

    return registry


def writes(tool: ToolDefinition) -> bool:
    return "write" in (tool.metadata or {})["tags"]


def test_a_person_approves_only_arguments_the_node_takes() -> None:
    toolset = NodeToolset(shop(), shop()).approval_required(
        lambda ctx, tool, arguments: writes(tool)
    )
    agent = agent_of(toolset, [("refund", {"amount": 0})], [("refund", {"amount": 5})])

    first = agent.run_sync("x")
    assert not isinstance(first.output, str)
    assert [call.args for call in first.output.approvals] == [{"amount": 5}]

    approved = first.output.build_results(approve_all=True)
    last = agent.run_sync(message_history=first.all_messages(), deferred_tool_results=approved)
    assert told(last)[-1] == succeeded({"result": "paid 5"})


def returns_told(toolset: NodeToolset[None]) -> dict[str, Any]:
    """Returns the schema of what each tool returns, as a model reads it in the tool's description."""
    offered = list[ToolDefinition]()

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        offered.extend(info.function_tools)
        return ModelResponse([TextPart("done")])

    Agent(FunctionModel(reply), toolsets=[toolset.include_return_schemas()]).run_sync("x")
    return {
        tool.name: json.loads((tool.description or "").partition("Return schema:")[2])
        for tool in offered
    }


class Invoice(BaseModel):
    number: str
    corrects: "Invoice | None" = None


def test_what_a_model_is_told_fits_the_return_schema_it_was_given() -> None:
    registry = NodeRegistry()

    @registry.node("find")
    def find(number: str) -> Invoice:
        return Invoice(number=number, corrects=Invoice(number="A0"))

    registry.add(failing["skipping"])
    toolset = NodeToolset(registry, registry)
    calls = [("find", {"number": "A1"}), ("skipping", {"customer": "Ida"})]
    result = agent_of(toolset, calls).run_sync("x")
    schemas = returns_told(toolset)
    for (name, _), (outcome, content) in zip(calls, told(result), strict=True):
        assert outcome == "success"
        assert schemas[name]["properties"].keys() == content.keys()
        Draft202012Validator(schemas[name]).validate(content)
