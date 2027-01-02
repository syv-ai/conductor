"""``GraphToolset``: an agent reads the inputs of a graph the host finds for it, and runs it."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Annotated, Any

import pytest
from conductor import (
    Ask,
    Choice,
    Context,
    Graph,
    NodeError,
    NodeRegistry,
    Param,
    Run,
    RunError,
    emit,
    make_graph,
)
from conductor_ai import GraphToolset, tool_result
from pydantic import TypeAdapter
from pydantic_ai import (
    Agent,
    CallDeferred,
    CustomEvent,
    DeferredToolRequests,
    RunContext,
    ToolApproved,
    ToolDefinition,
    ToolsetTool,
    UserError,
    WrapperToolset,
)
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.toolsets import AbstractToolset

from tests.test_ai.scripted import Call, EndsOnFailure, calling, succeeded, told


@dataclass(frozen=True)
class Caller:
    """The agent's ``deps``: the ids of the graphs the caller may run, and what was written for them."""

    may: set[str]
    written: list[str] = field(default_factory=list)


@dataclass(kw_only=True)
class PageWritten(CustomEvent):
    page: int


registry = NodeRegistry(context_type=Caller, event_type=PageWritten)
plain = NodeRegistry()


@registry.node("report")
def report(
    ctx: Context[Caller],
    year: Annotated[int, Param(title="Year", ge=2000)],
    language: Annotated[str, Param(choices=[Choice("da", "Danish"), Choice("en", "English")])],
) -> str:
    if year > 2026:
        raise NodeError(f"{year} isn't over.")
    emit(PageWritten(page=1))
    ctx.written.append(f"{year} in {language}")
    return f"The report on {year}"


@registry.node("choose-file", asks=True)
def choose_file() -> str:
    raise Ask("Which file?")


@registry.node("read")
def read(file: str, page: int) -> str:
    return f"page {page} of {file}"


@plain.node("stock")
def stock(item: str) -> int:
    return 7


YEAR = "the year"  # an input's name that no provider takes as the name of a tool's argument

GRAPHS: dict[str, Graph[Any]] = {
    "report@2": Graph.compile(
        make_graph(report, inputs={YEAR: "report.year", "language": "report.language"}), registry
    ),
    "stock@1": Graph.compile(make_graph(stock), plain),
    "read@1": Graph.compile(
        make_graph(
            choose_file,
            read,
            edges=[("choose-file.result", "read.file")],
            inputs={"page": "read.page"},
        ),
        registry,
    ),
    "broken@1": Graph.compile(make_graph(read, constants={"read.page": "one"}), registry),
}


async def find(ctx: RunContext[Caller], id: str) -> Graph[Any] | None:
    return GRAPHS[id] if id in ctx.deps.may else None


def agent_of(
    toolset: AbstractToolset[Caller], *responses: list[Call]
) -> Agent[Caller, str | DeferredToolRequests]:
    return Agent(
        calling(*responses),
        deps_type=Caller,
        toolsets=[toolset],
        output_type=[str, DeferredToolRequests],
    )


def run_of(id: str, **inputs: Any) -> Call:
    return ("run_graph", {"id": id, "inputs": inputs})


REPORT = run_of("report@2", **{YEAR: 2025, "language": "da"})


def is_report(ctx: RunContext[Caller], tool: ToolDefinition, arguments: dict[str, Any]) -> bool:
    return tool.name == "run_graph" and arguments["id"] == "report@2"


def test_a_model_reads_the_inputs_mends_a_wrong_one_and_is_told_the_outputs() -> None:
    caller = Caller({"report@2"})
    wrong = run_of("report@2", **{YEAR: "2025", "language": "da"})
    agent = agent_of(
        GraphToolset(find), [("get_graph_inputs", {"id": "report@2"})], [wrong], [REPORT]
    )

    (_, schema), (outcome, retry), last = told(agent.run_sync("x", deps=caller))
    mend = json.loads(retry)

    assert schema["required"] == [YEAR, "language"]
    assert schema["properties"][YEAR] == {"type": "integer", "minimum": 2000, "title": "Year"}
    assert schema["properties"]["language"]["description"] == "da: Danish\nen: English"
    assert (outcome, [problem["loc"] for problem in mend["problems"]]) == (
        "retried",
        [["inputs", YEAR]],
    )
    assert set(mend["problems"][0]) == {"type", "loc", "msg"}
    assert mend["inputs_schema"] == schema
    assert last == succeeded({"result": "The report on 2025"})
    assert caller.written == ["2025 in da"]


@pytest.mark.parametrize("call", [("get_graph_inputs", {"id": "report@2"}), REPORT])
def test_a_graph_the_caller_may_not_have_is_told_as_one_that_is_not_there(call: Call) -> None:
    result = agent_of(GraphToolset(find), [call]).run_sync("x", deps=Caller(set()))
    assert told(result) == [("retried", "There is no graph 'report@2'.")]


def test_a_person_says_yes_to_the_graphs_that_need_it_and_the_others_run_at_once() -> None:
    """The graph of a registry with no context runs under an agent with ``deps``, too."""
    caller = Caller({"report@2", "stock@1"})
    agent = agent_of(
        GraphToolset(find).approval_required(is_report), [REPORT, run_of("stock@1", item="lamp")]
    )

    stopped = agent.run_sync("x", deps=caller)
    assert isinstance(stopped.output, DeferredToolRequests)
    assert [call.args for call in stopped.output.approvals] == [REPORT[1]]
    assert (told(stopped), caller.written) == ([succeeded({"result": 7})], [])

    last = agent.run_sync(
        message_history=stopped.all_messages(),
        deferred_tool_results=stopped.output.build_results(approve_all=True),
        deps=caller,
    )
    assert told(last)[-1] == succeeded({"result": "The report on 2025"})


def test_a_graph_taken_from_the_caller_does_not_run_on_an_earlier_yes() -> None:
    caller = Caller({"report@2"})
    agent = agent_of(GraphToolset(find).approval_required(is_report), [REPORT])
    stopped = agent.run_sync("x", deps=caller)
    assert isinstance(stopped.output, DeferredToolRequests)

    caller.may.clear()
    last = agent.run_sync(
        message_history=stopped.all_messages(),
        deferred_tool_results=stopped.output.build_results(approve_all=True),
        deps=caller,
    )
    assert told(last) == [("retried", "There is no graph 'report@2'.")]
    assert caller.written == []


def test_a_graph_that_is_gone_since_the_inputs_were_checked_does_not_run() -> None:
    caller = Caller({"report@2"})
    found = iter([GRAPHS["report@2"], None])

    async def find_once(ctx: RunContext[Caller], id: str) -> Graph[Any] | None:
        return next(found)

    result = agent_of(GraphToolset(find_once), [REPORT]).run_sync("x", deps=caller)
    assert told(result) == [("retried", "There is no graph 'report@2'.")]
    assert caller.written == []


def test_nobody_is_asked_about_a_call_with_a_wrong_input() -> None:
    wrong = run_of("report@2", **{YEAR: 1999, "language": "da"})
    agent = agent_of(GraphToolset(find).approval_required(is_report), [wrong])
    result = agent.run_sync("x", deps=Caller({"report@2"}))
    assert (result.output, [outcome for outcome, _ in told(result)]) == ("done", ["retried"])


def lacks_a_language(
    ctx: RunContext[Caller], tool: ToolDefinition, arguments: dict[str, Any]
) -> bool:
    return tool.name == "run_graph" and "language" not in arguments["inputs"]


@pytest.mark.parametrize(
    ("filled_in", "outcome", "written"),
    [({"language": "en"}, "success", ["2025 in en"]), ({}, "retried", [])],
)
def test_a_person_can_fill_in_what_is_missing_with_the_yes(
    filled_in: dict[str, Any], outcome: str, written: list[str]
) -> None:
    caller = Caller({"report@2"})
    agent = agent_of(
        GraphToolset(find).approval_required(lacks_a_language),
        [run_of("report@2", **{YEAR: 2025})],
    )
    stopped = agent.run_sync("x", deps=caller)
    assert isinstance(stopped.output, DeferredToolRequests)
    [call] = stopped.output.approvals
    asked = call.args_as_dict()

    approved = ToolApproved(override_args={**asked, "inputs": {**asked["inputs"], **filled_in}})
    last = agent.run_sync(
        message_history=stopped.all_messages(),
        deferred_tool_results=stopped.output.build_results(approvals={call.tool_call_id: approved}),
        deps=caller,
    )
    assert [said for said, _ in told(last)] == [outcome]
    assert caller.written == written


@pytest.mark.parametrize("asks", [False, True])
def test_a_missing_input_nobody_is_asked_for_goes_back_to_the_model(asks: bool) -> None:
    toolset: AbstractToolset[Caller] = GraphToolset(find)
    if asks:
        toolset = toolset.approval_required(lacks_a_language)
    missing = run_of("report@2", language="da")
    result = agent_of(toolset, [missing], [REPORT]).run_sync("x", deps=Caller({"report@2"}))
    (outcome, refusal), last = told(result)
    assert outcome == "retried"
    [problem] = json.loads(refusal)["problems"]
    assert (problem["type"], problem["loc"]) == ("missing_input", ["inputs", YEAR])
    assert last == succeeded({"result": "The report on 2025"})


@pytest.mark.parametrize("inputs", [{YEAR: 1999}, {"language": "sv"}])
def test_a_missing_input_beside_a_wrong_one_goes_to_the_model_and_nobody_is_asked(
    inputs: dict[str, Any],
) -> None:
    agent = agent_of(
        GraphToolset(find).approval_required(is_report), [run_of("report@2", **inputs)]
    )
    result = agent.run_sync("x", deps=Caller({"report@2"}))
    assert (result.output, [outcome for outcome, _ in told(result)]) == ("done", ["retried"])


class MadeElsewhere(WrapperToolset[Caller]):
    """A host's own toolset, which leaves each run to a job."""

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[Caller],
        tool: ToolsetTool[Caller],
    ) -> Any:
        if name == "run_graph":
            Run(GRAPHS[tool_args["id"]], tool_args["inputs"])
            raise CallDeferred(tool_args)
        return await super().call_tool(name, tool_args, ctx, tool)


def test_a_run_made_elsewhere_is_told_with_tool_result() -> None:
    caller = Caller({"report@2"})
    agent = agent_of(MadeElsewhere(GraphToolset(find)), [REPORT])
    stopped = agent.run_sync("x", deps=caller)
    assert isinstance(stopped.output, DeferredToolRequests)
    [call] = stopped.output.calls
    asked = stopped.output.metadata[call.tool_call_id]
    assert caller.written == []

    run = GRAPHS[asked["id"]].run_sync(asked["inputs"], context=caller)
    last = agent.run_sync(
        message_history=stopped.all_messages(),
        deferred_tool_results=stopped.output.build_results(
            calls={call.tool_call_id: tool_result(run)}
        ),
        deps=caller,
    )
    assert told(last) == [succeeded({"result": "The report on 2025"})]


def test_a_job_gets_the_inputs_as_the_person_corrected_them() -> None:
    caller = Caller({"report@2"})
    agent = agent_of(
        MadeElsewhere(GraphToolset(find)).approval_required(lacks_a_language),
        [run_of("report@2", **{YEAR: 2025})],
    )
    stopped = agent.run_sync("x", deps=caller)
    assert isinstance(stopped.output, DeferredToolRequests)
    [call] = stopped.output.approvals
    corrected = {"id": "report@2", "inputs": {YEAR: 2024, "language": "en"}}
    stopped = agent.run_sync(
        message_history=stopped.all_messages(),
        deferred_tool_results=stopped.output.build_results(
            approvals={call.tool_call_id: ToolApproved(override_args=corrected)}
        ),
        deps=caller,
    )
    assert isinstance(stopped.output, DeferredToolRequests)
    assert stopped.output.metadata == {call.tool_call_id: corrected}


def test_find_reads_what_the_host_gives_with_the_yes() -> None:
    caller = Caller({"report@2"})
    versions: list[Any] = []

    async def find_version(ctx: RunContext[Caller], id: str) -> Graph[Any] | None:
        versions.append(ctx.tool_call_metadata)
        return await find(ctx, id)

    agent = agent_of(GraphToolset(find_version).approval_required(is_report), [REPORT])
    stopped = agent.run_sync("x", deps=caller)
    assert isinstance(stopped.output, DeferredToolRequests)
    [call] = stopped.output.approvals
    results = stopped.output.build_results(
        approve_all=True, metadata={call.tool_call_id: {"version": 9}}
    )
    agent.run_sync(
        message_history=stopped.all_messages(), deferred_tool_results=results, deps=caller
    )
    assert versions == [None, {"version": 9}, {"version": 9}]


def test_a_missing_input_goes_to_the_model_before_a_job_gets_the_call() -> None:
    agent = agent_of(MadeElsewhere(GraphToolset(find)), [run_of("report@2", language="da")])
    result = agent.run_sync("x", deps=Caller({"report@2"}))
    assert (result.output, [outcome for outcome, _ in told(result)]) == ("done", ["retried"])


def test_what_only_a_person_gives_is_no_input_and_is_asked_for_in_the_run() -> None:
    caller = Caller({"read@1"})
    agent = agent_of(
        GraphToolset(find),
        [("get_graph_inputs", {"id": "read@1"})],
        [run_of("read@1", page=3)],
    )
    stopped = agent.run_sync("x", deps=caller)
    [(_, schema)] = told(stopped)
    assert list(schema["properties"]) == ["page"]

    assert isinstance(stopped.output, DeferredToolRequests)
    [call] = stopped.output.calls
    assert stopped.output.kind(call.tool_call_id) == "question"
    held = stopped.output.metadata[call.tool_call_id]
    run = Run.from_json(held["run"], Graph.compile(held["graph"], registry))
    run = run.answer(run.waiting[0], "a.pdf").resume_sync(context=caller)
    assert tool_result(run) == succeeded({"result": "page 3 of a.pdf"})[1]


def test_a_failed_run_is_told_by_its_message_and_a_toolset_around_it_can_read_why() -> None:
    caller = Caller({"report@2"})
    late = run_of("report@2", **{YEAR: 2030, "language": "da"})
    assert told(agent_of(GraphToolset(find), [late]).run_sync("x", deps=caller)) == [
        ("failed", "2030 isn't over.")
    ]
    with pytest.raises(RunError) as raised:
        agent_of(EndsOnFailure(GraphToolset(find)), [late]).run_sync("x", deps=caller)
    assert [problem.type for problem in raised.value.problems] == ["node_error"]


def test_a_graph_with_problems_is_the_hosts_mistake_and_not_the_models() -> None:
    agent = agent_of(GraphToolset(find), [("get_graph_inputs", {"id": "broken@1"})])
    with pytest.raises(UserError, match="The graph 'broken@1' can't run: "):
        agent.run_sync("x", deps=Caller({"broken@1"}))


@pytest.mark.parametrize("call", [("get_graph_inputs", {"id": "row@1"}), run_of("row@1")])
def test_a_row_that_find_cannot_read_ends_the_agents_run_and_is_not_told_to_the_model(
    call: Call,
) -> None:
    async def find_row(ctx: RunContext[Caller], id: str) -> Graph[Any] | None:
        TypeAdapter(int).validate_python("a secret")
        return None

    agent = agent_of(GraphToolset(find_row), [call])
    with pytest.raises(UserError, match="^find failed on the graph 'row@1'.$"):
        agent.run_sync("x", deps=Caller(set()))


def test_the_toolset_has_the_id_it_is_given() -> None:
    assert GraphToolset(find, id="graphs").id == "graphs"


async def test_a_custom_event_a_node_emits_is_in_the_agents_stream() -> None:
    async def reply(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {0: DeltaToolCall("run_graph", json.dumps(REPORT[1]))}
        else:
            yield "done"

    agent = Agent(
        FunctionModel(stream_function=reply), deps_type=Caller, toolsets=[GraphToolset(find)]
    )
    async with agent.run_stream_events("x", deps=Caller({"report@2"})) as stream:
        emitted = [event async for event in stream if isinstance(event, PageWritten)]
    assert [(event.page, event.tool_name) for event in emitted] == [(1, "run_graph")]
