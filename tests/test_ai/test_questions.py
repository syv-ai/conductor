"""A node that asks a person: the agent stops, the run waits, and both go on from JSON alone."""

import json
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Any

import pytest
from conductor import (
    Ask,
    Choice,
    Graph,
    InvalidCallError,
    NodeRegistry,
    Param,
    Run,
    Upgrade,
    make_graph,
)
from conductor_ai import NodeToolset, tool_result
from pydantic import TypeAdapter
from pydantic_ai import AgentRunResult, DeferredToolRequests, RunContext, ToolDefinition
from pydantic_ai.messages import ModelMessagesTypeAdapter
from pydantic_ai.toolsets import AbstractToolset

from tests.test_ai.scripted import Call, agent_of, succeeded, told

REQUESTS = TypeAdapter(DeferredToolRequests)

registry = NodeRegistry()


@registry.node("approve", asks=True)
def approve(amount: int) -> bool:
    """Has a person approve an amount."""
    if amount < 100:
        return True
    raise Ask(f"Approve {amount}?")


@dataclass(frozen=True)
class Refund:
    amount: Annotated[int, Param(ge=0)]
    reason: Annotated[str, Param(choices=[Choice("late", "Late"), Choice("broken", "Broken")])]


@registry.node("refund-form", asks=True)
def refund_form(order: str) -> Refund:
    raise Ask(f"Refund for {order}?", default={"amount": 50})


@dataclass(frozen=True)
class Storage:
    store: str
    size: Annotated[str, Param(choices=[Choice("s", "Small", "Up to 10 GB"), Choice("l", "Large")])]


@registry.node("pick-store", asks=True)
def pick_store(app: str) -> Storage:
    raise Ask(
        f"Where does {app} keep its data?",
        suggestions={"store": [Choice("pg", "Postgres", "One server, SQL")]},
    )


@registry.node("look-up")
def look_up(order: str) -> int:
    return 250


@registry.node("pay")
def pay(amount: int, ok: bool) -> str:
    return f"paid {amount}" if ok else "not paid"


@registry.node("note", asks=True)
def note(paid: str) -> str:
    raise Ask("Anything to add?")


registry.subgraph(
    "refund",
    make_graph(
        look_up,
        approve,
        pay,
        note,
        edges=[
            ("look-up.result", "approve.amount"),
            ("look-up.result", "pay.amount"),
            ("approve.result", "pay.ok"),
            ("pay.result", "note.paid"),
        ],
    ),
)

toolset = NodeToolset(registry, registry)


def asked(*calls: Call) -> tuple[AgentRunResult[Any], DeferredToolRequests]:
    """Has the model make the calls, and returns the agent's run and what it waits for."""
    result = agent_of(toolset, calls).run_sync("x")
    assert isinstance(result.output, DeferredToolRequests)
    return result, result.output


def waiting_run(
    requests: DeferredToolRequests, call_id: str = "0-0", nodes: NodeRegistry[None] = registry
) -> Run[None]:
    """Reads the run of a call that waits, from what the host stored of it."""
    held = requests.metadata[call_id]
    return Run.from_json(held["run"], Graph.compile(held["graph"], nodes))


def gone_on(
    result: AgentRunResult[Any], requests: DeferredToolRequests, **calls: Any
) -> list[tuple[str, Any]]:
    """Goes on with the agent, and returns what the model is told of its calls."""
    results = requests.build_results(calls={f"0-{key[1:]}": value for key, value in calls.items()})
    last = agent_of(toolset).run_sync(
        message_history=result.all_messages(), deferred_tool_results=results
    )
    return told(last)


def test_a_question_stops_the_agent_and_the_answer_is_the_tools_result() -> None:
    result, requests = asked(("approve", {"amount": 500}))
    assert requests.kind("0-0") == "question"

    run = waiting_run(requests)
    [question] = run.waiting
    assert (question.prompt, question.inputs) == ("Approve 500?", {"amount": 500})

    run = run.answer(question, True).resume_sync()
    assert gone_on(result, requests, c0=tool_result(run)) == [succeeded({"result": True})]


def test_a_call_that_needs_no_answer_does_not_stop_the_agent() -> None:
    result = agent_of(toolset, [("approve", {"amount": 5})]).run_sync("x")
    assert told(result) == [succeeded({"result": True})]


def test_a_form_is_answered_with_what_it_does_not_propose() -> None:
    _, requests = asked(("refund-form", {"order": "A1"}))
    run = waiting_run(requests)
    assert [question.name for question in run.waiting[0].questions] == ["amount", "reason"]

    run = run.answer(run.waiting[0], {"reason": "late"}).resume_sync()
    assert tool_result(run) == succeeded({"amount": 50, "reason": "late"})[1]


def test_a_question_has_its_suggestions_and_its_choices_descriptions_after_it_is_stored() -> None:
    _, requests = asked(("pick-store", {"app": "shop"}))
    run = waiting_run(REQUESTS.validate_json(REQUESTS.dump_json(requests)))
    store, size = run.waiting[0].questions
    assert store.suggestions == (Choice("pg", "Postgres", "One server, SQL"),)
    assert size.choices == (Choice("s", "Small", "Up to 10 GB"), Choice("l", "Large"))

    run = run.answer(run.waiting[0], {"store": "duckdb", "size": "s"}).resume_sync()
    assert tool_result(run) == succeeded({"store": "duckdb", "size": "s"})[1]


def test_a_subgraph_asks_twice_before_the_agent_goes_on() -> None:
    result, requests = asked(("refund", {"order": "A1"}))
    run = waiting_run(requests)
    run = run.answer(run.waiting[0], True).resume_sync()
    assert run.status == "waiting"

    requests.metadata["0-0"]["run"] = run.to_json()
    run = waiting_run(REQUESTS.validate_json(REQUESTS.dump_json(requests)))
    run = run.answer(run.waiting[0], "thanks").resume_sync()
    assert gone_on(result, requests, c0=tool_result(run)) == [succeeded({"result": "thanks"})]


@pytest.mark.parametrize(
    ("reason", "message"),
    [
        ("Offer 100 instead.", "A person was asked and said no: Offer 100 instead."),
        (None, "A person was asked and said no."),
        ("", "A person was asked and said no."),
    ],
)
def test_a_decline_is_a_failure_that_tells_the_model_what_the_person_said(
    reason: str | None, message: str
) -> None:
    result, requests = asked(("approve", {"amount": 500}))
    run = waiting_run(requests)
    declined = tool_result(run.decline(run.waiting[0], reason=reason))
    assert gone_on(result, requests, c0=declined) == [("failed", message)]


def test_a_wrong_answer_is_refused_before_the_run_goes_on() -> None:
    _, requests = asked(("approve", {"amount": 500}))
    run = waiting_run(requests)
    with pytest.raises(InvalidCallError) as refused:
        run.answer(run.waiting[0], "yes")
    assert [problem.type for problem in refused.value.problems] == ["invalid_answer"]


def test_each_question_of_one_response_waits_and_the_other_calls_are_made() -> None:
    result, requests = asked(
        ("approve", {"amount": 500}), ("look-up", {"order": "A1"}), ("approve", {"amount": 900})
    )
    assert [call.tool_call_id for call in requests.calls] == ["0-0", "0-2"]

    answers = {}
    for call_id in ("0-0", "0-2"):
        run = waiting_run(requests, call_id)
        run = run.answer(run.waiting[0], call_id == "0-0").resume_sync()
        answers[f"c{call_id[2:]}"] = tool_result(run)
    assert sorted(map(str, gone_on(result, requests, **answers))) == sorted(
        [
            str(succeeded({"result": 250})),
            str(succeeded({"result": True})),
            str(succeeded({"result": False})),
        ]
    )


def test_the_waiting_run_is_in_the_requests_and_not_in_the_messages() -> None:
    result, requests = asked(("approve", {"amount": 500}))
    assert b"Approve 500?" not in result.all_messages_json()
    assert b"Approve 500?" in REQUESTS.dump_json(requests)


ANSWERED_ELSEWHERE = """
import json, sys
from pydantic_ai import DeferredToolRequests
from pydantic_ai.messages import ModelMessagesTypeAdapter
from conductor_ai import tool_result
from tests.test_ai.scripted import agent_of, told
from tests.test_ai.test_questions import REQUESTS, toolset, waiting_run

stored = json.load(sys.stdin)
requests = REQUESTS.validate_json(stored["requests"])
run = waiting_run(requests)
run = run.answer(run.waiting[0], True).resume_sync()
last = agent_of(toolset).run_sync(
    message_history=ModelMessagesTypeAdapter.validate_json(stored["messages"]),
    deferred_tool_results=requests.build_results(calls={"0-0": tool_result(run)}),
)
print(json.dumps(told(last)))
"""


def test_a_question_is_answered_in_another_process_from_json_alone() -> None:
    result, requests = asked(("approve", {"amount": 500}))
    stored = {
        "messages": ModelMessagesTypeAdapter.dump_json(result.all_messages()).decode(),
        "requests": REQUESTS.dump_json(requests).decode(),
    }
    done = subprocess.run(
        [sys.executable, "-c", ANSWERED_ELSEWHERE],
        input=json.dumps(stored),
        capture_output=True,
        text=True,
        cwd=Path(__file__).parents[2],
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [list(succeeded({"result": True}))]


def test_a_question_outlives_a_deploy_with_a_new_version_of_its_node() -> None:
    """The stored graph names the version that asked, and the new version says it ``replaces=`` that one."""
    _, requests = asked(("approve", {"amount": 500}))

    deployed = NodeRegistry()

    @deployed.node(
        "approve",
        version=2,
        asks=True,
        replaces=approve,
        upgrade=Upgrade(renamed_inputs={"amount": "total"}),
    )
    def approve_total(total: int) -> bool:
        raise Ask(f"Is {total} fine?")

    run = waiting_run(requests, nodes=deployed)
    run = run.answer(run.waiting[0], True).resume_sync()
    assert tool_result(run) == succeeded({"result": True})[1]
    [tool] = NodeToolset(deployed, deployed).tools.values()
    assert list(tool.tool_def.parameters_json_schema["properties"]) == ["total"]


def described(ctx: RunContext[Any], tools: list[ToolDefinition]) -> list[ToolDefinition]:
    return [replace(tool, description="Pays it back.") for tool in tools]


@pytest.mark.parametrize(
    ("wrapped", "name"),
    [
        (toolset.filtered(lambda ctx, tool: (tool.metadata or {})["asks"]), "refund"),
        (toolset.prefixed("shop"), "shop_refund"),
        (toolset.renamed({"give_back": "refund"}), "give_back"),
        (toolset.prepared(described), "refund"),
        (toolset.approval_required(), "refund"),
        (toolset.defer_loading(["look-up"]), "refund"),
        (toolset.with_metadata(team="billing"), "refund"),
        (toolset.include_return_schemas(), "refund"),
        (
            toolset.renamed({"give_back": "refund"}).prefixed("shop").approval_required(),
            "shop_give_back",
        ),
    ],
    ids=lambda value: value if isinstance(value, str) else type(value).__name__,
)
def test_a_subgraph_that_asks_goes_on_under_each_wrapper_of_pydantic_ais(
    wrapped: AbstractToolset[Any], name: str
) -> None:
    agent = agent_of(wrapped, [(name, {"order": "A1"})])
    result = agent.run_sync("x")
    if isinstance(result.output, DeferredToolRequests) and result.output.approvals:
        approved = result.output.build_results(approve_all=True)
        result = agent.run_sync(
            message_history=result.all_messages(), deferred_tool_results=approved
        )
    assert isinstance(result.output, DeferredToolRequests)

    run = waiting_run(result.output)
    run = run.answer(run.waiting[0], True).resume_sync()
    run = run.answer(run.waiting[0], "thanks").resume_sync()
    results = result.output.build_results(calls={"0-0": tool_result(run)})
    last = agent.run_sync(message_history=result.all_messages(), deferred_tool_results=results)
    assert last.output == "done"
    assert told(last)[-1] == succeeded({"result": "thanks"})
