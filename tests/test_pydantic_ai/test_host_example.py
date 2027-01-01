"""The chat over HTTP in ``docs/agents.md`` makes each call once, whatever a client sends.

A host copies that page, so its own code is what these tests run. Its subgraph ``refund`` has a person approve, and
then pays.
"""

import asyncio
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from types import ModuleType
from typing import Any

import pytest
from conductor import Ask, NodeRegistry, make_graph
from conductor_pydantic_ai import NodeToolset
from httpx import ASGITransport, AsyncClient, Response
from pydantic_ai import CallDeferred, CombinedToolset, FunctionToolset
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pytest import MonkeyPatch

from tests.test_core.doc_examples import pages
from tests.test_pydantic_ai.scripted import Call, calling

REFUND: Call = ("refund", {"order": "B2", "amount": 70})


@pytest.fixture
def host(monkeypatch: MonkeyPatch) -> ModuleType:
    """The page's code, in a module of its own, with what its own example paid left out."""
    [source] = [
        page for name, page in pages().items() if "docs_agents" in name and "/chats/{" in page
    ]
    module = ModuleType("host_example")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    exec(compile(source, module.__name__, "exec"), module.__dict__)  # noqa: S102  the page's own code
    module.payments.clear()
    return module


@contextmanager
def chatting(host: ModuleType, *calls: Call, toolset: Any = None) -> Iterator[AsyncClient]:
    """Gives a client of the host, whose model makes the calls in its first response."""
    offered = {"toolsets": [toolset]} if toolset else {}
    with host.agent.override(model=calling(calls), **offered):
        yield AsyncClient(
            transport=ASGITransport(host.app, raise_app_exceptions=False), base_url="http://host"
        )


async def ask(client: AsyncClient) -> dict[str, str]:
    """Sends a prompt, and returns the id of each question that comes back, by tool call."""
    said = await client.post("/chats/c", json={"text": "Refund it."})
    assert said.status_code == 200
    return open_questions(said)


def open_questions(reply: Response) -> dict[str, str]:
    return {call: waiting[0]["id"] for call, waiting in reply.json()["questions"].items()}


async def answer(client: AsyncClient, questions: dict[str, str], value: object = True) -> Response:
    body = {"answers": {call: {question: value} for call, question in questions.items()}}
    return await client.post("/chats/c/answers", json=body)


async def test_an_answer_pays_once_and_the_agent_goes_on(host: ModuleType) -> None:
    with chatting(host, REFUND) as client:
        questions = await ask(client)
        assert host.payments == []
        last = await answer(client, questions)
        assert (last.status_code, last.json()["text"]) == (200, "done")
        assert (await answer(client, questions)).status_code == 409
    assert len(host.payments) == 1


async def test_a_double_click_pays_once(host: ModuleType) -> None:
    with chatting(host, REFUND) as client:
        questions = await ask(client)
        both = await asyncio.gather(answer(client, questions), answer(client, questions))
    assert sorted(each.status_code for each in both) == [200, 409]
    assert len(host.payments) == 1


async def test_an_answer_to_some_of_the_questions_runs_nothing(host: ModuleType) -> None:
    with chatting(host, REFUND, REFUND) as client:
        questions = await ask(client)
        for call, question in questions.items():
            assert (await answer(client, {call: question})).status_code == 409
        for wrong in ({}, {**questions, "other": "x"}, dict.fromkeys(questions, "x")):
            assert (await answer(client, wrong)).status_code == 409
        assert host.payments == []
        assert (await answer(client, questions)).status_code == 200
    assert len(host.payments) == 2


async def test_a_wrong_answer_beside_a_right_one_runs_nothing(host: ModuleType) -> None:
    with chatting(host, REFUND, REFUND) as client:
        first, second = (await ask(client)).items()
        body = {"answers": {first[0]: {first[1]: True}, second[0]: {second[1]: "yes"}}}
        assert (await client.post("/chats/c/answers", json=body)).status_code == 422
        assert host.payments == []
        assert (await answer(client, dict([first, second]))).status_code == 200
    assert len(host.payments) == 2


async def test_a_call_that_is_done_waits_for_one_that_asks_again(host: ModuleType) -> None:
    registry: NodeRegistry[Any] = host.registry

    @registry.node("note", asks=True)
    def note(paid: str) -> str:
        raise Ask("Anything to add?")

    record = make_graph(registry["refund"], note, edges=[("refund.result", "note.paid")])
    registry.subgraph("refund-and-note", record)
    noted: Call = ("refund-and-note", {"order": "C3", "amount": 90})
    toolset = NodeToolset(registry, ["refund", "refund-and-note"])

    with chatting(host, REFUND, noted, toolset=toolset) as client:
        questions = await ask(client)
        again = await answer(client, questions)
        [(call, question)] = open_questions(again).items()
        assert len(host.payments) == 2

        assert (await answer(client, questions)).status_code == 409
        last = await answer(client, {call: question}, "thanks")
        assert (last.status_code, last.json()["text"]) == (200, "done")
    assert len(host.payments) == 2


async def test_a_client_is_sent_the_questions_of_nodes_alone(host: ModuleType) -> None:
    """Another tool may defer a call too. It has no run, and is for the host to answer."""
    other = FunctionToolset[Any]()

    @other.tool_plain
    def elsewhere() -> None:
        raise CallDeferred

    both = CombinedToolset([NodeToolset(host.registry, ["refund"]), other])
    with chatting(host, REFUND, ("elsewhere", {}), toolset=both) as client:
        assert list(await ask(client)) == ["0-0"]


async def test_a_prompt_while_a_question_is_open_is_refused(host: ModuleType) -> None:
    with chatting(host, REFUND) as client:
        questions = await ask(client)
        said = await client.post("/chats/c", json={"text": "Well?"})
        assert said.status_code == 409
        assert (await answer(client, questions)).status_code == 200
        assert (await client.post("/chats/c", json={"text": "Thanks."})).status_code == 200
    assert len(host.payments) == 1


async def test_an_answer_to_a_chat_there_is_none_of_is_refused(host: ModuleType) -> None:
    with chatting(host) as client:
        assert (await answer(client, {"call": "x"})).status_code == 409


@contextmanager
def model_down(host: ModuleType) -> Iterator[None]:
    def down(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ConnectionError

    with host.agent.override(model=FunctionModel(down)):
        yield


def give_back(host: ModuleType) -> None:
    """Sets ``taken`` back to false, as the page leaves to the host."""
    host.save("c", host.Chat.model_validate_json(host.chats["c"]), taken=False)


async def test_a_prompt_the_model_could_not_be_reached_for_is_sent_again(host: ModuleType) -> None:
    with chatting(host, REFUND) as client:
        with model_down(host):
            assert (await client.post("/chats/c", json={"text": "Refund it."})).status_code == 500
        assert (await client.post("/chats/c", json={"text": "Refund it."})).status_code == 409

        give_back(host)
        assert (await answer(client, await ask(client))).status_code == 200
    assert len(host.payments) == 1


async def test_a_chat_goes_on_after_a_payment_the_model_could_not_be_told_of(
    host: ModuleType,
) -> None:
    """The run is saved before the agent is called, so no answers are needed, and nothing is paid again."""
    with chatting(host, REFUND) as client:
        questions = await ask(client)
        with model_down(host):
            assert (await answer(client, questions)).status_code == 500
        assert (await answer(client, {})).status_code == 409

        give_back(host)
        assert (await answer(client, questions)).status_code == 409
        last = await answer(client, {})
        assert (last.status_code, last.json()["text"]) == (200, "done")
        assert (await answer(client, {})).status_code == 409
    assert len(host.payments) == 1


async def test_a_run_that_paid_and_was_not_saved_still_has_its_question_open(
    host: ModuleType, monkeypatch: MonkeyPatch
) -> None:
    """The chat stays taken, so that the host looks in the bank before the same answer pays again."""
    save = host.save

    def save_until_paid(*args: Any, **more: Any) -> None:
        if host.payments:
            raise ConnectionError
        save(*args, **more)

    with chatting(host, REFUND) as client:
        questions = await ask(client)
        with monkeypatch.context() as store_lost:
            store_lost.setattr(host, "save", save_until_paid)
            assert (await answer(client, questions)).status_code == 500
        assert (await answer(client, questions)).status_code == 409
        assert len(host.payments) == 1

        give_back(host)
        assert (await answer(client, {})).status_code == 409
        assert (await answer(client, questions)).status_code == 200
    assert len(host.payments) == 2
