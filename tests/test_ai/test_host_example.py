"""The chat in ``docs/agent-chat.md`` makes each call once, whatever a client sends and whatever goes wrong.

A host copies that page, so its own code is what these tests run. Its subgraph ``refund`` has a person approve, and
then pays.
"""

import asyncio
import sys
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from threading import Event
from types import ModuleType
from typing import Any

import pytest
from conductor import Ask, NodeRegistry, make_graph
from conductor_ai import NodeToolset
from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient, Response
from pydantic_ai import CallDeferred, CombinedToolset, FunctionToolset
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pytest import MonkeyPatch

from tests.test_ai.scripted import Call, calling
from tests.test_core.doc_examples import pages

REFUND: Call = ("refund", {"order": "B2", "amount": 70})


@pytest.fixture
def host(monkeypatch: MonkeyPatch) -> ModuleType:
    """The page's code, in a module of its own, with what its own example paid left out."""
    [source] = [page for name, page in pages().items() if "docs_agent_chat" in name]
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


async def say(
    client: AsyncClient, text: str | None = "Refund it.", *, user: str = "ida"
) -> Response:
    return await client.post("/chats/c", json={"text": text}, headers={"x-user": user})


async def ask(client: AsyncClient) -> dict[str, str]:
    """Sends a prompt, and returns the id of each question that comes back, by tool call."""
    said = await say(client)
    assert said.status_code == 200
    return open_questions(said)


def open_questions(reply: Response) -> dict[str, str]:
    return {call: waiting[0]["id"] for call, waiting in reply.json()["questions"].items()}


async def answer(
    client: AsyncClient, call: str, question: str, value: object = True, *, user: str = "bo"
) -> Response:
    return await client.post(
        f"/chats/c/calls/{call}", json={"answers": {question: value}}, headers={"x-user": user}
    )


@contextmanager
def model_down(host: ModuleType) -> Iterator[None]:
    def down(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ConnectionError

    with host.agent.override(model=FunctionModel(down)):
        yield


@contextmanager
def store_lost(
    host: ModuleType, monkeypatch: MonkeyPatch, when: Callable[[], bool]
) -> Iterator[None]:
    """Has the host fail where it would save, once ``when`` says so, as a process that dies there does."""
    save = host.save

    def saves_until_then(*args: Any, **more: Any) -> None:
        if when():
            raise ConnectionError
        save(*args, **more)

    with monkeypatch.context() as patched:
        patched.setattr(host, "save", saves_until_then)
        yield


@asynccontextmanager
async def answering(
    host: ModuleType, client: AsyncClient, call: str, question: str
) -> AsyncIterator[None]:
    """Answers a question, and holds the payment that follows until the block is done."""
    begun, may_end = Event(), Event()

    class SlowBank(list[str]):
        def append(self, payment: str) -> None:
            begun.set()
            may_end.wait(timeout=10)
            super().append(payment)

    with MonkeyPatch.context() as patched:
        patched.setattr(host, "payments", SlowBank(host.payments))
        answered = asyncio.create_task(answer(client, call, question))
        try:
            assert await asyncio.to_thread(begun.wait, 10)
            yield
        finally:
            may_end.set()
            response = await answered
        paid = list(host.payments)
    assert response.status_code == 200
    host.payments[:] = paid


def give_back(host: ModuleType) -> None:
    """Sets ``taken`` back to false, as the page leaves to the host."""
    host.save("c", host.read("c"), taken=False)


async def test_an_answer_pays_once_and_the_agent_goes_on(host: ModuleType) -> None:
    with chatting(host, REFUND) as client:
        [(call, question)] = (await ask(client)).items()
        assert host.payments == []
        assert (await answer(client, call, question)).json() == {"text": None, "questions": {}}
        assert (await answer(client, call, question)).status_code == 422
        last = await say(client, None)
        assert (last.status_code, last.json()["text"]) == (200, "done")
        assert (await answer(client, call, question)).status_code == 404
    assert len(host.payments) == 1


async def test_nobody_writes_in_the_chat_of_another_or_approves_their_own_refund(
    host: ModuleType,
) -> None:
    with chatting(host, REFUND) as client:
        [(call, question)] = (await ask(client)).items()
        assert (await say(client, "Refund it to me.", user="eva")).status_code == 404
        assert (await answer(client, call, question, user="ida")).status_code == 403
        assert host.payments == []
        assert (await answer(client, call, question, user="bo")).status_code == 200
    assert len(host.payments) == 1


async def test_a_double_click_pays_once(host: ModuleType) -> None:
    with chatting(host, REFUND) as client:
        [(call, question)] = (await ask(client)).items()
        async with answering(host, client, call, question):
            assert (await answer(client, call, question)).status_code == 409
    assert len(host.payments) == 1


async def test_a_chat_that_changed_since_it_was_read_is_not_taken(host: ModuleType) -> None:
    """With a database, another process may answer and give the chat back between the read and the take."""
    with chatting(host, REFUND) as client:
        [(call, question)] = (await ask(client)).items()
        as_read = host.read("c")
        assert (await answer(client, call, question)).status_code == 200
    with pytest.raises(HTTPException) as refused:
        host.take("c", as_read)
    assert refused.value.status_code == 409


async def test_each_answer_pays_its_own_call_and_the_agent_waits_for_the_last(
    host: ModuleType,
) -> None:
    with chatting(host, REFUND, REFUND) as client:
        first, second = (await ask(client)).items()
        left = await answer(client, *first)
        assert (left.json()["text"], open_questions(left)) == (None, dict([second]))
        assert len(host.payments) == 1

        assert (await answer(client, *first)).status_code == 422
        assert open_questions(await answer(client, *second)) == {}
        assert (await say(client, None)).json()["text"] == "done"
    assert len(host.payments) == 2


async def test_a_wrong_answer_runs_nothing_and_the_right_one_works_after(host: ModuleType) -> None:
    with chatting(host, REFUND) as client:
        [(call, question)] = (await ask(client)).items()
        assert (await answer(client, call, question, "yes")).status_code == 422
        assert (await answer(client, call, "other")).status_code == 422
        assert (await answer(client, "other", question)).status_code == 404
        assert host.payments == []
        assert (await answer(client, call, question)).status_code == 200
    assert len(host.payments) == 1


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
        first, second = (await ask(client)).items()
        await answer(client, *first)
        again = await answer(client, *second)
        [(call, question)] = open_questions(again).items()
        assert call == second[0]

        assert open_questions(await answer(client, call, question, "thanks")) == {}
        last = await say(client, None)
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
        [(call, question)] = (await ask(client)).items()
        for text in ("Well?", None):
            assert (await say(client, text)).status_code == 409
        assert (await answer(client, call, question)).status_code == 200
        assert (await say(client, "Thanks.")).status_code == 200
    assert len(host.payments) == 1


async def test_a_chat_with_nothing_to_go_on_with_is_refused_and_not_taken(host: ModuleType) -> None:
    with chatting(host) as client:
        assert (await say(client, None)).status_code == 409
        assert (await say(client, "Hi.")).status_code == 200
        assert (await say(client, None)).status_code == 409
        assert (await say(client, "Hi.")).status_code == 200


async def test_an_answer_to_a_chat_there_is_none_of_is_refused(host: ModuleType) -> None:
    with chatting(host) as client:
        assert (await answer(client, "call", "x")).status_code == 404


async def test_a_chat_has_the_nodes_of_its_own_user_whoever_answers(
    host: ModuleType, monkeypatch: MonkeyPatch
) -> None:
    """Bob's ``refund`` is another than Ida's. Bob asks, and Ida answers."""
    paid_by_bobs: list[str] = []
    bobs: NodeRegistry[Any] = NodeRegistry(context_type=host.Services)
    bobs.add(host.approve)

    @bobs.node("pay")
    def pay(order: str, amount: int, ok: bool) -> str:
        paid_by_bobs.append(order)
        return "paid"

    bobs.subgraph("refund", host.refund)
    monkeypatch.setattr(host, "nodes_of", lambda user: bobs if user == "bob" else host.registry)

    with chatting(host, REFUND) as client:
        [(call, question)] = open_questions(await say(client, user="bob")).items()
        assert (await answer(client, call, question, user="ida")).status_code == 200
    assert (paid_by_bobs, host.payments) == (["B2"], [])


async def test_an_error_while_the_agent_runs_never_gives_the_chat_back(host: ModuleType) -> None:
    """Not even one that is a refusal elsewhere: another tool may have paid before it was raised."""
    paying = FunctionToolset[Any]()

    @paying.tool_plain(sequential=True)
    def pay_now() -> None:
        host.payments.append("at once")

    @paying.tool_plain(sequential=True)
    def look_up() -> None:
        raise HTTPException(503, "The stock service is down.")

    with chatting(host, ("pay_now", {}), ("look_up", {}), toolset=paying) as client:
        assert (await say(client)).status_code == 503
        assert (await say(client)).status_code == 409
    assert host.payments == ["at once"]


async def test_a_prompt_the_model_could_not_be_reached_for_is_sent_again(host: ModuleType) -> None:
    with chatting(host, REFUND) as client:
        with model_down(host):
            assert (await say(client)).status_code == 500
        assert (await say(client)).status_code == 409

        give_back(host)
        [(call, question)] = (await ask(client)).items()
        assert (await answer(client, call, question)).status_code == 200
    assert len(host.payments) == 1


@pytest.mark.parametrize("text", [None, "Well?"])
async def test_a_model_that_is_down_after_an_answer_is_told_of_it_later_and_nothing_is_paid_again(
    host: ModuleType, text: str | None
) -> None:
    with chatting(host, REFUND) as client:
        [(call, question)] = (await ask(client)).items()
        with model_down(host):
            assert (await answer(client, call, question)).status_code == 200
            assert (await say(client, None)).status_code == 500

        give_back(host)
        last = await say(client, text)
        assert (last.status_code, last.json()["text"]) == (200, "done")
    assert "paid 70" in host.read("c").messages
    assert len(host.payments) == 1


async def test_an_answer_refused_by_a_busy_chat_is_sent_again(host: ModuleType) -> None:
    with chatting(host, REFUND, REFUND) as client:
        first, second = (await ask(client)).items()
        async with answering(host, client, *first):
            assert (await answer(client, *second)).status_code == 409
        assert (await answer(client, *second)).status_code == 200
    assert len(host.payments) == 2


async def test_a_run_that_paid_and_was_not_saved_still_has_its_question_open(
    host: ModuleType, monkeypatch: MonkeyPatch
) -> None:
    """The chat stays taken, so that the host looks in the bank before the same answer pays again.

    What an earlier answer paid is saved, and is not in doubt.
    """
    with chatting(host, REFUND, REFUND) as client:
        first, second = (await ask(client)).items()
        assert (await answer(client, *first)).status_code == 200
        with store_lost(host, monkeypatch, when=lambda: len(host.payments) == 2):
            assert (await answer(client, *second)).status_code == 500
        assert (await answer(client, *second)).status_code == 409
        assert len(host.payments) == 2

        give_back(host)
        assert (await answer(client, *first)).status_code == 422
        assert (await answer(client, *second)).status_code == 200
    assert len(host.payments) == 3
