# A chat with an agent over HTTP

This is a whole chat with a [Pydantic AI agent whose tools are nodes](agents.md), on two routes. One has the agent go on, from a prompt or from the answers it waited for. The other takes a person's answer to what a node asks. Everything between two requests is JSON, so any process can take the next one. A scripted model stands in for a real one.

`refund` pays once a person has approved, and no answer may pay twice. The host sees to that in this way:

- **It checks first, and then takes the chat.** A request that is refused has done nothing. Of two clicks at once, one takes the chat and the other is refused.
- **Once a chat is taken, only a save gives it back.** An error never does, whatever raised it.
- **One request answers one call, and its run is saved as soon as it has gone on.** Conductor refuses an answer to a question that is no longer open. So what is saved is never done again.
- **An answer only runs its call.** It doesn't wait for the model. Once no question is open, the client sends a prompt without `text`, and the agent is told of every call.

```python
from dataclasses import dataclass
from typing import Annotated, Any

from conductor import Ask, Context, Graph, NodeRegistry, Run, Waiting, make_graph
from conductor_providers.fastapi import RefusalRoute
from conductor_ai import NodeToolset, tool_result
from fastapi import APIRouter, Depends, FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel, TypeAdapter
from pydantic_ai import Agent, DeferredToolRequests, RunContext
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

# The nodes.


@dataclass(frozen=True)
class Services:
    user: str


registry = NodeRegistry(context_type=Services)
payments: list[str] = []  # yours: the bank


@registry.node("approve", asks=True)
def approve(order: str, amount: int) -> bool:
    """Has a person approve a payment."""
    raise Ask(f"Pay {amount} back for {order}?")


@registry.node("pay")
def pay(ctx: Context[Services], order: str, amount: int, ok: bool) -> str:
    """Pays an amount back, if it is approved."""
    if not ok:
        return "not approved"
    payments.append(f"{amount} for {order}, by {ctx.user}")
    return f"paid {amount}"


refund = make_graph(
    approve,
    pay,
    edges=[("approve.result", "pay.ok")],
    inputs={"order": ["approve.order", "pay.order"], "amount": ["approve.amount", "pay.amount"]},
)
registry.subgraph("refund", refund, description="Pays an order back, once a person approves.")


def nodes_of(user: str) -> NodeRegistry[Services]:
    return registry  # yours: the nodes this user has


# The agent. It is offered the refund, and not the node that pays.


def scripted(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """In place of a real model: asks for a refund, and then says what came of it."""
    for part in messages[-1].parts:
        if isinstance(part, ToolReturnPart):
            return ModelResponse([TextPart(f"{part.content}")])
    return ModelResponse([ToolCallPart("refund", {"order": "A1", "amount": 50}, "call-1")])


agent = Agent(
    FunctionModel(scripted),  # yours: "anthropic:claude-sonnet-5-6"
    deps_type=Services,
    output_type=[str, DeferredToolRequests],
)


@agent.toolset(per_run_step=False)
def offered(ctx: RunContext[Services]) -> NodeToolset[Services]:
    return NodeToolset(nodes_of(ctx.deps.user), ["refund"])


# What you keep of a chat, and what you send a client.

REQUESTS = TypeAdapter(DeferredToolRequests)


class Chat(BaseModel):
    user: str  # whose chat it is: its runs have this user's nodes and services, whoever answers
    messages: str = "[]"
    requests: str = "{}"  # the calls that wait, with their runs
    taken: bool = False


class Reply(BaseModel):
    text: str | None = None
    questions: dict[str, list[Waiting]] = {}  # by tool call; never the saved run


chats: dict[str, str] = {}  # yours: a table in your database, with who may see and answer each chat


def read(chat_id: str) -> Chat | None:
    return Chat.model_validate_json(chats[chat_id]) if chat_id in chats else None


def take(chat_id: str, chat: Chat) -> None:
    """Takes the chat as it was read, or refuses. Once it is taken, only ``save`` gives it back."""
    # yours, in one statement: UPDATE chats SET taken = true WHERE id = ... AND it is as it was read
    if chat.taken or (read(chat_id) or chat) != chat:
        raise HTTPException(409, "This chat is busy with another request.")
    save(chat_id, chat, taken=True)


def save(chat_id: str, chat: Chat, *, taken: bool) -> None:
    chats[chat_id] = chat.model_copy(update={"taken": taken}).model_dump_json()


def runs_of(chat: Chat) -> dict[str, Run[Services]]:
    """The run of each call of a node that has asked, read with the nodes of the chat's user."""
    nodes = nodes_of(chat.user)
    return {
        call_id: Run.from_json(held["run"], Graph.compile(held["graph"], nodes))
        for call_id, held in REQUESTS.validate_json(chat.requests).metadata.items()
        if "run" in held  # a call that another tool deferred has none
    }


def open_questions(chat: Chat) -> dict[str, list[Waiting]]:
    return {call_id: run.waiting for call_id, run in runs_of(chat).items() if run.waiting}


async def go_on(chat_id: str, chat: Chat, prompt: str | None) -> Reply:
    """Calls the agent, with the result of each call that asked, and saves the chat as it leaves it."""
    requests = REQUESTS.validate_json(chat.requests)
    told: dict[str, Any] = {call_id: tool_result(run) for call_id, run in runs_of(chat).items()}
    result = await agent.run(
        prompt,
        deps=Services(chat.user),
        message_history=ModelMessagesTypeAdapter.validate_json(chat.messages),
        deferred_tool_results=requests.build_results(calls=told) if requests.calls else None,
    )
    after = Chat(user=chat.user, messages=result.all_messages_json().decode())
    if isinstance(result.output, str):
        save(chat_id, after, taken=False)
        return Reply(text=result.output)
    after.requests = REQUESTS.dump_json(result.output).decode()
    save(chat_id, after, taken=False)
    return Reply(questions=open_questions(after))


# The routes. RefusalRoute makes a wrong answer a 422 that says what is wrong.

router = APIRouter(route_class=RefusalRoute)


def caller() -> str:
    return "ida"  # yours: who is calling


class Prompt(BaseModel):
    text: str | None = None  # nothing, to have the agent go on once its questions are answered


class Answers(BaseModel):
    answers: dict[str, Any]  # by the question's waiting id


@router.post("/chats/{chat_id}")
async def say(chat_id: str, prompt: Prompt, user: Annotated[str, Depends(caller)]) -> Reply:
    chat = read(chat_id) or Chat(user=user)
    if open_questions(chat):
        raise HTTPException(409, "A question waits for an answer first.")
    if prompt.text is None and not runs_of(chat):
        raise HTTPException(409, "There is nothing to go on with.")
    take(chat_id, chat)
    return await go_on(chat_id, chat, prompt.text)


@router.post("/chats/{chat_id}/calls/{call_id}")
async def answer(chat_id: str, call_id: str, body: Answers) -> Reply:
    chat = read(chat_id)
    if chat is None or call_id not in (runs := runs_of(chat)):
        raise HTTPException(404, "No such call.")
    run = runs[call_id].answer(body.answers)  # refused, if no such question is open
    take(chat_id, chat)
    run = await run.resume(context=Services(chat.user))
    requests = REQUESTS.validate_json(chat.requests)
    requests.metadata[call_id]["run"] = run.to_json()
    chat.requests = REQUESTS.dump_json(requests).decode()
    save(chat_id, chat, taken=False)
    return Reply(questions=open_questions(chat))


app = FastAPI()
app.include_router(router)

# A person's side of it.

client = TestClient(app)
first = client.post("/chats/c1", json={"text": "Refund A1."}).json()
[question] = first["questions"]["call-1"]
print(question["prompt"])  # Pay 50 back for A1?

wrong = client.post("/chats/c1/calls/call-1", json={"answers": {question["id"]: "yes"}})
print(wrong.status_code)  # 422

right = {"answers": {question["id"]: True}}
print(client.post("/chats/c1/calls/call-1", json=right).json()["questions"])  # {}
print(client.post("/chats/c1/calls/call-1", json=right).status_code)  # 422
print(client.post("/chats/c1", json={}).json()["text"])  # {'outputs': {'result': 'paid 50'}, 'failed_calls': []}
print(payments)  # ['50 for A1, by ida']
```

**If the model can't be reached, or the process dies, the chat stays taken.** What was done since the last save isn't known, so look before you set `taken` back to false:

- **While the agent went on,** nothing of it is saved. The client sends the same prompt again, and the agent may call again what it had called. What an answer ran is saved, and isn't run again.
- **While a run went on,** it may have paid without being saved. Its question is still open, and the same answer pays again. So look in the bank first, or have `pay` give the bank [a key for each payment](writing-nodes.md#a-call-that-must-happen-once).

**A chat that is busy refuses an answer too,** with a 409 and nothing done: when two people answer two calls at once, or while the agent writes. The client then sends the same answer again.

**This chat answers the questions of nodes alone.** An agent with other calls that wait, such as one for [approval](https://pydantic.dev/docs/ai/tools-toolsets/deferred-tools/#human-in-the-loop-tool-approval) or the `AskUser` of pydantic-ai-harness, can't go on here. Show those to a person too, and give `build_results` an answer to each, as [the guide](agents.md#a-node-that-asks-a-person) does.
