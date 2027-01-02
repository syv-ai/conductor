# A chat with an agent over HTTP

Let's put an [agent](agents.md) behind a web API, so a person can chat with it from a browser.

The agent can pay money back for an order. But a person has to approve it first, and nobody wants to pay twice. 💸

This is how it goes:

1. Ida, who works in support, writes "Refund A1."
2. The agent calls the [tool](glossary.md#tool) `refund`, and it asks: "Pay 50 back for A1?"
3. A colleague, Bo, says yes, and the money is paid.
4. The agent goes on, and tells how it went.

There can be days between two of those steps. So everything you keep between two requests is JSON, and any process can take the next one.

You need two routes: one for what the person writes, and one for an answer to a question.

```bash
uv add syv-conductor-ai "syv-conductor-providers[fastapi]"
uv add --dev httpx
```

!!! tip
    Put the blocks on this page after one another in a file, and you have the whole app. It runs as it is, since a scripted model stands in for a real one.

    The comments that start with `yours:` are where your own code goes.

## The nodes

First, the [nodes](glossary.md#node). One asks a person, and one pays:

```python
from dataclasses import dataclass

from conductor import Ask, Context, NodeRegistry, make_graph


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
```

`refund` is a [subgraph](subgraphs.md) with both of them: first `approve`, and then `pay`.

## The agent

```python
from conductor_ai import NodeToolset
from pydantic_ai import Agent, DeferredToolRequests, RunContext
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel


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
```

The agent gets `refund`, and not `pay`. If it had `pay`, the model could call it with nobody asked.

`scripted` is the model. It asks for a refund, and then it says what came of it. Put a real one in its place.

## What you keep

```python
from conductor import Waiting
from pydantic import BaseModel, TypeAdapter

REQUESTS = TypeAdapter(DeferredToolRequests)


class Chat(BaseModel):
    user: str  # whose chat it is: its runs have this user's nodes and services, whoever answers
    messages: str = "[]"
    requests: str = "{}"  # the calls that wait, with their runs
    taken: bool = False


class Reply(BaseModel):
    text: str | None = None
    questions: dict[str, list[Waiting]] = {}  # by tool call; never the saved run
```

`Chat` is what you save. It has the messages, and the calls that wait, each with its [run](glossary.md#run).

`Reply` is what the client gets. It has the questions, but never the saved run, since [that has every input and result](agents.md#a-waiting-call-holds-the-whole-run).

## Take the chat, and give it back

What if the person clicks twice? Then you get two requests at once, and only one of them may pay.

So a request *takes* the chat before it does anything:

```python
from fastapi import HTTPException

chats: dict[str, str] = {}  # yours: a table in your database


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
```

Here `chats` is a dict. Yours is a table in your database, and `take` is a single `UPDATE`, so only one request can win. The other gets a 409.

Only `save` gives the chat back. If something goes wrong, the chat stays taken. You'll see why [below](#when-something-goes-wrong).

## Read the runs back

Each call that waits has a saved run. These two read them, and find the questions that are still open:

```python
from conductor import Graph, Run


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
```

The runs are read with the nodes of the user who has the chat, no matter who answers.

## Let the agent go on

This calls the agent, tells it the result of each call that asked, and saves the chat:

```python
from typing import Any

from conductor_ai import tool_result
from pydantic_ai.messages import ModelMessagesTypeAdapter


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
```

If the agent is done, there's a text. If a node asked something, there are questions.

## The routes

Now the web part. `RefusalRoute` makes a wrong answer a 422 that says what is wrong:

```python
from typing import Annotated

from conductor_providers.fastapi import RefusalRoute
from fastapi import APIRouter, Depends, FastAPI, Header

router = APIRouter(route_class=RefusalRoute)


def caller(x_user: Annotated[str, Header()]) -> str:
    return x_user  # yours: your login. This one believes whatever the header says


def may_answer(user: str, chat: Chat) -> bool:
    return user != chat.user  # yours: who approves. Here it's anybody but the one who asked


class Prompt(BaseModel):
    text: str | None = None  # nothing, to have the agent go on once its questions are answered


class Answers(BaseModel):
    answers: dict[str, Any]  # by the question's waiting id
```

### What the person writes

```python
@router.post("/chats/{chat_id}")
async def say(chat_id: str, prompt: Prompt, user: Annotated[str, Depends(caller)]) -> Reply:
    chat = read(chat_id) or Chat(user=user)
    if chat.user != user:
        raise HTTPException(404, "No such chat.")
    if open_questions(chat):
        raise HTTPException(409, "A question waits for an answer first.")
    if prompt.text is None and not runs_of(chat):
        raise HTTPException(409, "There is nothing to go on with.")
    take(chat_id, chat)
    return await go_on(chat_id, chat, prompt.text)
```

It checks first, and takes the chat after. So a request that is refused has done nothing.

The first check is that the chat is the caller's own. The agent runs as the user who has the chat, so nobody else may write in it.

### What the colleague answers

Bo needs to see the question first. Here it's only in the reply to Ida. In your app, send it to those who may answer, with the chat's id and the call's id. Or give them a route that lists `open_questions(chat)` for the chats where `may_answer` is true.

```python
@router.post("/chats/{chat_id}/calls/{call_id}")
async def answer(chat_id: str, call_id: str, body: Answers, user: Annotated[str, Depends(caller)]) -> Reply:
    chat = read(chat_id)
    if chat is None or call_id not in (runs := runs_of(chat)):
        raise HTTPException(404, "No such call.")
    if not may_answer(user, chat):
        raise HTTPException(403, "Somebody else has to answer this.")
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
```

One request answers one call. As soon as its run has gone on, it's saved. And conductor refuses an answer to a question that is no longer open. So what is saved is never done again.

This route doesn't call the model. When no questions are left, the client sends a prompt without `text` to the first route, and the agent is told about every call.

## Try it

Ida asks for a refund, and gets a question back:

```python
from fastapi.testclient import TestClient

client = TestClient(app)
ida, bo = {"x-user": "ida"}, {"x-user": "bo"}
first = client.post("/chats/c1", json={"text": "Refund A1."}, headers=ida).json()
[question] = first["questions"]["call-1"]
print(question["prompt"])  # Pay 50 back for A1?
```

The question wants a `bool`. So what if the client sends `"yes"`?

```python
wrong = client.post("/chats/c1/calls/call-1", json={"answers": {question["id"]: "yes"}}, headers=bo)
print(wrong.status_code)  # 422
```

It's refused, and nothing has happened. Now let's send a real answer. Ida tries first, and then Bo sends it twice:

```python
right = {"answers": {question["id"]: True}}
print(client.post("/chats/c1/calls/call-1", json=right, headers=ida).status_code)  # 403
print(client.post("/chats/c1/calls/call-1", json=right, headers=bo).json()["questions"])  # {}
print(client.post("/chats/c1/calls/call-1", json=right, headers=bo).status_code)  # 422
print(client.post("/chats/c1", json={}, headers=ida).json()["text"])  # {'outputs': {'result': 'paid 50'}, 'failed_calls': []}
print(payments)  # ['50 for A1, by ida']
```

Ida can't approve a refund that Ida asked for. Bo's second answer was refused, and the money was paid once. 🎉

## When something goes wrong

If the model can't be reached, or your process dies, the chat stays taken.

That's on purpose. You don't know what was done since the last save. So look before you set `taken` back to false.

**Did it happen while the agent went on?** Then nothing of that is saved. The client sends the same prompt again, and the agent may make the same calls again. But what an answer ran is saved, so that isn't run again.

**Did it happen while a run went on, after an answer?** Then look in the bank first.

!!! warning
    The run may have paid without being saved. Its question is still open, so the same answer pays again.

    You can also have `pay` give the bank [a key for each payment](nodes-errors.md#a-call-that-must-happen-once).

### When the chat is busy

Two people can answer two different calls at once, or somebody can answer while the agent is writing. Then the one who comes last gets a 409, and nothing has been done for it. The client sends the same answer again.

### When other tools wait too

This chat can only answer the questions of nodes.

Does your agent have other calls that wait, such as one for [approval](https://pydantic.dev/docs/ai/tools-toolsets/deferred-tools/#human-in-the-loop-tool-approval), or the `AskUser` of pydantic-ai-harness? Then it can't go on here. Show those to a person too, and give `build_results` an answer to each, as in [approvals and questions together](agents.md#approvals-and-questions-together).

## Recap

- Everything between two requests is JSON, so a person can take days to answer.
- Check first, then take the chat. Only a save gives it back.
- Save a run as soon as it has gone on.
- Send the client the questions, and never the saved run.
