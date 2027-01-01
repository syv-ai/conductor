# Nodes as an agent's tools

An agent is a language model that calls tools until it has an answer. `syv-conductor-pydantic-ai` makes your nodes the tools of a [Pydantic AI](https://pydantic.dev/docs/ai/) agent. The model fills in a node's inputs, conductor checks them and runs the node, and the model is told what came of it.

```bash
uv add syv-conductor-pydantic-ai "pydantic-ai-slim[anthropic]"
```

The package brings Pydantic AI without a model provider. You choose yours, as `anthropic` here.

## A first agent

```python
from dataclasses import dataclass
from typing import Annotated

from conductor import Ask, Context, NodeRegistry, Param, Run, make_graph
from conductor_pydantic_ai import NodeToolset, tool_result
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.models.test import TestModel


@dataclass(frozen=True)
class Services:
    user: str


registry = NodeRegistry(context_type=Services)


@registry.node("price", tags=["read"])
def price(order: str) -> int:
    """Finds what an order cost.

    Args:
        order: The order's number, such as A1.
    """
    return 250


@registry.node("refund", tags=["write"])
def refund(ctx: Context[Services], order: str, amount: Annotated[int, Param(ge=1)]) -> str:
    """Pays an amount back to the customer of an order."""
    return f"{ctx.user} paid {amount} back for {order}"


model = TestModel()  # yours: "anthropic:claude-sonnet-5-6"
agent = Agent(model, deps_type=Services, toolsets=[NodeToolset(registry, ["price", "refund"])])
result = agent.run_sync("What did A1 cost?", deps=Services("ida"))
print(result.output)  # {"price":{"result":250},"refund":{"result":"ida paid 1 back for a"}}
```

`TestModel` is Pydantic AI's model for tests. It calls every tool once, with arguments made up from the schema, and no request is sent.

- **The model can call every node you name, by itself and with any arguments the node takes.** Say a subgraph has a person approve before it pays. Name the subgraph and not the node that pays, or the model can pay with nobody asked. The subgraph finds its own nodes in the registry, and they are no tools.
- To offer every node, write `NodeToolset(registry, registry)`, since a registry gives its ids. A node added later is then offered too. Every node must then be one that [can be a tool](#what-the-model-reads): the registry of `conductor_nodes` has some that can't, such as `control-switch`.
- A subgraph is a tool as a node is. To make a whole graph one, add it as a subgraph: `registry.subgraph("refund-order", record)`.
- The agent's `deps` is the run's context. A registry with no `context_type` goes with any `deps`.
- A node runs as in any graph: its `Policy` holds, also across calls the model makes at once, and a `def` node never blocks the event loop.
- The toolset has the nodes as they were in the registry when it was made.

## What the model reads

```python
tool = NodeToolset(registry, ["price"]).tools["price"].tool_def
print(tool.name)  # price
print(repr(tool.description))  # 'Price\nFinds what an order cost.'
print(tool.parameters_json_schema["properties"])  # {'order': {'type': 'string', 'description': "The order's number, such as A1."}}
```

A model chooses a tool by its description and fills it in by those of its inputs. It is given what a person is shown in an editor: a node's title and description, and for each input its title, its description and its choices with their titles and descriptions. The suggestions of an input aren't sent, so write in its description what the model should know of them. The texts come from the docstring or from `Param`, as [Writing nodes for others](writing-nodes.md) says. For other words, or another language, give the toolset `registry.with_titles(...)`.

**Names.** Model providers take fewer names than conductor does. A tool is named by its node's id, and each character that isn't an ASCII letter, a digit, `_` or `-` is written `_`. A name that would start with a digit or `-` gets a `_` in front, and the whole is cut at 64 characters. The inputs are named the same way:

```python
greeting = NodeRegistry()


@greeting.node("greet")
def greet(name: str) -> str:
    """Greets a person."""
    return f"Hello {name}"


greeting.subgraph("greet:v2", make_graph(greet, inputs={"full name": "greet.name"}))
tool = NodeToolset(greeting, ["greet:v2"]).tools["greet_v2"].tool_def
print(tool.parameters_json_schema["properties"])  # {'full_name': {'type': 'string', 'description': 'full name'}}
print(tool.metadata and tool.metadata["id"])  # greet:v2
```

The name is made from the id alone, so a saved conversation finds its tool again in any process. Two of the nodes you name, or two inputs of one, that would have one name are refused where the toolset is made. The names inside a value, such as a table's columns, are sent as they are. Pydantic AI's `prefixed` makes a name longer and doesn't cut it, so keep prefix and name within 64. And an agent with a typed output has a tool of its own, `final_result`, so a node can't go by that name there.

**A node that can't be a tool** is refused where the toolset is made. An input that is `constant_only` is never offered to a model: whoever builds the graph sets it. So a node with such an input and no default can't run on what a model gives it. Set the input in a subgraph, and name the subgraph.

## What the model is told

| The run | The model is told |
|---|---|
| a wrong argument | what is wrong with each, so it can try again; it counts against the agent's `retries`, which is 1 unless you set it |
| complete | the outputs by name: `{"result": 250}` |
| complete, and a call failed under `Policy(on_failure="skip")` | the outputs, and the message of each failed call: `{"outputs": {"result": null}, "failed_calls": ["..."]}` |
| waiting for a person | nothing yet: the agent stops ("A node that asks a person") |
| declined | that the call failed, since a person was asked and said no, with the reason they gave |
| failed, or ended early in another way | that the call failed, with the message of `run.cause` |

- Conductor makes its own retries first, as the node's `Policy` says. A failure the model is told of is final, and isn't counted as one of its retries.
- To give a node a time limit, use `Policy(attempt_timeout=)`. A `timeout` you set on the tool itself, as Pydantic AI lets you, tells the model to try again, while a `def` node runs on to its end on its thread. So a node that pays could pay twice.
- A large table goes to the model whole. Return what it needs.
- Arguments that are JSON but no object, such as `[1]` or `null`, end the agent's run with a `TypeError`. Pydantic AI hands a tool its arguments by name, and does so before the tool can refuse them.
- An output with no JSON form, such as an open connection, ends the agent's run with a `RunError`. Keep such a node inside a subgraph.

## Which tools, and when

Pydantic AI's own wrappers do this. `tool.metadata` has the node's `id`, `version`, `category`, `tags`, `extra` and `asks`:

```python
from typing import Any

from pydantic_ai import RunContext, ToolDefinition


def writes(ctx: RunContext[Services], tool: ToolDefinition, arguments: dict[str, Any]) -> bool:
    return "write" in (tool.metadata or {})["tags"]


toolset = NodeToolset(registry, ["price", "refund"])
readers = toolset.filtered(lambda ctx, tool: "read" in (tool.metadata or {})["tags"])
careful = toolset.approval_required(writes)  # a person approves each call of a node that writes
searched = toolset.defer_loading()  # hundreds of nodes: the model searches for the tools it needs
```

A wrong argument is refused before a person is asked to approve the call. A call that waits for approval is in the `approvals` of the agent's `DeferredToolRequests`, and has no run yet. [The chat below](#a-chat-over-http) handles the questions of nodes alone, so add approvals to it before you use `approval_required` there, as [Pydantic AI's page](https://pydantic.dev/docs/ai/tools-toolsets/deferred-tools/#human-in-the-loop-tool-approval) shows.

**With [pydantic-ai-harness](https://pydantic.dev/docs/ai/harness/code-mode/),** `CodeMode()` has the model write Python that calls your nodes as functions. A node that may ask a person is left out of that code, by `native_in_code_mode` in its metadata, and stays a tool the model calls by itself. So its question stops the agent as it does anywhere. Inside the code it would be an error, and the model would try again, with whatever the code had already done.

**Nodes that differ from one run to the next,** such as those a user wrote, go in a function that makes the toolset. With `per_run_step=False` it is made once for a run, and not again for each request to the model:

```python
def nodes_of(user: str) -> NodeRegistry[Services]:
    return registry  # yours: the nodes this user has


def offered_to(user: str) -> list[str]:
    return ["price"]  # yours: the ids of those the model may call


helper = Agent(model, deps_type=Services)


@helper.toolset(per_run_step=False)
def nodes_of_the_user(ctx: RunContext[Services]) -> NodeToolset[Services]:
    return NodeToolset(nodes_of(ctx.deps.user), offered_to(ctx.deps.user))


print(helper.run_sync("What did A1 cost?", deps=Services("ida")).output)  # {"price":{"result":250}}
```

Offer only ids the user's registry has. Any other is a `KeyError`, which ends the agent's run.

## A node that asks a person

When a node raises `Ask`, the agent stops, and its output is Pydantic AI's `DeferredToolRequests`. The call's metadata has the run that waits, in two parts: `graph`, the record of the tool's graph, and `run`, the saved run. Read the run back, answer it, let it go on, and give the agent what `tool_result` makes of it:

```python
from conductor import Graph

asking = NodeRegistry()


@asking.node("approve", asks=True)
def approve(amount: int) -> bool:
    """Has a person approve an amount."""
    raise Ask(f"Approve {amount}?")


clerk = Agent(TestModel(), toolsets=[NodeToolset(asking, ["approve"])], output_type=[str, DeferredToolRequests])
stopped = clerk.run_sync("Get 500 approved.")
assert isinstance(stopped.output, DeferredToolRequests)
[call] = stopped.output.calls
held = stopped.output.metadata[call.tool_call_id]
run = Run.from_json(held["run"], Graph.compile(held["graph"], asking))
print(run.waiting[0].prompt)  # Approve 0?

run = run.with_answers(run.waiting[0], True).resume_sync()
results = stopped.output.build_results(calls={call.tool_call_id: tool_result(run)})
last = clerk.run_sync(message_history=stopped.all_messages(), deferred_tool_results=results)
print(last.output)  # {"approve":{"result":true}}
```

- The question is a `Waiting`, as in any run, so the form you draw for a graph's questions works here. [A chat over HTTP](#a-chat-over-http) has the whole of it.
- After an answer, the run may ask again. Then `run.waiting` has the next question, and the agent goes on waiting.
- `run.with_decline(waiting, reason="Offer 100 instead")` is a failed call to the model. It is told that a person said no, and the reason.
- Pydantic AI takes no new prompt while a call is open. If an answer may take days, hold the conversation until it comes, or answer the call yourself at once, with a text that says a person has it.
- The stored graph names the version of the node that asked. So a question lives through a deploy where the new version says `replaces=` the old one, as any waiting run does.

## What a model and a client may see

- **A node's error message goes to the model's provider.** That is the text of a `NodeError` or an `ExternalError`, as its author wrote it. Write nothing in it that may not leave your servers. The `ctx` of a `NodeError` isn't sent, and for any other exception conductor sends the class's name and not its text. The reason a person gives for a decline is sent.
- **A tool's description is read as your own words.** If your users write nodes, they write descriptions, and a description can tell the model what to do. Unless you say who wrote it, Pydantic AI gives it to the model as the application's own. Say so by lowering each tool's `description_authority`, which needs the toolset to have an `id`. The model then gets the tools as data, behind one tool that calls them:

```python
from dataclasses import replace


def written_by_a_user(ctx: RunContext[Services], tools: list[ToolDefinition]) -> list[ToolDefinition]:
    return [replace(tool, description_authority="user") for tool in tools]


theirs = NodeToolset(registry, ["price"], id="theirs").prepared(written_by_a_user)
```

- **A waiting call's metadata has the whole saved run,** with every input and every result so far. Store the `DeferredToolRequests` on your side, and send a client `run.waiting` alone. Pydantic AI's adapters for a frontend may send a call's metadata on, so check what yours sends. Pydantic AI's instrumentation writes the agent's output into your traces, and so the saved run too.
- **`run.waiting` has the inputs of the node that asks.** In a subgraph they may come from another node, and the model never saw them. So give a node that asks only what the person may see.

## Progress from inside a node

A value a node gives `emit` goes into the agent's event stream when it is a Pydantic AI `CustomEvent`. Name the class as the registry's `event_type`:

<!-- the Python from here runs by itself -->

```python
import asyncio
from dataclasses import dataclass

from conductor import NodeRegistry, emit
from conductor_pydantic_ai import NodeToolset
from pydantic_ai import Agent, CustomEvent
from pydantic_ai.models.test import TestModel


@dataclass(kw_only=True)
class PageRead(CustomEvent):
    page: int


reading = NodeRegistry(event_type=PageRead)


@reading.node("read")
def read(text: str) -> int:
    """Reads a text, a page at a time."""
    emit(PageRead(page=1))
    return 1


async def pages_read() -> list[int]:
    agent = Agent(TestModel(), toolsets=[NodeToolset(reading, ["read"])])
    async with agent.run_stream_events("Read it.") as events:
        return [event.page async for event in events if isinstance(event, PageRead)]


print(asyncio.run(pages_read()))  # [1]
```

Pydantic AI adds the tool's name and the call's id to the event. Its adapters for a frontend send such an event on to the client, unless the class says `ui=False`: `class PageRead(CustomEvent, ui=False)`.

## A chat over HTTP

This is a whole chat with two routes. One takes a prompt, and the other a person's answers. Everything between two requests is JSON, so any process can take the next one. A scripted model stands in for a real one.

`refund` pays once a person has approved, so the host takes care that no answer pays twice:

- A chat is taken before anything else is done with it, and refused while it is taken. So of two clicks, one pays.
- Answers are refused unless they are to exactly the questions that are open. Nothing runs before that is known.
- Each run that has gone on is saved before the agent is called. A call that is done waits there for one that asks again.

Only nodes' questions are answered here. Another tool may defer a call too, such as the harness's `AskUser`. Its metadata has no `run`, so `runs_of` leaves it out, and the agent can't go on until you add a result for it beside the nodes'.

<!-- the Python from here runs by itself -->

```python
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Annotated, Any

from conductor import Ask, Context, Graph, InvalidCallError, NodeRegistry, Run, Waiting, make_graph
from conductor_providers.fastapi import RefusalRoute
from conductor_pydantic_ai import NodeToolset, tool_result
from fastapi import APIRouter, Depends, FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel, TypeAdapter
from pydantic_ai import Agent, AgentRunResult, DeferredToolRequests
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
    toolsets=[NodeToolset(registry, ["refund"])],
    output_type=[str, DeferredToolRequests],
)

# What you keep of a chat, and what you send a client.

REQUESTS = TypeAdapter(DeferredToolRequests)


class Chat(BaseModel):
    messages: str = "[]"
    requests: str = "{}"  # the calls that wait, with their runs
    taken: bool = False


class Reply(BaseModel):
    text: str | None = None
    questions: dict[str, list[Waiting]] = {}  # by tool call; never the saved run


chats: dict[str, str] = {}  # yours: a table in your database, with who may see each chat


@contextmanager
def taken(chat_id: str) -> Iterator[Chat]:
    """Takes a chat, and gives it back if the request is refused. ``keep`` gives it back otherwise."""
    # yours, in one statement: UPDATE chats SET taken = true WHERE id = ... AND NOT taken
    chat = Chat.model_validate_json(chats.get(chat_id, "{}"))
    if chat.taken:
        raise HTTPException(409, "This chat is busy with another request.")
    save(chat_id, chat, taken=True)
    try:
        yield chat
    except (HTTPException, InvalidCallError):
        save(chat_id, chat, taken=False)
        raise


def save(chat_id: str, chat: Chat, *, taken: bool) -> None:
    chats[chat_id] = chat.model_copy(update={"taken": taken}).model_dump_json()


def runs_of(requests: DeferredToolRequests) -> dict[str, Run[Services]]:
    """The run of each call of a node. A call that another tool deferred has none, and is left out."""
    return {
        call_id: Run.from_json(held["run"], Graph.compile(held["graph"], registry))
        for call_id, held in requests.metadata.items()
        if "run" in held
    }


def open_questions(requests: DeferredToolRequests) -> dict[str, list[Waiting]]:
    return {call_id: run.waiting for call_id, run in runs_of(requests).items() if run.waiting}


def keep(chat_id: str, result: AgentRunResult[str | DeferredToolRequests]) -> Reply:
    """Saves the chat as the agent left it, and says what a client is sent of it."""
    chat = Chat(messages=result.all_messages_json().decode())
    if isinstance(result.output, str):
        save(chat_id, chat, taken=False)
        return Reply(text=result.output)
    chat.requests = REQUESTS.dump_json(result.output).decode()
    save(chat_id, chat, taken=False)
    return Reply(questions=open_questions(result.output))


# The routes. RefusalRoute makes a wrong answer a 422 that says what is wrong.

router = APIRouter(route_class=RefusalRoute)


def services() -> Services:
    return Services("ida")  # yours: who is calling


class Prompt(BaseModel):
    text: str


class Answers(BaseModel):
    answers: dict[str, dict[str, Any]]  # by tool call, then by the question's waiting id


@router.post("/chats/{chat_id}")
async def say(
    chat_id: str, prompt: Prompt, deps: Annotated[Services, Depends(services)]
) -> Reply:
    with taken(chat_id) as chat:
        if REQUESTS.validate_json(chat.requests).calls:
            raise HTTPException(409, "Send the answers first.")
        messages = ModelMessagesTypeAdapter.validate_json(chat.messages)
        return keep(chat_id, await agent.run(prompt.text, deps=deps, message_history=messages))


@router.post("/chats/{chat_id}/answers")
async def answer(
    chat_id: str, body: Answers, deps: Annotated[Services, Depends(services)]
) -> Reply:
    with taken(chat_id) as chat:
        requests = REQUESTS.validate_json(chat.requests)
        asked = {
            call_id: {waiting.id for waiting in questions}
            for call_id, questions in open_questions(requests).items()
        }
        if not requests.calls or asked != {call_id: set(given) for call_id, given in body.answers.items()}:
            raise HTTPException(409, "Answer every open question, and no other.")
        runs = runs_of(requests)
        answered = {
            call_id: runs[call_id].with_answers(given) for call_id, given in body.answers.items()
        }
        for call_id, run in answered.items():
            requests.metadata[call_id]["run"] = (await run.resume(context=deps)).to_json()
            chat.requests = REQUESTS.dump_json(requests).decode()
            save(chat_id, chat, taken=True)
        if questions := open_questions(requests):
            save(chat_id, chat, taken=False)
            return Reply(questions=questions)
        results = requests.build_results(
            calls={call_id: tool_result(run) for call_id, run in runs_of(requests).items()}
        )
        messages = ModelMessagesTypeAdapter.validate_json(chat.messages)
        result = await agent.run(deps=deps, message_history=messages, deferred_tool_results=results)
        return keep(chat_id, result)


app = FastAPI()
app.include_router(router)

# A person's side of it.

client = TestClient(app)
first = client.post("/chats/c1", json={"text": "Refund A1."}).json()
[question] = first["questions"]["call-1"]
print(question["prompt"])  # Pay 50 back for A1?

wrong = client.post("/chats/c1/answers", json={"answers": {"call-1": {question["id"]: "yes"}}})
print(wrong.status_code)  # 422

right = {"answers": {"call-1": {question["id"]: True}}}
print(client.post("/chats/c1/answers", json=right).json()["text"])  # {'result': 'paid 50'}
print(client.post("/chats/c1/answers", json=right).status_code)  # 409
print(payments)  # ['50 for A1, by ida']
```

**If the model can't be reached, or the process dies, the chat stays taken.** What was done since the last save isn't known, so look before you set `taken` back to false. A tool the agent called by itself since then may be called again. What the client sends next depends on where the chat stopped:

- **On a prompt:** nothing of it is saved, so the client sends it again.
- **After every answered run had gone on:** the runs are saved with what they did. With no question open, the client sends `{"answers": {}}`, and the agent is told of them. The refund isn't paid again.
- **While a run went on:** it may have paid without being saved. Its question is still open, and the same answer pays again. So look in the bank first, or have `pay` give the bank [a key for each payment](writing-nodes.md#a-call-that-must-happen-once). The ledger of the harness's [`StepPersistence`](https://pydantic.dev/docs/ai/harness/step-persistence/) doesn't replace the key: here your own code resumes the run, outside the agent, so the ledger doesn't see the payment.
