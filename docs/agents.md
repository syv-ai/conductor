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
- To offer every node, write `NodeToolset(registry, registry)`, since a registry gives its ids. A node added later is then offered too.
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

A model chooses a tool by its description and fills it in by those of its inputs. It is given what a person is shown in an editor: a node's title and description, and for each input its title, its description and its choices with their titles. They come from the docstring or from `Param`, as [Writing nodes for others](writing-nodes.md) says. For other words, or another language, give the toolset `registry.with_titles(...)`.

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

The name is made from the id alone, so a saved conversation finds its tool again in any process. Two of the nodes you name, or two inputs of one, that would have one name are refused where the toolset is made. The names inside a value, such as a table's columns, are sent as they are.

**A node that can't be a tool** is refused where the toolset is made. An input that is `constant_only` is never offered to a model: whoever builds the graph sets it. So a node with such an input and no default can't run on what a model gives it. Set the input in a subgraph, and name the subgraph.

## What the model is told

| The run | The model is told |
|---|---|
| a wrong argument | what is wrong with each, so it can try again; it counts against the agent's `retries`, which is 1 unless you set it |
| complete | the outputs by name: `{"result": 250}` |
| complete, and a call failed under `Policy(on_failure="skip")` | the outputs, and the message of each failed call: `{"outputs": {"result": null}, "failed_calls": ["..."]}` |
| waiting for a person | nothing yet: the agent stops ("A node that asks a person") |
| failed, declined, or ended early in another way | that the call failed, with the message of `run.cause` |

- Conductor makes its own retries first, as the node's `Policy` says. A failure the model is told of is final, and isn't counted as one of its retries.
- To give a node a time limit, use `Policy(attempt_timeout=)`. A `timeout` you set on the tool itself, as Pydantic AI lets you, tells the model to try again, while a `def` node runs on to its end on its thread. So a node that pays could pay twice.
- A large table goes to the model whole. Return what it needs.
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

A wrong argument is refused before a person is asked to approve the call.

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
- `run.with_decline(...)` is a failed call to the model.
- Pydantic AI takes no new prompt while a call is open. If an answer may take days, hold the conversation until it comes, or answer the call yourself at once, with a text that says a person has it.
- The stored graph names the version of the node that asked. So a question lives through a deploy where the new version says `replaces=` the old one, as any waiting run does.

## What a model and a client may see

- **A node's error message goes to the model's provider.** That is the text of a `NodeError` or an `ExternalError`, as its author wrote it. Write nothing in it that may not leave your servers. The `ctx` of a `NodeError` isn't sent, and for any other exception conductor sends the class's name and not its text.
- **A tool's description is read as your own words.** If your users write nodes, they write descriptions, and a description can tell the model what to do. Unless you say who wrote it, Pydantic AI gives it to the model as the application's own. Say so by lowering each tool's `description_authority`, which needs the toolset to have an `id`. The model then gets the tools as data, behind one tool that calls them:

```python
from dataclasses import replace


def written_by_a_user(ctx: RunContext[Services], tools: list[ToolDefinition]) -> list[ToolDefinition]:
    return [replace(tool, description_authority="user") for tool in tools]


theirs = NodeToolset(registry, ["price"], id="theirs").prepared(written_by_a_user)
```

- **A waiting call's metadata has the whole saved run,** with every input and every result so far. Store the `DeferredToolRequests` on your side, and send a client `run.waiting` alone. Pydantic AI's adapters for a frontend may send a call's metadata on, so check what yours sends.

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

This is a whole chat with two routes. One takes a prompt. The other takes a person's answers and approvals. Everything between two requests is JSON, so any process can take the next one. A scripted model stands in for a real one.

<!-- the Python from here runs by itself -->

```python
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Any

from conductor import Ask, Context, Graph, NodeRegistry, Param, Run, Waiting
from conductor_providers.fastapi import RefusalRoute
from conductor_pydantic_ai import NodeToolset, tool_result
from fastapi import APIRouter, Depends, FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, TypeAdapter
from pydantic_ai import Agent, DeferredToolRequests, RunContext, ToolDefinition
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


@registry.node("refund", asks=True)
def refund(ctx: Context[Services], order: str, amount: Annotated[int, Param(ge=1)]) -> bool:
    """Has a person approve a refund."""
    raise Ask(f"{ctx.user}: refund {amount} for {order}?")


@registry.node("close", tags=["write"])
def close(order: str) -> str:
    """Closes an order."""
    return f"closed {order}"


# The agent.


def scripted(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """In place of a real model: calls both tools, and then says what came of them."""
    returned = [p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]
    if returned:
        return ModelResponse([TextPart(", ".join(f"{p.tool_name}: {p.content}" for p in returned))])
    return ModelResponse(
        [
            ToolCallPart("refund", {"order": "A1", "amount": 50}, tool_call_id="call-1"),
            ToolCallPart("close", {"order": "A1"}, tool_call_id="call-2"),
        ]
    )


def writes(ctx: RunContext[Services], tool: ToolDefinition, arguments: dict[str, Any]) -> bool:
    return "write" in (tool.metadata or {})["tags"]


agent = Agent(
    FunctionModel(scripted),  # yours: "anthropic:claude-sonnet-5-6"
    deps_type=Services,
    toolsets=[NodeToolset(registry, ["refund", "close"]).approval_required(writes)],
    output_type=[str, DeferredToolRequests],
)

# What you keep of a chat, and what you send a client.

REQUESTS = TypeAdapter(DeferredToolRequests)


class Chat(BaseModel):
    messages: str = "[]"
    requests: str | None = None


chats: dict[str, str] = {}  # yours: a table in your database, with who may see each chat


class Approval(BaseModel):
    tool: str
    arguments: dict[str, Any]


class Reply(BaseModel):
    text: str | None = None
    questions: dict[str, list[Waiting]] = {}  # by tool call; never the saved run
    approvals: dict[str, Approval] = {}  # by tool call


def waiting_run(requests: DeferredToolRequests, call_id: str) -> Run[Services]:
    held = requests.metadata[call_id]
    return Run.from_json(held["run"], Graph.compile(held["graph"], registry))


def keep(
    chat_id: str, messages: Sequence[ModelMessage], output: str | DeferredToolRequests
) -> Reply:
    """Stores the chat, and returns what a client is sent of it."""
    chat = Chat(messages=ModelMessagesTypeAdapter.dump_json(list(messages)).decode())
    if isinstance(output, str):
        reply = Reply(text=output)
    else:
        chat.requests = REQUESTS.dump_json(output).decode()
        reply = Reply(
            questions={
                call.tool_call_id: waiting_run(output, call.tool_call_id).waiting
                for call in output.calls
            },
            approvals={
                call.tool_call_id: Approval(tool=call.tool_name, arguments=call.args_as_dict())
                for call in output.approvals
            },
        )
    chats[chat_id] = chat.model_dump_json()
    return reply


# The routes. RefusalRoute makes a wrong answer a 422 that says what is wrong.

router = APIRouter(route_class=RefusalRoute)


def services() -> Services:
    return Services("ida")  # yours: who is calling


class Prompt(BaseModel):
    text: str


class Answers(BaseModel):
    answers: dict[str, dict[str, Any]] = {}  # by tool call, then by the question's waiting id
    approvals: dict[str, bool] = {}  # by tool call


@router.post("/chats/{chat_id}")
async def say(
    chat_id: str, prompt: Prompt, deps: Annotated[Services, Depends(services)]
) -> Reply:
    chat = Chat.model_validate_json(chats.get(chat_id, "{}"))
    messages = ModelMessagesTypeAdapter.validate_json(chat.messages)
    result = await agent.run(prompt.text, deps=deps, message_history=messages)
    return keep(chat_id, result.all_messages(), result.output)


@router.post("/chats/{chat_id}/answers")
async def answer(
    chat_id: str, body: Answers, deps: Annotated[Services, Depends(services)]
) -> Reply:
    """Takes an answer or an approval for every call that waits, all at once."""
    chat = Chat.model_validate_json(chats[chat_id])
    messages = ModelMessagesTypeAdapter.validate_json(chat.messages)
    requests = REQUESTS.validate_json(chat.requests or "{}")
    answered = {  # every answer is checked before any run goes on
        call_id: waiting_run(requests, call_id).with_answers(given)
        for call_id, given in body.answers.items()
    }
    runs = {call_id: await run.resume(context=deps) for call_id, run in answered.items()}
    if any(run.waiting for run in runs.values()):  # a run asks again, so the agent goes on waiting
        for call_id, run in runs.items():
            requests.metadata[call_id]["run"] = run.to_json()
        return keep(chat_id, messages, requests)
    results = requests.build_results(
        calls={call_id: tool_result(run) for call_id, run in runs.items()},
        approvals=body.approvals,
    )
    result = await agent.run(deps=deps, message_history=messages, deferred_tool_results=results)
    return keep(chat_id, result.all_messages(), result.output)


app = FastAPI()
app.include_router(router)

# A person's side of it.

client = TestClient(app)
first = client.post("/chats/c1", json={"text": "Refund A1, and close it."}).json()
[question] = first["questions"]["call-1"]
print(question["prompt"])  # ida: refund 50 for A1?
print(first["approvals"])  # {'call-2': {'tool': 'close', 'arguments': {'order': 'A1'}}}

wrong = client.post("/chats/c1/answers", json={"answers": {"call-1": {question["id"]: "yes"}}})
print(wrong.status_code)  # 422

body = {"answers": {"call-1": {question["id"]: True}}, "approvals": {"call-2": True}}
last = client.post("/chats/c1/answers", json=body).json()
print(last["text"])  # refund: {'result': True}, close: {'result': 'closed A1'}
```
