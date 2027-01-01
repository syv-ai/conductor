# Nodes as an agent's tools

An agent is a language model that calls tools until it has an answer. `syv-conductor-ai` is built on [Pydantic AI](https://pydantic.dev/docs/ai/), and makes your nodes the tools of its agents. The model fills in a node's inputs, conductor checks them and runs the node, and the model is told what came of it.

```bash
uv add syv-conductor-ai "pydantic-ai-slim[anthropic]"
```

The package brings Pydantic AI without a model provider. You choose yours, as `anthropic` here.

## A first agent

```python
from dataclasses import dataclass
from typing import Annotated

from conductor import Ask, Context, NodeRegistry, Param, Run, make_graph
from conductor_ai import NodeToolset, tool_result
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
print(result.output)  # {"price":{"outputs":{"result":250},"failed_calls":[]},"refund":{"outputs":{"result":"ida paid 1 back for a"},"failed_calls":[]}}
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

A model chooses a tool by its description and fills it in by those of its inputs. It is given what a person is shown in an editor: a node's title and description, and for each input its title, its description and its choices with their titles and descriptions, also those of a model's fields. The suggestions of an input aren't sent, so write in its description what the model should know of them. The texts come from the docstring or from `Param`, as [Writing nodes for others](writing-nodes.md) says. For other words, or another language, give the toolset `registry.reword(...)`.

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
| complete | the outputs by name: `{"outputs": {"result": 250}, "failed_calls": []}` |
| complete, and a call failed under `Policy(on_failure="skip")` | the same, with the message of each failed call: `{"outputs": {"result": null}, "failed_calls": ["..."]}` |
| waiting for a person | nothing yet: the agent stops ("A node that asks a person") |
| declined | that the call failed, since a person was asked and said no, with the reason they gave |
| failed, or ended early in another way | that the call failed, with the message of `run.cause` |

- A tool has a schema of what it returns, as its `return_schema`. To send it to the model too, write `toolset.include_return_schemas()`.
- Conductor makes its own retries first, as the node's `Policy` says. A failure the model is told of is final, and isn't counted as one of its retries.
- To give a node a time limit, use `Policy(attempt_timeout=)`. A `timeout` you set on the tool itself, as Pydantic AI lets you, tells the model to try again, while a `def` node runs on to its end on its thread. So a node that pays could pay twice.
- A large table goes to the model whole. Return what it needs.
- An output with no JSON form, such as an open connection, ends the agent's run with a `RunError`. Keep such a node inside a subgraph.

## Which tools, and when

**Pick by the node.** `registry.filter` takes a predicate on the node and gives a registry, and a registry gives its ids:

```python
readers = NodeToolset(registry, registry.filter(lambda node: "read" in node.tags))
print(list(readers.tools))  # ['price']
```

The first argument is the whole registry, so a subgraph you pick still finds the nodes it is made of.

**Pick by the user, at each step.** The rest are Pydantic AI's own, and work on a `NodeToolset` as on any toolset. `filtered` is asked before each request to the model. `tool.metadata` has the node's `id`, `version`, `category`, `tags`, `extra` and `asks`:

```python
from pydantic_ai import RunContext, ToolDefinition


def allowed(ctx: RunContext[Services], tool: ToolDefinition) -> bool:
    return ctx.deps.user == "ida" or "read" in (tool.metadata or {})["tags"]


toolset = NodeToolset(registry, ["price", "refund"]).filtered(allowed)
```

**Ask for approval.** A person approves each call of these tools before it runs:

```python
writers = NodeToolset(registry, registry.filter(lambda node: "write" in node.tags))
careful = Agent(model, deps_type=Services, toolsets=[readers, writers.approval_required()], output_type=[str, DeferredToolRequests])
stopped = careful.run_sync("Refund A1.", deps=Services("ida"))
assert isinstance(stopped.output, DeferredToolRequests)
print([call.tool_name for call in stopped.output.approvals])  # ['refund']

approved = stopped.output.build_results(approve_all=True)
last = careful.run_sync(message_history=stopped.all_messages(), deferred_tool_results=approved, deps=Services("ida"))
print(isinstance(last.output, str))  # True
```

A wrong argument is refused before a person is asked. A call that waits for approval has no run yet. When it is approved, a node in it may still ask its own question.

**Change the names.** `prefixed` keeps two toolsets apart, and `renamed` gives a tool another name, by the name it has:

```python
shop = NodeToolset(registry, ["price", "refund"]).renamed({"pay_back": "refund"}).prefixed("shop")  # shop_price, shop_pay_back
```

**Hundreds of nodes.** With `toolset.defer_loading()` the model searches for the tools it needs.

`prepared` changes a tool's definition at each step, and `with_metadata` adds to its metadata. [Pydantic AI's page on toolsets](https://pydantic.dev/docs/ai/tools-toolsets/toolsets/) has them all.

**With [pydantic-ai-harness](https://pydantic.dev/docs/ai/harness/code-mode/),** `CodeMode()` has the model write Python that calls your nodes, typed by their schemas. A question or an approval inside that code would be an error. So a node that may ask stays a tool the model calls by itself. Keep the tools a person approves out of the code too, with `writers.approval_required().with_metadata(native_in_code_mode=True)`.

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


print(helper.run_sync("What did A1 cost?", deps=Services("ida")).output)  # {"price":{"outputs":{"result":250},"failed_calls":[]}}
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

run = run.answer(run.waiting[0], True).resume_sync()
results = stopped.output.build_results(calls={call.tool_call_id: tool_result(run)})
last = clerk.run_sync(message_history=stopped.all_messages(), deferred_tool_results=results)
print(last.output)  # {"approve":{"outputs":{"result":true},"failed_calls":[]}}
```

- The question is a `Waiting`, as in any run, so the form you draw for a graph's questions works here. [A chat with an agent over HTTP](agent-chat.md) has the whole of it.
- After an answer, the run may ask again. Then `run.waiting` has the next question, and the agent goes on waiting.
- `run.decline(waiting, reason="Offer 100 instead")` is a failed call to the model. It is told that a person said no, and the reason.
- Pydantic AI takes no new prompt while a call is open. If an answer may take days, hold the conversation until it comes, or answer the call yourself at once, with a text that says a person has it.
- The stored graph names the version of the node that asked. So a question lives through a deploy where the new version says `replaces=` the old one, as any waiting run does.

**Approvals and questions in one response** are answered together, each by its call's id:

```python
from typing import Any

both = Agent(TestModel(), deps_type=Services, toolsets=[NodeToolset(asking, ["approve"]), writers.approval_required()], output_type=[str, DeferredToolRequests])
stopped = both.run_sync("Refund A1.", deps=Services("ida"))
requests = stopped.output
assert isinstance(requests, DeferredToolRequests)

told: dict[str, Any] = {}
for call in requests.calls:
    held = requests.metadata[call.tool_call_id]
    run = Run.from_json(held["run"], Graph.compile(held["graph"], asking))
    told[call.tool_call_id] = tool_result(run.answer(run.waiting[0], True).resume_sync())
results = requests.build_results(approvals={call.tool_call_id: True for call in requests.approvals}, calls=told)
last = both.run_sync(message_history=stopped.all_messages(), deferred_tool_results=results, deps=Services("ida"))
print(isinstance(last.output, str))  # True
```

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
from conductor_ai import NodeToolset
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
