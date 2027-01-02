# Nodes as an agent's tools

With `syv-conductor-ai` you can give your [nodes](glossary.md#node) to an [agent](glossary.md#agent), as the [tools](glossary.md#tool) it can call.

An agent is a language model that calls tools until it has an answer. And your nodes make good tools, since they already have types, checks, descriptions and retries.

The package is built on [Pydantic AI](https://pydantic.dev/docs/ai/).

!!! tip
    Do you want it the other way round, with a model as a node in your graph? See [A model in your graph](model-in-a-graph.md).

## Install it

```bash
uv add syv-conductor-ai "pydantic-ai-slim[anthropic]"
```

Pydantic AI comes with the package, but without a model provider. You choose yours. Here it's `anthropic`.

## A first agent

Let's make an agent that can look up what an order cost, and pay money back:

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

The two functions are normal nodes. `NodeToolset(registry, ["price", "refund"])` makes tools of them, and the agent gets them as a [toolset](glossary.md#toolset).

For each call the model makes, conductor will:

- Check what the model filled in against your types.
- Run the node, as in any [graph](glossary.md#graph). Its `Policy` holds, also when the model makes many calls at once.
- Tell the model what came of it.

The agent's `deps` is the run's [context](glossary.md#context). That's how `refund` knows that the user is Ida. If your registry has no `context_type`, you can use any `deps` you like.

!!! tip
    `TestModel` is Pydantic AI's model for tests. It calls every tool once, with arguments it makes up, and sends nothing over the network. So you can run this without an API key.

!!! note "`def` or `async def`?"
    Both work. A `def` node never blocks the event loop.

### Choose what the model can do

!!! warning
    The model can call every node you name, by itself, and with any arguments the node takes.

Say you have a [subgraph](subgraphs.md) where a person approves, and then a node pays. Name the subgraph, and not the node that pays. If you name them both, the model can pay without asking anybody.

The subgraph still finds its own nodes in the registry. They don't become tools.

So to make a whole graph a tool, add it as a subgraph with `registry.subgraph("refund-order", record)`, and name that. Do you have many graphs? Then give the agent [two tools that run any of them](#let-the-agent-run-your-graphs).

Do you want to offer every node? Write `NodeToolset(registry, registry)`. Then each of them has to be one that [can be a tool](#a-node-that-cant-be-a-tool). `control-switch` and `text-template` in `conductor_nodes` can't.

A toolset has the nodes that were in the registry when you made it. If you add a node and make the toolset again, `NodeToolset(registry, registry)` offers the new one too.

## What the model reads

A model picks a tool by its description, and fills it in by the descriptions of its inputs. So it pays to write good ones.

You can see what it gets:

```python
tool = NodeToolset(registry, ["price"]).tools["price"].tool_def
print(tool.name)  # price
print(repr(tool.description))  # 'Price\nFinds what an order cost.'
print(tool.parameters_json_schema["properties"])  # {'order': {'type': 'string', 'description': "The order's number, such as A1."}}
```

It's the same as a person sees in an editor:

- The node's title and description.
- The title and description of each input, and of the fields, when an input is a model.
- The choices, with their titles and descriptions.

They come from the docstring or from `Param`, as you can read in [writing nodes for others](writing-nodes.md).

!!! tip
    The suggestions of an input aren't sent. If the model should know about them, write it in the description.

Do you want other words for the model, or another language? Give the toolset `registry.reword(...)`.

### The names

Model providers allow fewer characters in a name than conductor does. So some names change a little:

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

The tool has the name of its node, but:

- Each character that isn't an ASCII letter, a digit, `_` or `-` becomes `_`.
- If it would start with a digit or `-`, it gets a `_` in front.
- It's cut at 64 characters.

The inputs are named in the same way. Names inside a value, such as the columns of a table, are sent as they are.

The name comes only from the id. So when you load a saved conversation in another process, it finds its tools again.

!!! note "When two names clash"
    If two nodes, or two inputs of one node, get the same name, you get an error when you make the toolset.

    An agent with a typed output has a tool of its own called `final_result`. So a node can't have that name there.

### A node that can't be a tool

Some inputs take only a constant. They are `constant_only`, and it's the person who builds the graph who sets them. A model never sees them.

So if a node has one of those, and it has no default, the model can't run it. You get an error when you make the toolset.

What to do? Put the node in a subgraph, set the input there, and name the subgraph.

## What the model is told

After a call, the model gets one of these:

| What happened | What the model is told |
|---|---|
| An argument was wrong | What is wrong with each one, so it can try again |
| The node is done | The outputs by name: `{"outputs": {"result": 250}, "failed_calls": []}` |
| It's done, but a call failed under `Policy(on_failure="skip")` | The same, with the message of each failed call: `{"outputs": {"result": null}, "failed_calls": ["..."]}` |
| It waits for a person | Nothing yet. The agent stops, and [you ask the person](#a-node-that-asks-a-person). |
| The person declined | That the call failed, since a person was asked and said no, with their reason |
| It failed, or ended early in another way | That the call failed, with the message of `run.cause` |

**How many tries does the model get?** A wrong argument counts against the agent's `retries`. That's 1, unless you set it.

A node that fails is different. Conductor makes the retries in the node's `Policy` first. When the model hears about the failure, it's final, and it doesn't count as one of the model's retries.

**What if the result is big?** A large table goes to the model whole. So return only what it needs.

**What if the result isn't JSON?** An output such as an open connection ends the agent's run with a `RunError`. Keep that node inside a subgraph.

!!! warning "Set time limits on the node, not on the tool"
    Use `Policy(attempt_timeout=)`.

    Pydantic AI also has a `timeout` for a tool, but don't use it here. It tells the model to try again, while a `def` node is still running on its thread. So a node that pays could pay twice.

!!! tip
    The model can also be told beforehand what a tool returns. Write `toolset.include_return_schemas()`.

### Stop the agent when a tool fails

When a node fails, the model is told, and goes on. Often that's what you want: there was no such order, so it asks for another number.

But what if the node has a bug, or the service it calls is down? Then the model may answer without what it asked for. If you'd rather stop, put a toolset of your own around this one:

```python
from typing import Any

from conductor import RunError
from pydantic_ai import RunContext, ToolFailed, ToolsetTool, WrapperToolset


class StopsOnFaults(WrapperToolset[Services]):
    async def call_tool(self, name: str, tool_args: dict[str, Any], ctx: RunContext[Services], tool: ToolsetTool[Services]) -> Any:
        try:
            return await super().call_tool(name, tool_args, ctx, tool)
        except ToolFailed as failed:
            match failed.__cause__:
                case RunError(problems=[problem]) as error if problem.type != "node_error":
                    raise error
            raise
```

The `ToolFailed` is what the model would be told. Its `__cause__` is a `RunError`, and it has the [problem](glossary.md#problem) that ended the run. If the node has a bug, its traceback is in the log.

Here a `NodeError` still goes to the model, since that's a node that says no in its own words. Did you give it a `type` of its own? Then that's the problem's type, so list those the model may be told. Anything else ends the agent's run:

```python
unsure = NodeRegistry(context_type=Services)


@unsure.node("stock")
def stock(item: str) -> int:
    """Counts what is left of an item."""
    return {"lamp": 3}[item]


keeper = Agent(model, deps_type=Services, toolsets=[StopsOnFaults(NodeToolset(unsure, ["stock"]))])
try:
    keeper.run_sync("How many chairs are left?", deps=Services("ida"))
except RunError as error:
    print(error.problems[0].type)  # execution_failed
```

!!! note
    If the model made several calls at once, a `def` node that had begun still finishes.

!!! warning "With `CodeMode`"
    Inside [code that the model writes](#let-the-model-write-code), your error is only an exception in that code, and the model goes on. So keep these tools out of it: `StopsOnFaults(...).with_metadata(native_in_code_mode=True)`.

## Which tools, and when

### Pick them by the node

With `registry.filter` you choose by anything on the node, such as its tags:

```python
readers = NodeToolset(registry, registry.filter(lambda node: "read" in node.tags))
print(list(readers.tools))  # ['price']
```

The first argument is still the whole registry. So if you pick a subgraph, it can find the nodes it's made of.

### Pick them by the user

A `NodeToolset` is a Pydantic AI toolset, so everything you can do with those works here.

`filtered` is asked before each request to the model. Here Ida can use every tool, and others only those that read:

```python
from pydantic_ai import ToolDefinition


def allowed(ctx: RunContext[Services], tool: ToolDefinition) -> bool:
    return ctx.deps.user == "ida" or "read" in (tool.metadata or {})["tags"]


toolset = NodeToolset(registry, ["price", "refund"]).filtered(allowed)
```

`tool.metadata` has the node's `id`, `version`, `category`, `tags`, `extra` and `asks`.

### Ask before a call

Should somebody approve each refund first? Add `approval_required()`:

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

The agent stopped before it called `refund`. Then a person approved, and it went on.

If an argument is wrong, the model hears about it first, so nobody has to approve a call that can't be made.

!!! info
    A call that waits for approval has no run yet. When it's approved, a node in it can still ask a question of its own.

### Change the names

`prefixed` keeps two toolsets apart. `renamed` gives a tool another name:

```python
shop = NodeToolset(registry, ["price", "refund"]).renamed({"pay_back": "refund"}).prefixed("shop")  # shop_price, shop_pay_back
```

!!! note
    `prefixed` makes the name longer, and doesn't cut it. So keep the prefix and the name within 64 characters.

### And more

- **You have hundreds of nodes?** With `toolset.defer_loading()` the model searches for the tools it needs.
- **You want to change a tool at each step?** `prepared` does that, and `with_metadata` adds to its metadata.

[Pydantic AI's page on toolsets](https://pydantic.dev/docs/ai/tools-toolsets/toolsets/) has them all.

### Let the model write code

With [pydantic-ai-harness](https://pydantic.dev/docs/ai/harness/code-mode/) and its `CodeMode()`, the model writes Python that calls your nodes.

A question to a person, or an approval, would be an error inside that code. So a node that may ask isn't offered there. The model calls it as a normal tool.

You have to do the same yourself for the tools a person approves: `writers.approval_required().with_metadata(native_in_code_mode=True)`.

### Skills

An agent with many tools also needs to know how you do things: say sorry first, and only then pay. You can write all that in its `instructions`. But then the model reads every rule, also when nobody complains.

A skill is instructions that the model loads when it needs them. With Pydantic AI's `Capability`, the tools come along:

```python
from pydantic_ai.capabilities import Capability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

complaints = Capability[Services](
    id="complaints",
    description="How to answer a complaint.",
    instructions="Say sorry first. Then pay the customer back with `refund`.",
    toolsets=[NodeToolset(registry, ["refund"]).approval_required()],
    defer_loading=True,
)


seen: list[list[str]] = []


def scripted(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """In place of a real model: loads the skill, and answers."""
    seen.append([tool.name for tool in info.function_tools])
    if len(messages) == 1:
        return ModelResponse([ToolCallPart("load_capability", {"id": "complaints"})])
    return ModelResponse([TextPart("I'm sorry about that.")])


support = Agent(
    FunctionModel(scripted),
    deps_type=Services,
    toolsets=[readers],
    capabilities=[complaints],
    output_type=[str, DeferredToolRequests],
)
print(support.run_sync("My lamp is broken!", deps=Services("ida")).output)  # I'm sorry about that.
print(seen[0])  # ['load_capability', 'price']
print(seen[1])  # ['load_capability', 'price', 'refund']
```

At first the model sees only the description of the skill. Once it has loaded it, it gets the instructions, and `refund` too.

!!! warning
    A skill is no guard. The model loads it when it likes, and then it can call the tools, whatever the instructions say. That's why `refund` still has its `approval_required()`.

Do you have skills as folders with a `SKILL.md`? [pydantic-ai-harness](https://pydantic.dev/docs/ai/harness/) reads those, and they work beside a `NodeToolset`. But then only the text is loaded when it's needed. The tools are there from the start.

### Each user has their own nodes

Maybe your users write nodes themselves. Then make the toolset in a function:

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

With `per_run_step=False`, the toolset is made once per run, and not again for each request to the model.

!!! warning
    Offer only ids that the user's registry has. Any other is a `KeyError`, and it ends the agent's run.

## A node that asks a person

A node can ask a [question](glossary.md#question) with `raise Ask(...)`. What does the agent do then?

It stops. Its output is Pydantic AI's `DeferredToolRequests`, and you get the [run](glossary.md#run) that waits. Then you:

1. Read the run back.
2. Answer it, and let it go on.
3. Give the agent what `tool_result` makes of it.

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

The run that waits is in the call's metadata. It has two parts: `graph` is the [record](glossary.md#graph-record) of the tool's graph, and `run` is the saved run.

The question is a `Waiting`, as in any run. So if you already have a form for the questions of your graphs, it works here too. 🎉

To see all of it in a web app, go to [a chat with an agent over HTTP](agent-chat.md).

What if...

- **...the node asks again?** After an answer, look at `run.waiting`. If there's a new question there, the agent goes on waiting.
- **...the person says no?** With `run.decline(waiting, reason="Offer 100 instead")`, the model is told that a person said no, and why.
- **...the answer takes days?** Pydantic AI takes no new prompt while a call is open. So hold the conversation until the answer comes. Or answer the call yourself at once, with a text that says a person has it.
- **...you deploy in the meantime?** The saved graph names the version of the node that asked. If you have a new version, let it say `replaces=` the old one, and the question still works.

### Approvals and questions together

One response from the model can have both calls to approve and calls that ask. You answer them together, each by its call's id:

```python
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

## A tool whose run is made elsewhere

Some tools take minutes, such as one that writes a yearly report. You don't want a chat to hold on to a request for that long. You'd rather start a job, and go on when it's done.

Or maybe a person should see what the model filled in, and correct it, before anything runs.

For both, stop the agent at the call, and make the [run](glossary.md#run) yourself. Here's the node, and a toolset of your own around the `NodeToolset`:

```python
from pydantic_ai import CallDeferred

reports = NodeRegistry(context_type=Services)


@reports.node("yearly_report")
def yearly_report(ctx: Context[Services], year: Annotated[int, Param(ge=2000)], language: str = "English") -> str:
    """Writes the report on a year."""
    return f"The report on {year} in {language}, for {ctx.user}"


class MadeElsewhere(WrapperToolset[Services]):
    async def call_tool(self, name: str, tool_args: dict[str, Any], ctx: RunContext[Services], tool: ToolsetTool[Services]) -> Any:
        node_id = (tool.tool_def.metadata or {})["id"]
        names = tool.tool_def.parameters_json_schema["properties"]  # also those the model left out
        record = make_graph(reports[node_id], inputs={name: f"{node_id}.{name}" for name in names})
        raise CallDeferred({"graph": record.model_dump(mode="json"), "inputs": tool_args})


analyst = Agent(
    TestModel(),
    deps_type=Services,
    toolsets=[MadeElsewhere(NodeToolset(reports, ["yearly_report"]))],
    output_type=[str, DeferredToolRequests],
)
stopped = analyst.run_sync("Write the report on last year.", deps=Services("ida"))
assert isinstance(stopped.output, DeferredToolRequests)
[call] = stopped.output.calls
held = stopped.output.metadata[call.tool_call_id]
print(held["inputs"])  # {'year': 2000}
```

`CallDeferred` stops the agent, as a question does. The call's metadata is what you gave it: the graph to run, and the inputs the model filled in. It's all JSON, so you can store it.

The model's arguments are checked before this. If one is wrong, the model is told, and nothing stops.

Now a person can look the inputs over. Ida sees that the year is wrong, and wants it in Danish:

```python
inputs = {**held["inputs"], "year": 2026, "language": "Danish"}
Run(Graph.compile(held["graph"], reports), inputs)  # raises an InvalidCallError if an input is wrong
```

Then the job makes the run. It can be in another process, and it gets everything it needs from you:

```python
def job(graph: dict[str, Any], inputs: dict[str, Any], user: str) -> str:
    """yours: a task in your queue."""
    return Graph.compile(graph, reports).run_sync(inputs, context=Services(user)).to_json()


saved = job(held["graph"], inputs, "ida")
```

The agent's `deps` don't follow along. So tell the job who the user is, and let it make the [context](glossary.md#context).

When it's done, give the agent what `tool_result` makes of the run, just as for a question:

```python
report = Run.from_json(saved, Graph.compile(held["graph"], reports))
results = stopped.output.build_results(calls={call.tool_call_id: tool_result(report)})
last = analyst.run_sync(message_history=stopped.all_messages(), deferred_tool_results=results, deps=Services("ida"))
print(last.output)  # {"yearly_report":{"outputs":{"result":"The report on 2026 in Danish, for ida"},"failed_calls":[]}}
```

If the run failed, the model is told why, as with any tool.

What if...

- **...the person says no?** Then there is no run. Give the call a `ToolFailed("Ida doesn't want the report.")` instead of a `tool_result`.
- **...the run asks a question?** Answer it first. `tool_result` takes only a run that has ended.
- **...you have a [worker](glossary.md#worker)?** It can be the job: `worker.create(...)` starts the run, and `worker.read(...)` has its `status`. When that says it has ended, `worker.load(...)` gives you the run for `tool_result`. See [Your own routes](serving-runs.md#your-own-routes).
- **...the person writes more in the meantime?** As with a question, Pydantic AI takes no new prompt while a call is open.

!!! tip
    The model isn't told that a person changed an input. If it should know, let the node return it, as the year and the language here.

!!! note
    The model knows an input by [a name that may have changed a little](#the-names), such as `full_name` for `full name`. A node whose inputs have such names needs them changed back in `call_tool`.

## Let the agent run your graphs

Maybe your app has many graphs, and your users make new ones every day. A tool for each would be a long list for the model to read.

With a `GraphToolset` the agent gets two tools, however many graphs you have. One reads the inputs of a graph, and the other runs it. You write the function that finds a graph:

```python
from conductor_ai import GraphToolset

graphs = {
    "7@1": Graph.compile(make_graph(price), registry),
    "12@9": Graph.compile(make_graph(yearly_report), reports),
}  # yours: in your database
may_run = {"ida": {"7@1", "12@9"}, "bo": {"7@1"}}


async def find(ctx: RunContext[Services], id: str) -> Graph[Services] | None:
    return graphs[id] if id in may_run[ctx.deps.user] else None


print(list(GraphToolset(find).tools))  # ['get_graph_inputs', 'run_graph']
```

Let's see what a model gets from them. Here's one that reads the inputs, and then runs the graph:

```python
def plays(*turns: list[ToolCallPart]) -> FunctionModel:
    """In place of a real model: makes these calls, a list at a time, and then it's done."""

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        turn = sum(isinstance(message, ModelResponse) for message in messages)
        return ModelResponse(turns[turn]) if turn < len(turns) else ModelResponse([TextPart("Done.")])

    return FunctionModel(reply)


def heard(messages: list[ModelMessage]) -> list[Any]:
    """Returns what the model was told of its calls."""
    return [part.content for message in messages for part in message.parts if part.part_kind == "tool-return"]


reads = ToolCallPart("get_graph_inputs", {"id": "12@9"})
runs = ToolCallPart("run_graph", {"id": "12@9", "inputs": {"year": 2025}})
instructions = """
You can run these graphs: 7@1 finds what an order cost, and 12@9 writes the report on a year.
Read the inputs of a graph with get_graph_inputs before you run it.
"""

assistant = Agent(plays([reads], [runs]), deps_type=Services, instructions=instructions, toolsets=[GraphToolset(find)])
schema, result = heard(assistant.run_sync("Write the report on 2025.", deps=Services("ida")).all_messages())
print(schema["properties"]["year"])  # {'minimum': 2000, 'type': 'integer'}
print(result)  # {'outputs': {'result': 'The report on 2025 in English, for ida'}, 'failed_calls': []}
```

The first tool gives the JSON schema of the inputs, with their titles, their descriptions and what each choice means. The second checks the inputs, runs the graph, and tells the model [what came of it](#what-the-model-is-told), as with a node. The agent's `deps` is the context here too.

!!! tip
    The model knows only the ids you give it. Write them in the instructions, or make a tool that searches your graphs.

    And do write that it should read the inputs first. Some models guess them otherwise. A wrong guess goes back to the model with the JSON schema of the inputs, so it can still get it right.

!!! tip "Give it a few tries"
    Each wrong call counts against the agent's `retries`, whichever graph it was for, and so does an id that isn't there. That's 1 unless you set it, so two wrong calls of `run_graph` after one another end the agent's run. With many graphs, write `Agent(..., retries=3)`. See [how many tries the model gets](#what-the-model-is-told).

### Who may run what

`find` decides that. Return `None` for a graph that isn't there, and for one this user may not run. The model is told the same of both:

```python
print(heard(assistant.run_sync("Write the report on 2025.", deps=Services("bo")).all_messages())[0])  # There is no graph '12@9'.
```

It's asked each time: when the model reads the inputs, when they are checked, and when the graph runs. So if Ida loses her access while a call waits for a yes, the graph doesn't run.

!!! warning "If a graph can change"
    A person may say yes to one version of a graph, and then `find` returns a newer one. To stop that, put the version in the id, such as `12@9` for the graph 12 in its version 9. And return `None` once it has moved on.

    Does the model copy such ids wrong? Then keep the version out of the id. Store the version you showed the person, and give that one with the yes, not the newest: `build_results(..., metadata={call.tool_call_id: {"version": 9}})`. In `find` it's in `ctx.tool_call_metadata`, which is `None` in a call nobody has said yes to.

!!! note
    Return only a graph that can run. One with problems ends the agent's run with a `UserError`, since the model can't mend it. If your users' graphs may have some, return `None` for those: `graph if graph.is_runnable else None`.

    A stored graph that can't be read ends the agent's run too, when `find` lets out the `InvalidCallError` or another `ValidationError` of pydantic's.

    So does any other error in `find`, such as a `ValueError` for an id that is no number. The model writes the id, so return `None` for one you can't read.

### A yes for some of the graphs

Some graphs should have a person's yes before they run. With `approval_required` you decide it per call, and the call's arguments have the graph's id:

```python
needs_a_yes = {"12@9"}  # yours: a setting of the graph


def asks_first(ctx: RunContext[Services], tool: ToolDefinition, args: dict[str, Any]) -> bool:
    return tool.name == "run_graph" and args["id"] in needs_a_yes


cost = ToolCallPart("run_graph", {"id": "7@1", "inputs": {"order": "A1"}})
office = Agent(
    plays([runs, cost]),
    deps_type=Services,
    toolsets=[GraphToolset(find).approval_required(asks_first)],
    output_type=[str, DeferredToolRequests],
)
stopped = office.run_sync("Write the report on 2025. And what did A1 cost?", deps=Services("ida"))
assert isinstance(stopped.output, DeferredToolRequests)
print([call.args for call in stopped.output.approvals])  # [{'id': '12@9', 'inputs': {'year': 2025}}]
print(heard(stopped.all_messages()))  # [{'outputs': {'result': 250}, 'failed_calls': []}]

results = stopped.output.build_results(approve_all=True)
last = office.run_sync(message_history=stopped.all_messages(), deferred_tool_results=results, deps=Services("ida"))
print(heard(last.all_messages())[-1])  # {'outputs': {'result': 'The report on 2025 in English, for ida'}, 'failed_calls': []}
```

The model called two graphs at once. The one that needs no yes ran right away, and the other waited for it.

The model has no part in this. It calls `run_graph`, and the agent stops. And if an input is wrong, the model hears about it first, and nobody is asked.

An input that is missing is another matter, since maybe the person has it. So `asks_first` is asked about that call too. More on that [below](#a-person-fills-in-what-is-missing).

!!! tip "When the person says no"
    Answer the call with a `ToolDenied`, and begin its message with what happened: `ToolDenied("Not run, and nothing was written. Ida wants to wait until March.")`. Then the model knows that no report is on its way.

### A graph that a job runs

Does a graph take minutes? Then let [a job make the run](#a-tool-whose-run-is-made-elsewhere). It's less to write than for a node, since the call already says which graph and which inputs:

```python
class RunsInAJob(WrapperToolset[Services]):
    async def call_tool(self, name: str, tool_args: dict[str, Any], ctx: RunContext[Services], tool: ToolsetTool[Services]) -> Any:
        if name == "run_graph":
            Run(graphs[tool_args["id"]], tool_args["inputs"])  # if an input is missing, the model is told
            raise CallDeferred(tool_args)
        return await super().call_tool(name, tool_args, ctx, tool)


def graph_job(id: str, inputs: dict[str, Any], user: str) -> Run[Services]:
    """yours: a task in your queue."""
    return graphs[id].run_sync(inputs, context=Services(user))


office = Agent(
    plays([runs]),
    deps_type=Services,
    toolsets=[RunsInAJob(GraphToolset(find)).approval_required(asks_first)],
    output_type=[str, DeferredToolRequests],
)
stopped = office.run_sync("Write the report on 2025.", deps=Services("ida"))
assert isinstance(stopped.output, DeferredToolRequests)
print(len(stopped.output.approvals))  # 1

results = stopped.output.build_results(approve_all=True)
stopped = office.run_sync(message_history=stopped.all_messages(), deferred_tool_results=results, deps=Services("ida"))
assert isinstance(stopped.output, DeferredToolRequests)
[call] = stopped.output.calls
job_run = graph_job(**stopped.output.metadata[call.tool_call_id], user="ida")

results = stopped.output.build_results(calls={call.tool_call_id: tool_result(job_run)})
last = office.run_sync(message_history=stopped.all_messages(), deferred_tool_results=results, deps=Services("ida"))
print(heard(last.all_messages()))  # [{'outputs': {'result': 'The report on 2025 in English, for ida'}, 'failed_calls': []}]
```

The agent stopped twice: first for the yes, and then for the job.

The job gets the call's metadata, and not `call.args_as_dict()`. Those are the inputs as the model wrote them, without what a person changed.

!!! warning "Make the `Run` before you raise `CallDeferred`"
    `GraphToolset` refuses a missing input when it runs the graph, and here it never does. Without the line that makes the `Run`, a call with an input missing goes to the job.

!!! warning "`approval_required` goes outermost"
    Write `RunsInAJob(GraphToolset(find)).approval_required(asks_first)`, and not `RunsInAJob(GraphToolset(find).approval_required(asks_first))`. In the second, `RunsInAJob` stops the call before anybody is asked, and the job runs without a yes.

!!! note
    The job finds the graph itself, and nobody asks `find` there. So let the job check the access again, if that can change in the meantime. And if you keep the version out of the id, give the job the version in `ctx.tool_call_metadata` too.

### A person fills in what is missing

Say a graph takes a file, and the model doesn't have it. Then ask for a yes when only the file is missing, and let the person choose it in the same form:

```python
from pydantic_ai import ToolApproved


@registry.node("sum_up")
def sum_up(file: str, words: int) -> str:
    """Sums a file up."""
    return f"{file} in {words} words"


graphs["21@1"] = Graph.compile(make_graph(sum_up), registry)
may_run["ida"].add("21@1")


def lacks_file(ctx: RunContext[Services], tool: ToolDefinition, args: dict[str, Any]) -> bool:
    if tool.name != "run_graph":
        return False
    required = {name for name, port in graphs[args["id"]].inputs.items() if port.required}
    return required - args["inputs"].keys() == {"file"}


archivist = Agent(
    plays([ToolCallPart("run_graph", {"id": "21@1", "inputs": {"words": 20}})]),
    deps_type=Services,
    toolsets=[GraphToolset(find).approval_required(lacks_file)],
    output_type=[str, DeferredToolRequests],
)
stopped = archivist.run_sync("Sum up a file of mine.", deps=Services("ida"))
assert isinstance(stopped.output, DeferredToolRequests)
[call] = stopped.output.approvals
args = call.args_as_dict()
print(args["inputs"])  # {'words': 20}

yes = ToolApproved(override_args={**args, "inputs": {**args["inputs"], "file": "lease.pdf"}})
results = stopped.output.build_results(approvals={call.tool_call_id: yes})
last = archivist.run_sync(message_history=stopped.all_messages(), deferred_tool_results=results, deps=Services("ida"))
print(heard(last.all_messages())[-1])  # {'outputs': {'result': 'lease.pdf in 20 words'}, 'failed_calls': []}
```

The `inputs` of the graph describe each one, with its title and its type, so you can make the form from them.

Your function decides who hears about a missing input. When it returns `True`, the person is asked. When it returns `False`, the model is told. So if the model forgot the `words` too, it hears about that first.

!!! tip "Check the form"
    Take only the `inputs` from the form, and keep the `id` of the call. And check that nothing is missing before you build the results: `Run(graph, inputs)` raises an `InvalidCallError` if an input is missing or wrong. Otherwise the model is told of the person's mistake.

!!! warning
    The model still reads that there is a file, and could make one up. Write in the input's description that it should leave the file out. And let the node check that this user may read the file, since it has the context.

### A question while the graph runs

Or keep the file out of what the model reads. Put a node that asks in front of that input:

```python
files = NodeRegistry(context_type=Services)


@files.node("choose_file", asks=True)
def choose_file() -> str:
    """Has a person choose a file."""
    raise Ask("Which file?")


@files.node("summarize")
def summarize(file: str, words: int = 50) -> str:
    """Sums a file up."""
    return f"{file} in {words} words"


graphs["30@2"] = Graph.compile(
    make_graph(choose_file, summarize, edges=[("choose_file.result", "summarize.file")], inputs={"words": "summarize.words"}),
    files,
)
may_run["ida"].add("30@2")

reader = Agent(
    plays([ToolCallPart("get_graph_inputs", {"id": "30@2"})], [ToolCallPart("run_graph", {"id": "30@2", "inputs": {"words": 20}})]),
    deps_type=Services,
    toolsets=[GraphToolset(find)],
    output_type=[str, DeferredToolRequests],
)
stopped = reader.run_sync("Sum up a file of mine.", deps=Services("ida"))
print(list(heard(stopped.all_messages())[0]["properties"]))  # ['words']

assert isinstance(stopped.output, DeferredToolRequests)
[call] = stopped.output.calls
held = stopped.output.metadata[call.tool_call_id]
waiting = Run.from_json(held["run"], Graph.compile(held["graph"], files))
print(waiting.waiting[0].prompt)  # Which file?

summed_up = waiting.answer(waiting.waiting[0], "lease.pdf").resume_sync(context=Services("ida"))
results = stopped.output.build_results(calls={call.tool_call_id: tool_result(summed_up)})
last = reader.run_sync(message_history=stopped.all_messages(), deferred_tool_results=results, deps=Services("ida"))
print(heard(last.all_messages())[-1])  # {'outputs': {'result': 'lease.pdf in 20 words'}, 'failed_calls': []}
```

The file is no input of the graph, so the model never sees it. It fills in the rest, the graph starts, and Ida chooses the file. It's a question like [any other](#a-node-that-asks-a-person).

!!! note
    The run has already begun, so nobody asks `find` when it goes on with the answer. If the access can change in the meantime, check it again before you resume the run.

### Other words for the two tools

Do your users call a graph something else, such as a report? `renamed` changes the names of the tools, and `prepared` can change their descriptions:

```python
in_their_words = GraphToolset(find).renamed({"get_report_inputs": "get_graph_inputs", "run_report": "run_graph"})
```

## What a model and a client may see

Before you go live, think about who reads what.

### Your error messages go to the model's provider

The text of a `NodeError` or an `ExternalError` is sent as you wrote it. So don't put anything in it that may not leave your servers.

The `ctx` of a `NodeError` isn't sent. For any other exception, only the name of its class is sent, and not its text.

The reason a person gives when they decline is sent too.

### A description can tell the model what to do

If your users write nodes, they also write the descriptions. And a model reads a description as your own words, unless you say who wrote it.

So lower the tool's `description_authority`:

```python
from dataclasses import replace


def written_by_a_user(ctx: RunContext[Services], tools: list[ToolDefinition]) -> list[ToolDefinition]:
    return [replace(tool, description_authority="user") for tool in tools]


theirs = NodeToolset(registry, ["price"], id="theirs").prepared(written_by_a_user)
```

Now the model gets these tools as data, behind one tool that calls them. The toolset needs an `id` for that.

### A waiting call holds the whole run

The metadata of a waiting call has the saved run, with every input and every result so far. So:

- Store the `DeferredToolRequests` on your side, and send a client only `run.waiting`.
- Do you use one of Pydantic AI's adapters for a frontend? It may send the metadata on. Check what yours sends.
- Do you use Pydantic AI's instrumentation? It writes the agent's output to your traces, and the saved run is in it.

!!! warning
    `run.waiting` has the inputs of the node that asks. In a subgraph they can come from another node, and the model never saw them. So give a node that asks only what the person may see.

## Progress from inside a node

A slow node can tell how far it is. Hand a Pydantic AI `CustomEvent` to `emit`, and it comes out in the agent's event stream.

Give your class to the registry as `event_type`:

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

Pydantic AI adds the tool's name and the call's id to the event.

Its adapters for a frontend send it on to the client. If you don't want that, write `class PageRead(CustomEvent, ui=False)`.

## Recap

- `NodeToolset(registry, [...])` makes tools of the nodes you name. The model can call them by itself, so choose with care.
- The model reads your titles and descriptions, and conductor checks what it fills in.
- Use Pydantic AI's own `filtered` and `approval_required` to decide who can do what.
- When a node asks a person, the agent stops. Answer the run, and give the agent `tool_result(run)`.
- For a tool that takes long, stop the agent with `CallDeferred`, and make the run in a job.
- `GraphToolset(find)` lets the agent run your graphs with two tools. `find` says who may run what, and `approval_required` which graphs need a yes.
