# Glossary

These are the words you will meet in the docs. 🤓

You don't need to learn them first. Come back here when a page uses one you aren't sure of.

They go from the code you write, to the graph, to what happens when you run it.

## The code you write

### Node

A Python function that conductor can run as part of a graph. You make one with `@registry.node(...)`:

```python
from conductor import NodeRegistry

registry = NodeRegistry()


@registry.node("shout")
def shout(line: str) -> str:
    """Puts a line in capitals."""
    return line.upper()
```

It's still a normal function. You can call `shout("hi")` in a test.

The same word is used for its place in a graph: a graph can have `shout` in it twice, as two nodes.

See [Writing nodes for others](writing-nodes.md).

### Input and output

A node's **inputs** are the function's parameters. Its **outputs** are what it returns. In `shout`, `line` is an input.

When a function returns one value, that output is called `result`. When it returns a dataclass, each field is an output.

A graph has inputs and outputs of its own too: what you give it, and what you get back.

### Port

An input or an output, when it doesn't matter which one.

### Registry

The set of nodes your graphs can use. It's a `NodeRegistry`, and you add a node to it with `@registry.node(...)`.

A graph can only use what is in the registry. So that's also how you decide which nodes other people get.

### Widget

The control a person sees for an input in an editor, such as a dropdown or a large text field. You pick one with `Param(widget=...)`. Often you don't need to, because the editor can choose one from the type.

### Choice

One of the values an input or an answer can have. You can give it a title and a description for people to read, with `Choice("s", "Small")`.

The input takes nothing else. To only propose some values, use `Param(suggestions=...)`.

### Policy

How conductor calls a node: how many times to try again, how long a try may take, how many calls at once. For example, `Policy(retries=3)`.

You set it on the node: `@registry.node("fetch", policy=Policy(retries=3))`.

Only a failure outside your code is tried again: an `ExternalError`, a try that took too long, or an exception you list in `retry_on`. See [Try again](nodes-errors.md#try-again).

### Hook

A function you give a node, that works out its inputs or its outputs from the values set in the graph. You only need one when the signature can't say it. See [When the values decide the outputs](nodes-any-type.md#when-the-values-decide-the-outputs).

### Context

Things your nodes need that don't belong in the graph, such as a database client or the current user. You pass it when you run the graph, with `context=...`. A node asks for it with its first parameter, `ctx: Context[...]`.

It's never saved with the run, so you pass it again when you go on.

### Host

The app that uses conductor. Most likely, yours.

## The graph

### Graph

Nodes, and how they are connected. You get one from `Graph.compile(...)`, and then you can run it.

### Graph record

What you save of a graph: its nodes, their edges and its inputs and outputs, as JSON. An editor makes it, you store it, and `Graph.compile(...)` turns it into a graph you can run.

`make_graph(...)` writes one for you from Python.

### Edge

A connection from one node's output to another node's input. In the graph record, an input lists its edges under `sources`.

An edge can also take one field of a value, such as the `name` of an invoice.

### Constant

A fixed value for a node's input, stored in the graph itself. It's the same on every call, in every run.

### Compile

To check a graph record against your registry, and get a graph back. It happens in `Graph.compile(...)`. None of your nodes are called.

It works for a half-finished graph too. What is wrong with it becomes problems.

### Problem

Something that is wrong, with the place it is in, and a message that says how to fix it. An editor can show it right on the node.

A graph with a mistake in it gives you a list of them in `graph.problems`. See [every kind of problem](problems.md).

### Subgraph

A whole graph used as one node inside another graph. You make one with `subgraph(...)`. See [A graph inside a graph](subgraphs.md).

### Branch

One of several ways a graph can go. In the code, it's an output with the default `SKIPPED`.

A node with branches gives a value to one of them at most. The others are **skipped**, and so are the nodes that need a value from them.

## One or many

### Series

A list where conductor handles each item on its own. If a node returns `Series[str]`, the next node that takes a `str` runs once for each text.

Inside your function, it's a normal list.

A plain `list` is different. It's one value, and it's passed along whole.

### Item

One of the values in a series.

### Loop

What you get when a node returns a series: the nodes after it run once per item. You never write the loop yourself.

### Collect

To take all the items of a loop in one call. A node does it by asking for a `Series` as its input. That ends the loop.

Items that are `None` are left out, unless you ask for them with `Series[str | None]`.

### Table

Rows and columns. You write the type as `Table`, or `Table[Invoice]` to say which columns it has, and your function gets a Polars `DataFrame`.

It counts as one value. To handle each row on its own, return the rows as a `Series`.

## Running it

### Run

One time through a graph, with its inputs and everything that has happened so far. You get one from `await graph.run(...)`, or from `graph.run_sync(...)` in code that isn't async.

A run never changes. When you answer a question or go on, you get a new run back. And you can save it as JSON with `run.to_json()`.

### Call

One time a node is called. In a loop over three items, a node has three calls.

If a call fails and is tried again, it's still the same call.

### Status

How far a run has got, or how it ended. It's in `run.status`, and it's one of these:

- `ready`: there are calls left to make, and it can go on.
- `running`: it was saved while it was going.
- `waiting`: it needs an answer from a person.
- `complete`: everything is done.
- `failed`, `timed_out` or `stopped`: it ended early, and you can resume it.
- `cancelled` or `declined`: somebody ended it, and it's over for good.

When a run ended early or for good, `run.cause` is the problem that says why.

### Question

What a node asks a person. The node says it may ask, with `asks=True`, and does it with `raise Ask("Approve 5000 kr.?")`.

The nodes that need the answer wait. The rest of the graph goes on. You find the questions in `run.waiting`.

### Answer and decline

When a person **answers** a question, you give it to the run with `run.answer(...)`, and then you can resume it. When they **decline**, you call `run.decline(...)`, and the run ends there for good.

Saying no to one invoice in a loop is an answer, `False`. The run goes on with the others.

### Resume

To go on with a run, with `run.resume(...)`: after an answer, after a restart, or in another process. Calls that are done aren't made again.

### Reuse

To take the result of a call from the run before, instead of making it again, because its arguments and its code are the same. It happens when you run again with `run.again(...)`, and that's why only what changed is called.

### Left out

A call that wasn't made because an input got `None`, and its type doesn't accept `None`. The node gives `None` for that item, and the run goes on. You find these calls in `run.left_out`.

### Event

Something that just happened in a run, such as a node that finished. You get them one by one with `async for event in run.stream()`.

## Running it on a server

### Store

Where a server keeps its runs, normally a table in your database. See [Serving runs over HTTP](serving-runs.md).

### Worker

The part of your server that takes runs from the store, runs them, and saves how far they got. You can have [many](many-workers.md) that share one store.

### Lease

How long a worker holds a run before it has to say that it's still there. If the worker dies, the lease runs out, and another worker takes the run.

### Metadata

What you want to know about a run later, such as who started it. You give it when the run starts, and it's kept with the run. It decides [who sees which run](serving-runs.md#who-sees-which-run).

## Agents

### Language model

A program that reads text and writes text, such as Claude. You call it over the network, and pay for what it reads and writes. A node can [ask one](model-in-a-graph.md).

### Agent

A language model that calls tools until it has an answer.

### Tool

Something an agent can call. With `syv-conductor-ai`, each node you choose [is a tool](agents.md).

### Toolset

A group of tools you give an agent. `NodeToolset` makes one from your nodes. `GraphToolset` is one of two tools, which [run any graph you have](agents.md#let-the-agent-run-your-graphs).

### Skill

Instructions an agent reads to do one kind of task well. Conductor brings [two of them](work-with-an-agent.md) for your coding agent. An agent in your app [can have skills too](agents.md#skills).
