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

When a function returns one value, that output is called `result`.

A graph has inputs and outputs of its own too: what you give it, and what you get back.

### Port

An input or an output, when it doesn't matter which one.

### Registry

The set of nodes your graphs can use. It's a `NodeRegistry`, and you add a node to it with `@registry.node(...)`.

A graph can only use what is in the registry. So that's also how you decide what other people can do.

### Widget

The control a person sees for an input in an editor, such as a dropdown or a large text field. You pick one with `Param(widget=...)`, and often you don't need to, because the type is enough.

### Choice

One of the values an input can have, with a title and a description for people to read.

### Policy

How conductor calls a node: how many times to retry, how long to wait, how many calls at once. For example, `Policy(retries=3)`.

### Context

Things your nodes need that don't belong in the graph, such as a database client or the current user. You pass it when you run the graph, and a node asks for it with `ctx: Context[...]`. It's never saved.

### Host

The app that uses conductor. Most likely, yours.

## The graph

### Graph

Nodes, and how they are connected. You can run it.

### Graph record

The graph as JSON. An editor saves it, you store it, and `Graph.compile(...)` turns it into a graph you can run.

`make_graph(...)` writes one for you from Python.

### Edge

A connection from one node's output to another node's input.

### Constant

A fixed value for an input, stored in the graph itself. It's the same on every run.

### Compile

To check a graph record against your registry, and get a graph back. It happens in `Graph.compile(...)`. None of your nodes are called.

### Problem

Something that is wrong, with the place it is in, and a message that says how to fix it. An editor can show it right on the node.

A graph with a mistake in it gives you a list of them in `graph.problems`. See [every kind of problem](problems.md).

### Subgraph

A whole graph used as one node inside another graph. See [A graph inside a graph](subgraphs.md).

### Branch

One of several ways a graph can go. A node with branches gives a value to one of them, and the nodes after the others are skipped.

## One or many

### Series

A list where conductor handles each item on its own. If a node returns `Series[str]`, the next node that takes a `str` runs once for each text.

A plain `list` is different. It's one value, and it's passed along whole.

### Item

One of the values in a series.

### Loop

What you get when a node returns a series: the nodes after it run once per item. You never write the loop yourself.

### Collect

To take all the items of a loop in one call. A node does it by asking for a `Series` as its input. That ends the loop.

### Table

Rows and columns, as a Polars `DataFrame`. It counts as one value.

## Running it

### Run

One time through a graph, with its inputs and everything that has happened so far. You get one from `graph.run(...)`.

A run never changes. When you answer a question or go on, you get a new run back. And you can save it as JSON with `run.to_json()`.

### Call

One time a node's function is called. In a loop over three items, a node has three calls.

### Status

Where a run is: for example `waiting`, `complete` or `failed`. It's in `run.status`.

### Question

What a node asks a person. The node does it with `raise Ask("Approve 5000 kr.?")`, and the run waits.

### Answer and decline

A person can **answer** a question with `run.answer(...)`, and the run can go on. Or they can **decline** with `run.decline(...)`, and the run ends there.

### Resume

To go on with a run: after an answer, after a restart, or in another process. Calls that are done aren't made again.

### Reuse

To take the result of an earlier call instead of making it again, because its arguments and its code are the same. That's what makes `run.again(...)` fast.

### Left out

A call that wasn't made because an input got `None`, and its type doesn't accept `None`. You find them in `run.left_out`.

### Event

Something that just happened in a run, such as a node that finished. You get them one by one with `run.stream()`.

## Running it on a server

### Store

Where your runs are kept, normally a table in your database. See [Serving runs over HTTP](serving-runs.md).

### Worker

The part of your server that takes runs from the store and runs them. You can have [many](many-workers.md).

## Agents

### Agent

A language model that calls tools until it has an answer.

### Tool

Something an agent can call. With `syv-conductor-ai`, each node you choose [is a tool](agents.md).

### Toolset

A group of tools you give an agent. `NodeToolset` makes one from your nodes.

### Skill

Instructions a coding agent reads to do one kind of task well. Conductor brings [two of them](work-with-an-agent.md).
