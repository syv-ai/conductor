# One or many

A letter has many lines. A file has many rows. A person uploads many invoices.

You write a [node](glossary.md#node) that handles one of them. Conductor runs it for all of them.

## Return a `Series`

If you return a [`Series`](glossary.md#series), the next node runs once for each value in it:

```python
from conductor import Graph, NodeRegistry, Series, make_graph

registry = NodeRegistry()


@registry.node("lines")
def lines(text: str) -> Series[str]:
    """Splits a text into lines."""
    return text.splitlines()


@registry.node("shout")
def shout(text: str) -> str:
    """Writes a text in capitals."""
    return text.upper() + "!"


run = Graph.compile(make_graph(lines, shout), registry).run_sync({"text": "hello\nsee you"})
print(run.outputs)  # {'result': ['HELLO!', 'SEE YOU!']}
```

Here `lines` returns two texts, and `shout` takes one. So `shout` runs twice.

That's a [loop](glossary.md#loop), and you didn't write it. Any node after `shout` would run once per line too.

In your function, a `Series` is a normal list.

!!! note
    Only a `Series` starts a loop. A `list` is one value, and so is a table. To go through a table row by row, see [A node for any type](nodes-any-type.md#look-inside-the-type).

## Take them all

To get all the values in one call, take a `Series`:

```python
@registry.node("count")
def count(texts: Series[str]) -> int:
    """Counts the texts it is given."""
    return len(texts)


run = Graph.compile(make_graph(lines, shout, count), registry).run_sync({"text": "hello\nsee you"})
print(run.outputs)  # {'result': 2}
```

`count` [collects](glossary.md#collect) the lines. It runs once, with all of them in a list, in the same order. That ends the loop.

- If there are no values at all, your node is still called, with an empty list.
- A value that is `None` isn't in the list. To get those too, take a `Series[str | None]`.

## Mix one and many

A letter has many lines, but one sender. A node can take both:

```python
from dataclasses import dataclass


@dataclass
class Letter:
    sender: str
    lines: Series[str]


@registry.node("open")
def open_letter(text: str) -> Letter:
    """Reads a letter: who sent it, and its lines."""
    sender, *lines = text.splitlines()
    return Letter(sender=sender, lines=lines)


@registry.node("tag")
def tag(line: str, sender: str) -> str:
    """Puts the sender in front of a line."""
    return f"{sender}: {line}"


letter = make_graph(open_letter, tag, count, edges=[("open.lines", "tag.line"), ("open.sender", "tag.sender"), ("tag.result", "count.texts")])
run = Graph.compile(letter, registry).run_sync({"text": "Ida\nhello\nsee you"})
print(run.results["tag"]["result"])  # ['Ida: hello', 'Ida: see you']
print(run.outputs)                   # {'result': 2}
```

`open` returns a dataclass, so it has two outputs: `sender` and `lines`. ([Several outputs](nodes-branches.md) says more about that.)

- `lines` is a `Series`, so `tag` runs once per line.
- `sender` is one value, so every call of `tag` gets the same sender.

## Compare each one with all of them

Now something harder. You want to compare each line with all the shouted lines.

So `compare` takes one `line`, and a `Series` of `others`:

```python
@registry.node("compare")
def compare(line: str, others: Series[str]) -> str:
    """Says how many texts a line is compared with."""
    return f"{line} against {len(others)}"


own = make_graph(lines, shout, compare, edges=[("lines.result", "shout.text"), ("lines.result", "compare.line"), ("shout.result", "compare.others")])
print([problem.type for problem in Graph.compile(own, registry).problems])  # ['type_mismatch_series_given_one_value']
```

That's a [problem](glossary.md#problem). Why?

`compare` takes one line, so it runs inside the loop, once per line. `shout` runs inside the same loop. So each call of `compare` could only get the shout of its own line. That's one value, and never a list.

What you want is to collect the shouts first, outside the loop. The Collect node in `syv-conductor-nodes` does that:

```python
from conductor_nodes.series import collect

registry.add(collect)

every = make_graph(
    lines, shout, collect, compare,
    edges=[("lines.result", "shout.text"), ("shout.result", "series-collect.values"), ("lines.result", "compare.line"), ("series-collect.result", "compare.others")],
)
run = Graph.compile(every, registry).run_sync({"text": "hello\nsee you"})
print(run.outputs)  # {'result': ['hello against 2', 'see you against 2']}
```

Collect takes only a `Series`, so it's outside the loop. It runs once and returns one list, and every call of `compare` gets that list.

!!! tip
    If `compare` only needs the shout of its own line, you don't need Collect. Declare `others: str`.

!!! info
    This rule is what makes a graph work the same for one letter and for many. Put a node in front that returns a `Series` of letters, or use the graph as a [subgraph](subgraphs.md), and each loop in it still collects only its own values.

    It goes for subgraphs too. A node inside a subgraph is inside the loops the subgraph is in. So a `Series` input in there can't be connected to a node that the subgraph calls once: it would get one value per call, and that's refused.

## Several calls at once

A run calls a node for one value at a time. If you have 100 pages, and each call waits two seconds for a web service, that's a long wait.

Say how many calls may go on at once, in the node's [`Policy`](glossary.md#policy):

```python
from conductor import Policy


@registry.node("look-up", policy=Policy(concurrency=4))
def look_up(word: str) -> str:
    """Looks a word up in a service."""
    return f"what {word} means"


run = Graph.compile(make_graph(lines, look_up), registry).run_sync({"text": "graph\nnode"})
print(run.outputs)  # {'result': ['what graph means', 'what node means']}
```

The results still come in the order of the lines.

!!! warning
    The number is for the whole process, not for one run. All the runs going on, and all the places a graph uses `look-up` in, make at most four calls of it at once, together. Each server process counts on its own.

Without a `concurrency`, runs don't look at each other. So a server with ten runs going on may call the node ten times at once. To allow one call at a time in the whole process, write `Policy(concurrency=1)`.

Some things to know:

- It counts one node. If several nodes share a quota, keep it yourself, for example with a `threading.Semaphore` that each of them enters around its call. The time a call waits for it counts in the call's [`attempt_timeout`](nodes-errors.md#give-up-on-a-slow-call).
- A call that conductor gave up on, because it took too long, still counts until its function returns.
- If your function [runs another graph](nodes-context.md#a-node-that-runs-graphs), and that graph has the same node in it, don't set a `concurrency` on the node. The inner run would wait forever.

## Say what a run will cost

Say `summarize` calls a language model, and each call costs money. You want to tell people "this will make 3 calls" before they start.

But the number depends on how many files there are. And you only know that after the node before it has run.

If that node is free, and touches nothing outside the run, say so with `costs_nothing=True`:

```python
@registry.node("files", policy=Policy(costs_nothing=True))
def files(names: list[str]) -> Series[str]:
    """The files a person uploaded, one at a time."""
    return names


@registry.node("summarize")
def summarize(name: str) -> str:
    """Summarizes a file."""
    return f"A summary of {name}"  # the call that costs something


graph = Graph.compile(make_graph(files, summarize), registry)
inputs = {"names": ["a.pdf", "b.pdf", "c.pdf"]}
estimated = graph.estimate_sync(inputs)

print(estimated.nodes["summarize"])  # finished=0 waiting=0 skipped=0 left_out=0 known=3 total=3
print(graph.run_sync(inputs).status)  # complete
```

`estimate_sync` calls only the nodes that cost nothing. Then it tells you how far the run has got: `summarize` has 3 calls to go.

It takes the same inputs as a run, and keeps nothing. So `run_sync` calls `files` again. In an `async def`, write `await graph.estimate(...)`. And for a run you already have, there is `run.estimate()`.

!!! note
    A node that takes the run's [context](nodes-context.md) can't cost nothing, because it uses the host's objects. That's refused, with [`costs_nothing_takes_context`](problems.md#costs_nothing_takes_context).

What each number means is in `python -m conductor.about running`. All the rules for loops are in `python -m conductor.about one-or-many`.

## Recap

- Return a `Series`, and the next node runs once per value.
- Take a `Series`, and you get them all in one call.
- A node that also takes one value of the loop is inside it, so it can't collect from it. Collect first, in a node outside.
- `Policy(concurrency=4)` makes up to four calls at once, for the whole process.
- `Policy(costs_nothing=True)` lets a host count the calls before it runs them.

Next: [Several outputs, and branches](nodes-branches.md).
