# A graph inside a graph

When you've built a small [graph](glossary.md#graph) that does one useful thing, like "clean up a contact", you can use all of it as one [node](glossary.md#node) in another graph.

So if three other graphs need it, you don't have to draw the same nodes three more times.

That node is called a [subgraph](glossary.md#subgraph).

On this page, the *outer graph* is the one that uses it, and the *inner nodes* are the nodes inside the subgraph.

## Make one

You make a node from a function with `node(...)`. You make a subgraph with `subgraph(...)`. It takes a [graph record](glossary.md#graph-record), and then the same arguments.

Here are four small nodes, and a subgraph called `shout` that is made from two of them:

```python
from conductor import Graph, NodeRegistry, Series, make_graph, node, subgraph

registry = NodeRegistry()


@registry.node("upper", title="Uppercase")
def upper(text: str) -> str:
    """Turns a text into capital letters."""
    return text.upper()


@registry.node("exclaim")
def exclaim(text: str) -> str:
    """Adds an exclamation mark to a text."""
    return text + "!"


@registry.node("split")
def split(text: str) -> Series[str]:
    """Splits a text into words."""
    return text.split()


@registry.node("join")
def join(texts: Series[str]) -> str:
    """Joins the words into one text."""
    return " ".join(texts)


shout = subgraph(
    "shout",
    make_graph(upper, exclaim),
    title="Shout", description="Turns a text into capital letters and adds an exclamation mark.",
)
registry.add(shout)
```

`make_graph(upper, exclaim)` writes the small graph. `subgraph("shout", ...)` makes a node of it, and `registry.add(shout)` puts it in the [registry](glossary.md#registry), next to the others.

`shout` is a `SubgraphDefinition`. That's a `NodeDefinition` like any other, except that it has no function to call.

## Use it

You connect it like any other node:

```python
graph = Graph.compile(make_graph(split, shout, join), registry)

print(graph.run_sync({"text": "hi there"}).outputs)  # {'result': 'HI! THERE!'}
print(graph.describe().nodes["shout"].loops_over)  # split.result
```

`split` returns two words, and `shout` takes one text. So `shout` runs twice, once per word. `loops_over` says which list it goes through.

Where do the names come from? The small graph has an [input](glossary.md#input-and-output) called `text`, from `upper`, and an output called `result`, from `exclaim`. So that's what `shout` has too, and what you use in an [edge](glossary.md#edge): `shout.text` and `shout.result`.

The inner nodes work as if you had drawn them in the outer graph:

- Each one keeps its own [policy](glossary.md#policy), with its retries, its timeouts and its `concurrency`.
- When you cancel a run, or its `timeout` runs out, they stop like any other node.
- `run.again_sync(...)` [reuses](glossary.md#reuse) their earlier results.

A node with `concurrency=2` never has more than two calls going in one process. It doesn't matter how many words there are, or how many runs.

!!! note
    The subgraph itself has no `Policy`. It's never called. Only its inner nodes are.

## Its inputs and outputs

From the outside, a subgraph looks like one node:

- Its inputs are the inputs of its graph. You can give each one a constant, a graph input or an edge.
- Its outputs are the outputs of its graph.

Here's one with two of each:

```python
side_by_side = subgraph(
    "both",
    make_graph(
        upper, exclaim, edges=[],
        inputs={"loud": "upper.text", "keen": "exclaim.text"},
        outputs={"loud": "upper.result", "keen": "exclaim.result"},
    ),
    description="Runs the capital letters and the exclamation mark side by side.",
)
registry.add(side_by_side)
both = Graph.compile(make_graph(side_by_side), registry)

print(list(both.inputs))  # ['keen', 'loud']
print(both.run_sync({"loud": "a", "keen": "b"}).outputs)  # {'keen': 'b!', 'loud': 'A'}
```

`upper` and `exclaim` both take `text`, and both return `result`. But two inputs of a graph can't have the same name. So here `inputs=` and `outputs=` give them names of their own.

If you forget, `make_graph` tells you, with `graph_inputs_share_a_name` and `graph_outputs_share_a_name`.

!!! note
    Some inputs take only a constant. They have `constant_only` in their description. You set those inside the subgraph, and they aren't shown outside.

### Give them titles

In an editor, `loud` has the same title and description as `upper`'s `text`, because that's the input behind it.

You can write better ones in the record:

```python
from conductor import GraphInputRecord, GraphOutputRecord

titled_record = make_graph(upper, outputs={"loud": "upper.result"}).model_copy(
    update={
        "inputs": {"text": GraphInputRecord(title="Text to shout")},
        "outputs": {"loud": GraphOutputRecord(node="upper", output="result", title="Shouted text")},
    }
)
titled = subgraph("titled", titled_record, description="Writes a text in capitals.")
registry.add(titled)
titled_graph = Graph.compile(make_graph(titled), registry)

print(titled_graph.describe().nodes["titled"].inputs["text"].port.title)  # Text to shout
print(titled_graph.outputs["loud"].title)  # Shouted text
```

There's also `display`, for whatever your editor wants to keep, such as a position. Conductor stores it and never reads it.

None of these change what the graph does. So you can change a title, and every saved run still works.

## Outputs that come from inside a loop

A subgraph can have a [loop](glossary.md#loop) inside. In `per-word` below, `split` makes a list of words, and `upper` and `exclaim` run once per word.

What does the next node get? The same as if you had drawn it all in one graph:

```python
both_per_word = subgraph(
    "per-word",
    make_graph(
        split, upper, exclaim,
        edges=[("split.result", "upper.text"), ("split.result", "exclaim.text")],
        outputs={"loud": "upper.result", "keen": "exclaim.result"},
    ),
    description="Each word in capital letters, and with an exclamation mark.",
)
registry.add(both_per_word)


@registry.node("beside")
def beside(loud: str, keen: str) -> str:
    """Puts two texts side by side."""
    return f"{loud}/{keen}"


graph = Graph.compile(
    make_graph(both_per_word, beside, edges=[("per-word.loud", "beside.loud"), ("per-word.keen", "beside.keen")]),
    registry,
)
print(graph.run_sync({"text": "hi there"}).results["beside"]["result"])  # ['HI/hi!', 'THERE/there!']
print(graph.describe().model_dump()["nodes"]["beside"]["loops_over"])
# {'node': 'per-word', 'inside': {'node': 'split', 'output': 'result'}}
```

`beside` runs once per word, with both values for that word. They fit together because they come from the same loop.

If they came from two different loops, they wouldn't fit together. Then a node that takes one item of each is refused, with `series_not_nested`. It would be in a single graph too. To see which outputs share a loop, look at the `loops` of each output in `describe()`.

!!! info "How the loop is named"
    It's named after the list inside: the output `result` of the node `split`, inside `per-word`. In Python it's a `SubgraphSource`. Its `node` is the subgraph node, and `inside` is the list, by its name in the subgraph's own graph.

### A loop inside a loop

Here `documents` splits a text into documents, and `lines` splits each document into lines. `upper` runs once per line.

So the output of the subgraph is a list of lines for each document, `Series[Series[str]]`:

```python
@registry.node("documents")
def documents(text: str) -> Series[str]:
    """Splits a text into documents at each semicolon."""
    return text.split(";")


@registry.node("lines")
def lines(document: str) -> Series[str]:
    """Splits a document into lines at each comma."""
    return document.split(",")


per_line = subgraph(
    "per-line",
    make_graph(documents, lines, upper, edges=[("documents.result", "lines.document"), ("lines.result", "upper.text")]),
    description="Every line of every document, in capital letters.",
)
registry.add(per_line)

graph = Graph.compile(make_graph(per_line, join, edges=[("per-line.result", "join.texts")]), registry)
run = graph.run_sync({"text": "a,b;c"})

print(run.results["per-line"]["result"])  # [['A', 'B'], ['C']]
print(run.results["join"]["result"])  # ['A B', 'C']
print(graph.describe().model_dump()["nodes"]["join"]["loops_over"])
# {'node': 'per-line', 'inside': {'node': 'documents', 'output': 'result'}}
print(graph.describe().nodes["per-line"].outputs["result"].type)  # str
print([str(loop) for loop in graph.describe().nodes["per-line"].outputs["result"].loops])
# ['documents.result', 'lines.result']
```

`join` takes a `Series[str]`, so it [collects](glossary.md#collect) the inner loop. It's called once per document, with that document's lines.

If it took one `str`, it would be called once per line.

Do you read `describe()` in your editor? Then these three tell you what the output is:

- `type` is what one call returns. Here that's `str`, one line.
- `loops` has the lists it comes from, the outermost first. Each one is one level of list.
- `json_schema` is for the whole value. Here it's an array of arrays of text.

If the subgraph returns a `Series` outside any loop, `loops` is empty, and it's one plain list.

### Branches

Do you need to join two [branches](glossary.md#branch)? Do it inside the subgraph: connect both of them to one input there, and return what that node gives.

You can't do it outside. The outputs of a subgraph are never branches, even when one comes from a branch inside. So if you connect two of them to the same input, you get the problem `several_edges_into_one_input`.

An output that comes from a branch may be skipped. Then the nodes after it are skipped too, as they would be in one graph. `describe()` shows it with `"required": false`, and no `default`.

??? info "When a branch outside goes into a subgraph"
    Say a node outside has two branches, and you connect one of them to an input of the subgraph.

    Only the outputs that need that input are on that branch. An output that doesn't need it has a value whichever way the branch goes. So it can't share an input with the other branch of the same node. That is `several_edges_into_one_input` too.

    Two lists that are collected on different branches of one node inside are refused with `series_from_different_branches`, as they are in one graph.

## Repeating at most N times

Maybe you want to improve a text until it's good enough. But a graph can't go backwards. An edge to an earlier node is refused, as a `cycle`.

So make one round a subgraph, and use it once per round. Here a draft is improved until it's long enough, at most three times:

```python
from dataclasses import dataclass

from conductor import SKIPPED


@dataclass
class Verdict:
    good: str = SKIPPED
    poor: str = SKIPPED


@registry.node("judge")
def judge(draft: str) -> Verdict:
    """Sends a draft one way when it is good enough, and another when it isn't."""
    return Verdict(good=draft) if len(draft) >= 8 else Verdict(poor=draft)


@registry.node("improve")
def improve(draft: str) -> str:
    """Makes a draft better."""
    return draft + "+++"


@registry.node("settle")
def settle(draft: str) -> str:
    """Passes on the draft of whichever way was taken."""
    return draft


one_round = registry.subgraph(
    "round",
    make_graph(judge, improve, settle, edges=[("judge.poor", "improve.draft"), ("improve.result", "settle.draft"), ("judge.good", "settle.draft")]),
    description="Improves a draft that isn't good enough yet.",
)

graph = Graph.compile(make_graph(one_round, one_round, one_round), registry)
run = graph.run_sync({"draft": "abcde"})
print(run.outputs)  # {'result': 'abcde+++'}
print([run.progress.nodes[f"round-{n}/improve"].skipped for n in (1, 2, 3)])  # [0, 1, 1]
```

The draft had 5 characters, and it needs 8. The first round improved it. In the next two it was good enough, so `improve` was skipped. 🎉

The two ways meet in `settle`, inside the subgraph, since [its outputs are never branches](#branches).

!!! tip
    After the last round, the draft may still not be good enough. If that matters, judge it once more.

What if you don't know the number of rounds when the graph is drawn? Then write the loop in one node's function, with a limit. But it's one call then. So if the run is cut off, all the rounds start again.

## When a `None` comes in

What if a value is missing? Here `maybe` returns `None` for the second word:

```python
@registry.node("maybe")
def maybe(text: str) -> str | None:
    """Returns a word, or None for the word 'none'."""
    return None if text == "none" else text


graph = Graph.compile(
    make_graph(split, maybe, shout, edges=[("split.result", "maybe.text"), ("maybe.result", "shout.text")]),
    registry,
)
run = graph.run_sync({"text": "hi none"})

print(run.results["shout"])  # {'result': ['HI!', None]}
for call in run.left_out:
    print(call.loc, call.input)
# ('shout', 1, 'upper') text
# ('shout', 1, 'exclaim') text
```

`upper` takes a `str`, not `str | None`, so it isn't called for that word. `exclaim` comes after `upper`, so it isn't called either.

Both calls are [left out](glossary.md#left-out), and `run.left_out` has them. The `loc` says where: the subgraph, the item, and the inner node.

`shout` isn't in the list. A subgraph is never called, so it's never left out or skipped. Only its inner nodes are.

The schema of the graph's output says that an item may be `None`:

```python
print(graph.outputs["result"].json_schema)
# {'items': {'anyOf': [{'type': 'string'}, {'type': 'null'}]}, 'type': 'array'}
print(graph.describe().nodes["shout"].outputs["result"].json_schema)  # {'type': 'string'}
```

But on the node itself, it's a plain text. That's because nothing inside `shout` returns `None`. If something did, the node would say so too.

The inner nodes that don't get the `None` still run. Here only `upper` inside `both` gets it, and `exclaim` runs for both words:

```python
graph = Graph.compile(make_graph(split, maybe, side_by_side, edges=[
    ("split.result", "maybe.text"),
    ("maybe.result", "both.loud"),
    ("split.result", "both.keen"),
]), registry)
print(graph.run_sync({"text": "hi none"}).results["both"])  # {'keen': ['hi!', 'none!'], 'loud': ['HI', None]}
```

A branch that is skipped works the same way. It skips the inner nodes that are connected to it.

!!! tip "Let a `None` in"
    Sometimes several inner nodes share one input, and only some of them take `None`. Then the input has the type of the one that takes the least, and a `None` calls none of them.

    To let it in to those that take it, write the type in the subgraph's record: `{"text": {"type": "str | None"}}`.

## A subgraph is compiled alone

A subgraph is [compiled](glossary.md#compile) on its own, before conductor knows what you'll connect to it.

That matters when its first node takes any type. `each` below gives the rows of whatever table it gets. After a node that returns contacts, it gives contacts. But first in a subgraph, nothing comes before it, so nobody knows what the rows have in them:

```python
from typing import TypedDict, cast

from conductor import Table


class Contact(TypedDict):
    name: str


@registry.node("each")
def each[T](value: Table[T] | list[T]) -> Series[T]:
    """Gives the rows of a table, or the items of a list, one at a time."""
    return cast("list[T]", value)


@registry.node("known", title="Known contacts")
def known(contacts: Table[Contact]) -> Table[Contact]:
    """Takes a table of contacts and passes it on."""
    return contacts


untyped = subgraph(
    "shout-names",
    make_graph(each, upper, edges=[("each.result.name", "upper.text")]),
    description="Writes each name in capitals.",
)
typed = subgraph(
    "shout-contacts",
    make_graph(known, each, upper, edges=[("known.result", "each.value"), ("each.result.name", "upper.text")]),
    description="Writes each contact's name in capitals.",
)
registry.add(untyped, typed)

palette = registry.describe().nodes
print(palette["shout-names"].inputs["value"].type)  # Table | list
print(palette["shout-contacts"].inputs["contacts"].type)  # Table[name: str]
```

`shout-names` starts with `each`, so it takes any table. Nothing can check `each.result.name` before a run. If you write `nmae`, it still compiles.

`shout-contacts` starts with `known`, and its type says what it takes. Now conductor can help you:

- It checks the edges inside when it's compiled.
- If somebody connects the wrong kind of table, they get a `type_mismatch`. If a column is missing, it's a `type_mismatch_missing_column`.

So let the first node of a subgraph have a precise type.

!!! info
    A subgraph is compiled when a registry describes it, and each time you compile a graph that uses it. Then it's compiled once, no matter how many nodes use it.

### When its own graph has a problem

Here somebody made a subgraph with a node that doesn't exist:

```python
wrong = subgraph(
    "whisper",
    '{"nodes": {"small": {"node": "lower", "inputs": {"text": {"constant": "Hi"}}}}}',
    description="Writes a text in small letters.",
)
registry.add(wrong)

outer = Graph.compile(make_graph(wrong), registry)
print([(problem.type, problem.loc) for problem in outer.problems])  # [('subgraph_has_problems', ('nodes', 'whisper'))]
print(outer.problems[0].msg)
# The graph of the subgraph 'whisper' doesn't compile. Problems found in it: 1. To read them: Graph.compile(registry['whisper'].versions[1].graph, registry).problems

inside = Graph.compile(wrong.graph, registry)
print([(problem.type, problem.loc) for problem in inside.problems])  # [('unknown_node', ('nodes', 'small'))]
```

The outer graph has one [problem](glossary.md#problem) on the node, [`subgraph_has_problems`](problems.md#subgraph_has_problems). The mistake itself is in the subgraph's own graph, and the message has the line of code that shows it.

So in an editor, mark the subgraph node in the outer graph, and show the real problems when a person opens it. If it uses another broken subgraph, you find `subgraph_has_problems` there too, and go one step further in.

But what only the outer graph can do wrong, such as not giving an input a value, is a problem of the node, as on any other.

A test can find every broken subgraph for you, with `check_registry(registry)` from `conductor.testing`.

!!! note "How deep can you go?"
    You can have at most 50 subgraphs inside one another. After that it's [`subgraphs_nested_too_deep`](problems.md#subgraphs_nested_too_deep).

    A subgraph can't contain itself. That's [`subgraph_contains_itself`](problems.md#subgraph_contains_itself), on each node that uses it.

## Finding what happened inside

`graph.describe()` shows a subgraph as one node. But after a run, you can see what each inner node gave. You use its path, such as `shout/upper`:

```python
graph = Graph.compile(make_graph(split, shout, join), registry)
run = graph.run_sync({"text": "hi there"})
print(run.results["shout"])  # {'result': ['HI!', 'THERE!']}
print(run.results["shout/upper"])  # {'result': ['HI', 'THERE']}
print(list(run.results))  # ['split', 'shout/upper', 'shout/exclaim', 'shout', 'join']

again = run.again_sync(forget=["shout/upper"])  # calls upper for each word, and reuses the rest
```

- `run.results` has the inner nodes, and then the subgraph with its own outputs.
- `run.progress.nodes` has the same names.
- `forget=` takes the same path, to call one inner node again.

!!! warning
    `up_to=` doesn't take a path. It takes only the ids of the outer graph's own nodes.

Want to put a price on each step? Then you need to know which node a path is. Follow the record: `registry["shout"].graph.nodes["upper"].node` is `"upper"`.

If you [serve your runs](serving-runs.md#your-own-routes), a client sees only the graph's outputs. `worker.load` gives you the `Run`, with its `results`.

### Where something happened

A `loc` says where in the graph something happened. It starts with the subgraph node. In a loop, the item comes next. Then comes the inner node.

So if `upper` fails for the second word, that's at `("shout", 1, "upper")`.

You find the same kind of `loc` in `run.waiting`, for the calls that wait for a person, and in `run.left_out`.

??? info "The id of a waiting call"
    It says the same in one text. If `shout` had an inner node `ask` that asked a person, its call for the second word would be something like `shout@1/ask~3fa2c0d1`.

    The part after `~` is a fingerprint of the node, the call's inputs and its items. If any of them change, an answer meant for the old call is refused. See `python -m conductor.about asking-a-person`.

### Events

When you [stream](OVERVIEW.md#follow-it-while-it-runs) a run, the [events](glossary.md#event) of an inner node come once for all the words together. That's how it is for any node in a loop. Their `loc` is `("shout", "upper")`.

To get its key in `run.results`, write `"/".join(map(str, event.loc))`. A `node_complete` doesn't have the values. You read them from a checkpoint, in `event.run.results`.

The subgraph has events of its own, with the `loc` `("shout",)`:

- `node_start` comes when its first inner node starts.
- `node_complete` comes when the last one is done.
- Its count adds up the calls of its inner nodes. Here `upper` and `exclaim` have two words each, so that's four. It's the same in `run.progress`.
- Its `seconds` adds up how long those calls took.

### In the editor's list of nodes

`registry.describe().nodes` has the nodes an editor can offer. A subgraph is there with its inputs and outputs, like any node.

The registry works them out from the nodes inside. That's why you ask the registry, and why a `SubgraphDefinition` has no `describe()` of its own.

## Make a new version

A subgraph has versions, as a function node does. You pass `version=` and `replaces=`, and each version has its own graph record.

A graph that uses version 1 keeps using version 1, until [`registry.upgrade`](nodes-versions.md#a-second-version) moves it to version 2.

Is an old version going away? Give it `deprecated="Use version 2"`. An editor finds that text in `graph.describe().nodes["shout"].deprecated`, for the version the graph uses. It's there even when the old version no longer compiles, and it's `None` if you didn't write one.

!!! note "When the new version lost an input or an output"
    If there's nothing to rename it to, name it in `Upgrade(dropped_inputs=(...), dropped_outputs=(...))`.

## Graphs your users save

Maybe your users draw graphs, and you keep them in your database. They would like to use them inside each other.

Then make a registry for each request. Put your own nodes in it, and the user's graphs as subgraphs:

```python
# your table of graph records: each with the title and description a person reads for it
saved_graphs = {"shout": ("Shout", "Writes the text in capitals and adds an exclamation mark.", make_graph(upper, exclaim))}

request_registry = NodeRegistry()
request_registry.add_subregistry(registry)
request_registry.add(*(
    subgraph(name, record, title=title, description=description)
    for name, (title, description, record) in saved_graphs.items()
    if name not in request_registry
))
```

Your shared registry stays as it was, so one user's graphs never show up for another.

Use `request_registry` to compile the graphs of that request. A compiled `Graph` keeps what it needs, so you don't have to keep the registry after the request.

!!! note
    `add` raises if the id is already there. So `if name not in request_registry` skips a saved graph that has the same id as one of your own nodes.

### How big a graph is

If people can use graphs inside graphs, a small drawing can be a huge graph.

Take 17 graphs inside one another, where each one uses the next one twice. They compile at once. But the first run has 131,072 nodes to lay out.

`graph.node_count` says how many function nodes there are, with those inside the subgraphs. It doesn't lay them out, so you can ask before you run anything, and set a limit that suits you:

```python
level = make_graph(upper, exclaim)
for number in range(1, 13):
    twice = subgraph(f"level-{number}", level, title=f"Level {number}", description="Uses the level below twice.")
    request_registry.add(twice)
    level = make_graph(("first", twice), ("second", twice))

big = Graph.compile(level, request_registry)
print(len(big.record.nodes), big.node_count)  # 2 8192
if big.node_count > 5_000:
    print("This graph is too big. Use fewer subgraphs inside one another.")
# This graph is too big. Use fewer subgraphs inside one another.
```

Two nodes in the drawing, and 8,192 in all. 😅

What counts?

- A subgraph counts as the nodes inside it, each time it's used.
- A node that is switched off counts.
- A node that didn't compile counts as one.

It's not the number of calls. A node that runs once per item is one node.

## Recap

- `subgraph(...)` makes a node from a graph record. You add it to a registry and connect it like any other.
- The inner nodes work as if you had drawn them in the outer graph: loops, retries, questions and reuse.
- Give its first node a precise type, so mistakes are found when you compile.
- After a run, find an inner node by its path: `run.results["shout/upper"]`.

Every rule about subgraphs is in the reference: `python -m conductor.about the-graph-record`.
