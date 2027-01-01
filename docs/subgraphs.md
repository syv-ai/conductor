# A graph inside a graph

Say you've built a small graph that does one useful thing, like "clean up a contact". You'd like to use it in other graphs too, without drawing its nodes again each time. You can: a graph record can be used as one node of another graph. That node is called a subgraph.

We'll call the graph that uses it the outer graph. The nodes inside the subgraph are its inner nodes.

## Make one

You make a node from a function with `node(...)`. You make a subgraph with `subgraph(...)`, which takes a graph record and then the same arguments. Here are a few small nodes, and a subgraph `shout` made from two of them:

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

`shout` is a `SubgraphDefinition`. It's a `NodeDefinition` like any other, except it has no function to call.

A subgraph has versions, just as a function node does. You pass `version=` and `replaces=` as you would to `@node`, and each version is its own graph record. A graph that uses version 1 keeps using it until [`registry.upgrade`](writing-nodes.md#a-second-version) moves it to version 2. A newer record that has lost a graph input or output, with none to rename it onto, names it in `Upgrade(dropped_inputs=(...), dropped_outputs=(...))`. To say a version is going away, such as an older release once a newer one exists, give it `deprecated="Use version 2"`. A compiled graph's `describe()` gives the subgraph node that text of the version its record names, `None` if there is none, even when that old release no longer compiles: `graph.describe().nodes["shout"].deprecated`.

## Use one

You wire a subgraph like any other node. Its inputs and outputs are the ones its graph declares, with the same names. `make_graph(upper, exclaim)` declared the input `text` (from `upper`) and the output `result` (from `exclaim`). So the outer graph wires `shout.text` and `shout.result`.

`make_graph` chains a subgraph as it chains any node, by those names: `split.result` into `shout.text`, and `shout.result` into `join.texts`.

```python
graph = Graph.compile(make_graph(split, shout, join), registry)

print(graph.run_sync({"text": "hi there"}).outputs)  # {'result': 'HI! THERE!'}
print(graph.describe().nodes["shout"].per_item_of)  # split.result
```

`split` returns a list of words, and `shout` takes one text. So `shout` runs once per word, and `per_item_of` says which list it loops over.

The inner nodes behave exactly as they would if you had drawn them straight into the outer graph. Each one keeps its own `Policy`: its retries, its timeouts and its `concurrency`. A node with `concurrency=2` never has more than two calls going, however many words there are and however many runs are going on. Cancelling a run stops inner nodes as it stops any node, and so does the `timeout` of `resume()`. `run.again_sync(...)` reuses their earlier outputs too.

A subgraph takes no `Policy` of its own. It's never called itself. Only its inner nodes are.

## Its inputs and outputs

From outside, a subgraph looks like one node:

- Its inputs are the graph inputs its record declares. You can give each one a constant, a graph input or an edge, as on any node.
- Its outputs are the outputs its record's `outputs` names.
- An inner input that takes only a constant (`constant_only` in its description) is set inside the subgraph. It isn't offered outside.

Here is a subgraph with two inputs and two outputs:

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

`upper` and `exclaim` both take `text` and both return `result`. Two graph inputs can't share a name, so `inputs=` and `outputs=` give them names of their own. Without them, `make_graph` raises `graph_inputs_share_a_name` and `graph_outputs_share_a_name`.

A port of a subgraph is shown with the title and description of the node port behind it: `loud` is titled as `upper`'s `text` is. The record can give each graph input and output a `title` and a `description` of its own, and the host's `display`, which conductor stores and never reads. None of them changes what the graph does, so relabelling a port keeps every saved run:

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

## Outputs that come from inside a loop

A subgraph can loop inside. In `per-word` below, `split` makes a list of words, and `upper` and `exclaim` each run once per word.

What does a node outside get from that? The same as if those nodes were drawn in the outer graph. `beside` is wired to both outputs, so it's called once per word, with that word's two values:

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
print(graph.describe().model_dump()["nodes"]["beside"]["per_item_of"])
# {'node': 'per-word', 'inside': {'node': 'split', 'output': 'result'}}
```

The loop is named after the list inside the subgraph: the output `result` of the node `split`, inside `per-word`. In Python it's a `SubgraphSource`, with the `node` of this graph and the list `inside` it, as the subgraph's own graph names it.

The two outputs line up item by item because they come from the same loop. Two outputs from different loops inside don't line up. A node that takes one item of each is refused with `series_not_nested`, just as it would be in one graph. To see which outputs share a loop, look at each output's `loops` in `describe()`.

### An output returned inside two loops

Loops can sit inside loops. Below, `documents` splits a text into documents, `lines` splits each document into lines, and `upper` runs once per line. So the subgraph's output is a list of lines for each document, `Series[Series[str]]`:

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
print(graph.describe().model_dump()["nodes"]["join"]["per_item_of"])
# {'node': 'per-line', 'inside': {'node': 'documents', 'output': 'result'}}
print(graph.describe().nodes["per-line"].outputs["result"].type)  # str
print([str(loop) for loop in graph.describe().nodes["per-line"].outputs["result"].loops])
# ['documents.result', 'lines.result']
```

`join` takes a `Series[str]`, so it collects the inner loop. It's called once per document, with that document's lines. A node that takes one `str` would be called once per line instead. Again, that's what the same nodes do when drawn in one graph.

In the description, the output's `type` is `str`: what `upper` returns for one line. `loops` lists the lists it comes from, outermost first, each as the subgraph's own graph names it (`{"node": "documents", "output": "result"}`), and each entry is one level of list. `json_schema` is the schema of the whole value, so here an array of arrays of text. A `Series` that the subgraph returns outside any loop has empty `loops`, and it's just one list.

### Branches

A branch is a function node's output. A subgraph node's outputs are never branches, even one the subgraph reads from a branch inside, so no two of them may be wired into one input outside: that is `several_edges_into_one_input`. To join two branches, wire them into one input inside the subgraph, and return what that node gives.

A branch outside that you wire into a subgraph node counts only for the outputs that need that input inside. An output that does without it has a value whichever way the branch goes, so it can't share an input with another branch of the same node: that is `several_edges_into_one_input` too.

Such an output may still be skipped, so `describe()` shows it as one that may be skipped: `"required": false`, with no `default`. A skipped branch inside skips the nodes after the subgraph node that read it, as it would drawn flat, and two lists collected on different branches of one node inside are refused with `series_from_different_branches`, as they are drawn flat.

### Repeating at most N times

A graph has no way back: an edge into a node that comes before is refused, as a `cycle`. To repeat some steps, make them a subgraph, and use it once per round. Here a draft is improved until it is long enough, at most three times:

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

A good draft goes straight through the rounds that are left, and `improve` isn't called for it. The branches meet in `settle`, inside the subgraph, since [its outputs are never branches](#branches). If the last round may still leave a poor draft, judge it once more after the last round.

When you don't know the number before the graph is drawn, repeat inside one node instead: a loop in its function, with a limit. The rounds are then one call, so a run that is cut off begins it again.

## A `None` or a skip coming in

A `None` that reaches a subgraph isn't special. The nodes inside act as they would drawn in the outer graph, with the values the subgraph's inputs take. An input whose type is `str` takes no `None`, so the inner nodes wired to it aren't called:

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
for call in run.none_input_calls:
    print(call.loc, call.input)
# ('shout', 1, 'upper') text
# ('shout', 1, 'exclaim') text
```

For the second word, `maybe` returns `None`. `upper` takes a `str`, not `str | None`, so it isn't called for that word. Neither is `exclaim`, which is wired to `upper`. When several inner nodes share an input, the input has the type of the one that takes the least. It reads each value first, so a `None` it doesn't take calls none of them. To let a `None` in to those that take it, declare the input's type in the subgraph's record: `{"text": {"type": "str | None"}}`. `run.none_input_calls` lists both calls. Each `loc` says where the call is: the subgraph node, the item index, then the inner node.

The graph's output `shout.result` is typed `str`, and `graph.outputs` says that an item of it may be `None`:

```python
print(graph.outputs["result"].json_schema)
# {'items': {'anyOf': [{'type': 'string'}, {'type': 'null'}]}, 'type': 'array'}
print(graph.describe().nodes["shout"].outputs["result"].json_schema)  # {'type': 'string'}
```

The node's own output says what the subgraph gives by itself, and nothing inside `shout` returns `None`. An output of a subgraph that may be `None` because of a node inside it says so on the node too.

`shout` itself is never listed. A subgraph node is never called, so it's never listed there, or skipped, either.

A skipped branch works the same way: it skips the inner nodes wired to it.

Inner nodes that don't get the `None` still run. Here only `upper` inside `both` gets it:

```python
graph = Graph.compile(make_graph(split, maybe, side_by_side, edges=[
    ("split.result", "maybe.text"),
    ("maybe.result", "both.loud"),
    ("split.result", "both.keen"),
]), registry)
print(graph.run_sync({"text": "hi none"}).results["both"])  # {'keen': ['hi!', 'none!'], 'loud': ['HI', None]}
```

## A subgraph is compiled alone

A subgraph is compiled on its own. That happens when a registry describes it, and each time a graph that uses it is compiled, once however many nodes use it. So it can't know what will be wired into it later.

That matters when its first node takes any type. Take `each` below, which gives the rows of whatever table it gets. In a graph, after a node that returns contacts, it returns contacts. As the first node of a subgraph, nothing is wired into it yet, so it returns rows whose fields aren't known:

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

`shout-names` takes any table. So nothing checks the edge `each.result.name` until a run, and a misspelled field would still compile.

`shout-contacts` starts with `known`, whose input says exactly what it takes. Its edges are checked when it's compiled. A graph that wires the wrong kind of table into it gets a `type_mismatch`, or `type_mismatch_missing_column` for a table that lacks a column.

So give a subgraph a first node with a precise input type.

### When its own graph has a problem

A subgraph with a problem can't run in any graph. Its problems are listed once, in its own graph. The outer graph has one [`subgraph_has_problems`](problems.md#subgraph_has_problems) on each node that uses it, and the message has the line that lists them:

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

So an editor marks the subgraph node in the outer graph, and shows the problems themselves where a person opens the subgraph. A subgraph that uses a broken one has `subgraph_has_problems` in its own graph too, so follow it one graph further in.

- A subgraph that contains itself is [`subgraph_contains_itself`](problems.md#subgraph_contains_itself), on each node that uses it.
- At most 50 subgraphs may be inside one another. A graph with more has the problem [`subgraphs_nested_too_deep`](problems.md#subgraphs_nested_too_deep). There's no limit on how many nodes a graph comes to: [`graph.node_count`](#how-big-a-graph-is) says how many it is.
- What only the outer graph can get wrong, such as an input of the subgraph node with no value, is a problem of that node, as on any other.
- `check_registry(registry)` from `conductor.testing` finds every broken subgraph in a test.

## Finding what happened inside

`graph.describe()` shows a subgraph as one node. In `run.results` its outputs are its graph's outputs, each what the inner node behind it returned. The inner nodes are there too, by their path, and `forget=` takes the same path to call one of them again:

```python
graph = Graph.compile(make_graph(split, shout, join), registry)
run = graph.run_sync({"text": "hi there"})
print(run.results["shout"])  # {'result': ['HI!', 'THERE!']}
print(run.results["shout/upper"])  # {'result': ['HI', 'THERE']}
print(list(run.results))  # ['split', 'shout/upper', 'shout/exclaim', 'shout', 'join']

again = run.again_sync(forget=["shout/upper"])  # calls upper for each word, and reuses the rest
```

`run.progress.nodes` has the same names. `up_to=` takes only the ids of the outer graph's own nodes.

- An event's `loc` is the path in parts, so `"/".join(map(str, event.loc))` is its key in `run.results`. A `node_complete` has no values, so read them from a checkpoint's `event.run.results`.
- To find which node a path names, such as to put a price on each step, follow the record: `registry["shout"].graph.nodes["upper"].node` is `"upper"`.
- A served run shows only the graph's outputs. [`worker.load`](serving-runs.md#your-own-routes) gives the `Run`, with its `results`.

Everything that happens inside on a run is reported with a `loc`. The `loc` starts with the subgraph node's id. Inside a loop, the item index comes next. Then comes the inner node.

- A failure of `upper` for the second word is at `("shout", 1, "upper")`.
- `run.waiting` (calls waiting for a person) and `run.none_input_calls` use the same kind of `loc`.
- A waiting call's `id` says the same in text. If `shout` had an inner node `ask` that asked a person, its call for the second word would be `shout@1/ask~3fa2c0d1`. The part after `~` is a fingerprint of the node, the call's inputs and its items, as `python -m conductor.about asking-a-person` says. If they change, an answer meant for the old call is refused.
- The events `run.stream()` yields for an inner node come once for all the words together, as for any node that runs per item. Their `loc` is `("shout", "upper")`.
- The subgraph node has events too, with the `loc` `("shout",)`. Its `node_start` comes when its first inner node starts, and its `node_complete` when the last one is done. Its count, there and in `run.progress`, adds up the calls of its inner nodes: `upper` and `exclaim` for two words make four. Its `seconds` adds up how long those calls took.

In `registry.describe().nodes`, the nodes an editor offers, a subgraph's entry shows its inputs and outputs, as any node's does. The registry works them out from the nodes the subgraph uses. That's also why a `SubgraphDefinition` has no `describe()` of its own: its inputs and outputs depend on the registry.

All the rules for subgraphs are in the reference: `python -m conductor.about the-graph-record`.

## Graphs saved per request

A host may keep graph records in its database, so its users can use them as subgraphs. The host then makes their node definitions when a request needs them. They go in a registry made for that request, so the shared registry stays as it was:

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

`add` raises on an id that's already there. The `if name not in request_registry` skips a saved graph whose id is already a node of the shared registry.

Compile the graphs of that request with `request_registry`. A compiled `Graph` keeps its own copy of every node definition it uses, so the request's registry can go away when the request ends.

### How big a graph is

A small record can be a huge graph. Take 17 graphs inside one another, where each uses the next one twice. They compile at once, and the first run lays out 131,072 nodes. `graph.node_count` says how many function nodes a graph comes to, those inside its subgraphs too, and lays nothing out. So if people draw the graphs, read it before you run one, and set a limit that suits your host:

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

A subgraph node counts as the nodes inside it, each time the subgraph is used. A node switched off counts, and a node that didn't compile counts as one. It doesn't say how many calls a run makes: a node that runs once per item is one node.
