# How it works

This page explains how a graph runs, so you can look at a drawn graph and tell what it will do. It skips the fine print. The full rules are in the reference that ships with the package: `python -m conductor.about`.

## A node's signature is its interface

You write a node as a function with type hints, a `def` or an `async def`. When `@node` decorates it, conductor reads the signature once. Each parameter becomes an input, and the return type becomes the outputs.

Three things use what was read:

- The engine calls the function.
- Checks built from the types validate the graph's constants, what a caller gives, and what the node returns.
- An editor reads `describe()` to show each input and output, with its type, JSON schema, title and widget.

So nothing is declared twice.

`@node` also checks the signature. A parameter without a type, or a limit that doesn't fit its type fails right away, at import, with a `NodeDeclarationError`.

## Compile, then run

`Graph.compile(record, registry)` turns a graph record into a `Graph`. On the way it:

- finds each node's function, at the version the record names;
- compiles each [subgraph](subgraphs.md) once, on its own;
- checks every edge and every constant;
- gives a node written for any type (a type variable) the type that arrives, on an edge or as a graph input;
- calls the hooks that work out a node's inputs and outputs.

Compiling never raises for a broken graph. Everything wrong goes in `graph.problems` ([every problem](problems.md)), and a graph with problems doesn't run whole. A node that is ready [still runs](#running-again). `graph.describe()` says how often each node will run. Its `nodes` come in the order they run.

`Run(graph, inputs)` makes a run, and `graph.run(inputs)` makes one and runs it. Making one checks the inputs and calls no node, so a host can save it and resume it somewhere else. To make one and run it at once, write `run = graph.run_sync(inputs)`, or `run = await graph.run(inputs)` in code that runs on an event loop. You pass the graph's inputs as one mapping, by the names its record gives them. Conductor then calls every node that is ready, until the run is complete, waits for a person, fails or is stopped. You get back a `Run`, and its `status` says how it stopped:

| `status` | What it means |
|---|---|
| `complete` | Every call is done. |
| `waiting` | A node is waiting for a person to answer. |
| `failed` | A call failed, and its node's policy doesn't skip failed calls. |
| `stopped` | A series had more items than the limit you set with `max_items=`. |
| `cancelled` | You cancelled the run, so it ended for good. |
| `timed_out` | The `timeout=` you gave ran out. |
| `declined` | A person declined to answer a question, so the run ended for good. |
| `ready` | There's a call left to make, as before the first call or once the last question is answered. |
| `running` | Only in a checkpoint taken while nodes were still being called, or in a run handed on to another process. |

`run.resume_sync()` and `await run.resume()` carry on the same way. `run.stream()` does the same, and also yields an event each time a node starts, finishes or fails, and for each value a node hands to `emit`. Write it as `async for event in run.stream():`. A `break` then stops the run's calls, where a stream kept in a variable goes on until you `await` its `aclose()`. Each event says when it happened, as `event.at`, and a `node_complete` how long the node's calls took, as `event.seconds`. `run.to_json()` is the whole run, so the next `resume()` can happen in another process. `cancel=` on any of them ends the run for good, and `run.stream(hand_back=)` stops it to go on later.

A run's limits are `max_items=`, `timeout=` and, for `run.stream()`, `checkpoint_every=`, the fewest seconds from when you have saved one copy of the run to when you are handed the next. A copy comes once a call has finished since the last one and those seconds have passed since you asked for the event after it. Choose them as the seconds of finished calls you can afford to make again after a crash. `checkpoint_every=0` hands one over after every outcome recorded, but never while the last one is still waiting for you to take it. A value a run can't take is refused before anything runs. If you keep limits in settings of your own, `check_limits(max_items=..., timeout=..., checkpoint_every=...)` checks them the same way at startup, with no run. How each status is worked out, and when it changes, is in `python -m conductor.about running`.

### The type of a graph input

A graph input has the type of the inputs it feeds. The record can say the type itself. That suits a graph that must keep its interface while its nodes change, and an editor where a person draws the inputs first:

```python
from conductor import Column, Graph, NodeRegistry, Table, node


@node("sort")
def sort[R](table: Table[R], by: Column[R]) -> Table[R]:
    """Sorts the rows of a table by one column."""
    return table.sort(by)


declared = {
    "inputs": {
        "sales": {
            "type": "Table",
            "columns": [{"name": "region", "type": "str"}, {"name": "amount", "type": "float | None"}],
        }
    },
    "nodes": {"sort": {"node": "sort", "inputs": {"table": {"graph_input": "sales"}, "by": {"constant": "amont"}}}},
    "outputs": {"sorted": {"node": "sort", "output": "result"}},
}
registry = NodeRegistry()
registry.add(sort)
graph = Graph.compile(declared, registry)

print(graph.inputs["sales"].type)  # Table[region: str, amount: float | None]
print(graph.problems[0].msg)  # The graph record gives 'by' a value that isn't valid: Input should be 'region' or 'amount'. Give it a value of the input's type.
```

From there on, the graph input is an output of that type. A node that doesn't take it has the problem an edge would give it.

A type is written by its id, with `list[...]`, `Series[...]` and `| None` around it as in a Python signature. Conductor's own types, such as `int`, `str`, `date`, `Decimal`, `Any` and `Table`, are always there. A class of your own has its name as its id, or the one you give it with `@host_type`, and is there when a node in the registry uses it, or when you name it with `NodeRegistry(types=[...])`. A generic model's id has its arguments, as `registry.types` lists it: `Box[int]`. So a node that reads one page stays as it is, and the graph says whether a caller gives one or several:

```python
from conductor import Graph, NodeRegistry, node
from pydantic import BaseModel


class Page(BaseModel):
    text: str


@node("read")
def read(page: Page) -> str:
    """Reads the text of a page."""
    return page.text


registry = NodeRegistry()
registry.add(read)


def texts_of(type_: str) -> Graph:
    record = {
        "inputs": {"pages": {"type": type_}},
        "nodes": {"read": {"node": "read", "inputs": {"page": {"graph_input": "pages"}}}},
        "outputs": {"texts": {"node": "read", "output": "result"}},
    }
    return Graph.compile(record, registry)


print(texts_of("Page").run_sync({"pages": {"text": "a"}}).outputs)  # {'texts': 'a'}
print(texts_of("Series[Page]").run_sync({"pages": [{"text": "a"}, {"text": "b"}]}).outputs)  # {'texts': ['a', 'b']}
print(texts_of("Series[Pgae]").problems[0].type)  # unknown_type
```

An id that names no type is a problem of the graph, as an unknown node is, so an editor can still open the graph and show it.

## One or many

A node's types say how many values it deals with. `text: str` is one value, and `Series[str]` is many. Each value in a series is an item. Conductor calls a node either once, or once per item.

```text
  split ──> clean (item 0, 1, 2 …) ──> summarise (item 0, 1, 2 …) ──> join (once)
```

- `split` returns a `Series`, and `clean` takes one value. So `clean` is called once per item, [one at a time](writing-nodes.md#several-calls-at-once) unless its `Policy` says otherwise. That's a loop.
- `summarise` is wired to `clean`, so it's in the loop too. A call starts as soon as its arguments exist, so item 0 can go all the way through while item 9 is still being cleaned.
- `join` takes a `Series`, so it collects the loop. It waits for every item, then it's called once with all of them as a list, in order. A `Table` input collects rows into a table the same way.
- A value from outside the loop, returned by a node before `split`, is the same on every call inside it.

A node inside a loop can return a `Series` too. Say each document has lines of its own. That starts a second loop inside the first, and a call for one line has two item indexes: `(0, 3)` is document 0, line 3. Collecting ends only the inner loop, so a node that collects the lines is called once per document.

A table is one value, and so is a `list`. Neither starts a loop by itself. To loop over one, use a node that returns a `Series`, such as Split in `syv-conductor-nodes`. A list the caller gives is looped over when its graph input is a `Series`.

Two series that aren't one inside the other never pair up item by item. Compiling reports `series_not_nested` until you put one inside the other.

When an argument is `None` and its input doesn't take `None`, the call is left out: the node isn't called for that item. `run.left_out` lists the calls left out ([writing nodes](writing-nodes.md#types) says more).

## Branches and questions

A node with branches returns `SKIPPED` for the ones it doesn't take. Nodes wired only to a skipped branch are skipped. Inside a loop, that's for that one item. Outside a loop, they're skipped altogether.

A node switched off in the record (`"off": true`) is skipped the same way, on every call. It still compiles, so its problems still show, though its inputs need no value. It is never called, and the nodes wired only to it are skipped, and are shown as ones that may be skipped. The graph inputs only it takes, and its own outputs, drop out of the graph's inputs and outputs.

A node raises `Ask` when a person has to answer. That call waits, and so does every call after it. The rest of the graph runs on, and the run ends `waiting`. `run = run.answer(waiting, value)` gives an answer, which is checked before anything runs. Then `run = run.resume_sync()` carries on. No call that finished is made again. A person who won't answer is declined with `run = run.decline(waiting, reason=...)`: the run ends `declined`, for good. What ran before keeps its results, and nothing more is called. A decline is not an answer. To reject one item and let the run go on, answer it.

## Running again

`run.again_sync(changed)` starts a new run with some inputs changed, and reuses what it can from the previous run. When a call would get exactly the same arguments as a call of the same node last time, conductor reuses that result, or that person's answer, and doesn't call the node. So if you add one line to a CSV of 5,000, a node that runs per line is called only for the new one.

Reuse reaches one run back. If you change a setting from A to B and then back to A, the last run calls the node again: once the node is done in the run with B, that run drops what it didn't use. To use a run further back, give that one as `previous=`.

A node whose result depends on the outside world rather than its arguments opts out with `Policy(reuse_when_inputs_match=False)`. To call a node again though nothing changed, forget it: `run.again_sync(forget=["fetch"])`. A node [inside a subgraph](subgraphs.md#finding-what-happened-inside) is named by its path: `forget=["round/notes"]`.

`run.again_sync(changed, up_to=["answer"])` runs one node, as an editor does when a person presses it. It calls `answer` and the nodes it needs, and never another, whatever its policy. A node outside keeps the outcomes that still hold. The run is `ready` if calls are left, and `run.resume_sync()` makes them. `resume`, `stream`, `graph.run`, `graph.stream`, `graph.estimate` and `Run` take `up_to=` too.

The rest of the graph may be unfinished. `up_to=["answer"]` asks only that `answer` and the nodes it needs have no problems, and that the inputs they take have a value. If you make the run first, say it at both places: `Run(graph, inputs, up_to=["answer"]).resume_sync(up_to=["answer"])`. A node that breaks in an edit isn't paid for again either. What it gave is kept with the run, through `to_json` too, and is reused once the node is mended.

`graph.inputs_up_to(["answer"])` gives the inputs such a run takes, described as in `graph.inputs`. An editor shows these fields for the node a person is about to run, and gives no other:

```python
from conductor import Graph, NodeRegistry

editor = NodeRegistry()


@editor.node("fetch")
def fetch(url: str) -> str:
    """Fetches a page."""
    return f"the page at {url}"


@editor.node("answer")
def answer(page: str, question: str) -> str:
    """Answers a question about a page."""
    return f"{question} See {page}."


@editor.node("mail")
def mail(to: str, body: str) -> str:
    """Sends a mail."""
    return f"sent to {to}"


drawn = Graph.compile(
    {
        "inputs": {"url": {}, "question": {"default": "What is it about?"}, "to": {}},
        "nodes": {
            "fetch": {"node": "fetch", "inputs": {"url": {"graph_input": "url"}}},
            "answer": {
                "node": "answer",
                "inputs": {
                    "page": {"sources": [{"node": "fetch", "output": "result"}]},
                    "question": {"graph_input": "question"},
                },
            },
            "mail": {"node": "mail", "inputs": {"to": {"graph_input": "to"}}},  # not done: it has no body
        },
    },
    editor,
)
for name, field in drawn.inputs_up_to(["answer"]).items():
    print(name, field.type, "required" if field.required else field.default)
# url str required
# question str What is it about?
pressed = drawn.run_sync({"url": "example.com"}, up_to=["answer"])
print(pressed.results["answer"])  # {'result': 'What is it about? See the page at example.com.'}
```

This works after you edit the graph too. `Run(edited_graph, old_run.inputs, previous=old_run).resume_sync()` reuses the old run for every node the edit left alone: the same id, version, code, inputs and outputs, inside the same loops. So changing the prompt of the last node calls only that node. `old_run.inputs` leaves out each input whose value is the old graph's default, so an input the caller left out gets the edited graph's default.

### Whether an edit changed what a graph does

A person who moves a node or gives an input a new title changes the record, and not what the graph does. `record.without_labels()` is the record without what only a person or your host reads: each graph input's and output's `title`, `description` and `display`, and each node's `display`. Compare it to tell the one kind of edit from the other, or keep its hash as what somebody approved:

```python
import hashlib
import json

from conductor import GraphRecord


def digest(record: GraphRecord) -> str:
    written = json.dumps(record.without_labels().model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(written.encode()).hexdigest()


data = drawn.record.model_dump(mode="json")
data["nodes"]["fetch"]["display"] = {"x": 120, "y": 40}
moved = GraphRecord.model_validate(data)
data["inputs"]["question"]["default"] = "Who wrote it?"
edited = GraphRecord.model_validate(data)
print(digest(moved) == digest(drawn.record))  # True
print(digest(edited) == digest(drawn.record))  # False
```

Compare the JSON and not the records with `==`. In Python `1 == True == 1.0`, so two records with these constants are equal, and do different things. The hash covers neither the subgraphs' own records nor your functions' code.

With a compiled graph at hand, `graph.fingerprint` leaves out the same labels and covers the subgraphs' records too. It's short, which is enough to tell a change by, but not for an approval.

## When something fails

Every failure is a `Problem`, with a `type`, a `loc`, a `msg` and a `ctx`. A host routes by `type`, and may [word it itself](#in-your-own-words). The `loc` of a problem in `graph.problems` is its path in the graph record, such as `("nodes", "shout", "inputs", "mark")`, so an editor marks the place by it alone. A refused call's starts with the argument, and a failed run's names the call, `("shout", 1)`.

- Compiling puts its problems in `graph.problems`.
- A node that fails puts its problem on its `node_failed` event, and as the run's `cause`. If the run was cancelled by then, it ends `cancelled` instead.
- A node with `Policy(on_failure="skip")` leaves a failed call out instead, and the run goes on. Read `run.failed_calls` after such a run: it can be `complete` though calls failed ([writing nodes](writing-nodes.md#when-one-item-may-fail)).
- A call conductor can't act on, such as a wrong answer, raises `InvalidCallError` with every problem listed. It is also pydantic's `ValidationError`, so a web host that answers those with a 422 answers it so too.
- What a run can't give is a `RunError`. Reading `run.outputs` of a run that isn't complete raises it, with the run's `cause` as its problem, and so does writing a run as JSON when a node left a value in it that JSON can't write. A run that failed in the same process raises it from the node's own traceback, so you see where the node failed. It isn't a `ValidationError`: a bug in a node is a 500, not a caller's fault.

Retries are set on the node's `Policy` ([writing nodes](writing-nodes.md#when-something-fails)). Once a call fails, no new call starts. The calls already running finish and are kept, so resuming doesn't make them again.

## In your own words

The titles your nodes declare and the messages conductor writes are for whoever builds the graph, and conductor's are in English. A server whose users read several languages keeps a registry and a catalogue of problems for each. `registry.reword` and `PROBLEMS.reword` return new ones and change nothing, so the languages don't touch each other:

```python
from typing import Annotated

import conductor_nodes
from conductor import PROBLEMS, Graph, InvalidCallError, NodeRegistry, Param, ProblemCatalogue, make_graph

registry = NodeRegistry()


@registry.node("discount")
def discount(price: float, percent: Annotated[int, Param(title="Percent", ge=1, le=50)]) -> float:
    """Takes some percent off a price."""
    return price * (100 - percent) / 100


every_problem = ProblemCatalogue.joined(PROBLEMS, conductor_nodes.PROBLEMS)  # and SERVING_PROBLEMS, and your own
DANISH = {"missing_input": "'{graph_input}' mangler.", "invalid_input": "'{graph_input}' er forkert: {reason}."}
DANISH_NODES = {"division_by_zero": "Man kan ikke dele med 0."}  # refused without conductor_nodes.PROBLEMS above

REGISTRIES = {
    "en": registry,
    "da": registry.reword(nodes={"discount": {"title": "Rabat", "inputs": {"percent": {"title": "Procent"}}}}),
}
WORDS = {
    "en": every_problem,
    "da": every_problem.reword(DANISH | DANISH_NODES, errors={"less_than_equal": "det må højst være {le}"}),
}

record = make_graph(discount)


def start(inputs: dict[str, object], language: str) -> list[str]:
    graph = Graph.compile(record, REGISTRIES[language])
    titles: dict[tuple[str | int, ...], str | None] = {("inputs", name): port.title for name, port in graph.inputs.items()}
    try:
        graph.run_sync(inputs)
    except InvalidCallError as refused:
        return [WORDS[language].words(problem, name=titles.get(problem.loc)) for problem in refused.problems]
    return []


print(REGISTRIES["da"].describe().nodes["discount"].title)  # Rabat
print(start({"percent": 80}, "da"))  # ["'price' mangler.", "'Procent' er forkert: det må højst være 50."]
print(start({"price": 200.0, "percent": 80}, "en")[0])
# The value given for 'Percent' isn't valid: Input should be less than or equal to 50. Give a value of the input's type.
```

`reword` titles types and categories too, by id: `registry.reword(types={"str": "Tekst"}, categories={"logic": "Logik"})`. A node and its ports also take a `description`, and a port `choices`, each by its id with a title and a description: `{"upper": {"title": "Store"}}`. What you leave out keeps the node's words, and so does its `deprecated` text. A port a hook makes is titled by its name as well, such as `value_1` of `logic-all`, but a title the hook gives it wins, since that may come from the graph. Conductor can't know such a name before a graph is compiled, so a misspelt one is not refused there. The palette, a graph's description and a waiting call's questions show the titles. They never change a fingerprint, a result or a saved run. Add the nodes first: a key that names nothing in the registry is refused. The rest is in `python -m conductor.about types`.

`words` takes any problem: one of a graph, a refused call, a run's `cause`, or one in a saved run or a run's view, which keep the English `msg`. So word a problem where you show it, not where you save it. A problem that an older version of conductor saved with another message, and a message a node wrote itself, are shown as they are.

In a problem about an input, `{graph_input}` or `{input}` is the input's name in the graph. To show your own title, give it as `name=`, as `start` does above. It stands in place of whichever of the two the sentence has, so you never look at the type. In a kind of problem you declare yourself, keep `{graph_input}` and `{input}` for the input it is about, and use only one of them. A sentence with neither stays as it is, and so does a message shown as it is. `name=None` keeps the graph's name, as for `price`, which has no title. The problem itself is left as it is. A refused input's `loc` is `("inputs", name)`. A problem of a graph with an `{input}` has `("nodes", node_id, "inputs", input)`, and one of a run has the input's name in `ctx["input"]`.

The errors a `{reason}` can be, conductor's and pydantic's, are listed with their keys in the reference: `python -m conductor.about problem-and-error-types`.

Each problem belongs to one of four groups, `kind.section`, as on the [problems page](problems.md). Whoever only uses a finished graph never meets "Compiling a graph", but for `unknown_graph_input` if your code gives a value under a name the graph has no input of, and "Reading a run" is for whoever writes the host. What they do meet is a refused input (`missing_input`, `invalid_input`), a refused answer (`invalid_answer`, `missing_answer`, `answer_stale`, `not_waiting`), and why their run stopped (`run.cause`), with the problems of your own nodes among those. So word these first.

A type or a `{key}` that conductor doesn't have is refused as soon as you give it. What you haven't worded is one line of a test away, with the types you leave in English on purpose:

```python
LEFT_IN_ENGLISH = every_problem.types - {"missing_input", "invalid_input", "division_by_zero"}  # yours: a list of types


def test_every_problem_has_danish_words() -> None:
    assert every_problem.types - DANISH.keys() - DANISH_NODES.keys() == LEFT_IN_ENGLISH
```

## Who may read what

Say your nodes open documents, and not everyone may read each one. **The node that opens a document checks who asks.** However a document reaches it, each call checks, and the run's [context](writing-nodes.md#what-the-host-gives-the-run) says who the run is for:

```python
from dataclasses import dataclass

from conductor import Context, NodeError, Policy


@dataclass(frozen=True)
class Reader:
    may_read: frozenset[str]


@dataclass
class Document:
    id: str


TEXTS = {"pay": "What everyone is paid"}  # stands in for your storage
reading = NodeRegistry(context_type=Reader)


@reading.node(
    "open", title="Open", description="Opens a document.", policy=Policy(reuse_when_inputs_match=False)
)
def open_document(ctx: Context[Reader], document: Document) -> str:
    if document.id not in ctx.may_read:
        raise NodeError("You may not read this document.", type="may_not_read")
    return TEXTS[document.id]


opening = Graph.compile(make_graph(open_document, constants={"open.document": {"id": "pay"}}), reading)
ida, bo = Reader(frozenset({"pay"})), Reader(frozenset())
run = opening.run_sync(context=ida)
print(run.outputs)  # {'result': 'What everyone is paid'}
refused = run.again_sync(context=bo)
print(refused.status, refused.cause)  # failed type='may_not_read' loc=('open',) msg='You may not read this document.'
```

Without `reuse_when_inputs_match=False`, Bo's run would reuse the text opened for Ida, since reuse doesn't look at the context. Give the same policy to every node whose own function calls `open_document`, or runs a graph with it.

**The check is for the person the context names, when the call is made.** Whoever may see the run sees what it opened, and a finished call isn't checked again when someone else goes on with the run. In a [served run](serving-runs.md#who-sees-which-run), the context is made from the metadata of the one who started it. So whoever may answer its questions can choose what it opens, with that person's rights. Your `run_filter` decides who may see and answer it.

**Keep a run's JSON to the host.** A run made from another person's keeps what the other nodes gave, such as a summary made from the document, though not the text of the node that is never reused. `run.results` doesn't show them, but `run.to_json()` has them.

### Finding your values in a graph

To tell a person already while they edit, look for the documents the graph sets. `graph.values_of(Document)` yields each one with its place:

```python
print(list(opening.values_of(Document)))  # [(('nodes', 'open', 'inputs', 'document'), Document(id='pay'))]
```

It finds a constant on a node's input, at `("nodes", node, "inputs", input)`, and a graph input's default, at `("inputs", name)`. It finds the same inside each subgraph, with the subgraph node's path in front, and a value inside a list, a dict's values or a field of a model or a dataclass. With `inputs=`, it checks a caller's inputs as a run would, and finds them in place of the defaults. A value set twice is yielded twice, so collect them into a set to have each once.

A constant on an input that takes any value, such as `Any`, stays the plain JSON the record holds, and a later node may read it as a `Document`. This walk reads every value that way:

```python
from collections.abc import Iterator, Mapping

import polars as pl
from pydantic import TypeAdapter, ValidationError
from pydantic_core import PydanticSerializationError

from conductor import JSON_CONFIG


def documents_found(graph: Graph, inputs: Mapping[str, object] | None = None) -> Iterator[Document]:
    """Documents the graph sets, or that `inputs` gives it. A run may open others too."""
    for _, value in graph.values_of(object, inputs=inputs):
        if isinstance(value, Document):
            yield value
        elif not isinstance(value, pl.DataFrame):
            try:
                written = TypeAdapter(object, config=JSON_CONFIG).dump_json(value)
                found = TypeAdapter(Document).validate_json(written)
            except (PydanticSerializationError, ValidationError):
                continue  # it holds a table, or can't be read as a document
            yield found
```

**It is an early answer, and never the check that guards.** It misses:

- a document inside a table, or in a dict's keys, and a value of another class that holds a table;
- one a node makes while the graph runs, such as by reading it from a text, and one a person answers with;
- a default that a node's own function declares;
- one on a node that didn't compile;
- a value of another class that yours [`accepts`](writing-nodes.md#a-type-that-takes-another), if yours can't be read from the other's JSON, such as with other field names or `extra="forbid"`.

It may also find a value that only looks like a document.
