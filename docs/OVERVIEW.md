# How it works

This is how conductor runs your functions as a [graph](glossary.md#graph): the result of one goes into the next, and your types say how often each one runs.

When you have read this page, you can look at a drawn graph and tell what it will do.

## A small graph

Let's start with three functions. One splits a text into lines, one shouts a line, and one puts the lines together again:

```python
from conductor import Graph, NodeRegistry, Series, make_graph

texts_registry = NodeRegistry()


@texts_registry.node("lines")
def lines(text: str) -> Series[str]:
    """Splits a text into lines."""
    return text.splitlines()


@texts_registry.node("shout")
def shout(line: str) -> str:
    """Puts a line in capitals."""
    return line.upper() + "!"


@texts_registry.node("join")
def join(texts: Series[str]) -> str:
    """Puts many texts together in one."""
    return " ".join(texts)


shouting = Graph.compile(make_graph(lines, shout, join), texts_registry)
shouted = shouting.run_sync({"text": "hi\nthere"})

print(shouted.status)  # complete
print(shouted.outputs)  # {'result': 'HI! THERE!'}
```

Each function is a [node](glossary.md#node). `make_graph` connects them in a row.

Here `lines` returns two texts, so `shout` runs twice. Then `join` runs once, with both of them.

You didn't write a loop. Conductor found out from the types.

Now let's go through it one step at a time.

## Conductor reads your types

You write a node as a normal function with type hints. It can be a `def` or an `async def`.

Conductor reads the function's signature once, when `@registry.node(...)` decorates it:

- Each parameter becomes an [input](glossary.md#input-and-output).
- The return type becomes the outputs.

And from that, you get:

- **Checks.** The values stored in the graph, what a caller gives, and what the node returns are all checked against your types.
- **A description for an editor.** `describe()` gives each input and output with its type, JSON schema, title and [widget](glossary.md#widget).
- **The calls.** Conductor knows what to call your function with.

So you never write the same thing twice.

!!! tip
    If a parameter has no type, or has a limit that doesn't fit its type, you get a `NodeDeclarationError` as soon as the module is imported. You don't have to run a graph to find out.

## Compile it

`make_graph` gave you a [graph record](glossary.md#graph-record). That's the graph as JSON, the same as an editor would save.

`Graph.compile(record, registry)` checks the record, and gives you a `Graph` you can run. Conductor will:

- Find the function of each node in the [registry](glossary.md#registry), in the version the record asks for.
- Compile each [subgraph](subgraphs.md) once, on its own.
- Check every [edge](glossary.md#edge) and every [constant](glossary.md#constant).
- Work out the types of a node that takes any type, from what is connected to it.
- Call your [hooks](nodes-any-type.md#when-the-values-decide-the-outputs), if a node has some that work out its inputs and outputs.

None of your nodes are called yet.

What if something is wrong? Compiling a broken graph doesn't raise. You get a list instead:

```python
broken = Graph.compile({"nodes": {"shout": {"node": "shout"}}}, texts_registry)

print(broken.problems[0].msg)  # 'line' gets no value. Wire an edge into it, give it a constant, or make it a graph input.
print(broken.problems[0].loc)  # ('nodes', 'shout', 'inputs', 'line')
```

Each one is a [problem](glossary.md#problem). It says what is wrong, where, and what to do about it. So an editor can show it right on the node. Here is [every kind of problem](problems.md).

A graph with problems can't run as a whole. But you can still [run the nodes that are ready](#run-only-some-of-the-nodes).

To see how often each node will run, ask the compiled graph:

```python
described = shouting.describe().nodes

print(list(described))  # ['lines', 'shout', 'join']
print(described["shout"].loops_over)  # lines.result
print(described["join"].loops_over)  # None
```

The nodes come in the order they run. `shout` runs once per [item](glossary.md#item) of what `lines` returns, and `join` runs once.

## Run it

In a script, a test or a notebook:

```text
run = graph.run_sync(inputs)
```

In `async` code, such as a FastAPI route:

```text
run = await graph.run(inputs)
```

You give the inputs as one dict, by the names the graph gives them.

Conductor checks them first. If one is wrong, you get an error and no node is called.

Then it calls every node that is ready, and goes on until there's nothing more it can do. You get back a [`Run`](glossary.md#run).

### See how it stopped

Look at `run.status`:

| `status` | What it means |
|---|---|
| `complete` | Every [call](glossary.md#call) is done. |
| `waiting` | A node is waiting for a person to answer. |
| `failed` | A call failed, and its node's policy doesn't skip failed calls. |
| `stopped` | A series had more items than the limit you set with `max_items=`. |
| `timed_out` | The `timeout=` you gave ran out. |
| `cancelled` | You cancelled the run. It has ended for good. |
| `declined` | A person declined to answer a question. The run has ended for good. |
| `ready` | There's a call left to make, as before the first call, or once the last question is answered. |
| `running` | Only in a copy taken while nodes were still being called, or in a run handed on to another process. |

How each one is worked out, and when it changes, is in `python -m conductor.about running`.

### Save it, and go on later

`run.to_json()` is the whole run as JSON. Save it, read it back with `Run.from_json(saved, graph)`, and go on with `run.resume_sync()` or `await run.resume()`. That can be days later, and in another process.

Save the graph's record next to it. A saved run can only be read into the graph it was made from, so if somebody edits the graph in the meantime, you need the old one to read it.

You can also make a run without calling anything. `Run(graph, inputs)` checks the inputs and stops there. So you can save it now, and run it somewhere else.

!!! warning
    A run never changes. Every method that goes on with it gives you a new one, so keep it: `run = run.resume_sync()`.

### Follow it while it runs

Do you want to show progress? Use `run.stream()`. It does the same as `resume()`, and gives you an [event](glossary.md#event) each time a node starts, finishes or fails, and for each value a node hands to `emit`:

```text
async for event in run.stream():
    ...
```

`event.at` says when it happened. On a `node_complete`, `event.seconds` says how long the node's calls took.

If you `break` out of that loop, the run's calls are stopped.

!!! note
    If you keep the stream in a variable, a `break` isn't enough. It goes on until you `await` its `aclose()`.

### Stop it

There are two ways to stop a run from outside:

- `cancel=` ends the run for good. `resume()`, `run()` and `stream()` all take it.
- `hand_back=` stops the run so it can go on later. Only `stream()` takes it.

### Set limits

You can give a run:

- `max_items=`, the most items a series may have.
- `timeout=`, the seconds it may take.
- `checkpoint_every=`, only for `stream()`. It says how often you get a copy of the run to save.

A value that makes no sense is refused before anything runs.

How do you pick a `checkpoint_every=`? If your process crashes, the calls that finished after the last copy are made again. So give it the seconds of finished work you can afford to do twice. With `0`, you get a copy each time something has finished.

!!! info "When does the next copy come?"
    The seconds count from when you have saved one copy, that is, when you ask for the event after it. The next one comes once they have passed and a call has finished. You never get a new copy while the last one waits for you to take it.

If you keep these limits in your own settings, check them when your app starts, with `check_limits(max_items=..., timeout=..., checkpoint_every=...)`. It needs no run.

## One or many

Look at the types again, and you can see how many values a node takes at a time:

- `line: str` is one value.
- `Series[str]` is many. Each of them is an item.

That decides how often a node is called. Here is a longer graph:

```text
  split ──> clean (item 0, 1, 2 …) ──> summarise (item 0, 1, 2 …) ──> join (once)
```

- **`split` returns a `Series`, and `clean` takes one value.** So `clean` is called once per item. That's a [loop](glossary.md#loop).
- **`summarise` comes after `clean`, so it's in the loop too.** It doesn't wait for all of them. Item 0 can go all the way through while item 9 is still being cleaned.
- **`join` takes a `Series`, so it [collects](glossary.md#collect) the loop.** It waits for every item. Then it's called once, with all of them as a list, in order.

A node that takes a `Table` collects rows into a table in the same way.

!!! tip
    The calls of one node are made [one at a time](nodes-series.md#several-calls-at-once), unless its `Policy` says otherwise.

What about a value from before the loop, returned by a node before `split`? It's the same on every call.

### A loop inside a loop

A node in a loop can return a `Series` too. Say you have many documents, and each one has many lines.

Then you have a loop inside a loop. A call for one line has two numbers: `(0, 3)` is document 0, line 3.

When a node collects the lines, it ends the inner loop only. So it's called once per document, with that document's lines.

Two series that have nothing to do with each other are never paired up item by item. Compiling reports `series_not_nested`, until you put one inside the other.

### A list is one value

A `list` or a [table](glossary.md#table) is one value, so it doesn't start a loop.

To go through one item by item, use a node that returns a `Series`. `syv-conductor-nodes` has one, called Split.

If it's the caller who gives the list, let the graph input be a `Series`. You'll see how [below](#the-type-of-a-graph-input).

### When a value is `None`

If a node's input is a `str` and it gets `None`, the node isn't called for that item. The call is [left out](glossary.md#left-out), and `run.left_out` lists it.

If you want the node to get the `None`, write `str | None`. There's more in [writing nodes](nodes-types.md).

## Take one way or another

Now let's pay some invoices. Small ones are paid at once. Large ones need a person:

```python
from dataclasses import dataclass

from conductor import SKIPPED, Ask

invoice_registry = NodeRegistry()


@dataclass
class Size:
    small: int = SKIPPED
    large: int = SKIPPED


@invoice_registry.node("size")
def size(amount: int) -> Size:
    """Sends a large amount one way, and a small one another."""
    return Size(large=amount) if amount >= 1000 else Size(small=amount)


@invoice_registry.node("pay")
def pay(amount: int) -> str:
    """Pays an amount."""
    return f"paid {amount} kr."


@invoice_registry.node("approve", asks=True)
def approve(amount: int) -> bool:
    """Has a person approve an amount."""
    raise Ask(f"Approve {amount} kr.?")


invoices = Graph.compile(
    make_graph(
        size, pay, approve,
        edges=[("size.small", "pay.amount"), ("size.large", "approve.amount")],
        outputs={"paid": "pay.result", "approved": "approve.result"},
    ),
    invoice_registry,
)
print(invoices.run_sync({"amount": 20}).outputs)  # {'approved': None, 'paid': 'paid 20 kr.'}
```

`size` has two [branches](glossary.md#branch), `small` and `large`. It gives a value to one of them, and the other stays `SKIPPED`.

20 kr. is small, so `pay` ran. `approve` is connected only to `large`, so it was skipped.

In a loop, this happens for each item on its own.

!!! tip "Switch a node off"
    To leave out a node for now without deleting it, write `"off": true` on it in the record. It's never called, and the nodes that get a value only from it are skipped.

    It still compiles, so you still see its problems, but its inputs need no value. Its own outputs disappear from the graph's outputs, and so do the graph inputs that only it takes.

## Ask a person

What happens with a large invoice?

```python
large = invoices.run_sync({"amount": 5000})
print(large.status)  # waiting
print(large.waiting[0].prompt)  # Approve 5000 kr.?

done = large.answer(large.waiting[0], True).resume_sync()
print(done.status)  # complete
print(done.outputs)  # {'approved': True, 'paid': None}
```

`approve` raised `Ask`. So that call waits, and so does every call that needs its result. The rest of the graph goes on. 🎉

When there's nothing left to do but wait, you get the run back with the status `waiting`. Then you:

1. Show the question to somebody.
2. Give their answer with `run.answer(...)`. It's checked before anything runs.
3. Go on with `resume_sync()`. The calls that are finished aren't made again.

And if the person won't answer? Write `run = run.decline(waiting, reason=...)`. The run ends there for good, as `declined`. What ran before keeps its results, and nothing more is called.

!!! tip
    Declining isn't the same as saying no. To say no to one invoice and go on with the others, answer `False`.

## The type of a graph input

Where does the type of a graph's own input come from? From the nodes that use it. Most of the time you don't think about it.

But you can write the type in the record yourself. It's useful when:

- The graph should keep the same inputs, even if somebody changes its nodes.
- A person draws the inputs first, in an editor.

Here the input `sales` says which columns it has:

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

The record says `amont`. Because conductor knows the columns, it can find that mistake before anything runs.

A node that doesn't take the type you wrote has a problem, the same as with an edge.

### How you write a type

You write it almost as in Python:

- **Conductor's own types** are always there, such as `int`, `str`, `date`, `Decimal`, `Any` and `Table`.
- **Around a type** you can have `list[...]`, `Series[...]` and `| None`.
- **A class of your own** goes by its name, or by the id you gave it with `@host_type`. It's there when a node in the registry uses it, or when you add it with `NodeRegistry(types=[...])`.
- **A generic model** is written with its arguments, as `registry.types` lists it: `Box[int]`.

### One page, or many

This is where it gets useful. Here's a node that reads one page. It's the graph that says if a caller gives one page or several:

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

With `Page`, `read` runs once. With `Series[Page]`, it runs once per page. You didn't change the node.

And the last one has a typing mistake, `Pgae`. That's a problem like any other, so an editor can still open the graph and show it.

## Running again

Say you have a CSV with 5,000 lines, and a node that calls a language model for each. You add one line. You don't want to pay for the other 5,000 again.

Use `run.again_sync(changed)`. It starts a new run with some inputs changed, and [reuses](glossary.md#reuse) what it can from the last one:

```python
longer = shouted.again_sync({"text": "hi\nthere\nyou"})
print(longer.outputs)  # {'result': 'HI! THERE! YOU!'}
```

Here `shout` was called only for `you`. It had seen `hi` and `there` before.

When a call would get exactly the same arguments as a call of the same node last time, conductor takes that result. If a person answered a question, it takes their answer.

### Call a node again anyway

- **Once:** `run.again_sync(forget=["fetch"])`.
- **Always:** give the node `Policy(reuse_when_inputs_match=False)`. That's for a node whose result depends on the world outside, such as today's exchange rate.

A node [inside a subgraph](subgraphs.md#finding-what-happened-inside) is named by its path: `forget=["round/notes"]`.

!!! note "Conductor remembers one run back"
    Say you change a setting from A to B, and then back to A. The last run calls the node again. When the node was done with B, that run dropped the results it didn't use.

    To reuse a run from further back, give it as `previous=`.

### Run only some of the nodes

In an editor, a person often wants to run one node and see what it gives:

```text
run = run.again_sync(changed, up_to=["answer"])
```

This calls `answer` and the nodes it needs, and no others. The other nodes keep the results that still hold.

If there are calls left, the run is `ready`. `run.resume_sync()` makes them.

The rest of the graph can be half finished. Only `answer` and the nodes it needs have to be without problems, and have a value for their inputs.

But which inputs are those? `graph.inputs_up_to(["answer"])` tells you, so your editor can show those fields and no others:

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

`mail` has no body yet, so this graph has a problem. You can still run `answer`.

What if you break a node while you edit? What it gave is saved with the run, and it's reused once the node is mended. So you don't pay for it twice.

!!! info "Where you can write `up_to=`"
    `graph.run`, `graph.stream`, `graph.estimate`, `Run`, `resume`, `stream` and `again` all take it.

    If you make the run first, say it in both places: `Run(graph, inputs, up_to=["answer"]).resume_sync(up_to=["answer"])`.

### After you edit the graph

You can also take an old run with you to a new version of the graph:

```text
run = Run(edited_graph, old_run.inputs, previous=old_run).resume_sync()
```

So if you change the prompt of the last node, only that node is called.

Is the old run saved? Then read it into the old graph first: `Run.from_json(saved, Graph.compile(old_record, registry))`.

A node is reused when your edit left it alone: it has the same id, version, code, inputs and outputs, and is inside the same loops.

!!! note
    `old_run.inputs` leaves out each input that has the old graph's default value. So an input the caller didn't fill in gets the new graph's default.

### Find out if an edit matters

A person moves a node a bit to the left. The record has changed, but the graph still does the same. Do you need to approve it again?

`record.without_labels()` gives you the record without what is only for people and for your app: titles, descriptions, and the `display` of each input, output and node. Keep a hash of that as what somebody approved:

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

Moving the node gave the same hash. Changing the default question gave another.

!!! warning
    Compare the JSON, not the records with `==`. In Python, `1 == True == 1.0`, so two records can be equal and still do different things.

    The hash doesn't cover the records of the subgraphs, or the code of your functions.

If you have a compiled graph, there's also `graph.fingerprint`. It leaves out the same labels, and it covers the subgraphs' records. It's short. That's enough to see that something changed, but don't use it for an approval.

## When something fails

Everything that goes wrong is a `Problem`, with the same four fields:

- `type`: what kind it is. Use this one in your code.
- `loc`: where it is.
- `msg`: a message for a person. You can [write your own](#in-your-own-words).
- `ctx`: the details.

`loc` depends on where the problem comes from. In `graph.problems`, it's the path in the record, such as `("nodes", "shout", "inputs", "mark")`. When a run failed, it's the call, such as `("shout", 1)`. When you gave a wrong argument, it starts with that argument.

And where do you find it?

| What went wrong | Where it is |
|---|---|
| The graph has a mistake | `graph.problems` |
| A node failed | `run.cause`, and the `node_failed` event |
| A node failed, and it has `Policy(on_failure="skip")` | `run.failed_calls`. The run goes on. |
| You gave a wrong input or answer | `InvalidCallError` is raised, with every problem in it |
| You asked a run for something it can't give | `RunError` is raised |

!!! warning
    With `on_failure="skip"`, a run can be `complete` even though some calls failed. So look at `run.failed_calls` after it. There's more in [when one item may fail](nodes-errors.md#when-one-item-may-fail).

### When a node fails

Should it be tried again first? You set that on the node's `Policy`, see [writing nodes](nodes-errors.md).

Once a call has failed, no new calls start. Those already running finish, and their results are kept. So when you resume, they aren't made again.

If the run was cancelled in the meantime, it ends as `cancelled`, not `failed`.

### The two exceptions

**`InvalidCallError`** means the caller did something wrong. It's also pydantic's `ValidationError`. So if your web app answers those with a 422, it does so for these too.

**`RunError`** means the run doesn't have what you asked for. You get one when you:

- Read `run.outputs` of a run that isn't complete. It has the run's `cause` as its problem.
- Write a run as JSON, and a node left a value in it that JSON can't write.

If the node failed in the same process, the error comes with the node's own traceback, so you see the line that failed.

A `RunError` is not a `ValidationError`. A bug in a node is a 500, and not the caller's fault.

## In your own words

Conductor's messages are in English, and they are written for the person who builds the graph. But maybe your users read Danish.

Then you make a registry and a catalogue of problems for each language. `registry.reword` and `PROBLEMS.reword` give you new ones, and leave the old ones as they are:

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

The first caller forgot `price`, and gave a `percent` that is too high. They read both in Danish. The second reads the same mistake in English.

### The titles of your nodes

`registry.reword` changes what people read in the editor: the palette, a graph's description, and the questions of a waiting run. You can reword:

- A node's title and `description`.
- The same for its inputs and outputs, and for its `choices`, each by its id: `{"upper": {"title": "Store"}}`.
- Types and categories: `registry.reword(types={"str": "Tekst"}, categories={"logic": "Logik"})`.

What you leave out keeps the node's own words. So does its `deprecated` text.

Your words never change a result, a saved run or a graph's fingerprint.

!!! tip
    Add all your nodes first, and reword them after. If you reword something that isn't in the registry, it's refused, so you find your typing mistakes.

??? info "Inputs that a hook makes"
    A hook can give a node more inputs, such as `value_1` of `logic-all`. You reword those by name too. If the hook gives one a title, the hook's title wins, since it may come from the graph.

    Conductor can't know these names before a graph is compiled. So here a typing mistake is not refused.

    The rest is in `python -m conductor.about types`.

### The messages

`WORDS[language].words(problem)` gives the message of any problem: from a graph, a refused call, a run's `cause`, or a saved run.

!!! tip
    Saved runs keep the English message. So translate a problem when you show it, not when you save it.

A message that a node wrote itself is shown as it is. So is one that an older version of conductor saved with other words.

### Use your own titles in a message

In your sentences, `{graph_input}` or `{input}` is the name of the input in the graph. To show a title instead, give it as `name=`, as `start` does above. That's how `percent` became `Procent`.

You don't need to know which of the two names the sentence uses. If you give `name=None`, as for `price`, which has no title, the graph's name is shown.

To find the title, look at the problem's `loc`:

- For a refused input, it's `("inputs", name)`.
- For a problem of a graph with an `{input}`, it's `("nodes", node_id, "inputs", input)`.
- For a run, the input's name is in `ctx["input"]`.

!!! note
    Do you declare kinds of problems yourself? Then use `{graph_input}` and `{input}` only for the input it's about, and only one of them in a sentence. A sentence with neither is shown as it is.

What can `{reason}` be? It's one of conductor's or pydantic's errors. They are listed with their keys in `python -m conductor.about problem-and-error-types`.

### Which ones to translate first

There are many kinds of problems, but people who only use a finished graph meet a few. Start with these:

- A refused input: `missing_input` and `invalid_input`.
- A refused answer: `invalid_answer`, `missing_answer`, `answer_stale` and `not_waiting`.
- Why their run stopped, in `run.cause`. The problems of your own nodes are there too.

The [problems page](problems.md) has them in four groups, and `kind.section` says which one a kind is in. People who use a finished graph never meet "Compiling a graph", with one exception: `unknown_graph_input`, if your code gives a value under a name the graph doesn't have. "Reading a run" is for you who write the app.

If you write a type or a `{key}` that conductor doesn't have, it's refused at once. And to find the ones you haven't translated yet, write a test:

```python
LEFT_IN_ENGLISH = every_problem.types - {"missing_input", "invalid_input", "division_by_zero"}  # yours: a list of types


def test_every_problem_has_danish_words() -> None:
    assert every_problem.types - DANISH.keys() - DANISH_NODES.keys() == LEFT_IN_ENGLISH
```

## Who may read what

Say your nodes open documents, and not everybody may read every document.

**Let the node that opens a document check who is asking.** Then it doesn't matter how the document got there. Every call checks.

The run's [context](nodes-context.md) says who the run is for:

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

Ida may read it, and Bo may not. So when Bo runs the same graph again, his run fails.

!!! warning "Don't reuse what was opened for somebody else"
    Reuse doesn't look at the context. Without `reuse_when_inputs_match=False`, Bo's run would take the text that was opened for Ida.

    Give the same policy to every node that calls `open_document` in its own function, or that runs a graph with it.

**The check happens when the call is made, for the person in the context.** Everybody who may see the run sees what it opened. And if somebody else goes on with the run, a finished call isn't checked again.

In a [served run](serving-runs.md#who-sees-which-run), the context is made from the person who started it. So the one who answers its questions can choose what it opens, with the rights of the one who started it. Your `run_filter` decides who may see it and answer it.

**Keep a run's JSON on your server.** When you make a run from another person's run, it keeps what the other nodes gave, such as a summary of the document. The text from the node that is never reused isn't there. `run.results` doesn't show the rest, but it is in `run.to_json()`.

### Finding your values in a graph

It's nice to tell people already while they edit: "You may not read this document."

For that, you need to find the documents in the graph. `graph.values_of(Document)` gives you each one, with its place:

```python
print(list(opening.values_of(Document)))  # [(('nodes', 'open', 'inputs', 'document'), Document(id='pay'))]
```

It finds the documents:

- In a constant on a node's input, at `("nodes", node, "inputs", input)`.
- In the default of a graph input, at `("inputs", name)`.
- Inside each subgraph, with the path of the subgraph node in front.
- Inside a list, the values of a dict, or a field of a model or a dataclass.

Give it `inputs=`, and it checks a caller's inputs as a run would, and looks in those instead of the defaults.

If the same document is there twice, you get it twice. Collect them in a set to have each once.

### Look in inputs of any type too

An input may take `Any`. Then a constant on it is plain JSON, and a later node may read it as a `Document`. To find those too, try to read every value as one:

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

It may also find a value that only looks like a document.

!!! warning "Use this to help people, not to protect documents"
    It can't find everything. The check in the node is what protects you.

It misses:

- A document inside a table, or in the keys of a dict, and a value of another class that holds a table.
- One that a node makes while the graph runs, such as by reading it from a text, and one that a person answers with.
- A default in a node's own function.
- One on a node that didn't compile.
- A value of another class that yours [`accepts`](nodes-types.md#a-type-that-takes-another), if yours can't be read from the other's JSON. That's so if the fields have other names, or with `extra="forbid"`.

## Recap

- You write functions with type hints. The types say what goes in, what comes out, and how often a node runs.
- `Graph.compile` checks a graph and gives you its problems. It calls none of your nodes.
- A `Run` has a `status`. You can save it, answer its questions, and go on later.
- `again` runs it again and reuses what is the same.
- Everything that goes wrong is a `Problem`, and you can write its words yourself.

Next, [write nodes that other people can use](writing-nodes.md), or put [a graph inside a graph](subgraphs.md).

Do you want every rule? They are in the package: `python -m conductor.about`.
