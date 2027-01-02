# Getting started

On this page you write a few Python functions, connect them in a graph, and run it. Then you let the graph stop and ask a person, save it, and go on later.

Each step builds on the one before, so you can put it all in one file and run it as you go.

## Install it

```bash
uv add syv-conductor
```

Conductor needs Python 3.12 or later. It brings only Pydantic, Polars, `annotated-types` and `typing-extensions` with it. There is no web framework, database or login in it: those are yours.

!!! tip
    Do you work with a coding agent? Conductor has skills for it, so it writes nodes and graphs by the rules of the version you installed. See [Work with an agent](work-with-an-agent.md).

## Write a node

Create a file `main.py` with this:

```python
from conductor import Graph, NodeRegistry, Series, make_graph

registry = NodeRegistry()


@registry.node("shout")
def shout(line: str, mark: str = "!") -> str:
    """Puts a line in capitals and adds a mark."""
    return line.upper() + mark
```

That's a [node](glossary.md#node). It's a Python function with a decorator.

The type hints say what goes in and what comes out. Here it takes a text called `line`, and a `mark` that is `"!"` if nobody gives another. It returns a text.

The [registry](glossary.md#registry) is the set of nodes your graphs can use. `"shout"` is the node's id there.

## Call it

It's still a normal function, so you can call it:

```python
print(shout("hello"))  # HELLO!
```

Run the file:

```bash
uv run python main.py
```

You will see `HELLO!`. And that's also how you test a node: call it, and look at what it returns. No graph needed.

## Make a graph

One function isn't much of a [graph](glossary.md#graph). Add two more, one that splits a text into lines and one that joins texts together:

```python
@registry.node("lines")
def lines(text: str) -> Series[str]:
    """The lines of a text."""
    return text.splitlines()


@registry.node("join")
def join(texts: Series[str]) -> str:
    """Joins every text it is given."""
    return "+".join(texts)


graph = Graph.compile(make_graph(lines, shout, join), registry)
```

`make_graph` puts the nodes in a chain, where each one feeds the next.

`Graph.compile` checks that the chain makes sense, and gives you a graph you can run. None of your functions have been called yet.

## Run it

```python
run = graph.run_sync({"text": "a\nb\nc"})

print(run.results["shout"]["result"])  # ['A!', 'B!', 'C!']
print(run.outputs)                     # {'result': 'A!+B!+C!'}
```

You have run your first graph. 🎉

What you get back is a [run](glossary.md#run). `run.outputs` is what the graph returned, and `run.results` has what each node returned on the way.

Why did you give it `text`, and why is the output called `result`?

* `text` is the input of `lines`, and no other node gives it a value. So the graph asks for it.
* `result` is the name of a node's output when it returns one value. The graph returns the output of the last node.

!!! info
    `run_sync` is for a script, a test or a notebook. In async code you write `await graph.run(...)`, which takes the same arguments and gives the same run.

### Let the caller choose the mark

The graph didn't ask for `mark`, because `mark` has a default.

If you want the caller to be able to give it, name it as an input of the graph:

```python
flexible = Graph.compile(make_graph(lines, shout, join, inputs={"mark": "shout.mark"}), registry)

print(flexible.run_sync({"text": "a\nb"}).outputs)               # {'result': 'A!+B!'}
print(flexible.run_sync({"text": "a\nb", "mark": "?"}).outputs)  # {'result': 'A?+B?'}
```

It's still optional. Without it, you get the default.

## One or many

Look at the run again. You gave one text, and `shout` ran three times. But you never wrote a loop.

The types did that. `str` is one text, and `Series[str]` is many:

* `lines` returns a [`Series`](glossary.md#series) of three texts. `shout` takes one text, so conductor calls it three times, once for each line. That's a [loop](glossary.md#loop).
* `join` takes a `Series[str]`, so it's called once, with all three results in order. That ends the loop.
* `mark` comes from outside the loop, so it's the same on every call.

Inside your function, a `Series` is a plain list.

!!! warning
    A `None` is left out of that list. So don't collect two `Series` and match them up by their place: one `None`, and the rest no longer fit together. Put what belongs together in one value first, and collect that.

!!! note
    Only a `Series` starts a loop. If a node returns a plain `list` or a table, that's one value, and the next node gets all of it. To loop over it, return it as a `Series` from a node, or use the Split node from [`syv-conductor-nodes`](https://github.com/syv-ai/conductor/tree/main/packages/conductor-nodes).

??? note "More about loops, for when you need it"
    * The calls of a loop are made one at a time. A node can also be [called for several items at once](nodes-series.md#several-calls-at-once).
    * Write `Series[str | None]` to get the items that are `None` too, each in its place.
    * A node inside a loop gets one item per call, so a `Series` input on it [can't collect that same loop](nodes-series.md#compare-each-one-with-all-of-them). To compare each item with all of them, collect the items first in a node outside the loop, such as `series-collect` from `syv-conductor-nodes`, and wire its result in.

## Nodes that ask a person

Now something closer to real work: approving invoices.

You get a CSV file with invoices. Small ones are fine. But for a large one, you want a person to decide.

Here are the nodes, in a registry of their own:

```python
from typing import TypedDict

from conductor import Ask

registry = NodeRegistry()


class Invoice(TypedDict):
    name: str
    amount: int


@registry.node("read")
def read(csv: str) -> Series[Invoice]:
    """Reads invoices from a CSV text."""
    found = [line.split(",") for line in csv.splitlines()[1:]]
    return [Invoice(name=name, amount=int(amount)) for name, amount in found]


@registry.node("approve", asks=True)
def approve(name: str, amount: int) -> bool:
    """Approves an invoice, or asks a person to."""
    if amount < 1000:
        return True
    raise Ask(f"Approve {name}, {amount} kr.?")


@registry.node("summary")
def summary(approved: Series[bool]) -> str:
    """Tells how many invoices were approved."""
    return f"{sum(approved)} of {len(approved)} approved"


print(approve("Ida", 100))  # True
```

The new part is in `approve`:

* `raise Ask(...)` stops and asks a person.
* `asks=True` says up front that the node may do that.
* The return type says what the answer is. Here it's `bool`, so it's a yes or a no.

`read` returns a `Series` of invoices, so `approve` runs once for each invoice.

This time a chain isn't enough, because `approve` needs two values from `read`. So you say where each [edge](glossary.md#edge) goes. `read.result.name` is the field `name` of the `result` that `read` gives:

```python
record = make_graph(
    read,
    approve,
    summary,
    edges=[
        ("read.result.name", "approve.name"),
        ("read.result.amount", "approve.amount"),
        ("approve.result", "summary.approved"),
    ],
    outputs={"summary": "summary.result"},
)
graph = Graph.compile(record, registry)

csv = "name,amount\nIda,100\nBo,5000\n"
run = graph.run_sync({"csv": csv})

print(run.status)  # waiting
for waiting in run.waiting:
    print(waiting.prompt)
# Approve Bo, 5000 kr.?
```

!!! note
    An `Invoice` here is a `TypedDict`, so it's one value, `result`, with fields in it. It's the same with a pydantic model. But if a node returns a dataclass, each field is an output of its own, and the edge is `read.name`. See [Several outputs](nodes-branches.md).

Ida's invoice was approved right away. Bo's is waiting for a person. And `summary` is waiting too, because it needs every answer.

To show the [question](glossary.md#question) in your app, look at what is in `run.waiting`. Each entry has the `prompt`, the `node` that asked, and its `questions`, each with a JSON schema you can draw a form from:

```python
print(run.waiting[0].node)  # approve
print(run.waiting[0].questions[0].json_schema)  # {'type': 'boolean'}
```

You will answer it in a moment. But first, a look at the graph.

## The graph as JSON

So far you have made the graph in Python. But a graph is plain JSON, so an editor can make it just as well: you write the functions, and someone else connects them.

This is what an editor would save for the same graph:

```python
saved_graph = """{
  "inputs": {"csv": {}},
  "nodes": {
    "read": {"node": "read", "inputs": {"csv": {"graph_input": "csv"}}},
    "approve": {"node": "approve", "inputs": {
      "name": {"sources": [{"node": "read", "output": "result", "field": "name"}]},
      "amount": {"sources": [{"node": "read", "output": "result", "field": "amount"}]}
    }},
    "summary": {"node": "summary", "inputs": {"approved": {"sources": [{"node": "approve", "output": "result"}]}}}
  },
  "outputs": {"summary": {"node": "summary", "output": "result"}}
}"""

graph = Graph.compile(saved_graph, registry)
run = graph.run_sync({"csv": csv})
print(run.status)  # waiting
```

It has three parts:

* `inputs` is what the graph takes. An input can have a default, as in `{"csv": {"default": "..."}}`.
* `nodes` are the nodes in it, and where their inputs come from.
* `outputs` is what the graph returns.

So a graph works a bit like a function: this one takes `csv` and returns `summary`.

Each node has an id of its own in the graph, and `node` says which of your functions it uses. They are often the same. But a graph that uses `approve` twice needs two ids.

And each input of a node gets one of these:

* A `constant`: a fixed value, the same on every call.
* A `graph_input`: a value the caller gives, under one of the names in `inputs`.
* `sources`: the edges into it. `{"node": "read", "output": "result", "field": "name"}` is the `name` of each invoice `read` returns.

### Ask the graph about itself

Once it's [compiled](glossary.md#compile), the graph can tell you what it takes, what it gives, and how often each node runs:

```python
print(list(graph.inputs))  # ['csv']
print({name: output.type for name, output in graph.outputs.items()})  # {'summary': 'str'}
print(graph.describe().nodes["approve"].loops_over)  # read.result
```

If you want to offer the graph as a tool to a language model, or over HTTP, you can get one JSON schema of all its inputs:

```python
print(graph.schemas.inputs_schema())
# {'type': 'object', 'properties': {'csv': {'type': 'string'}}, 'required': ['csv'], 'additionalProperties': False}
```

`graph.schemas.outputs_schema()` is the same for what a complete run gives.

??? note "Outputs that may be missing"
    Sometimes a complete run has no value for an output, because a node on the way to it was left out or skipped. `graph.outputs` tells you that before you run anything:

    * An output that may be `None` says so in its `json_schema` and its `default`.
    * An output that may be skipped has `required` set to `False`.
    * An output that joins every [branch](glossary.md#branch) of a node is `required`. But if a call gives none of its branches a value, the output is skipped all the same.

!!! tip
    Do your graphs hold references to your own things, such as documents? `graph.values_of(Document)` finds each `Document` set in a graph, as a constant or as the default of an input, and the place it's set. So you can tell a person early that they may not read one. The check that really guards it belongs in [the node that opens the document](OVERVIEW.md#who-may-read-what).

## When something is wrong

People save graphs before they are finished. That's fine, a half-finished graph still compiles.

Each mistake becomes a [problem](glossary.md#problem) with a place, so an editor can show it right on the node:

```python
unfinished = Graph.compile("""{
  "inputs": {"csv": {}},
  "nodes": {
    "read": {"node": "read", "inputs": {"csv": {"graph_input": "csv"}}},
    "approve": {"node": "approve", "inputs": {"name": {"sources": [{"node": "read", "output": "result", "field": "name"}]}}},
    "mail": {"node": "send-mail"}
  }
}""", registry)

print(unfinished.is_runnable)  # False
for problem in unfinished.problems:
    print(problem.loc, problem.type)
# ('nodes', 'mail') unknown_node
# ('nodes', 'approve', 'inputs', 'amount') input_has_no_value
```

There is no node called `send-mail` in the registry, and nothing gives `approve` an `amount`.

!!! info
    `Graph.compile` raises an `InvalidCallError` only when the JSON isn't a graph at all, for example because a key is misspelled.

### Run the part that is ready

The nodes without problems can already run. Name how far to go with `up_to`:

```python
print(list(unfinished.inputs_up_to(["read"])))  # ['csv']

partly = unfinished.run_sync({"csv": csv}, up_to=["read"])
print(partly.results["read"]["result"])
# [{'name': 'Ida', 'amount': 100}, {'name': 'Bo', 'amount': 5000}]
```

`inputs_up_to` tells you which inputs to ask for first. Here `read` ran, and nothing else did. The rest can run once its problems are fixed.

### Say it in your own words

Each problem has a `msg` too. It says in English what is wrong and how to fix it, for the person who builds the graph.

The people who use your app may need other words, or another language. You can give your own sentence for each type of problem, and conductor's are used for the rest:

```python
from conductor import PROBLEMS

danish = PROBLEMS.reword({"input_has_no_value": "Feltet '{input}' er tomt."})
for problem in unfinished.problems:
    print(danish.words(problem))
# The registry has no node 'send-mail'. Add it to the registry, or use one that registry.describe() lists.
# Feltet 'amount' er tomt.

# with your own title for the input
print(danish.words(unfinished.problems[1], name="Beløb"))  # Feltet 'Beløb' er tomt.
```

See [In your own words](OVERVIEW.md#in-your-own-words) for a server with two languages.

## Save it, and answer later

Back to Bo's invoice, which is still waiting.

The person who has to approve it may be on holiday. You don't want to keep a process running for that. So save the run, which is one JSON text:

```python
from conductor import Run

saved_run = run.to_json()
```

Keep it next to the graph, wherever you keep your data.

Days later, in another process, compile the same graph, load the run and answer:

```python
run = Run.from_json(saved_run, Graph.compile(saved_graph, registry))
run = run.answer(run.waiting[0], True).resume_sync()

print(run.status)   # complete
print(run.outputs)  # {'summary': '2 of 2 approved'}
```

`answer` gives the answer, and `resume_sync` goes on from where the run stopped. Ida's invoice isn't approved again, and nobody is asked about Bo twice.

!!! warning
    A run never changes. `answer` and `resume_sync` each give you a new run, so keep it, as `run = ...` does here. If you only write `run.answer(...)`, then `run` is still waiting.

The answer is checked before anything runs. If you answer `"yes"` where a `bool` is needed, you get an `InvalidCallError`, and the run is as it was.

And `run.outputs` is there only when the run is complete. Read it before that, or after a node failed, and you get a `RunError` that says why.

??? note "Catching these two errors"
    `InvalidCallError` is for something the caller gave, and it's also a Pydantic `ValidationError`. `RunError` isn't one, because nobody gave anything wrong.

### If the person says no

There are two ways to say no:

* **No to this invoice.** Answer `False`. The run goes on, and the summary says `1 of 2 approved`.
* **No to the whole thing.** Call `run = run.decline(run.waiting[0], reason="...")`. The run ends there, and its status is `declined`. What ran before is still in `run.results`, such as Ida's approval.

A declined run can't go on. To ask again, start a new run from it with `run.again_sync()`.

There is more you can ask for, such as a choice, a form or a file. See [Ask a person](nodes-asking.md).

## Run it again with a change

It turns out Bo's invoice was for 5500, not 5000. Correct the CSV, and run it again:

```python
edited = csv.replace("Bo,5000", "Bo,5500")
run = run.again_sync({"csv": edited})

for waiting in run.waiting:
    print(waiting.prompt)
# Approve Bo, 5500 kr.?
```

Only Bo's invoice is asked about. Ida's didn't change, so her result is used again.

That's the rule: a call that gets the same arguments as last time isn't made again. So when a new invoice comes in, only the new one is asked about:

```python
run = run.answer(run.waiting[0], True).again_sync({"csv": edited + "Eva,7000\n"})

for waiting in run.waiting:
    print(waiting.prompt)
# Approve Eva, 7000 kr.?
```

This saves the most when a call is slow or costs money, such as one to a language model.

!!! tip
    If you change the code of a node, its calls are made again. That includes what it uses from your own package, such as a helper or a prompt template.

    Conductor can't see other changes, such as a new version of a library or of a file the node opens. Then you tell it which node to call again: `run.again_sync(forget=["approve"])`. Read more with `python -m conductor.about running-again`.

## Use it in a web app

Add the package with the FastAPI parts, and a server to run it:

```bash
uv add "syv-conductor-providers[fastapi]" uvicorn
```

Then add a route to `main.py`. It's a normal FastAPI route, and it runs your graph:

```python
from typing import Annotated

from conductor_providers.fastapi import RefusalRoute
from fastapi import APIRouter, Body, FastAPI

routes = APIRouter(route_class=RefusalRoute)


@routes.post("/approvals")
async def start_approvals(inputs: Annotated[dict[str, object], Body(embed=True)]) -> list[str]:
    run = await graph.run(inputs)  # keep run.to_json(), to go on once someone answers
    return [waiting.prompt for waiting in run.waiting]


app = FastAPI()
app.include_router(routes)
```

This route only starts a run and tells you what it asks. It doesn't keep the run, so nobody can answer yet.

Start it, and open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) to try the route:

```bash
uv run uvicorn main:app --reload
```

What is `RefusalRoute` for? A caller may send something wrong, such as a number where the graph takes a text: `{"inputs": {"csv": 5}}`. With a plain FastAPI route, that would be a 500. With `RefusalRoute` it's a 422 that says what is wrong, and where:

```json
{"detail": [{
  "type": "invalid_input",
  "loc": ["body", "inputs", "csv"],
  "msg": "The value given for 'csv' isn't valid: Input should be a valid string. Give a value of the input's type.",
  "ctx": {"graph_input": "csv", "reason": "Input should be a valid string", "errors": [{"type": "string_type", "loc": [], "msg": "Input should be a valid string"}]}
}]}
```

### Which way to serve it?

| You want | Use |
|---|---|
| A graph that is done within one request | `await graph.run(...)` in a route, as here |
| Runs that wait for people, or take long, for graphs that you choose | a `Worker`, called from your own routes, as in [Approve invoices over HTTP](example-invoices.md) |
| The same, for graphs that your users make | a `Worker` with the routes that come with it, as in [Serving runs over HTTP](serving-runs.md) |

## Recap

* A node is a Python function with type hints. Add it with `@registry.node(...)`, and test it by calling it.
* `Graph.compile(...)` checks a graph, whether you made it with `make_graph(...)` or an editor saved it as JSON. What is wrong is in `graph.problems`.
* `graph.run_sync(...)`, or `await graph.run(...)`, gives you a run.
* Return a `Series`, and the next node runs once for each item. Take a `Series`, and you get them all.
* `raise Ask(...)` asks a person, and the run waits.
* `run.to_json()` saves a run, and `Run.from_json(...)` loads it. Then `answer`, `resume_sync` and `again_sync` go on with it, and each gives you a new run.

## Where to go next

* Three whole examples: [approve invoices over HTTP](example-invoices.md), [a table from a pile of documents](example-documents.md), and [a support agent that asks before it refunds](example-support-agent.md).
* [Writing nodes for others](writing-nodes.md): types, controls, branches, questions, errors, versions, and one test for a whole registry.
* [How it works](OVERVIEW.md): how loops, branches and pauses run, on one page.
* [A graph inside a graph](subgraphs.md): use a whole graph as one node of another.
* [Serving runs over HTTP](serving-runs.md): routes for FastAPI. Then [Many workers](many-workers.md), on what a deploy or a stopped server does to your runs, and [Runs in your own database](runs-in-your-database.md), on keeping them in a table of yours.
* [A model in your graph](model-in-a-graph.md): ask a language model in a node, and let it ask a person.
* [Nodes as an agent's tools](agents.md): give your nodes to a Pydantic AI agent, and let a question from a node pause it.
* [Illustrated pages](explainers.md): each part of conductor, with diagrams and examples you can step through.
* [Glossary](glossary.md): the words on these pages, in short.

Two more things are good to know about:

* [`syv-conductor-nodes`](https://github.com/syv-ai/conductor/tree/main/packages/conductor-nodes) has ready-made nodes for text, numbers, JSON, patterns, tables and branches.
* `python -m conductor.about` prints the full reference for the version you have, without a network. `python -m conductor.about problems` lists every kind of problem, with an example and the fix.
