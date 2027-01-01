<p align="center">
  <img src="https://raw.githubusercontent.com/syv-ai/conductor/main/docs/assets/logo-white-background.png" alt="Conductor logo" width="140">
</p>

<h1 align="center">Conductor</h1>

<p align="center">
  Run graphs of typed Python functions.
</p>

You write Python functions. Someone else wires them together in an editor, and the graph they draw reaches you as JSON. Conductor checks that graph, tells you what's wrong with it, and runs it.

A few things come for free. When a node returns a list, the nodes after it run once per item. A node can stop and ask a person for an answer. And a run is plain JSON, so it can wait for days and pick up again in another process.

Conductor needs only pydantic, polars and typing-extensions. It has no web framework, database or login in it: those are yours.

```bash
uv add syv-conductor
```

If you work with a coding agent, `uvx library-skills` offers to link conductor's two skills into your project, at the version you installed (add `--claude` for Claude Code, and `--all --yes` to link every skill it finds without being asked). It is enough that the project lists one of conductor's packages. `conductor-add-node` teaches the agent to write a node, and `conductor-create-graph` to build, run and debug a graph.

## A first graph

Here are three functions, a graph made of them, and a run:

```python
from conductor import Graph, NodeRegistry, Run, Series, make_graph

registry = NodeRegistry()


@registry.node("lines")
def lines(text: str) -> Series[str]:
    """The lines of a text."""
    return text.splitlines()


@registry.node("shout")
def shout(line: str, mark: str = "!") -> str:
    """Puts a line in capitals and adds a mark."""
    return line.upper() + mark


@registry.node("join")
def join(texts: Series[str]) -> str:
    """Joins every text it is given."""
    return "+".join(texts)


graph = Graph.compile(make_graph(lines, shout, join), registry)
run = graph.run_sync({"text": "a\nb\nc"})
print(run.results["shout"]["result"])  # ['A!', 'B!', 'C!']
print(run.outputs)                     # {'result': 'A!+B!+C!'}
```

A node is a function, and its type hints are its interface. The registry is the set of nodes your graphs may use.

`make_graph` wires the nodes into a chain, each one feeding the next. The graph takes `text`, because nothing else gives `lines` a value. It returns `result`, the output of the last node.

`mark` has a default, so the graph doesn't ask for it. To let the caller give it, name it as an input of the graph:

```python
flexible = Graph.compile(make_graph(lines, shout, join, inputs={"mark": "shout.mark"}), registry)
print(flexible.run_sync({"text": "a\nb"}).outputs)               # {'result': 'A!+B!'}
print(flexible.run_sync({"text": "a\nb", "mark": "?"}).outputs)  # {'result': 'A?+B?'}
```

## One or many

The types decide how often a node runs. `line: str` takes one value. `Series[str]` is many, and inside your function it's a plain list.

- `lines` returns three texts as a `Series`. `shout` takes one text, so conductor calls it three times, once per line and one line at a time. That's a loop. A node can also be [called for several items at once](https://github.com/syv-ai/conductor/blob/main/docs/writing-nodes.md#several-calls-at-once).
- `join` takes a `Series[str]`, so it's called once with all three results, in order. That ends the loop. An item that is `None` is left out, so `len(texts)` counts the items with a value; write `Series[str | None]` to keep every item's place.
- A value from outside the loop is the same on every call. Here that's `mark`, which keeps its default `"!"`.

That's all there is to looping. A plain `list` or a table is one value until a node returns it as a `Series`. The [Split node](https://github.com/syv-ai/conductor/tree/main/packages/conductor-nodes) does that for you.

A node inside a loop gets one item per call, so a `Series` input there can't collect that loop. To compare each item with all of them, collect the items first in a node outside the loop, such as `series-collect` from the same package, and wire its result in.

## Nodes that ask a person

Now a longer example: approving invoices. These nodes go in a registry of their own:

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

`read` returns a `Series` of invoices, so `approve` runs once per invoice. A small invoice is approved straight away. For a large one, `raise Ask(...)` stops and asks a person. `asks=True` says up front that the node may do that, and the return type, `bool`, says the answer is a yes or no.

You can still call a node like a plain function. That's its unit test.

## The graph as JSON

This is what an editor saves for the invoice graph:

```python
record = """{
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

graph = Graph.compile(record, registry)
print(list(graph.inputs))  # ['csv']
print({name: output.type for name, output in graph.outputs.items()})  # {'summary': 'str'}
print(graph.describe().nodes["approve"].per_item_of)  # read.result
```

`graph.outputs` describes what a complete run gives: an output that may be `None`, because a node on the way to it may be left out, says so in its `json_schema` and its `default`. An output that may be skipped isn't `required`. One that joins every branch of a node is, though a call that gives none of them a value skips it.

To offer the graph as a model's tool, or over HTTP, `graph.schemas.inputs_schema()` gives one JSON schema of all its inputs, and `graph.schemas.outputs_schema()` one of what a complete run gives:

```python
print(graph.schemas.inputs_schema())
# {'type': 'object', 'properties': {'csv': {'type': 'string'}}, 'required': ['csv'], 'additionalProperties': False}
```

Each node has an id of its own in the graph, and `node` says which of your functions it uses. They're often the same, but a graph that uses `approve` twice needs two ids.

Each input gets one of three things:

- a `constant`, the same on every call;
- a `graph_input`, a value the caller gives when they start a run, under a name the record declares in `inputs`;
- `sources`, the edges into it. `{"node": "read", "output": "result", "field": "name"}` is the `name` of each invoice `read` returns.

`inputs` declares what the graph takes, each with a `default` if it has one, as `{"csv": {"default": "..."}}`, and `outputs` names what the graph returns. A graph's inputs and outputs work like a function's parameters and return value: here it takes `csv` and returns `summary`.

To find your own values in a stored graph, such as references to your documents, `graph.values_of(Document)` yields each `Document` the graph sets, in its constants and its inputs' defaults, with the place it is set. That can tell a person early that they may not read one. The check that guards is in [the node that opens the document](https://github.com/syv-ai/conductor/blob/main/docs/OVERVIEW.md#who-may-read-what).

## When something is wrong

A half-finished graph still compiles. Each mistake becomes a problem tied to a place, so an editor can mark it on the node:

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

The nodes that are ready can still run: `unfinished.run_sync({"csv": "..."}, up_to=["read"])` calls `read` alone. The rest runs once its problems are fixed. `unfinished.inputs_up_to(["read"])` gives the inputs to ask for first, as `graph.inputs` does for the whole graph.

Each problem also has a `msg`, which says what is wrong and how to fix it, in English, for whoever builds the graph. For the people who use your app, or in another language, give your own sentences by the problem's type. Conductor's stand for the rest:

```python
from conductor import PROBLEMS

danish = PROBLEMS.with_sentences({"input_has_no_value": "Feltet '{input}' er tomt."})
for problem in unfinished.problems:
    print(danish.words(problem))
# The registry has no node 'send-mail'. Add it to the registry, or use one that registry.describe() lists.
# Feltet 'amount' er tomt.

# with your own title for the input
print(danish.words(unfinished.problems[1], name="Beløb"))  # Feltet 'Beløb' er tomt.
```

[How it works](https://github.com/syv-ai/conductor/blob/main/docs/OVERVIEW.md#in-your-own-words) shows a server with two languages.

Compiling only raises `InvalidCallError` when the JSON isn't a graph record at all, such as a misspelled key.

## Run it

```python
csv = "name,amount\nIda,100\nBo,5000\n"
run = graph.run_sync({"csv": csv})

print(run.status)  # waiting
for waiting in run.waiting:
    print(waiting.prompt)
# Approve Bo, 5000 kr.?
```

The node approved Ida's invoice by itself. Bo's waits for a person, and so does `summary`, since it needs every answer. Each entry in `run.waiting` names the `node` that asked and has `questions`, one per output, each with a JSON schema you can draw a form from.

## Save it, and answer later

A run is one JSON text. Keep it next to the graph record, wherever you keep your data:

```python
saved = run.to_json()
```

Days later, in another process, compile the same record, load the run and answer:

```python
run = Run.from_json(saved, Graph.compile(record, registry))
run = run.with_answers(run.waiting[0], True).resume_sync()  # keep the run it returns

print(run.status)   # complete
print(run.outputs)  # {'summary': '2 of 2 approved'}
```

A run never changes in place. `with_answers` and `resume_sync` each return a new run, so keep what they return, as `run = ...` does here. A bare `run.with_answers(...)` leaves `run` waiting.

The answer is checked before anything runs. A wrong one raises `InvalidCallError`, and the run stays as it was. `resume_sync()` carries on from where the run stopped, and no node is called twice for the same invoice.

`run.outputs` is there once the run is complete. Before that, or when a node failed, reading it raises `RunError`, which says why. That one is no `ValidationError`, as `InvalidCallError` is: nothing the caller gave was wrong.

To stop without an answer, `run.with_decline(waiting, reason=...)` ends the run for good: it is `declined`, nothing more is called, and what ran stays in its results, such as Ida's approval. To ask again, start a new run with `run.again_sync()`. To turn one invoice down and let the run go on, answer it `False` (`python -m conductor.about asking-a-person`).

## Run it again with a change

Bo's invoice was for 5500, not 5000. Run again with the corrected CSV:

```python
edited = csv.replace("Bo,5000", "Bo,5500")
run = run.again_sync({"csv": edited})

for waiting in run.waiting:
    print(waiting.prompt)
# Approve Bo, 5500 kr.?
```

A call that gets the same arguments as last time isn't made again. Ida's invoice didn't change, so her result is reused, and only Bo is asked again. Adding an invoice works the same way: only the new one is asked. The code that counts is the node's own function and the definitions of your package it uses, such as a prompt template or a helper, read from their source: reword the prompt and the node is called again. Something else it depends on, such as a library or a file it opens, isn't part of it, so after changing one, call the node again with `run.again_sync(forget=["approve"])` (`python -m conductor.about running-again`).

```python
run = run.with_answers(run.waiting[0], True).again_sync({"csv": edited + "Eva,7000\n"})

for waiting in run.waiting:
    print(waiting.prompt)
# Approve Eva, 7000 kr.?
```

## In a web app

A caller may send a wrong input. `RefusalRoute` makes that a 422 which says what is wrong and where, where FastAPI's own route would give a 500. It comes with `uv add "syv-conductor-providers[fastapi]"`:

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

A number where the graph takes a text, `{"inputs": {"csv": 5}}`, is answered like this:

```json
{"detail": [{
  "type": "invalid_input",
  "loc": ["body", "inputs", "csv"],
  "msg": "The value given for 'csv' isn't valid: Input should be a valid string. Give a value of the input's type.",
  "ctx": {"graph_input": "csv", "reason": "Input should be a valid string", "errors": [{"type": "string_type", "loc": [], "msg": "Input should be a valid string"}]}
}]}
```

The same package has routes that keep runs in a database, and start, follow and answer them: [Serving runs over HTTP](https://github.com/syv-ai/conductor/blob/main/docs/serving-runs.md).

## Where to go next

- [Writing nodes for others](https://github.com/syv-ai/conductor/blob/main/docs/writing-nodes.md): types, controls, branches, questions, errors, versions, and one test for a whole registry.
- [How it works](https://github.com/syv-ai/conductor/blob/main/docs/OVERVIEW.md): how loops, branches and pauses run, on one page.
- [A graph inside a graph](https://github.com/syv-ai/conductor/blob/main/docs/subgraphs.md): using a whole graph as one node of another.
- [Serving runs over HTTP](https://github.com/syv-ai/conductor/blob/main/docs/serving-runs.md): a FastAPI router from `syv-conductor-providers`. [Many workers](https://github.com/syv-ai/conductor/blob/main/docs/many-workers.md) says what a kill, a deploy and a graph change do to the runs, and [Runs in your own database](https://github.com/syv-ai/conductor/blob/main/docs/runs-in-your-database.md) how to write a store.
- [Nodes as an agent's tools](https://github.com/syv-ai/conductor/blob/main/docs/agents.md): `syv-conductor-pydantic-ai` gives your nodes to a [Pydantic AI](https://pydantic.dev/docs/ai/) agent, and a question a node asks pauses the agent.
- [`syv-conductor-nodes`](https://github.com/syv-ai/conductor/tree/main/packages/conductor-nodes): ready-made nodes for text, numbers, JSON, patterns, tables and branches.
- [Illustrated pages](https://github.com/syv-ai/conductor/blob/main/docs/explainers.md): how each part of the engine works, with diagrams and examples you can step through.
- `python -m conductor.about`: the full reference, shipped in the package. `python -m conductor.about problems` lists every kind of problem, with an example and the fix.
- [Upgrading from 4.x to 5.0](https://github.com/syv-ai/conductor/blob/main/docs/upgrading-to-5.0.md): what to change in stored graphs and in code, with a function that rewrites a record.
- [Upgrading from 3.0 to 4.0](https://github.com/syv-ai/conductor/blob/main/docs/upgrading-to-4.0.md): what to change and check in a host that runs 3.0.
- [Upgrading from 2.x to 3.0](https://github.com/syv-ai/conductor/blob/main/docs/upgrading-to-3.0.md): what to finish, change and check in a host that runs 2.12.
- [`CHANGELOG.md`](https://github.com/syv-ai/conductor/blob/main/CHANGELOG.md): what changed between releases.

The public API is what `conductor`, `conductor.widgets`, `conductor.events`, `conductor.testing` and `conductor.about` list in `__all__`. It follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Licensed under Apache-2.0.
