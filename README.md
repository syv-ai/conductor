<p align="center">
  <img src="https://raw.githubusercontent.com/syv-ai/conductor/main/docs/assets/logo-white-background.png" alt="Conductor logo" width="140">
</p>

<h1 align="center">Conductor</h1>

<p align="center">
  Run graphs of typed Python functions.
</p>

You write Python functions. Someone else wires them together in an editor, and the graph they draw reaches you as JSON. Conductor checks that graph, tells you what's wrong with it, and runs it.

The key points:

- **A node is a function.** Its type hints say what goes in and what comes out. You test it by calling it.
- **Loops come from the types.** When a node returns a `Series`, the next node runs once for each item.
- **A node can ask a person.** The run waits for the answer, for days if it has to.
- **A run is JSON.** Save it anywhere, and go on in another process. Work that is done isn't done again.
- **A mistake has a place.** An editor can show it right on the node, with how to fix it.
- **Your app stays yours.** Conductor has no web framework, database or login in it. It needs only Pydantic, Polars, `annotated-types` and `typing-extensions`.

## Install it

```bash
uv add syv-conductor
```

Conductor needs Python 3.12 or later.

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

Here is what happened:

- `make_graph` put the three nodes in a chain, and `Graph.compile` checked it. An editor can write the same graph as JSON.
- The graph asks for `text`, because no node gives `lines` a value. It doesn't ask for `mark`, which has a default.
- `lines` returned three texts as a `Series`. `shout` takes one text, so it ran three times.
- `join` takes a `Series`, so it ran once, with all three results.

You never wrote a loop.

## Ask a person

Now let a graph approve invoices. It approves the small ones itself, and asks a person about the large ones:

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


edges = [
    ("read.result.name", "approve.name"),
    ("read.result.amount", "approve.amount"),
    ("approve.result", "summary.approved"),
]
graph = Graph.compile(make_graph(read, approve, summary, edges=edges), registry)
run = graph.run_sync({"csv": "name,amount\nIda,100\nBo,5000\n"})

print(run.status)             # waiting
print(run.waiting[0].prompt)  # Approve Bo, 5000 kr.?
saved = run.to_json()
```

Ida's invoice was approved right away. Bo's waits for a person, so you save the run.

Days later, in another process, load it and answer:

```python
run = Run.from_json(saved, graph)
run = run.answer(run.waiting[0], True).resume_sync()  # keep the run it returns

print(run.status)   # complete
print(run.outputs)  # {'result': '2 of 2 approved'}
```

Only what was left to do ran. Ida's invoice wasn't approved a second time.

[Getting started](https://syv-ai.github.io/conductor/getting-started/) builds both of these one step at a time. It goes on with the graph as JSON, what you see when something is wrong, running again with a change, and a web app.

## Work with a coding agent

The package brings skills that teach your coding agent to write nodes and graphs, at the version you installed:

```bash
uvx library-skills --all --yes
```

This links the skills of every package you have installed, without asking. Leave out `--all --yes` to choose. Add `--claude` for Claude Code. See [Work with an agent](https://syv-ai.github.io/conductor/work-with-an-agent/) for a prompt to start from.

## Learn more

- [Getting started](https://syv-ai.github.io/conductor/getting-started/): start here.
- Three whole examples: [approve invoices over HTTP](https://syv-ai.github.io/conductor/example-invoices/), [a table from a pile of documents](https://syv-ai.github.io/conductor/example-documents/), and [a support agent that asks before it refunds](https://syv-ai.github.io/conductor/example-support-agent/).
- [Writing nodes for others](https://syv-ai.github.io/conductor/writing-nodes/): types, controls, branches, questions, errors and tests.
- [How it works](https://syv-ai.github.io/conductor/OVERVIEW/): how loops, branches and pauses run, on one page.
- [A graph inside a graph](https://syv-ai.github.io/conductor/subgraphs/): use a whole graph as one node of another.
- [A model in your graph](https://syv-ai.github.io/conductor/model-in-a-graph/): ask a language model in a node, and let it ask a person.
- [Illustrated pages](https://syv-ai.github.io/conductor/explainers/): each part of conductor, with diagrams and examples you can step through.
- [Glossary](https://syv-ai.github.io/conductor/glossary/): the words in the docs, in short.

`python -m conductor.about` prints the full reference for the version you have. `python -m conductor.about problems` lists every kind of problem, with an example and the fix.

Three more packages are released together with this one:

- [`syv-conductor-nodes`](https://github.com/syv-ai/conductor/tree/main/packages/conductor-nodes): ready-made nodes for text, numbers, JSON, patterns, tables and branches.
- `syv-conductor-providers`: [runs over HTTP](https://syv-ai.github.io/conductor/serving-runs/) with FastAPI, kept in a database and run by [many workers](https://syv-ai.github.io/conductor/many-workers/). The database can be [your own](https://syv-ai.github.io/conductor/runs-in-your-database/).
- `syv-conductor-ai`: [your nodes and graphs as the tools](https://syv-ai.github.io/conductor/agents/) of a [Pydantic AI](https://pydantic.dev/docs/ai/) agent.

## Versions

The public API is what `conductor`, `conductor.widgets`, `conductor.events`, `conductor.testing` and `conductor.about` list in `__all__`. It follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html), and [`CHANGELOG.md`](https://github.com/syv-ai/conductor/blob/main/CHANGELOG.md) says what changed in each release.

Coming from an older major version? There is a guide for each step: [to 5.0](https://syv-ai.github.io/conductor/upgrading-to-5.0/), [to 4.0](https://syv-ai.github.io/conductor/upgrading-to-4.0/) and [to 3.0](https://syv-ai.github.io/conductor/upgrading-to-3.0/).

Licensed under Apache-2.0.
