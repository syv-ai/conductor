# Work with an agent

A coding agent writes good conductor code when it reads the rules of the version you have installed, and not what it remembers. So the package brings them along: two skills, a reference, and errors that say how to fix what is wrong.

## Set it up

In your project:

```bash
uv add syv-conductor
uvx library-skills --all --yes
```

[`library-skills`](https://library-skills.io) finds the skills inside your installed packages and links them into `.agents/skills/`. Add `--claude` to link them into `.claude/skills/` too, for Claude Code. `--all` links those of every package that has some. To take conductor's alone, name them:

```bash
uvx library-skills --yes --skill conductor-add-node --skill conductor-create-graph
```

| Skill | Your agent uses it to |
|---|---|
| `conductor-add-node` | turn a function into a node: its types, controls, outputs, retries, versions and questions to a person |
| `conductor-create-graph` | wire nodes into a graph, run it, read its problems and answer its questions |

They are links into the installed package. So when you upgrade conductor, the skills follow. `uvx library-skills --check` says if they have come apart.

## Say what you want

Describe what goes in, what comes out, and where a person decides. The agent works out the nodes. This is a prompt to start from:

```text
Use conductor for this, with the conductor-add-node and conductor-create-graph skills.
Look up any rule you aren't sure of with `python -m conductor.about`.

In: a CSV of invoices, with a name and an amount on each line.
Out: how many were approved.
A person decides on every invoice of 1000 or more.

1. Show me the nodes as function signatures, with one line on each, and wait for my yes.
2. Write them, with a test that calls check_registry on an example of each.
3. Compile the graph and mend every problem in graph.problems.
4. Run it on an example, and show me the output and any question it asks.
```

The signatures are the design. Once they are right, each node is a small function with a test of its own, and you can review one at a time. [Getting started](getting-started.md#nodes-that-ask-a-person) builds this same example by hand.

## How the agent knows it is right

Three checks say what is wrong and how to fix it, so the agent can go on without asking you.

**The declaration,** when the module is imported. A node conductor can't use is a `NodeDeclarationError` at once.

**The graph,** when it is compiled. A mistake is a problem at a place, and nothing has run:

```python
from conductor import Graph, NodeRegistry, make_graph

registry = NodeRegistry()


@registry.node("count")
def count(text: str) -> int:
    """Counts the words of a text."""
    return len(text.split())


@registry.node("shout")
def shout(line: str) -> str:
    """Puts a line in capitals."""
    return line.upper()


record = make_graph(count).model_dump(mode="json")
record["nodes"]["shout"] = {"node": "shuot"}
for problem in Graph.compile(record, registry).problems:
    print(problem.type, problem.loc)  # unknown_node ('nodes', 'shout')
    print(problem.msg)  # The registry has no node 'shuot'. Add it to the registry, or use one that registry.describe() lists.
```

**The registry,** in your tests. `check_registry` runs each example you give, and finds what a call can't show, such as a node that changes the value it was given:

```python
from conductor.testing import check_registry

examples = {"count": [{"text": "a b"}], "shout": [{"line": "a"}]}
print(check_registry(registry, examples=examples))  # []
```

## Where the agent looks things up

| It needs | It reads |
|---|---|
| the rules of the installed version | `python -m conductor.about` |
| one part, such as how a run is saved | `python -m conductor.about saving-a-run`, and `sections` lists them all |
| what a problem means, with an example | `python -m conductor.about unknown_node` |
| this site, without the package | [`llms.txt`](https://syv-ai.github.io/conductor/llms.txt), and any page as Markdown: [`agents.md`](https://syv-ai.github.io/conductor/agents.md) for `agents/` |

The first three need no network, and always fit the version in the project.

## Agents that use your nodes

This page is about an agent that writes your code. To let an agent in your app call your nodes as its tools, see [Nodes as an agent's tools](agents.md).
