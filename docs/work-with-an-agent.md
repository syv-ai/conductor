# Work with an agent

Your coding agent may remember an older conductor, or none at all. So the package brings what it needs to know, for the version you have installed: two skills, a reference, and errors that say how to fix what is wrong.

## Set it up

In your project:

```bash
uv add syv-conductor
uvx library-skills --all --yes
```

[`library-skills`](https://library-skills.io) finds the [skills](glossary.md#skill) inside your installed packages and links them into `.agents/skills/`, where your agent can find them.

Do you use Claude Code? Add `--claude`, and they are linked into `.claude/skills/` too.

`--all` takes the skills of every package that has some, and `--yes` takes them without asking you. Leave both out, and it asks you first. It's enough that your project lists one of conductor's packages. If you only want conductor's, name them:

```bash
uvx library-skills --yes --skill conductor-add-node --skill conductor-create-graph
```

You get these two:

| Skill | Your agent uses it to |
|---|---|
| `conductor-add-node` | turn a function into a node: its types, controls, outputs, retries, versions and questions to a person |
| `conductor-create-graph` | wire nodes into a graph, run it, read its problems and answer its questions |

!!! tip
    The skills are links into the installed package. So when you upgrade conductor, they follow along. `uvx library-skills --check` tells you if something is out of step.

## Say what you want

Tell the agent what goes in, what comes out, and where a person decides. It works out the [nodes](glossary.md#node).

Here is a prompt you can start from:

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

Take your time with step 1, because the signatures are the design. Once they are right, each node is a small function with a test of its own, and you can review one at a time.

Want to see what you should get? [Getting started](getting-started.md#nodes-that-ask-a-person) builds the same example by hand.

## How the agent knows it is right

You don't want to be the one who finds each mistake. Conductor checks the code in three places, and each time it says what is wrong and how to fix it. So your agent can mend it and go on.

**When the module is imported.** If conductor can't use a node, you get a `NodeDeclarationError` at once.

**When the graph is compiled.** Each mistake is a [problem](glossary.md#problem) with a place, and none of your nodes have run yet. Here the graph asks for a node called `shuot`:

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

**When your tests run.** You give `check_registry` an example or two of each node, and it runs them. It also finds what you wouldn't see by calling the node yourself, such as a node that changes the value it was given:

```python
from conductor.testing import check_registry

found = check_registry(registry, examples={"count": [{"text": "a b"}], "shout": [{"line": "a"}]})
print(found)  # []
```

The list is empty, so nothing is wrong. 🎉

## Where the agent looks things up

| It needs | It reads |
|---|---|
| the rules of the installed version | `python -m conductor.about` |
| one part, such as how a run is saved | `python -m conductor.about saving-a-run`, and `sections` lists them all |
| what a problem means, with an example | `python -m conductor.about unknown_node` |
| this site, without the package | [`llms.txt`](https://syv-ai.github.io/conductor/llms.txt), and any page as Markdown: [`agents.md`](https://syv-ai.github.io/conductor/agents.md) for `agents/` |

The first three work without a network, and always match the version in your project.

## Agents that use your nodes

This page is about an agent that writes your code.

You can also have an agent inside your app that calls your nodes as its tools. For that, see [Nodes as an agent's tools](agents.md).
