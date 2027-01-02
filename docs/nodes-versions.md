# New versions, and tests

People have saved graphs with your [node](glossary.md#node) in them. Now you want to rename an input.

If you change the node, you break their graphs. So make a new version instead.

## A second version

Keep the old function, and write a new one that replaces it:

```python
from conductor import Graph, NodeRegistry, Upgrade, make_graph, node

registry = NodeRegistry()


@node("greet")
def greet_v1(name: str) -> str:
    """Greets a person by name."""
    return f"Hello {name}"


@registry.node("greet", replaces=greet_v1, upgrade=Upgrade(renamed_inputs={"name": "person"}))
def greet(person: str, greeting: str = "Hello") -> str:
    """Greets a person by name."""
    return f"{greeting} {person}"
```

- `replaces=greet_v1` makes this version 2 of the same node.
- `upgrade=` says how a saved graph moves to it. Here, `name` is now called `person`.
- Only the new one goes on the registry. The old one is a plain `@node`.

A saved graph says which version it uses. So it keeps working as before:

```python
saved = make_graph(greet_v1, constants={"greet.name": "Ida"})
print(Graph.compile(saved, registry).run_sync().outputs)  # {'result': 'Hello Ida'}
```

That ran version 1. Conductor never upgrades a graph by itself. The host does it, and shows the result to the person who made the graph:

```python
moved = registry.upgrade(saved)
print(moved.model_dump(mode="json")["nodes"]["greet"])  # {'node': 'greet', 'version': 2, 'inputs': {'person': {'constant': 'Ida'}}}
```

You can upgrade:

- every node, to its newest version: `registry.upgrade(saved)`
- one node, by its id in the graph: `registry.upgrade(saved, "greet")`
- one node, to a certain version: `registry.upgrade(saved, "greet", to=2)`

!!! note
    If the graph has a node that your registry doesn't have, the upgrade is refused, with a problem for each such node.

### Remove an input or an output

Name what is gone: `Upgrade(dropped_inputs=("mood",))`, or `dropped_outputs=(...)`. Upgrading then removes what the input got. For an output, it removes the edges out of it, and every output of the graph that came from it. So look at what the graph returns afterwards.

If something is gone and you don't name it, conductor refuses the new version right where you declare it, with [`upgrade_missing`](problems.md#upgrade_missing). So you can't lose one by accident.

### Say that a version is going away

Write what to use instead, on the old version: `@node("greet", deprecated="Use version 2")`. An editor can show it to people whose graphs still use it. It's in `graph.describe().nodes["greet"].deprecated`.

### Read an older version

`registry["greet"]` is the newest version. `registry["greet"].versions[1]` is version 1, with its own title, `extra` and all.

The rules are in `python -m conductor.about versions-and-policies`.

## When do you need a new version?

- **You change the inputs or the outputs.** Yes, as above.
- **You fix the code.** No. Conductor sees that the code changed, and a later run calls the node again instead of [reusing](glossary.md#reuse) old results. That goes for the helpers and the prompt templates in your own package too.
- **You change something outside the code,** such as a library or a data file. Conductor can't see that. To call the node again in one run, name it: `run.again_sync(forget=["greet"])`. To do it everywhere, make a new version. Then it's called again in each graph you move to it with `registry.upgrade`.

What exactly it looks at is in `python -m conductor.about running-again`.

## Test the whole registry

Calling a node tests what it does. But some mistakes don't show in a call.

Look at this one:

```python
from conductor.testing import check_registry

drafts = NodeRegistry()


@drafts.node("add-total")
def add_total(amounts: list[int]) -> list[int]:
    """Adds the total at the end of some amounts."""
    amounts.append(sum(amounts))
    return amounts


print(add_total([1, 2]))  # [1, 2, 3]

problems = check_registry(drafts, examples={"add-total": [{"amounts": [1, 2]}]})
print([problem.type for problem in problems])  # ['changed_its_inputs']
```

The answer is right. But `add_total` changed the list it was given, and other nodes may read that same list. ([`changed_its_inputs`](problems.md#changed_its_inputs)) It should make a new one: `[*amounts, sum(amounts)]`.

A run never checks this. `check_registry` does, and it also finds:

- an upgrade that breaks a saved graph
- a [hook](nodes-any-type.md#when-the-values-decide-the-outputs) that fails
- an example that fails
- a [`Context`](nodes-context.md) that your runs don't give

You get every problem at once. So one test covers your whole registry:

```python
def test_nodes() -> None:
    assert check_registry(registry, examples={"greet": [{"person": "Ida"}]}) == []


test_nodes()
```

`examples` has the inputs to try for each node. If your nodes take a context, pass one with `context=`.

!!! note
    Conductor only calls the nodes you give an example for, because a node might send an email. The others are still checked for everything that doesn't need a call.

All the checks are in `python -m conductor.about conductor-testing`.

## Keep a released version as it is

Once people use a version, its inputs and outputs shouldn't change. But it's easy to do by mistake.

A test can stop you. The idea is:

1. At each release, write down what every version declares, in a file in your repository.
2. In your tests, check that no released version has changed since.

This is a recipe, so you copy it into your own code and change it as you like:

```python
import json
from pathlib import Path
from typing import Any

from conductor import NodeDefinition, PortDescription, SubgraphDefinition

PORT_FIELDS = {"type", "is_series", "required", "default", "constant_only"}


def without_words(schema: object) -> object:
    """Returns ``schema`` without its titles and descriptions."""
    if isinstance(schema, dict):
        return {key: without_words(value) for key, value in schema.items() if key not in {"title", "description"} or not isinstance(value, str)}
    if isinstance(schema, list):
        return [without_words(item) for item in schema]
    return schema


def port(described: PortDescription) -> object:
    """Returns what a port declares that only a new version may change."""
    return {**described.model_dump(mode="json", include=PORT_FIELDS), "schema": without_words(described.json_schema)}


def declared(version: NodeDefinition, registry: NodeRegistry[Any]) -> object:
    """Returns what a version declares that only a new version may change: a subgraph's whole graph, by its fingerprint."""
    if isinstance(version, SubgraphDefinition):
        return Graph.compile(version.graph, registry).fingerprint
    described = version.describe()
    return {"asks": described.asks, "inputs": {name: port(p) for name, p in described.inputs.items()}, "outputs": {name: port(p) for name, p in described.outputs.items()}}


def snapshot(registry: NodeRegistry[Any]) -> dict[str, object]:
    """Returns what each version of each node declares, by ``id@version``."""
    return {f"{id}@{number}": declared(version, registry) for id, node in registry.items() for number, version in node.versions.items()}


def changed_versions(registry: NodeRegistry[Any], released: dict[str, object]) -> list[str]:
    """Returns each released ``id@version`` that the registry has changed or no longer has."""
    now = json.loads(json.dumps(snapshot(registry)))
    return [key for key, was in released.items() if now.get(key) != was]
```

At a release, write the file:

```python
released_file = Path("released_nodes.json")
released_file.write_text(json.dumps(snapshot(registry), indent=2, sort_keys=True))

print(changed_versions(registry, json.loads(released_file.read_text())))  # []
```

Now say somebody changes `person` from a text to a number, and keeps the version:

```python
@node("greet", replaces=greet_v1, upgrade=Upgrade(renamed_inputs={"name": "person"}))
def greet_changed(person: int, greeting: str = "Hello") -> str:
    """Greets a person by name."""
    return f"{greeting} {person}"


registry.replace(greet_changed)
print(changed_versions(registry, json.loads(released_file.read_text())))  # ['greet@2']
```

It's caught. In your test suite, write `assert changed_versions(registry, released) == []`.

A version that is new since the release passes. One that is changed or gone fails.

!!! tip
    After each release, write `{**snapshot(registry), **released}` to the file. That adds the new versions, and keeps the released ones as they were.

### What it checks

You choose what counts as a change. This recipe looks at:

- each input and output: its name and its type, with the limits and the ids of the choices
- if it's a series, if it's required, and if it takes only a constant
- its default, because a new one changes every saved graph that leaves the input out
- if the node asks a person
- for a [subgraph](subgraphs.md), its whole graph, by its `fingerprint`

Titles, descriptions and the order of the inputs may change, so they are left out. If your host reads `extra` as part of the version, add `described.extra` to `declared`.

!!! warning
    Some changes it can't see. Give these a new version yourself:

    - A check of your own, such as a `pydantic.AfterValidator`, because it's a function.
    - The few limits that a JSON schema can't say, such as one on the keys of a dict when they aren't texts. `PortDescription` in `python -m conductor.about` lists them.
    - Inputs and outputs that a [hook](nodes-any-type.md#when-the-values-decide-the-outputs) makes, because they aren't in `describe()`.

## Recap

- To change inputs or outputs, write a new version with `replaces=` and `upgrade=`.
- Saved graphs keep the version they have, until the host calls `registry.upgrade`.
- `check_registry` finds the mistakes that a call doesn't show.
- A snapshot in your repository keeps released versions as they are.

That's the whole tutorial. Now you can write nodes that others can trust. 🚀

From here, you can read [how it works](OVERVIEW.md), or put a [graph inside a graph](subgraphs.md).
