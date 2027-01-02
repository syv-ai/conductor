# Several outputs, and branches

So far, each [node](glossary.md#node) returned one thing. Now let's return more.

## Return several outputs

Return a dataclass. Each field is an output:

```python
from dataclasses import dataclass

from conductor import Graph, NodeRegistry, make_graph

registry = NodeRegistry()


@dataclass
class Person:
    name: str
    phone: str | None


@registry.node("read-card")
def read_card(card: str) -> Person:
    """Reads a business card."""
    name, _, phone = card.partition(",")
    return Person(name=name, phone=phone or None)


graph = Graph.compile(make_graph(read_card), registry)
print(graph.run_sync({"card": "Ida,1234"}).outputs)  # {'name': 'Ida', 'phone': '1234'}
print(graph.run_sync({"card": "Bo"}).outputs)        # {'name': 'Bo', 'phone': None}
```

Another node can take only the name, or only the phone number.

## Choose which way to go

Sometimes a node doesn't give a value to all its outputs. It picks one.

Large amounts go to the manager, and small ones don't. Each way is a [branch](glossary.md#branch), and you make one by giving the field the default `SKIPPED`:

```python
from conductor import SKIPPED


@dataclass
class Routed:
    large: int = SKIPPED
    small: int = SKIPPED


@registry.node("route")
def route(amount: int) -> Routed:
    """Sends an amount down one of two paths."""
    if amount >= 1000:
        return Routed(large=amount)
    return Routed(small=amount)


@registry.node("notify")
def notify(amount: int) -> str:
    """Tells the manager about an amount."""
    return f"told the manager about {amount}"


graph = Graph.compile(make_graph(route, notify, edges=[("route.large", "notify.amount")]), registry)
print(graph.run_sync({"amount": 5000}).outputs)  # {'result': 'told the manager about 5000'}
print(graph.run_sync({"amount": 5}).outputs)     # {'result': None}
```

For 5, `route` gave its value to `small`. So `large` was skipped, and so was `notify`, and so would every node after `notify` be.

The outputs of a skipped node are `None`, in `run.outputs` and in `run.results`.

!!! tip
    `make_graph` only returns the outputs of the last nodes. An edge leaves `route`, so `route.small` isn't returned. If you want it, ask for it: `outputs={"small": "route.small"}`.

## Join the branches again

A call gives a value to only one of the branches. So you can connect both to the same input:

```python
joined = make_graph(route, notify, edges=[("route.large", "notify.amount"), ("route.small", "notify.amount")])
graph = Graph.compile(joined, registry)
print(graph.run_sync({"amount": 5000}).outputs)  # {'result': 'told the manager about 5000'}
print(graph.run_sync({"amount": 5}).outputs)     # {'result': 'told the manager about 5'}
```

`notify` gets the value from the branch that has one.

!!! note
    The host can see before a run if an output may be skipped. In `graph.outputs`, it has `"required": false` and no `default`. That happens when you connect only some of a node's branches, or when the node has only one.

    With every branch connected, the output is required. But if a call gives a value to none of its branches, the node after them is still skipped. No type can say that in advance.

## `SKIPPED` or `None`?

They mean different things:

- `SKIPPED` means "we didn't go this way".
- `None` means "there is no value".

A phone number that isn't on the card is missing. It's not another way to go. So it's a `str | None`, like in `Person` above.

If you return `None` for a branch, that branch was still taken.

What you can't do:

- Give two branches a value in the same call. That fails the call with [`invalid_output`](problems.md#invalid_output).
- Return `SKIPPED` for one output that isn't a branch. That fails the same way.
- Have two separate choices in one node. A node has one set of branches, so make two nodes.

What you can do, in any node, is `return SKIPPED` instead of a whole value. Then all its outputs are skipped.

!!! tip
    A person can choose the branch too. When a node [asks a person](nodes-asking.md), the answer follows the same rules.

## Return a dataclass as one value

What if the dataclass is one thing, like a coordinate, and you don't want to split it?

Put `@host_type` on it, or make it a pydantic model. Then it's a [type](nodes-types.md), and the node has one output, `result`:

```python
from conductor import host_type


@host_type("coordinate", title="Coordinate")
@dataclass
class Coordinate:
    lat: float
    lon: float


@registry.node("locate")
def locate(city: str) -> Coordinate:
    """Finds where a city is."""
    return Coordinate(lat=56.16, lon=10.2)


print(list(locate.describe().outputs))  # ['result']
```

You can still connect one field of it, with the field's name at the end of the edge:

```python
@registry.node("hemisphere")
def hemisphere(lat: float) -> str:
    """Says which half of the world a latitude is in."""
    return "north" if lat >= 0 else "south"


graph = Graph.compile(make_graph(locate, hemisphere, edges=[("locate.result.lat", "hemisphere.lat")]), registry)
print(graph.run_sync({"city": "Aarhus"}).outputs)  # {'result': 'north'}
```

A dataclass is split into outputs only when it is the return type itself. In a list, as in `-> list[Coordinate]`, or as an input, it's always one value.

!!! warning
    The fields of such a value aren't branches, so don't put `SKIPPED` in them. The run can't be saved ([`run_unwritable`](problems.md#run_unwritable)), and an edge that reads the field fails the next node ([`invalid_edge_value_field_skipped`](problems.md#invalid_edge_value_field_skipped)).

## Recap

- Return a dataclass to get one output per field.
- A field with the default `SKIPPED` is a branch. Give a value to one of them, and the nodes after the others are skipped.
- Connect several branches to one input to join them again.
- Use `None` for a value that is missing, and `SKIPPED` for a way you didn't go.
- With `@host_type`, a dataclass is one value.

Next: [A node for any type](nodes-any-type.md).
