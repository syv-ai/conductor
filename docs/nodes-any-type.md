# A node for any type

Some [nodes](glossary.md#node) don't care what they get. A node that sorts a table can sort any table. A node that checks a value and passes it on works for a text, a number or an invoice.

You could take `Any`. But then the type is lost, and nobody can safely connect the next node.

Instead, let the type pass through.

## Use a type variable

Python has a way to say "the same type comes out as goes in". It's a type variable, here `T`:

```python
from conductor import Graph, NodeRegistry, make_graph

registry = NodeRegistry()


@registry.node("keep")
def keep[T](value: T) -> T:
    """Passes a value on as it is."""
    return value


@registry.node("double")
def double(number: int) -> int:
    """Doubles a number."""
    return number * 2


graph = Graph.compile(make_graph(double, keep), registry)
print(graph.describe().nodes["keep"].outputs["result"].type)  # int
print(graph.run_sync({"number": 4}).outputs)                  # {'result': 8}
```

`double` returns an `int`. So in this graph, `keep` takes an `int` and returns an `int`, and you can connect its output to any input that takes one.

In another graph, `T` can be something else. Conductor works it out for each graph, and checks that what you return has the type that came in.

!!! note
    If no edge reaches `value`, nothing says what `T` is. Then the value is taken as it is.

## Look inside the type

`T` can also be a part of another type. This node takes a table or a list, and gives you the rows or the items one at a time:

```python
import io
from typing import TypedDict, cast

import polars as pl

from conductor import Series, Table


class Contact(TypedDict):
    name: str
    email: str | None


@registry.node("contacts")
def contacts(csv: str) -> Table[Contact]:
    """Reads contacts from a CSV text."""
    return pl.read_csv(io.StringIO(csv))


@registry.node("each")
def each[T](value: Table[T] | list[T]) -> Series[T]:
    """Gives the rows of a table, or the items of a list, one at a time."""
    return cast("list[T]", value)  # conductor reads a table as its rows, and the cast is for your type checker


@registry.node("shout")
def shout(text: str) -> str:
    """Writes a text in capitals."""
    return text.upper() + "!"


graph = Graph.compile(make_graph(contacts, each, shout, edges=[("contacts.result", "each.value"), ("each.result.name", "shout.text")]), registry)
print(graph.run_sync({"csv": "name,email\nIda,ida@a.dk\nBo,\n"}).outputs)  # {'result': ['IDA!', 'BO!']}
```

A `Table[Contact]` came in, so `T` is a `Contact`. That's why the edge can say `each.result.name`: conductor knows that each row has a `name`.

With a `list[int]`, the same node returns a `Series[int]`.

!!! tip
    You don't have to write this one. It's in `syv-conductor-nodes`, and it's called Split.

## Use it in several outputs

A dataclass of [outputs](nodes-branches.md) can have a type variable too:

```python
from dataclasses import dataclass

from conductor import SKIPPED


@dataclass
class Checked[T]:
    passed: T = SKIPPED
    failed: T = SKIPPED


@registry.node("check")
def check[T](value: T, ok: bool) -> Checked[T]:
    """Sends a value one way if it passed and the other way if it failed."""
    return Checked(passed=value) if ok else Checked(failed=value)


print(Graph.compile(make_graph(check), registry).run_sync({"value": "late", "ok": False}).outputs)  # {'passed': None, 'failed': 'late'}
```

## One input for several nodes

An input of the graph can go to more than one node. What is `T` then?

```python
both = Graph.compile(
    make_graph(double, keep, edges=[], inputs={"number": ["double.number", "keep.value"]}, outputs={"kept": "keep.result"}),
    registry,
)
print(both.inputs["number"].type, both.outputs["kept"].type)  # int int
```

The graph's input takes only what all of them can take. `double` needs an `int`, so the input is an `int`, and so is `T`.

Each node still reads the value by its own type. So if one takes an `int` and another a `float`, the input is an `int`, and `2` becomes `2.0` for the other.

An `int` and a `str` can't share an input, because neither can take all the values of the other. That's the problem [`graph_input_used_two_ways`](problems.md#graph_input_used_two_ways).

## The name of a column

Now a node that sorts a table by one of its columns. People have to say which one, and it must be a column the table really has.

Write it as `Column[R]`, with the same type variable as the table:

```python
from conductor import Column


@registry.node("sort")
def sort[R](table: Table[R], by: Column[R]) -> Table[R]:
    """Sorts the rows of a table by one column."""
    return table.sort(by)


graph = Graph.compile(make_graph(contacts, sort, constants={"sort.by": "name"}), registry)
print([choice.id for choice in graph.describe().nodes["sort"].inputs["by"].port.choices or ()])  # ['name', 'email']
```

The table that comes in is a `Table[Contact]`. So the editor can offer `name` and `email`, as [choices](nodes-inputs.md#let-people-choose).

And a typo is found before anything runs:

```python
wrong = Graph.compile(make_graph(contacts, sort, constants={"sort.by": "nmae"}), registry)
print(wrong.problems[0].type)  # invalid_value
print(wrong.problems[0].msg)   # The graph record gives 'by' a value that isn't valid: Input should be 'name' or 'email'. Give it a value of the input's type.
```

Your function gets a normal `str`. For several columns, write `list[Column[R]]`.

You can give `Column[R]` a title with `Param`, but no limits and no `choices`. Its choices are the columns.

!!! warning
    Conductor can only check the name if it knows the columns. A `Table` with no columns named doesn't say, and neither does a table collected from rows. Then `Column[R]` is a plain text, and a wrong name fails when your function uses it.

    To have it checked, name the columns in the return type of the node that makes the table.

If the table is an input of the graph, its columns can come from two places: the [graph's record](OVERVIEW.md#the-type-of-a-graph-input), or another node that the same input goes to, such as one that takes a `Table[Contact]`.

## When the values decide the outputs

Here's a harder one. A node splits a line of CSV, and should have one output per column. But the person who draws the graph decides what the columns are called.

You can't write those outputs in the signature. So write a function that works them out, a hook:

```python
def outputs_by_name(names: list[str]) -> dict[str, type]:
    return {name: str for name in names}


@registry.node("cells", compute_outputs=outputs_by_name)
def cells(line: str, names: list[str]) -> dict[str, str]:
    """Gives each cell of a CSV line under a name of its own."""
    return dict(zip(names, line.split(",")))


graph = Graph.compile(make_graph(cells, constants={"cells.names": ["name", "city"]}), registry)
print(list(graph.outputs))                             # ['name', 'city']
print(graph.run_sync({"line": "Ida,Aarhus"}).outputs)  # {'name': 'Ida', 'city': 'Aarhus'}
```

- `outputs_by_name` has a parameter `names`, so it gets the value of the input `names`. It returns the name and the type of each output.
- It's called when the graph is compiled, before anything runs. So `names` must be a [constant](glossary.md#constant): an edge or a caller can't give it.
- `cells` returns its outputs in a dict, by name. Its return type has to say so. Another one, such as `-> str`, is refused with [`outputs_not_a_mapping`](problems.md#outputs_not_a_mapping).

To add inputs the same way, use `compute_added_inputs=`. Your node takes them as `**values`.

### Look at the type that comes in

A hook can also look at a type instead of a value. Annotate its parameter as `type`, and it gets the type that arrives on that input. `type_fields(arriving)` then gives you the fields of that type, by name.

!!! note
    `make_graph` calls the hook too, when it needs to know the outputs. But it doesn't know a type that comes from a [subgraph](subgraphs.md), so the hook gets `Any`. Then name the outputs yourself, with `outputs=`.

### When a hook fails

The graph still compiles, and the node gets a [problem](glossary.md#problem):

- [`compute_hook_failed`](problems.md#compute_hook_failed) if you raised a [`NodeError`](nodes-errors.md), with your message.
- [`compute_hook_raised`](problems.md#compute_hook_raised) for any other exception.

If `make_graph` needs the outputs, to connect the nodes in a row or to name the outputs after a subgraph, it raises the problem itself.

!!! note
    A host finds the classes your nodes use in `registry.types`. A class that only a hook uses isn't there, so add it yourself: `NodeRegistry(types=[...])`.

Not sure if you need a hook or a type variable? `python -m conductor.about a-node-for-any-type` helps you choose, and has the rules for type variables. `python -m conductor.about hooks` has those for hooks.

## Recap

- `def keep[T](value: T) -> T` takes any type, and passes it on.
- `T` can be inside another type, such as `Table[T]` or `list[T]`.
- `Column[R]` is the name of a column, checked against the table.
- When a value decides what the outputs are, write a hook.

Next: [Ask a person](nodes-asking.md).
