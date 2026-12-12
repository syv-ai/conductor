# syv-conductor-nodes

Ready-made nodes for [Conductor](https://github.com/syv-ai/conductor). They work on text, numbers, yes or no, JSON, regular expressions, lists and tables, and they send a value one way or another. None of them call out to anything: they only work on what they're given.

```bash
uv add syv-conductor-nodes
```

## Add them to your registry

`conductor_nodes.registry` has every node. Each module has a `registry` of its own too, so you can add only the ones you want:

```python
import conductor_nodes
from conductor import Graph, NodeRegistry, make_graph

registry = NodeRegistry()
registry.add_subregistry(conductor_nodes.text.registry)

graph = Graph.compile(make_graph(conductor_nodes.text.split, conductor_nodes.text.uppercase), registry)
print(graph.run({"text": "a\nb"}).outputs)  # {'result': ['A', 'B']}
```

Each module is one category, so filtering by category gives the same nodes: `conductor_nodes.registry.filter(lambda d: d.category == "math")`.

## The nodes

Each module holds one kind of node. The category is what `describe()` shows for its nodes:

- `text` (category `text`): change, split, join and search text.
- `math` (category `math`): add, divide, round and other arithmetic.
- `logic` (category `logic`): answer yes or no about a value.
- `control` (category `control`): send a value one way or another.
- `json_ops` (category `json`): read and write JSON.
- `regex_ops` (category `regex`): match, replace and find with regular expressions.
- `series` (category `series`): start and end a loop.
- `tables` (category `table`): put the rows of a loop back into a table.

To see every node with its title, loop over the registry:

```python
for definition in conductor_nodes.registry:
    print(definition.id, definition.title, sep=": ")
```

## Loops: one row at a time

`series-split` takes a table or a list apart. Every node after it runs once for each row or item. `table-collect` then puts the rows back into one table, with a new column for what was worked out for each.

Here we read some contacts, greet each one, and put the greetings next to the names:

```python
import io

import polars as pl
from conductor import Table
from conductor_nodes.series import split
from conductor_nodes.tables import collect

registry.add_subregistry(conductor_nodes.series.registry)
registry.add_subregistry(conductor_nodes.tables.registry)


@registry.node("read-contacts", title="Read contacts", description="Reads contacts from a CSV text.")
def read_contacts(csv: str) -> Table:
    return pl.read_csv(io.StringIO(csv))


@registry.node("greet", title="Greet", description="Greets a person by name.")
def greet(name: str) -> str:
    return f"Hello {name}"


contacts = Graph.compile(
    make_graph(
        read_contacts,
        split,
        greet,
        collect,
        edges=[
            ("read-contacts.result", "series-split.value"),
            ("series-split.result.name", "greet.name"),
            ("series-split.result", "table-collect.rows"),
            ("greet.result", "table-collect.greeting"),
        ],
        constants={"table-collect.columns": ["greeting"]},
        outputs={"contacts": "table-collect.result"},
    ),
    registry,
)
greeted = contacts.run({"csv": "name\nIda\nBo\n"}).outputs["contacts"]
assert isinstance(greeted, pl.DataFrame)
print(greeted.to_dicts())  # [{'name': 'Ida', 'greeting': 'Hello Ida'}, {'name': 'Bo', 'greeting': 'Hello Bo'}]
```

A few things to notice:

- `series-split.result.name` is the `name` field of each row. `greet` takes one name, so it runs once per contact.
- `columns` names the new columns. Each name becomes an input of `table-collect`, here `greeting`, with one value per row.
- `table-collect` works out its output when the graph is compiled, so `make_graph` needs to be told the graph returns it, with `outputs=`.
- For a value that's the same on every row, like the name of the file the contacts came from, use `constant_columns` instead.

If you wire a whole table or list into an input that takes one value, compiling reports a `type_mismatch`. It asks for a node in between that splits the table or list up, and `series-split` is that node.

`series-collect` is the simple way back: it returns the value of every item as one list. `series-stack` is for a loop that gives a table per item, say the lines of each invoice. It stacks them into one table.

How loops work in full: `python -m conductor.about one-or-many`.

## Branches

`control-decide` sends its `value` to `if_true` or `if_false`, by `when`. Each is a branch: an output whose default is `SKIPPED`. The nodes after the other output are skipped. `when` comes from a node that answers yes or no, usually `logic-compare`. `when` has no default, so a graph that wires nothing to it and gives it no value is `input_has_no_value` when it is compiled.

`control-switch` has one output per name in its `cases`, and one more called `other`. You can wire several branches into one input, and that node takes whichever one has the value.

`control-default` gives its `value`, or its `fallback` when the value is `None`.

## An if/else

An if/else is a few small nodes, and a host's editor may draw them as one card:

- `logic-compare` asks one question of `value` and `other`, picked by `relation`: `equals`, `not_equals`, `greater`, `less`, `at_least`, `at_most`, `contains`, `starts_with`, `ends_with`, `matches` (a regular expression), `is_empty` or `is_not_empty`. Each is a choice with a title, so a host can show and translate the list. The ordering relations take two numbers (`int`, `float` and `Decimal` mix), two texts, two dates or two dates with a time. A `float` beside a `Decimal` is compared by its exact binary value, so `0.1` is a little more than `Decimal("0.1")`. A NaN equals nothing and has no order. The text relations take two texts, and every text contains `""`. Any other pair fails the node with `not_ordered` or `not_text`, and a table or a polars `Series` with `not_a_single_value`. `ignore_case` compares two texts in lower case.
- A missing value makes every relation false, `not_equals` included, but `is_empty` and `is_not_empty`. That is a `None` on either side, or an `other` left out. So a value that is missing, such as a field `json-get` didn't find, takes the else way. To ask whether a value is missing, use `is_empty`. A value from a branch not taken still skips the node, as it skips any node.
- Empty is `None`, a text of only spaces, or anything with a length of 0, such as `[]` or a table with no rows.
- `logic-all` and `logic-any` join several yes-or-no answers. `count` gives them one input each, `value_1` to `value_<count>`. Two edges into one input must come from branches of one node, so independent answers each need an input of their own.
- `control-choose` gives `if_true` or `if_false` by `when`. It is no branch: both are inputs. Wire the same answer into it and into `control-decide`, and each way gets a value of its own, such as a fixed text.

Here a text longer than 3 goes up in capitals and is labelled `long`, and any other goes down in small letters and is labelled `short`. The two ways join at `text-concat.a`:

```python
from conductor_nodes import control, logic, text

labelled = Graph.compile(
    make_graph(
        text.length,
        logic.compare,
        control.decision,
        control.choose,
        text.uppercase,
        text.lowercase,
        text.concat,
        edges=[
            ("text-length.result", "logic-compare.value"),
            ("logic-compare.result", "control-decide.when"),
            ("logic-compare.result", "control-choose.when"),
            ("control-decide.if_true", "text-uppercase.text"),
            ("control-decide.if_false", "text-lowercase.text"),
            ("text-uppercase.result", "text-concat.a"),
            ("text-lowercase.result", "text-concat.a"),
            ("control-choose.result", "text-concat.b"),
        ],
        constants={
            "logic-compare.relation": "greater",
            "logic-compare.other": 3,
            "control-choose.if_true": "long",
            "control-choose.if_false": "short",
            "text-concat.separator": ": ",
        },
    ),
    conductor_nodes.registry,
)
print(labelled.run({"text": "Hello", "value": "Hello"}).outputs)  # {'result': 'HELLO: long'}
print(labelled.run({"text": "Hi", "value": "Hi"}).outputs)  # {'result': 'hi: short'}
```

`logic-equals`, `logic-is-empty` and `text-contains` came before `logic-compare`. They are deprecated toward it, and work as they did in 2.3, so the graphs that use them keep working. Each differs from `logic-compare` in one way: `logic-equals` says a missing value equals a missing value, `logic-is-empty` counts a text of only spaces as not empty, and `text-contains` refuses an empty text to find.

The outputs take the type of whatever is wired to `value`:

```python
from conductor_nodes.control import decision

graph = Graph.compile(make_graph(conductor_nodes.text.length, decision, edges=[("text-length.result", "control-decide.value")]), conductor_nodes.registry)
print([field.type for field in graph.describe().nodes["control-decide"].outputs])  # ['int', 'int']
```

## Good to know

- The regular-expression nodes use the `regex` package, and every search has a timeout. The `regex` package finishes many patterns that would make Python's `re` hang, and one that still runs too long fails the node with `pattern_timeout`.
- `math-round` rounds a half away from zero, the way people do: 2.5 becomes 3, and 0.125 becomes 0.13 at two decimals.
- Every node is marked `Policy(costs_nothing=True)`. So `run.resume(only_costs_nothing=True)` calls them, and a host can count the calls after a `series-split` before it calls anything that costs.
- `json-parse` and `json-stringify` refuse a number that isn't finite, with `not_json`. `json-parse` refuses `NaN`, `Infinity` and `-Infinity`, which aren't JSON, and a number too large for a float, such as `1e999`. `json-stringify` refuses a value holding `inf` or `nan`, such as a `math-multiply` result too large for a float.
- When a node can't do its job, it fails with a code you can act on, such as `division_by_zero`, `not_json`, `invalid_pattern` or `not_text`.

## Problem codes

`conductor_nodes.PROBLEMS` has every code the nodes fail with, as conductor's `PROBLEMS` has its own. Each kind has its `code`, its `sentence`, the message with a slot for each `ctx` value, and its `ctx_type`, the keys of its `ctx`. So a host that shows people its own words can translate every code:

```python
kinds = {kind.code: kind for kind in conductor_nodes.PROBLEMS}
print(kinds["case_given_twice"].sentence)  # The case '{case}' is given twice. Give each case once.
```

A kind's `sentence`, filled from a problem's `ctx` by the rule of conductor's reference ("How a sentence is filled"), is its message. It is the wording with no key that may be left out. `not_json` has five wordings, picked by which keys its `ctx` has, and `columns_not_aligned` says "1 value" and "1 row" where its sentence has the plural. Their docstrings give each wording, and so does the problem codes page of the docs. `not_a_single_value`, `not_text` and `not_ordered` give the relation's id as `relation` and its title as `title`, so you can show your own title for it.

A test then keeps your words complete when a code is added: `assert conductor_nodes.PROBLEMS.codes <= translations.keys()`. Each module declares the codes of its own nodes, in its own `PROBLEMS`, such as `conductor_nodes.json_ops.PROBLEMS`.

The documentation, the examples and the changelog are in the repository: https://github.com/syv-ai/conductor
