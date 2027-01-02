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
print(graph.run_sync({"text": "a\nb"}).outputs)  # {'result': ['A', 'B']}
```

Each module is one category, so filtering by category gives the same nodes: `conductor_nodes.registry.filter(lambda d: d.category == "math")`.

## The nodes

Each module holds one kind of node. The category is what `describe()` shows for its nodes.

**`conductor_nodes.text`** (category `text`): change, split, join and search text.

- `text-uppercase`, Uppercase: Makes every letter in the text a capital letter.
- `text-lowercase`, Lowercase: Makes every letter in the text a small letter.
- `text-trim`, Trim: Removes spaces and blank lines from the start and end of the text.
- `text-length`, Length: Counts how many characters the text has.
- `text-concat`, Join two texts: Puts two texts together, with a separator between them if you want one.
- `text-replace`, Replace: Replaces every place a piece of text appears with another text.
- `text-split`, Split text: Splits the text wherever the separator appears, so what follows runs once for each part.
- `text-template`, Fill in a template: Puts values into a text, such as 'Dear {{name}}'. Each name in double braces becomes an input.
- `text-list`, Text list: A list of texts that you enter, so what follows runs once for each text.
- `text-join`, Join: Joins all the parts into one text, with a separator between them.
- `text-reverse`, Reverse: Writes the text backwards.

**`conductor_nodes.math`** (category `math`): arithmetic.

- `math-add`, Add: Adds two numbers together.
- `math-subtract`, Subtract: Takes the second number away from the first.
- `math-multiply`, Multiply: Multiplies two numbers.
- `math-divide`, Divide: Divides the first number by the second. Dividing by zero is an error.
- `math-modulo`, Remainder: Gives what is left over when the first number is divided by the second. Dividing by zero is an error.
- `math-round`, Round: Rounds a number to the number of decimals you choose, with halves rounded away from zero.
- `math-min`, Smallest: Finds the smallest of the numbers. With no numbers it is an error.
- `math-max`, Largest: Finds the largest of the numbers. With no numbers it is an error.
- `math-abs`, Absolute value: Gives the number without its minus sign.

**`conductor_nodes.logic`** (category `logic`): answer yes or no about a value.

- `logic-compare`, Compare: Tells whether the value relates to the other value as you pick: equals, is greater than, contains and more.
- `logic-is-empty`, Is empty: Tells whether the value is missing, a blank text, or a list or table with nothing in it.
- `logic-all`, All: Tells whether every one of the yes-or-no values is yes.
- `logic-any`, Any: Tells whether at least one of the yes-or-no values is yes.
- `logic-not`, Not: Turns yes into no and no into yes.

**`conductor_nodes.json_ops`** (category `json`): read and write JSON.

- `json-parse`, Read JSON: Reads JSON text into a value. Text that isn't JSON is an error.
- `json-stringify`, Write JSON: Writes a value out as JSON text.
- `json-get`, Get from JSON: Picks one text, number or yes or no out of JSON by its path, such as user.name. It gives null when nothing is there.

**`conductor_nodes.regex_ops`** (category `regex`): match, replace and find with regular expressions.

- `regex-match`, Matches pattern: Tells whether a pattern is found anywhere in the text.
- `regex-replace`, Replace pattern: Replaces everything in the text that matches a pattern.
- `regex-extract`, Find pattern: Finds every piece of the text that matches a pattern, so what follows runs once for each match.

**`conductor_nodes.series`** (category `series`): start and end a loop.

- `series-split`, Split: Takes a table or a list apart, so what follows runs once for each row or item.
- `series-collect`, Collect: Puts the result of each item into one list, so the next node gets all of them at once.
- `series-stack`, Stack: Puts the table of each item into one table, one under the other.

**`conductor_nodes.tables`** (category `table`): put the rows of a loop back into a table.

- `table-collect`, Collect into a table: Puts the rows back into one table, with a new column for each result worked out per row.

**`conductor_nodes.control`** (category `control`): send a value one way or another.

- `control-if`, If / else if / else: Sends the value down the way of the first case that is yes, or down 'else' when none is.
- `control-switch`, Switch: Sends the value down the way of the case that matches, or down 'else' when none does.
- `control-choose`, Choose: Gives the first value when the switch is on, and the second when it is off.
- `control-default`, Default: Gives the value, or the fallback when the value is missing.

## Filling in a template

`text-template` puts values into a text. Each name in double braces becomes an input of the node:

```python
letter = Graph.compile(
    make_graph(
        conductor_nodes.text.template,
        constants={"text-template.template": "Dear {{name}}, you owe {{amount}} kr. Yours, {{sender}}"},
    ),
    registry,
)
print(list(letter.inputs))  # ['name', 'amount', 'sender']
print(letter.run_sync({"name": "Ida", "amount": 250, "sender": "Bo"}).outputs)
# {'result': 'Dear Ida, you owe 250 kr. Yours, Bo'}
```

- A name can have spaces and letters such as `å`, so `{{kundens fornavn}}` is fine. It can't have `.`, `/`, `@` or `~`, and it can't be `template`, which the node uses itself. A name that is there twice is one input.
- A value is a text, a number, or yes or no. A text is written as it is, and any other value as `str(value)` gives it, so a `float` is `250.0`. For another form, turn it into a text in a node before this one.
- A value from a node, or from a graph input declared as its class, can also be of any class that has its own `__str__`. A date is `2027-01-02`. A pydantic model needs a `__str__` that says how it reads in a text, and a model without one is a problem when the graph is compiled. The node it comes from has to declare the class as its return type, since a saved run reads the value back by that type. Under `-> Any`, a model works until the run is saved and loaded. Then it is a dict, and the call fails.
- An enum that is a text, such as a `StrEnum`, is written as its value, `open`. A node that declares a plain `Enum` or `bytes` is refused when the graph is compiled.
- A list, a dict or a table isn't a value. Join a `Series` of texts with `text-join`, or make a text of a list in a node of your own.
- Single braces are left alone, so a template can have JSON in it. So are braces in a value.
- To write two opening braces in the text, give them as a value: `Write {{open}}name}} {{x}}`, with the constant `{{` for `open` and `1` for `x`, gives `Write {{name}} 1`.
- There are no conditions and no loops in a template. Use `control-if` for a condition. For a loop, wire a `Series` to a name, and you get one text for each item.
- A mistake in the template, such as `{{a.b}}`, `{{}}`, `{{a{b}}}` or `{{a` with no end, is a problem when the graph is compiled. The problem shows the place.

The template is written in the graph, so a caller can't change it. Put the node in a subgraph, and an agent can have that as a tool: the model gives the values, and never sees the template. So say in the subgraph's `inputs` what each value is:

```python
registry.subgraph(
    "write-reminder",
    {
        "inputs": {
            "name": {"type": "str", "description": "The customer's first name."},
            "amount": {"type": "int", "description": "What they owe, in kroner."},
        },
        "nodes": {
            "text": {
                "node": "text-template",
                "inputs": {
                    "template": {"constant": "Dear {{name}}, pay {{amount}} kr."},
                    "name": {"graph_input": "name"},
                    "amount": {"graph_input": "amount"},
                },
            }
        },
        "outputs": {"text": {"node": "text", "output": "result"}},
    },
)
reminder = Graph.compile(make_graph(registry["write-reminder"]), registry)
print(reminder.run_sync({"name": "Ida", "amount": 250}).outputs)  # {'text': 'Dear Ida, pay 250 kr.'}
```

The model then sees a whole number, and what it's for. And if somebody later writes `{{nmae}}` in the template, that is a problem when the graph is compiled.

## Joining texts

`text-join` puts the parts of a loop back into one text, with a blank line between them. Its `separator` is a list a person picks from: a blank line, a new line, a space, a comma or nothing. In a record it is the text itself, `"\n\n"`, `"\n"`, `" "`, `", "` or `""`, and any other is `invalid_value`. For a separator of your own, write a node of your own.

## Getting a value out of JSON

`json-get` gives one text, number, or yes or no, such as the one at `customer.name`. When nothing is there, it gives `None`. A list or an object at the path fails the call with `not_one_value`.

Do you want the whole list? Then say what the JSON looks like, in a node of your own:

```python
from conductor import Series
from pydantic import BaseModel


class Order(BaseModel):
    lines: list[str]


@registry.node("order-lines")
def order_lines(text: str) -> Series[str]:
    """Reads the lines of an order from its JSON text."""
    return Order.model_validate_json(text).lines


order = Graph.compile(make_graph(order_lines), registry)
print(order.run_sync({"text": '{"lines": ["desk", "lamp"]}'}).outputs)  # {'result': ['desk', 'lamp']}
```

Now the nodes after it know that each line is a text.

## Every text for every document

`text-list` gives the texts you wrote in the graph, one at a time. Say they are questions, and you want to ask each of them about each document. Put `text-list` and the node that asks in a subgraph, and call the subgraph once per document:

```python
@registry.node("read-documents")
def read_documents(documents: list[str]) -> Series[str]:
    """Gives the documents one at a time."""
    return documents


@registry.node("ask-model")
def ask_model(question: str, document: str) -> str:
    """Stands for a node that asks a model about a document."""
    return f"{question} ({document})"


ask_each = registry.subgraph(
    "ask-each-question",
    make_graph(
        conductor_nodes.text.text_list,
        ask_model,
        edges=[("text-list.result", "ask-model.question")],
        constants={"text-list.items": ["Who signs?", "When does it end?"]},
    ),
)
asked = Graph.compile(
    make_graph(read_documents, ask_each, edges=[("read-documents.result", "ask-each-question.document")]),
    registry,
)
print(asked.run_sync({"documents": ["A", "B"]}).outputs)
# {'result': [['Who signs? (A)', 'When does it end? (A)'], ['Who signs? (B)', 'When does it end? (B)']]}
```

There is one list of answers per document. In one graph, without the subgraph, the questions and the documents are two lists that have nothing to do with each other. A node that takes one of each is then refused with `series_not_nested`.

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


@registry.node("read-contacts")
def read_contacts(csv: str) -> Table:
    """Reads contacts from a CSV text."""
    return pl.read_csv(io.StringIO(csv))


@registry.node("greet")
def greet(name: str) -> str:
    """Greets a person by name."""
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
greeted = contacts.run_sync({"csv": "name\nIda\nBo\n"}).outputs["contacts"]
assert isinstance(greeted, pl.DataFrame)
print(greeted.to_dicts())  # [{'name': 'Ida', 'greeting': 'Hello Ida'}, {'name': 'Bo', 'greeting': 'Hello Bo'}]
```

A few things to notice:

- `series-split.result.name` is the `name` field of each row. `greet` takes one name, so it runs once per contact.
- `columns` names the new columns. Each name becomes an input of `table-collect`, here `greeting`, with one value per row.
- For a value that's the same on every row, like the name of the file the contacts came from, use `constant_columns` instead.
- Each new cell keeps its value. A column a table can't keep, such as `[1, "x"]` or objects of different keys, fails the call with `invalid_output`, which names the column. Use `series-collect` for such values.

If you wire a whole table or list into an input that takes one value, compiling reports a `type_mismatch`. It asks for a node in between that splits the table or list up, and `series-split` is that node.

`series-collect` is the simple way back: it returns the value of every item as one list. `series-stack` is for a loop that gives a table per item, say the lines of each invoice. It stacks them into one table. The tables have the same columns in the same order, or the call fails with `columns_differ`, which names what the first other one lacks and adds. Each cell keeps its value: `[1]` over `[2.5]` is `[1.0, 2.5]`, and `[1]` over `["x"]` fails the call with `invalid_output`.

How loops work in full: `python -m conductor.about one-or-many`.

## Branches

`control-if` is if / else if / else. Its `cases` are written in the graph, and each has a yes-or-no input and an output, both by the case's name. The first case whose input is yes gets `value`, and when none is, the output `else` gets it. Each output is a branch: its default is `SKIPPED`, so the nodes after the other outputs are skipped. With no `cases` given there is one, `then`: the input `then`, and the outputs `then` and `else`. The yes or no comes from another node, usually `logic-compare`. It has no default, so a case that nothing is wired to is `input_has_no_value` when the graph is compiled.

A condition that is `None` isn't yes, so the next case is tried, and `else` gets the value when none is yes. `logic-not`, `logic-all` and `logic-any` aren't called with a `None` and give `None` themselves, and a `None` from them isn't yes either. A condition from a branch not taken skips the node, as it skips any node.

`control-switch` has the same `cases`, one output each and one more called `else`, and takes the case that matches the text it gets as `case`.

A case is `{"name": "large", "title": "More than 1.5 million"}`:

- The `name` is a key, like a node's id, that edges are wired to. It has no `.`, `/`, `@` or `~`, isn't `else`, and is given once. On `control-if` it isn't `value` or `cases` either, since the node has those inputs. A graph whose case is renamed has to be wired again.
- The `title` is what a person sees on each port of the case, and what you reword. It can be any text that isn't blank, and rewording it breaks no edge. You can leave it out.
- `control-switch` matches the `name`, never the `title`. For a text that can't be a name, such as `3.5`, or that isn't a good one, say it in `equals`: `{"name": "v3_5", "equals": "3.5"}` matches `3.5` alone. No two cases match one text. A case of `control-if` takes no `equals`.

You can wire several branches into one input, and that node takes whichever one has the value.

A port with no title shows its name, `then` or `else`. A host shows its own words for them with `reword`, and a case the graph titles keeps that title:

```python
in_danish = conductor_nodes.registry.reword(
    nodes={
        "control-if": {
            "title": "Hvis / ellers",
            "inputs": {"then": {"title": "Hvis"}},
            "outputs": {"then": {"title": "Så"}, "else": {"title": "Ellers"}},
        }
    }
)
plain = Graph.compile(
    {"nodes": {"if": {"node": "control-if", "inputs": {"value": {"constant": 1}, "then": {"constant": True}}}}}, in_danish
)
print([port.title for port in plain.describe().nodes["if"].outputs.values()])  # ['Så', 'Ellers']
```

`control-default` gives its `value`, or its `fallback` when the value is `None`.

## If, else if, else

The conditions of a `control-if` are small nodes of their own, and a host's editor may draw them as one card:

- `logic-compare` asks one question of `value` and `other`, picked by `relation`: `equals`, `not_equals`, `greater`, `less`, `at_least`, `at_most`, `contains`, `starts_with`, `ends_with` or `matches` (a regular expression). Each is a choice with a title, so a host can show and translate the list. `value` and `other` are each one single value: a text, a number, a yes or no, a date or a `Decimal`. A date or a `Decimal` comes from a node, or from a graph input declared as one, such as `{"type": "Decimal"}`. A graph input that declares no type reads it as a text. A list, a table or a model is a problem when the graph is compiled. The ordering relations take two numbers (`int`, `float` and `Decimal` mix), two texts, two dates or two dates with a time. A `float` beside a `Decimal` is compared by its exact binary value, so `0.1` is a little more than `Decimal("0.1")`. A NaN equals nothing and has no order. The text relations take two texts, and every text contains `""`. Any other pair fails the node with `not_ordered` or `not_text`. `ignore_case` compares two texts in lower case.
- A missing value makes every relation false, `not_equals` included. That is a `None` on either side. So a value that is missing, such as a field `json-get` didn't find, takes no case, and goes to `else`. To ask whether a value is missing, use `logic-is-empty`. A value from a branch not taken still skips the node, as it skips any node.
- `logic-is-empty` takes a value of any type. Empty is `None`, a text of only spaces, or anything with a length of 0, such as `[]` or a table with no rows. For "is not empty", put `logic-not` after it.
- `logic-all` and `logic-any` join several yes-or-no answers. `count` gives them one input each, `value_1` to `value_<count>`. Two edges into one input must come from branches of one node, so independent answers each need an input of their own.
- `control-choose` gives `then` or `otherwise` by `when`. It is no branch: both are inputs. Wire the same answer into it and into `control-if`, and each way gets a value of its own, such as a fixed text. A `None` isn't yes here either, so it gives `otherwise`.

Here a number is large above 100, medium from 10 to 100, and small otherwise. "And" is `logic-all`:

```python
from conductor_nodes import control, logic, math

sized = Graph.compile(
    make_graph(
        math.round_to,
        ("above-100", logic.compare),
        ("from-10", logic.compare),
        ("to-100", logic.compare),
        ("from-10-to-100", logic.all_of),
        ("size", control.if_),
        edges=[
            ("math-round.result", "above-100.value"),
            ("math-round.result", "from-10.value"),
            ("math-round.result", "to-100.value"),
            ("from-10.result", "from-10-to-100.value_1"),
            ("to-100.result", "from-10-to-100.value_2"),
            ("math-round.result", "size.value"),
            ("above-100.result", "size.large"),
            ("from-10-to-100.result", "size.medium"),
        ],
        constants={
            "above-100.relation": "greater",
            "above-100.other": 100,
            "from-10.relation": "at_least",
            "from-10.other": 10,
            "to-100.relation": "at_most",
            "to-100.other": 100,
            "size.cases": [{"name": "large", "title": "More than 100"}, {"name": "medium", "title": "10 to 100"}],
        },
        outputs={"large": "size.large", "medium": "size.medium", "small": "size.else"},
    ),
    conductor_nodes.registry,
)
print(sized.run_sync({"value": 250}).outputs)  # {'large': 250.0, 'medium': None, 'small': None}
print(sized.run_sync({"value": 50}).outputs)  # {'large': None, 'medium': 50.0, 'small': None}
print(sized.run_sync({"value": 5}).outputs)  # {'large': None, 'medium': None, 'small': 5.0}
```

`control-if` takes the first case that is yes, so `medium` would do with `from-10` alone.

These nodes are also plain functions, so you can call one in your own code:

```python
from datetime import date

print(logic.compare(date(2027, 1, 2), "less", date(2027, 2, 1)))  # True
```

And here a text longer than 3 goes up in capitals and is labelled `long`, and any other goes down in small letters and is labelled `short`. The two ways join at `text-concat.a`:

```python
from conductor_nodes import text

labelled = Graph.compile(
    make_graph(
        text.length,
        logic.compare,
        control.if_,
        control.choose,
        text.uppercase,
        text.lowercase,
        text.concat,
        edges=[
            ("text-length.result", "logic-compare.value"),
            ("logic-compare.result", "control-if.then"),
            ("logic-compare.result", "control-choose.when"),
            ("control-if.then", "text-uppercase.text"),
            ("control-if.else", "text-lowercase.text"),
            ("text-uppercase.result", "text-concat.a"),
            ("text-lowercase.result", "text-concat.a"),
            ("control-choose.result", "text-concat.b"),
        ],
        constants={
            "logic-compare.relation": "greater",
            "logic-compare.other": 3,
            "control-choose.then": "long",
            "control-choose.otherwise": "short",
            "text-concat.separator": ": ",
        },
    ),
    conductor_nodes.registry,
)
print(labelled.run_sync({"text": "Hello", "value": "Hello"}).outputs)  # {'result': 'HELLO: long'}
print(labelled.run_sync({"text": "Hi", "value": "Hi"}).outputs)  # {'result': 'hi: short'}
```

The outputs take the type of whatever is wired to `value`:

```python
graph = Graph.compile(
    make_graph(
        text.length,
        control.if_,
        edges=[("text-length.result", "control-if.value")],
    ),
    conductor_nodes.registry,
)
print([field.type for field in graph.describe().nodes["control-if"].outputs.values()])  # ['int', 'int']
```

## Good to know

- The regular-expression nodes use the `regex` package, and every search has a timeout. The `regex` package finishes many patterns that would make Python's `re` hang, and one that still runs too long fails the node with `pattern_timeout`.
- `math-round` rounds a half away from zero, the way people do: 2.5 becomes 3, and 0.125 becomes 0.13 at two decimals.
- Every node is marked `Policy(costs_nothing=True)`. So `graph.estimate_sync(inputs)` calls them, and a host can count the calls after a `series-split` before it calls anything that costs.
- `json-parse` and `json-stringify` refuse a number that isn't finite, and a whole number of more than 4,300 digits, which Python neither reads nor writes. `json-parse` refuses `NaN`, `Infinity` and `-Infinity`, which aren't JSON, and a number too large to read, such as `1e999`, with `number_unreadable`. `json-stringify` refuses a value holding `inf` or `nan`, such as a `math-multiply` result too large for a float, or such a whole number, with `number_unwritable`.
- When a node can't do its job, it fails with a problem whose `type` you can act on, such as `division_by_zero`, `not_json`, `invalid_pattern` or `not_text`.

## Problem types

`conductor_nodes.PROBLEMS` has every problem the nodes fail with, as conductor's `PROBLEMS` has its own. A host that shows people its own words joins the two, and gives a sentence for each it wants, by its type:

```python
from conductor import PROBLEMS, ProblemCatalogue

danish = ProblemCatalogue.joined(PROBLEMS, conductor_nodes.PROBLEMS).reword(
    {"division_by_zero": "Man kan ikke dele med 0."}
)
failed = Graph.compile(make_graph(conductor_nodes.math.divide), conductor_nodes.registry).run_sync({"a": 1.0, "b": 0.0})
if failed.cause is not None:
    print(danish.words(failed.cause))  # Man kan ikke dele med 0.
```

Each module declares the problems of its own nodes, in its own `PROBLEMS`, such as `conductor_nodes.json_ops.PROBLEMS`. `not_text` and `not_ordered` give the relation's id as `relation` beside its title, `title`.

The documentation is at https://syv-ai.github.io/conductor/, and the code and the changelog are in the repository: https://github.com/syv-ai/conductor
