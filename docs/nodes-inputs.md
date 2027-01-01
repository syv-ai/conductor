# Inputs a person fills in

In an editor, each input of your [node](glossary.md#node) is a label and a control: a text field, a slider, a dropdown.

You decide what they say, and which values are allowed.

## Give it a title and limits

Put a `Param` in the type hint, with `Annotated`:

```python
from typing import Annotated

from conductor import NodeRegistry, Param

registry = NodeRegistry()


@registry.node("repeat")
def repeat(text: str, times: Annotated[int, Param(title="How many times", ge=1, le=10)] = 2) -> str:
    """Repeats a text."""
    return text * times


print(repeat("ab"))  # abab
```

Now the editor can show "How many times" instead of `times`, and only numbers from 1 to 10 are allowed.

These are the ones you'll use most:

- `title` and `description` are what people read. Without a title, an editor shows the parameter's name.
- `ge`, `le`, `max_length`, `pattern` and pydantic's other limits say which values are allowed.
- `choices` and `suggestions` offer values to pick from.
- `widget` is the control.

!!! tip
    Do you know pydantic's `Field`? It works here too: `Annotated[int, Field(title="How many times", ge=1, le=10)]` is the same. `Param` adds `widget`, `choices`, `suggestions` and `constant_only`. Types with their own limits, such as `PositiveInt`, work as they are.

!!! warning
    Write a `Param` or a `Field` in the hint, never as the default. `times: int = Field(ge=1)` is refused, because calling your function without `times` would give it the `Field`.

## When a value isn't allowed

Say somebody draws a graph with your node, and sets `times` to 20. This is the [record](glossary.md#graph-record) an editor saves:

```python
from conductor import Graph

drawn = {
    "inputs": {"text": {}},
    "nodes": {"repeat": {"node": "repeat", "inputs": {"text": {"graph_input": "text"}, "times": {"constant": 20}}}},
    "outputs": {"result": {"node": "repeat", "output": "result"}},
}
graph = Graph.compile(drawn, registry)

for problem in graph.problems:
    print(problem.type, problem.loc)  # invalid_value ('nodes', 'repeat', 'inputs', 'times')
    print(problem.msg)  # The graph record gives 'times' a value that isn't valid: Input should be less than or equal to 10. Give it a value of the input's type.
```

Compiling doesn't raise for a mistake like this. It puts a [problem](glossary.md#problem) in `graph.problems`, with the place it's in and a message that says how to fix it. An editor can show it right on the node.

Conductor checks the limits on every value, wherever it comes from, so your function never has to. One that a caller passes raises an `InvalidCallError`. One that comes from another node fails the run.

## Let people choose

Give the values in `choices`:

```python
from conductor import Choice, make_graph


@registry.node("translate")
def translate(
    text: str,
    language: Annotated[str, Param(title="Language", choices=[Choice("da", "Danish"), Choice("en", "English", "British spelling")])] = "en",
) -> str:
    """Translates a text."""
    return f"[{language}] {text}"


print(translate.describe().inputs["language"].model_dump()["choices"])
# ({'id': 'da', 'title': 'Danish', 'description': None}, {'id': 'en', 'title': 'English', 'description': 'British spelling'})
```

A [`Choice`](glossary.md#choice) is:

1. The value your function gets, such as `"en"`.
2. The title people read.
3. A description, if you want one, for the editor to show under the title.

If the values are clear enough without titles, write `choices=["da", "en"]`. Or use the type `Literal["da", "en"]`, which gives the same choices.

!!! note
    A `Literal` can't have `Param(choices=...)` too. For choices with titles, use the plain type, like `str` above.

## Suggest values

Choices are a limit: no other value is allowed.

To offer some values and still take any other, write `suggestions` instead:

```python
@registry.node("connect")
def connect(database: Annotated[str, Param(suggestions=[Choice("pg", "Postgres"), Choice("lite", "SQLite")])]) -> str:
    """Connects to a database."""
    return f"connected to {database}"


print(Graph.compile(make_graph(connect), registry).run_sync({"database": "duckdb"}).outputs)  # {'result': 'connected to duckdb'}
```

`duckdb` isn't one of the suggestions, and it works.

## Settings

Some inputs are settings. The person who draws the graph picks a value, and that's it: it never comes from another node, or from whoever runs the graph.

Say so with `constant_only=True`:

```python
@registry.node("cut")
def cut(text: str, keep: Annotated[int, Param(title="Letters to keep", constant_only=True)] = 3) -> str:
    """Keeps the first letters of a text."""
    return text[:keep]


print(cut.describe().inputs["keep"].constant_only)  # True

wired = Graph.compile(make_graph(cut, inputs={"keep": "cut.keep"}), registry)
print([problem.type for problem in wired.problems])  # ['input_takes_only_a_constant']
```

The editor can then show `keep` as a setting, with nothing to connect to it. And a graph that connects something to it anyway, or makes it an input of the graph, gets a problem.

## Widgets

A [widget](glossary.md#widget) is the control itself. Often you don't need one: the editor picks a control from the type, such as a text field for a `str`.

Give one when the type doesn't say enough. A `str` can be one line, or a whole letter:

```python
from conductor.widgets import Textarea


@registry.node("send-letter")
def send_letter(
    to: str,
    letter: Annotated[str, Param(title="Letter", widget=Textarea())],
) -> str:
    """Sends a letter."""
    return f"sent {len(letter)} letters to {to}"


print([port.widget for port in send_letter.describe().inputs.values()])  # [None, {'type': 'textarea', 'rows': 4}]
```

Pass an instance, `Textarea()`, and not the class.

These come with conductor, in `conductor.widgets`: `TextInput`, `Textarea`, `Dropdown`, `NumberInput`, `Slider`, `Switch`, `DatePicker`, `FileUpload` and `ListInput`. What each one is for, and its settings, is in `python -m conductor.about conductor-widgets`.

!!! tip
    A `Dropdown` shows the input's own `choices`, so you don't give it any: `Param(choices=["da", "en"], widget=Dropdown())`.

### Make your own

Does your editor have a control that conductor doesn't know? Make a widget for it:

```python
from typing import Literal

from conductor.widgets import Widget


class EntityDropdown(Widget):
    type: Literal["entity-dropdown"] = "entity-dropdown"
    entity_kind: str = ""


print(EntityDropdown(entity_kind="customer").model_dump(mode="json"))
# {'type': 'entity-dropdown', 'entity_kind': 'customer'}
```

Conductor sends this JSON to your editor and never reads it. The component in your frontend that draws the control does.

!!! note
    The fields have to be something pydantic can write as JSON. If one isn't, such as a client object, you get an error as soon as the class is defined.

## The fine print

- An argument an input doesn't use, such as `alias` or `examples`, is refused.
- You can put one `Param` on top of another, for example when you use a shared type and want another title. The later one wins.
- A host can show your nodes [in its own words](OVERVIEW.md#in-your-own-words), for example in another language.

The rules are in `python -m conductor.about the-node-contract` and `python -m conductor.about types`.

## Recap

- `Annotated[int, Param(title=..., ge=1, le=10)]` gives an input a title and limits.
- A value in the graph that isn't allowed is a problem in `graph.problems`, before anything runs.
- `choices` limits the values, and `suggestions` only offers them.
- `constant_only=True` makes an input a setting.
- Add a `widget` only when the type doesn't say enough.

Next: [Types](nodes-types.md).
