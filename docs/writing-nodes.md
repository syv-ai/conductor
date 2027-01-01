# Writing nodes for others

This page is for you if you write nodes that other people put in their graphs, in a package or in your own editor. The application that runs the graphs is called the host.

You don't need to know conductor yet. We start with one node, and add one idea at a time. The blocks on this page run in order, as one script, and the comment after a `print` is what it prints.

The full rules are in the reference that ships with the package. `python -m conductor.about` prints all of it, and `python -m conductor.about <section>` the part a section below names.

If a coding agent writes nodes with you, `uvx library-skills` (with `--claude` for Claude Code) offers to link the `conductor-add-node` skill from the installed package into your project.

## Your first node

A node is a Python function with `@node` on top. Its type hints are its interface. This one takes a text and returns a text:

```python
from conductor import Graph, NodeRegistry, make_graph

registry = NodeRegistry()


@registry.node("shout")
def shout(text: str) -> str:
    """Writes a text in capitals."""
    return text.upper() + "!"


print(shout("hello"))  # HELLO!
```

The node is still your function, so you can call it, and that is its unit test. The registry is the set of nodes that graphs may use. `"shout"` is the node's id, which a stored graph names it by.

In an editor, a person reads the node's title and description. The title is the id written out, here "Shout", and the description is the first paragraph of the docstring. An `Args:` section in Google's style describes the inputs:

```python
from typing import Annotated

from pydantic import Field


@registry.node("cut-text")
def cut_text(text: str, n: Annotated[int, Field(gt=0)] = 3) -> str:
    """Keeps the first letters of a text.

    Args:
        text: The text to cut.
        n: How many letters to keep.
    """
    return text[:n]


print(cut_text.describe().inputs["n"].description)  # How many letters to keep.
```

Or write the descriptions in the code, as when the docstring is written for developers. It is one or the other for each node: with a `description=` on the decorator, or on the `Param` or `Field` of any input, nothing is read from the docstring. A shared alias with a description, such as `Name = Annotated[str, Field(description="A person's name")]`, is in the code too, so using it on one input turns the docstring off for the whole node. Use the code too if you run Python with `-OO`, which takes docstrings away. An output is always described in its own `Param`. `title=` can be given either way:

```python
@registry.node("fetch-page", title="Get a web page", description="Gets the text of a web page.")
def fetch_page(url: str) -> str:
    """Fetches ``url`` with the shared client. A redirect is followed once."""
    return f"the text of {url}"


print(registry["shout"].title, "-", registry["shout"].description)            # Shout - Writes a text in capitals.
print(registry["fetch-page"].title, "-", registry["fetch-page"].description)  # Get a web page - Gets the text of a web page.
```

To run the node, put it in a graph:

```python
graph = Graph.compile(make_graph(shout), registry)
run = graph.run_sync({"text": "hello"})
print(run.outputs)  # {'result': 'HELLO!'}
```

`make_graph` writes a graph from Python. Usually a person draws it in an editor and it reaches the host as JSON. `Graph.compile` checks the graph against your registry, and `graph.run_sync` runs it. In code that runs on an event loop, such as an `async def` route, write `await graph.run(...)` instead. It takes the same arguments.

Nothing in the graph gives `text` a value, so `text` becomes an input of the graph, and you pass it to `run_sync`. The function's one return value is an output called `result`. No other node reads it, so it is what the graph returns.

## Wiring nodes together

Give `make_graph` two nodes and it wires them in a row. Each node takes its input from the output of the node before it:

```python
@registry.node("count-letters")
def count_letters(text: str) -> int:
    """Counts the letters in a text."""
    return sum(char.isalpha() for char in text)


run = Graph.compile(make_graph(shout, count_letters), registry).run_sync({"text": "hi there"})
print(run.results["shout"])  # {'result': 'HI THERE!'}
print(run.outputs)           # {'result': 7}
```

`run.outputs` is what the graph returns. `run.results` has the outputs of every node, by node id and then by output name, and those of a node inside a [subgraph](subgraphs.md#finding-what-happened-inside) by its path. Reading `run.outputs` of a run that isn't complete raises `RunError`, which says why, and `run.results` works on any run. `run.outputs_to_json()` and `run.results_to_json()` write them as JSON text, each value by its type.

You can also say exactly how a graph is wired. Each place in it is written `"node.name"`:

- `edges=[("shout.result", "count-letters.text")]` lists the edges.
- `constants={"shout.text": "hey"}` gives an input a fixed value, the same on every run.
- `defaults={"shout.text": "hey"}` makes an input a graph input, with a value the caller may change.
- `inputs={"mark": "shout.mark"}` makes an input a graph input of that name. An input with a default is one only when it is named here or in `defaults`, and it keeps its default.

```python
fixed = Graph.compile(make_graph(shout, constants={"shout.text": "hey"}), registry)
print(fixed.run_sync().outputs)  # {'result': 'HEY!'}

flexible = Graph.compile(make_graph(shout, defaults={"shout.text": "hey"}), registry)
print(flexible.run_sync().outputs)           # {'result': 'HEY!'}
print(flexible.run_sync({"text": "yo"}).outputs)  # {'result': 'YO!'}
```

`make_graph` only writes the graph. It raises when it can't, for example for a place that isn't written `"node.name"`. Every other fault is reported when the graph is compiled, in `graph.problems`. The one that can come from either is a [hook](#inputs-and-outputs-that-a-constant-decides) that fails: `make_graph` raises the problem where it needs the ports, to draw a chain or to name outputs after a subgraph. [What a person sees](#what-a-person-sees) shows one. The full rules of `make_graph` are in `python -m conductor.about writing-a-graph-in-python`.

## A registry of your own

When you share nodes, keep them in a registry of their own. Its `category`, `tags` and `extra` become the defaults of every node you add to it:

```python
from typing import Annotated

from conductor import Param

text_nodes = NodeRegistry(category="text", tags=["acme"])


@text_nodes.node("repeat", extra={"docs_url": "https://example.com/repeat"})
def repeat(text: str, times: Annotated[int, Param(title="Times", ge=1, le=10)] = 2) -> str:
    """Repeats a text."""
    return text * times


print(repeat("ab"))  # abab
```

The host adds your registry to its own, and your nodes are copied in with your defaults:

```python
host = NodeRegistry()
host.add_subregistry(text_nodes)

print(host["repeat"].category, host["repeat"].tags)  # text ('acme',)
```

If the host already has a node with one of your ids, `add_subregistry` raises. `extra` is your own JSON about a node. Conductor keeps it and shows it to the host, but never reads it. A value JSON doesn't have, such as a tuple or a date, is refused where the node or the registry is declared, as is an argument of the wrong type, such as `tags="text"` for `tags=["text"]` ([`invalid_declaration_argument`](problems.md#invalid_declaration_argument)).

## What a person sees

An editor shows each input with a label and a control. You describe them with `Param`, inside `Annotated`, as `times` does above:

- `title` and `description` are what a person reads. Without a title, the title is `None`, and an editor shows the parameter's name.
- `widget` is the control to edit the value with. [Widgets](#widgets) below lists them.
- `ge`, `le`, `max_length`, `pattern` and pydantic's other limits say which values are allowed.

Conductor checks the limits on every value a graph sets and every value a caller passes. Here is a graph, the way an editor saves it, that sets `times` to 20:

```python
drawn = {
    "inputs": {"text": {}},
    "nodes": {"repeat": {"node": "repeat", "inputs": {"text": {"graph_input": "text"}, "times": {"constant": 20}}}},
    "outputs": {"result": {"node": "repeat", "output": "result"}},
}
graph = Graph.compile(drawn, host)

for problem in graph.problems:
    print(problem.loc, problem.type)
# ('nodes', 'repeat', 'inputs', 'times') invalid_value
```

Compiling doesn't raise for a fault like this. It reports it in `graph.problems`, which is where every fault in a graph is found. `make_graph(repeat, constants={"repeat.times": 20})` gives the same problem.

Pydantic's `Field` works here too: `Annotated[int, Field(title="Times", ge=1, le=10)]` is the same as the `Param` above. `Param` has what `Field` lacks: `widget`, `choices`, `suggestions` and `constant_only`. Write either one in the hint, never as the default: `times: int = Field(ge=1)` is refused, since a call of your function without `times` would get the `Field`. An argument an input doesn't take, such as `alias` or `examples`, is refused too. Types that carry their own limits, such as `PositiveInt`, work as they are. `Param`s can be stacked, as when you wrap an alias again, and the later one wins. The details are in `python -m conductor.about the-node-contract` and `python -m conductor.about types`.

### Settings fixed when the graph is drawn

Some inputs are settings. The graph's author picks a value when they draw the graph, and it never comes from another node or from the caller. Mark such an input `constant_only=True`:

```python
from conductor import node


@node("cut")
def cut(text: str, keep: Annotated[int, Param(title="Letters kept", constant_only=True)] = 3) -> str:
    """Keeps the first letters of a text."""
    return text[:keep]


print([port.constant_only for port in cut.describe().inputs.values()])  # [False, True]
```

An editor then offers no edge for `keep`. A graph that wires an edge to it, or makes it a graph input, gets the problem `input_takes_only_a_constant` when it is compiled.

`@node` makes a node without adding it to a registry, and `registry.add(cut)` adds it later. `cut.describe()` is the node as an editor's palette shows it, and `registry.describe()` is the whole palette. Both are pydantic models, so `model_dump(mode="json")` gives you their JSON. A registry is a mapping from id to node, so `for id, node in registry.items()` goes through them.

### Widgets

A widget is optional. Without one, the host's editor picks a control from the input's type, such as a line of text for a `str`. So give a widget only where it says more than the type: a `str` might be one line, a text box or a dropdown. Many inputs need none, since they get their value from an edge or a constant.

These widgets ship in `conductor.widgets`: `TextInput`, `Textarea`, `Dropdown`, `NumberInput`, `Slider`, `Switch`, `DatePicker`, `FileUpload` and `ListInput`. Pass an instance, `widget=Textarea()`, not the class. A `Dropdown` has no choices of its own. It shows the input's choices, which you give with `Param(choices=[...])` on a plain type such as `str`:

```python
from conductor import Choice
from conductor.widgets import Dropdown, Textarea


@node("translate")
def translate(
    text: Annotated[str, Param(title="Text", widget=Textarea())],
    language: Annotated[
        str,
        Param(
            title="Language",
            choices=[Choice("da", "Danish"), Choice("en", "English", "British spelling")],
            widget=Dropdown(),
        ),
    ] = "en",
) -> str:
    """Translates a text."""
    return f"[{language}] {text}"


print([port.widget for port in translate.describe().inputs.values()])  # [{'type': 'textarea', 'rows': 4}, {'type': 'dropdown'}]
print(translate.describe().inputs["language"].model_dump()["choices"])
# ({'id': 'da', 'title': 'Danish', 'description': None}, {'id': 'en', 'title': 'English', 'description': 'British spelling'})
```

`Choice("en", "English")` is the value the input gets, its `id`, and then the `title` a person reads. A third text is its `description`, for the editor to show under the title. Without titles, write `Param(choices=["da", "en"])`, or type the input `Literal["da", "en"]`, which gives the same choices and the same `enum` in its JSON schema. A `Literal` takes no `Param(choices=)`, so titled choices always go on the plain type.

Choices limit an input. To propose values and still take any other, write `suggestions=` in place of `choices=`, in the same way. An editor shows them beside a text box:

```python
@registry.node("connect")
def connect(database: Annotated[str, Param(suggestions=[Choice("pg", "Postgres"), Choice("lite", "SQLite")])]) -> str:
    """Connects to a database."""
    return f"connected to {database}"


print(Graph.compile(make_graph(connect), registry).run_sync({"database": "duckdb"}).outputs)  # {'result': 'connected to duckdb'}
```

`describe()` gives each widget as the JSON the editor gets. What each widget is for, and its settings, is in `python -m conductor.about conductor-widgets`.

Conductor passes a widget on to the editor without reading it. So for a control of your own, subclass `Widget`, next to the component in your frontend that draws it:

```python
from typing import Literal

from conductor.widgets import Widget


class EntityDropdown(Widget):
    type: Literal["entity-dropdown"] = "entity-dropdown"
    entity_kind: str = ""


print(EntityDropdown(entity_kind="customer").model_dump(mode="json"))
# {'type': 'entity-dropdown', 'entity_kind': 'customer'}
```

Its fields are sent as JSON. One pydantic can't write, such as a client object, raises an error as soon as the class is defined.

## Types

An input or an output can have any type pydantic can check and write as JSON: `str`, `int`, `float`, `bool`, `date`, `bytes`, a pydantic model, a dataclass. A date is given as its ISO text, `"2026-01-02"`, and never as a number: `"20260102"` is refused. JSON has no bytes, so a caller sends a file's contents as base64 text, standard or URL-safe, and a saved run keeps them URL-safe: read those with `base64.urlsafe_b64decode`, since `b64decode` silently drops `-` and `_`. A pydantic model with a `bytes` field builds its `model_config` from `conductor.JSON_CONFIG`, as `ConfigDict(**JSON_CONFIG, ...)`.

A pydantic model is the usual way to pass a value with fields of your own. Write the class, and it is a type:

```python
from pydantic import BaseModel


class Address(BaseModel):
    street: str
    city: str


@registry.node("city")
def city(address: Address) -> str:
    """Picks the city out of an address."""
    return address.city


print(city(Address(street="Nørregade 1", city="Aarhus")))  # Aarhus
print(city.describe().inputs["address"].type)                       # Address
```

The same goes for a dataclass and an enum, and for a class from a library. An editor knows the type by the class's name, and a person reads the name written out: `DeliveryAddress` is titled "Delivery address". A node never changes a value it is given, of any type, since every node that reads it gets the same object. It makes a new one with `model_copy(update=...)` or `dataclasses.replace`.

Name the class you return, or a union with a discriminator: a saved run keeps what the port's type writes as JSON, so a subclass comes back as its parent, and a private attribute or an excluded field is gone. A model must also read back its own JSON, which one with a computed field and `extra="forbid"` can't. A model or a dataclass with no fields says nothing of its values, so it needs an `@host_type`.

`@host_type` gives a class another id and title. Use it when a person should read other words, when two of your classes have one name, or when stored graphs name the type and the class may be renamed later:

```python
from conductor import host_type


@host_type("invoice", title="Invoice from a supplier")
class SupplierInvoice(BaseModel):
    amount: int


@registry.node("amount-of")
def amount_of(invoice: SupplierInvoice) -> int:
    """Reads the amount of an invoice."""
    return invoice.amount


print(amount_of.describe().inputs["invoice"].type)  # invoice
```

Put `@host_type` above `@dataclass` when there is one. For a library's class that you can't decorate, call it: `host_type("http-status", title="HTTP status")(http.HTTPStatus)`. A subclass doesn't inherit it. Declare a class once, before the first node that uses it, or `@host_type` is refused (`type_declared_too_late`). A class that isn't a model, a dataclass or an enum but that pydantic can check, such as a subclass of `str`, needs an `@host_type`. Without one, the node that uses it fails with `type_not_named`, and the message gives the line to paste.

Pydantic can't check every class. A plain class of your own, or one from a library, such as `httpx.URL`, is refused with `type_not_supported_by_pydantic`, with `@host_type` or without. Make your own class a model or a dataclass. Put a library's class in a model of your own, on a field that says how a value is checked and how it is written:

```python
from typing import Annotated

import httpx
from pydantic import BaseModel, PlainSerializer, PlainValidator


class Link(BaseModel):
    url: Annotated[
        httpx.URL,
        PlainValidator(httpx.URL, json_schema_input_type=str),
        PlainSerializer(str, return_type=str),
    ]


@registry.node("link")
def link(text: str) -> Link:
    """Reads a link."""
    return Link(url=httpx.URL(text.strip()))


@registry.node("host-of")
def host_of(link: Link) -> str:
    """Gives the host of a link."""
    return link.url.host


run = Graph.compile(make_graph(link, host_of), registry).run_sync({"text": "https://a.dk/b "})
print(run.outputs)  # {'result': 'a.dk'}
```

The function in `PlainValidator` gets a value of the class as well as its JSON, as `httpx.URL` takes both. `json_schema_input_type` says what the JSON is, so an editor can show a field for it.

Conductor's own types already have titles: `str` is "Text" and `int` is "Whole number". So have pydantic's own types and the standard library's classes pydantic checks, such as `HttpUrl`, `EmailStr`, `AwareDatetime` and `pathlib.Path`. To give one of conductor's an id of your own, declare a subclass, such as `@host_type("web", title="Web")` above `class Web(HttpUrl)`. More on types, and why `@host_type` is a decorator and not a base class, is in `python -m conductor.about types`.

A host may show nodes, types and categories [in its own words](OVERVIEW.md#in-your-own-words), as in another language.

A few types mean something special:

- `X | None` takes `None`. An input gets `None` only if its type says so. Otherwise the call is left out when that input would be `None`: the node isn't called, its outputs are `None` too, and `run.left_out` lists the call. `graph.outputs` describes a graph output that may be `None` for that reason as an `X | None` one, so a host needn't look upstream.
- `Series[X]` is many values of `X`. To your function it is a plain list. [One or many](#one-or-many) shows what it does.
- `Table[R]` is a whole table, as one value.
- `Column[R]` is the name of a column of `Table[R]`. [The name of a column](#the-name-of-a-column) shows what it does.
- `list[X]` is one value that happens to be a list.

### Large values

A run keeps every value: the graph's inputs, and every output of every node. Each save writes them all as JSON, where `bytes` take a third more room. So a file of 10 MB that goes through five nodes, each of which returns it changed, is a saved run of 80 MB, written anew at each checkpoint.

Keep a large value in a storage of your own, and pass a small one that says where it is:

```python
import hashlib
from dataclasses import dataclass

storage: dict[str, bytes] = {}  # stands in for your storage


@dataclass
class Photo:
    key: str


def store_photo(data: bytes) -> Photo:
    key = hashlib.sha256(data).hexdigest()
    storage[key] = data
    return Photo(key)


@registry.node("mirror")
def mirror(photo: Photo) -> Photo:
    """Mirrors a photo."""
    return store_photo(storage[photo.key][::-1])


run = Graph.compile(make_graph(mirror), registry).run_sync({"photo": store_photo(b"abc" * 1_000_000)})
print(len(run.to_json()) < 1000)  # True
```

The key is made from the photo's content, so a photo that changes gets a new key. With the old one, a later run would [reuse](OVERVIEW.md#running-again) the call, since conductor sees only the key.

### A table

A `TypedDict` names a table's columns. To your function, the table is a `polars.DataFrame`:

```python
import io
from typing import TypedDict

import polars as pl

from conductor import Table


class Contact(TypedDict):
    name: str
    email: str | None


@registry.node("contacts")
def contacts(csv: str) -> Table[Contact]:
    """Reads contacts from a CSV text."""
    return pl.read_csv(io.StringIO(csv))


@registry.node("reachable")
def reachable(contacts: Table[Contact]) -> Table[Contact]:
    """Keeps the contacts that have an email."""
    return contacts.filter(pl.col("email").is_not_null())


run = Graph.compile(make_graph(contacts, reachable), registry).run_sync({"csv": "name,email,phone\nIda,ida@a.dk,1234\nBo,,5678\n"})
reached = run.outputs["result"]
assert isinstance(reached, pl.DataFrame)  # narrow an output before using it: python -m conductor.about running
print(reached.to_dicts())  # [{'name': 'Ida', 'email': 'ida@a.dk'}]
```

The CSV had a `phone` column, which `Contact` doesn't name, so it was dropped. A `Table[Contact]` always has exactly the columns `Contact` names. A missing column is refused, and a column may hold `None` only if its type says `| None`, as `email` does.

A node that passes on columns it doesn't know declares a bare `Table`. A node may also return a table as a list of rows, such as `[{"name": "Ida", "email": None}]`. A column has one type, so a cell may change its type only when its value stays equal: `1` beside `2.5` becomes `1.0`, and `1` beside `"x"` is refused. A cell may have at most 20 lists and objects inside one another.

### A text or a number of your own

A subclass of `str`, `int` or another builtin needs an `@host_type`, which also says that it is checked as the builtin:

```python
@host_type("email", title="Email")
class Email(str):
    pass


@node("domain")
def domain(email: Annotated[Email, Param(max_length=254)]) -> str:
    """Gives the part of an email after the @."""
    return email.partition("@")[2]


print(domain(Email("ida@a.dk")))        # a.dk
print(domain.describe().inputs["email"].type)  # email
```

A value is checked as the builtin and then turned into your class, so a check you write in `__new__` runs. A class that needs another way to be checked or written as JSON can define `__get_pydantic_core_schema__`, and `@host_type` leaves that alone. That schema must take a value of your class itself, not only its JSON form, since what a node returns is checked by it.

### A type that takes another

An edge joins an output to an input of the same class, or of a parent class. A `Celsius` is not a `Temperature`, so an edge from one to the other is refused, with `type_mismatch`. Adding `accepts=[Celsius]` to `Temperature` allows it:

```python
from pydantic import ConfigDict


class Celsius(BaseModel):
    degrees: float


@host_type("temperature", title="Temperature", accepts=[Celsius])
class Temperature(BaseModel):
    model_config = ConfigDict(from_attributes=True)  # from_attributes reads a Celsius by its attributes
    degrees: float


@registry.node("measure")
def measure() -> Celsius:
    """Measures the temperature."""
    return Celsius(degrees=21.5)


@registry.node("report")
def report(temperature: Temperature) -> str:
    """Says how warm it is."""
    return f"{temperature.degrees} degrees"


print(Graph.compile(make_graph(measure, report), registry).run_sync().outputs)  # {'result': '21.5 degrees'}
```

`accepts` only allows the edge. Your class still has to read the value itself, and here `from_attributes` does that.

## One or many

Nodes often work on many things: the lines of a letter, the rows of a file. You don't write the loop. Return a `Series`, and a node that takes one value of it runs once per item:

```python
from dataclasses import dataclass

from conductor import Series


@dataclass
class Letter:
    sender: str
    lines: Series[str]


@registry.node("open")
def open_letter(text: str) -> Letter:
    """Reads a letter: who sent it, and its lines."""
    sender, *lines = text.splitlines()
    return Letter(sender=sender, lines=lines)


@registry.node("tag")
def tag(line: str, sender: str) -> str:
    """Puts the sender in front of a line."""
    return f"{sender}: {line}"


@registry.node("count")
def count(texts: Series[str]) -> int:
    """Counts the texts it is given."""
    return len(texts)


letter = make_graph(open_letter, tag, count, edges=[("open.lines", "tag.line"), ("open.sender", "tag.sender"), ("tag.result", "count.texts")])
run = Graph.compile(letter, registry).run_sync({"text": "Ida\nhello\nsee you"})
print(run.results["tag"]["result"])  # ['Ida: hello', 'Ida: see you']
print(run.outputs)                   # {'result': 2}
```

`open` returns a dataclass, which gives it two outputs, `sender` and `lines`. [Several outputs](#several-outputs-and-branches) says more about that. Here is what happened:

- `open.lines` is a `Series`, and `tag` takes one line, so `tag` ran once per line, one line at a time. To call it for several at once, give it a [`concurrency`](#several-calls-at-once). Every node after `tag` would run once per line too.
- `count` takes a `Series`, so it collects the lines. It ran once, with all the tagged lines as a list, in order.
- `open.sender` is one value, not one per line, so every call of `tag` got the same sender.

A table never starts a loop by itself. To go through a table one row at a time, return `Series[R]`, with `R` a `TypedDict`. [A node for any type](#a-node-for-any-type) has a node that does this for any table, and `syv-conductor-nodes` ships one, Split.

### A Series input collects only the loops it is outside

`count` collected the lines because it sits outside the loop over them. A node inside the loop can't. Below, `compare` takes one `line`, so it runs once per line. Its `others` input is wired to `shout`, which runs in the same loop, so each call could only get the shouted version of its own line: one value, never a list. Compiling refuses it, with `type_mismatch_series_given_one_value`. If `compare` needs only its own line's shout, declare `others: str`.

To give every call all the lines, collect them first, in a node that sits outside the loop, and wire that list in. The Collect node of the companion package `syv-conductor-nodes` does exactly that:

```python
from conductor_nodes.series import collect

registry.add(collect)


@registry.node("compare")
def compare(line: str, others: Series[str]) -> str:
    """Says how many texts a line is compared with."""
    return f"{line} against {len(others)}"


own = make_graph(open_letter, shout, compare, edges=[("open.lines", "shout.text"), ("open.lines", "compare.line"), ("shout.result", "compare.others")])
print([problem.type for problem in Graph.compile(own, registry).problems])  # ['type_mismatch_series_given_one_value']

every = make_graph(
    open_letter, shout, collect, compare,
    edges=[("open.lines", "shout.text"), ("shout.result", "series-collect.values"), ("open.lines", "compare.line"), ("series-collect.result", "compare.others")],
)
print(Graph.compile(every, registry).run_sync({"text": "Ida\nhello\nsee you"}).results["compare"]["result"])  # ['hello against 2', 'see you against 2']
```

`series-collect` takes nothing but a `Series`, so it is outside the loop. It runs once and returns every shouted line as one list, and each call of `compare` gets that same list.

This is what lets a graph mean the same for one letter as for many. Put a node in front that returns a `Series` of letters, or use the whole graph inside another graph (a [subgraph](subgraphs.md)), and each loop in it still collects only its own items.

A subgraph puts every node inside it inside its node's loops. So a `Series` input inside a subgraph wired to a node the subgraph calls once gets one value per call, and is refused: when the subgraph's own record is compiled, and wherever the subgraph is used.

An item that is `None` is left out of a `Series[X]` input, and `Series[X | None]` keeps it. With no items at all, the input is an empty list and your node is still called. The full rules for loops and collecting are in `python -m conductor.about one-or-many`.

## Several outputs, and branches

Return a dataclass to give a node several outputs, one per field. An output whose default is `SKIPPED` is a branch, a way the value can go. On each call the node gives a value to at most one of its branches, and the others stay `SKIPPED`. A node wired to a skipped branch is skipped, and so is every node after it:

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
print(graph.run_sync({"amount": 5000}).results["notify"])  # {'result': 'told the manager about 5000'}
print(graph.run_sync({"amount": 5}).results["notify"])     # {'result': None}
```

For 5, `route` gave `small` the value, so `notify` was skipped. A skipped node's outputs show as `None` in `run.results` and `run.outputs`.

`graph.outputs` is `notify`'s `result` alone. `make_graph` makes graph outputs only of the nodes no edge leaves, and an edge leaves `route`, so `route.small` is no output of the graph, though nothing reads it. To return it, name it: `outputs={"small": "route.small"}`.

Since a call never gives two branches of one node a value, both may be wired into one input. That input gets the value of whichever branch has it. If you join only some of a node's branches, the joined node is skipped when a call takes another, and `graph.outputs` says so with `"required": false` and no `default`. That goes for a node with a single branch too, which not every call takes. With every branch joined, the output is required, though a call that gives none of its branches a value still skips the joined node: no type says that it may.

`SKIPPED` means a way not taken, and `None` means no value. So an output that may be missing beside other outputs, like a phone number an extractor didn't find, isn't a branch. Type it `str | None` and return `None`. A branch returned as `None` was still taken. Two branches that both get a value fail the call with `invalid_output`, and so does `SKIPPED` for one output that isn't a branch. A person's answer is held to the same rules. `return SKIPPED` in place of the whole return is fine on any node, and skips every output. Two independent ways to go are two nodes, since a node has one set of branches.

A dataclass lists a node's outputs only as the return type itself. Anywhere else, on an input or as in `-> list[Coordinate]`, a dataclass is a type, one value like `Address` above. To return one as one value too, declare it with `@host_type`, or make it a pydantic model. The node then has one output, `result`, and passes the whole value on. An edge can still read one field of it:

```python
@host_type("coordinate", title="Coordinate")
@dataclass
class Coordinate:
    lat: float
    lon: float


@registry.node("locate")
def locate(city: str) -> Coordinate:
    """Finds where a city is."""
    return Coordinate(lat=56.16, lon=10.2)


@registry.node("hemisphere")
def hemisphere(lat: float) -> str:
    """Says which half of the world a latitude is in."""
    return "north" if lat >= 0 else "south"


print(list(locate.describe().outputs))  # ['result']
graph = Graph.compile(make_graph(locate, hemisphere, edges=[("locate.result.lat", "hemisphere.lat")]), registry)
print(graph.run_sync({"city": "Aarhus"}).outputs)  # {'result': 'north'}
```

Such a value's fields aren't branches. `SKIPPED` inside a returned value has no JSON form: the run can't be saved (`run_unwritable`), and an edge that reads that field fails the node it feeds (`invalid_edge_value_field_skipped`).

## A node for any type

Some nodes don't care what type a value is. They pass it on, or take it apart. Write the type as a type variable, and the node takes whatever type arrives:

```python
@registry.node("keep")
def keep[T](value: T) -> T:
    """Passes a value on as it is."""
    return value


graph = Graph.compile(make_graph(route, keep, notify, edges=[("route.large", "keep.value"), ("keep.result", "notify.amount")]), registry)
print(graph.describe().nodes["keep"].outputs["result"].type)  # int
print(graph.run_sync({"amount": 5000}).outputs)                  # {'result': 'told the manager about 5000'}
```

`route.large` is an `int`, so in this graph `keep` takes an `int` and returns one. That is why `notify.amount` may be wired to it. Conductor checks what the node returns against the type that arrived.

A type variable can sit inside another type. This node takes a table or a list, and returns its rows or items as a `Series`:

```python
from typing import cast


@registry.node("each")
def each[T](value: Table[T] | list[T]) -> Series[T]:
    """Gives the rows of a table, or the items of a list, one at a time."""
    return cast("list[T]", value)  # conductor reads a table returned for a Series as its rows; the cast is for the type checker


graph = Graph.compile(make_graph(contacts, each, shout, edges=[("contacts.result", "each.value"), ("each.result.name", "shout.text")]), registry)
print(graph.run_sync({"csv": "name,email\nIda,ida@a.dk\nBo,\n"}).outputs)  # {'result': ['IDA!', 'BO!']}
```

A `Table[Contact]` arrived, so `T` is `Contact`. That is why the edge may name one field of each row: `each.result.name` is the `name` of each contact. Wired to a `list[int]`, the same node returns a `Series[int]`.

A dataclass of outputs can take a type variable too:

```python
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

Here no edge reaches `value`, so nothing says what `T` is, and the caller's value is taken as it is.

One graph input may feed several nodes. It then has the type of the input that takes the least, and `T` becomes that type:

```python
@registry.node("double")
def double(number: int) -> int:
    """Doubles a number."""
    return number * 2


both = Graph.compile(make_graph(double, keep, edges=[], inputs={"number": ["double.number", "keep.value"]}, outputs={"kept": "keep.result"}), registry)
print(both.inputs["number"].type, both.outputs["kept"].type)  # int int
```

Each input reads the value by its own type, as it does on an edge. So an `int` and a `float` can share a graph input: it is an `int`, and the `float` gets `2.0` for `2`. An `int` and a `str` can't, since neither takes all the other's values. That is the problem [`graph_input_used_two_ways`](problems.md#graph_input_used_two_ways). The rules are in `python -m conductor.about a-node-for-any-type`.

### The name of a column

A node that sorts a table takes the table and the name of a column. The name has to be one the table has, so give both the same type variable, and write the name as `Column[R]`:

```python
from conductor import Column


@registry.node("sort")
def sort[R](table: Table[R], by: Column[R]) -> Table[R]:
    """Sorts the rows of a table by one column."""
    return table.sort(by)


graph = Graph.compile(make_graph(contacts, sort, constants={"sort.by": "name"}), registry)
print([choice.id for choice in graph.describe().nodes["sort"].inputs["by"].port.choices or ()])  # ['name', 'email']

wrong = Graph.compile(make_graph(contacts, sort, constants={"sort.by": "nmae"}), registry)
print(wrong.problems[0].type)  # invalid_value
print(wrong.problems[0].msg)   # The graph record gives 'by' a value that isn't valid: Input should be 'name' or 'email'. Give it a value of the input's type.
```

A `Table[Contact]` arrived, so `R` is `Contact`, and `Column[R]` is `Literal["name", "email"]`. From then on it is that `Literal` and nothing more: an editor gets the columns as choices, and a graph input that gives the name takes only those. Your function gets a plain `str`. For several columns, write `list[Column[R]]`.

Conductor can only check a name against columns it knows. A bare `Table` names none, and neither does one collected from rows. A table that a graph input gives has the [columns its record declares](OVERVIEW.md#the-type-of-a-graph-input), or else those that one of the inputs it feeds names, as a `Table[Contact]` input does. Where nothing names the columns, `Column[R]` is plain text, and a wrong name fails when your function uses it. To have it checked, name the columns in the return type of the node that makes the table, or on the graph input.

`Column[R]` takes a title from `Param`, but no limits and no `choices`, since its values are its choices already.

## Inputs and outputs that a constant decides

Some inputs or outputs can't be written in a signature, because the graph's author decides them. Say the author types in column names, and the node should have one output per name. A hook says what those outputs are. It is a plain function: its parameters name the inputs it reads, and it returns the name and type of each output:

```python
def outputs_by_name(names: list[str]) -> dict[str, type]:
    return {name: str for name in names}


@registry.node("cells", compute_outputs=outputs_by_name)
def cells(line: str, names: list[str]) -> dict[str, str]:
    """Gives each cell of a CSV line under a name of its own."""
    return dict(zip(names, line.split(",")))


graph = Graph.compile(
    make_graph(cells, constants={"cells.names": ["name", "city"]}),
    registry,
)
print(list(graph.outputs))                   # ['name', 'city']
print(graph.run_sync({"line": "Ida,Aarhus"}).outputs)  # {'name': 'Ida', 'city': 'Aarhus'}
```

The hook is called when the graph is compiled, and by `make_graph`, with the constant given to `names`. So `names` must be a constant: no edge or caller can give it. The node returns its outputs as a dict by name, and its return type says so: `@registry.node` refuses `-> str` on it (`outputs_not_a_mapping`).

`compute_added_inputs=` adds inputs the same way, and the function takes them as `**values`. A hook parameter annotated `type` gets the type arriving on that input instead of its value, and `type_fields(arriving)` gives that type's fields by name. When that type comes from a subgraph, `make_graph` doesn't know it and the hook gets `Any`, so name the outputs that go by it with `outputs=`. A hook that raises doesn't stop compiling: the node gets the problem `compute_hook_failed` with your message if you raised a `NodeError`, or `compute_hook_raised` for any other exception. A host finds the classes a registry's ports use in `registry.types`. One that only a hook gives a port isn't there, so name it with `NodeRegistry(types=[...])`.

Whether a port needs a hook or a type variable is in `python -m conductor.about a-node-for-any-type`, and how a hook works is in `python -m conductor.about hooks`.

## Asking a person

Some nodes need a person to decide. `raise Ask(prompt)` stops that call of the node and asks. `asks=True` on the `@node` says the node may ask, so a host knows before any run which graphs can pause for a person. Without it, `@node` refuses a function whose own body raises `Ask`, and an `Ask` raised from a function the node calls fails the call, both with [`ask_not_declared`](problems.md#ask_not_declared).

Your return type says what the person answers. `-> str` asks for a line of text, `-> bool` for a yes or no, `-> Annotated[str, Param(choices=["ida", "bo"])]` for one of those values, `-> Color` for one of an enum's members, and a dataclass for a form, with one question per field. The type is the node's contract, so fixed choices go on it, and `describe()` shows them before any run. `Ask` carries what only the run knows: choices or suggestions that come from the run's data, and a proposed `default`.

```python
from conductor import Ask


@registry.node("assign", asks=True)
def assign(ticket: str) -> Annotated[str, Param(choices=["ida", "bo"])]:
    """Asks a person who should take a ticket."""
    raise Ask(f"Who takes {ticket}?", default="ida")


run = Graph.compile(make_graph(assign), registry).run_sync({"ticket": "T-1"})
print(run.status)                               # waiting
print(run.waiting[0].questions[0].json_schema)  # {'enum': ['ida', 'bo'], 'type': 'string'}
```

When the choices are data, such as a team that changes from run to run, they come in on an input, and the `Ask` offers them. Each is a value, or a `Choice` with a title and a description:

```python
@registry.node("pick", asks=True)
def pick(ticket: str, team: list[str]) -> str:
    """Asks a person which member of a team takes a ticket."""
    raise Ask(f"Who takes {ticket}?", choices=team)


run = Graph.compile(make_graph(pick), registry).run_sync({"ticket": "T-1", "team": ["ida", "al"]})
print(run.waiting[0].questions[0].json_schema)  # {'enum': ['ida', 'al'], 'type': 'string'}
```

With `suggestions=` in place of `choices=`, the person picks one or writes an answer of their own. That is how an agent asks: it has a few ideas, and the person may have a better one:

```python
class Option(BaseModel):
    label: str
    why: str


@registry.node("ask_person", asks=True)
def ask_person(question: str, options: list[Option]) -> str:
    """Asks a person an agent's question, with the agent's ideas for an answer."""
    raise Ask(question, suggestions=[Choice(option.label, option.label, option.why) for option in options])


run = Graph.compile(make_graph(ask_person), registry).run_sync(
    {"question": "Which database?", "options": [{"label": "Postgres", "why": "One server, SQL"}]}
)
print(run.waiting[0].questions[0].suggestions)  # (Choice(id='Postgres', title='Postgres', description='One server, SQL'),)
print(run.answer(run.waiting[0], "DuckDB").resume_sync().outputs)  # {'result': 'DuckDB'}
```

Return `Series[str]` in place of `str`, and the person may give several. A suggestion is a value the type takes, as a choice is, and an empty list means there are none.

Suggestions you know when you write the node go on the return type, `-> Annotated[str, Param(suggestions=["Postgres", "SQLite"])]`. `-> Literal["Postgres", "SQLite"] | str` takes the same answers, but suggests nothing.

A form works the same way, with `Param(choices=)` or `Param(suggestions=)` on a field. Since a form has several questions, an `Ask`'s `choices`, `suggestions` and `default` are given by output name, for only the outputs they are for. A waiting run can be saved as JSON and answered much later, in another process:

```python
from conductor import Choice, Run


@dataclass
class Review:
    approved: bool
    owner: Annotated[str, Param(choices=[Choice("ida", "Ida B."), Choice("bo", "Bo K.")])]
    note: Annotated[str | None, Param(widget=Textarea())] = None


@registry.node("review", asks=True)
def review(proposal: str) -> Review:
    """Asks a person to review a proposal."""
    raise Ask(f"Review: {proposal}")


graph = Graph.compile(make_graph(review), registry)
run = graph.run_sync({"proposal": "Move the server"})
stored = run.to_json()  # store this, and the person may answer next week

run = Run.from_json(stored, graph)  # later, with the same graph compiled again
(waiting,) = run.waiting
print([question.name for question in waiting.questions])  # ['approved', 'owner', 'note']

run = run.answer(waiting, {"approved": True, "owner": "ida"}).resume_sync()  # keep the run it returns
print(run.outputs)  # {'approved': True, 'owner': 'ida', 'note': None}
```

The answer becomes the node's outputs, and the node isn't called again for that call. `note` has a default, so the answer could leave it out. An answer that doesn't fit its questions is refused before anything runs, with every fault at once: one [`invalid_answer_to_question`](problems.md#invalid_answer_to_question) per wrong answer, whose `ctx.errors` has pydantic's types or conductor's (`bool_type`, `not_a_choice`), one [`missing_answer`](problems.md#missing_answer) per question left out, and one [`unknown_question`](problems.md#unknown_question) per name that is no question:

```python
from conductor import InvalidCallError

try:
    run = Run.from_json(stored, graph)
    run.answer(run.waiting[0], {"approved": "yes", "owner": "al", "colour": "red"})
except InvalidCallError as refused:
    for problem in refused.problems:
        print(problem.msg)
    # That isn't a valid answer to 'approved': Input should be a valid boolean.
    # That isn't a valid answer to 'owner': the value is not "ida" or "bo".
    # The call asks no question 'colour'. Use the name of a question it asks, or remove 'colour' from the answer.
```

An `Ask` whose prompt isn't text, or whose choices, suggestions or default don't fit, fails the node the same way, with one [`invalid_ask`](problems.md#invalid_ask) that lists every fault.

`Ask` is a `BaseException`, not an `Exception`, so an `except Exception` in your node doesn't catch it by mistake. What each return type asks, and the rules for answers, are in `python -m conductor.about asking-a-person`.

### A follow-up

To ask for a reason only when the answer is no, write a model for each answer, and return one or the other:

```python
class Approve(BaseModel):
    decision: Literal["approve"]


class Reject(BaseModel):
    decision: Literal["reject"]
    reason: Annotated[str, Param(title="Why not?", widget=Textarea())]


@registry.node("decide", asks=True)
def decide(proposal: str) -> Annotated[Approve | Reject, Field(discriminator="decision")]:
    """Asks a person to approve a proposal, or to say why not."""
    raise Ask(f"Approve {proposal}?")


run = Graph.compile(make_graph(decide), registry).run_sync({"proposal": "the new server"})
for reply in run.waiting[0].questions[0].one_of or ():
    print(reply.title, [(field.name, field.title) for field in reply.fields or ()])
# Approve [('decision', None)]
# Reject [('decision', None), ('reason', 'Why not?')]

print(run.answer(run.waiting[0], {"decision": "reject", "reason": "Too dear"}).resume_sync().outputs)
# {'result': Reject(decision='reject', reason='Too dear')}
```

The question's `one_of` describes each model, and its `fields` what to ask for, each as a question is described. So an editor draws the models as a pick, and then the fields of the one that is picked, with the code that draws any question. A required field with one choice, as `decision` here, is filled in and not shown. It is required in `one_of` also when the model gives it a default, since it says which model an answer is. A rejection without a reason is refused. A field may be a union of models too, which is a follow-up inside a follow-up.

An input whose type is a model has `fields` the same way. The same `Param` titles a field and gives it a widget, choices or suggestions. A model in `one_of` has the title of its type, its class's name written out, and `@host_type("reject", title="Turn it down")` above the class gives it another.

The `name` of a model in `one_of` tells it from the others there. It may change when another class of the same name joins the type, so store the answer, which says `decision`, and not the `name`.

When each answer leads to nodes of its own, give each an output that defaults to `SKIPPED` instead. Those are [branches](#several-outputs-and-branches): the person answers one, and the graph goes that way.

### A file

A person's file is stored by the host, and the answer names it. Return a model of your own for what the host knows of a file, and put a `FileUpload` on it:

```python
from conductor.widgets import FileUpload


class Upload(BaseModel):
    id: str
    name: str
    media_type: str


@registry.node("contract", asks=True)
def contract(case: str) -> Annotated[Upload, Param(title="Contract", widget=FileUpload(accept=(".pdf",), max_size_mb=20))]:
    """Asks a person for the contract of a case."""
    raise Ask(f"Upload the contract for {case}")


run = Graph.compile(make_graph(contract), registry).run_sync({"case": "C-7"})
print(run.waiting[0].questions[0].widget)  # {'type': 'file-upload', 'accept': ['.pdf'], 'max_size_mb': 20.0}

answer = {"id": "f-81", "name": "contract.pdf", "media_type": "application/pdf"}
print(run.answer(run.waiting[0], answer).resume_sync().outputs)  # {'result': Upload(id='f-81', name='contract.pdf', media_type='application/pdf')}
```

The editor uploads the file to an address of the host's, gets the id back, and answers with it. A node after this one reads the file by its id, as with a client on the [context](#what-the-host-gives-the-run). For several files, return `Series[Annotated[Upload, ...]]`.

- **`accept` and `max_size_mb` are only for the editor.** Conductor passes them on and never looks at the file. So check its kind and size where it is uploaded.
- **A `Path` as an answer is any text a person sends.** A node that opens it can be made to read any file on the server. Use one only in a program that runs on the person's own machine.
- `bytes` takes a small file as base64, which makes the saved run a third larger than the file.

### Using the answer in another node

The answer is always the outputs of the node that asked. When another node needs it, give the question a node of its own and wire its output on. The asking node doesn't have to ask every time. Here it approves small bills by itself:

```python
class Bill(TypedDict):
    number: str
    amount: int


@registry.node("approval", asks=True)
def approval(bill: Bill) -> bool:
    """Approves a small bill, and asks a person about a large one."""
    if bill["amount"] <= 500:
        return True
    raise Ask(f"Pay {bill['number']}, {bill['amount']} kr.?")


@registry.node("pay")
def pay(bill: Bill, ok: bool) -> str:
    """Pays a bill that is approved, and holds the rest."""
    return f"{'paid' if ok else 'held'} {bill['number']}"


approve_and_pay = make_graph(approval, pay, edges=[("approval.result", "pay.ok")], inputs={"bill": ["approval.bill", "pay.bill"]})
graph = Graph.compile(approve_and_pay, registry)
print(graph.run_sync({"bill": {"number": "B-1", "amount": 100}}).outputs)  # {'result': 'paid B-1'}

run = graph.run_sync({"bill": {"number": "B-2", "amount": 900}})
print({question.name: question.type for question in run.waiting[0].questions})  # {'result': 'bool'}
print(run.answer(run.waiting[0], False).resume_sync().outputs)  # {'result': 'held B-2'}
```

`inputs={"bill": [...]}` gives both nodes one graph input, `bill`. `pay` is called once, with `ok` a real `bool`, so `pay(bill, ok=True)` is its unit test.

To offer the two nodes as one entry in a palette, turn the graph into a node: `registry.subgraph("approve_and_pay", approve_and_pay, description="...")`. The question then waits on `approval`, inside the subgraph. [A graph inside a graph](subgraphs.md) shows how.

## When something fails

Raise `NodeError` for a failure you can explain to a person. The host gets your message as you wrote it, and you choose the `type`:

```python
from conductor import NodeError


@registry.node("parse")
def parse(text: str) -> int:
    """Reads a text as a whole number."""
    if not text.isdigit():
        raise NodeError("The text is not a number.", type="not_a_number")
    return int(text)


run = Graph.compile(make_graph(parse), registry).run_sync({"text": "twelve"})
if run.cause is not None:  # a run that failed, stopped or timed out says why
    print(run.status, run.cause.type, run.cause.msg)  # failed not_a_number The text is not a number.
```

`run.cause` is the problem that ended the run, and `None` when nothing went wrong. For anything the host needs beyond the message, pass `ctx=`, a dict of plain JSON values: text, numbers, `True` and `False`, `None`, and lists and dicts of them. The host reads it as `run.cause.ctx`.

A host that shows people [its own words](OVERVIEW.md#in-your-own-words) gives a sentence for each problem, by its `type`. So it needs a list of yours. Declare each on a `ProblemCatalogue` of your package, as conductor declares its own, and raise it from there. The `type`, the message and the `ctx` are then written once, in the function that declares the kind:

```python
from conductor import ProblemCatalogue

PARSE_PROBLEMS = ProblemCatalogue()


@PARSE_PROBLEMS.problem
def not_a_whole_number(*, text: str) -> str:
    """A text that should be a whole number isn't one.

    Args:
        text: The text.
    """
    return f"'{text}' is not a whole number."


@registry.node("parse-strictly")
def parse_strictly(text: str) -> int:
    """Reads a text as a whole number."""
    if not text.isdigit():
        raise NodeError.from_problem(not_a_whole_number(text=text))
    return int(text)


cause = Graph.compile(make_graph(parse_strictly), registry).run_sync({"text": "twelve"}).cause
assert cause is not None
print(cause.type, dict(cause.ctx))  # not_a_whole_number {'text': 'twelve'}
print([kind.type for kind in PARSE_PROBLEMS])  # ['not_a_whole_number']
```

`NodeError.from_problem` makes the error from the problem, and `ExternalError.from_problem` makes one that is retried. A kind a node raises takes keyword-only parameters alone: conductor fills in the call's `loc`, so a problem with a `loc` of its own is refused with a `TypeError`. A host then joins your catalogue with conductor's, `ProblemCatalogue.joined(PROBLEMS, PARSE_PROBLEMS)`, and words your problems with the others. `syv-conductor-nodes` does the same: `conductor_nodes.PROBLEMS` has every problem its nodes fail with.

Any other exception fails the node too. Its traceback goes to the `conductor` logger, and the host gets a fixed message with only the exception's class name, in `cause.ctx["error"]`. That way a value your node handled never leaks out to the host.

### Retries

Raise `ExternalError`, a kind of `NodeError`, when something outside failed: a timeout, a rate limit, a server error. That is retried, as often as the node's `Policy` says. A bug fails the same way every time, so it is never retried:

```python
from conductor import ExternalError, Policy

attempts: list[str] = []


@registry.node("fetch", policy=Policy(retries=2, retry_delay=0.01))
def fetch(url: str) -> str:
    """Fetches a page from an address."""
    attempts.append(url)
    if len(attempts) < 3:
        raise ExternalError("The server did not answer.")
    return "<html>"


run = Graph.compile(make_graph(fetch), registry).run_sync({"url": "https://example.com"})
print(run.status, len(attempts))  # complete 3
```

The call failed twice and worked the third time. If the service says how long to wait, pass it on: `raise ExternalError("Too many requests.", retry_after=30.0)` makes the next attempt wait 30 seconds in place of the policy's delay. It is still one of the policy's `retries`.

`Policy` has a few more settings:

- `retry_on` lists exception classes of your client to retry as well, as if they were an `ExternalError`.
- `attempt_timeout` gives up on an attempt that takes too long, and the call is tried again if it has `retries` left. An `async def` node is cancelled. A `def` isn't stopped, though: it keeps running on its thread, perhaps beside the next attempt. So give a slow client a timeout of its own too. What an attempt emits after the next has begun is dropped, so don't count what a call costs by its events alone.
- `concurrency` is how many calls of the node may run at once. The next section is about it.

A `Policy` is fixed where the node is declared. To set one per deployment, read the setting there: `Policy(retries=int(os.environ.get("FETCH_RETRIES", "2")))`. A run made from an earlier one doesn't call a node again because its `retries` or its `concurrency` changed. The rules are in `python -m conductor.about versions-and-policies` and `python -m conductor.about retries-and-timeouts`.

### Several calls at once

By default, a run calls a node for one item at a time. A node that waits for something outside, such as a web service, can be called for several at once:

```python
@registry.node("look-up", policy=Policy(concurrency=4))
def look_up(word: str) -> str:
    """Looks a word up in a service."""
    return f"what {word} means"
```

**The number counts the whole process, not one run.** All the runs going on, and all the places a graph uses the node in, together make at most four calls of `look-up` at once. Each server process counts by itself.

Without a `concurrency`, a run takes no notice of the others: a server with ten runs open may call the node ten times at once. To hold it to one, write `Policy(concurrency=1)`.

It counts one node. A quota that several nodes share is yours to keep, such as with a `threading.Semaphore` that each of them enters around its call. The time a call waits for the semaphore counts towards its `attempt_timeout`.

An attempt given up at its `attempt_timeout` counts until its function returns. Don't set `concurrency` on a node whose function runs a graph that uses the same node again, since the inner run would wait for ever.

### A call that must happen once

A node that pays an invoice, or sends a letter, may be called again after it has done its work. These may call it again:

| What happens | What is called again |
|---|---|
| The call raises an `ExternalError`, and the node has `retries` | The same call. The bank may have paid, and only its answer got lost. |
| The call runs past its `attempt_timeout`, and the node has `retries` | The same call, perhaps while the first one still runs. |
| The run failed or timed out, and you `resume` it | A call that failed, or was waiting to be retried. One that ran past its `attempt_timeout` may still be running. |
| The run goes on from its last save, as when another [worker](many-workers.md#a-kill) takes it over: the process died, or it lives and couldn't reach its store until its lease ran out | The calls going on, and those that finished after the save. In a process that lives, the first ones may still be running. |
| You start a run from an earlier one, with `run.again` or `previous=` | A call whose arguments or code changed, one that failed, one whose outcome the earlier run had [dropped](OVERVIEW.md#running-again), and every call of a node you `forget` or with `reuse_when_inputs_match=False`. |
| You start a run with no `previous=` | Every call. |

A call that finished and was saved is never made again in its run. You can't close the gap before the save, so make a second call harmless. Most payment services take an idempotency key, and answer one they have seen with the payment they made:

```python
paid: dict[str, str] = {}  # stands in for the bank, which keeps each payment by its key
answers_lost = ["the first one"]


def ask_bank(key: str, amount: int) -> str:
    receipt = paid.setdefault(key, f"receipt {len(paid) + 1}: {amount} kr.")
    if answers_lost:
        answers_lost.pop()
        raise ExternalError("The bank did not answer.")
    return receipt


@registry.node("pay-invoice", policy=Policy(retries=2, retry_delay=0.01))
def pay_invoice(number: str, amount: int) -> str:
    """Pays an invoice."""
    return ask_bank(key=f"invoice-{number}", amount=amount)


paying = Graph.compile(make_graph(pay_invoice), registry)
print(paying.run_sync({"number": "B-1", "amount": 900}).outputs)  # {'result': 'receipt 1: 900 kr.'}
print(paying.run_sync({"number": "B-1", "amount": 900}).outputs)  # {'result': 'receipt 1: 900 kr.'}
print(len(paid))                                             # 1
```

Make the key from what is paid, here the invoice's number. A key made inside the node, such as a `uuid4()`, is new at each attempt. The run's id is the same at each attempt, but another run of the same invoice has another.

If the service takes no key, write a row of your own before you pay, with the key as its unique id, and what came back after. A call that finds a row with no answer can't know whether the money went, so it doesn't pay: it looks the payment up, or raises [`Ask`](#asking-a-person).

### When one item may fail

One broken photo in an album of a thousand needn't stop the other 999. With `Policy(on_failure="skip")`, a call that has failed for good is skipped, as after a branch not taken, and the run goes on:

```python
from conductor import NodeError


@registry.node("photo-size", policy=Policy(on_failure="skip"))
def photo_size(photo: str) -> int:
    """Measures a photo."""
    if photo.endswith(".txt"):
        raise NodeError(f"{photo} is no photo.", type="not_a_photo")
    return len(photo)


@registry.node("album")
def album(names: str) -> Series[str]:
    """Splits an album into its photos."""
    return names.split()


run = Graph.compile(make_graph(album, photo_size), registry).run_sync({"names": "sea.jpg notes.txt sun.jpg"})
print(run.status, run.outputs)  # complete {'result': [7, None, 7]}

for problem in run.failed_calls:
    print(problem.loc, problem.msg)  # ('photo-size', 1) notes.txt is no photo.
```

**Read `run.failed_calls` after every run of such a graph.** The run is `complete` and has no `cause`, even if every photo failed. The policy takes any exception, so a bug in the node looks the same as a broken photo until you read the problems. A node with failed calls is also logged as a warning.

A node that collects the results gets a list without the failed items. `run.again_sync()` tries the failed calls again and reuses the others. Retries come first, so a call that raises `ExternalError` is skipped only once they are used up. Outside a loop, every node that depends on a failed call is skipped too. Only a call that was made is skipped this way: if calls past their `attempt_timeout` still run and hold every place of the node's `concurrency`, the run ends `failed` with `timeout` after another `attempt_timeout`, and `run.resume_sync()` goes on with the calls behind them.

## A node that runs graphs

A node's function may run another graph inside its call, as an agent offers whole graphs to its model as tools. The node runs each graph with the calls a host makes. Here the run's context (see [What the host gives the run](#what-the-host-gives-the-run)) holds the model the agent talks to and a cancel event, and a scripted model stands in for a real one:

```python
import threading
from collections.abc import Callable
from dataclasses import field
from typing import Any

from conductor import Context, InvalidCallError


@dataclass(frozen=True)
class Session:
    model: Callable[[list[dict[str, Any]]], dict[str, Any]]
    cancel: threading.Event = field(default_factory=threading.Event)


agents = NodeRegistry(context_type=Session)


@agents.node("count_words")
def count_words(text: str) -> int:
    """Counts the words in a text."""
    return len(text.split())


TOOLS = {"count_words": Graph.compile(make_graph(count_words), agents)}
assert all(tool.is_runnable and not tool.asks for tool in TOOLS.values())


def tool_spec(name: str, graph: Graph[Session]) -> dict[str, Any]:
    return {"name": name, "parameters": graph.schemas.inputs_schema()}


ToolName = Annotated[str, Param(choices=[Choice("count_words", "Count words")])]


@agents.node("agent")
def agent(ctx: Context[Session], question: str, tools: Annotated[list[ToolName], Param(constant_only=True)]) -> str:
    """Answers a question with graphs as its tools."""
    messages: list[dict[str, Any]] = [
        {"role": "tools", "content": [tool_spec(name, TOOLS[name]) for name in tools]},
        {"role": "user", "content": question},
    ]
    while "tool" in (reply := ctx.model(messages)):
        try:
            run = TOOLS[reply["tool"]].run_sync(reply["arguments"], context=ctx, cancel=ctx.cancel, timeout=30)
        except InvalidCallError as error:
            result: object = {"problems": [problem.model_dump(mode="json") for problem in error.problems]}
        else:
            result = run.outputs if run.cause is None else {"problem": run.cause.model_dump(mode="json")}
        messages.append({"role": "tool", "content": result})
    return str(reply["answer"])


def scripted(messages: list[dict[str, Any]]) -> dict[str, Any]:
    last = messages[-1]
    if last["role"] == "user":
        return {"tool": "count_words", "arguments": {"words": last["content"]}}
    if "problems" in last["content"]:
        print([problem["type"] for problem in last["content"]["problems"]])  # ['unknown_graph_input', 'missing_input']
        return {"tool": "count_words", "arguments": {"text": messages[1]["content"]}}
    return {"answer": f"It has {last['content']['result']} words."}


answered = Graph.compile(make_graph(agent, constants={"agent.tools": ["count_words"]}), agents)
session = Session(scripted)
print(answered.run_sync({"question": "How many words is this?"}, context=session, cancel=session.cancel).outputs)  # {'result': 'It has 5 words.'}
```

The tool graphs are compiled once, outside the function, and the agent offers only one that can run and never asks a person, since nothing outside the call could answer. `graph.schemas.inputs_schema()` is one JSON schema of all the graph's inputs, which is what a model takes as a tool's parameters. It says a table may be given as a list of rows, which a model writes far more readily than columns, and it has the titles and descriptions of choices in its texts. Use it rather than put the `json_schema` of each input in one yourself: each is a document of its own, so a `$ref` in one, as a model of yours may have, leads nowhere inside another. The agent reads each run as a host does, and gives the model what it finds: arguments the graph refuses raise `InvalidCallError`, a run that ended early has its `Problem` in `run.cause`, and a complete run has its values in `run.outputs`. The outer run gets the cancel event of the context too, so setting it stops both. The rules, with how reuse treats the inner graph, are in `python -m conductor.about retries-and-timeouts`, under "A node that runs a graph".

## A node that costs nothing

A host often wants to tell a person what a run will cost before it starts, such as "this will make 3 calls to a language model". But how many calls a node gets depends on how many items the node before it returns.

So mark a node whose call is free, and touches nothing outside the run, with `Policy(costs_nothing=True)`. The host can then run just those nodes first:

```python
@registry.node("files", policy=Policy(costs_nothing=True))
def files(names: list[str]) -> Series[str]:
    """The files a person uploaded, one item each."""
    return names


@registry.node("summarize")
def summarize(name: str) -> str:
    """Summarizes a file."""
    return f"A summary of {name}"  # the call that costs something


graph = Graph.compile(make_graph(files, summarize), registry)
inputs = {"names": ["a.pdf", "b.pdf", "c.pdf"]}
estimated = graph.estimate_sync(inputs)

print(estimated.nodes["summarize"])  # finished=0 waiting=0 skipped=0 left_out=0 known=3 total=3
print(graph.run_sync(inputs).status)      # complete
```

`graph.estimate` takes the inputs `graph.run` takes. It calls only the free nodes, and gives the run's progress after that: `summarize` will be called 3 times. It keeps nothing those calls returned, so `graph.run` calls `files` too. For a run you have already, there is `run.estimate()`.

A node that takes the run's context (the next section) can't be marked: it uses the host's objects, so its call isn't free ([`costs_nothing_takes_context`](problems.md#costs_nothing_takes_context)). What `run.progress` counts is in `python -m conductor.about running`.

## What the host gives the run

Some things come from the host, not from the graph: who is running it, a database, a client. They are the run's context. The host passes one object of its own class to each run, and it is never saved with the run. Name the class on the registry, and a node that needs it takes it as its first parameter, typed `Context[...]`:

```python
from conductor import Context


@dataclass(frozen=True)
class Caller:
    name: str


@dataclass(frozen=True)
class HostContext:
    caller: Caller


signing = NodeRegistry(context_type=HostContext)


@signing.node("sign")
def sign(ctx: Context[HostContext], text: str) -> str:
    """Signs a text with the name of the person running it."""
    return f"{text}, {ctx.caller.name}"


ida = HostContext(caller=Caller("Ida"))
print(sign(ida, "Done"))  # Done, Ida

signed = Graph.compile(make_graph(sign), signing).run_sync({"text": "Done"}, context=ida)
print(signed.outputs)  # {'result': 'Done, Ida'}
```

`ctx` is not an input: no edge reaches it, and no caller fills it in. So reuse doesn't look at it: `signed.again` with Bo's context gives back `'Done, Ida'`, the outcome made for Ida. A node whose result depends on the context takes that value as an input instead, or says `Policy(reuse_when_inputs_match=False)`, and is then called on every run. The host passes `context=` again each time it goes on with a run (`run.resume`, `run.stream` and `run.again`). A context of another class is refused by a type checker, and by the run, with `invalid_context`.

**A change to the class counts as a change to the node.** `sign` names `HostContext`, so the class's source is part of what reuse compares. After you add a field to it, a run made from an earlier one calls `sign` again, and a question waiting on such a node gets a new id. A node that names a `Protocol` of the members it reads, as below, isn't touched.

A node from a package of nodes doesn't know the host's class. It names a `Protocol` with just the members it reads instead:

```python
from typing import Protocol


class HasCaller(Protocol):
    @property
    def caller(self) -> Caller: ...


@signing.node("greet_caller", title="Greet the caller")
def greet_caller(ctx: Context[HasCaller]) -> str:
    """Greets the person running it."""
    return f"Hello {ctx.caller.name}"


print(Graph.compile(make_graph(greet_caller), signing).run_sync(context=ida).outputs)  # {'result': 'Hello Ida'}
```

Write each member as a read-only property, as here: a frozen dataclass can't satisfy a `Protocol` whose member is a plain attribute. Compiling checks each node's `Context[...]` against the registry's class. A node that asks for a member the class lacks gets the problem `context_does_not_fit_missing_member`. The rules are in `python -m conductor.about context`.

## Saying how far a node has got

A slow node can tell the host how far it has got, such as which page of a document it is on. Name the type of what your nodes report on the registry, as you name the class of the context. A node then hands the host a value with `emit`:

```python
import asyncio

from conductor import emit
from conductor.events import NodeEmitted, RunEnd
from conductor.testing import emitted


@dataclass
class PageRead:
    page: int
    of: int


reading = NodeRegistry(event_type=PageRead)


@reading.node("read_pages")
def read_pages(document: str) -> int:
    """Reads a document, a page at a time."""
    pages = document.split("|")
    for number, _ in enumerate(pages, 1):
        emit(PageRead(page=number, of=len(pages)))
    return len(pages)


async def pages_read() -> list[PageRead]:
    run = Run(Graph.compile(make_graph(read_pages), reading), {"document": "a|b"})
    read: list[PageRead] = []
    async for event in run.stream():
        if isinstance(event, NodeEmitted) and isinstance(event.event, PageRead):
            read.append(event.event)
    return read


print(asyncio.run(pages_read()))  # [PageRead(page=1, of=2), PageRead(page=2, of=2)]

with emitted(reading) as events:
    read_pages("a|b|c")
print(len(events))  # 3
```

A value counts only while the call is going. Each comes on the stream as a `NodeEmitted`, after the node's `NodeStart` and before the call's outcome, with the call it came from. A run that nobody streams checks it and drops it. A direct call of the node drops it too, so a unit test collects it with `emitted`, as here. A run whose registry names no `event_type` drops it unchecked, and says so in one `INFO` line on the `conductor` logger. A call reused from an earlier run isn't made, so it emits nothing: read what it gave in [`run.results`](subgraphs.md#finding-what-happened-inside). Emit from the call's own thread, or from one that copies its context, as `asyncio.to_thread` does: a plain `threading.Thread` or `ThreadPoolExecutor` doesn't, and its values are dropped. A value of another type than `event_type` fails the call with `invalid_event`, whether or not anyone streams the run. Emit for milestones, such as a page read, not for each token: in a served run each value is a stored row. The rules are in `python -m conductor.about events`.

## Calling an async client

If your client is async, write the node as an `async def` and await the client. Give the node the client in the run's context:

```python
class Translator:
    async def translate(self, page: str) -> str:
        return page.upper()  # stands in for a call of your async client


@dataclass(frozen=True)
class Services:
    translator: Translator


translating = NodeRegistry(context_type=Services)


@translating.node("translate-page")
async def translate_page(ctx: Context[Services], page: str) -> str:
    """Translates a page."""
    return await ctx.translator.translate(page)


one_page = Graph.compile(make_graph(translate_page), translating)


async def app() -> None:
    services = Services(Translator())
    run = await one_page.run({"page": "hello"}, context=services)
    print(run.outputs)  # {'result': 'HELLO'}
    print(await translate_page(services, "hello"))  # HELLO


asyncio.run(app())
```

The last line is the node's unit test. In all else it is a node like any other: it has the same `Policy`, and may `emit`, return `SKIPPED` and `raise Ask(...)`. `def` and `async def` nodes go together in one graph.

**Where it runs.** `await graph.run(...)`, `await run.resume(...)` and `async for event in run.stream(...)` call an `async def` node on the event loop you are on, and a `def` node on a thread. So a node may use a client your app made when it started, and none of your `def` nodes blocks the loop.

**In a script, a test or a notebook**, `run_sync` works too:

```python
print(one_page.run_sync({"page": "hello"}, context=Services(Translator())).outputs)  # {'result': 'HELLO'}
```

It awaits the run on an event loop conductor makes for that one call. So the graph's `def` nodes are called on a thread of the run's own, where `run_sync` of a graph with `def` nodes alone calls them on yours. Something that is tied to the thread it was made on, such as a `sqlite3` connection in the context, fails there: open it in the node, or with `check_same_thread=False`. A context variable a `def` node sets doesn't reach the code that called `run_sync` either.

What the context holds can't be tied to another loop, as an `httpx.AsyncClient` is once it has made a call. To use one client in several runs, await them on one loop.

**One call at a time, unless you say more.** A loop over 100 pages translates one page after another, as for a `def` node. `Policy(concurrency=8)` makes it eight at once ([several calls at once](#several-calls-at-once)).

**Await what waits.** A call that blocks, such as `time.sleep` or `requests.get`, holds up the whole loop in an `async def`, and with it every request your server is answering. Write a node that has to block as a plain `def`.

**It can be stopped.** When the run is cancelled, the call is past its `attempt_timeout`, or you leave the stream, `asyncio.CancelledError` is raised in the node, where it awaits. Clean up in a `finally`, or with `async with`. The run waits for that, for 5 seconds at most.

The run's own `timeout` stops no call that is going on: it only starts no new one. So a call that hangs holds up the run. Give the node an `attempt_timeout`, or put `async with asyncio.timeout(30):` around what it awaits.

**Raise an `ExternalError` by itself.** An `asyncio.TaskGroup` puts what its tasks raise in an `ExceptionGroup`, which isn't retried. Catch the group and raise the error in it, or use `asyncio.gather`, which raises it as it is.

## A second version

Each node in a graph record says which version of the node it uses. To change a node's inputs or outputs, write a new version that names the one it replaces, and say how a saved graph moves to it:

```python
from conductor import Upgrade


@node("greet")
def greet_v1(name: str) -> str:
    """Greets a person by name."""
    return f"Hello {name}"


@registry.node("greet", replaces=greet_v1, upgrade=Upgrade(renamed_inputs={"name": "person"}))
def greet(person: str, greeting: str = "Hello") -> str:
    """Greets a person by name."""
    return f"{greeting} {person}"


saved = make_graph(greet_v1, constants={"greet.name": "Ida"})
print(Graph.compile(saved, registry).run_sync().outputs)  # {'result': 'Hello Ida'}: it still runs version 1

moved = registry.upgrade(saved)
print(moved.model_dump(mode="json")["nodes"]["greet"])  # {'node': 'greet', 'version': 2, 'inputs': {'person': {'constant': 'Ida'}}}
```

`registry.upgrade(saved)` moves every node of the graph to its newest version. `registry.upgrade(saved, "greet")` moves that one node, and with `to=2` to that version. A graph with a node your registry doesn't have is refused, with the problem of every such node.

A port can also go with nothing in its place. Name it in `Upgrade(dropped_inputs=("mood",))` or `dropped_outputs=(...)`: the upgrade removes what the input got, or the edges out of the output and the graph outputs that name it. A port that is gone and named nowhere in the `Upgrade` is refused where the version is declared (`upgrade_missing`), so one lost by accident is caught.

Only the newest version goes on the registry. A saved graph keeps running the version it names, because compiling never upgrades: the host calls `registry.upgrade` and shows the graph's author the result. So `registry["greet"].extra` is the newest version's, and `registry["greet"].versions[1].extra` that of version 1. To say that a version is going away, pass what to use instead: `deprecated="Use version 2"`. An editor reads it for a saved graph's node, or an embedded subgraph's release, as `graph.describe().nodes["greet"].deprecated`. The rules are in `python -m conductor.about versions-and-policies`.

A new version also stops a run made from an earlier one from reusing a node's results after you change something outside its code, such as a library or a data file. A change to the function, or to a prompt template or a helper of its own package that it uses, needs none: reuse sees it (`python -m conductor.about running-again`).

## Test the whole registry

Calling a node tests its body. `check_registry` tests what a call can't show: an upgrade that breaks a saved graph, a hook that fails, a body that changes the value it was given, an example that fails, a `Context` your runs don't give. It returns every problem at once:

```python
from conductor.testing import check_registry

problems = check_registry(registry, examples={
    "shout": [{"text": "hello"}],
    "open": [{"text": "Ida\nhello"}],
    "tag": [{"line": "hello", "sender": "Ida"}],
    "count": [{"texts": ["hello"]}],
    "route": [{"amount": 5}],
    "cells": [{"line": "Ida,Aarhus", "names": ["name", "city"]}],
    "assign": [{"ticket": "T-1"}],
    "review": [{"proposal": "Move the server"}],
    "parse": [{"text": "12"}],
    "fetch": [{"url": "https://example.com"}],
    "greet": [{"person": "Ida"}],
})
print(problems)  # []
print(check_registry(signing, examples={"sign": [{"text": "Done"}]}, context=ida))  # []
```

Put it in your test suite as `assert check_registry(registry, examples=...) == []`. A node's body is called only when you give it an example, since a node might send an email. One with no example is still checked for everything that needs no call. A run never checks that a node leaves its inputs as they were, so this is where a body that does `items.append(x)` on a list it was given shows up, as [`changed_its_inputs`](problems.md#changed_its_inputs): make a new value instead, such as `[*items, x]`. `python -m conductor.about conductor-testing` lists every check.

### Keep a released version as it is

Once a version is released, its ports change only as [a new version](#a-second-version) with `replaces=`. Its code may still be fixed in place: a run sees the new code and calls the node again. A test can hold you to that. Write down what each version declares, keep it in the repository, and check in CI that no released version has changed:

```python
import json
from pathlib import Path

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


released_file = Path("released_nodes.json")
released_file.write_text(json.dumps(snapshot(registry), indent=2, sort_keys=True))  # at a release
print(changed_versions(registry, json.loads(released_file.read_text())))  # []


@node("greet", replaces=greet_v1, upgrade=Upgrade(renamed_inputs={"name": "person"}))
def greet_changed(person: int, greeting: str = "Hello") -> str:
    """Greets a person by name."""
    return f"{greeting} {person}"


registry.replace(greet_changed)
print(changed_versions(registry, json.loads(released_file.read_text())))  # ['greet@2']
```

Run `assert changed_versions(registry, released) == []` in your test suite. A version that is new since the release passes, and one changed or gone fails. After each release, write `{**snapshot(registry), **released}` back to the file, so it adds the new versions and keeps the released ones as they were.

Which fields count is this recipe's choice: each port's name and type, with its limits and choice ids, whether it is a series, is required or takes only a constant, and its default, since changing that changes every saved graph that leaves the input out. For a node it is `asks`, and for a subgraph its whole graph, by its `fingerprint`. The words a person reads and the order of the ports may change in place, so they are left out. Three things it can't see, so give a changed one a new number yourself:

- a check of your own, such as a `pydantic.AfterValidator`, since it is a function;
- the few limits a schema doesn't say, such as one on a dict's keys that aren't text (`PortDescription` in `python -m conductor.about` lists them);
- the ports a `compute_added_inputs` or `compute_outputs` hook makes, which aren't in `describe()`.

A node's `extra` is yours: add `described.extra` to `declared` if your host reads it as part of the version.
