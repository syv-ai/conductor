# Types

An input or an output of a [node](glossary.md#node) can have any type that pydantic can check and write as JSON.

So `str`, `int`, `float`, `bool`, `date` and `bytes` work. So do pydantic models, dataclasses and enums.

## Pass a value with fields

Write a pydantic model, and use it as a type:

```python
from pydantic import BaseModel

from conductor import Graph, NodeRegistry, make_graph

registry = NodeRegistry()


class Address(BaseModel):
    street: str
    city: str


@registry.node("city")
def city(address: Address) -> str:
    """Picks the city out of an address."""
    return address.city


print(city(Address(street="Nørregade 1", city="Aarhus")))  # Aarhus
print(city.describe().inputs["address"].type)              # Address
```

There's nothing to register. The editor knows the type by the name of the class, and people read the name written out: `DeliveryAddress` becomes "Delivery address".

An enum works the same way, and so does such a class from a library.

So does a dataclass, as an input. But if you *return* a dataclass, each field becomes an output of its own. That's how a node gets [several outputs](nodes-branches.md). To return it as one value, make it a pydantic model instead, or put `@host_type` on it.

!!! warning
    Never change a value your node is given. Every node that reads it gets the same object.

    Make a new one instead, with `address.model_copy(update={...})` or `dataclasses.replace(...)`.

### Return the class you named

A saved [run](glossary.md#run) keeps what the type in your hint writes as JSON. That means:

- **Name the class you really return.** If the hint says `Animal` and you return a `Dog`, it comes back as an `Animal`. To return one of several, use a union with a discriminator.
- **Don't rely on private attributes or excluded fields.** They aren't in the JSON, so they are gone when the run is read back.
- **The model must be able to read its own JSON.** One with a computed field and `extra="forbid"` can't.

!!! note
    A model or a dataclass with no fields says nothing about its values. So it needs an `@host_type`, which comes next.

## Give a type its own name

`@host_type` gives a class another id and another title:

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

Use it when:

- People should read other words than the name of the class.
- Two of your classes have the same name.
- You may rename the class later, and saved graphs use the type's name.

!!! tip
    With a dataclass, put `@host_type` above `@dataclass`. For a class in a library, which you can't decorate, call it: `host_type("http-status", title="HTTP status")(http.HTTPStatus)`.

A few rules:

- Declare the class before the first node that uses it, and only once. Too late is refused, with [`type_declared_too_late`](problems.md#type_declared_too_late).
- A subclass doesn't get its parent's name. Give it its own.

## A text or a number of your own

An email is a text, but not every text is an email. You can make it a type of its own, as a subclass of `str`:

```python
@host_type("email", title="Email")
class Email(str):
    pass


@registry.node("domain")
def domain(email: Email) -> str:
    """Gives the part of an email after the @."""
    return email.partition("@")[2]


print(domain(Email("ida@a.dk")))               # a.dk
print(domain.describe().inputs["email"].type)  # email
```

A subclass of `str`, `int` or another builtin always needs the `@host_type`. Without it, the node is refused with [`type_not_named`](problems.md#type_not_named), and the message has the line to paste.

Conductor checks the value as the builtin, and then makes your class from it. So if you write a check in `__new__`, it runs.

!!! note
    Need another way to check it, or to write it as JSON? Define `__get_pydantic_core_schema__`, and `@host_type` leaves it alone. Your schema must take a value of your class too, not only its JSON, because what a node returns is checked with it.

!!! tip
    `str` is already titled "Text", and `int` "Whole number". The classes that pydantic and the standard library bring have names as well, such as `HttpUrl`, `EmailStr`, `AwareDatetime` and `pathlib.Path`. To give one of them a name of your own, declare a subclass, such as `@host_type("web", title="Web")` above `class Web(HttpUrl)`.

## A class pydantic can't check

Pydantic can't check every class. A plain class of your own is refused, with [`type_not_supported_by_pydantic`](problems.md#type_not_supported_by_pydantic). Make it a model or a dataclass.

For a class in a library, such as `httpx.URL`, put it in a model, and say how to read it and how to write it:

```python
from typing import Annotated

import httpx
from pydantic import PlainSerializer, PlainValidator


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

- `PlainValidator` has the function that reads it. It gets the JSON, and sometimes a value that is an `httpx.URL` already, so it must take both.
- `json_schema_input_type` says what the JSON is, so an editor can show a field for it.
- `PlainSerializer` has the function that writes it.

## When there may be no value

Not every contact has a phone number. Say so with `| None`:

```python
@registry.node("find-phone")
def find_phone(contact: str) -> str | None:
    """Finds the phone number of a contact."""
    return {"Ida": "1234"}.get(contact)


@registry.node("call-up")
def call_up(phone: str) -> str:
    """Calls a phone number."""
    return f"called {phone}"


graph = Graph.compile(make_graph(find_phone, call_up), registry)
print(graph.run_sync({"contact": "Ida"}).outputs)  # {'result': 'called 1234'}

run = graph.run_sync({"contact": "Bo"})
print(run.outputs)         # {'result': None}
print(len(run.left_out))  # 1
```

Bo has no number, and `call-up` takes a `str`, not a `str | None`. So conductor doesn't call it. The call is [left out](glossary.md#left-out), its output is `None`, and you find it in `run.left_out`.

Your function never has to check for a `None` that it didn't ask for.

If you do want the `None`, ask for it: `phone: str | None`.

!!! note
    The graph knows this before it runs. `graph.outputs` describes the output above as a text that may be `None`, so the host doesn't need to work it out.

## A table

Name the columns in a `TypedDict`, and use `Table[...]`. Your function gets a `polars.DataFrame`:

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
assert isinstance(reached, pl.DataFrame)  # so your type checker knows what it is
print(reached.to_dicts())  # [{'name': 'Ida', 'email': 'ida@a.dk'}]
```

Where did `phone` go? `Contact` doesn't have it, so it was dropped. A `Table[Contact]` always has exactly the columns of `Contact`.

- A missing column is refused.
- A column may have empty cells only if its type says `| None`, like `email`.
- To pass on columns you don't know, use `Table` with no columns named.
- You can also return a list of rows, such as `[{"name": "Ida", "email": None}]`. To keep your type checker happy, return `pl.DataFrame(rows)`.

!!! note
    A column has one type. So `1` next to `2.5` becomes `1.0`, and `1` next to `"x"` is refused. Inside one cell, lists and objects can be at most 20 deep.

In JSON, a table is written by column, and not by row. So this is what a client gets when your graph returns one over HTTP:

```json
{"columns": [
  {"name": "name", "type": "str", "values": ["Ida"]},
  {"name": "email", "type": "str", "values": ["ida@a.dk"]}
]}
```

There is more you can do with tables: [go through the rows](nodes-any-type.md#look-inside-the-type), or [let people pick a column](nodes-any-type.md#the-name-of-a-column).

## A type that takes another

An edge goes from an output to an input that can take its values: the same class, a parent class, or a wider type, such as an `int` into a `float`. Two classes that have nothing to do with each other can't be connected. That's a [`type_mismatch`](problems.md#type_mismatch).

So you can't connect a `Celsius` to a `Temperature`. Unless `Temperature` accepts it:

```python
from pydantic import ConfigDict


class Celsius(BaseModel):
    degrees: float


@host_type("temperature", title="Temperature", accepts=[Celsius])
class Temperature(BaseModel):
    model_config = ConfigDict(from_attributes=True)  # lets it read a Celsius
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

`accepts` only allows the edge. Your class still has to read the value itself. Here `from_attributes=True` does that, because both have `degrees`.

## Dates and bytes

Some types don't exist in JSON. So when a value comes from a caller or from a saved graph:

- **A date** is a text like `"2026-01-02"`. A number isn't a date, and neither is `"20260102"`.
- **Bytes** are base64 text, standard or URL-safe.

!!! warning
    A saved run keeps bytes as URL-safe base64. Read them with `base64.urlsafe_b64decode`. With `b64decode` you get no error, but wrong bytes, because it drops every `-` and `_`.

!!! note
    Does your pydantic model have a `bytes` field? Then start its config from conductor's: `model_config = ConfigDict(**JSON_CONFIG)`, with `JSON_CONFIG` from `conductor`.

## Large values

A run keeps every value: what you gave the graph, and what every node returned. And each time it's saved, all of them are written as JSON.

Say a file of 10 MB goes through five nodes, and each one returns it changed. In JSON, bytes take a third more room, so that's a saved run of 80 MB. It is written again at every save.

So keep the file in a storage of your own, and pass a small value that says where it is:

```python
import hashlib

storage: dict[str, bytes] = {}  # stands in for your storage


class Photo(BaseModel):
    key: str


def store_photo(data: bytes) -> Photo:
    key = hashlib.sha256(data).hexdigest()
    storage[key] = data
    return Photo(key=key)


@registry.node("mirror")
def mirror(photo: Photo) -> Photo:
    """Mirrors a photo."""
    return store_photo(storage[photo.key][::-1])


run = Graph.compile(make_graph(mirror), registry).run_sync({"photo": store_photo(b"abc" * 1_000_000)})
print(len(run.to_json()) < 1000)  # True
```

The photo has 3 million bytes, and the saved run is less than 1000 letters long.

!!! tip
    Make the key from the content, as here. Then a photo that changes gets a new key. With the old key, conductor would think it's the same photo, and a later run would [reuse](OVERVIEW.md#running-again) the old result.

## Types with a special meaning

- `X | None`: there may be no value.
- `list[X]`: one value, which happens to be a list.
- `Series[X]`: many values. The next node runs once for each. See [One or many](nodes-series.md).
- `Table[R]`: a whole table, as one value.
- `Column[R]`: the name of a column of a table. See [The name of a column](nodes-any-type.md#the-name-of-a-column).

All the rules for types are in `python -m conductor.about types`. It also says why `@host_type` is a decorator and not a base class.

## Recap

- Use the types you already have: builtins, pydantic models, dataclasses, enums.
- `@host_type` gives a class a name of its own, and a text or a number of your own needs it.
- `| None` says there may be no value. Without it, a call with no value is left out.
- `Table[Contact]` is a Polars `DataFrame` with exactly the columns of `Contact`.
- Keep large files in a storage of your own, and pass a key.

Next: [One or many](nodes-series.md).
