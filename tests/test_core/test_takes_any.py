"""``PortDescription.takes_any`` says whether some part of a port's type takes any value.

A value given there is kept, at least partly, as its JSON, so ``graph.values_of`` doesn't find a host's class in it.
A node's own description reads the declared type, and a compiled graph's reads the type its edges made.
"""

from ipaddress import IPv4Address
from typing import Annotated, Any, NamedTuple, TypedDict

import pytest
from conductor import Graph, Param, PortDescription, Series, Table, host_type, node
from pydantic import BaseModel, ConfigDict, GetCoreSchemaHandler, JsonValue, with_config
from pydantic.dataclasses import dataclass
from pydantic_core import CoreSchema, core_schema

from tests.test_core.nodes import registry_of


@host_type("takes-any-document", title="Document")
class Document(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: str


@host_type("takes-any-envelope", title="Envelope")
class Envelope(BaseModel):
    model_config = ConfigDict(frozen=True)
    to: str
    body: Any


@host_type("takes-any-loose", title="Loose")
class Loose(BaseModel):
    model_config = ConfigDict(frozen=True, extra="allow")
    to: str


@host_type("takes-any-typed-extra", title="Typed extra")
class TypedExtra(BaseModel):
    model_config = ConfigDict(frozen=True, extra="allow")
    __pydantic_extra__: dict[str, Document]
    to: str


@host_type("takes-any-loose-dataclass", title="Loose dataclass")
@dataclass(frozen=True, config=ConfigDict(extra="allow"))
class LooseDataclass:
    to: str


@with_config(ConfigDict(extra="allow"))
class LooseLine(TypedDict):
    text: str


@host_type("takes-any-pair", title="Pair")
class AnyPair(NamedTuple):
    number: int
    anything: Any


@host_type("takes-any-passed", title="Passed")
class Passed:
    """A host class whose own schema is a plain validator that gives the value back as it is."""

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        return core_schema.no_info_plain_validator_function(lambda value: value)


class Line(TypedDict):
    text: str


class AnyLine(TypedDict):
    text: str
    extra: Any


class Outline(TypedDict):
    """A type that holds itself, which pydantic writes as a reference to its own definition."""

    text: str
    children: list["Outline"]


class AnyOutline(TypedDict):
    """A type that holds itself and takes any value, so the walk reaches the ``Any`` through the reference."""

    extra: Any
    children: list["AnyOutline"]


@node(
    "any-kinds", title="Any kinds", description="Takes one input of each kind that takes any value."
)
def any_kinds[T](
    any_: Any,
    object_: object,
    json: JsonValue,
    unbound: T,
    mapping: dict[str, Any],
    bare_list: list,
    titled: Annotated[Any, Param(title="Titled")],
) -> int:
    return 0


@node("nested-any", title="Nested any", description="Takes any value deep inside each input.")
def nested_any(
    items: list[list[Any]],
    values: dict[str, list[object]],
    member: tuple[int, Any],
    union: int | dict[str, Any],
    row: AnyLine,
    model: Envelope,
    many: Series[Any],
    bare_table: Table,
    table: Table[AnyLine],
    tables: list[Table[AnyLine]],
    loose: Loose,
    loose_items: list[Loose],
    loose_dataclass: LooseDataclass,
    loose_line: LooseLine,
    named_tuple: AnyPair,
    passed: Passed,
    outline: AnyOutline,
    outlines: list[AnyOutline],
) -> int:
    return 0


@node("typed-kinds", title="Typed kinds", description="Takes no value of any kind anywhere.")
def typed_kinds[B: Document | int](
    number: int,
    document: Document,
    documents: dict[str, list[Document]],
    lines: Series[Line],
    table: Table[Line],
    bounded: B,
    typed_extra: TypedExtra,
    outline: Outline,
    address: IPv4Address,
) -> int:
    return 0


@node("pair", title="Pair", description="Takes two values of any type.")
def pair[T, U](one: T, other: U) -> T:
    return one


@node("give", title="Give", description="Gives a document.")
def give() -> Document:
    return Document(id="a")


def _takes_any(definition: Any) -> dict[str, bool]:
    return {port.name: port.takes_any for port in definition.describe().inputs.values()}


def test_any_object_json_value_an_unbound_type_variable_and_an_untyped_container_take_any_value():
    assert _takes_any(any_kinds) == {
        "any_": True,
        "object_": True,
        "json": True,
        "unbound": True,
        "mapping": True,
        "bare_list": True,
        "titled": True,
    }


def test_a_type_takes_any_value_where_any_part_of_it_does():
    assert [name for name, takes_any in _takes_any(nested_any).items() if not takes_any] == []


def test_a_type_with_no_part_that_takes_any_value_and_a_bounded_type_variable_take_none():
    assert [name for name, takes_any in _takes_any(typed_kinds).items() if takes_any] == []


def test_a_compiled_type_variable_an_edge_binds_takes_no_value_beside_one_nothing_binds():
    record = {
        "nodes": {
            "g": {"node": "give"},
            "p": {
                "node": "pair",
                "inputs": {
                    "one": {"sources": [{"node": "g", "output": "result"}]},
                    "other": {"constant": {"id": "a"}},
                },
            },
        },
        "outputs": {"v": {"node": "p", "output": "result"}},
    }
    graph = Graph.compile(record, registry_of(give, pair))

    inputs = {
        one.port.name: one.port.takes_any for one in graph.describe().nodes["p"].inputs.values()
    }

    assert not graph.problems
    assert inputs == {"one": False, "other": True}
    assert _takes_any(pair) == {"one": True, "other": True}
    assert list(graph.values_of(dict)) == [(("nodes", "p", "inputs", "other"), {"id": "a"})]


@pytest.mark.parametrize("definition", [any_kinds, typed_kinds])
def test_takes_any_is_written_in_the_json_and_reads_back(definition: Any):
    for port in definition.describe().inputs.values():
        written = port.model_dump(mode="json")

        assert written["takes_any"] is port.takes_any
        assert PortDescription.model_validate(written) == port


def test_a_description_written_before_takes_any_reads_as_taking_none():
    written = typed_kinds.describe().inputs["number"].model_dump(mode="json")
    del written["takes_any"]

    assert PortDescription.model_validate(written).takes_any is False


@node("read-loose", title="Read loose", description="Reads a model that allows extra fields.")
def read_loose(value: Loose) -> str:
    return value.to


def test_an_extra_fields_value_stays_json_where_takes_any_is_true():
    record = {
        "nodes": {
            "r": {
                "node": "read-loose",
                "inputs": {"value": {"constant": {"to": "x", "more": {"id": "a"}}}},
            }
        },
        "outputs": {"v": {"node": "r", "output": "result"}},
    }
    graph = Graph.compile(record, registry_of(read_loose))

    assert graph.describe().nodes["r"].inputs["value"].port.takes_any is True
    assert list(graph.values_of(dict)) == [(("nodes", "r", "inputs", "value"), {"id": "a"})]
