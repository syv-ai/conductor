"""Tests for ``graph.schemas``: one JSON schema of a graph's inputs, and one of its outputs.

A host gives one to a model as a tool's parameters, or serves it over HTTP. So each is read here as such a reader
does, by a JSON Schema validator, and held against what ``Run`` takes and ``run.outputs_to_json`` writes.
"""

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import Enum
from typing import Annotated, Any, Literal, TypedDict

import pytest
from conductor import (
    SKIPPED,
    Choice,
    Graph,
    InvalidCallError,
    NodeRegistry,
    Param,
    Policy,
    Run,
    Series,
    Table,
    host_type,
    make_graph,
)
from jsonschema import Draft202012Validator
from pydantic import BaseModel, BeforeValidator, Field, PlainSerializer, WithJsonSchema
from pydantic_core import core_schema


class _City(BaseModel, frozen=True):
    name: str


@host_type("graph-schemas-person", title="Person")
class _Person(BaseModel, frozen=True):
    name: str
    city: _City
    friends: "list[_Person]" = []


def _another_city() -> type[BaseModel]:
    @host_type("graph-schemas-city", title="City")
    class _City(BaseModel, frozen=True):
        code: Literal["x", "y"]

    return _City


def _graph_of(*functions: Callable[..., Any], **wiring: Any) -> Graph[None]:
    """Returns the graph ``make_graph`` makes of ``functions``, each a node with its own name as its id."""
    registry: NodeRegistry[None] = NodeRegistry()
    nodes = [
        registry.node(function.__name__, title="Node", description="For a test.")(function)
        for function in functions
    ]
    graph = Graph.compile(make_graph(*nodes, **wiring), registry)
    assert graph.is_runnable, graph.problems
    return graph


def _refs(schema: Any) -> Iterator[str]:
    """Yields every ``$ref`` in ``schema``, which has no port and no field of that name."""
    if isinstance(schema, dict):
        if "$ref" in schema:
            yield schema["$ref"]
        for part in schema.values():
            yield from _refs(part)
    elif isinstance(schema, list):
        for part in schema:
            yield from _refs(part)


def _takes(schema: dict[str, Any], value: object) -> bool:
    """Says whether ``schema``, a valid one, takes ``value``."""
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema).is_valid(value)


ADA = {
    "name": "Ada",
    "city": {"name": "Rome"},
    "friends": [{"name": "Bo", "city": {"name": "Oslo"}}],
}
GIVEN = {
    "owner": ADA,
    "people": [ADA],
    "place": {"code": "x"},
    "rows": {"columns": [{"name": "n", "type": "int", "values": [1]}]},
}


@pytest.mark.parametrize(
    "changed",
    [
        {},
        {"times": 2},
        {"guests": [ADA]},
        {"guests": None},
        {"times": 0},
        {"guests": ADA},
        {"owner": {"name": "Ada", "city": {}}},
        {"owner": {**ADA, "friends": [{"name": "Bo"}]}},
        {"place": {"name": "Rome"}},
        {"rows": {"columns": [{"name": "n"}]}},
        {"unknown": 1},
        {"owner": None},
    ],
    ids=str,
)
def test_inputs_schema_takes_what_a_run_takes(changed):
    def visit(
        owner: _Person,
        people: list[_Person],
        place: _another_city(),  # type: ignore[valid-type]
        rows: Table,
        guests: Series[_Person] | None = None,
        times: Annotated[int, Param(ge=1)] = 1,
    ) -> str:
        return owner.name

    graph = _graph_of(visit, inputs={"guests": "visit.guests", "times": "visit.times"})
    given = {**GIVEN, **changed}
    try:
        Run(graph, given)
        taken = True
    except InvalidCallError:
        taken = False
    schema = graph.schemas.inputs_schema()
    assert _takes(schema, given) is taken
    # each class is one definition however many inputs use it, and two classes that share a name are told apart
    assert set(_refs(schema)) == {f"#/$defs/{name}" for name in schema["$defs"]}
    assert "_Person" in schema["$defs"]
    assert len(schema["$defs"]) == 3


def test_a_property_has_the_title_the_description_and_the_default_of_its_port():
    def greet(
        who: Annotated[_Person, Param(title="Who", description="The guest.")], mark: str = "!"
    ) -> str:
        return who.name + mark

    schema = _graph_of(greet, inputs={"mark": "greet.mark"}).schemas.inputs_schema()
    del schema["$defs"]
    assert schema == {
        "type": "object",
        "properties": {
            "who": {
                "allOf": [{"$ref": "#/$defs/_Person"}],
                "title": "Who",
                "description": "The guest.",
            },
            "mark": {"type": "string", "default": "!"},
        },
        "required": ["who"],
        "additionalProperties": False,
    }


def test_a_port_may_be_named_as_a_keyword_of_json_schema():
    def visit(guest: _Person, other: _Person) -> _Person:
        return guest

    names = ["$defs", "$ref", "properties", "default", "enum", "required"]
    registry: NodeRegistry[None] = NodeRegistry()
    registry.node("visit", title="Visit", description="For a test.")(visit)
    given = {name: {"graph_input": name} for name in names}
    record = {
        "inputs": {name: {} for name in names},
        "nodes": {
            f"n{number}": {"node": "visit", "inputs": {"guest": given[a], "other": given[b]}}
            for number, (a, b) in enumerate(zip(names[::2], names[1::2], strict=True))
        },
        "outputs": {"$ref": {"node": "n0", "output": "result"}},
    }
    graph = Graph.compile(record, registry)
    inputs, outputs = graph.schemas.inputs_schema(), graph.schemas.outputs_schema()
    assert inputs["properties"] == dict.fromkeys(names, {"$ref": "#/$defs/_Person"})
    assert outputs["properties"] == {"$ref": {"$ref": "#/$defs/_Person"}}
    assert inputs["$defs"].keys() == outputs["$defs"].keys() == {"_Person", "_City"}


@dataclass
class _Parity:
    even: int = SKIPPED
    odd: int = SKIPPED


def test_outputs_schema_takes_what_a_complete_run_writes():
    """An output a run left out is ``null``, and a node inside loops gives lists inside one another."""

    def groups(count: int) -> Series[int]:
        return range(count)

    def items(group: int) -> Series[int] | None:
        return [group, 0] if group else None

    def parity(item: int) -> _Parity:
        return _Parity(odd=item) if item % 2 else _Parity(even=item)

    def first(count: int) -> _Parity:
        return _Parity(odd=count) if count % 2 else _Parity(even=count)

    def found(count: int) -> int | None:
        return None

    def twice(number: int) -> int:
        return 2 * number

    def listed(number: int) -> Series[int]:
        return [number]

    def rows(count: int) -> Table:
        return [{"n": count}]

    def host(count: int) -> _Person:
        return _Person(name="Ada", city=_City(name="Rome"))

    graph = _graph_of(
        *(groups, items, parity, first, found, twice, listed, rows, host),
        edges=[
            ("groups.result", "items.group"),
            ("items.result", "parity.item"),
            ("found.result", "twice.number"),
            ("found.result", "listed.number"),
        ],
        inputs={
            "count": [f"{node}.count" for node in ("groups", "first", "found", "rows", "host")]
        },
        outputs={
            "items": "items.result",
            "odd": "parity.odd",
            "evens": "parity.even",
            "even": "first.even",
            "uneven": "first.odd",
            "twice": "twice.result",
            "listed": "listed.result",
            "rows": "rows.result",
            "host": "host.result",
            "groups": "groups.result",
        },
    )
    run = graph.run_sync({"count": 3})
    written = json.loads(run.outputs_to_json())
    assert written["items"] == [None, [1, 0], [2, 0]]
    assert written["odd"] == [None, [1, None], [None, None]]
    assert [written[name] for name in ("even", "twice", "listed")] == [None, None, None]
    schema = graph.schemas.outputs_schema()
    assert _takes(schema, written)
    assert list(schema["properties"]) == list(written)
    # null only where the graph says a value may be missing
    assert set(schema["required"]) == {"groups", "host", "rows", "items", "odd", "evens"}
    for name, wrong in {
        "groups": [None],
        "host": None,
        "odd": None,
        "items": [["a"]],
        "twice": "a",
        "rows": [],
    }.items():
        assert not _takes(schema, {**written, name: wrong}), name


def test_the_schema_of_a_port_is_of_its_whole_value_and_the_same_wherever_it_is_read():
    """A port's own ``default`` passes its own schema, and so does what a run gives."""

    def lines(text: str) -> Series[str]:
        return text.split("/")

    def words(line: str, drop: Series[Literal["a", "b"]] = ["a"]) -> Series[str]:  # noqa: B006
        return [word for word in line.split() if word not in drop]

    def size(word: str) -> int | None:
        return len(word) if word != "b" else None

    graph = _graph_of(
        *(lines, words, size),
        edges=[("lines.result", "words.line"), ("words.result", "size.word")],
        inputs={"drop": "words.drop"},
        outputs={"lines": "lines.result", "words": "words.result", "sizes": "size.result"},
    )
    drop = graph.inputs["drop"]
    assert (drop.type, drop.default) == ("str", ["a"])
    assert drop.json_schema == {"type": "array", "items": {"type": "string", "enum": ["a", "b"]}}
    assert _takes(drop.json_schema, drop.default)
    assert not _takes(drop.json_schema, "a")

    written = json.loads(graph.run_sync({"text": "a b cc/b"}).outputs_to_json())
    assert written["sizes"] == [[None, 2], [None]]
    for name, port in graph.outputs.items():
        assert _takes(port.json_schema, written[name])
        assert not _takes(port.json_schema, [None]), name
    for ports, whole in (
        (graph.inputs, graph.schemas.inputs_schema()),
        (graph.outputs, graph.schemas.outputs_schema()),
    ):
        beside = {"title", "description", "default"}
        for name, port in ports.items():
            said = whole["properties"][name]
            assert {key: said[key] for key in said if key not in beside} == port.json_schema
    (declared,) = graph.describe().nodes["lines"].outputs.values()
    assert declared.json_schema == graph.outputs["lines"].json_schema


def test_a_graph_with_problems_has_the_schemas_of_the_ports_it_has():
    registry: NodeRegistry[None] = NodeRegistry()

    @registry.node("shout", title="Shout", description="For a test.")
    def shout(text: str, mark: str) -> str:
        return text + mark

    record = {
        "inputs": {"text": {}},
        "nodes": {
            "a": {"node": "shout", "inputs": {"text": {"graph_input": "text"}}},
            "b": {"node": "gone"},
        },
        "outputs": {"a": {"node": "a", "output": "result"}, "b": {"node": "b", "output": "result"}},
    }
    unfinished = Graph.compile(record, registry)
    assert unfinished.problems
    assert unfinished.schemas.inputs_schema()["properties"].keys() == {"text"}
    assert unfinished.schemas.outputs_schema()["properties"].keys() == {"a"}
    nothing = {"type": "object", "properties": {}, "additionalProperties": False}
    assert Graph.compile({"nodes": {}}, registry).schemas.inputs_schema() == nothing


def test_a_schema_is_the_callers_to_change():
    own = {"type": "object", "properties": {"a": {"enum": [[1]]}}}

    def keep(value: Annotated[dict[str, Any], WithJsonSchema(own)], tags: list[str] = ["a"]) -> str:  # noqa: B006
        return ""

    graph = _graph_of(keep, inputs={"tags": "keep.tags"})
    before = graph.schemas.inputs_schema()
    changed = graph.schemas.inputs_schema()
    changed["properties"]["tags"]["default"].append("b")
    changed["properties"]["value"]["properties"]["a"]["enum"][0].append(2)
    assert graph.schemas.inputs_schema() == before
    assert graph.inputs["tags"].default == ["a"]


def test_an_input_with_no_json_schema_takes_any_value_and_leaves_the_others_theirs():
    @host_type("graph-schemas-handle", title="Handle")
    class Handle:
        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> core_schema.CoreSchema:
            return core_schema.no_info_plain_validator_function(
                lambda value: value,
                serialization=core_schema.plain_serializer_function_ser_schema(str),
            )

    def read(handle: Handle, times: int) -> str:
        return ""

    schema = _graph_of(read).schemas.inputs_schema()
    assert schema["properties"] == {"handle": {}, "times": {"type": "integer"}}


@pytest.mark.parametrize(
    "own",
    [
        {"$ref": "#/definitions/Even", "definitions": {"Even": {"multipleOf": 2}}},
        {"allOf": [{"$ref": "#"}], "multipleOf": 2},
    ],
    ids=["a definition elsewhere", "the root"],
)
def test_a_ref_only_the_hosts_own_schema_can_follow_is_kept_as_it_is_written(own):
    def halve(number: Annotated[int, WithJsonSchema(own)], owner: _Person) -> int:
        return number // 2

    schema = _graph_of(halve).schemas.inputs_schema()
    assert schema["properties"] == {"number": own, "owner": {"$ref": "#/$defs/_Person"}}


def test_a_definition_a_host_wrote_that_leads_back_to_itself_stays():
    own = {"$ref": "#/$defs/Loop", "$defs": {"Loop": {"$ref": "#/$defs/Loop"}}}

    def halve(number: Annotated[int, WithJsonSchema(own)]) -> int:
        return number // 2

    schema = _graph_of(halve).schemas.inputs_schema()
    assert schema["properties"] == {"number": {"$ref": "#/$defs/Loop"}}
    assert schema["$defs"] == own["$defs"]


_KINDS = [Choice("pg", "Postgres", "One server, SQL"), Choice("lite", "lite")]
_Kind = Annotated[str, Param(choices=_KINDS)]
_WORDS = "pg: Postgres - One server, SQL"


class _Store(BaseModel):
    kind: _Kind
    described: Annotated[_Kind, Field(description="The spare one.")] = "pg"
    inner: "_Store | None" = None


class _Row(TypedDict):
    kind: _Kind


def test_a_choices_words_are_beside_its_enum_at_any_depth_and_once_for_a_class() -> None:
    def save(
        own: _Kind, one: _Store, many: list[_Store], by_name: dict[str, _Kind], rows: Table[_Row]
    ) -> _Store:
        return one

    graph = _graph_of(save)
    schema = graph.schemas.inputs_schema()
    assert schema["properties"]["own"]["description"] == _WORDS
    assert schema["properties"]["by_name"]["additionalProperties"]["description"] == _WORDS
    store = schema["$defs"]["_Store"]["properties"]
    assert store["kind"]["description"] == _WORDS
    assert store["described"]["description"] == f"The spare one.\n{_WORDS}"
    as_rows, as_columns = schema["properties"]["rows"]["anyOf"]
    assert json.dumps(as_rows).count(_WORDS) == json.dumps(as_columns).count(_WORDS) == 1
    assert json.dumps(schema["$defs"]).count(_WORDS) == 2
    assert _WORDS in json.dumps(graph.schemas.outputs_schema())
    assert _WORDS not in json.dumps([port.json_schema for port in graph.inputs.values()])


type _AliasedKind = _Kind


class _Colour(Enum):
    RED = "red"


def test_a_choices_words_are_there_behind_a_type_alias() -> None:
    class Saved(BaseModel):
        kind: _AliasedKind

    def save(own: _AliasedKind, saved: Saved) -> str:
        return ""

    schema = _graph_of(save).schemas.inputs_schema()
    assert schema["properties"]["own"]["description"] == _WORDS
    assert schema["$defs"]["_AliasedKind"]["description"] == _WORDS


def test_an_alias_a_port_and_a_field_share_has_its_words_once_for_each() -> None:
    class Saved(BaseModel):
        kind: _AliasedKind

    def save(own: Series[_AliasedKind], saved: Saved) -> str:
        return ""

    schema = _graph_of(save).schemas.inputs_schema()
    assert schema["properties"]["own"]["description"] == _WORDS
    assert json.dumps(schema).count("pg: ") == 2
    assert schema["$defs"].keys() == {"_AliasedKind", "_AliasedKind_ids", "Saved"}
    assert _takes(schema, {"own": ["pg"], "saved": {"kind": "lite"}})
    assert not _takes(schema, {"own": ["no"], "saved": {"kind": "lite"}})


def test_a_models_fields_say_their_choices_also_where_the_port_has_choices_of_its_own() -> None:
    stores = [Choice({"kind": "pg"}, "The main one")]

    def save(own: Annotated[_Store, Param(choices=stores)], other: _Store) -> str:
        return ""

    schema = _graph_of(save).schemas.inputs_schema()
    assert schema["properties"]["own"]["description"].endswith(": The main one")
    assert schema["$defs"].keys() == {"_Store"}
    assert schema["$defs"]["_Store"]["properties"]["kind"]["description"] == _WORDS


def _gives(value_type: Any) -> Callable[..., Any]:
    """Returns a node function with an input and an output of the type."""

    def give(own: Any) -> Any:
        return own

    give.__annotations__ = {"own": value_type, "return": value_type}
    return give


@pytest.mark.parametrize(
    "value_type",
    [
        _Kind,
        _Kind | None,
        _AliasedKind,
        _AliasedKind | None,
        Annotated[_AliasedKind, Param(title="Kind")],
        Series[_Kind],
        Series[_AliasedKind],
        Series[_AliasedKind] | None,
        Annotated[Series[str], Param(choices=_KINDS)],
    ],
    ids=[
        "plain",
        "or none",
        "alias",
        "alias or none",
        "titled alias",
        "series",
        "series of alias",
        "series of alias or none",
        "series with choices",
    ],
)
@pytest.mark.parametrize("on_failure", ["fail", "skip"])
def test_a_ports_own_choices_are_said_once_in_its_description_in_the_registrys_words(
    value_type: Any, on_failure: Literal["fail", "skip"]
) -> None:
    registry = NodeRegistry()
    registry.node("give", policy=Policy(on_failure=on_failure))(_gives(value_type))
    new = {"choices": {"pg": {"title": "Ny", "description": "En server"}}}
    reworded = registry.reword(nodes={"give": {"inputs": {"own": new}, "outputs": {"result": new}}})

    for nodes, words in ((registry, _WORDS), (reworded, "pg: Ny - En server")):
        schemas = Graph.compile(make_graph(nodes["give"]), nodes).schemas
        for schema, name in (
            (schemas.inputs_schema(), "own"),
            (schemas.outputs_schema(), "result"),
        ):
            assert schema["properties"][name]["description"] == words
            assert json.dumps(schema).count("pg: ") == 1


@pytest.mark.parametrize(
    "wrapped", [lambda own: own, lambda own: Series[own]], ids=["own", "series"]
)
def test_an_output_written_as_another_type_over_an_alias_with_choices_has_that_types_schema(
    wrapped: Callable[[Any], Any],
) -> None:
    as_length = Annotated[_AliasedKind, PlainSerializer(len, return_type=int)]
    graph = _graph_of(_gives(wrapped(as_length)))
    said = graph.schemas.outputs_schema()["properties"]["result"]
    assert {key: said[key] for key in said if key != "description"} == (
        graph.outputs["result"].json_schema
    )
    assert "enum" not in json.dumps(said)


def test_an_input_read_from_more_over_an_alias_with_choices_takes_what_a_run_takes() -> None:
    first = BeforeValidator(
        lambda value: "pg" if value == 1 else value, json_schema_input_type=int | str
    )
    graph = _graph_of(_gives(Annotated[_AliasedKind, first]))
    Run(graph, {"own": 1})
    Draft202012Validator(graph.schemas.inputs_schema()).validate({"own": 1})


def test_an_output_in_a_loop_says_its_choices_once_in_its_description() -> None:
    registry = NodeRegistry()

    @registry.node("lines")
    def lines(text: str) -> Series[str]:
        return text.splitlines()

    @registry.node("kind", policy=Policy(on_failure="skip"))
    def kind(line: str) -> _AliasedKind:
        return "pg"

    schema = Graph.compile(make_graph(lines, kind), registry).schemas.outputs_schema()
    assert schema["properties"]["result"]["description"] == _WORDS
    assert json.dumps(schema).count("pg: ") == 1


def test_an_enums_choices_are_said_in_the_registrys_words() -> None:
    registry = NodeRegistry()
    registry.node("give")(_gives(_Colour))
    new = {"choices": {"red": {"title": "Ny"}}}
    reworded = registry.reword(nodes={"give": {"inputs": {"own": new}}})
    schema = Graph.compile(make_graph(reworded["give"]), reworded).schemas.inputs_schema()
    assert schema["properties"]["own"]["description"] == "red: Ny"
