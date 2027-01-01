"""What a port's JSON schema says: every limit its type has, and what a table's columns hold.

A host keeps ``describe()`` for each released version and compares the two, so a limit the schema leaves out would let
a changed version pass and then refuse values that ran.
"""

import datetime as dt
import json
import re
from decimal import Decimal
from typing import Annotated, Any, Literal, TypedDict

import polars as pl
import pytest
from annotated_types import Interval
from conductor import (
    JSON_CONFIG,
    Graph,
    InvalidCallError,
    NodeRegistry,
    Param,
    Series,
    Table,
    host_type,
    make_graph,
    node,
)
from jsonschema import Draft202012Validator
from pydantic import (
    AfterValidator,
    AllowInfNan,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    FiniteFloat,
    FutureDate,
    HttpUrl,
    MongoDsn,
    PastDatetime,
    PlainSerializer,
    PlainValidator,
    RedisDsn,
    StringConstraints,
    TypeAdapter,
    WithJsonSchema,
    computed_field,
    condecimal,
    field_serializer,
    with_config,
)
from pydantic_core import CoreSchema, core_schema

DAY = dt.date(2026, 1, 1)
AN_HOUR_AHEAD = dt.timezone(dt.timedelta(hours=1))
FROM_DAY = Annotated[dt.date, Param(ge=DAY)]
FROM_DAY_SCHEMA = {"type": "string", "format": "date", "x-limits": {"ge": "2026-01-01"}}


def schema_written_of(hint: Any) -> dict[str, Any]:
    """Returns the JSON schema ``describe()`` gives an output of type ``hint``."""

    def give():
        raise NotImplementedError

    give.__annotations__ = {"return": hint}
    return node("give")(give).describe().outputs["result"].json_schema


def schema_of(hint: Any) -> dict[str, Any]:
    """Returns the JSON schema ``describe()`` gives an input of type ``hint``."""

    def take(value):
        return "taken"

    take.__annotations__ = {"value": hint, "return": str}
    described = node("take", title="Take", description="Takes a value.")(take).describe()
    schema = described.inputs["value"].json_schema
    # it is plain JSON data in Python too, so a host may write it with json.dumps
    assert json.loads(json.dumps(schema)) == schema
    return schema


@pytest.mark.parametrize(
    ("of", "value", "written"),
    [
        (dt.date, DAY, "2026-01-01"),
        (dt.datetime, dt.datetime(2026, 1, 1, 9), "2026-01-01T09:00:00"),
        (dt.datetime, dt.datetime(2026, 1, 1, tzinfo=dt.UTC), "2026-01-01T00:00:00Z"),
        (dt.time, dt.time(9, 30), "09:30:00"),
        (dt.timedelta, dt.timedelta(hours=1), "PT1H"),
    ],
)
@pytest.mark.parametrize("bound", ["ge", "gt", "le", "lt"])
def test_a_bound_on_a_date_a_time_or_a_duration_is_in_the_schema(of, value, written, bound):
    """JSON Schema has no keyword for such a bound, so it is in ``x-limits``, as its type is written in JSON."""
    limited = schema_of(Annotated[of, Param(**{bound: value})])
    assert limited == {**schema_of(of), "x-limits": {bound: written}}


@pytest.mark.parametrize(
    ("hint", "limits"),
    [
        (Annotated[dt.timedelta, Param(multiple_of=dt.timedelta(minutes=15))], {"multiple_of": "PT15M"}),
        (Annotated[Table, Param(min_length=1, max_length=4)], {"min_length": 1, "max_length": 4}),
        (Annotated[dt.date, Interval(ge=DAY, lt=dt.date(2027, 1, 1))], {"ge": "2026-01-01", "lt": "2027-01-01"}),
        (condecimal(max_digits=4, decimal_places=2), {"max_digits": 4, "decimal_places": 2}),
        (Annotated[str, StringConstraints(ascii_only=True)], {"ascii_only": True}),
        (AwareDatetime, {"timezone": "aware"}),
        (PastDatetime, {"now": "past"}),
        (FutureDate, {"now": "future"}),
        (HttpUrl, {"allowed_schemes": ["http", "https"]}),
        (RedisDsn, {"allowed_schemes": ["redis", "rediss"], "host_required": True}),
        (MongoDsn, {"allowed_schemes": ["mongodb", "mongodb+srv"]}),
        (FiniteFloat, {"allow_inf_nan": False}),
    ],
)  # fmt: skip
def test_every_other_limit_json_schema_has_no_keyword_for_is_in_the_schema(hint, limits):
    assert schema_of(hint)["x-limits"] == schema_written_of(hint)["x-limits"] == limits


def test_an_output_is_described_as_it_is_written_and_an_input_as_it_is_read():
    """Each is one of pydantic's two modes of a JSON schema. A limit is where the value it is about is."""
    as_days = PlainSerializer(lambda day: day.toordinal(), return_type=int)
    numbered = Annotated[dt.date, Param(ge=DAY), as_days]
    assert schema_of(numbered) == FROM_DAY_SCHEMA
    assert schema_written_of(numbered) == {"type": "integer"}

    texts = Annotated[dt.date, Param(ge=DAY), BeforeValidator(str, json_schema_input_type=str)]
    assert schema_of(texts) == {"type": "string"}
    assert schema_written_of(texts) == FROM_DAY_SCHEMA


def test_a_bound_on_a_decimal_is_a_keyword_where_it_is_given_and_a_limit_where_it_is_written():
    """A caller may give a number, and conductor writes text, which JSON Schema has no keyword to bound."""
    price = Annotated[Decimal, Param(ge=0, multiple_of=Decimal("0.5"))]
    assert schema_of(price) == {
        "anyOf": [{"type": "number", "minimum": 0, "multipleOf": 0.5}, {"type": "string"}]
    }
    assert schema_written_of(price) == {
        "type": "string",
        "x-limits": {"ge": 0, "multiple_of": "0.5"},
    }


def test_a_hosts_model_passes_the_schema_of_the_output_it_is_written_on():
    """Its computed field is there, and a duration it writes as a number is one."""

    class Booked(BaseModel):
        model_config = ConfigDict(**{**JSON_CONFIG, "ser_json_timedelta": "float"}, extra="forbid")
        nights: int
        each: dt.timedelta

        @computed_field
        @property
        def days(self) -> int:
            return self.nights + 1

    value = json.loads(Booked(nights=2, each=dt.timedelta(hours=1)).model_dump_json())
    assert value == {"nights": 2, "each": 3600.0, "days": 3}
    assert Draft202012Validator(schema_written_of(Booked)).is_valid(value)
    assert Draft202012Validator(schema_of(Booked)).is_valid({"nights": 2, "each": "PT1H"})


class _Price(BaseModel):
    """A model with every way to be written as something else than its fields."""

    model_config = ConfigDict(ser_json_timedelta="float")

    amount: int
    day: dt.date = DAY
    lasts: dt.timedelta = dt.timedelta(hours=1)
    note: str = Field(default="", exclude=True)

    @computed_field
    @property
    def text(self) -> str:
        return f"{self.amount} kr"

    @field_serializer("day")
    def year(self, day: dt.date) -> int:
        return day.year


class _Priced(TypedDict):
    price: _Price
    prices: list[_Price]
    length: Annotated[int, PlainSerializer(lambda length: f"{length} m", return_type=str)]


class _PriceList(BaseModel):
    model_config = ConfigDict(**JSON_CONFIG)

    table: Table[_Priced]
    price: _Price


_PRICED = {"price": _Price(amount=3), "prices": [_Price(amount=4)], "length": 5}


@pytest.mark.parametrize(
    ("hint", "value"),
    [
        (Table[_Priced], [_PRICED]),
        (list[Table[_Priced]], [[_PRICED]]),
        (_PriceList, _PriceList(table=[_PRICED], price=_Price(amount=3))),
        (Series[_Priced], [_PRICED]),
    ],
    ids=["a-table", "in-a-list", "in-a-model", "a-series-of-the-rows"],
)
def test_what_a_run_writes_of_a_type_with_serializers_passes_the_schema_of_its_output(hint, value):
    """A table writes a cell as the fields it keeps, which no serializer touches, and a ``Series`` by the serializers."""

    def give():
        return value

    give.__annotations__ = {"return": hint}
    registry = NodeRegistry()
    graph = Graph.compile(make_graph(registry.node("give")(give)), registry)
    written = json.loads(graph.run_sync().outputs_to_json())
    refused = Draft202012Validator(graph.schemas.outputs_schema()).iter_errors(written)
    assert [error.message for error in refused] == []
    Draft202012Validator(graph.outputs["result"].json_schema).validate(written["result"])


@host_type("grade", title="Grade")
class Grade(int):
    """A class of a host's, whose bound pydantic checks by comparing two values."""

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> CoreSchema:
        return core_schema.no_info_plain_validator_function(
            cls,
            serialization=core_schema.plain_serializer_function_ser_schema(int),
            metadata={"pydantic_js_functions": [lambda *_: {"type": "integer"}]},
        )


def test_the_bounds_of_a_hosts_own_class_are_in_x_limits():
    assert schema_of(Annotated[Grade, Param(ge=1, lt=6)]) == {
        "type": "integer",
        "x-limits": {"ge": 1, "lt": 6},
    }


def test_the_length_of_bytes_counts_bytes_and_not_characters():
    """``maxLength`` would count the base64 text, and refuse four bytes, which are eight characters."""
    assert schema_of(Annotated[bytes, Param(min_length=1, max_length=4)]) == {
        "type": "string",
        "contentEncoding": "base64url",
        "x-limits": {"min_length": 1, "max_length": 4},
    }


def test_a_tables_rows_are_counted_in_x_limits_alone():
    counted = schema_of(Annotated[Table, Param(min_length=1)])
    assert counted == {**schema_of(Table), "x-limits": {"min_length": 1}}


def test_a_decimals_limit_is_said_once():
    """A decimal's schema has its number's inside it, where the limit isn't said again."""
    assert schema_of(Annotated[Decimal, AllowInfNan(False)]) == {
        "anyOf": [{"type": "number"}, {"type": "string"}],
        "x-limits": {"allow_inf_nan": False},
    }


def test_a_bound_with_a_time_zone_is_written_in_utc():
    """Python counts two values of one moment equal, so either may be the bound a hint keeps."""
    # no other test bounds a hint by this moment, whose hint would then be kept for this one
    one_in_the_morning = dt.datetime(2026, 3, 1, 1, tzinfo=AN_HOUR_AHEAD)
    assert schema_of(Annotated[dt.datetime, Param(ge=one_in_the_morning)])["x-limits"] == {
        "ge": "2026-03-01T00:00:00Z"
    }
    first_of_all = dt.datetime.min.replace(tzinfo=AN_HOUR_AHEAD)  # in UTC it is before year 1
    assert schema_of(Annotated[dt.datetime, Param(ge=first_of_all)])["x-limits"] == {
        "ge": "0001-01-01T00:00:00+01:00"
    }


@host_type("rank", title="Rank")
class Rank(Grade):
    @classmethod
    def __get_pydantic_json_schema__(cls, schema: Any, handler: Any) -> dict[str, Any]:
        return {"type": "integer", "x-limits": "see the handbook"}


@host_type("visit", title="Visit")
class Visit(BaseModel):
    model_config = ConfigDict(frozen=True)

    day: dt.date = Field(ge=DAY, json_schema_extra={"x-limits": {"season": "winter", "ge": "mine"}})


def test_conductors_limits_show_whatever_x_limits_a_host_writes():
    assert schema_of(Rank)["x-limits"] == "see the handbook"
    assert schema_of(Annotated[Rank, Param(ge=1)]) == {"type": "integer", "x-limits": {"ge": 1}}
    assert schema_of(Visit)["properties"]["day"]["x-limits"] == {
        "season": "winter",
        "ge": "2026-01-01",
    }


class OrNothing:
    """A host's own way to write a schema: it puts the schema it is handed in a tuple, and names a key by a number."""

    def __get_pydantic_json_schema__(self, schema: Any, handler: Any) -> dict[str, Any]:
        handed = handler(schema)
        return {
            "anyOf": (handed, {"type": "null"}),
            "x-handed": sorted(handed),
            "x-names": {1: "one"},
        }


def test_a_hosts_own_schema_is_kept_as_it_is_and_sees_no_key_of_conductors():
    def take(day: Annotated[dt.date, Param(ge=DAY), OrNothing()]) -> str:
        return "taken"

    described = node("take", title="Take", description="Takes a day.")(take).describe()
    assert described.inputs["day"].json_schema == {
        "anyOf": (FROM_DAY_SCHEMA, {"type": "null"}),
        "x-handed": ["format", "type", "x-limits"],
        "x-names": {1: "one"},
        "x-limits": {"ge": "2026-01-01"},
    }


class Tree(BaseModel):
    """A model whose JSON schema is a ``$ref`` to its own definition, since it holds itself."""

    children: "list[Tree]" = []


def span(of: str) -> dict[str, Any]:
    """Returns a JSON schema with a definition of its own, ``Point``, of the JSON type ``of``."""
    return {
        "type": "object",
        "properties": {"start": {"$ref": "#/$defs/Point"}},
        "$defs": {"Point": {"type": of}},
    }


SPAN = Annotated[dict, WithJsonSchema(span("integer"))]
OTHER_SPAN = Annotated[dict, WithJsonSchema(span("string"))]
TREE = Annotated[dict, WithJsonSchema(Tree.model_json_schema())]


@pytest.mark.parametrize(
    ("hint", "taken", "refused"),
    [
        (SPAN, {"start": 1}, {"start": "a"}),
        (list[SPAN], [{"start": 1}], [{"start": "a"}]),
        (SPAN | str, {"start": 1}, {"start": "a"}),
        # two definitions of one name are told apart
        (tuple[SPAN, OTHER_SPAN], [{"start": 1}, {"start": "a"}], [{"start": 1}, {"start": 1}]),
        (TREE, {"children": [{"children": []}]}, {"children": [{"children": 1}]}),
    ],
    ids=["alone", "in-a-list", "in-a-union", "two-of-one-name", "recursive"],
)
def test_a_schema_a_host_writes_may_have_definitions_of_its_own(hint, taken, refused):
    described = Draft202012Validator(schema_of(hint))

    assert described.is_valid(taken)
    assert not described.is_valid(refused)


@pytest.mark.parametrize("written", [span("integer"), Tree.model_json_schema()])
def test_a_class_may_describe_itself_by_a_schema_with_definitions_of_its_own(written):
    """Pydantic looks up a ``$ref`` such a class gives at once, before the rest of the type is written."""
    host = host_class("Drawn", core_schema.any_schema(), lambda handler: written)

    described = Draft202012Validator(schema_of(list[host]))

    assert described.is_valid([{"start": 1, "children": []}])
    assert not described.is_valid([{"start": "a", "children": 1}])


def of(**written: Any) -> Any:
    """Returns a type a host describes with the JSON schema ``written``."""
    return Annotated[dict, WithJsonSchema(written)]


POINT = {"Point": {"type": "integer", "properties": {"x": {"type": "integer"}}}}

#: Schemas with a ``$ref`` that is no plain name of a definition. Each is right on its own, but for the last.
UNUSUAL_REFS = {
    "root": {"type": "object", "properties": {"kids": {"$ref": "#"}}},
    "definitions": {"$ref": "#/definitions/Point", "definitions": POINT},
    "deeper": {"properties": {"x": {"$ref": "#/$defs/Point/properties/x"}}, "$defs": POINT},
    "escaped": {"properties": {"x": {"$ref": "#/$defs/a~1b"}}, "$defs": {"a/b": {"type": "null"}}},
    "anchor": {"$ref": "#p", "$defs": {"Point": {"$anchor": "p", "type": "integer"}}},
    "nowhere": {"$ref": "#/$defs/Gone"},
}


@pytest.mark.parametrize("written", UNUSUAL_REFS.values(), ids=UNUSUAL_REFS)
def test_a_ref_only_the_hosts_own_schema_can_follow_is_kept_as_it_is_written(written):
    assert schema_of(of(**written)) == written
    assert schema_of(list[of(**written)]) == {"type": "array", "items": written}

    host = host_class("Drawn", core_schema.any_schema(), lambda handler: dict(written))
    reference = {**written}
    if "$ref" in reference:
        reference["allOf"] = [{"$ref": reference.pop("$ref")}]
    assert schema_of(host) == reference


def test_only_a_ref_is_changed_where_two_definitions_share_a_name():
    """A text that reads like a ``$ref`` is the host's own, but in a discriminator's mapping it names a schema."""

    def named(kind: str) -> Any:
        return of(
            properties={
                "const": {"$ref": "#/$defs/Point"},
                "said": {"const": "#/$defs/Point", "description": "#/$defs/Point"},
                "either": {"discriminator": {"mapping": {"p": "#/$defs/Point"}}},
            },
            **{"$defs": {"Point": {"type": kind}}},
        )

    first, second = schema_of(tuple[named("integer"), named("string")])["prefixItems"]

    refs = {part["properties"]["const"]["$ref"] for part in (first, second)}
    assert len(refs) == 2 and "#/$defs/Point" not in refs
    for part in (first, second):
        assert part["properties"]["said"] == {
            "const": "#/$defs/Point",
            "description": "#/$defs/Point",
        }
        mapping = part["properties"]["either"]["discriminator"]["mapping"]
        assert mapping == {"p": part["properties"]["const"]["$ref"]}


@pytest.mark.parametrize("mapping", [None, ["#/$defs/A"], {"a": 1}], ids=["none", "list", "number"])
def test_a_discriminators_mapping_that_names_no_schema_is_kept_as_it_is_written(mapping: Any):
    written = {"type": "object", "discriminator": {"propertyName": "kind", "mapping": mapping}}

    assert schema_of(of(**written)) == written


def test_an_event_type_may_hold_a_type_with_definitions_of_its_own():
    """A registry checks that its events can be written as JSON, with the same generator."""

    class Moved(BaseModel):
        by: SPAN  # type: ignore[valid-type]

    assert NodeRegistry(event_type=Moved).event_type is Moved


def host_class(name: str, schema: Any, described: Any = None) -> Any:
    """Returns a host's class checked by the core ``schema``, whose JSON schema is what ``described`` gives, if any."""

    class Host:
        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> Any:
            return schema

        if described is not None:

            @classmethod
            def __get_pydantic_json_schema__(cls, schema: Any, handler: Any) -> dict[str, Any]:
                return described(handler)

    Host.__name__ = Host.__qualname__ = name
    return host_type(name.lower(), title=name)(Host)


@pytest.mark.parametrize(
    ("handed", "limits"),
    [
        (core_schema.date_schema(ge=DAY), {"ge": "2026-01-01"}),
        (core_schema.bytes_schema(max_length=4), {"max_length": 4}),
        (
            core_schema.str_schema(pattern=re.compile("^a", re.IGNORECASE)),
            {"pattern": "^a", "pattern_flags": "i"},
        ),
    ],
)
def test_a_limit_in_the_core_schema_a_host_describes_its_class_by_is_shown(handed, limits):
    checked = core_schema.no_info_plain_validator_function(
        str, serialization=core_schema.to_string_ser_schema()
    )
    described = host_class("Handed", checked, lambda handler: handler(handed))
    assert schema_of(described)["x-limits"] == limits


def test_a_validator_that_names_an_input_type_is_described_by_that_types_limits_alone():
    from_a_number = BeforeValidator(dt.date.fromordinal, json_schema_input_type=int)
    assert schema_of(Annotated[dt.date, Param(ge=DAY), from_a_number]) == {"type": "integer"}

    a_moment = Annotated[dt.datetime, Field(le=dt.datetime(2030, 1, 1))]
    from_a_moment = BeforeValidator(dt.datetime.date, json_schema_input_type=a_moment)
    assert schema_of(Annotated[dt.date, Param(ge=DAY), from_a_moment])["x-limits"] == {
        "le": "2030-01-01T00:00:00"
    }


@host_type("letter", title="Letter")
class Letter(BaseModel):
    """A text given as bytes, and bytes given as a text. Neither length counts what is given."""

    model_config = ConfigDict(**JSON_CONFIG, frozen=True)

    body: Annotated[
        str, BeforeValidator(bytes.decode, json_schema_input_type=bytes), Field(max_length=4)
    ]
    seal: Annotated[
        bytes, BeforeValidator(str.encode, json_schema_input_type=str), Field(max_length=4)
    ]


def test_a_limit_after_a_validator_that_names_an_input_type_is_not_put_on_that_type():
    assert schema_of(Letter)["properties"]["body"] == {
        "type": "string",
        "contentEncoding": "base64url",
        "title": "Body",
    }
    assert schema_of(Letter)["properties"]["seal"] == {"type": "string", "title": "Seal"}


@host_type("parcel", title="Parcel")
class Parcel(BaseModel):
    """A model whose fields a host checks alone. Pydantic gives such a validator the input type ``Any``."""

    model_config = ConfigDict(frozen=True)

    weight: Annotated[int, PlainValidator(int), Field(ge=1)]
    label: Annotated[str, PlainValidator(str), Field(max_length=4)]
    height: Annotated[int, PlainValidator(int), Field(ge=1), WithJsonSchema({"type": "integer"})]


def test_a_limit_after_a_validator_that_checks_alone_is_shown():
    assert schema_of(Parcel)["properties"] == {
        "weight": {"title": "Weight", "x-limits": {"ge": 1}},
        "label": {"title": "Label", "x-limits": {"max_length": 4}},
        "height": {"type": "integer", "title": "Height", "x-limits": {"ge": 1}},
    }


def test_a_hosts_keys_in_x_limits_are_text_beside_conductors():
    noted = WithJsonSchema({"type": "string", "x-limits": {1: "first", None: "no day"}})
    assert schema_of(Annotated[dt.date, Param(ge=DAY), noted])["x-limits"] == {
        "1": "first",
        "None": "no day",
        "ge": "2026-01-01",
    }


BOUND, OTHER = core_schema.date_schema(ge=DAY), core_schema.date_schema(ge=dt.date(2020, 1, 1))


@pytest.mark.parametrize(
    "schema",
    [
        core_schema.json_or_python_schema(json_schema=BOUND, python_schema=OTHER),
        core_schema.lax_or_strict_schema(lax_schema=BOUND, strict_schema=OTHER),
        core_schema.lax_or_strict_schema(lax_schema=OTHER, strict_schema=BOUND, strict=True),
        core_schema.chain_schema([BOUND, OTHER]),
        core_schema.with_default_schema(BOUND, default=DAY),
        core_schema.no_info_after_validator_function(lambda day: day, BOUND),
        core_schema.no_info_before_validator_function(
            lambda day: day, OTHER, json_schema_input_schema=BOUND
        ),
    ],
    ids=[
        "json-or-python",
        "lax-or-strict",
        "strict",
        "chain",
        "default",
        "validator",
        "input type",
    ],
)
def test_the_limit_of_the_side_pydantic_describes_shows_beside_a_hosts_x_limits(schema):
    """The host's ``x-limits`` is on the field, around the schema that holds the limit."""

    class Held(BaseModel):
        model_config = ConfigDict(frozen=True)

        day: host_class("Sided", schema) = Field(json_schema_extra={"x-limits": {"mine": 1}})

    held = schema_of(host_type("held", title="Held")(Held))
    assert held["properties"]["day"]["x-limits"] == {"mine": 1, "ge": "2026-01-01"}


@host_type("scan", title="Scan")
class Scan(BaseModel):
    """A model whose limits come after a validator, where pydantic checks them on the value and not by a key."""

    model_config = ConfigDict(**JSON_CONFIG, frozen=True)

    image: Annotated[bytes, AfterValidator(bytes), Field(max_length=4)]
    pages: Annotated[dict[str, int], AfterValidator(dict), Field(max_length=4)]
    notes: Annotated[list[str], AfterValidator(list), Field(max_length=4)]
    name: Annotated[str, AfterValidator(str.strip), Field(max_length=4)]
    page: Annotated[HttpUrl, Field(max_length=20)]
    # no other test bounds a hint by this moment, as the UTC test says
    at: Annotated[
        dt.datetime,
        AfterValidator(dt.datetime.astimezone),
        Field(ge=dt.datetime(2026, 5, 1, 1, tzinfo=AN_HOUR_AHEAD)),
    ]


def test_a_length_after_a_validator_has_a_keyword_only_where_it_says_the_same():
    schema = schema_of(Scan)
    fields = schema["properties"]
    assert fields["image"] == {
        "type": "string",
        "contentEncoding": "base64url",
        "title": "Image",
        "x-limits": {"max_length": 4},
    }
    assert "maxLength" not in fields["pages"] and fields["pages"]["x-limits"] == {"max_length": 4}
    assert fields["notes"]["maxItems"] == 4 and "x-limits" not in fields["notes"]
    assert fields["name"] == {"type": "string", "maxLength": 4, "title": "Name"}
    assert fields["page"]["maxLength"] == 20 and "max_length" not in fields["page"]["x-limits"]
    scan = Scan(
        image=b"\xff\xfe\xfd\xfc",
        pages={},
        notes=[],
        name="a",
        page="https://a.dk/",
        at=dt.datetime(2026, 6, 1, tzinfo=dt.UTC),
    )
    Draft202012Validator(schema).validate(json.loads(scan.model_dump_json()))


def test_a_bound_after_a_validator_is_written_in_utc_too():
    assert schema_of(Scan)["properties"]["at"]["x-limits"] == {"ge": "2026-05-01T00:00:00Z"}


type FromOne = Annotated[Grade, Param(ge=1)]


def test_a_bound_of_a_hosts_class_is_in_x_limits_inside_a_type_alias():
    assert schema_of(list[FromOne])["$defs"]["FromOne"] == {
        "type": "integer",
        "x-limits": {"ge": 1},
    }
    # draft-07 ignores a key beside a $ref, so a second bound sits beside an allOf
    assert schema_of(list[Annotated[FromOne, Param(lt=6)]])["items"] == {
        "allOf": [{"$ref": "#/$defs/FromOne"}],
        "x-limits": {"lt": 6},
    }


def test_a_limit_json_schema_has_a_keyword_for_is_written_with_it_alone():
    assert schema_of(Annotated[int, Param(ge=1, multiple_of=2)]) == {
        "type": "integer",
        "minimum": 1,
        "multipleOf": 2,
    }
    assert schema_of(Annotated[str, Param(min_length=1, pattern="^a")]) == {
        "type": "string",
        "minLength": 1,
        "pattern": "^a",
    }


@pytest.mark.parametrize(
    ("flags", "letters"),
    [(re.IGNORECASE, "i"), (re.MULTILINE | re.DOTALL, "ms"), (re.VERBOSE | re.ASCII, "ax")],
)
def test_a_pattern_with_flags_is_in_x_limits_and_never_in_pattern(flags, letters):
    """``pattern`` has no flags, so ``^a`` there would refuse ``"Ab"``, which the type takes."""
    limited = Annotated[str, Param(pattern=re.compile("^a", flags))]
    assert schema_of(limited) == {
        "type": "string",
        "x-limits": {"pattern": "^a", "pattern_flags": letters},
    }
    assert schema_of(Annotated[str, Param(pattern=re.compile("^a"))]) == {
        "type": "string",
        "pattern": "^a",
    }


class Booking(TypedDict):
    day: FROM_DAY


@host_type("stay", title="Stay")
class Stay(BaseModel):
    model_config = ConfigDict(frozen=True)

    day: dt.date = Field(ge=DAY)


type FromDay = FROM_DAY


@pytest.mark.parametrize(
    ("hint", "find"),
    [
        (list[FROM_DAY], lambda s: s["items"]),
        (dict[str, FROM_DAY], lambda s: s["additionalProperties"]),
        (tuple[FROM_DAY, int], lambda s: s["prefixItems"][0]),
        (FROM_DAY | None, lambda s: s["anyOf"][0]),
        (FROM_DAY | int, lambda s: s["anyOf"][0]),
        (Series[FROM_DAY], lambda s: s["items"]),
        (Booking, lambda s: s["properties"]["day"]),
        (Stay, lambda s: s["properties"]["day"]),
        (list[FromDay], lambda s: s["$defs"]["FromDay"]),
        (
            Table[Booking],
            lambda s: s["anyOf"][1]["properties"]["columns"]["prefixItems"][0]["properties"][
                "values"
            ]["items"],
        ),
        (Table[Booking], lambda s: s["anyOf"][0]["items"]["properties"]["day"]),
    ],
)
def test_a_limit_inside_a_type_is_in_the_schema(hint, find):
    found = find(schema_of(hint))
    assert {key: found[key] for key in found if key != "title"} == FROM_DAY_SCHEMA


CELLS = {
    "bool": [True, None],
    "int": [1, None],
    "float": [1.5, None],
    "str": ["a", None],
    "bytes": [b"\xff\xfe", None],
    "date": [DAY, None],
    "datetime": [dt.datetime(2026, 1, 1, 9), None],
    "time": [dt.time(9), None],
    "timedelta": [dt.timedelta(hours=1), None],
    "Decimal": [Decimal("1.50"), None],
    "json": [[1, 2], None],
}


#: A row type with a column of each word a table is written with, each named for its word.
Everything = TypedDict(
    "Everything",
    {
        "bool": bool | None,
        "int": int | None,
        "float": float | None,
        "str": str | None,
        "bytes": bytes | None,
        "date": dt.date | None,
        "datetime": dt.datetime | None,
        "time": dt.time | None,
        "timedelta": dt.timedelta | None,
        "Decimal": Decimal | None,
        "json": list[int] | None,
    },
)


def written(table: Any, frame: pl.DataFrame) -> Any:
    """Returns the JSON conductor writes for ``frame`` as a ``table``."""
    adapter = TypeAdapter(table, config=JSON_CONFIG)
    return json.loads(adapter.dump_json(adapter.validate_python(frame)))


def column_of(name: str, word: str, *cells: Any) -> dict[str, Any]:
    return {"columns": [{"name": name, "type": word, "values": [*cells]}]}


@pytest.mark.parametrize("table", [Table, Table[Everything]])
@pytest.mark.parametrize("rows", [2, 0])
def test_a_table_conductor_writes_passes_its_schema_whatever_its_columns(table, rows):
    """Every word a column is written with is one the schema names, and its cells pass."""
    given = written(table, pl.DataFrame(CELLS).head(rows))
    assert [column["type"] for column in given["columns"]] == list(CELLS)
    for schema in (schema_of(table), schema_written_of(table)):
        Draft202012Validator(schema).validate(given)


class _Visit(TypedDict):
    name: str
    day: dt.date
    note: str | None
    seen: Any


@with_config(ConfigDict(extra="forbid"))
class _OnlyName(TypedDict):
    name: str


class _Visits(BaseModel):
    model_config = ConfigDict(**JSON_CONFIG)

    visits: Table[_Visit]
    beside: Table | None = None


_ROW = {"name": "Ann", "day": "2026-01-01", "note": None, "seen": {"a": 1}}
_COLUMNS = {
    "columns": [
        {"name": "name", "type": "str", "values": ["Ann"]},
        {"name": "day", "type": "date", "values": ["2026-01-01"]},
        {"name": "note", "type": "str", "values": [None]},
        {"name": "seen", "type": "json", "values": [{"a": 1}]},
    ]
}


@pytest.mark.parametrize(
    ("hint", "given", "taken"),
    [
        *[
            (Table[_Visit], given, taken)
            for given, taken in [
                ([_ROW, _ROW], True),
                ([], True),
                ([{**_ROW, "note": "Late.", "seen": None}], True),
                ([{**_ROW, "beside": 1}], True),
                ([{key: _ROW[key] for key in _ROW if key != "note"}], False),
                ([{**_ROW, "day": None}], False),
                ([{**_ROW, "name": 1}], False),
                ([["Ann", "2026-01-01", None, None]], False),
                (_ROW, False),
                (_COLUMNS, True),
                ({"columns": [*_COLUMNS["columns"][:1], *_COLUMNS["columns"][2:]]}, False),
                ({**_COLUMNS, "rows": 1}, False),
                ("Ann", False),
                (None, False),
            ]
        ],
        (Table[_OnlyName], [{"name": "Ann"}], True),
        (Table[_OnlyName], [{"name": "Ann", "beside": 1}], False),
        (Table, [{"a": 1}, {"b": "x"}], True),
        (Table, [{}], True),
        (Table, [], True),
        (Table, [1], False),
        (Table, column_of("a", "int", 1, None), True),
        (Table, column_of("a", "int", "x"), False),
        (Table[_Visit] | None, None, True),
        (Table[_Visit] | None, [_ROW], True),
        (list[Table[_Visit]], [[_ROW], _COLUMNS], True),
        (list[Table[_Visit]], [_ROW], False),
        (Series[Table[_Visit]], [[_ROW], _COLUMNS], True),
        (dict[str, Table], {"a": [{"b": 1}]}, True),
        (_Visits, {"visits": [_ROW]}, True),
        (_Visits, {"visits": [_ROW], "beside": [{"b": 1}]}, True),
        (_Visits, {"visits": _COLUMNS, "beside": column_of("a", "int", 1)}, True),
        (_Visits, {"visits": [_ROW], "beside": [1]}, False),
        (Series[_Visit], [_ROW], True),
        (Series[_Visit], _COLUMNS, False),
    ],
)
def test_the_schema_of_an_input_takes_a_table_in_the_forms_a_caller_may_give_it(hint, given, taken):
    """A table is read from a list of rows or from the columns conductor writes, wherever in a type it is."""

    def take(value):
        return "taken"

    take.__annotations__ = {"value": hint, "return": str}
    registry = NodeRegistry()
    graph = Graph.compile(make_graph(registry.node("take")(take)), registry)
    try:
        read = graph.run_sync({"value": given}).status == "complete"
    except InvalidCallError:
        read = False

    assert read is taken
    for schema in (graph.inputs["value"].json_schema, schema_of(hint)):
        Draft202012Validator.check_schema(schema)
        assert Draft202012Validator(schema).is_valid(given) is taken
    assert Draft202012Validator(graph.schemas.inputs_schema()).is_valid({"value": given}) is taken


def test_the_schema_of_an_output_takes_a_table_only_as_conductor_writes_it():
    checks = Draft202012Validator(schema_written_of(Table[_Visit]))
    assert checks.is_valid(_COLUMNS)
    assert not checks.is_valid([_ROW])
    inside = Draft202012Validator(schema_written_of(_Visits))
    assert inside.is_valid({"visits": _COLUMNS, "beside": None})
    assert not inside.is_valid({"visits": [_ROW], "beside": None})


def test_a_row_type_with_no_fields_has_a_valid_schema():
    nothing = TypedDict("Nothing", {})
    schema = schema_of(Table[nothing])
    Draft202012Validator.check_schema(schema)
    checks = Draft202012Validator(schema)
    assert checks.is_valid(written(Table[nothing], pl.DataFrame()))
    assert not checks.is_valid(column_of("n", "int", 1))


def test_a_column_whose_cells_decide_its_type_may_be_written_with_any_word():
    class Loose(TypedDict):
        cell: Literal["a", "b"] | None

    checks = Draft202012Validator(schema_of(Table[Loose]))
    for cells in (["a", None], [None, None]):
        checks.validate(written(Table[Loose], pl.DataFrame({"cell": cells})))


@pytest.mark.parametrize(
    "given",
    [
        {},
        {"columns": [{"name": "n", "values": [1]}]},
        {"columns": [{"type": "int", "values": [1]}]},
        {"columns": [{"name": "n", "type": "int"}]},
        column_of("n", "number", 1),
        column_of("n", "int", "one"),
    ],
)
def test_a_tables_schema_refuses_what_a_table_refuses(given):
    """A column needs its ``name``, its ``type``, which is one of the words, and its ``values``, which are of it."""

    class Counted(TypedDict):
        n: int

    for table in (Table, Table[Counted]):
        checks = Draft202012Validator(schema_of(table))
        assert checks.is_valid(column_of("n", "int", 1))
        assert not checks.is_valid(given)
        with pytest.raises(ValueError):
            TypeAdapter(table).validate_python(given)
