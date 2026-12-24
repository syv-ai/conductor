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
from conductor import JSON_CONFIG, Param, Series, Table, host_type, node
from jsonschema import Draft202012Validator
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    FutureDate,
    HttpUrl,
    PastDatetime,
    StringConstraints,
    TypeAdapter,
    condecimal,
)
from pydantic_core import CoreSchema, core_schema

DAY = dt.date(2026, 1, 1)
FROM_DAY = Annotated[dt.date, Param(ge=DAY)]
FROM_DAY_SCHEMA = {"type": "string", "format": "date", "x-limits": {"ge": "2026-01-01"}}


def schema_of(hint: Any) -> dict[str, Any]:
    """Returns the JSON schema ``describe()`` gives an input of type ``hint``."""

    def take(value):
        return "taken"

    take.__annotations__ = {"value": hint, "return": str}
    described = node("take", title="Take", description="Takes a value.")(take).describe()
    # what a host gets, once the description has crossed JSON
    return json.loads(described.model_dump_json())["inputs"][0]["json_schema"]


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
        (Annotated[bytes, Param(min_length=1, max_length=4)], {"min_length": 1, "max_length": 4}),
        (Annotated[dt.date, Interval(ge=DAY, lt=dt.date(2027, 1, 1))], {"ge": "2026-01-01", "lt": "2027-01-01"}),
        (condecimal(max_digits=4, decimal_places=2), {"max_digits": 4, "decimal_places": 2}),
        (Annotated[str, StringConstraints(ascii_only=True)], {"ascii_only": True}),
        (AwareDatetime, {"timezone": "aware"}),
        (PastDatetime, {"now": "past"}),
        (FutureDate, {"now": "future"}),
        (HttpUrl, {"allowed_schemes": ["http", "https"]}),
    ],
)  # fmt: skip
def test_every_other_limit_json_schema_has_no_keyword_for_is_in_the_schema(hint, limits):
    assert schema_of(hint)["x-limits"] == limits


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
        (Series[FROM_DAY], lambda s: s),
        (Booking, lambda s: s["properties"]["day"]),
        (Stay, lambda s: s["properties"]["day"]),
        (list[FromDay], lambda s: s["$defs"]["FromDay"]),
        (
            Table[Booking],
            lambda s: s["properties"]["columns"]["prefixItems"][0]["properties"]["values"]["items"],
        ),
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
    Draft202012Validator(schema_of(table)).validate(given)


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
