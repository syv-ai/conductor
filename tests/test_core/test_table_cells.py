"""Tests of the one rule for a table's cells: a cell may change its type only when its value stays equal.

A table is given as rows, as a frame or as conductor's JSON for one. A cell that wouldn't stay equal is refused in every
form, for a bare ``Table`` and a declared column alike, and the refusal names the column and quotes no cell.
"""

import datetime
import functools
import json
import math
import tracemalloc
from collections import deque
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum, IntEnum
from ipaddress import IPv6Network
from types import MappingProxyType
from typing import Annotated, Any, Literal, NamedTuple, TypedDict
from uuid import UUID
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest
from conductor import (
    JSON_CONFIG,
    Ask,
    Graph,
    GraphRecord,
    InvalidCallError,
    NodeDeclarationError,
    Run,
    Table,
    host_type,
    make_graph,
    node,
)
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    RootModel,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    create_model,
    field_serializer,
    model_serializer,
    model_validator,
)
from pydantic_core import PydanticCustomError, core_schema

from .nodes import registry_of

NAIVE = datetime.datetime(2026, 1, 1, 10)
AWARE = NAIVE.replace(tzinfo=datetime.timezone(datetime.timedelta(hours=2)))
#: The year 0, and the year 10000, once counted in UTC.
BEFORE_YEAR_1 = datetime.datetime(1, 1, 1, tzinfo=datetime.timezone(datetime.timedelta(hours=23)))
AFTER_YEAR_9999 = datetime.datetime(
    9999, 12, 31, 23, tzinfo=datetime.timezone(datetime.timedelta(hours=-5))
)
ZONED_TIME = datetime.time(10, tzinfo=datetime.UTC)
NEW_YORK_TIME = datetime.time(10, tzinfo=ZoneInfo("America/New_York"))


@host_type("when", title="When")
class When(BaseModel, frozen=True):
    when: datetime.datetime


@host_type("clock", title="Clock")
class Clock(BaseModel, frozen=True):
    at: datetime.time


def _written(word: str, *cells: Any) -> dict[str, Any]:
    """A table of one column, as conductor writes it."""
    return {"columns": [{"name": "cell", "type": word, "values": list(cells)}]}


def _rows(*cells: Any) -> list[dict[str, Any]]:
    return [{"cell": cell} for cell in cells]


def _table_of(column: Any) -> TypeAdapter[Any]:
    """The check of a table with one column of the type ``column``, or of a bare table for ``None``."""
    row: Any = TypedDict("Row", {"cell": column})  # type: ignore[misc]  # the type is a test's parameter
    return TypeAdapter(Table if column is None else Table[row])


def _refusal(column: Any, table: Any) -> dict[str, Any]:
    """The one error a table with a column of ``column`` is refused with."""
    with pytest.raises(ValidationError) as refused:
        _table_of(column).validate_python(table)
    (error,) = refused.value.errors()
    assert error["ctx"]["column"] == "cell" and "column 'cell'" in error["msg"]
    return dict(error)


@pytest.mark.parametrize("number", [2**63, 2**127, 10**400], ids=["2**63", "2**127", "10**400"])
@pytest.mark.parametrize(
    ("column", "table_with"),
    [
        pytest.param(None, lambda number: _written("int", 1, number), id="JSON"),
        pytest.param(None, lambda number: _rows(1, number), id="rows"),
        pytest.param(None, lambda number: _rows([1, number]), id="rows-in-a-list"),
        pytest.param(None, lambda number: _rows({"x": 1}, {"x": number}), id="rows-in-a-dict"),
        pytest.param(int | None, lambda number: _rows(None, number), id="rows-declared"),
        pytest.param(list[int], lambda number: _rows([1, number]), id="rows-declared-list"),
    ],
)
def test_a_whole_number_an_int64_cannot_hold_is_refused_at_any_size(
    column: Any, table_with: Any, number: int
):
    """Polars raises for one past 128 bits, or puts a blank in its place, and picks a wider type for a smaller one."""
    error = _refusal(column, table_with(number))

    assert error["type"] == "column_not_saved"
    assert "has a whole number too big for an Int64" in error["msg"]
    assert str(number) not in error["msg"] + str(error["ctx"])


@pytest.mark.parametrize("cells", [(NAIVE, AWARE), (AWARE, None, NAIVE)])
@pytest.mark.parametrize(
    ("column", "table_of"),
    [
        pytest.param(None, lambda cells: _written("datetime", *cells), id="JSON"),
        pytest.param(
            datetime.datetime | None, lambda cells: _written("datetime", *cells), id="JSON-declared"
        ),
        pytest.param(None, lambda cells: _rows(*cells), id="rows"),
        pytest.param(None, lambda cells: _rows(list(cells)), id="rows-in-a-list"),
        pytest.param(datetime.datetime | None, lambda cells: _rows(*cells), id="rows-declared"),
        pytest.param(
            list[datetime.datetime | None],
            lambda cells: _rows(list(cells)),
            id="rows-declared-list",
        ),
        pytest.param(
            When | None,
            lambda cells: _rows(*(None if cell is None else {"when": cell} for cell in cells)),
            id="rows-declared-model",
        ),
        pytest.param(
            list[datetime.datetime | None],
            lambda cells: _written(
                "json", [None if cell is None else cell.isoformat() for cell in cells]
            ),
            id="JSON-declared-list",
        ),
    ],
)
def test_a_column_of_datetimes_with_and_without_a_time_zone_is_refused(
    column: Any, table_of: Any, cells: tuple[Any, ...]
):
    """Polars has one time zone per column, so it would change the cells of one kind into the other."""
    error = _refusal(column, table_of(cells))

    assert error["type"] == "cells_without_one_type"
    assert "2026" not in error["msg"]


@pytest.mark.parametrize(
    ("column", "table"),
    [
        pytest.param(None, _written("time", "10:00:00Z"), id="JSON"),
        pytest.param(None, _written("time", "10:00:00", "10:00:00+02:00"), id="JSON-mixed"),
        pytest.param(None, _rows(ZONED_TIME), id="rows"),
        # Python counts it equal to 10:00 with no zone, since New York has no one offset without a date
        pytest.param(None, _rows(NEW_YORK_TIME), id="rows-named-zone"),
        pytest.param(datetime.time, _rows(NEW_YORK_TIME), id="rows-named-zone-declared"),
        pytest.param(None, _rows("x", ZONED_TIME), id="rows-with-a-text"),
        pytest.param(None, _rows(ZONED_TIME, 5), id="rows-with-a-number"),
        pytest.param(None, _rows(["x", ZONED_TIME]), id="rows-in-a-list-with-a-text"),
        pytest.param(None, _rows({"x": "x"}, {"x": ZONED_TIME}), id="rows-in-a-dict-with-a-text"),
        pytest.param(None, _rows(Clock(at=ZONED_TIME)), id="rows-in-a-model"),
        pytest.param(datetime.time, _rows(datetime.time(9), ZONED_TIME), id="rows-declared"),
        pytest.param(list[datetime.time], _rows([ZONED_TIME]), id="rows-declared-list"),
        pytest.param(Clock, _rows({"at": ZONED_TIME}), id="rows-declared-model"),
        pytest.param(list[Clock], _rows([{"at": ZONED_TIME}]), id="rows-declared-list-of-models"),
    ],
)
def test_a_time_with_a_time_zone_is_refused(column: Any, table: Any):
    """Polars keeps no time zone for a time, so the zone would be lost."""
    error = _refusal(column, table)

    assert error["type"] == "cell_time_with_zone" and "a time in it has a time zone" in error["msg"]


@pytest.mark.parametrize("moment", [BEFORE_YEAR_1, AFTER_YEAR_9999])
@pytest.mark.parametrize(
    ("column", "table_with"),
    [
        pytest.param(None, lambda moment: _written("datetime", moment.isoformat()), id="JSON"),
        pytest.param(None, lambda moment: _rows(moment), id="rows"),
        pytest.param(datetime.datetime | None, lambda moment: _rows(None, moment), id="declared"),
        pytest.param(list[datetime.datetime], lambda moment: _rows([moment]), id="declared-list"),
        pytest.param(When, lambda moment: _rows({"when": moment}), id="declared-model"),
        pytest.param(None, lambda moment: pl.DataFrame({"cell": [moment]}), id="frame"),
        pytest.param(
            datetime.datetime, lambda moment: pl.DataFrame({"cell": [moment]}), id="frame-declared"
        ),
    ],
)
def test_a_datetime_whose_year_in_utc_python_has_no_date_for_is_refused(
    column: Any, table_with: Any, moment: datetime.datetime
):
    """A table holds a time with a zone in UTC, so one that is then in the year 0 or 10000 couldn't be written."""
    error = _refusal(column, table_with(moment))

    assert error["type"] == "column_not_saved"
    assert "has a date outside the years 1 to 9999" in error["msg"]


@pytest.mark.parametrize(
    ("column", "cells"),
    [
        pytest.param(None, pl.Series([2_932_897], dtype=pl.Int32).cast(pl.Date), id="date"),
        pytest.param(
            None, pl.Series([2**62]).cast(pl.Datetime("us")), id="datetime in microseconds"
        ),
        pytest.param(
            None, pl.Series([-(2**47)]).cast(pl.Datetime("ms")), id="datetime in milliseconds"
        ),
        # by its own clock it is the year 10000, though in UTC it is still 9999
        pytest.param(
            datetime.datetime,
            pl.Series(
                [datetime.datetime(9999, 12, 31, 23, 30, tzinfo=datetime.UTC)]
            ).dt.convert_time_zone("Europe/Copenhagen"),
            id="datetime in a time zone",
        ),
    ],
)
def test_a_frame_with_a_date_python_has_no_year_for_is_refused(column: Any, cells: pl.Series):
    error = _refusal(column, pl.DataFrame({"cell": cells}))

    assert error["type"] == "column_not_saved"
    assert "has a date outside the years 1 to 9999" in error["msg"]


COPENHAGEN = ZoneInfo("Europe/Copenhagen")
SUMMER = datetime.datetime(2026, 7, 1, 10, tzinfo=COPENHAGEN)
NEW_YORK = datetime.datetime(2026, 7, 1, 10, tzinfo=ZoneInfo("America/New_York"))
IN_UTC = [
    datetime.datetime(2026, 7, 1, 8, tzinfo=datetime.UTC),
    datetime.datetime(2026, 7, 1, 14, tzinfo=datetime.UTC),
]


@pytest.mark.parametrize(
    ("column", "table", "read"),
    [
        pytest.param(None, _written("datetime", SUMMER, NEW_YORK), IN_UTC, id="JSON"),
        pytest.param(None, _rows(SUMMER, NEW_YORK), IN_UTC, id="rows"),
        pytest.param(datetime.datetime, _rows(SUMMER, NEW_YORK), IN_UTC, id="rows-declared"),
        pytest.param(Any, _rows(SUMMER, NEW_YORK), IN_UTC, id="rows-declared-any"),
        pytest.param(
            list[datetime.datetime], _rows([SUMMER, NEW_YORK]), [IN_UTC], id="rows-declared-list"
        ),
        pytest.param(
            When,
            _rows({"when": SUMMER}, {"when": NEW_YORK}),
            [{"when": moment} for moment in IN_UTC],
            id="rows-declared-model",
        ),
        pytest.param(
            list[datetime.datetime],
            _written("json", [SUMMER, NEW_YORK]),
            [IN_UTC],
            id="JSON-declared-list",
        ),
        pytest.param(
            list[When],
            _written("json", [When(when=SUMMER), When(when=NEW_YORK)]),
            [[{"when": moment} for moment in IN_UTC]],
            id="JSON-declared-list-of-models",
        ),
        pytest.param(
            datetime.datetime,
            pl.DataFrame({"cell": pl.Series([SUMMER])}),
            IN_UTC[:1],
            id="frame-declared",
        ),
        # 02:30 comes twice as summer time ends, an hour apart
        pytest.param(
            datetime.datetime,
            _rows(
                datetime.datetime(2026, 10, 25, 2, 30, tzinfo=COPENHAGEN),
                datetime.datetime(2026, 10, 25, 2, 30, tzinfo=COPENHAGEN, fold=1),
            ),
            [
                datetime.datetime(2026, 10, 25, 0, 30, tzinfo=datetime.UTC),
                datetime.datetime(2026, 10, 25, 1, 30, tzinfo=datetime.UTC),
            ],
            id="both folds",
        ),
    ],
)
def test_datetimes_of_any_time_zones_are_kept_as_the_same_instants_in_utc(
    column: Any, table: Any, read: list[Any]
):
    tables = _table_of(column)

    kept = tables.validate_python(table)

    assert kept["cell"].to_list() == read
    assert tables.validate_json(tables.dump_json(kept)).equals(kept)


@pytest.mark.parametrize(
    "moment",
    [
        datetime.datetime(1, 1, 1, tzinfo=COPENHAGEN),
        datetime.datetime(9999, 12, 31, 23, tzinfo=ZoneInfo("America/New_York")),
    ],
)
def test_an_instant_that_leaves_pythons_years_in_utc_is_refused_in_a_named_zone_too(
    moment: datetime.datetime,
):
    error = _refusal(datetime.datetime, _rows(SUMMER, moment))

    assert error["type"] == "column_not_saved"
    assert "has a date outside the years 1 to 9999" in error["msg"]


@host_type("point", title="Point")
@dataclass(frozen=True)
class Point:
    x: int
    y: int


@dataclass
class Swapped:
    y: int
    x: int


class Named(BaseModel):
    name: str


class Aged(BaseModel):
    age: int


class Coordinates(NamedTuple):
    x: int
    y: int


class SwappedCoordinates(NamedTuple):
    y: int
    x: int


@pytest.mark.parametrize(
    "cells",
    [(Point(1, 2), Swapped(y=4, x=3)), (Coordinates(1, 2), SwappedCoordinates(y=4, x=3))],
    ids=["dataclasses", "named tuples"],
)
def test_values_of_two_classes_are_kept_by_the_names_of_their_fields(cells: tuple[Any, ...]):
    """Their fields come in another order, so one read by place would swap ``x`` and ``y``."""
    kept = _table_of(None).validate_python(_rows(*cells))

    assert kept["cell"].to_list() == [{"x": 1, "y": 2}, {"x": 3, "y": 4}]


class FailingMapping(Mapping[str, Any]):
    """A host's mapping whose reading raises ``error``."""

    def __init__(self, error: BaseException) -> None:
        self.error = error

    def __getitem__(self, key: str) -> Any:
        raise self.error

    def __iter__(self) -> Iterator[str]:
        raise self.error

    def __len__(self) -> int:
        return 1


class FailingList(list[Any]):
    def __iter__(self) -> Iterator[Any]:
        raise RuntimeError("a secret")


class LazyField:
    """A field that is loaded as it is read, as a database's are, and can't be."""

    def __get__(self, owner: object, kind: type) -> Any:
        if owner is None:
            return None
        raise RuntimeError("a secret")

    def __set__(self, owner: object, value: Any) -> None:
        pass


@dataclass
class Order:
    number: int
    lines: Any = LazyField()


@pytest.mark.parametrize(
    "cell",
    [
        FailingMapping(RuntimeError("a secret")),
        FailingList([1]),
        Order(1),
        [Order(1)],
        {"order": Order(1)},
    ],
    ids=["a mapping", "a list", "a lazy field", "one in a list", "one in a dict"],
)
def test_a_cell_whose_own_code_raises_is_refused_without_its_message(cell: Any):
    error = _refusal(None, _rows(cell))

    assert error["type"] == "cell_unreadable" and "secret" not in error["msg"]


@host_type("address", title="Address")
@dataclass(frozen=True)
class Address:
    city: str
    code: str


@host_type("person", title="Person")
@dataclass(frozen=True)
class Person:
    name: str
    address: Address | None = None


@pytest.mark.parametrize("column", [None, Any, Person])
@pytest.mark.parametrize("in_order", [True, False], ids=["the blank one first", "last"])
def test_a_dataclass_in_a_field_that_is_blank_in_another_cell_is_kept(column: Any, in_order: bool):
    cells = [Person("Ann"), Person("Bo", Address("Aarhus", "8000"))]
    read = [
        {"name": "Ann", "address": None},
        {"name": "Bo", "address": {"city": "Aarhus", "code": "8000"}},
    ]
    order = 1 if in_order else -1

    kept = _table_of(column).validate_python(_rows(*cells[::order]))

    assert kept["cell"].to_list() == read[::order]


@pytest.mark.parametrize("before", [(), ({"x": 1},)], ids=["first", "second"])
@pytest.mark.parametrize("error", [MemoryError, KeyboardInterrupt])
def test_running_out_of_memory_or_an_interrupt_is_not_a_fault_of_the_table(
    error: type[BaseException], before: tuple[Any, ...]
):
    with pytest.raises(error):
        _table_of(None).validate_python(_rows(*before, FailingMapping(error())))


@dataclass(frozen=True)
class SubPoint(Point):
    pass


class Box[T](BaseModel):
    item: T


class Position(NamedTuple):
    x: int
    y: int


@pytest.mark.parametrize(
    ("cells", "read"),
    [
        ((Point(1, 2), SubPoint(3, 4)), [{"x": 1, "y": 2}, {"x": 3, "y": 4}]),
        ((Box[int](item=1), Box(item=2)), [{"item": 1}, {"item": 2}]),
        ((Coordinates(1, 2), Position(3, 4)), [{"x": 1, "y": 2}, {"x": 3, "y": 4}]),
    ],
    ids=["a subclass", "a generic model", "named tuples"],
)
def test_values_of_two_classes_with_the_same_fields_are_kept(
    cells: tuple[Any, ...], read: list[Any]
):
    assert _table_of(None).validate_python(_rows(*cells))["cell"].to_list() == read


@dataclass
class Pair:
    left: Any = None
    right: Any = None


def _list_holding_itself() -> Any:
    looped: list[Any] = []
    looped += [looped, looped]
    return looped


def _dict_whose_children_hold_it() -> Any:
    parent: dict[str, Any] = {}
    parent["children"] = [{"parent": parent}, {"parent": parent}]
    return parent


def _dataclass_holding_itself() -> Any:
    looped = Pair()
    looped.left = looped.right = looped
    return looped


@pytest.mark.timeout(20)
@pytest.mark.parametrize(
    "looped", [_list_holding_itself, _dict_whose_children_hold_it, _dataclass_holding_itself]
)
def test_a_cell_that_holds_itself_twice_is_refused(looped: Any):
    """A walk that followed each way round would double at every step and never end, so the limit only has to be
    far above the few milliseconds the refusal takes."""
    error = _refusal(None, _rows(looped()))

    assert error["type"] == "cell_nested_too_deep" and "holds itself" in error["msg"]


def test_a_cell_that_holds_one_list_many_times_is_kept():
    shared: list[Any] = [1]
    for _ in range(10):
        shared = [shared, shared]

    kept = _table_of(None).validate_python(_rows(shared))

    assert kept["cell"].to_list() == [shared]


class HostZone(datetime.tzinfo):
    """A host's time zone with no hash, as ``dateutil``'s are. An ``hours`` of ``None`` is a zone with no offset."""

    def __init__(self, hours: int | None) -> None:
        self.hours = hours

    def __eq__(self, other: object) -> bool:
        return isinstance(other, HostZone) and self.hours == other.hours

    def utcoffset(self, when: datetime.datetime | None) -> datetime.timedelta | None:
        return None if self.hours is None else datetime.timedelta(hours=self.hours)

    def dst(self, when: datetime.datetime | None) -> datetime.timedelta | None:
        return None

    def tzname(self, when: datetime.datetime | None) -> str:
        return "host"


@pytest.mark.parametrize("column", [None, datetime.datetime])
def test_a_datetime_in_a_time_zone_with_no_hash_is_kept_in_utc(column: Any):
    kept = _table_of(column).validate_python(_rows(NAIVE.replace(tzinfo=HostZone(2))))

    assert kept["cell"].to_list() == [AWARE.astimezone(datetime.UTC)]


class BrokenZone(HostZone):
    def utcoffset(self, when: datetime.datetime | None) -> datetime.timedelta | None:
        raise LookupError("a secret")


def test_a_datetime_whose_time_zone_raises_is_refused_without_its_message():
    error = _refusal(None, _rows(NAIVE.replace(tzinfo=BrokenZone(2))))

    assert error["type"] == "cell_unreadable" and "secret" not in error["msg"]


def test_a_datetime_in_a_time_zone_that_knows_no_offset_is_refused():
    """Python would take its time as the machine's own, and so keep another instant on each machine."""
    error = _refusal(None, _rows(NAIVE.replace(tzinfo=HostZone(None))))

    assert error["type"] == "cells_without_one_type"


DAY = datetime.date(2026, 1, 1)
#: Cells of one column that no one type keeps equal, by what they are.
UNEQUAL_CELLS: dict[str, list[Any]] = {
    "a yes or no and a number": [True, 2],
    "a yes or no and the number it equals": [True, 1],
    "a yes or no and a float": [False, 0.0],
    "a number and a text": ["x", 2],
    "a yes or no and a text": ["x", True],
    "a date and midnight": [DAY, datetime.datetime(2026, 1, 1)],
    "a date and a datetime with a time zone": [DAY, SUMMER],
    "a datetime with a time zone and a text": ["x", SUMMER],
    "a nan for a missing date": [DAY, math.nan],
    "a text and bytes": ["x", b"x"],
    "a whole number no float holds and a float": [2**53 + 1, 0.5],
    "a whole number past 64 bits no float holds and a float": [10**25, 0.5],
    "a whole number past 64 bits and a text": [2**64, "x"],
    "a decimal no float holds and a float": [Decimal("0.1"), 0.5],
    "a time in nanoseconds": [np.datetime64("2026-01-01T00:00:00.000000001", "ns")],
}

#: Objects polars would give each other's keys.
CELLS_OF_OTHER_KEYS = {
    "objects of different keys": [{"x": 1}, {"y": 1}],
    "an object and an empty one": [{"x": 1}, {}],
    "two models of different fields": [Named(name="Ann"), Aged(age=3)],
}


@pytest.mark.parametrize("column", [None, Any], ids=["bare", "Any"])
@pytest.mark.parametrize(
    "cells_of",
    [lambda *cells: cells, lambda *cells: [list(cells)], lambda *cells: [{"k": c} for c in cells]],
    ids=["cells", "in a list", "in objects"],
)
@pytest.mark.parametrize(
    ("cells", "code"),
    [
        *((cells, "cell_changed") for cells in UNEQUAL_CELLS.values()),
        *((cells, "cell_keys_differ") for cells in CELLS_OF_OTHER_KEYS.values()),
    ],
    ids=[*UNEQUAL_CELLS, *CELLS_OF_OTHER_KEYS],
)
def test_a_column_whose_type_would_change_a_cell_is_refused(
    column: Any, cells_of: Any, cells: list[Any], code: str
):
    """Such as ``2`` beside ``"x"``, which polars would keep as ``"2"``."""
    assert _refusal(column, _rows(*cells_of(*cells)))["type"] == code


def _peak_memory(call: Any) -> int:
    """The most bytes Python held at once for ``call``, which leaves out what polars itself holds."""
    tracemalloc.start()
    try:
        call()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize(
    ("column", "table_of"),
    [
        (None, lambda objects: _rows(*objects)),
        (Any, lambda objects: _rows(*objects)),
        (None, lambda objects: _written("json", *objects)),
        (Any, lambda objects: _written("json", *objects)),
        (Any, lambda objects: pl.DataFrame({"cell": pl.Series(objects, dtype=pl.Object)})),
        (None, lambda objects: _rows(objects)),
        (None, lambda objects: _rows(*([one] for one in objects))),
        (None, lambda objects: _rows(*({"k": [one]} for one in objects))),
    ],
    ids=[
        "rows",
        "rows of Any",
        "JSON",
        "JSON of Any",
        "a frame of Any",
        "in one list",
        "in lists",
        "in lists in objects",
    ],
)
def test_objects_of_different_keys_are_refused_before_polars_gives_each_the_keys_of_all(
    column: Any, table_of: Any
):
    """A thousand objects with a key each would be a million cells, of about 40 MB."""
    table = table_of([{f"k{number}": 1} for number in range(1000)])

    def refused() -> None:
        assert "have different keys" in _refusal(column, table)["msg"]

    assert _peak_memory(refused) < 5_000_000


def test_rows_with_a_column_each_are_kept_and_their_blanks_are_held_one_column_at_a_time():
    """A thousand columns of a thousand cells, which as Python lists held all at once are 8 MB."""
    tables = TypeAdapter(Table)
    rows = [{f"k{number}": 1} for number in range(1000)]
    kept = tables.validate_python(rows)

    assert kept.shape == (1000, 1000) and kept["k7"].drop_nulls().to_list() == [1]
    assert _peak_memory(lambda: tables.validate_python(rows)) < 5_000_000


def test_a_refusal_names_the_type_of_the_cell_and_what_it_would_become():
    error = _refusal(None, _rows("x", 2))

    assert "a value of type int in it would become a value of type str" in error["msg"]


@pytest.mark.parametrize(
    ("cells", "read"),
    [
        ([1, 2.5], [1.0, 2.5]),
        ([2**70, 0.5], [2.0**70, 0.5]),
        ([1, Decimal("1.5")], [Decimal("1.0"), Decimal("1.5")]),
        ([Decimal("0.5"), 0.25], [0.5, 0.25]),
        ([Decimal("1.0"), Decimal("1.25")], [Decimal("1.00"), Decimal("1.25")]),
        ([{"x": 1, "y": 2}, {"y": 2.5, "x": 3}], [{"x": 1, "y": 2.0}, {"x": 3, "y": 2.5}]),
    ],
    ids=[
        "a whole number and a float",
        "a whole number past 64 bits a float holds",
        "a whole number and a decimal",
        "a decimal a float holds",
        "decimals of two scales",
        "objects whose keys come in another order",
    ],
)
@pytest.mark.parametrize("column", [None, Any], ids=["bare", "Any"])
def test_a_number_may_change_its_type_while_it_stays_equal(
    column: Any, cells: list[Any], read: list[Any]
):
    tables = _table_of(column)

    kept = tables.validate_python(_rows(*cells))

    assert repr(kept["cell"].to_list()) == repr(read)
    assert tables.validate_json(tables.dump_json(kept)).equals(kept)


def test_a_float_keeps_its_sign_and_a_nan_stays_one():
    kept = _table_of(None).validate_python(_rows(-0.0, math.nan, None))

    assert repr(kept["cell"].to_list()) == "[-0.0, nan, None]"


@pytest.mark.parametrize(
    ("whole", "code"), [(2**63 - 1, "cell_changed"), (2**128, "column_not_saved")]
)
def test_a_blanked_cell_is_named_a_big_whole_number_only_when_it_is_one(whole: int, code: str):
    """Polars has no room for either number beside a tenth, and puts a blank in its place."""
    table = _rows(Decimal("0.1"), Decimal("9" * 38) if whole < 2**63 else whole)

    assert _refusal(None, table)["type"] == code


@pytest.mark.parametrize(
    ("table", "code"),
    [
        pytest.param(
            _written("Decimal", "1e60"), "cells_without_one_type", id="JSON decimal of 61 digits"
        ),
        pytest.param(_rows(Decimal("nan")), "cell_unreadable", id="decimal nan"),
        pytest.param(_rows("\ud800"), "cell_unreadable", id="a lone surrogate"),
        pytest.param(
            _rows(datetime.timedelta.max, datetime.timedelta(1)),
            "cell_changed",
            id="a long duration",
        ),
        pytest.param(_rows({"x": 1}, 5), "cell_changed", id="a dict and a number"),
        pytest.param(
            _rows({"x": 1}, {"x": {"y": 1}}), "cell_changed", id="a number and a dict inside a dict"
        ),
    ],
)
def test_a_cell_polars_raises_for_or_makes_blank_is_refused(table: Any, code: str):
    assert _refusal(None, table)["type"] == code


@pytest.mark.parametrize(
    ("table", "read"),
    [
        pytest.param(
            _written("datetime", "2026-01-01T10:00:00+02:00", None, "2026-01-01T10:00:00-05:00"),
            [
                datetime.datetime(2026, 1, 1, 8, tzinfo=datetime.UTC),
                None,
                datetime.datetime(2026, 1, 1, 15, tzinfo=datetime.UTC),
            ],
            id="times of different offsets are the same instants in UTC",
        ),
        pytest.param(
            _written("datetime", "0001-01-01T00:00:00", "9999-12-31T23:59:59.999999"),
            [datetime.datetime.min, datetime.datetime.max],
            id="the first and the last datetime",
        ),
        pytest.param(
            _written("date", "0001-01-01", "9999-12-31"),
            [datetime.date.min, datetime.date.max],
            id="the first and the last date",
        ),
        pytest.param(
            _written("int", -(2**63), None, 2**63 - 1),
            [-(2**63), None, 2**63 - 1],
            id="the first and the last whole number",
        ),
        pytest.param(
            _rows(NAIVE, np.datetime64("NaT", "us")), [NAIVE, None], id="numpy's blank time"
        ),
        pytest.param(
            _rows([1, None], [], None, [2]), [[1, None], [], None, [2]], id="lists with blanks"
        ),
        pytest.param(
            _rows({"x": 1, "y": None}, None, {"x": None, "y": [None]}),
            [{"x": 1, "y": None}, None, {"x": None, "y": [None]}],
            id="objects with blanks",
        ),
    ],
)
def test_a_table_with_nothing_lost_is_kept_and_its_json_reads_back(table: Any, read: list[Any]):
    tables = TypeAdapter(Table)

    kept = tables.validate_python(table)

    assert kept["cell"].to_list() == read
    assert tables.validate_json(tables.dump_json(kept)).equals(kept)


@host_type("label", title="Label")
class Label(str):
    """A text of a host's own, with a ``_fields`` that has nothing to do with a named tuple's."""

    _fields = None


@host_type("shade", title="Shade")
class Shade(Enum):
    DARK = "dark"


@host_type("priority", title="Priority")
class Priority(IntEnum):
    LOW = 1


UTC_MOMENT = AWARE.astimezone(datetime.UTC)
#: Cells a table keeps, by what they are: the type a row declares for them, the cells, and the cells as polars gives
#: them back, ``None`` where those are the same.
GOOD_CELLS: dict[str, tuple[Any, list[Any], list[Any] | None]] = {
    "bool": (bool, [True, False], None),
    "int": (int, [-(2**63), 2**63 - 1], None),
    "float": (float, [1.5, math.inf], None),
    "str": (str, ["", "a\x00é🙂"], None),
    "bytes": (bytes, [b"", b"\xff"], None),
    "date": (datetime.date, [datetime.date.min, datetime.date.max], None),
    "datetime": (datetime.datetime, [datetime.datetime.min, datetime.datetime.max], None),
    "time": (datetime.time, [datetime.time(23, 59, 59, 999999)], None),
    "timedelta": (datetime.timedelta, [datetime.timedelta(-1, 5)], None),
    "Decimal": (Decimal, [Decimal("1.25"), Decimal("-" + "9" * 30)], None),
    "UTC": (datetime.datetime, [UTC_MOMENT], None),
    "an offset": (datetime.datetime, [AWARE, UTC_MOMENT], [UTC_MOMENT, UTC_MOMENT]),
    "a named zone": (datetime.datetime, [SUMMER, NEW_YORK], IN_UTC),
    "a host's zone": (
        datetime.datetime,
        [NAIVE.replace(tzinfo=HostZone(2)), NAIVE.replace(tzinfo=HostZone(0))],
        [UTC_MOMENT, NAIVE.replace(tzinfo=datetime.UTC)],
    ),
    "a str of a host's own": (Label, [Label("a")], ["a"]),
    "an enum": (Shade, [Shade.DARK], ["dark"]),
    "an int enum": (Priority, [Priority.LOW], [1]),
    "a Literal": (Literal["a", "b"], ["a", "b"], None),
    "a list": (list[int], [[1, 2], []], None),
    "a list of lists": (list[list[str]], [[["a"], []], []], None),
    "a tuple": (tuple[int, ...], [(1, 2), ()], [[1, 2], []]),
    "a list of zoned datetimes": (
        list[datetime.datetime],
        [[SUMMER], [NEW_YORK]],
        [[IN_UTC[0]], [IN_UTC[1]]],
    ),
    "a dataclass": (Point, [Point(1, 2)], [{"x": 1, "y": 2}]),
    "a dataclass in a dataclass": (
        Person,
        [Person("Ann"), Person("Bo", Address("Aarhus", "8000"))],
        [
            {"name": "Ann", "address": None},
            {"name": "Bo", "address": {"city": "Aarhus", "code": "8000"}},
        ],
    ),
    "a model": (When, [When(when=SUMMER)], [{"when": IN_UTC[0]}]),
    "a list of models": (list[Clock], [[Clock(at=datetime.time(9))]], [[{"at": datetime.time(9)}]]),
    "Any": (Any, ["a", "b"], None),
}


class Tags(RootModel[list[str]]):
    """A model that is its root alone, so a table keeps it as a list."""


class Items(RootModel[list[Named]]):
    pass


class Doc(BaseModel):
    tags: Tags | None = None
    groups: list[Tags] = []
    items: Items = Items([])


class Pages(BaseModel):
    cover: Doc


class Span(BaseModel):
    """A model whose own JSON is a list, or has a field as a text. A table keeps its fields as they are."""

    start: int
    end: int

    @model_serializer
    def as_list(self) -> list[int]:
        return [self.start, self.end]


class Price(BaseModel):
    amount: int

    @field_serializer("amount")
    def in_words(self, amount: int) -> str:
        return f"{amount} EUR"


class Chapter(BaseModel):
    span: Span
    price: Price = Price(amount=3)


class Tagged(BaseModel, extra="allow"):
    name: str


@dataclass
class Numbers(list[int]):
    """A list with a name of its own, whose items are what polars keeps."""

    unit: str


def _numbers(*items: int) -> Numbers:
    numbers = Numbers("m")
    numbers.extend(items)
    return numbers


_DOC = Doc(tags=Tags(["a", "b"]), groups=[Tags(["c"]), Tags([])], items=Items([Named(name="Ann")]))
_DOC_READ = {"tags": ["a", "b"], "groups": [["c"], []], "items": [{"name": "Ann"}]}
#: Cells rows of a bare table keep, whose type a row can't declare, or that need none.
GOOD_BARE_CELLS: dict[str, tuple[list[Any], list[Any]]] = {
    "whole numbers, floats and a blank": ([1, None, 2.5], [1.0, None, 2.5]),
    "a host's str": ([Label("a")], ["a"]),
    "dataclasses": ([Point(1, 2), SubPoint(3, 4)], [{"x": 1, "y": 2}, {"x": 3, "y": 4}]),
    "a dataclass in a dataclass": (
        [Person("Bo", Address("Aarhus", "8000")), Person("Ann")],
        [
            {"name": "Bo", "address": {"city": "Aarhus", "code": "8000"}},
            {"name": "Ann", "address": None},
        ],
    ),
    "models": ([Named(name="Ann"), Named(name="Bo")], [{"name": "Ann"}, {"name": "Bo"}]),
    "named tuples": ([Coordinates(1, 2), Position(3, 4)], [{"x": 1, "y": 2}, {"x": 3, "y": 4}]),
    "named tuples in a list": ([[Coordinates(1, 2)]], [[{"x": 1, "y": 2}]]),
    "models with a list as their root": ([_DOC, _DOC], [_DOC_READ, _DOC_READ]),
    "one in a model": ([Pages(cover=_DOC)], [{"cover": _DOC_READ}]),
    "models with a JSON form of their own": (
        [Chapter(span=Span(start=1, end=2))],
        [{"span": {"start": 1, "end": 2}, "price": {"amount": 3}}],
    ),
    "a model with a key it doesn't declare": (
        [Tagged.model_validate({"name": "Ann", "age": 3})],
        [{"name": "Ann", "age": 3}],
    ),
    "an enum beside a blank": ([None, Shade.DARK], [None, "dark"]),
    "an enum in a list": ([[Shade.DARK]], [["dark"]]),
    "a list class that is a dataclass": ([[1], _numbers(2, 3)], [[1], [2, 3]]),
    "a tuple beside a list": ([(1, 2), [3]], [[1, 2], [3]]),
    "a range": ([range(3)], [[0, 1, 2]]),
    "a numpy array": ([np.array([1, 2])], [[1, 2]]),
    "numpy's numbers": ([np.int64(1), np.int64(2)], [1, 2]),
    "a polars Series": ([pl.Series([1, 2])], [[1, 2]]),
    "a mapping": ([MappingProxyType({"x": 1})], [{"x": 1}]),
    "a named zone and a host's": (
        [SUMMER, NAIVE.replace(tzinfo=HostZone(2))],
        [IN_UTC[0], UTC_MOMENT],
    ),
}


@pytest.mark.parametrize(("column", "cells", "read"), GOOD_CELLS.values(), ids=GOOD_CELLS.keys())
def test_good_cells_of_a_declared_column_are_never_refused(
    column: Any, cells: list[Any], read: list[Any] | None
):
    """Whatever raises as a column is made refuses it, so a mistake in making one would show only as good cells
    refused. This holds each kind of cell a table keeps, blank ones among them."""
    tables = _table_of(column | None if column is not Any else Any)

    kept = tables.validate_python(_rows(None, *cells, None))

    assert kept["cell"].to_list() == [None, *(cells if read is None else read), None]


@pytest.mark.parametrize(("cells", "read"), GOOD_BARE_CELLS.values(), ids=GOOD_BARE_CELLS.keys())
def test_good_cells_of_a_column_that_names_no_type_are_never_refused(
    cells: list[Any], read: list[Any]
):
    """In rows and in the ``values`` of a table's JSON, for a bare table and a column of ``Any``."""
    for column in (None, Any):
        for table in (_rows(*cells), _written("json", *cells)):
            assert _table_of(column).validate_python(table)["cell"].to_list() == read


@pytest.mark.parametrize("word", ["bool", "int", "str", "datetime", "Decimal", "timedelta", "time"])
@pytest.mark.parametrize("cells", [[], [None, None]], ids=["empty", "blank"])
def test_a_written_column_with_no_value_is_of_the_type_its_word_names(word: str, cells: list[Any]):
    tables = TypeAdapter(Table)

    kept = tables.validate_python(_written(word, *cells))

    assert kept["cell"].to_list() == cells
    assert json.loads(tables.dump_json(kept)) == _written(word, *cells)


@pytest.mark.parametrize("declared", [False, True], ids=["bare", "declared"])
@pytest.mark.parametrize(
    ("word", "kind", "cell", "read", "code"),
    [
        ("int", int, True, 1, "int_type"),
        ("int", int, "1", 1, "int_type"),
        ("date", datetime.date, 0, datetime.date(1970, 1, 1), "date_type"),
    ],
)
def test_a_tables_json_is_read_in_the_mode_of_its_reader(
    word: str, kind: Any, cell: Any, read: Any, code: str, declared: bool
):
    """A ``TypeAdapter`` is lax unless it is given ``strict=True``."""
    tables = _table_of(kind if declared else None)
    table = _written(word, cell)
    text = json.dumps(table)

    for kept in (tables.validate_python(table), tables.validate_json(text)):
        assert repr(kept["cell"].to_list()) == repr([read])
    for strictly in (
        lambda: tables.validate_python(table, strict=True),
        lambda: tables.validate_json(text, strict=True),
    ):
        with pytest.raises(ValidationError) as refused:
            strictly()
        assert [error["type"] for error in refused.value.errors()] == [code]


def _over_an_edge_from_any(value: Any) -> Run:
    """The run of a node of output ``Any`` that returns ``value``, wired into a ``Table`` input."""

    @node("fetch", title="Fetch", description="For a test.")
    def fetch(text: str) -> Any:
        return value

    @node("cells", title="Cells", description="For a test.")
    def cells(table: Table) -> list[str]:
        return [str(cell) for cell in table["cell"].to_list()]

    record = make_graph(fetch, cells, edges=[("fetch.result", "cells.table")])
    return Graph.compile(record, registry_of(fetch, cells)).run_sync({"text": "x"})


def test_an_edge_from_any_reads_a_tables_json_laxly_but_never_a_yes_or_no_as_a_number():
    epoch = _over_an_edge_from_any(_written("date", 0))
    assert epoch.outputs["result"] == ["1970-01-01"]

    yes = _over_an_edge_from_any(_written("int", True))
    assert yes.status == "failed" and yes.cause is not None
    assert [error["type"] for error in yes.cause.ctx["errors"]] == ["bool_is_not_a_number"]


@pytest.mark.parametrize(
    ("config", "cell"),
    [
        ({"ser_json_timedelta": "float"}, datetime.timedelta(seconds=90)),
        ({"ser_json_temporal": "seconds"}, datetime.timedelta(seconds=90)),
        ({"ser_json_temporal": "seconds"}, DAY),
        ({"ser_json_temporal": "milliseconds"}, DAY),
    ],
)
def test_a_table_a_hosts_model_writes_with_numbers_for_times_reads_back(
    config: dict[str, Any], cell: Any
):
    stored: Any = create_model(
        "Stored", __config__=ConfigDict(**JSON_CONFIG, **config), table=Table
    )
    written = stored(table=_rows(cell)).model_dump_json()

    assert isinstance(json.loads(written)["table"]["columns"][0]["values"][0], float)
    assert stored.model_validate_json(written).table["cell"].to_list() == [cell]


@pytest.mark.parametrize(
    ("table", "code"),
    [
        pytest.param(
            _written("datetime", "2026-01-01T10:00:00", "2026-01-01T10:00:00+02:00"),
            "cells_without_one_type",
            id="mixed",
        ),
        pytest.param(
            _written("datetime", "0001-01-01T00:00:00+23:00"), "column_not_saved", id="year 0"
        ),
    ],
)
def test_a_record_and_a_saved_run_that_hold_such_a_table_are_refused(
    table: dict[str, Any], code: str
):
    """A record's constant or default is ``invalid_value``, and a saved run's JSON ``saved_run_unreadable``."""

    @node("rows", title="Rows", description="For a test.")
    def rows(table: Table) -> Table:
        return table

    def problem_types(problem: Any) -> tuple[str, list[str]]:
        return problem.type, [error["type"] for error in problem.ctx["errors"]]

    registry = registry_of(rows)
    constant = Graph.compile(make_graph(rows, constants={"rows.table": table}, inputs={}), registry)
    record = make_graph(rows)
    with_default = record.model_dump(mode="json")
    with_default["inputs"]["table"]["default"] = table
    default = Graph.compile(GraphRecord.model_validate(with_default), registry)
    for graph, refused_as in (
        (constant, "invalid_value"),
        (default, "graph_input_default_invalid"),
    ):
        assert [problem_types(problem) for problem in graph.problems] == [(refused_as, [code])]

    graph = Graph.compile(record, registry)
    moment = "2030-05-05T05:05:05"
    saved = graph.run_sync({"table": _written("datetime", moment)}).to_json()
    cells = json.dumps(table["columns"][0]["values"], separators=(",", ":"))
    edited = saved.replace(f'["{moment}"]', cells)
    assert edited != saved
    with pytest.raises(InvalidCallError) as refused:
        Run.from_json(edited, graph)
    assert problem_types(refused.value.problems[0]) == ("saved_run_unreadable", [code])


@host_type("tag-list", title="Tag list")
class TagList(RootModel[list[str]], frozen=True):
    pass


@host_type("amount", title="Amount")
class Amount(RootModel[Decimal], frozen=True):
    pass


@host_type("tagged-amount", title="Tagged amount")
class TaggedAmount(BaseModel, frozen=True):
    tags: TagList
    amount: Amount | None = None


@host_type("aliased", title="Aliased")
class Aliased(BaseModel, frozen=True):
    count: int = Field(alias="n")
    inner: list["Aliased"] = Field([], validation_alias="read", serialization_alias="written")


@pytest.mark.parametrize(
    ("column", "cells", "read"),
    [
        (TagList, [TagList(["a"]), TagList([])], [["a"], []]),
        (Amount | None, [Amount(Decimal("1.5")), None], [Decimal("1.5"), None]),
        (list[Amount], [[Amount(Decimal(1))]], [[Decimal(1)]]),
        (
            TaggedAmount,
            [TaggedAmount(tags=TagList(["a"]), amount=Amount(Decimal(2)))],
            [{"tags": ["a"], "amount": Decimal(2)}],
        ),
        (
            Aliased,
            [Aliased(n=1, read=[Aliased(n=2)])],
            [{"count": 1, "inner": [{"count": 2, "inner": []}]}],
        ),
    ],
    ids=["a root list", "a blank root", "roots in a list", "roots in a model", "aliases"],
)
def test_a_column_of_a_model_reads_back_whatever_form_the_model_has(
    column: Any, cells: list[Any], read: list[Any]
):
    """A ``RootModel`` is kept as its root, as pydantic writes one, and a field by its name, never an alias."""
    tables = _table_of(column)

    kept = tables.validate_python(_rows(*cells))
    back = tables.validate_json(tables.dump_json(kept))

    assert kept["cell"].to_list() == read
    assert back.equals(kept) and back.schema == kept.schema


class MaybeCount(RootModel[int | None]):
    pass


def test_a_column_of_a_root_model_whose_root_may_be_none_is_refused():
    """Its ``None`` and a blank cell would be one and the same in the table."""
    error = _refusal(MaybeCount, _rows(MaybeCount(1)))

    assert error["type"] == "cell_type_root_may_be_none" and "root may be None" in error["msg"]


@pytest.mark.parametrize("column", [None, Any, datetime.datetime], ids=["bare", "Any", "declared"])
def test_a_frames_column_in_a_named_time_zone_is_kept_as_the_same_instants_in_utc(column: Any):
    tables = _table_of(column)
    frame = pl.DataFrame({"cell": pl.Series([SUMMER])})

    kept = tables.validate_python(frame)

    assert kept.schema == {"cell": pl.Datetime("us", "UTC")}
    assert kept["cell"].to_list() == IN_UTC[:1]
    assert tables.validate_json(tables.dump_json(kept)).equals(kept)


class AnyInside(BaseModel):
    what: Any


@pytest.mark.parametrize("column", [AnyInside, list[Any]], ids=["a model", "a list"])
@pytest.mark.parametrize("dtype", [None, pl.Object], ids=["polars' type", "Python objects"])
def test_a_frames_date_in_a_cell_whose_type_says_nothing_of_it_never_becomes_a_text(
    column: Any, dtype: Any
):
    cell = {"what": DAY} if column is AnyInside else [DAY]

    error = _refusal(column, pl.DataFrame({"cell": pl.Series([cell], dtype=dtype)}))

    assert error["type"] == "cell_of_another_type"


class AnyRow(TypedDict):
    cell: Any


class DayRow(TypedDict):
    cell: datetime.date


@host_type("report", title="Report")
class Report(BaseModel, frozen=True, **JSON_CONFIG):
    table: Table


def _given_to_a_graph(hint: Any, value: Any) -> Any:
    """What a node with an input of ``hint`` gets when a caller gives the graph ``value``."""
    received: list[Any] = []

    def takes(given: hint) -> int:
        received.append(given)
        return 1

    taking = node("takes", title="Takes", description="For a test.")(takes)
    Graph.compile(make_graph(taking), registry_of(taking)).run_sync({"given": value})
    return received[0]


@pytest.mark.parametrize("hint", [Table, Table | None], ids=["a table", "one or none"])
@pytest.mark.parametrize(
    ("cell", "read"),
    [
        (NAIVE, NAIVE),
        (SUMMER, IN_UTC[0]),
        (DAY, DAY),
        (datetime.time(9), datetime.time(9)),
        (Decimal("1.5"), Decimal("1.5")),
        (b"\xff", b"\xff"),
        (Point(1, 2), {"x": 1, "y": 2}),
    ],
    ids=["datetime", "with a time zone", "date", "time", "decimal", "bytes", "dataclass"],
)
def test_rows_a_caller_gives_a_bare_table_keep_their_cells(hint: Any, cell: Any, read: Any):
    """They are read as a node's own rows are, and not from their JSON, where a ``datetime`` is text."""
    assert _given_to_a_graph(hint, _rows(cell))["cell"].to_list() == [read]


class TextRow(TypedDict):
    cell: str


class ManyRow(TypedDict):
    cell: list[Any]


@host_type("entry", title="Entry")
class Entry(BaseModel, frozen=True):
    day: datetime.date
    note: str = ""


class EntryRow(TypedDict):
    cell: Entry


@host_type("reshaped", title="Reshaped")
class Reshaped(BaseModel, frozen=True, **JSON_CONFIG):
    """A model that takes its table under another name, in rows of its own form."""

    table: Table
    note: Any = None

    @model_validator(mode="before")
    @classmethod
    def _from_cells(cls, value: Any) -> Any:
        if isinstance(value, dict) and "cells" in value:
            table = [{"cell": cell} for cell in value["cells"]]
            return {"table": table, "note": value.get("note")}
        return value


@host_type("quote", title="Quote")
@dataclass(frozen=True)
class Quote:
    """A dataclass, which Python makes with no check, so its table may still be rows."""

    __pydantic_config__ = JSON_CONFIG

    name: str
    table: Table


@host_type("noted", title="Noted")
class Noted(BaseModel, frozen=True, **JSON_CONFIG):
    note: Any
    table: Table


@host_type("notes", title="Notes")
class Notes(RootModel[list[Noted]]):
    model_config = ConfigDict(**JSON_CONFIG, frozen=True)


@host_type("urgency", title="Urgency")
class Urgency(Enum):
    HIGH = "high"


@host_type("numbered", title="Numbered")
class Numbered(NamedTuple):
    first: int
    table: Table


type Tables = list[Table]
type DayTables = list[Table[DayRow]]
type Books = dict[str, Tables]


@host_type("any-book", title="Any book")
class AnyBook(BaseModel, frozen=True, **JSON_CONFIG):
    kind: Literal["any"]
    table: Table


@host_type("day-book", title="Day book")
class DayBook(BaseModel, frozen=True, **JSON_CONFIG):
    kind: Literal["day"]
    table: Table[DayRow]


Book = Annotated[AnyBook | DayBook, Discriminator("kind")]


@host_type("day-tables", title="Day tables")
class RootOfTables(RootModel[list[Table[DayRow]]]):
    model_config = ConfigDict(**JSON_CONFIG, frozen=True)


@host_type("root-of-table", title="Root of a table")
class RootOfTable(RootModel[Table]):
    model_config = ConfigDict(**JSON_CONFIG, frozen=True)


def _sheet_class(row: Any) -> Any:
    """A class of a host's with a core schema of its own, which keeps the table it was given."""

    @host_type("sheet", title="Sheet")
    class Sheet:
        __slots__ = ("table",)

        def __init__(self, table: pl.DataFrame) -> None:
            self.table = table

        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> Any:
            read = handler(TypedDict("Fields", {"table": Table[row]}))
            return core_schema.no_info_after_validator_function(lambda it: cls(it["table"]), read)

    return Sheet


def _answered_with(hint: Any, value: Any, *, queued: bool) -> Any:
    """What a run keeps as the output of ``hint`` that a person answers with ``value``."""

    def asks(text: str) -> hint:
        raise Ask("Which?")

    asking = node("asks", title="Asks", description="For a test.", asks=True)(asks)
    run = Graph.compile(make_graph(asking), registry_of(asking)).run_sync({"text": "x"})
    (waiting,) = run.waiting
    answers = {waiting.id: value}
    if queued:
        answers = json.loads(json.dumps(run.graph.answers_as_json(answers)))
    return run.with_answers(answers).resume_sync().results["asks"]["result"]


#: Every way a caller or a person gives a value.
GIVEN_BY = pytest.mark.parametrize(
    "given_by",
    [
        _given_to_a_graph,
        functools.partial(_answered_with, queued=False),
        functools.partial(_answered_with, queued=True),
    ],
    ids=["graph.run", "an answer", "a queued answer"],
)


@GIVEN_BY
@pytest.mark.parametrize(
    ("hint", "value"),
    [
        (Table, lambda: _rows(ZONED_TIME)),
        (Table, lambda: _written("str", DAY)),
        (Table[TextRow], lambda: _rows(DAY)),
        (Table[TextRow], lambda: _rows(UUID(int=1))),
        (Table[TextRow], lambda: _written("date", "2026-01-01")),
        (Table[TextRow], lambda: pl.DataFrame({"cell": [DAY]})),
        (Table[ManyRow], lambda: _rows([DAY])),
        (Table[DayRow], lambda: _rows(datetime.datetime(2026, 1, 1))),
        (Table[EntryRow], lambda: _rows({"day": DAY, "note": DAY})),
        (Table[EntryRow], lambda: _rows({"day": DAY, "other": DAY})),
        (dict[str, Table[TextRow]], lambda: {"a": _rows(DAY)}),
        (dict[str, Table], lambda: {"a": _rows(DAY)}),
        (dict[str, Table[AnyRow]], lambda: {"a": deque(_rows(DAY))}),
        (list[Table], lambda: [_written("json", DAY)]),
        (tuple[int, Table], lambda: (1, _rows(DAY))),
        (Table | str, lambda: _rows(DAY)),
        (Report, lambda: {"table": _rows(DAY)}),
        (Quote, lambda: {"name": "a", "table": _rows(DAY)}),
        (Quote, lambda: Quote("a", _rows(DAY))),
        (list[Quote | None], lambda: [None, Quote("a", _rows(DAY))]),
        (Tables, lambda: [_rows(DAY)]),
        (Books, lambda: {"a": [_rows(DAY)]}),
        (Book, lambda: {"kind": "any", "table": _rows(DAY)}),
        (Numbered, lambda: Numbered(1, _rows(DAY))),
        (Numbered, lambda: [1, _rows(DAY)]),
        (Numbered, lambda: {"first": 1, "table": _rows(DAY)}),
        (list[Table], lambda: [_rows([Entry(day=DAY)])]),
        (list[Table], lambda: [_rows(Numbered(1, DAY))]),
        (dict[datetime.date, Table], lambda: {DAY: _rows(DAY)}),
        (Notes, lambda: [{"note": None, "table": _rows(DAY)}]),
        (RootOfTable, lambda: _rows(DAY)),
        (list[Table], lambda: [RootModel[list[Any]](_rows(DAY))]),
        (Table, lambda: _rows({1: "a"})),
        (Table, lambda: [{1: "a"}]),
        (Table, lambda: {"columns": iter([])}),
    ],
    ids=[
        "a time with a time zone",
        "a date said to be a text",
        "a date in a str",
        "an id in a str",
        "a column of dates for a str",
        "a frame's dates for a str",
        "a date in a list of Any",
        "a midnight in a date",
        "a date in a model's str",
        "a date under a key a model doesn't declare",
        "in a dict of tables of a str",
        "in a dict of tables",
        "in a deque in a dict",
        "a table's JSON in a list",
        "in a tuple",
        "a table or a text",
        "in a model's fields",
        "in a dataclass's fields",
        "in a dataclass",
        "in a list of dataclasses",
        "in a type alias",
        "in a type alias in another",
        "in a union with a member that names the date",
        "in a named tuple",
        "in a named tuple given as a list",
        "in a named tuple given as an object",
        "in a model in a cell",
        "in a named tuple in a cell",
        "under a date",
        "in a model in a root model",
        "as a root model's root",
        "rows in a root model",
        "an object with a whole number as a key",
        "a row with a whole number as a key",
        "columns that are no list",
    ],
)
def test_a_cell_given_as_another_type_than_its_columns_is_refused(
    hint: Any, value: Any, given_by: Any
):
    with pytest.raises(InvalidCallError) as refused:
        given_by(hint, value())

    (problem,) = refused.value.problems
    assert problem.type in ("invalid_input", "invalid_answer")
    assert "2026" not in problem.msg


def test_an_object_with_a_key_that_isnt_text_is_refused_by_that_name():
    error = _refusal(None, _rows({1: "a"}))

    assert error["type"] == "cell_key_not_text" and "a key that isn't text" in error["msg"]


@GIVEN_BY
@pytest.mark.parametrize(
    ("hint", "value"),
    [
        (Table[AnyRow], lambda: _rows(DAY)),
        (Table[DayRow], lambda: _rows(DAY)),
        (Table[DayRow], lambda: _rows("2026-01-01")),
        (dict[str, Table[DayRow]], lambda: {"a": _rows(DAY)}),
        (DayTables, lambda: [_rows(DAY)]),
        (RootOfTables, lambda: [_rows(DAY)]),
        (Book, lambda: {"kind": "day", "table": _rows(DAY)}),
        (_sheet_class(DayRow), lambda: {"table": _rows(DAY)}),
        (Report, lambda: Report(table=_rows(DAY))),
        (Table, lambda: _written("date", DAY)),
        (Table, lambda: _written("json", DAY)),
        (Table[AnyRow], lambda: pl.DataFrame({"cell": [DAY]})),
        (dict[str, Table], lambda: {"a": pl.DataFrame({"cell": [DAY]})}),
        (Table, lambda: deque(_rows(DAY))),
        (Table[AnyRow], lambda: (row for row in _rows(DAY))),
        (Table, lambda: RootModel[list[Any]](_rows(DAY))),
        (Table[DayRow], lambda: [RootModel[dict[str, Any]]({"cell": DAY})]),
        (Table[AnyRow], lambda: [MappingProxyType({"cell": DAY})]),
    ],
    ids=[
        "a column of Any",
        "a column of dates",
        "its JSON",
        "a column of dates, in a dict",
        "in a type alias",
        "in a root model given as a list",
        "in a union with a member that names no type",
        "in a class with a core schema of its own",
        "in a model",
        "a table's JSON",
        "a table's JSON of no named type",
        "a frame",
        "a frame in a dict",
        "rows in a deque",
        "rows from a generator",
        "rows in a root model",
        "a row that is a root model",
        "a row that is a mapping",
    ],
)
def test_a_date_in_a_table_a_caller_or_a_person_gives_stays_a_date(
    hint: Any, value: Any, given_by: Any
):
    given = given_by(hint, value())
    given = given.root if isinstance(given, RootModel) else given
    given = given["a"] if isinstance(given, dict) else given
    given = given[0] if isinstance(given, list) else given
    table = getattr(given, "table", given)

    assert table["cell"].to_list() == [DAY]


class TaskRow(TypedDict):
    urgency: Urgency
    cost: Decimal
    entry: Entry


@GIVEN_BY
def test_one_row_may_mix_json_with_pythons_own_values(given_by: Any):
    rows = [
        {"urgency": "high", "cost": 5, "entry": {"day": DAY, "note": "a"}},
        {"urgency": Urgency.HIGH, "cost": Decimal(5), "entry": Entry(day=DAY, note="a")},
    ]

    given = given_by(Table[TaskRow], rows)

    entry = {"day": DAY, "note": "a"}
    assert given.to_dicts() == [{"urgency": "high", "cost": Decimal(5), "entry": entry}] * 2


def test_each_fault_in_rows_a_caller_gives_is_at_its_row_and_column():
    rows = [
        {"urgency": "low", "cost": 5, "entry": Entry(day=DAY)},
        {"urgency": "high", "cost": "x", "entry": {"day": "x"}},
    ]
    with pytest.raises(InvalidCallError) as refused:
        _given_to_a_graph(Table[TaskRow], rows)

    (problem,) = refused.value.problems
    assert [error["loc"] for error in problem.ctx["errors"]] == [
        [0, "urgency"],
        [1, "cost"],
        [1, "entry", "day"],
    ]


class Sale(TypedDict):
    region: str
    amount: float


_REGION = {"name": "region", "type": "str", "values": ["N", "S"]}


@pytest.mark.parametrize(
    ("columns", "loc", "column", "msg"),
    [
        (
            [_REGION, {"name": "amount", "type": "float", "values": [1.0, "x"]}],
            ["columns", 1, "values", 1],
            None,
            "Input should be a valid number",
        ),
        (
            [_REGION, {"name": "amount", "type": "str", "values": ["x", "y"]}],
            ["columns", 1, "values", 0],
            "amount",
            "column 'amount': Input should be a valid number",
        ),
        (
            [_REGION, {"name": "amount", "values": [1.0, 2.0]}],
            ["columns", 1],
            None,
            "a column's 'type' must be one of bool, int, float, str, bytes, date, datetime, time, timedelta, "
            "Decimal, json",
        ),
        (
            [_REGION, {"name": "amount", "type": "float"}],
            ["columns", 1, "values"],
            None,
            "required",
        ),
        (
            [_REGION, {"name": "amount", "type": "float", "values": [1.0, None]}],
            ["columns", 1],
            "amount",
            "column 'amount' has a blank cell, and its type doesn't allow blanks",
        ),
        (
            [_REGION],
            ["columns"],
            "amount",
            "the column 'amount' is missing, and the row type needs it",
        ),
    ],
    ids=["not of its word", "not of its row type", "no type", "no values", "blank", "left out"],
)
@pytest.mark.parametrize("inside", [False, True], ids=["alone", "in a list"])
def test_a_fault_in_a_tables_json_is_at_its_path_there(
    columns: list[dict[str, Any]], loc: list[Any], column: str | None, msg: str, inside: bool
):
    """So an editor marks the cell in what it sent, whichever check found the fault."""
    table = {"columns": columns}
    with pytest.raises(InvalidCallError) as refused:
        if inside:
            _given_to_a_graph(list[Table[Sale]], [table])
        else:
            _given_to_a_graph(Table[Sale], table)

    (problem,) = refused.value.problems
    first = problem.ctx["errors"][0]
    assert (first["loc"], problem.ctx.get("column")) == ([0, *loc] if inside else loc, column)
    assert msg in first["msg"]


class Stock(TypedDict):
    region: str
    count: int


@pytest.mark.parametrize(
    ("table", "loc"),
    [
        (
            {"columns": [_REGION, {"name": "count", "type": "int", "values": [1, 2**70]}]},
            ["columns", 1],
        ),
        (
            {"columns": [_REGION, {"name": "count", "type": "json", "values": [1, 2**70]}]},
            ["columns", 1],
        ),
        ([{"region": "N", "count": 1}, {"region": "S", "count": 2**70}], ["count"]),
    ],
    ids=["columns", "columns, as json", "rows"],
)
@pytest.mark.parametrize("hint", [Table[Stock], Table], ids=["with a row type", "bare"])
@pytest.mark.parametrize("inside", [False, True], ids=["alone", "in a list"])
def test_a_column_a_saved_run_cant_keep_is_at_its_place_in_the_form_it_was_given_in(
    table: Any, loc: list[Any], hint: Any, inside: bool
):
    with pytest.raises(InvalidCallError) as refused:
        _given_to_a_graph(list[hint] if inside else hint, [table] if inside else table)

    (problem,) = refused.value.problems
    (error,) = problem.ctx["errors"]
    assert error["type"] == "column_not_saved"
    assert error["loc"] == ([0, *loc] if inside else loc)
    assert problem.ctx["column"] == "count"


def test_what_is_no_table_is_told_the_forms_json_has_for_one():
    with pytest.raises(InvalidCallError) as refused:
        _given_to_a_graph(Table[Sale], {"region": ["N"]})

    (problem,) = refused.value.problems
    assert problem.ctx["reason"] == (
        "a table must be a list with one object per row, or an object with its columns, as "
        '{"columns": [{"name", "type", "values"}]}; in Python it may be a polars.DataFrame too'
    )


@pytest.mark.parametrize("hint", [Table, Table[TaskRow]], ids=["bare", "declared"])
def test_a_row_that_isnt_an_object_is_refused_in_the_words_for_json(hint: Any):
    """A caller may have sent the rows over HTTP, where there is no dictionary."""
    with pytest.raises(InvalidCallError) as refused:
        _given_to_a_graph(hint, [1])

    (problem,) = refused.value.problems
    assert problem.ctx["errors"] == [
        {"type": "dict_type", "loc": [0], "msg": "Input should be an object"}
    ]


@pytest.mark.parametrize(
    ("message", "written"),
    [
        ("too few", {"msg": "The value did not pass its type's own check"}),
        (
            "Input should be greater than or equal to {ge}",
            {"msg": "Input should be greater than or equal to 3", "ctx": {"ge": 3}},
        ),
    ],
    ids=["words of its own", "pydantic's words"],
)
def test_a_hosts_own_refusal_of_a_table_a_caller_gives_keeps_its_type_and_its_ctx(
    message: str, written: dict[str, Any]
):
    """Its type is one pydantic knows. Its ``ctx`` is given only as far as pydantic's own message reads it."""

    def refuse(table: pl.DataFrame) -> pl.DataFrame:
        raise PydanticCustomError("greater_than_equal", message, {"ge": 3, "rows": table.height})

    with pytest.raises(InvalidCallError) as refused:
        _given_to_a_graph(Annotated[Table, AfterValidator(refuse)], _rows(1))

    (problem,) = refused.value.problems
    assert problem.ctx["errors"] == [{"type": "greater_than_equal", "loc": [], **written}]


@GIVEN_BY
def test_a_value_around_a_table_is_what_a_saved_run_reads_back(given_by: Any):
    """A date where a type names none is its text there, as in any value that enters a graph."""
    given = given_by(Noted, {"note": DAY, "table": _rows(1)})

    assert (given.note, given.table["cell"].to_list()) == ("2026-01-01", [1])


@GIVEN_BY
@pytest.mark.parametrize(
    ("hint", "value"),
    [
        (Quote, Quote("a", _rows(1))),
        (Quote, {"name": "a", "table": _rows(1)}),
        (Quote | None, {"name": "a", "table": _rows(1), "ignored": DAY}),
        (Quote, {"name": "a", "table": _written("int", 1)}),
    ],
    ids=["itself", "its fields", "a key it doesn't declare", "a table's JSON"],
)
def test_a_dataclass_with_a_table_is_given_as_itself_or_as_its_fields(
    hint: Any, value: Any, given_by: Any
):
    given = given_by(hint, value)

    assert (type(given), given.name) == (Quote, "a")
    assert given.table["cell"].to_list() == [1]


def _in_order(table: pl.DataFrame) -> pl.DataFrame:
    return table.sort("cell")


def _with_small_names(rows: Any) -> Any:
    return [{name.lower(): cell for name, cell in row.items()} for row in rows]


def _with_dates(rows: Any) -> Any:
    return [{"cell": datetime.date.fromisoformat(row["cell"])} for row in rows]


def _first_only(rows: Any) -> Any:
    return rows[:1]


def _only_the_year(rows: Any) -> Any:
    return [{"cell": row["cell"][:4]} for row in rows]


def _without_empty(tables: list[pl.DataFrame]) -> list[pl.DataFrame]:
    return [table for table in tables if table.height]


class DayAndTextRow(TypedDict):
    cell: datetime.date
    text: str


LATER = datetime.date(2026, 2, 3)


@GIVEN_BY
@pytest.mark.parametrize(
    ("hint", "value", "cells"),
    [
        (list[Table[DayAndTextRow]], lambda: [[{"cell": DAY, "text": str(DAY)}]], [DAY]),
        (
            list[Annotated[Table[DayAndTextRow], AfterValidator(_in_order)]],
            lambda: [[{"cell": day, "text": str(DAY)} for day in (LATER, DAY)]],
            [DAY, LATER],
        ),
        (
            list[Annotated[Table, BeforeValidator(_with_small_names)]],
            lambda: [[{"CELL": DAY}]],
            [str(DAY)],
        ),
        (list[Annotated[Table, BeforeValidator(_with_dates)]], lambda: [_rows(DAY)], [DAY]),
        (
            Annotated[list[Table], AfterValidator(_without_empty)],
            lambda: [[], _rows(DAY)],
            [str(DAY)],
        ),
        (
            list[Annotated[Table, BeforeValidator(_first_only)]],
            lambda: [_rows(DAY, "x")],
            [str(DAY)],
        ),
        (list[Annotated[Table, BeforeValidator(_only_the_year)]], lambda: [_rows(DAY)], ["2026"]),
        (list[Table], lambda: [_rows(Urgency.HIGH)], ["high"]),
        (list[Table], lambda: [_rows(Entry.model_construct(note="a"))], [{"note": "a"}]),
        (list[Table], lambda: (_rows(cell) for cell in (1,)), [1]),
        (list[Table], lambda: [iter(_rows(1))], [1]),
        (Reshaped, lambda: {"cells": [DAY]}, [str(DAY)]),
        (_sheet_class(AnyRow), lambda: {"table": _rows(DAY)}, [str(DAY)]),
    ],
    ids=[
        "a date beside a text that is equal to its own",
        "rows a check sorts",
        "columns a check renames",
        "texts a check makes dates of",
        "a list a check makes shorter",
        "rows a check leaves out",
        "texts a check changes",
        "an enum's text",
        "a model that lacks a field",
        "from a generator",
        "with rows from an iterator",
        "from a check",
        "in a class with a core schema of its own",
    ],
)
def test_a_table_is_taken_as_its_json_is_read_where_no_cell_is_known_to_have_changed(
    hint: Any, value: Any, cells: list[Any], given_by: Any
):
    given = given_by(hint, value())
    table = getattr(given[0] if isinstance(given, list) else given, "table", None)
    table = given[0] if table is None else table

    assert table["cell"].to_list() == cells


@host_type("counted", title="Counted")
class Counted(BaseModel, frozen=True, **JSON_CONFIG):
    numbers: list[int]
    network: IPv6Network
    table: Table


@GIVEN_BY
def test_what_is_beside_a_table_is_written_and_read_once(given_by: Any):
    """An iterator gives its items once, and a network would list each of its addresses."""
    value = {
        "numbers": iter([1, 2]),
        "network": IPv6Network("fd00::/64"),
        "table": [{"cell": 1}],
    }

    given = given_by(Counted, value)

    assert (given.numbers, str(given.network)) == ([1, 2], "fd00::/64")


@GIVEN_BY
@pytest.mark.parametrize("nested", [False, True], ids=["by itself", "inside another value"])
def test_a_check_finds_no_context_in_a_table_that_is_given(nested: bool, given_by: Any):
    contexts: list[Any] = []

    def look(table: pl.DataFrame, info: ValidationInfo) -> pl.DataFrame:
        contexts.append(info.context)
        return table

    hint = Annotated[Table, AfterValidator(look)]
    given_by(list[hint] if nested else hint, [_rows(1)] if nested else _rows(1))

    assert contexts and set(contexts) == {None}


NOTED = {"note": DAY, "table": _rows("2026-01-01")}


@GIVEN_BY
@pytest.mark.parametrize(
    ("hint", "value"),
    [
        (Noted, NOTED),
        (Notes, [NOTED]),
        (Notes, Notes.model_validate([NOTED])),
        (dict[datetime.date, Noted], {"2026-01-01": NOTED}),
        (Noted | None, {"note": [{"cell": DAY}], "table": _rows("2026-01-01")}),
        (Reshaped, {"cells": ["2026-01-02"], "ignored": DAY}),
        (Reshaped, {"cells": ["2026-01-01"], "note": DAY}),
    ],
    ids=[
        "beside it",
        "in a root model",
        "in a root model itself",
        "under a date",
        "in rows beside it",
        "a table a check made",
        "a table a check made, beside a field",
    ],
)
def test_a_text_in_a_table_is_taken_whatever_date_is_given_beside_it(
    hint: Any, value: Any, given_by: Any
):
    given = given_by(hint, value)
    given = given[DAY] if isinstance(given, dict) else given
    given = given.root[0] if isinstance(given, Notes) else given

    assert given.table["cell"].to_list()[0].startswith("2026-01-0")


def _in_cents(amount: int) -> int:
    return amount * 100


@host_type("bill", title="Bill")
class Bill(BaseModel, frozen=True, **JSON_CONFIG):
    amount: Annotated[int, AfterValidator(_in_cents)]
    day: datetime.date
    table: Table


class PriceRow(TypedDict):
    amount: Annotated[int, AfterValidator(_in_cents)]
    day: datetime.date
    note: Any


@GIVEN_BY
@pytest.mark.parametrize("day", [DAY, "2026-01-01"], ids=["a date", "its text"])
def test_a_check_that_changes_a_value_beside_a_table_changes_it_once(day: Any, given_by: Any):
    given = given_by(Bill, {"amount": 5, "day": day, "table": _rows(1)})

    assert (given.amount, given.day) == (500, DAY)


@GIVEN_BY
@pytest.mark.parametrize("note", [None, "x", DAY], ids=["a blank", "a text", "a date"])
@pytest.mark.parametrize("day", [DAY, "2026-01-01"], ids=["a date", "its text"])
def test_a_check_that_changes_a_cell_changes_it_once(day: Any, note: Any, given_by: Any):
    given = given_by(Table[PriceRow], [{"amount": 5, "day": day, "note": note}])

    assert given.to_dicts() == [{"amount": 500, "day": DAY, "note": note}]


def test_a_check_that_changes_a_table_changes_it_once_in_a_queued_answer():
    def with_a_row_more(table: pl.DataFrame) -> pl.DataFrame:
        return pl.concat([table, table.head(1)])

    hint = Annotated[Table, AfterValidator(with_a_row_more)]

    for value in (_rows(DAY), pl.DataFrame({"cell": [DAY]})):
        given = _answered_with(hint, value, queued=True)
        assert given["cell"].to_list() == [DAY, DAY]


@GIVEN_BY
def test_a_decimal_in_a_float_column_is_the_float_a_nodes_return_of_it_is(given_by: Any):
    class Amounts(TypedDict):
        cell: float

    given = given_by(Table[Amounts], _rows(Decimal("1.5"), 2))

    assert given["cell"].to_list() == [1.5, 2.0]
    assert given.equals(_table_of(float).validate_python(_rows(Decimal("1.5"), 2)))


class DatedEntry(Entry, frozen=True):
    until: datetime.date


@GIVEN_BY
def test_a_subclass_is_given_as_the_class_its_column_names(given_by: Any):
    """Its own field is left out, so a date there loses nothing."""
    given = given_by(Table[EntryRow], _rows(DatedEntry(day=DAY, until=DAY)))

    assert given["cell"].to_list() == [{"day": DAY, "note": ""}]


def test_rows_a_node_returns_are_a_list():
    """Only a caller or a person, whose value might have been JSON, may give them as another iterable."""
    with pytest.raises(ValidationError) as refused:
        TypeAdapter(Table).validate_python(deque(_rows(1)))

    assert [error["type"] for error in refused.value.errors()] == ["not_a_table"]


#: A type of each kind a column may be declared with, and ``None`` for a bare table's column.
COLUMN_KINDS = [
    None,
    Any,
    int,
    str | None,
    datetime.datetime,
    Decimal,
    Literal["a", "b"],
    Urgency,
    list[Any],
    list[int],
    tuple[int, ...],
    Entry,
    AnyInside,
    Point,
    RootModel[list[int]],
]


@pytest.mark.parametrize("column", COLUMN_KINDS, ids=str)
@pytest.mark.parametrize(
    "form",
    [
        lambda: [],
        lambda: _written("json"),
        lambda: _written("str"),
        lambda: pl.DataFrame({"cell": pl.Series([], dtype=pl.Object)}),
        lambda: pl.DataFrame({"cell": pl.Series([], dtype=pl.Null)}),
    ],
    ids=["rows", "JSON", "JSON of another type", "a frame of objects", "a frame"],
)
def test_a_table_of_no_rows_is_kept_and_reads_back(column: Any, form: Any):
    if column is None and isinstance(form(), pl.DataFrame):
        pytest.skip("a bare table keeps a frame's own columns, and refuses one of Python objects")
    table = _table_of(column)

    kept = table.validate_python(form())
    text = table.dump_json(kept)

    assert kept.height == 0 and pl.Object not in kept.dtypes
    for read in (table.validate_json(text), table.validate_python(json.loads(text))):
        assert read.equals(kept)


@pytest.mark.parametrize("hint", [Table, Table[AnyRow], Table[ManyRow]], ids=str)
def test_a_saved_run_with_a_table_of_no_rows_reads_back(hint: Any):
    def makes(count: int) -> hint:
        return []

    def passes(table: hint) -> hint:
        return table

    making = node("makes", title="Makes", description="For a test.")(makes)
    passing = node("passes", title="Passes", description="For a test.")(passes)
    graph = Graph.compile(
        make_graph(making, passing, edges=[("makes.result", "passes.table")]),
        registry_of(making, passing),
    )
    run = graph.run_sync({"count": 1})

    read = Run.from_json(run.to_json(), graph)

    assert read.results["passes"]["result"].equals(run.results["passes"]["result"])


class LoudText(str):
    """A text whose comparison is the host's own code."""

    __hash__ = str.__hash__

    def __eq__(self, other: object) -> bool:
        return True


class OwnMoment(datetime.datetime):
    pass


@pytest.mark.parametrize("column", [None, Any], ids=["bare", "Any"])
@pytest.mark.parametrize(
    ("cell", "kept"),
    [
        (LoudText("a"), "a"),
        (type("Whole", (int,), {})(3), 3),
        (type("Real", (float,), {})(-0.5), -0.5),
        (type("Exact", (Decimal,), {})("1.5"), Decimal("1.5")),
        (type("Raw", (bytes,), {})(b"a"), b"a"),
        (type("Day", (datetime.date,), {})(2026, 1, 1), DAY),
        (type("Clocked", (datetime.time,), {})(9), datetime.time(9)),
        (type("Span", (datetime.timedelta,), {})(1, 2, 3), datetime.timedelta(1, 2, 3)),
        (OwnMoment(2026, 1, 1, 10), NAIVE),
        (OwnMoment(2026, 1, 1, 10, tzinfo=AWARE.tzinfo), AWARE),
    ],
    ids=lambda value: type(value).__name__,
)
def test_a_cell_of_a_subclass_is_kept_as_pythons_own_class(column: Any, cell: Any, kept: Any):
    table = _table_of(column).validate_python(_rows(cell))

    assert table["cell"].to_list() == [kept]


class AgreeableWhole(int):
    """A whole number that says it equals anything."""

    __hash__ = int.__hash__

    def __eq__(self, other: object) -> bool:
        return True


def test_a_number_that_would_change_is_refused_whatever_it_says_it_equals():
    """The check compares plain values, so a host's own comparison can't make two values equal."""
    error = _refusal(None, _rows(AgreeableWhole(2**53 + 1), 0.5))

    assert error["type"] == "cell_changed"


class Finer(datetime.datetime):
    """A datetime that holds more than its own class does, as a pandas ``Timestamp`` holds nanoseconds."""

    __hash__ = datetime.datetime.__hash__

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Finer)


def test_a_cell_that_isnt_equal_to_itself_as_pythons_own_class_is_refused():
    error = _refusal(None, _rows(Finer(2026, 1, 1)))

    assert error["type"] == "cell_not_its_own_class" and "2026" not in error["msg"]


@pytest.mark.parametrize("column", [None, Any], ids=["bare", "Any"])
@pytest.mark.parametrize(
    ("cell", "code"),
    [
        (np.datetime64("10000-01-01"), "column_not_saved"),
        (np.datetime64("1000000-01-01"), "column_not_saved"),
        (np.timedelta64(5, "Y"), "cell_duration_too_long"),
        (np.timedelta64(10**12, "D"), "cell_duration_too_long"),
        (np.datetime64(5, "ns"), "cell_changed"),
    ],
    ids=str,
)
def test_a_numpy_time_python_cannot_hold_is_refused(column: Any, cell: Any, code: str):
    assert _refusal(column, _rows(cell))["type"] == code


@pytest.mark.parametrize(
    ("column", "cell", "read"),
    [
        (Any, Point(1, 2), {"x": 1, "y": 2}),
        (Any, Urgency.HIGH, "high"),
        (Any, SUMMER, IN_UTC[0]),
        (Any, (1, 2), [1, 2]),
        (Entry, Entry(day=DAY), {"day": DAY, "note": ""}),
        (Urgency, Urgency.HIGH, "high"),
    ],
    ids=["dataclass", "enum", "with a time zone", "tuple", "a declared model", "a declared enum"],
)
def test_a_frames_column_of_python_objects_is_read_as_what_each_object_holds(
    column: Any, cell: Any, read: Any
):
    """Polars keeps such a column as it is, so conductor makes its cells plain, as those of rows."""
    frame = pl.DataFrame({"cell": pl.Series([cell], dtype=pl.Object)})

    kept = _table_of(column).validate_python(frame)

    assert kept["cell"].to_list() == [read]
    assert kept.equals(_table_of(column).validate_python(_rows(cell)))


@host_type("nothing", title="Nothing")
class Nothing(BaseModel, frozen=True):
    pass


def test_a_model_with_no_fields_is_kept_as_a_bare_cell_with_no_keys_is():
    declared = _table_of(Nothing | None).validate_python(_rows(Nothing(), None))

    assert declared.equals(_table_of(None).validate_python(_rows({}, None)))


def test_a_nan_in_rows_a_caller_gives_is_refused_as_in_any_other_value():
    with pytest.raises(InvalidCallError) as refused:
        _given_to_a_graph(Table, _rows(math.nan))

    (problem,) = refused.value.problems
    assert [error["type"] for error in problem.ctx["errors"]] == ["finite_number"]


@pytest.mark.parametrize("form", ["JSON", "frame"])
def test_an_instant_with_an_offset_of_seconds_is_kept_inside_a_model(form: str):
    """A zone's local mean time, before its first standard time, has such an offset. Pydantic's JSON drops its seconds,
    and polars and Python may hold different ones for one zone."""
    moment = datetime.datetime(1850, 1, 1, tzinfo=COPENHAGEN)
    read = [{"when": moment.astimezone(datetime.UTC)}]
    in_zone = pl.Struct({"when": pl.Datetime("us", "Europe/Copenhagen")})

    kept = _table_of(When).validate_python(
        _written("json", {"when": moment})
        if form == "JSON"
        else pl.DataFrame({"cell": pl.Series(read, dtype=in_zone)})
    )

    assert kept["cell"].to_list() == read


@pytest.mark.parametrize("queued", [False, True], ids=["given", "queued"])
def test_rows_a_person_answers_a_bare_table_with_keep_their_cells(queued: bool):
    """An answer queued as JSON is written with the type of each column, so it reads back as the answer itself."""

    @node("which", title="Which", description="For a test.", asks=True)
    def which(text: str) -> Table:
        raise Ask("Which rows?")

    run = Graph.compile(make_graph(which), registry_of(which)).run_sync({"text": "x"})
    (waiting,) = run.waiting

    def answered(*cells: Any) -> Run[None]:
        answers = {waiting.id: _rows(*cells)}
        if queued:
            answers = json.loads(json.dumps(run.graph.answers_as_json(answers)))
        return run.with_answers(answers).resume_sync()

    assert answered(DAY, None).results["which"]["result"]["cell"].to_list() == [DAY, None]
    with pytest.raises(InvalidCallError) as refused:
        answered(ZONED_TIME)
    (problem,) = refused.value.problems
    assert problem.type == "invalid_answer"
    assert [error["type"] for error in problem.ctx["errors"]] == ["cell_time_with_zone"]


Unnamed = TypedDict("Unnamed", {"": int, "column": str})


class Coded(TypedDict):
    code: Unnamed


UNNAMED_ROWS = [{"": 1, "column": "a"}, {"": 2, "column": "b"}]


@pytest.mark.parametrize("hint", [Table, Table[Unnamed]], ids=["bare", "declared"])
@pytest.mark.parametrize("form", ["rows", "JSON", "frame"])
def test_a_column_named_by_an_empty_text_keeps_its_name(hint: Any, form: str):
    """An index column of a CSV has no name, so its name is ``""``."""

    @node("same", title="Same", description="For a test.")
    def same(table: hint) -> hint:
        return table.rows(named=True) if form == "rows" else table

    given: Any = {
        "rows": UNNAMED_ROWS,
        "JSON": {
            "columns": [
                {"name": "", "type": "int", "values": [1, 2]},
                {"name": "column", "type": "str", "values": ["a", "b"]},
            ]
        },
        "frame": pl.DataFrame({"": [1, 2], "column": ["a", "b"]}),
    }[form]

    run = Graph.compile(make_graph(same), registry_of(same)).run_sync({"table": given})

    for read in (run, Run.from_json(run.to_json(), run.graph)):
        assert read.outputs["result"].to_dicts() == UNNAMED_ROWS


@pytest.mark.parametrize("form", [[], pl.DataFrame({"": []}), _written("json")], ids=str)
def test_a_table_of_no_rows_keeps_a_column_named_by_an_empty_text(form: Any):
    form = form if not isinstance(form, dict) else {"columns": [{**form["columns"][0], "name": ""}]}

    assert TypeAdapter(Table[Unnamed]).validate_python(form).columns == ["", "column"]


def test_a_field_named_by_an_empty_text_keeps_its_name():
    kept = TypeAdapter(Table[Coded]).validate_python([{"code": row} for row in UNNAMED_ROWS])

    assert kept["code"].to_list() == UNNAMED_ROWS


def test_a_column_named_by_an_empty_text_keeps_its_name_in_a_queued_answer():
    @node("which", title="Which", description="For a test.", asks=True)
    def which(text: str) -> Table:
        raise Ask("Which rows?")

    run = Graph.compile(make_graph(which), registry_of(which)).run_sync({"text": "x"})
    (waiting,) = run.waiting
    queued = run.graph.answers_as_json({waiting.id: UNNAMED_ROWS})

    assert run.with_answers(queued).resume_sync().outputs["result"].to_dicts() == UNNAMED_ROWS


#: The most lists and objects a table keeps inside one another in a cell.
MOST_NESTED = 20


def _nested(depth: int) -> Any:
    """A cell with ``depth`` lists and objects inside one another, by turns."""
    cell: Any = 1
    for level in range(depth):
        cell = {"a": cell} if level % 2 else [cell]
    return cell


def _nested_objects(depth: int) -> Any:
    cell: Any = 1
    for _ in range(depth):
        cell = {"a": cell}
    return cell


def _nested_dtype(depth: int) -> Any:
    dtype: Any = pl.Int64
    for level in range(depth):
        dtype = pl.Struct({"a": dtype}) if level % 2 else pl.List(dtype)
    return dtype


type AnyDepth = list[AnyDepth]


def _lists(depth: int) -> Any:
    cell: Any = []
    for _ in range(depth - 1):
        cell = [cell]
    return cell


class Inner(TypedDict):
    held: Any


@pytest.mark.parametrize(
    ("column", "cell_of"),
    [
        (None, _nested),
        (Any, _nested),
        (AnyDepth, _lists),
        (Inner, lambda depth: {"held": _nested(depth - 1)}),
    ],
    ids=["bare", "Any", "a type that holds itself", "Any in a TypedDict"],
)
@pytest.mark.parametrize(
    "form",
    [
        lambda cell: _rows(cell),
        lambda cell: _written("json", cell),
        lambda cell: pl.DataFrame({"cell": [cell]}),
    ],
    ids=["rows", "JSON", "frame"],
)
def test_a_cell_is_kept_as_deep_as_the_limit_and_refused_one_deeper(
    column: Any, cell_of: Any, form: Any
):
    table = _table_of(column)

    kept = table.validate_python(form(cell_of(MOST_NESTED)))

    assert kept["cell"].to_list() == [cell_of(MOST_NESTED)]
    assert table.validate_json(table.dump_json(kept)).equals(kept)
    error = _refusal(column, form(cell_of(MOST_NESTED + 1)))
    assert error["type"] == "cell_nested_too_deep"
    assert "more than 20 lists and objects inside one another" in error["msg"]
    assert "Nest its cells at most 20 deep" in error["msg"]


class Linked(TypedDict):
    value: int
    next: "Linked | None"


class Left(TypedDict):
    right: "Right | None"


class Right(TypedDict):
    left: "Left | None"


def _struct_type(depth: int) -> Any:
    """A type with ``depth`` objects inside one another, and ``Any`` in the innermost."""
    hint: Any = Any
    for _ in range(depth):
        hint = TypedDict("Struct", {"a": hint})  # type: ignore[misc]  # the type is a test's parameter
    return hint


@pytest.mark.parametrize(
    ("column", "cell"),
    [
        (Linked, {"value": 1, "next": {"value": 2, "next": None}}),
        (Linked | None, None),
        (Left, {"right": {"left": None}}),
        (_struct_type(MOST_NESTED + 1), _nested_objects(MOST_NESTED + 1)),
    ],
    ids=["a field of itself", "a blank cell", "a field of itself by another", "21 objects"],
)
def test_a_column_whose_own_type_has_no_end_is_refused_for_its_type(column: Any, cell: Any):
    """Its cells may be small, so advice to nest them less would be wrong."""
    error = _refusal(column, _rows(cell))

    assert error["type"] == "cell_nested_too_deep"
    assert "its type has more than 20 lists and objects inside one another" in error["msg"]
    assert "Give the column a type a table keeps" in error["msg"]
    assert "Nest its cells" not in error["msg"]


def test_a_column_whose_type_has_as_many_objects_as_the_limit_is_kept():
    cell = _nested_objects(MOST_NESTED)

    kept = _table_of(_struct_type(MOST_NESTED)).validate_python(_rows(cell))

    assert kept["cell"].to_list() == [cell]


class Branch(TypedDict):
    kids: "list[Branch]"


def test_each_level_of_a_tree_counts_its_object_and_its_list():
    def tree(levels: int) -> Any:
        cell: Any = {"kids": []}
        for _ in range(levels - 1):
            cell = {"kids": [cell]}
        return cell

    kept = _table_of(Branch).validate_python(_rows(tree(10)))

    assert kept["cell"].to_list() == [tree(10)]
    assert "Nest its cells at most 20 deep" in _refusal(Branch, _rows(tree(11)))["msg"]


@pytest.mark.timeout(20)
@pytest.mark.parametrize("depth", [180, 100_000])
def test_rows_nested_far_too_deep_are_refused_at_a_cost_that_follows_their_size(depth: int):
    """Polars would take 12 seconds for 15 KB of rows 180 lists deep, and Python can't walk 100,000 lists by a call
    in a call."""
    error = _refusal(None, _rows(*[_lists(depth)] * 40))

    assert error["type"] == "cell_nested_too_deep" and "inside one another" in error["msg"]


def test_a_frame_of_no_rows_with_a_column_nested_too_deep_is_refused_as_one_with_rows_is():
    frame = pl.DataFrame({"cell": pl.Series([], dtype=_nested_dtype(MOST_NESTED + 1))})

    assert _refusal(None, frame)["type"] == "cell_nested_too_deep"
    assert _refusal(Any, frame)["type"] == "cell_nested_too_deep"


def test_a_column_a_row_type_leaves_out_may_be_nested_to_any_depth():
    frame = pl.DataFrame({"cell": [1], "other": [_nested(MOST_NESTED + 1)]})

    assert _table_of(int).validate_python(frame).to_dicts() == [{"cell": 1}]


def _list_type(depth: int) -> Any:
    hint: Any = int
    for _ in range(depth):
        hint = list[hint]
    return hint


def test_a_column_whose_type_nests_too_deep_is_refused_when_its_node_is_declared():
    def declared(depth: int) -> Any:
        row: Any = TypedDict("Row", {"cell": _list_type(depth)})  # type: ignore[misc]

        def give() -> Table[row]:
            return []

        return node("give", title="Give", description="For a test.")(give)

    declared(MOST_NESTED)
    with pytest.raises(NodeDeclarationError) as refused:
        declared(MOST_NESTED + 1)

    (problem,) = refused.value.problems
    assert (problem.type, problem.ctx["column"]) == ("table_cell_not_kept", "cell")
    assert "more than 20 lists and objects inside one another" in problem.msg
