"""Tests of the cells a table can't keep: what polars has no room for, would drop, or couldn't give back.

A table is given as rows, as a frame or as conductor's JSON for one. A cell that would be lost is refused in every
form, for a bare ``Table`` and a declared column alike, and the refusal names the column and quotes no cell.
"""

import datetime
import json
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum, IntEnum
from types import MappingProxyType
from typing import Any, Literal, NamedTuple, TypedDict
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest
from conductor import Graph, GraphRecord, InvalidCallError, Run, Table, host_type, make_graph, node
from pydantic import BaseModel, RootModel, TypeAdapter, ValidationError, model_serializer

from .nodes import registry_of

NAIVE = datetime.datetime(2026, 1, 1, 10)
AWARE = NAIVE.replace(tzinfo=datetime.timezone(datetime.timedelta(hours=2)))
#: The year 0, and the year 10000, once counted in UTC.
BEFORE_YEAR_1 = datetime.datetime(1, 1, 1, tzinfo=datetime.timezone(datetime.timedelta(hours=23)))
AFTER_YEAR_9999 = datetime.datetime(
    9999, 12, 31, 23, tzinfo=datetime.timezone(datetime.timedelta(hours=-5))
)
ZONED_TIME = datetime.time(10, tzinfo=datetime.UTC)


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

    assert error["type"] == "table_cell_not_kept"
    assert "a datetime with a time zone beside one without" in error["msg"]
    assert "2026" not in error["msg"]


@pytest.mark.parametrize(
    ("column", "table"),
    [
        pytest.param(None, _written("time", "10:00:00Z"), id="JSON"),
        pytest.param(None, _written("time", "10:00:00", "10:00:00+02:00"), id="JSON-mixed"),
        pytest.param(None, _rows(ZONED_TIME), id="rows"),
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

    assert error["type"] == "table_cell_not_kept" and "has a time zone" in error["msg"]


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
    [
        (Point(1, 2), Swapped(3, 4)),
        (Named(name="Ann"), Aged(age=3)),
        (Coordinates(1, 2), SwappedCoordinates(3, 4)),
    ],
    ids=["dataclasses", "models", "named tuples"],
)
def test_values_of_two_classes_whose_fields_differ_are_refused(cells: tuple[Any, ...]):
    """Polars reads each by the fields of the first, by place, so one's ``x`` could become the other's ``y``."""
    error = _refusal(None, _rows(*cells))

    assert (
        error["type"] == "table_cell_not_kept" and "two classes whose fields differ" in error["msg"]
    )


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

    assert error["type"] == "table_cell_not_kept" and "secret" not in error["msg"]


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


def test_a_dataclass_polars_reads_as_a_list_is_refused_and_kept_where_it_is_not():
    """Polars reads a field by its first value, and a later dataclass there as the list of its values."""
    ann, bo = Person("Ann"), Person("Bo", Address("Aarhus", "8000"))

    error = _refusal(None, _rows(ann, bo))
    read = [
        {"name": "Ann", "address": None},
        {"name": "Bo", "address": {"city": "Aarhus", "code": "8000"}},
    ]

    assert error["type"] == "table_cell_not_kept" and "without their names" in error["msg"]
    assert _table_of(None).validate_python(_rows(bo, ann))["cell"].to_list() == read[::-1]
    assert _table_of(Person).validate_python(_rows(ann, bo))["cell"].to_list() == read


def test_a_numpy_array_of_objects_beside_an_empty_list_is_refused():
    objects = np.array([[2**100, None], [2**100, None]], dtype=object)

    assert _refusal(None, _rows(None, [], objects, None))["type"] == "table_cell_not_kept"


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

    assert error["type"] == "table_cell_not_kept" and "holds itself" in error["msg"]


@pytest.mark.timeout(20)
@pytest.mark.parametrize(
    "share",
    [
        lambda inner: [inner, inner],
        lambda inner: {"left": inner, "right": inner},
        lambda inner: Pair(inner, inner),
    ],
    ids=["lists", "dicts", "dataclasses"],
)
def test_a_value_shared_at_every_depth_is_looked_into_once(share: Any):
    """The time at the bottom is refused before polars reads the cell, which would read it 2**40 times."""
    shared: Any = ZONED_TIME
    for _ in range(40):
        shared = share(shared)

    assert "has a time zone" in _refusal(None, _rows(shared))["msg"]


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

    assert error["type"] == "table_cell_not_kept" and "secret" not in error["msg"]


def test_a_datetime_in_a_time_zone_that_knows_no_offset_is_refused():
    """Python would take its time as the machine's own, and so keep another instant on each machine."""
    error = _refusal(None, _rows(NAIVE.replace(tzinfo=HostZone(None))))

    assert error["type"] == "table_cell_not_kept"


class Said(NamedTuple):
    what: Any


def test_a_zoned_datetime_beside_a_text_becomes_the_text_of_its_time_in_utc():
    """In a dict, and in a named tuple in a list, too, as one with an offset such as ``+02:00`` always has."""
    text = "2026-07-01 08:00:00 UTC"
    for cells, read in (
        (("x", SUMMER), ["x", text]),
        (({"what": "x"}, {"what": SUMMER}), [{"what": "x"}, {"what": text}]),
        (([Said("x"), Said(SUMMER)],), [[{"what": "x"}, {"what": text}]]),
    ):
        assert _table_of(None).validate_python(_rows(*cells))["cell"].to_list() == read


@pytest.mark.parametrize(
    ("whole", "code"), [(2**63 - 1, "table_cell_not_kept"), (2**63, "column_not_saved")]
)
def test_a_lost_cell_is_named_a_big_whole_number_only_beside_one(whole: int, code: str):
    """Polars has no room for the 38 digits beside a tenth, so that decimal is lost, whatever else the column has."""
    table = _rows(Decimal("0.1"), whole, Decimal("9" * 38))

    assert _refusal(None, table)["type"] == code


@pytest.mark.parametrize(
    "table",
    [
        pytest.param(_written("Decimal", "1e60"), id="JSON decimal of 61 digits"),
        pytest.param(_rows(Decimal("nan")), id="decimal nan"),
        pytest.param(_rows("\ud800"), id="a lone surrogate"),
        pytest.param(_rows(datetime.timedelta.max, datetime.timedelta(1)), id="a long duration"),
        pytest.param(_rows({"x": 1}, 5), id="a dict and a number"),
        pytest.param(_rows({"x": 1}, {"x": {"y": 1}}), id="a number and a dict inside a dict"),
    ],
)
def test_a_cell_polars_raises_for_or_makes_blank_is_refused(table: Any):
    assert _refusal(None, table)["type"] == "table_cell_not_kept"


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
            _rows({"x": 1}, None, {"y": [None]}),
            [{"x": 1, "y": None}, None, {"x": None, "y": [None]}],
            id="dicts of different keys, with blanks",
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
    """A model pydantic writes as a list, so polars takes it as one."""


class Items(RootModel[list[Named]]):
    pass


class Doc(BaseModel):
    tags: Tags | None = None
    groups: list[Tags] = []
    items: Items = Items([])


class Pages(BaseModel):
    cover: Doc


class Span(BaseModel):
    start: int
    end: int

    @model_serializer
    def as_list(self) -> list[int]:
        return [self.start, self.end]


class Chapter(BaseModel):
    span: Span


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
    "a number and a text": (["x", 2], ["x", "2"]),
    "dicts of different keys": (
        [{"x": 1}, {"y": "a"}],
        [{"x": 1, "y": None}, {"x": None, "y": "a"}],
    ),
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
    "a model written as a list": ([Chapter(span=Span(start=1, end=2))], [{"span": [1, 2]}]),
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
def test_good_cells_of_a_bare_table_are_never_refused(cells: list[Any], read: list[Any]):
    kept = _table_of(None).validate_python(_rows(*cells))

    assert kept["cell"].to_list() == read


@pytest.mark.parametrize("word", ["bool", "int", "str", "datetime", "Decimal", "timedelta", "time"])
@pytest.mark.parametrize("cells", [[], [None, None]], ids=["empty", "blank"])
def test_a_written_column_with_no_value_is_of_the_type_its_word_names(word: str, cells: list[Any]):
    tables = TypeAdapter(Table)

    kept = tables.validate_python(_written(word, *cells))

    assert kept["cell"].to_list() == cells
    assert json.loads(tables.dump_json(kept)) == _written(word, *cells)


@pytest.mark.parametrize(
    ("table", "code"),
    [
        pytest.param(
            _written("datetime", "2026-01-01T10:00:00", "2026-01-01T10:00:00+02:00"),
            "table_cell_not_kept",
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

    def codes(problem: Any) -> tuple[str, list[str]]:
        return problem.type, [error["type"] for error in problem.ctx["errors"]]

    registry = registry_of(rows)
    constant = Graph.compile(make_graph(rows, constants={"rows.table": table}, inputs={}), registry)
    record = make_graph(rows)
    with_default = record.model_dump(mode="json")
    with_default["inputs"]["table"]["default"] = table
    default = Graph.compile(GraphRecord.model_validate(with_default), registry)
    for graph in (constant, default):
        assert [codes(problem) for problem in graph.problems] == [("invalid_value", [code])]

    graph = Graph.compile(record, registry)
    moment = "2030-05-05T05:05:05"
    saved = graph.run({"table": _written("datetime", moment)}).to_json()
    cells = json.dumps(table["columns"][0]["values"], separators=(",", ":"))
    edited = saved.replace(f'["{moment}"]', cells)
    assert edited != saved
    with pytest.raises(InvalidCallError) as refused:
        Run.from_json(edited, graph)
    assert codes(refused.value.problems[0]) == ("saved_run_unreadable", [code])
