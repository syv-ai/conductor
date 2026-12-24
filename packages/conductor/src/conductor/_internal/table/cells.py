"""Which column types a table can keep, and how it keeps a cell of one, as polars holds it.

Polars has a column type for a few of Python's own classes, and for lists and structs of them. So a table keeps a
cell as it is only if its type is one of these, at any depth:

- one of Python's own classes polars has a type for (``CELLS``), like ``int``, ``str`` or ``date``, or a subclass
  of one;
- a ``Literal`` or an enum whose values are all of one of those classes;
- ``list[C]``, or a tuple whose items are all ``C``, for such a ``C``;
- a model, a dataclass or a ``TypedDict`` whose fields are each such a type, that declares every key a value has:
  no ``NotRequired`` field, and no config that allows extra keys;
- ``C | None`` for such a ``C``;
- ``Any``, which says nothing of its values, as a column a hook gives a type it doesn't know yet does.

A table's row declaring any other column type is refused when its node is declared (``table_cell_not_kept``), and
so is a frame returned for a ``Series`` of such rows. A union of two types, a dict, a tuple of different items or a
value that may leave out a key would come back from polars changed.

A column whose type doesn't say its polars type, like ``Any``, is made from its values, and polars picks one type
for them all. So ``[1, 1.5]`` would become ``[1.0, 1.5]``, and a model would become the dict of its fields. Such a
column is kept only if polars gives back every value as it was given, and refused when the table is made
otherwise (``table_cell_not_kept`` again): ``[1, 2]`` is kept, ``[1, 1.5]`` is not.

Every column conductor makes from cells is made by ``column_of``, whether the cells came as rows or as a table's
JSON. So what polars can't hold, or would drop without a word, is refused there, for all of them. A datetime with a
time zone is given to polars in UTC, so times of any zones share one column.

A kept cell is written by the fields its column's type declares, as they are, with no host serialization rule: a
``field_serializer`` is not applied, a ``computed_field`` is not added, a field marked ``exclude=True`` is kept,
and an instance of a subclass is written by the declared class's fields. A model or a dataclass is the dict of its
fields, an enum member its value, and a tuple a list. Say a row type has a field ``money: Money | None``: the cells
``[Money(amount=1.0), None]`` are kept as the struct column ``[{"amount": 1.0}, None]``.

``CellType`` is the one walk over a column's type, which writing a cell, the polars type a column is kept as, and
the rule above all read.
"""

from __future__ import annotations

import dataclasses
import datetime
import functools
import itertools
from collections import defaultdict
from collections.abc import Iterable, Mapping
from enum import Enum
from types import NoneType
from typing import Annotated, Any, Literal, NotRequired, get_args, get_origin

import polars as pl
from polars.exceptions import PanicException
from pydantic import BaseModel
from pydantic_core import PydanticCustomError

from conductor._internal.problem import conductor_error
from conductor._internal.types import (
    Type,
    allows_extra,
    declares_fields,
    field_hints,
    is_alias,
    is_typed_dict,
    type_fields,
    union_members,
)

from .write import CELLS

#: The polars type a table keeps a cell of each of Python's own classes as: the type ``CELLS`` names, with polars'
#: own defaults, which are a saved table's (microseconds, and no time zone).
_DTYPES = {kind: dtype() for kind, (dtype, _) in CELLS.items()}

#: Python's own classes polars has a column type for.
_KEPT_CLASSES = tuple(CELLS)


def cell_type(hint: Any) -> CellType:
    """Returns the ``CellType`` of ``hint``, made once per hint. A hint that can't be hashed, like one with a dict in
    its ``Annotated``, gets a new one each time."""
    try:
        return _cached_cell_type(hint)
    except TypeError:
        return CellType(hint)


@functools.lru_cache(maxsize=4096)  # a server meets many column types
def _cached_cell_type(hint: Any) -> CellType:
    return CellType(hint)


def _kind_of(bare: Any, members: int) -> str:
    """Says what kind of ``CellType`` a type is, from its bare hint and its number of members other than ``None``."""
    origin = get_origin(bare) or bare
    if members > 1:
        return "union"
    if declares_fields(origin):
        return "fields"
    if origin is Literal or (isinstance(origin, type) and issubclass(origin, Enum)):
        return "named"
    # a set is refused when its node is declared, for having no order, so it is taken as its items here
    if origin in (list, tuple, set, frozenset) and get_args(bare):
        return "items"
    return "value"


class CellType:
    """A column's type, as a table keeps its cells.

    It is one of five kinds, read from the hint with a type alias, ``Annotated`` and ``None`` taken off:

    - ``"fields"``: a model, a dataclass or a ``TypedDict``, kept as a struct of its declared fields;
    - ``"items"``: a list or a tuple, kept as a list of its items' type;
    - ``"named"``: an enum or a ``Literal``, kept as its values;
    - ``"value"``: anything else, like ``int``, kept as it is if polars has a type for it;
    - ``"union"``: two types or more, like ``Cat | Dog``, which a table doesn't keep.

    What a type holds (its fields, its items) is made the first time it is asked for, so a type that holds itself,
    like ``type Deep = list[Deep]`` or a tree of nodes, is walked only as deep as a value goes.

    Attributes:
        alias: The name of the type alias the hint was written as, such as ``JsonValue``, or ``None``.
        bare: The one type left once the alias, ``Annotated`` and ``None`` are taken off, or the union.
        kind: What the type is, as above.
    """

    def __init__(self, hint: Any) -> None:
        hint, self.alias = _stripped(hint)
        members = [_stripped(member) for member in union_members(hint)]
        kept = [(member, alias) for member, alias in members if member is not NoneType]
        if len(kept) == 1:
            # ``Alias | None`` is the alias, by its name
            hint, alias = kept[0]
            self.alias = self.alias or alias
        self.bare = hint
        self.kind = _kind_of(self.bare, len(kept))

    @functools.cached_property
    def _declared(self) -> dict[str, Any]:
        """Each field a type with fields declares, as written, ``NotRequired`` kept."""
        return dict(field_hints(self.bare)) if self.kind == "fields" else {}

    @functools.cached_property
    def fields(self) -> dict[str, CellType]:
        """The ``CellType`` of each field of a model, a dataclass or a ``TypedDict``, by name."""
        return (
            {name: cell_type(field) for name, field in type_fields(self.bare).items()}
            if self.kind == "fields"
            else {}
        )

    @functools.cached_property
    def items(self) -> tuple[CellType, ...]:
        """The ``CellType`` of a list's item, or of each of a tuple's items (one, for ``tuple[C, ...]``)."""
        arguments = [argument for argument in get_args(self.bare) if argument is not Ellipsis]
        return tuple(cell_type(argument) for argument in arguments) if self.kind == "items" else ()

    @functools.cached_property
    def typed_dict(self) -> bool:
        """Whether the type is a ``TypedDict``, whose value is a dict."""
        return self.kind == "fields" and is_typed_dict(self.bare)

    @functools.cached_property
    def refusal(self) -> tuple[str, str] | None:
        """Why a table can't keep a cell of the type as it is, as the type it is about and the reason, or ``None``
        if it can. It is the first type, at any depth, that the module's rule doesn't take: ``("dict[str, int]",
        "a table has no column type for it")``."""
        return self._refusal_within(set())

    def _refusal_within(self, walked: set[int]) -> tuple[str, str] | None:
        """``refusal``, walking only the types not in ``walked`` yet, so a type that holds itself ends."""
        walked.add(id(self))
        if (why := self._own_refusal()) is not None:
            return self.name, why
        parts = [*self.fields.values(), *self.items]
        return next(
            (
                found
                for part in parts
                if id(part) not in walked and (found := part._refusal_within(walked)) is not None
            ),
            None,
        )

    @property
    def name(self) -> str:
        """The type as a problem names it: its alias's name, a model's, dataclass's or ``TypedDict``'s class name,
        or its text, such as ``dict[str, int]``."""
        if self.alias is not None:
            return self.alias
        if self.kind == "fields":
            return str((get_origin(self.bare) or self.bare).__qualname__)
        return Type(self.bare).text

    def _own_refusal(self) -> str | None:
        """Why this type itself isn't one a table keeps, leaving out what it holds, or ``None``."""
        if self.kind == "union":
            return "a value of a union may be of either type"
        if self.kind == "fields":
            left_out = [
                name for name, hint in self._declared.items() if get_origin(hint) is NotRequired
            ]
            if left_out:
                return f"a value may leave out its key '{left_out[0]}'"
            if allows_extra(get_origin(self.bare) or self.bare):
                return "a value may have keys it doesn't declare"
            return None
        if self.kind == "items":
            return (
                None if len({id(item) for item in self.items}) == 1 else "its items differ in type"
            )
        if self.kind == "named":
            return None if self.dtype is not None else "its values are of different classes"
        # Any says nothing of its values, as a column a hook gives a type it doesn't know yet, so it is kept as
        # polars reads it
        if self.bare is Any or (
            isinstance(self.bare, type) and issubclass(self.bare, _KEPT_CLASSES)
        ):
            return None
        return "a table has no column type for it"

    def write(self, value: Any) -> Any:
        """Returns ``value``, a value of a type a table keeps, as a table keeps it.

        A model or a dataclass is the dict of the fields the type declares, each written by its own type, an enum
        member is its value, a tuple is a list, and anything else is as it is. A value of ``Any`` is as it is too,
        and polars makes what it can of it (``kept_column``). A ``None`` stays ``None``.
        """
        if value is None:
            return None
        if self.typed_dict:
            return {name: field.write(value[name]) for name, field in self.fields.items()}
        if self.kind == "fields":
            return {name: field.write(getattr(value, name)) for name, field in self.fields.items()}
        if self.items:
            return [self.items[0].write(one) for one in value]
        return value.value if isinstance(value, Enum) and self.bare is not Any else value

    @functools.cached_property
    def has_times(self) -> bool:
        """Whether a cell of the type may hold a time or a datetime, at any depth. A type whose cells decide its
        polars type, like ``Any``, may hold anything."""
        if self.dtype is None:
            return True
        if self.items:
            return self.items[0].has_times
        parts = self.fields.values()
        return self.dtype in (pl.Datetime, pl.Time) or any(part.has_times for part in parts)

    @functools.cached_property
    def dtype(self) -> Any:
        """The polars type a table keeps a column of the type as, or ``None`` where the cells decide it.

        ``Money | None``, with ``Money`` declaring ``amount: float``, is ``Struct({"amount": Float64})``,
        ``list[int]`` and ``tuple[int, ...]`` are ``List(Int64)``, a subclass of ``str`` and a ``Literal`` or an enum
        whose values are all texts ``String``. A ``datetime`` with a time zone and a ``Decimal`` of a scale other than 0 differ from
        their class's own polars type, and a type met again inside itself, like a tree of nodes, is ``None``.
        """
        # a type met again inside itself, while its own polars type is worked out, gives None
        self.__dict__["dtype"] = None
        if self.kind == "fields":
            fields = {name: field.dtype for name, field in self.fields.items()}
            return None if None in fields.values() else pl.Struct(fields)
        if self.items:
            return None if self.items[0].dtype is None else pl.List(self.items[0].dtype)
        if self.kind == "named":
            origin = get_origin(self.bare) or self.bare
            return _one_dtype(
                get_args(self.bare) if origin is Literal else [member.value for member in origin]
            )
        if self.kind != "value" or not isinstance(self.bare, type):
            return None
        # a subclass, like a str of its own, is kept as the nearest of Python's own classes it is one of
        return next((_DTYPES[kind] for kind in self.bare.__mro__ if kind in _DTYPES), None)


def _stripped(hint: Any) -> tuple[Any, str | None]:
    """Returns ``hint`` with ``Annotated`` and any type alias taken off, and the name of the first alias, if any."""
    alias = None
    while get_origin(hint) is Annotated or is_alias(hint):
        if is_alias(hint):
            alias = alias or str(hint.__name__)
            hint = hint.__value__
        else:
            hint = get_args(hint)[0]
    return hint, alias


def _one_dtype(values: Any) -> Any:
    """Returns the polars type of ``values``, a ``Literal``'s or an enum's, when they are all of the first one's
    class and it is one of Python's own, or ``None``. ``Literal["a", "b"]`` is ``String``, and ``Literal["a", 1]``
    is ``None``."""
    first = type(values[0])
    return _DTYPES.get(first) if all(type(value) is first for value in values) else None


#: What to do about a column of a type a table doesn't keep as it is.
GIVE_A_KEPT_TYPE = "Give the column a type a table keeps"

#: What to do about a column of a type a table keeps, whose cells polars has no one column type for.
GIVE_ONE_TYPE = "Give its cells values polars holds in one column type"


def cell_not_kept(
    column: str, cell: str, reason: str, fix: str = GIVE_A_KEPT_TYPE
) -> PydanticCustomError:
    """The error for a column of a type a table doesn't keep as it is, or of values polars would change or has no
    one column type for.

    Args:
        column: The column's name.
        cell: The type, in the column's type, that a table doesn't keep, such as ``Any``.
        reason: Why a table doesn't keep it.
        fix: What to do about it, before the advice every such error ends with: pass the rows as a ``Series``.
    """
    return conductor_error(
        "table_cell_not_kept",
        "column '{column}' holds {cell}, which a table doesn't keep as it is: {reason}. "
        + fix
        + ", or pass the rows as a Series, a list that keeps each value as it is",
        {"column": column, "cell": cell, "reason": reason},
    )


#: Why a table can't keep a column of cells polars has no one type for.
_NO_ONE_TYPE = "polars has no one column type for its cells, such as for a datetime with a time zone beside one without, a number beside a list, a set, or a decimal of more than 38 digits"

#: Why a table can't keep a column with a value polars can't hold, or puts a null in place of.
_NO_TYPE_FOR_A_VALUE = "polars has no column type for a value in it"

#: Why a table can't keep a time with a time zone.
_ZONE_DROPPED = "a time in it has a time zone, and polars keeps a time without one"

#: Why a table can't keep a column of values of two classes with different fields, such as two models.
_FIELDS_DIFFER = "it has values of two classes whose fields differ, and polars reads each by the fields of the first"

#: Why a table can't keep a column where polars reads a dataclass as a list.
_NAMES_LOST = "polars would keep a dataclass in it as a list of its values, without their names"

#: Why a table can't keep a column with a cell that has no end.
_TOO_DEEP = "a cell in it holds itself, or is nested too deep to read"

#: What is wrong with a column that has a date Python has no year for.
OUT_OF_YEARS = "has a date outside the years 1 to 9999 (a time with a time zone is counted in UTC), which Python can't hold"

#: What is wrong with a column that has a whole number polars has no type for, or an ``Int64`` can't hold.
TOO_BIG_FOR_INT64 = "has a whole number too big for an Int64, which is what a saved run reads its whole numbers back as"


def kept_column(name: str, cells: list[Any], cell: CellType) -> pl.Series:
    """Returns the cells of the column ``name``, each a value of ``cell``, a type a table keeps, as a table keeps
    them.

    It is the column ``polars_column`` makes, with one more check for a type that doesn't say its polars type
    (``CellType.dtype`` is ``None``), like ``Any``. Such a column gets the type polars picks for its values. It is
    kept only if polars gives back each value as it was written, of the same class: ``[1, 2]`` is kept, but
    ``[1, 1.5]`` would come back as ``[1.0, 1.5]``, a model as a dict, and two dicts with different keys each with
    the other's keys added.

    Raises:
        PydanticCustomError: ``table_cell_not_kept`` or ``column_not_saved``, as ``column_of`` raises them, or
            ``table_cell_not_kept`` if polars would change a cell of a type that doesn't say its polars type.
    """
    column = polars_column(name, cells, cell)
    if cell.dtype is None and not _gives_back(_written(cells, cell), column):
        raise cell_not_kept(
            name, cell.name, "polars has no column type for a value in it, or would change one"
        )
    return column


def polars_column(name: str, cells: list[Any], cell: CellType) -> pl.Series:
    """Makes the column ``column_of`` makes, and refuses one polars can only keep as Python objects.

    Raises:
        PydanticCustomError: ``table_cell_not_kept`` if polars has no one column type for the cells, such as for a
            ``datetime`` with a time zone beside one without; and what ``column_of`` raises.
    """
    column = column_of(name, cells, cell)
    if column.dtype == pl.Object:
        raise _refused(name, cell, _NO_ONE_TYPE)
    return column


def column_of(name: str, cells: list[Any], cell: CellType) -> pl.Series:
    """Makes the polars column ``name`` from its cells, each a value of the type ``cell``.

    A column of a model, a dataclass or a ``TypedDict`` is built field by field, each field a column of its own, so
    no dict is made per cell: ``[Money(amount=1.0), None]`` gives the column ``amount`` ``[1.0, None]``, made into
    the struct column ``[{"amount": 1.0}, None]``. Any other column is written cell by cell (``CellType.write``).

    Polars picks one type for the cells and converts each cell to it, so ``[1, 2.5]`` becomes floats. Where the
    cells give no type, the column is of its type's own (``CellType.dtype``). So a ``Money`` column of no cells, or
    of only ``None``, is ``Struct({"amount": Float64})``, as one of one cell is (``column_dtype``).

    Cells polars has no one type for give a column of Python objects (``Object``). A saved table's row type may
    still read each of those by its class. Anywhere else such a column is refused (``polars_column``).

    Args:
        name: The name the column gets.
        cells: The cells, ``None`` for a blank one.
        cell: The type of the cells, ``Any`` where nothing is known of them.

    Raises:
        PydanticCustomError: ``table_cell_not_kept`` if a cell can't be read or polars can't take it, or would drop
            a value or a part of one: a ``time`` with a time zone, or a ``timedelta`` too long for the column.
            ``column_not_saved`` for a whole number so big that polars has no type for it, or a time that is
            outside the years 1 to 9999 in UTC.
    """
    try:
        return _checked_column(name, cells, cell)
    except _CellLostError as lost:
        raise _refused(name, lost.cell or cell, lost.fault) from None


def _checked_column(name: str, cells: list[Any], cell: CellType) -> pl.Series:
    """Makes the column ``column_of`` returns, or one of its fields, and checks that it lost nothing.

    Polars raises many classes for cells it can't take, a Rust panic too, and a cell of a host's own class may raise
    anything as it is read. So whatever is raised here says that the cells can't be kept. Its message may quote a
    cell, so it isn't passed on. Running out of memory says nothing of the cells, so that is raised as it is.

    Raises:
        _CellLostError: The cells can't be kept.
    """
    try:
        return _made_column(name, cells, cell)
    except MemoryError:
        raise
    except _CellLostError as lost:
        lost.cell = lost.cell or cell
        raise
    except RecursionError:
        raise _CellLostError(_TOO_DEEP, cell) from None
    except (Exception, PanicException):
        raise _CellLostError(_NO_TYPE_FOR_A_VALUE, cell) from None


def _made_column(name: str, cells: list[Any], cell: CellType) -> pl.Series:
    """Makes and checks the column for ``_checked_column``, which refuses it for whatever is raised here."""
    if cell.kind == "fields":
        typed_dict = cell.typed_dict
        parts = []
        for field, field_type in cell.fields.items():
            part = _checked_column(
                field, [_field_of(one, field, typed_dict) for one in cells], field_type
            )
            # polars has no struct of Python objects
            if part.dtype == pl.Object:
                raise _CellLostError(_NO_ONE_TYPE, field_type)
            parts.append(part)
        column = pl.DataFrame(parts, height=len(cells)).to_struct(name)
        present = pl.Series([one is not None for one in cells], dtype=pl.Boolean)
        return pl.select(pl.when(present).then(column)).to_series().alias(name)
    written = _written(cells, cell)
    given = _in_utc(written) if cell.has_times else written
    column = pl.Series(name, given, strict=False)
    _check_nothing_lost(column, given)
    if cell.dtype is None:
        return column
    dtype = column_dtype(column.dtype, cell.dtype)
    return column if dtype == column.dtype else column.cast(dtype)


class _CellLostError(Exception):
    """A column's cell, or a part of one, that can't be kept.

    Attributes:
        fault: What is wrong with the column, one of the texts above.
        cell: The type of the cells it is about, or ``None`` where that isn't known yet.
    """

    def __init__(self, fault: str, cell: CellType | None = None) -> None:
        super().__init__(fault)
        self.fault = fault
        self.cell = cell


def _refused(column: str, cell: CellType, fault: str) -> PydanticCustomError:
    """The error for the table's column ``column``, with cells of the type ``cell``, for what is wrong with it."""
    if fault in (TOO_BIG_FOR_INT64, OUT_OF_YEARS):
        return conductor_error("column_not_saved", "column '{column}' " + fault, {"column": column})
    fix = GIVE_A_KEPT_TYPE if cell.dtype is None else GIVE_ONE_TYPE
    return cell_not_kept(column, cell.name, fault, fix)


def _written(cells: list[Any], cell: CellType) -> list[Any]:
    """Returns the cells, each written as a table keeps it (``CellType.write``)."""
    # a value of a type with no items or fields, Any's too, is written as it is
    return cells if cell.kind == "value" else [cell.write(one) for one in cells]


def _in_utc(cells: list[Any]) -> list[Any]:
    """Returns the cells with each datetime that has a time zone in UTC, at any depth, as polars is given them.

    Polars has one time zone per column, and a saved run keeps UTC. So a time in Copenhagen beside one in New York
    would have no column type, though both are instants. A datetime with no zone stays as it is, and so does one
    inside a model or a dataclass, which is no list or dict to make again.

    Raises:
        _CellLostError: A ``time`` has a time zone, which polars drops, or a datetime is outside the years 1 to 9999
            in UTC.
    """
    return [_with_utc(one) for one in cells] if _has_zoned_datetime(cells) else cells


def _has_zoned_datetime(cells: list[Any]) -> bool:
    """Says whether a datetime in the cells, or inside them, has a time zone other than UTC.

    The cells of each depth are looked at together, so a long list is checked at once. An object that is there
    twice at one depth is looked into once, so lists that share their items cost no more than what they hold.

    Raises:
        _CellLostError: A ``time`` in or inside the cells has a time zone.
        RecursionError: A cell holds itself, or is nested about as deep as Python can call.
    """
    found = False
    parts: list[Any] = []
    kinds = set(map(type, cells))
    for kind in kinds:
        given: list[Any] = cells if len(kinds) == 1 else [one for one in cells if type(one) is kind]
        if issubclass(kind, datetime.datetime):
            # not a set of the zones: a host's own tzinfo may have no hash
            found = found or any(
                one.tzinfo is not None and one.tzinfo is not datetime.UTC for one in given
            )
        elif issubclass(kind, datetime.time):
            if any(one.tzinfo is not None for one in given):
                raise _CellLostError(_ZONE_DROPPED)
        elif issubclass(kind, Mapping):
            parts.extend(part for one in _each_once(given) for part in one.values())
        elif issubclass(kind, list | tuple):
            parts.extend(itertools.chain.from_iterable(_each_once(given)))
        elif names := _field_names(kind):
            parts.extend(getattr(one, name, None) for one in _each_once(given) for name in names)
    return (bool(parts) and _has_zoned_datetime(parts)) or found


def _each_once(cells: list[Any]) -> Iterable[Any]:
    """Returns the cells with an object that is there more than once given once."""
    return {id(one): one for one in cells}.values()


def _with_utc(value: Any) -> Any:
    """Returns ``value`` with each datetime in it that has a time zone in UTC, in its lists and dicts too.

    Raises:
        _CellLostError: Such a datetime is outside the years 1 to 9999 in UTC.
    """
    if isinstance(value, datetime.datetime):
        try:
            # a tzinfo may know no offset, and Python counts such a datetime as one with no time zone
            return value if value.utcoffset() is None else value.astimezone(datetime.UTC)
        except OverflowError:
            raise _CellLostError(OUT_OF_YEARS) from None
    if isinstance(value, Mapping):
        return {key: _with_utc(part) for key, part in value.items()}
    if isinstance(value, tuple) and hasattr(value, "_make"):
        return value._make(map(_with_utc, value))
    if isinstance(value, list | tuple):
        return [_with_utc(part) for part in value]
    return value


def _field_names(kind: type) -> list[str]:
    """Returns the names of the fields of a model, a dataclass or a named tuple, and none for any other class."""
    if issubclass(kind, BaseModel):
        return list(kind.model_fields)
    if dataclasses.is_dataclass(kind):
        return [field.name for field in dataclasses.fields(kind)]
    # any other class may have a ``_fields`` that means something else
    return list(getattr(kind, "_fields", ())) if issubclass(kind, tuple) else []


def _check_nothing_lost(column: pl.Series, cells: Iterable[Any]) -> None:
    """Checks that ``column``, which polars made from ``cells``, has a value for each of theirs, at any depth.

    Polars puts a null in place of a value it has no room for, such as ``10**400`` or a very long ``timedelta``. So
    a column with fewer values than its cells has lost one.

    Raises:
        _CellLostError: A value was lost, or the values are of classes whose fields differ, which polars mixes up.
    """
    given = [one for one in cells if one is not None]
    kept = len(column) - column.null_count()
    if kept < len(given):
        values = [one for one in given if not _is_numpy_nat(one)]
        if kept < len(values):
            too_big = any(map(_past_int64, values))
            raise _CellLostError(TOO_BIG_FOR_INT64 if too_big else _NO_TYPE_FOR_A_VALUE)
    dtype = column.dtype
    if isinstance(dtype, pl.List):
        # polars reads a dataclass as the list of its values, with no names, where the first cell of the column is a
        # list or is blank inside another dataclass
        if any(
            dataclasses.is_dataclass(kind) and not issubclass(kind, list | tuple)
            for kind in set(map(type, given))
        ):
            raise _CellLostError(_NAMES_LOST)
        # polars takes a model as pydantic writes it, and one it writes as a list has no items here to compare
        items = [one for one in given if not isinstance(one, BaseModel)]
        _check_nothing_lost(column.explode(), itertools.chain.from_iterable(items))
    if isinstance(dtype, pl.Struct):
        kinds = {type(one) for one in given if not isinstance(one, Mapping)}
        if len({tuple(_field_names(kind)) for kind in kinds}) > 1:
            raise _CellLostError(_FIELDS_DIFFER)
        # only the keys each value has, so many dicts with few keys in common cost no more than what is in them
        by_field: defaultdict[str, list[Any]] = defaultdict(list)
        for one in given:
            # polars makes a struct of a model and of a named tuple too, by their attributes
            fields = (
                one
                if isinstance(one, Mapping)
                else {field.name: getattr(one, field.name, None) for field in dtype.fields}
            )
            for name, value in fields.items():
                by_field[name].append(value)
        # taken apart once: polars walks every field to give one of them
        columns = column.struct.unnest()
        for name, parts in by_field.items():
            _check_nothing_lost(columns[name], parts)


def _is_numpy_nat(value: Any) -> bool:
    """Says whether ``value`` is numpy's "not a time", a blank that isn't ``None``. It equals nothing, itself too."""
    return type(value).__name__ in ("datetime64", "timedelta64") and bool(value != value)


def _past_int64(value: Any) -> bool:
    """Says whether ``value`` is a whole number an ``Int64`` can't hold."""
    return isinstance(value, int) and not -(2**63) <= value < 2**63


def column_dtype(read: Any, declared: Any) -> Any:
    """Returns ``read``, a column's polars type as read from its cells, with ``declared`` wherever it is ``Null``.

    ``declared`` is the polars type of the column's type (``CellType.dtype``). Cells say what a type leaves open, a
    ``Decimal``'s scale and a ``datetime``'s time zone, so ``[Decimal("1.25")]`` is ``Decimal(38, 2)``. But a
    column with no cells, or with only ``None`` or only empty lists, says nothing, and polars reads it as ``Null``.
    That column is of its declared type: a ``Literal["a", "b"]`` column with no rows is ``String``, and ``[[], []]``
    of ``list[int]`` is ``List(Int64)``.
    """
    if read == pl.Null:
        return declared
    if isinstance(read, pl.List) and isinstance(declared, pl.List):
        return pl.List(column_dtype(read.inner, declared.inner))
    if isinstance(read, pl.Struct) and isinstance(declared, pl.Struct):
        fields = {field.name: field.dtype for field in declared.fields}
        # a field the declared struct doesn't name, as a host's frame may have, keeps its own type
        return pl.Struct(
            {
                field.name: column_dtype(field.dtype, fields.get(field.name, field.dtype))
                for field in read.fields
            }
        )
    return read


def _gives_back(written: list[Any], column: pl.Series) -> bool:
    """Says whether ``column``, built from the cells ``written``, gives back each of them, of the same class.

    A column whose cells are all of one of Python's own classes polars has a type for, or ``None``, is kept as it
    is, which the classes of its cells say without comparing each cell.
    """
    classes = {type(one) for one in written} - {NoneType}
    if len(classes) <= 1 and classes <= set(CELLS):
        return True
    return all(map(_same, written, column.to_list()))


def _same(given: Any, kept: Any) -> bool:
    """Says whether ``kept``, a value polars gave back, is ``given``: of the same class, with the same keys, and
    equal, at any depth. ``1`` and ``1.0`` are equal in Python, but not the same here."""
    if type(given) is not type(kept):
        return False
    if isinstance(given, list):
        return len(given) == len(kept) and all(map(_same, given, kept))
    if isinstance(given, dict):
        return given.keys() == kept.keys() and all(
            _same(one, kept[key]) for key, one in given.items()
        )
    return bool(given == kept)


def _field_of(cell: Any, field: str, typed_dict: bool) -> Any:
    """Returns the field ``field`` of ``cell``, or ``None`` for a cell that is."""
    if cell is None:
        return None
    return cell[field] if typed_dict else getattr(cell, field)
