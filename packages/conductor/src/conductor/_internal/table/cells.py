"""Which column types a table can keep, and how it keeps a cell of one, as polars holds it.

Polars has a column type for a few of Python's own classes, and for lists and structs of them. So a table keeps a
cell as it is only if its type is one of these, at any depth:

- one of Python's own classes polars has a type for (``CELLS``), like ``int``, ``str`` or ``date``, or a subclass
  of one;
- a ``Literal`` or an enum whose values are all of one of those classes;
- ``list[C]``, or a tuple whose items are all ``C``, for such a ``C``;
- a model, a dataclass or a ``TypedDict`` whose fields are each such a type, that declares every key a value has:
  no ``NotRequired`` field, and no config that allows extra keys;
- a pydantic ``RootModel`` of such a type, kept as its root;
- ``C | None`` for such a ``C``;
- ``Any``, which says nothing of its values, as a column a hook gives a type it doesn't know yet does.

A table's row declaring any other column type is refused when its node is declared (``table_cell_not_kept``), and
so is a frame returned for a ``Series`` of such rows. A union of two types, a dict, a tuple of different items or a
value that may leave out a key would come back from polars changed.

One rule says what a table keeps, wherever its cells come from: a cell may change its type only when its value stays
equal. Polars has one type per column, and reads a host's own objects by rules of its own. So ``column_of``, which
makes every column from cells, does two things:

1. It makes each cell plain (``_plain``): a model the dict of its fields, a tuple a list, a datetime with a time zone
   the same instant in UTC. A host's own code runs in this step only.
2. It checks that no cell is nested too deep (``_nested_too_deep``) and that the objects in a column have the same keys
   (``_check_same_keys``), lets polars pick the column's type, and checks that polars gives back each cell equal
   (``_check_equal``). So ``[1, 1.5]`` becomes ``[1.0, 1.5]``, and ``[1, "x"]`` is refused (``cell_changed``).

A cell a caller, a frame or a table's JSON gives for a declared column is also read by the column's type, from the
cell's JSON, where a date is text. So the same rule holds one step earlier: a value JSON has no kind for must be of the
class the type says at that place (``CellType.given``), or the column is refused.

A kept cell is written by the fields its column's type declares, as they are, with no host serialization rule: a
``field_serializer`` is not applied, a ``computed_field`` is not added, a field marked ``exclude=True`` is kept,
and an instance of a subclass is written by the declared class's fields. A model or a dataclass is the dict of its
fields, an enum member its value, and a tuple a list. Say a row type has a field ``money: Money | None``: the cells
``[Money(amount=1.0), None]`` are kept as the struct column ``[{"amount": 1.0}, None]``.

``CellType`` is the one walk over a column's type, which writing a cell, the polars type a column is kept as, and
the rule above all read.
"""

from __future__ import annotations

import contextlib
import datetime
import functools
from collections.abc import Callable, Iterable, Iterator, Mapping, Set
from decimal import Decimal
from enum import Enum
from types import NoneType
from typing import Annotated, Any, Literal, NotRequired, get_args, get_origin
from zoneinfo import ZoneInfo

import polars as pl
from polars.exceptions import PanicException
from pydantic import BaseModel, RootModel
from pydantic_core import PydanticCustomError

from conductor._internal.base import JSON_LEAVES, fields_of, is_json_data, without_root
from conductor._internal.problem import (
    CellFault,
    cell_not_kept,
    cell_of_another_type,
    conductor_error,
)
from conductor._internal.types import (
    Type,
    alias_value,
    allows_extra,
    declares_fields,
    field_hints,
    is_alias,
    is_typed_dict,
    made_key,
    type_fields,
    union_members,
)

from .write import CELLS

#: The polars type a table keeps a cell of each of Python's own classes as: the type ``CELLS`` names, with polars'
#: own defaults, which are a saved table's (microseconds, and no time zone).
_DTYPES = {kind: dtype() for kind, (dtype, _) in CELLS.items()}

#: Python's own classes polars has a column type for.
_KEPT_CLASSES = tuple(CELLS)

#: The most lists and objects a table's cell may have inside one another. ``[[1]]`` has 2. The time polars takes for a
#: cell grows with about the cube of it: 15 KB of rows 180 deep took 12 seconds.
_MOST_NESTED = 20


def cell_type(hint: Any) -> CellType:
    """Returns the ``CellType`` of ``hint``, made once per hint. A hint that can't be hashed, like one with a dict in
    its ``Annotated``, gets a new one each time."""
    try:
        return _cached_cell_type(made_key(hint), hint)
    except TypeError:
        return CellType(hint)


@functools.lru_cache(maxsize=4096)  # a server meets many column types
def _cached_cell_type(key: tuple[Any, ...], hint: Any) -> CellType:  # noqa: ARG001  the key keeps int | str from str | int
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

    It is one of five kinds, read from the hint with a type alias, ``Annotated`` and ``None`` taken off, and with
    the root's type in place of a pydantic ``RootModel``:

    - ``"fields"``: a model, a dataclass or a ``TypedDict``, kept as a struct of its declared fields;
    - ``"items"``: a list or a tuple, kept as a list of its items' type;
    - ``"named"``: an enum or a ``Literal``, kept as its values;
    - ``"value"``: anything else, like ``int``, kept as it is if polars has a type for it;
    - ``"union"``: two types or more, like ``Cat | Dog``, which a table doesn't keep.

    What a type holds (its fields, its items) is made the first time it is asked for, so a type that holds itself,
    like ``type Deep = list[Deep]`` or a tree of nodes, is walked only as deep as a value goes.

    Attributes:
        alias: The name of the type alias the hint was written as, such as ``JsonValue``, or ``None``.
        bare: The one type left once the alias, ``Annotated``, ``None`` and a ``RootModel`` are taken off, or the
            union.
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
    def refusal(self) -> tuple[str, CellFault] | None:
        """Why a table can't keep a cell of the type as it is, as the type it is about and the fault, or ``None``
        if it can. It is the first type, at any depth, that the module's rule doesn't take: ``dict[str, int]``, of
        which the fault says that a table has no column type for it. A type that nests too deep is refused as a
        whole."""
        found = self._refusal_within(set())
        if found is None and self.dtype is not None and is_nested_too_deep(self.dtype):
            return self.name, CellFault(
                "cell_nested_too_deep",
                f"it has more than {_MOST_NESTED} lists and objects inside one another",
            )
        return found

    def _refusal_within(self, walked: set[int]) -> tuple[str, CellFault] | None:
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

    def _own_refusal(self) -> CellFault | None:
        """Why this type itself isn't one a table keeps, leaving out what it holds, or ``None``."""
        if self.kind == "union":
            return CellFault("cell_type_union", "a value of a union may be of either type")
        if _is_root_model(self.bare):
            return CellFault(
                "cell_type_root_may_be_none",
                "its root may be None, which a table can't tell from a blank cell",
            )
        if self.kind == "fields":
            left_out = [
                name for name, hint in self._declared.items() if get_origin(hint) is NotRequired
            ]
            if left_out:
                return CellFault(
                    "cell_type_key_left_out",
                    "a value may leave out its key '{key}'",
                    {"key": left_out[0]},
                )
            if allows_extra(get_origin(self.bare) or self.bare):
                return CellFault("cell_type_extra_keys", "a value may have keys it doesn't declare")
            return None
        if self.kind == "items":
            if len({id(item) for item in self.items}) == 1:
                return None
            return CellFault("cell_type_items_differ", "its items differ in type")
        if self.kind == "named":
            if self.dtype is not None:
                return None
            return CellFault("cell_type_values_differ", "its values are of different classes")
        # Any says nothing of its values, as a column a hook gives a type it doesn't know yet, so it is kept as
        # polars reads it
        if self.bare is Any or (
            isinstance(self.bare, type) and issubclass(self.bare, _KEPT_CLASSES)
        ):
            return None
        return CellFault("cell_type_not_in_tables", "a table has no column type for it")

    def field_of(self, value: Any, name: str) -> Any:
        """Returns the field ``name`` of ``value``, a value of the type or ``None``, or ``None`` where ``value`` is."""
        value = without_root(value)
        if value is None:
            return None
        return value[name] if self.typed_dict else getattr(value, name)

    def plain(self, value: Any) -> Any:
        """Returns ``value``, a value of the type or ``None``, in polars' own kinds (``_plain``).

        A model or a dataclass is the dict of the fields the type declares, so a subclass is written as the declared
        class. A value of a type that says nothing of it, like ``Any``, is written by its own class.
        """
        value = without_root(value)
        if value is None:
            return None
        if self.fields:
            return {
                name: field.plain(self.field_of(value, name)) for name, field in self.fields.items()
            }
        if self.items:
            return [self.items[0].plain(one) for one in value]
        return _plain(value)

    def given(self, value: Any) -> Any:
        """Returns ``value``, a cell a caller, a frame or a table's JSON gives for a column of the type, plain, for the
        type to read from its JSON.

        JSON writes a date, a decimal or bytes as text. So each value inside the cell must be JSON data, or of the one
        of Python's own classes its type is kept as. A date where the type says ``str``, or says nothing of the value
        as ``Any`` does, or under a key the type doesn't declare, would be read as a text, so it is refused.

        Raises:
            _NotOfItsTypeError: A value inside the cell would be read as another value.
        """
        value = without_root(value)
        if self.kind == "fields" and (parts := fields_of(value)) is not None:
            # a subclass's own fields are left out, as ``plain`` leaves them out
            declared_only = not self.typed_dict and isinstance(
                value, get_origin(self.bare) or self.bare
            )
            return {
                name: self.fields.get(name, cell_type(Any)).given(part)
                for name, part in parts.items()
                if name in self.fields or not declared_only
            }
        if self.items and isinstance(value, list | tuple):
            return [self.items[0].given(part) for part in value]
        plain = _plain(value)
        if self._is_kept_as(type(plain)) or is_json_data(plain):
            return plain
        # a float's own check takes a decimal as the nearest float, as it does in a node's return
        if type(plain) is Decimal and self._is_kept_as(float):
            return float(plain)
        raise _NotOfItsTypeError(type(plain).__name__)

    def _is_kept_as(self, kind: type) -> bool:
        """Whether ``kind`` is the one of Python's own classes a table keeps a value of the type as."""
        return self.dtype is not None and self.dtype.to_python() is kind

    def all_given(self, cells: list[Any]) -> list[Any]:
        """Returns each of a column's cells as ``given`` does. Most columns hold only cells that are plain already."""
        if all(
            kind in JSON_LEAVES or self._is_kept_as(kind) for kind in set(map(type, cells))
        ) and _are_plain(cells):
            return cells
        return [self.given(one) for one in cells]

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
    """Returns ``hint`` with ``Annotated`` and any type alias taken off, and the name of the first alias, if any.

    A pydantic ``RootModel`` is its root's type, since pydantic writes and reads one as its root alone. One whose
    root may be ``None`` is left as it is, and refused (``CellType.refusal``).
    """
    alias = None
    while True:
        if is_alias(hint):
            alias = alias or str(hint.__name__)
            hint = alias_value(hint)
        elif get_origin(hint) is Annotated:
            hint = get_args(hint)[0]
        elif _is_root_model(hint) and NoneType not in union_members(
            _stripped(type_fields(hint)["root"])[0]
        ):
            hint = type_fields(hint)["root"]
        else:
            return hint, alias


def _is_root_model(hint: Any) -> bool:
    """Whether ``hint`` is a pydantic ``RootModel``, whose value is written as its root alone."""
    return isinstance(hint, type) and issubclass(hint, RootModel)


def _one_dtype(values: Any) -> Any:
    """Returns the polars type of ``values``, a ``Literal``'s or an enum's, when they are all of the first one's
    class and it is one of Python's own, or ``None``. ``Literal["a", "b"]`` is ``String``, and ``Literal["a", 1]``
    is ``None``."""
    first = type(values[0])
    return _DTYPES.get(first) if all(type(value) is first for value in values) else None


#: What to do about a column of a type a table keeps, whose cells polars has no one column type for.
_GIVE_ONE_TYPE = "Give its cells values polars holds in one column type"

#: Why a table can't keep a column whose cells raise as they are read, or that polars raises for.
_NO_TYPE = CellFault(
    "cell_unreadable", "a cell in it can't be read, or polars has no column type for it"
)

#: Why a table can't keep a column of cells polars has no one type for.
_NO_ONE_TYPE = CellFault(
    "cells_without_one_type",
    "polars has no one column type for its cells, such as for a datetime with a time zone beside one without, a set, or an object of a class it doesn't know",
)

#: Why a table can't keep a time with a time zone.
_ZONE_DROPPED = CellFault(
    "cell_time_with_zone", "a time in it has a time zone, and polars keeps a time without one"
)

#: Why a table can't keep an object with a key that isn't text, such as ``{1: "a"}``.
_KEY_NOT_TEXT = CellFault("cell_key_not_text", "an object in it has a key that isn't text")

#: Why a table can't keep a value of a subclass that isn't equal to its value as one of Python's own classes.
_NOT_ITS_OWN_CLASS = CellFault(
    "cell_not_its_own_class",
    "a value in it isn't equal to the same value of Python's own class, such as a pandas time with nanoseconds",
)

#: Why a table can't keep a duration of numpy's.
_TOO_LONG = CellFault(
    "cell_duration_too_long",
    "a duration in it is longer than Python can hold, or in a unit with no fixed length",
)

#: Why a table can't keep a column with a cell that is nested too deep, or has no end.
_TOO_DEEP = CellFault(
    "cell_nested_too_deep",
    f"a cell in it has more than {_MOST_NESTED} lists and objects inside one another, or holds itself",
)

#: Why a table can't keep a column of a type that is nested too deep itself, whatever its cells are. One that holds
#: itself in a field has no polars type, since each object in it has another one.
_TYPE_TOO_DEEP = CellFault(
    "cell_nested_too_deep",
    f"its type has more than {_MOST_NESTED} lists and objects inside one another, as one with a field of the type itself has",
)

#: What to do about a column with a cell that is nested too deep.
_NEST_LESS = f"Nest its cells at most {_MOST_NESTED} deep"

#: What is wrong with a column that has a date Python has no year for.
OUT_OF_YEARS = "has a date outside the years 1 to 9999 (a time with a time zone is counted in UTC), which Python can't hold"

#: What is wrong with a column that has a whole number polars has no type for, or an ``Int64`` can't hold.
TOO_BIG_FOR_INT64 = "has a whole number too big for an Int64, which is what a saved run reads its whole numbers back as"


def column_of(name: str, cells: list[Any], cell: CellType) -> pl.Series:
    """Makes the polars column ``name`` from its cells, and refuses it unless polars gives back each cell equal.

    Each cell is made plain first (``CellType.plain``). Polars then picks one type for them all and converts each
    cell to it. That is fine where the value stays equal, as ``1`` does in ``[1, 2.5]``, and refused where it
    doesn't, as in ``[1, "x"]``. The reference says what is equal (``python -m conductor.about types``).

    Where the cells give no type, the column is of its type's own (``CellType.dtype``). So a ``Money`` column of no
    cells, or of only ``None``, is ``Struct({"amount": Float64})``, as one of one cell is (``column_dtype``).

    Args:
        name: The name the column gets.
        cells: The cells, ``None`` for a blank one.
        cell: The type of the cells, ``Any`` where nothing is known of them.

    Raises:
        PydanticCustomError: A ``CellFault``'s if a cell can't be read, or polars wouldn't give it back equal.
            ``column_not_saved`` for a whole number so big that polars has no type for it, or a time that is
            outside the years 1 to 9999 in UTC.
    """
    with _refusing(name, cell):
        return _column_of(name, cells, cell)


def cells_given(name: str, cells: list[Any], cell: CellType) -> list[Any]:
    """Returns the cells given for the column ``name``, plain, for its type to read from their JSON (``CellType.given``).

    Raises:
        PydanticCustomError: A ``CellFault``'s if a cell can't be read or is nested too deep, or
            ``cell_of_another_type`` if its type would read it as another value. ``column_not_saved`` for a time that is outside the years 1 to 9999 in UTC.
    """
    with _refusing(name, cell):
        given = cell.all_given(cells)
        if _nested_too_deep(given, _parts_of_cell):
            raise _NotEqualError(_TOO_DEEP)
        return given


def refuse_nested_too_deep(name: str, dtype: Any, cell: CellType) -> None:
    """Refuses the column ``name`` of a frame someone gives, of the polars type ``dtype``, if it is nested too deep.

    Raises:
        PydanticCustomError: ``cell_nested_too_deep``, as rows with such a cell are refused.
    """
    if is_nested_too_deep(dtype):
        raise cell_not_kept(name, cell.name, _TOO_DEEP, _NEST_LESS)


def object_column(name: str, cells: list[Any], *, plain: bool = False) -> pl.Series:
    """Makes a column that holds each cell as a Python object, made plain (``_plain``), for a row type to read.

    They are plain since polars can't hold every object so, such as an enum member beside ``None``.

    Args:
        name: The name the column gets.
        cells: The cells, ``None`` for a blank one.
        plain: Whether the cells are plain already, as those of JSON text are.

    Raises:
        PydanticCustomError: A ``CellFault``'s if a cell can't be read, or ``column_not_saved`` for a time that
            is outside the years 1 to 9999 in UTC.
    """
    with _refusing(name, cell_type(Any)):
        given = cells if plain else [_plain(one) for one in cells]
        return pl.Series(name, given, dtype=pl.Object)


@contextlib.contextmanager
def _refusing(name: str, cell: CellType) -> Iterator[None]:
    """Refuses the column ``name``, of cells of the type ``cell``, for whatever is raised as it is made.

    Polars raises many classes for cells it can't take, a Rust panic too, and a cell of a host's own class may raise
    anything as it is read. So whatever is raised says that the column can't be kept. Its message may quote a cell, so
    it isn't passed on. Running out of memory says nothing of the cells, so that is raised as it is.

    Raises:
        PydanticCustomError: As ``column_of`` raises it.
    """
    try:
        yield
        return
    except MemoryError:
        raise
    except _NotOfItsTypeError as refused:
        error = cell_of_another_type(name, cell.name, refused.kind)
    except _NotSavedError as refused:
        error = conductor_error(
            "column_not_saved", "column '{column}' " + refused.fault, {"column": name}
        )
    except _NotEqualError as refused:
        error = _cells_not_kept(name, cell, refused.fault)
    except RecursionError:
        error = _cells_not_kept(name, cell, _TOO_DEEP)
    except (Exception, PanicException):
        error = _cells_not_kept(name, cell, _NO_TYPE)
    raise error


def _cells_not_kept(name: str, cell: CellType, fault: CellFault) -> PydanticCustomError:
    """The refusal of the column ``name`` for a fault of its cells, with what to do about it."""
    if fault == _TOO_DEEP:
        return cell_not_kept(name, cell.name, fault, _NEST_LESS)
    if cell.dtype is None:
        return cell_not_kept(name, cell.name, fault)
    return cell_not_kept(name, cell.name, fault, _GIVE_ONE_TYPE)


class _NotSavedError(Exception):
    """Raised for a cell that a table could keep and a saved run couldn't give back.

    Attributes:
        fault: What is wrong with the column.
    """

    def __init__(self, fault: str) -> None:
        super().__init__(fault)
        self.fault = fault


class _NotEqualError(Exception):
    """Raised for a cell that can't be made plain, or that polars or JSON wouldn't give back equal.

    Attributes:
        fault: What would become of the cell.
    """

    def __init__(self, fault: CellFault) -> None:
        super().__init__(fault.reason)
        self.fault = fault


class _NotOfItsTypeError(Exception):
    """Raised for a value, inside a cell someone gives, that isn't of the type the column's type names there.

    Attributes:
        kind: The name of the value's class.
    """

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


def is_nested_too_deep(dtype: Any) -> bool:
    """Whether a column of the polars type ``dtype`` has more lists and structs inside one another than a table keeps."""
    return _nested_too_deep([dtype], _parts_of_dtype)


def _nested_too_deep(
    values: Iterable[Any], parts: Callable[[Any], Iterable[Any] | None], most: int = _MOST_NESTED
) -> bool:
    """Whether one of ``values`` has more than ``most`` lists and objects inside one another.

    It goes one level in at a time, and so never deeper than ``most``, whatever the values hold.

    Args:
        values: Plain cells, or polars types.
        parts: Returns what is directly inside one, or ``None`` for one that is no list and no object.
        most: How many a value may have.
    """
    for _ in range(most):
        inside = (parts(value) for value in values)
        values = [part for held in inside if held is not None for part in held]
        if not values:
            return False
    return most < 0 or any(parts(value) is not None for value in values)


def _parts_of_cell(value: Any) -> Iterable[Any] | None:
    """Returns what is directly inside a plain cell, or ``None`` for one that is no list and no dict."""
    if type(value) is dict:
        return value.values()
    return value if type(value) is list else None


def _parts_of_dtype(dtype: Any) -> Iterable[Any] | None:
    """Returns the polars types directly inside ``dtype``, or ``None`` for one that is no list and no struct."""
    if isinstance(dtype, pl.Struct):
        return [field.dtype for field in dtype.fields]
    return [dtype.inner] if isinstance(dtype, pl.List | pl.Array) else None


def _column_of(name: str, cells: list[Any], cell: CellType, outside: int = 0) -> pl.Series:
    """Makes the column for ``column_of``, which refuses it for whatever is raised here (``_refusing``).

    A column of a type that declares fields is built field by field, each field a column of its own, so no dict is
    made per cell: ``[Money(amount=1.0), None]`` gives the column ``amount`` ``[1.0, None]``, made into the struct
    column ``[{"amount": 1.0}, None]``. ``outside`` is how many such types the cells are inside.
    """
    if cell.fields:
        if outside == _MOST_NESTED:
            raise _NotEqualError(_TYPE_TOO_DEEP)
        parts = [
            _column_of(field, [cell.field_of(one, field) for one in cells], field_type, outside + 1)
            for field, field_type in cell.fields.items()
        ]
        # select keeps the name of a field named "", which a frame made from a list of series doesn't
        column = pl.select(parts).to_struct(name)
        present = pl.Series([one is not None for one in cells], dtype=pl.Boolean)
        return pl.select(pl.when(present).then(column)).to_series().alias(name)
    plain = cells
    if not _are_plain(cells):
        plain = [cell.plain(one) for one in cells]
        if _nested_too_deep(plain, _parts_of_cell, _MOST_NESTED - outside):
            raise _NotEqualError(_TOO_DEEP)
        _check_same_keys(plain)
    column = pl.Series(name, plain, strict=False)
    # polars keeps cells it has no one type for as Python objects, which would all compare equal
    if column.dtype == pl.Object:
        raise _NotEqualError(_NO_ONE_TYPE)
    kept = column.to_list()
    # Python compares two whole lists much faster, and it is the same check unless a bool is among the numbers
    classes = set(map(type, plain)) - {NoneType}
    if not ((classes == {bool} or classes <= _NOT_BOOL) and plain == kept):
        _check_equal(plain, kept)
    dtype = column.dtype if cell.dtype is None else column_dtype(column.dtype, cell.dtype)
    return column if dtype == column.dtype else column.cast(dtype)


#: The classes of a cell that is plain already. A ``datetime`` and a ``time`` aren't, since one may have a time zone.
_PLAIN = frozenset({*CELLS, NoneType}) - {datetime.datetime, datetime.time}


#: Python's own classes polars has a type for, but ``bool``, which Python counts equal to a number.
_NOT_BOOL = frozenset(CELLS) - {bool}


def _are_plain(cells: list[Any]) -> bool:
    """Whether every cell is plain already, as most columns' are, so none needs to be looked into (``_plain``)."""
    classes = set(map(type, cells)) - {NoneType}
    if classes in ({datetime.datetime}, {datetime.time}):
        return all(one is None or one.tzinfo is None for one in cells)
    return classes <= _PLAIN


def _plain(value: Any) -> Any:
    """Returns ``value`` in polars' own kinds: Python's own classes, lists, and dicts with text keys.

    A model, a dataclass, a named tuple or a mapping becomes the dict of its fields, a tuple or an array a list, an
    enum member its value, a subclass of one of Python's own classes that class, and a datetime with a time zone the
    same instant in UTC. Anything else is as it is.

    It is the one step that runs a host's own code.

    Raises:
        _NotSavedError: A datetime is outside the years 1 to 9999 in UTC.
        _NotEqualError: A ``time`` has a time zone, an object has a key that isn't text, or a value isn't equal to itself as one of Python's own classes.
    """
    kind = type(value)
    if kind is dict:
        return {
            key if type(key) is str else _plain_key(key): _plain(part)
            for key, part in value.items()
        }
    if kind is list:
        return [_plain(part) for part in value]
    if kind in _PLAIN:
        return value
    if kind is datetime.datetime:
        try:
            return value if value.utcoffset() is None else value.astimezone(_utc())
        except OverflowError:
            raise _NotSavedError(OUT_OF_YEARS) from None
    if kind is datetime.time:
        if value.tzinfo is None:
            return value
        # Python counts a time in a named zone, which has no offset without a date, equal to one with no zone
        raise _NotEqualError(_ZONE_DROPPED)
    if isinstance(value, Enum):
        return _plain(value.value)
    if isinstance(value, _KEPT_CLASSES):
        return _plain(_as_own_class(value))
    if isinstance(value, RootModel):
        return _plain(without_root(value))
    if (fields := fields_of(value)) is not None:
        return _plain(fields)
    if isinstance(value, list | tuple | range | pl.Series):
        return [_plain(part) for part in value]
    # numpy is no dependency of conductor's, so its values are known by their module
    return _plain_numpy(value) if kind.__module__ == "numpy" else value


def rows_of(value: Any) -> Any:
    """Returns the rows someone gives a table as a list of dicts, and a value that isn't rows as it is.

    JSON has one kind of list and one of object, so the rows may be any iterable but a set, which has no order, and a
    row anything with fields, like a model.
    """
    value = without_root(value)
    not_rows = str | bytes | Mapping | Set | BaseModel | pl.DataFrame
    if isinstance(value, not_rows) or not isinstance(value, Iterable):
        return value
    return [
        row if type(row) is dict or (fields := fields_of(row)) is None else fields for row in value
    ]


def _plain_key(key: Any) -> str:
    """Returns a dict's ``key``, an instance of a subclass of ``str``, as a ``str``.

    Raises:
        _NotEqualError: The key isn't text.
    """
    if isinstance(key, Enum):
        key = key.value
    if not isinstance(key, str):
        raise _NotEqualError(_KEY_NOT_TEXT)
    return str.__str__(key)


#: How a value of a subclass of one of Python's own classes is made one of that class, by no method of the subclass.
#: ``bool`` has no subclass, and a ``datetime`` is a ``date``, so it comes first.
_OWN_CLASS: Mapping[type, Callable[[Any], Any]] = {
    str: str.__str__,
    int: int.__int__,
    float: float.__float__,
    bytes: lambda value: bytes.__getitem__(value, slice(None)),
    Decimal: Decimal,
    datetime.datetime: lambda value: datetime.datetime(
        *datetime.datetime.__reduce_ex__(value, 4)[1]
    ),
    datetime.date: lambda value: datetime.date(*datetime.date.__reduce_ex__(value, 4)[1]),
    datetime.time: lambda value: datetime.time(*datetime.time.__reduce_ex__(value, 4)[1]),
    datetime.timedelta: lambda value: datetime.timedelta(*datetime.timedelta.__reduce__(value)[1]),
}


def _as_own_class(value: Any) -> Any:
    """Returns ``value``, of a subclass of one of Python's own classes, as a value of that class.

    Raises:
        _NotEqualError: The value says it isn't equal to it, as a pandas ``Timestamp`` with nanoseconds does.
    """
    own = next(make for kind, make in _OWN_CLASS.items() if isinstance(value, kind))(value)
    # asked with ``==``, which such a class defines, and not with ``!=``. A nan equals nothing, itself included
    if own == own and not (own == value):
        raise _NotEqualError(_NOT_ITS_OWN_CLASS)
    return own


@functools.cache
def _utc() -> datetime.tzinfo:
    """The UTC polars gives a datetime in. Two datetimes of one ``tzinfo`` object are compared at once, and of two they
    are each converted first, though both are UTC."""
    return ZoneInfo("UTC")


def _plain_numpy(value: Any) -> Any:
    """Returns numpy's ``value``, an array as a list and a number or a time as Python's own, ``None`` for a ``NaT``.

    Raises:
        _NotSavedError: A time is outside what Python holds.
        _NotEqualError: A duration is.
    """
    if type(value).__name__ == "ndarray":
        return [_plain(part) for part in value]
    plain = value.item()
    if value.dtype.kind in "mM" and isinstance(plain, int):
        # numpy gives a count for a time in a finer unit than Python's microseconds, and for one Python can't hold
        if not str(value.dtype).endswith(("[ns]", "[ps]", "[fs]", "[as]")):
            raise (
                _NotSavedError(OUT_OF_YEARS)
                if value.dtype.kind == "M"
                else _NotEqualError(_TOO_LONG)
            )
        whole = value.astype(f"{value.dtype.kind}8[us]")
        return whole.item() if whole == value else value
    return plain


def _check_same_keys(cells: list[Any]) -> None:
    """Checks that the objects at one place in the plain ``cells`` all have the same keys, at any depth.

    A place is a cell itself, an item of the lists there, or the value of one key. Polars gives every object at a place
    each key any of them has, so objects of different keys wouldn't come back equal. They are refused before polars has
    them: 4,000 objects with a key each are 16 million cells to polars.

    Raises:
        _NotEqualError: Two objects at one place have different keys.
    """
    classes = set(map(type, cells))
    if dict in classes:
        objects = [one for one in cells if type(one) is dict]
        keys = objects[0].keys()
        if any(one.keys() != keys for one in objects):
            raise _NotEqualError(
                CellFault("cell_keys_differ", "two objects in it have different keys")
            )
        for key in keys:
            _check_same_keys([one[key] for one in objects])
    if list in classes:
        _check_same_keys([part for one in cells if type(one) is list for part in one])


def _check_equal(given: Any, kept: Any) -> None:
    """Checks that ``kept``, what polars gave back, is ``given``, a plain value, at any depth.

    It is the rule of what a table's cell may become. A number may change its class where Python says that the two are
    equal, so ``1`` may become ``1.0``. But a ``bool`` is no number, though ``True == 1`` in Python. A ``nan`` is a
    ``nan``, though it equals nothing. A dict keeps its keys, since the dicts beside it have the same
    (``_check_same_keys``).

    Raises:
        _NotEqualError: It isn't, naming the class of the value and what it became, and no value.
        _NotSavedError: It is a whole number too big for an ``Int64``.
    """
    if type(given) is dict and type(kept) is dict:
        for key, part in given.items():
            _check_equal(part, kept[key])
    elif type(given) is list and type(kept) is list:
        for part, kept_part in zip(given, kept, strict=True):
            _check_equal(part, kept_part)
    elif (type(given) is bool) is not (type(kept) is bool) or not (
        given == kept or (given != given and kept != kept)
    ):
        if kept is None and isinstance(given, int) and not -(2**63) <= given < 2**63:
            raise _NotSavedError(TOO_BIG_FOR_INT64)
        blank = kept is None
        raise _NotEqualError(
            CellFault(
                "cell_changed",
                "a value of type {given} in it would become a blank, and not stay equal"
                if blank
                else "a value of type {given} in it would become a value of type {became}, and not stay equal",
                {
                    "given": type(given).__name__,
                    "became": "None" if blank else type(kept).__name__,
                },
            )
        )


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
