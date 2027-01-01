"""How a ``Table[R]`` value is checked and converted, as a pydantic schema.

A table can be given in three forms: a ``polars.DataFrame``, a list of rows (one dict per row), or the JSON
conductor writes for a table (``write.py``). Whatever the form, the schema gives back a frame with exactly the
columns ``R`` names, each of the right type.

There is one more step. A run saves its values as JSON and reads them back later, and some polars types don't
come back the same. An ``Int32`` column comes back as ``Int64``, and a ``Categorical`` as ``String``. So the
schema converts each column to the type it will come back as (``as_saved``). A column that can't be converted
without changing a cell is refused instead. That way a table looks the same before and after a run is saved. A
list or struct is saved as plain JSON, and a column its row type declares is read back by its type, so a date
inside it comes back as a date.

Polars has no type for a host's model, dataclass or enum. A frame keeps such a cell as a struct of its fields or as
its value. A frame's cell is checked by the row type from that, and kept as polars holds what the check gave. A
Series of the rows keeps the cells the check read (``table_and_cells_schema``), so a node that gets a row gets the
model, wherever the row came from.
"""

from __future__ import annotations

import datetime
import functools
from collections.abc import Callable, Iterable, Mapping
from decimal import Decimal
from typing import Any, NotRequired, TypedDict, TypeVar, get_args, get_origin

import polars as pl
from polars.exceptions import InvalidOperationError, PolarsError
from pydantic import (
    GetCoreSchemaHandler,
    GetJsonSchemaHandler,
    ValidationError,
    ValidatorFunctionWrapHandler,
    with_config,
)
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import (
    CoreSchema,
    PydanticCustomError,
    PydanticSerializationError,
    SchemaValidator,
    core_schema,
)
from pydantic_core.core_schema import TypedDictField

from conductor._internal.base import (
    READ_BY_NAME,
    json_text,
    json_typed_dict_schema,
    looked_up,
    schema_as_read,
    under_definitions,
    with_definitions,
)
from conductor._internal.problem import (
    ConstantMessage,
    NodeDeclarationError,
    cell_not_kept,
    cell_type_not_kept,
    conductor_error,
    declaration_problems,
    in_conductors_words,
    raised_again,
    shape_error,
    value_free_errors,
)
from conductor._internal.types import (
    FRAMES_INSIDE,
    GIVEN,
    SIZED,
    TABLE_ROW,
    Type,
    field_hints,
    is_typed_dict,
    json_by_its_class,
    not_finite,
    type_fields,
)

from .cells import (
    OUT_OF_YEARS,
    TOO_BIG_FOR_INT64,
    cell_type,
    cells_given,
    column_dtype,
    column_of,
    object_column,
    refuse_nested_too_deep,
    rows_of,
)
from .write import CELLS, JSON_WORD, WORDS, WRITTEN_CELLS, WRITTEN_TABLE, word_of, written_table


def column_missing(column: str) -> PydanticCustomError:
    """The error for a table that lacks a column its row type declares.

    A frame without the column raises it here. Rows without the field get pydantic's ``missing`` error, and
    ``TableType`` turns that into this one, so a host sees one type for both.
    """
    return conductor_error(
        "column_missing",
        "the column '{column}' is missing, and the row type needs it",
        {"column": column},
    )


def _frame_of(columns: Iterable[pl.Series]) -> pl.DataFrame:
    """Makes a frame from its columns, whose cells polars already holds, each under its own name.

    The columns are selected, since ``pl.DataFrame`` given a list of them renames one named ``""`` to ``column_0``. An
    index column of a CSV has no name, so its name is ``""``.

    Raises:
        PydanticCustomError: ``not_a_table`` if polars can't make a frame of the columns. That happens for a name
            used twice, or columns of different lengths.
    """
    try:
        return pl.select(list(columns))
    except PolarsError:
        raise conductor_error(
            "not_a_table",
            ConstantMessage.COLUMNS_MAKE_NO_TABLE,
        ) from None


def _frame_written(
    table: Mapping[str, list[dict[str, Any]]], *, declared: bool, from_text: bool
) -> pl.DataFrame:
    """Makes a frame from a table's JSON, once pydantic has checked its cells.

    Each column is made as a column of rows is (``column_of``), of cells of the type its ``type`` word names. The
    word ``json`` says nothing of its cells. Where a row type reads the columns (``declared``), such cells are held
    as Python objects, for the row type to read. In a bare table they get the type polars picks.

    Args:
        table: The table's JSON.
        declared: Whether a row type reads the columns.
        from_text: Whether the table came as JSON text, so its ``json`` cells are plain already.
    """
    return _frame_of(
        object_column(column["name"], column["values"], plain=from_text)
        if declared and column["type"] == JSON_WORD
        else column_of(column["name"], column["values"], cell_type(WORDS[column["type"]]))
        for column in table["columns"]
    )


def _found_in_json(dtype: Any) -> Any:
    """Returns the polars type a column of ``dtype`` comes back as after it is written as plain JSON.

    This is for a list or struct column, which is written with the word ``json``. Polars picks the type again
    from the JSON. A whole number comes back as ``Int64`` and a float as ``Float64``. A date, a time or a decimal
    comes back as a ``String``, since that is what its JSON is. A list and a struct come back as a ``List`` and a
    ``Struct`` of what is inside them. Cells with no JSON form, like Python objects, give ``None``.
    """
    if isinstance(dtype, pl.List | pl.Array):
        inner = _found_in_json(dtype.inner)
        return None if inner is None else pl.List(inner)
    if isinstance(dtype, pl.Struct):
        fields = {field.name: _found_in_json(field.dtype) for field in dtype.fields}
        return None if None in fields.values() else pl.Struct(fields)
    if dtype == pl.Object:
        return None
    kind = dtype.to_python()
    if kind is int:
        return pl.Int64
    if kind is float:
        return pl.Float64
    if kind is bool:
        return pl.Boolean
    if dtype == pl.Null:
        return pl.Null
    return pl.String


@functools.lru_cache(maxsize=1024)  # a server meets many kinds of Enum and Struct
def _saved_dtype(dtype: Any, typed: bool) -> Any:
    """Returns the polars type a column of ``dtype`` comes back as from a saved run.

    A column is written with the Python class of its cells (``CELLS``), and read back as that class's polars type.
    So an ``Int32`` comes back as ``Int64``, and a ``Categorical`` as ``String``. A ``Datetime`` comes back in
    microseconds, and in UTC if it had a time zone. A ``Decimal`` comes back with a precision of 38 and its own
    scale.

    A list or a struct is written as plain JSON. A column a row type declares (``typed``) is read back by its type,
    so each value inside it comes back as its own class's polars type, as it would in a column of its own: a
    ``List(Date)`` comes back as a ``List(Date)``. Any other list or struct comes back as polars reads the JSON
    (``_found_in_json``), so the same column would come back as a ``List(String)``.

    Returns ``None`` when the column has no JSON form at all.
    """
    if typed and isinstance(dtype, pl.List | pl.Array):
        inner = _saved_dtype(dtype.inner, typed)
        return None if inner is None else pl.List(inner)
    if typed and isinstance(dtype, pl.Struct):
        fields = {field.name: _saved_dtype(field.dtype, typed) for field in dtype.fields}
        return None if None in fields.values() else pl.Struct(fields)
    kind = dtype.to_python()
    if kind not in CELLS:
        return _found_in_json(dtype)
    if kind is datetime.datetime:
        return pl.Datetime("us", "UTC" if dtype.time_zone else None)
    if kind is datetime.timedelta:
        return pl.Duration("us")
    if kind is Decimal:
        return pl.Decimal(38, dtype.scale)
    return CELLS[kind][0]


def _converts_exactly(dtype: Any, saved: Any) -> bool:
    """Says whether a column of ``dtype`` can be converted to ``saved``, the type it comes back as, with no cell
    changed.

    These convert exactly:

    - a narrower whole number (``Int32``, ``UInt32``) to ``Int64``. A ``UInt64`` too, as long as every cell fits,
      which the cast in ``as_saved`` checks.
    - ``Float32`` to ``Float64``, and ``Categorical`` or ``Enum`` to ``String``.
    - a ``Datetime`` or ``Duration`` in another unit than microseconds. Its cells are checked too (``_kept_as``).
    - a ``Decimal`` of a smaller precision, and a fixed-size ``Array`` to a list.
    - a list or struct whose cells all convert exactly.

    - a ``Datetime`` in any time zone to UTC, since it is the same instant.

    A date, time or decimal inside a list no row type declares would change, since it comes back as text.
    """
    if isinstance(dtype, pl.List | pl.Array):
        return isinstance(saved, pl.List) and _converts_exactly(dtype.inner, saved.inner)
    if isinstance(dtype, pl.Struct):
        return (
            isinstance(saved, pl.Struct)
            and [field.name for field in dtype.fields] == [field.name for field in saved.fields]
            and all(
                _converts_exactly(field.dtype, kept.dtype)
                for field, kept in zip(dtype.fields, saved.fields, strict=True)
            )
        )
    if dtype == saved:
        return True
    if isinstance(dtype, pl.Datetime):
        return isinstance(saved, pl.Datetime) and (dtype.time_zone is None) == (
            saved.time_zone is None
        )
    if isinstance(dtype, pl.Duration | pl.Decimal):
        return isinstance(saved, type(dtype))
    if dtype.is_integer():
        return saved == pl.Int64
    if isinstance(dtype, pl.Categorical | pl.Enum):
        return saved == pl.String
    return dtype == pl.Float32 and saved == pl.Float64


#: The largest number of milliseconds that still fits in an ``Int64`` once it is counted in microseconds.
_MILLISECONDS_IN_RANGE = (2**63 - 1) // 1000


def _finer_than_a_microsecond(column: pl.Series) -> str | None:
    """Checks that every time, and every ``Datetime`` or ``Duration`` in nanoseconds, in the column or inside its
    lists and structs, is a whole number of microseconds.

    A saved run counts in microseconds, as Python's ``time``, ``datetime`` and ``timedelta`` do, so anything finer
    would be lost.

    Returns:
        What is wrong with the column, or ``None`` if nothing is.
    """
    if any((times.cast(pl.Int64) % 1000 != 0).any() for times in _inside(column, _in_nanoseconds)):
        return "has a time finer than a microsecond, which a saved run does not keep"
    return None


def _out_of_microseconds(column: pl.Series) -> str | None:
    """Checks that every ``Datetime`` or ``Duration`` in milliseconds, in the column or inside its lists and
    structs, still fits when it is counted in microseconds.

    A date very far from 1970, or a very long duration, would overflow an ``Int64`` once it is multiplied by 1,000.

    Returns:
        What is wrong with the column, or ``None`` if nothing is.
    """
    for times in _inside(column, _in_milliseconds):
        counts = times.cast(pl.Int64)
        if ((counts > _MILLISECONDS_IN_RANGE) | (counts < -_MILLISECONDS_IN_RANGE)).any():
            return "has a time too far out to be held in microseconds, which a saved run keeps"
    return None


#: The first and the last count in the years 1 to 9999, by what a column counts since 1970: days (``None``, a
#: ``Date``), or a ``Datetime``'s unit. A count of nanoseconds is always inside them.
_YEARS_IN_RANGE = {
    None: (-719_162, 2_932_896),
    "ms": (-62_135_596_800_000, 253_402_300_799_999),
    "us": (-62_135_596_800_000_000, 253_402_300_799_999_999),
    "ns": (-(2**63), 2**63 - 1),
}


def _out_of_years(column: pl.Series) -> str | None:
    """Checks that every ``Date`` and ``Datetime``, in the column or inside its lists and structs, is in the years 1
    to 9999.

    Python's ``date`` and ``datetime`` hold no other year, so a cell outside them can't be written as JSON or given
    to a node. A time with a time zone is counted in UTC, so ``0001-01-01T00:00:00+23:00`` is in the year 0.

    Returns:
        What is wrong with the column, or ``None`` if nothing is.
    """
    for dates in _inside(column, _is_dated):
        # polars gives a cell by the clock of its zone, whose year can differ from the one in UTC
        zoned = getattr(dates.dtype, "time_zone", None) not in (None, "UTC")
        if _any_out_of_years(dates) or (
            zoned and _any_out_of_years(dates.dt.replace_time_zone(None))
        ):
            return OUT_OF_YEARS
    return None


def _any_out_of_years(dates: pl.Series) -> bool:
    """Says whether a cell of ``dates``, a ``Date`` or ``Datetime`` column, isn't in the years 1 to 9999."""
    first, last = _YEARS_IN_RANGE[getattr(dates.dtype, "time_unit", None)]
    counts = dates.cast(pl.Int64)
    return bool(((counts < first) | (counts > last)).any())


def _is_dated(dtype: Any) -> bool:
    """Says whether a column of ``dtype`` holds dates, or dates with a time."""
    return isinstance(dtype, pl.Date | pl.Datetime)


def _in_nanoseconds(dtype: Any) -> bool:
    """Says whether a column of ``dtype`` counts in nanoseconds: a time, or a ``Datetime`` or ``Duration`` in ns."""
    return bool(dtype == pl.Time) or getattr(dtype, "time_unit", None) == "ns"


def _in_milliseconds(dtype: Any) -> bool:
    """Says whether a column of ``dtype`` is a ``Datetime`` or ``Duration`` in milliseconds."""
    return getattr(dtype, "time_unit", None) == "ms"


def _has_zone(dtype: Any) -> bool:
    """Says whether a column of ``dtype`` is a ``Datetime`` in a time zone other than UTC."""
    return getattr(dtype, "time_zone", None) not in (None, "UTC")


def _is_float(dtype: Any) -> bool:
    """Says whether a column of ``dtype`` holds floats."""
    return bool(dtype.is_float())


def _inside(column: pl.Series, kind: Callable[[Any], bool]) -> list[pl.Series]:
    """Returns the cells of the column, and those inside its lists and structs, of a polars type ``kind`` takes.

    There is one series for each place such a cell can be. A struct with two float fields gives two series for
    ``_is_float``.
    """
    dtype = column.dtype
    if isinstance(dtype, pl.List):
        return _inside(column.explode(), kind)
    if isinstance(dtype, pl.Array):
        return _inside(column.arr.explode(), kind)
    if isinstance(dtype, pl.Struct):
        return [
            cells
            for field in dtype.fields
            for cells in _inside(column.struct.field(field.name), kind)
        ]
    return [column] if kind(dtype) else []


def _has_inside(dtype: Any, kind: Callable[[Any], bool]) -> bool:
    """Says whether a column of ``dtype`` has cells of a polars type ``kind`` takes, itself or inside its lists and
    structs."""
    if isinstance(dtype, pl.List | pl.Array):
        return _has_inside(dtype.inner, kind)
    if isinstance(dtype, pl.Struct):
        return any(_has_inside(field.dtype, kind) for field in dtype.fields)
    return kind(dtype)


def _not_finite_inside(column: pl.Series) -> str | None:
    """Checks that no float inside a list or struct is ``nan`` or ``inf``.

    A list or struct is written as plain JSON, which has no number for ``nan`` or ``inf``. Such a float would be
    written as text and come back as text, not as a float.

    Returns:
        What is wrong with the column, or ``None`` if nothing is.
    """
    if any((floats.is_nan() | floats.is_infinite()).any() for floats in _inside(column, _is_float)):
        return "has a float that isn't finite (nan or inf) inside a list or struct, and a saved run can't keep it"
    return None


#: The checks of a column whose cells are given to Python, whose ``time``, ``datetime`` and ``timedelta`` hold less
#: than polars' own types.
_TIMES_PYTHON_HOLDS = (_finer_than_a_microsecond, _out_of_microseconds, _out_of_years)


def _refuse_faults(column: pl.Series, checks: Iterable[Callable[[pl.Series], str | None]]) -> None:
    """Refuses the column if one of ``checks`` finds something wrong with it.

    Raises:
        PydanticCustomError: ``column_not_saved``, naming the column and the first fault found.
    """
    for check in checks:
        if (fault := check(column)) is not None:
            raise conductor_error(
                "column_not_saved", "column '{column}' " + fault, {"column": column.name}
            )


def _casts(column: pl.Series, dtype: Any) -> bool:
    """Says whether ``column`` can be cast to ``dtype`` with every cell in range."""
    try:
        column.cast(dtype, strict=True)
    except InvalidOperationError:
        return False
    return True


@functools.lru_cache(maxsize=1024)  # a server meets many kinds of Enum and Struct
def _kept_as(dtype: Any, typed: bool) -> tuple[Any, tuple[Callable[[pl.Series], str | None], ...]]:
    """Returns the type a column of ``dtype`` is converted to, and the checks its cells must pass.

    The type is ``dtype`` itself when the column comes back from a saved run unchanged. It is the type the column
    comes back as when converting changes no cell, so an ``Int32`` column becomes ``Int64``. It is ``None`` when the
    column would come back changed, or can't be written as JSON at all. ``typed`` says whether a row type declares
    the column, so a saved table reads it back by its type (``_saved_dtype``).

    Some columns depend on their cells too, such as a ``Datetime`` in nanoseconds, in the column or inside a list.
    Those get checks: each takes the column and returns what is wrong with it, or ``None``.
    """
    saved = _saved_dtype(dtype, typed)
    if saved is None or not _converts_exactly(dtype, saved):
        return None, ()
    checks: list[Callable[[pl.Series], str | None]] = []
    if _has_inside(dtype, _in_nanoseconds):
        checks.append(_finer_than_a_microsecond)
    if _has_inside(dtype, _in_milliseconds):
        checks.append(_out_of_microseconds)
    if _has_inside(dtype, _is_dated):
        checks.append(_out_of_years)
    if dtype.to_python() not in CELLS and _has_inside(dtype, _is_float):
        checks.append(_not_finite_inside)
    return saved, tuple(checks)


def as_saved(frame: pl.DataFrame, typed: frozenset[str] = frozenset()) -> pl.DataFrame:
    """Converts each column of ``frame`` to the type it will come back as from a saved run.

    After this, every cell comes back from ``run.to_json()`` and ``Run.from_json`` exactly as it is. A column is
    converted when that changes no cell, and refused otherwise. Mostly the column's type decides, but for a few
    types the cells are checked too.

    Some examples:

    - an ``Int32`` or ``UInt32`` column becomes ``Int64``, and a ``Categorical`` becomes ``String``.
    - a ``UInt64`` column becomes ``Int64`` if every cell fits.
    - a ``Datetime`` in nanoseconds becomes microseconds if every cell is a whole microsecond.
    - a ``Datetime`` in ``"Europe/Copenhagen"`` becomes UTC, the same instants.
    - a ``nan`` inside a list is refused.
    - a ``Datetime`` or ``Date`` in the year 0 or 10000 is refused, since Python has no such date.
    - a date inside a list is kept in a column ``typed`` names, which a saved table reads back by its row type, and
      refused in any other, since it would come back as text.

    A column with no values, empty or all null, may still come back with another type. There is no cell to tell
    what it was.

    Args:
        frame: The table.
        typed: The columns a row type declares, each of a type that says its polars type (``CellType.dtype``).

    Raises:
        PydanticCustomError: ``column_not_saved`` if a column would come back changed.
    """
    casts: dict[Any, Any] = {}
    for name, dtype in frame.schema.items():
        kept, checks = _kept_as(dtype, name in typed)
        if kept is None:
            saved = _saved_dtype(dtype, name in typed)
            if saved is None:
                raise conductor_error(
                    "column_not_saved",
                    "column '{column}' is {type}, which can't be written as JSON",
                    {"column": name, "type": str(dtype)},
                )
            raise conductor_error(
                "column_not_saved",
                "column '{column}' is {type}, and a saved run would read it back as {saved}",
                {"column": name, "type": str(dtype), "saved": str(saved)},
            )
        _refuse_faults(frame[name], checks)
        if kept != dtype:
            casts[name] = kept
    if not casts:
        return frame
    try:
        return frame.cast(casts, strict=True)
    # a UInt64 cell too big for an Int64, in the column itself or inside a list or struct
    except InvalidOperationError:
        failed = next(name for name, kept in casts.items() if not _casts(frame[name], kept))
        raise conductor_error(
            "column_not_saved",
            "column '{column}' is {type}, and " + TOO_BIG_FOR_INT64,
            {"column": failed, "type": str(frame.schema[failed])},
        ) from None


def _table_form(value: Any) -> str | None:
    """Says which of a table's three forms ``value`` is in: a frame, a list of rows, or conductor's JSON. The key that
    stands for a frame inside a value read from its JSON is a frame (``FramesInside``)."""
    if isinstance(value, pl.DataFrame):
        return "frame"
    if (frames := FRAMES_INSIDE.get()) is not None and frames.is_key(value):
        return "frame"
    if isinstance(value, Mapping) and "columns" in value:
        return "written"  # a dict without it, such as one row, is no table
    if isinstance(value, list):
        return "rows"
    return None


def _rows_given(value: Any) -> Any:
    """Returns the rows a caller or a person gives (``GIVEN``) as a list of dicts (``rows_of``), and any other value,
    a node's return included, as it is."""
    return rows_of(value) if GIVEN.get() else value


def is_bare_table_row(hint: Any) -> bool:
    """Whether ``hint`` is the type of one row of a bare ``Table``: ``Any``, ``dict`` or ``dict[str, Any]``.

    A frame fills each of these without a check: a row is a dict with a text key per column and a cell of any type.
    A dict with one type of value, such as ``dict[str, int]``, isn't one, since a bare table checks no cell.
    """
    return hint is Any or hint is dict or hint == dict[str, Any]


def check_table_row(row: Any) -> None:
    """Refuses ``row``, the row type ``R`` of a ``Table[R]`` a node declares, if it names no columns.

    A ``TypedDict`` names a table's columns, a generic one's too, and ``Any``, ``dict`` and ``dict[str, Any]`` are a
    bare table's row (``is_bare_table_row``). Any other row type, such as a dataclass or ``int``, names none, so the
    table would keep every column it was given and check none of them. A type variable is filled in by a graph, so
    it is let through. A graph that fills in ``T`` in ``Table[T] | list[T]`` with ``str`` is no declaration, so its
    ``Table[str]`` is read as a bare table.

    A column of a type a table doesn't keep as it is is refused too (``CellType.refusal``).

    Raises:
        NodeDeclarationError: ``table_row_not_a_typed_dict``, or ``table_cell_not_kept``.
    """
    if isinstance(row, TypeVar) or is_bare_table_row(row):
        return
    if is_typed_dict(row):
        for name, hint in type_fields(row).items():
            if (refusal := cell_type(hint).refusal) is not None:
                cell, fault = refusal
                error = shape_error(cell_type_not_kept(name, cell, fault))
                raise NodeDeclarationError(
                    declaration_problems.table_cell_not_kept(
                        row=(get_origin(row) or row).__qualname__,
                        column=name,
                        cell=cell,
                        reason=error["msg"],
                        errors=[error],
                    )
                )
        return
    raise NodeDeclarationError(
        declaration_problems.table_row_not_a_typed_dict(
            row=row.__qualname__ if isinstance(row, type) else str(row)
        )
    )


def _cells_as_json(cells: Mapping[str, list[Any]], kinds: Mapping[str, str]) -> str:
    """Writes columns, each the list of its cells by name, as the JSON text their types read.

    Args:
        cells: The columns' cells, plain.
        kinds: What a refusal calls each column's type.

    Raises:
        PydanticCustomError: ``column_not_saved`` for a column with a cell that has no JSON form, such as a text with a
            lone surrogate.
    """
    try:
        return json_text(cells, fallback=json_by_its_class)
    except PydanticSerializationError:
        failed = next(name for name in cells if not _has_json_form(cells[name]))
        raise conductor_error(
            "column_not_saved",
            "column '{column}' is {type}, which can't be written as JSON",
            {"column": failed, "type": kinds[failed]},
        ) from None


def _columns_as_cells(frame: pl.DataFrame, names: list[str]) -> dict[str, list[Any]]:
    """Returns the columns ``names`` of ``frame`` as each column's cells, as polars gives them in Python.

    Python's ``time``, ``datetime`` and ``timedelta`` stop at microseconds, so a column with a time finer than that,
    or a millisecond time too far out, is refused rather than cut or overflowed.

    Raises:
        PydanticCustomError: ``column_not_saved`` for a column with a time finer than a microsecond or too far out
            to count in microseconds.
    """
    for name in names:
        _refuse_faults(frame[name], _TIMES_PYTHON_HOLDS)
    return {name: frame[name].to_list() for name in names}


def _read(
    check: Callable[[], dict[str, list[Any]]],
    dtypes: Mapping[str, tuple[Any, Any]] | None = None,
) -> dict[str, list[Any]]:
    """Reads columns by calling ``check``, the table's check of them, each fault at its place in the columns.

    Args:
        check: Checks the columns, and returns the cells it read.
        dtypes: For columns read as their rows (``_read_as_rows``), each one's polars type and the polars type its
            declared type is kept as, which a fault in it names, in its message and its ``ctx`` (``column_type``,
            ``kept_type``): ``(the column is String, where a Date column is taken as it is)``.
    """
    try:
        return check()
    except ValidationError as error:
        faults = []
        for fault in error.errors():
            loc = fault["loc"]
            if dtypes is None or not loc or (column := str(loc[0])) not in dtypes:
                faults.append(raised_again(fault, loc))
                continue
            dtype, kept = dtypes[column]
            # freed of the value before it is put in conductor's words: a host's own check may quote it
            [freed] = value_free_errors([fault])
            said = freed["msg"].replace("{", "{{").replace("}", "}}")
            named = in_conductors_words(
                fault["type"],
                said
                + " (the column is {column_type}, where a {kept_type} column is taken as it is)",
                {**freed.get("ctx", {}), "column_type": str(dtype), "kept_type": str(kept)},
            )
            faults.append({"type": named, "loc": loc, "input": fault["input"]})
        raise ValidationError.from_exception_data(error.title, faults) from None


def _at_its_column(
    table: Mapping[str, list[dict[str, Any]]],
    read: Callable[[], tuple[pl.DataFrame, dict[str, list[Any]]]],
) -> tuple[pl.DataFrame, dict[str, list[Any]]]:
    """Reads a table's JSON by calling ``read``, each fault at its path in the JSON (``TableType._walked``).

    ``read`` checks a frame, so it knows a column by its name. In the JSON a column has a place in the list.

    Args:
        table: The table's JSON.
        read: Makes the frame of it, and returns what the row type read from it.

    Raises:
        ValidationError: What ``read`` refused: a cell at ``("cells", index, name, row)``, and a whole column at
            ``("columns", index)``, or at ``("columns",)`` when the JSON lacks it.
    """
    index_of = {column["name"]: index for index, column in enumerate(table["columns"])}
    try:
        return read()
    except ValidationError as error:
        title = error.title
        faults = [
            raised_again(fault, ("cells", index_of[str(name)], name, *in_column))
            for fault in error.errors()
            for name, *in_column in [fault["loc"]]
        ]
    except PydanticCustomError as error:
        if (named := (error.context or {}).get("column")) is None:
            raise
        place = ("columns", index_of[named]) if named in index_of else ("columns",)
        title, faults = "Table", [{"type": error, "loc": place, "input": table}]
    raise ValidationError.from_exception_data(title, faults)


def _by_row(error: ValidationError, columns: list[str]) -> ValidationError:
    """Returns ``error``, raised for a table read column by column, with each fault at its row and then its column, in
    the order of the rows, as rows read one by one are refused."""
    faults = [
        raised_again(fault, (row, column, *rest))
        for fault in error.errors()
        for column, row, *rest in [fault["loc"]]
    ]
    faults.sort(key=lambda fault: (fault["loc"][0], columns.index(str(fault["loc"][1]))))
    return ValidationError.from_exception_data(error.title, faults)


def _read_as_rows(dtype: Any, kept: Any) -> bool:
    """Says whether a frame's column of ``dtype`` is read as its rows would be, strictly from the values polars
    gives, rather than from its JSON as a saved table's is.

    A column is read from its JSON when it is of ``kept``, the polars type its declared type is kept as, or converts
    to it with no cell changed (``_converts_exactly``): an ``Int32`` column of an ``int``, a ``String`` column of an
    enum of texts, a ``Date`` column of a ``date``. So is a column of Python objects (``Object``), read by each
    object's own class, and any column of a type whose cells decide its polars type (``kept`` is ``None``). Any
    other column is read as its rows: a ``String`` or ``Datetime`` column of a ``date`` is refused, as a row's text
    or ``datetime`` is.
    """
    return kept is not None and dtype != pl.Object and not _converts_exactly(dtype, kept)


def _has_json_form(cells: list[Any]) -> bool:
    """Whether the cells of one column can be written as JSON, each object by its own class's schema."""
    try:
        json_text(cells, fallback=json_by_its_class)
    except PydanticSerializationError:
        return False
    return True


#: The key of a table's schema metadata that keeps the function writing the table's JSON schema
#: (``table_json_schema``).
_JSON_SCHEMA = "conductor_table_json_schema"


def table_and_cells_schema(source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
    """Returns the schema that checks a table as ``Table[R]`` does, and gives the frame and the cells it read.

    It gives ``(frame, cells)``. ``frame`` is what a ``Table[R]`` keeps. ``cells`` is each column the check read,
    by name, as values of its field's type, such as ``{"money": [Money(amount=1.0)]}``; a column polars already gives
    values of its type for, like a ``str`` column, isn't there. A Series of rows keeps both, so a node gets the cells
    the check read, and no cell is read twice.
    """
    return _table_schemas(source, handler)[0]


def row_of(table: Any) -> Any:
    """Returns the row type of the hint ``Table[R]``: ``R``, or ``Any`` for a bare ``Table``."""
    return (get_args(table) or (Any,))[0]


def table_schema(
    source: Any, handler: GetCoreSchemaHandler, *, rows_checked: bool = False
) -> CoreSchema:
    """Returns the pydantic schema of ``Table[R]``.

    The schema accepts a table in any of its three forms: a frame, a list of rows like ``[{"name": "Ann"}]``,
    or conductor's JSON, ``{"columns": [...]}``. It always gives back a frame with exactly the columns ``R`` names,
    converted by ``as_saved``. It writes a table as conductor's JSON.

    Args:
        source: The hint, such as ``Table[Invoice]``.
        handler: Pydantic's handler, which builds the schema of each column's type.
        rows_checked: Whether a table given in Python is already a table of ``R``'s values, as a run knows for one
            made of rows from outputs that declare ``R`` (``RowsChecked``). A list of rows is then made into a frame
            without its cells being checked again, and a frame with exactly the polars types ``R``'s own frame has
            is kept as it is. The table's own checks still hold: its limits, such as ``Param(min_length=1)``, and
            ``as_saved``.

    Raises:
        NodeDeclarationError: ``row_field_optional`` if the row type lets a row leave a column out.
    """
    with_cells, json_schema = _table_schemas(source, handler, rows_checked=rows_checked)
    kept = core_schema.no_info_after_validator_function(lambda read: read[0], with_cells)
    # The same schema for JSON and for Python. It is deliberately not a function schema at the top: that way, a
    # limit pydantic has no rule for on a table, like ``Param(ge=1)``, is reported when the node is declared. It says
    # its values are sized (SIZED), so a length limit, like ``Param(min_length=1)``, counts the table's rows. It keeps
    # its row (TABLE_ROW), which ``Type.takes_any`` reads a table by.
    return core_schema.json_or_python_schema(
        json_schema=kept,
        python_schema=kept,
        serialization=core_schema.plain_serializer_function_ser_schema(
            written_table, when_used="json"
        ),
        metadata={_JSON_SCHEMA: json_schema, SIZED: True, TABLE_ROW: row_of(source)},
    )


def table_json_schema(schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
    """Returns the JSON schema of a table, written by the function its schema keeps (``table_schema``).

    Pydantic calls a class's ``__get_pydantic_json_schema__`` with the schema the class built, so ``Table`` hands
    that schema here.
    """
    write: Callable[[CoreSchema, GetJsonSchemaHandler], JsonSchemaValue] = schema["metadata"][
        _JSON_SCHEMA
    ]
    return write(schema, handler)


def _object_of(**properties: JsonSchemaValue) -> JsonSchemaValue:
    """Returns the JSON schema of an object that has each of ``properties`` and no other."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _written_column(
    name: JsonSchemaValue, word: JsonSchemaValue, cell: JsonSchemaValue
) -> JsonSchemaValue:
    """Returns the JSON schema of one column as a table is written (``WRITTEN_TABLE``).

    Args:
        name: What the schema says of the column's name, beside that it is text.
        word: What the schema says of the word for the column's type, beside that it is text.
        cell: The JSON schema of one cell.
    """
    return _object_of(
        name={"type": "string", **name},
        type={"type": "string", **word},
        values={"type": "array", "items": cell},
    )


def _table_schemas(
    source: Any, handler: GetCoreSchemaHandler, *, rows_checked: bool = False
) -> tuple[CoreSchema, Callable[[CoreSchema, GetJsonSchemaHandler], JsonSchemaValue]]:
    """Returns the schema that checks a ``Table[R]`` and gives the frame and the cells it read, and the function
    that writes its JSON schema.

    Each cell is checked by the row's own schema of its field, built once here under the config the table sits in.
    So rows and a frame are checked alike, and a cell of a class that takes the config it sits in, like a plain
    dataclass, is built under the row's config, as one item of a Series of the rows is.
    """
    row = row_of(source)
    origin = get_origin(row) or row
    # only a TypedDict names a table's columns
    declared = is_typed_dict(row)
    hints = field_hints(row) if declared else {}
    # a column some rows could leave out: a NotRequired field, or any field of a total=False row
    left_out = [name for name, hint in hints.items() if get_origin(hint) is NotRequired]
    if left_out:
        raise NodeDeclarationError(
            declaration_problems.row_field_optional(row=origin.__qualname__, field=left_out[0])
        )
    columns = {name: Type(hint) for name, hint in hints.items()}
    fields = handler.resolve_ref_schema(handler.generate_schema(row))["fields"] if declared else {}
    cells = {name: fields[name]["schema"] for name in columns}
    # what a Field on the column says of it for a person is on the field, not on the schema that checks a cell
    described = {name: fields[name] for name in columns}
    cell_types = {name: cell_type(column.hint) for name, column in columns.items()}
    # the polars type of each column a frame of R's own values has, where its type says it
    kept_schema = {name: cell.dtype for name, cell in cell_types.items()}
    # the columns a saved table is read back by their type, so a date in a list comes back as a date
    typed = frozenset(name for name, dtype in kept_schema.items() if dtype is not None)
    # the columns of a type a table doesn't keep as it is, which a Series of rows may declare, since a list keeps it
    not_kept = {
        name: refusal for name, cell in cell_types.items() if (refusal := cell.refusal) is not None
    }

    def refuse_not_kept() -> None:
        if not_kept:
            name, (cell, fault) = next(iter(not_kept.items()))
            raise cell_not_kept(name, cell, fault)

    def from_rows(rows: list[dict[str, Any]]) -> tuple[pl.DataFrame, dict[str, list[Any]]]:
        refuse_not_kept()
        names = columns if declared else dict.fromkeys(key for one in rows for key in one)
        return from_cells((name, [one.get(name) for one in rows]) for name in names), {}

    def from_cells(cells: Iterable[tuple[str, list[Any]]]) -> pl.DataFrame:
        frame = _frame_of(
            column_of(name, values, cell_types.get(name, cell_type(Any))) for name, values in cells
        )
        return as_saved(frame, typed)

    def of_declared_types(frame: pl.DataFrame) -> pl.DataFrame:
        # each column whose type says its polars type is of that type wherever its cells say none (column_dtype), so
        # a column of only None is the same in a run, in a frame a host gives and in a saved run
        casts: dict[Any, Any] = {
            name: dtype
            for name in typed
            if (dtype := column_dtype(frame.schema[name], kept_schema[name])) != frame.schema[name]
        }
        return frame.cast(casts) if casts else frame

    @functools.cache
    def columns_type() -> Type:
        # some of the columns, each a list of cells by name, checked by the row's own type of each field, and read by
        # the row's config as a row is. It is a check of its own, since a frame holds a model's fields by their names,
        # and only a call of its own can say that they are read by name, whatever aliases the model has
        hints = {name: list[column.hint] for name, column in columns.items()}  # type: ignore[name-defined]
        some_columns = TypedDict("Columns", hints, total=False)  # type: ignore[misc]
        config = getattr(origin, "__pydantic_config__", None)
        configured = some_columns if config is None else with_config(config)(some_columns)
        return Type(configured)

    def columns_check() -> SchemaValidator:
        return columns_type().output_validator

    def cells_described() -> dict[str, CoreSchema]:
        # the schema of a cell of each column, with the definitions it refers to beside it, so that it can be described
        # apart from the type the table sits in
        schema, definitions = under_definitions(columns_type().schema)
        return {
            name: with_definitions(
                field["schema"].get("items_schema", core_schema.any_schema()), definitions
            )
            for name, field in looked_up(schema, definitions)["fields"].items()
        }

    def read_from_json(
        cells: Mapping[str, list[Any]], kinds: Mapping[str, str]
    ) -> dict[str, list[Any]]:
        text = _cells_as_json(cells, kinds)
        return _read(lambda: columns_check().validate_json(text, strict=True, **READ_BY_NAME))

    def from_given_rows(
        rows: Any, check: ValidatorFunctionWrapHandler
    ) -> tuple[pl.DataFrame, dict[str, list[Any]]]:
        # the rows of a caller may mix JSON data and Python's own values, such as an enum's text beside a date, so each
        # column is read from its JSON once its cells are known to survive it. A column of Any is read as it is
        if not GIVEN.get():
            return check(rows)  # type: ignore[no-any-return]
        refuse_not_kept()
        apart = rows_apart().validate_python(rows)
        given = {name: [row[name] for row in apart] for name in columns}
        as_it_is = {name: given[name] for name in columns if cell_types[name].bare is Any}
        as_json = {
            name: cells_given(name, given[name], cell_types[name])
            for name in columns
            if name not in as_it_is
        }
        try:
            cells = read_from_json(as_json, {name: cell_types[name].name for name in as_json}) | (
                _read(
                    lambda: columns_check().validate_python(as_it_is, strict=True, **READ_BY_NAME)
                )
            )
        except ValidationError as error:
            raise _by_row(error, list(columns)) from None
        return from_cells((name, cells[name]) for name in columns), {}

    @functools.cache
    def rows_apart() -> SchemaValidator:
        # the rows with each cell unread, so a row that lacks a column, or has one its config forbids, is refused
        cell = core_schema.any_schema()
        fields = {name: core_schema.typed_dict_field(cell) for name in columns}
        return SchemaValidator(
            core_schema.list_schema(json_typed_dict_schema(fields, cls=row_class))
        )

    def from_frame(
        frame: pl.DataFrame, *, given: bool
    ) -> tuple[pl.DataFrame, dict[str, list[Any]]]:
        read, cells = checked_frame(frame, given=given)
        return as_saved(read, typed), cells

    def checked_frame(
        frame: pl.DataFrame, *, given: bool
    ) -> tuple[pl.DataFrame, dict[str, list[Any]]]:
        for name, dtype in frame.schema.items():
            if not declared or name in columns:
                refuse_nested_too_deep(name, dtype, cell_types.get(name, cell_type(Any)))
        if not declared:
            return frame, {}
        # a table with no rows still has every column, each of its declared type: a column of no rows has no value
        # to lose, so one missing, Null or of another type, such as a String column of an int, is made empty of it. One
        # whose type says no polars type keeps its own, but for Python objects, which a table never holds
        if not frame.height:
            return _frame_of(
                frame[name]
                if name in frame.columns
                and (
                    _converts_exactly(frame.schema[name], kept_schema[name])
                    if name in typed
                    else frame.schema[name] != pl.Object
                )
                else pl.Series(name, [], dtype=kept_schema[name])
                for name in columns
            ), {}
        refuse_not_kept()
        for name, column in columns.items():
            if name not in frame.columns:
                raise column_missing(name)
            if not column.optional and frame[name].null_count():
                raise conductor_error(
                    "column_blank",
                    "column '{column}' has a blank cell, and its type doesn't allow blanks",
                    {"column": name},
                )
        # a frame of R's own values, with exactly the polars types R's own frame has, is kept as it is
        if rows_checked and frame.schema == kept_schema:
            return frame, {}
        # polars puts a time in a named zone in UTC before Python sees it: polars gives Python its clock time there, and
        # the two may hold different offsets for an old date
        zoned = [name for name in columns if _has_inside(frame.schema[name], _has_zone)]
        if zoned:
            in_utc = as_saved(frame.select(zoned), frozenset(zoned))
            frame = frame.with_columns(in_utc.get_columns())
        # a frame a host gave is read as its rows would be, unless its column is of its kept type; a saved table's
        # frame is read from its JSON, as it was saved. A column of Any is never written as JSON, where a time is text
        as_json: list[str] = []
        as_rows: list[str] = []
        for name, column in columns.items():
            dtype = frame.schema[name]
            if given and _read_as_rows(dtype, kept_schema[name]):
                as_rows.append(name)
            elif dtype == pl.Object or not column.holds(Type(dtype.to_python())):
                (as_rows if cell_types[name].bare is Any else as_json).append(name)
        cells: dict[str, list[Any]] = {}
        if as_json:
            held = _columns_as_cells(frame, as_json)
            for name in as_json:
                # a column of the polars type its own type is kept as holds no cell its type would read as another
                if name not in typed or not _converts_exactly(
                    frame.schema[name], kept_schema[name]
                ):
                    held[name] = cells_given(name, held[name], cell_types[name])
            cells |= read_from_json(held, {name: str(frame.schema[name]) for name in as_json})
        if as_rows:
            given_cells = _columns_as_cells(frame, as_rows)
            cells |= _read(
                lambda: columns_check().validate_python(given_cells, strict=True, **READ_BY_NAME),
                {
                    name: (frame.schema[name], kept_schema[name])
                    for name in as_rows
                    if name in typed
                },
            )
        # the frame keeps each cell as it was read, so a value its type changes, like a text a model strips, is
        # the same in the table, in a Series of its rows and in a saved run
        if cells:
            frame = frame.with_columns(
                column_of(name, values, cell_types[name]) for name, values in cells.items()
            )
            # a cell of Any is what the frame holds, as it is once it is saved and read back
            cells = {name: read for name, read in cells.items() if cell_types[name].bare is not Any}
        frame = frame if frame.columns == list(columns) else frame.select(list(columns))
        return of_declared_types(frame), cells

    def from_written(
        table: Mapping[str, list[dict[str, Any]]], *, from_text: bool
    ) -> tuple[pl.DataFrame, dict[str, list[Any]]]:
        return _at_its_column(
            table,
            lambda: from_frame(
                _frame_written(table, declared=declared, from_text=from_text), given=False
            ),
        )

    def from_frame_form(value: Any) -> tuple[pl.DataFrame, dict[str, list[Any]]]:
        frames = FRAMES_INSIDE.get()
        if isinstance(value, pl.DataFrame) or frames is None:
            return from_frame(value, given=True)
        read = from_frame(frames.frame_at(value), given=True)
        # a frame given alone is held to it by its reader, which sees no frame inside a value
        if (refused := not_finite(read[0])) is not None:
            raise refused
        return frames.read_as(value, Type(source), read[0]), read[1]

    def json_schema(_: CoreSchema, write: GetJsonSchemaHandler) -> JsonSchemaValue:
        written = written_form(write)
        if write.mode == "serialization":
            return written
        return {"anyOf": [write(core_schema.list_schema(row_schema(described))), written]}

    def written_form(write: GetJsonSchemaHandler) -> JsonSchemaValue:
        # pydantic's generator writes a cell as it writes any schema, with what a Param or a Field adds to it, like the
        # enum of its choices; calling ``write`` itself would write only the bare type. A frame keeps a cell as its
        # fields, and writes it so, in the form its type reads back. No serializer of the type's runs, so the schema
        # is the one for reading it
        generator = write.generate_json_schema  # type: ignore[attr-defined]
        if not declared:
            any_column = [
                _written_column({}, {"const": word}, schema_as_read(generator, cell))
                for word, cell in WRITTEN_CELLS.items()
            ]
            return _object_of(columns={"type": "array", "items": {"oneOf": any_column}})
        its_columns = [
            _written_column(
                {"const": name},
                # a column whose cells decide its polars type may be written with any word
                {"enum": list(WRITTEN_CELLS)}
                if (dtype := kept_schema[name]) is None
                else {"const": word_of(dtype)},
                schema_as_read(generator, cell),
            )
            for name, cell in cells_described().items()
        ]
        count = len(its_columns)
        columns = {"type": "array", "minItems": count, "maxItems": count}
        # JSON Schema takes no empty prefixItems, which a row type with no fields would give
        return _object_of(columns={**columns, "prefixItems": its_columns} if count else columns)

    # each written with its row class, so a fault in a column names the row's field, as in a bare TypedDict; a row
    # is read by the row class's own config when it has one, else by conductor's, so a bytes cell reads base64
    row_class = origin if declared else None

    def row_schema(fields: dict[str, TypedDictField]) -> CoreSchema:
        if not declared:
            return core_schema.dict_schema(core_schema.str_schema())
        return json_typed_dict_schema(fields, cls=row_class)

    rows = core_schema.list_schema(
        row_schema({name: core_schema.typed_dict_field(cell) for name, cell in cells.items()})
    )
    no_table = conductor_error("not_a_table", ConstantMessage.NOT_A_TABLE)

    def with_cells(rows_form: CoreSchema, *, from_text: bool) -> CoreSchema:
        return core_schema.tagged_union_schema(
            {
                "frame": core_schema.no_info_plain_validator_function(from_frame_form),
                "rows": rows_form,
                "written": core_schema.no_info_after_validator_function(
                    functools.partial(from_written, from_text=from_text), WRITTEN_TABLE
                ),
            },
            discriminator=_table_form,
            custom_error_type=no_table.type,
            custom_error_message=no_table.message_template,
            custom_error_context=no_table.context,
        )

    read_rows = core_schema.no_info_after_validator_function(from_rows, rows)
    python_rows = (
        core_schema.no_info_wrap_validator_function(from_given_rows, read_rows)
        if declared
        else read_rows
    )
    # Rows already of R's values are only ever given in Python. A list of them is taken as it is, with no check of
    # its rows; JSON keeps the plain schema
    taken_rows = core_schema.no_info_after_validator_function(from_rows, core_schema.list_schema())
    return (
        core_schema.json_or_python_schema(
            json_schema=with_cells(read_rows, from_text=True),
            python_schema=core_schema.no_info_before_validator_function(
                _rows_given,
                with_cells(taken_rows if rows_checked else python_rows, from_text=False),
            ),
        ),
        json_schema,
    )
