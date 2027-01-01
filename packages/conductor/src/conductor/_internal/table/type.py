"""``Table[R]``, the hint a node author writes, and ``TableType``, how conductor reads that hint.

``Table`` itself does very little. It exists so pydantic can find the table's schema, which ``read.py`` builds.
``TableType`` is the ``Type`` subclass for a table: it gives the table's id, the type of one row, and the small
rules where a table differs from other values.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Annotated, Any, get_args, get_origin

import polars as pl
from pydantic import GetCoreSchemaHandler, GetJsonSchemaHandler
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema

from conductor._internal.base import Loc, annotated, validate_as_json, with_arguments
from conductor._internal.types import (
    UNTYPED,
    Type,
    Walked,
    is_typed_dict,
    json_by_its_class,
    written_as_json,
)

from .cells import CellType, cell_type
from .queued import given_as_json
from .read import (
    as_saved,
    check_table_row,
    column_missing,
    row_of,
    table_json_schema,
    table_schema,
)
from .write import (
    table_digest,
    written_table,
)


class _Table[T]:
    """A whole table passed as one value, with its columns named by a ``TypedDict``.

    Write ``Table[Invoice]`` for a table whose columns are the fields of ``Invoice``, or a bare ``Table`` for a
    table with any columns. The node gets a plain ``polars.DataFrame``, and a type checker sees one too.

    A table can be given as a frame, as a list of rows (``[{"customer": "Ann", "amount": 12.5}]``) or as the
    JSON conductor writes for one. A list of rows is how gathered rows and a person's answer arrive. Either way, a
    ``Table[Invoice]`` comes out with exactly ``Invoice``'s columns. Every column must be there, each cell must be a
    value of its column's type, and a cell may be blank only if that type allows ``None``. Extra columns are dropped,
    the same way a ``TypedDict`` drops extra keys.
    """

    # Named as a host imports it. The hash that decides whether a call can be reused includes this name, so it
    # must not change when an internal file moves.
    __module__, __qualname__ = "conductor", "Table"

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        """Returns the pydantic schema of ``Table[R]``, which ``read.py`` builds."""
        return table_schema(source, handler)

    @classmethod
    def __get_pydantic_json_schema__(
        cls, schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        """Returns the JSON schema of ``Table[R]``: conductor's JSON, with each column's values."""
        return table_json_schema(schema, handler)


class _RowsChecked[T]:
    """A ``Table[R]`` whose rows are already ``R``'s values, which a run checks a table of rows from outputs that
    declare ``R`` by (``with_rows_checked``). A list of rows is made into a frame without its cells being checked
    again, and a frame with exactly the polars types ``R``'s own frame has is kept. No host writes it."""

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        """Returns the pydantic schema of ``Table[R]`` for rows already ``R``'s values."""
        return table_schema(source, handler, rows_checked=True)

    @classmethod
    def __get_pydantic_json_schema__(
        cls, schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        """Returns the JSON schema of ``Table[R]``, as ``Table`` writes it."""
        return table_json_schema(schema, handler)


def with_rows_checked(hint: Any) -> Any:
    """Returns ``hint``, a ``Table[R]`` or an ``Annotated`` one, read as rows already ``R``'s values
    (``_RowsChecked``).

    The rest of the hint is kept, so a host's own check on the table, like
    ``Annotated[Table[R], AfterValidator(look)]``, still runs, and is called as for any table.
    """
    origin = get_origin(hint)
    if origin is Annotated:
        inner, *metadata = get_args(hint)
        return annotated(with_rows_checked(inner), *metadata)
    if origin is _Table:
        return with_arguments(_RowsChecked, get_args(hint))
    # any other hint, such as a union, is kept, and its rows are checked again
    return hint


if TYPE_CHECKING:  # a type checker sees a Table as the frame a node gets, with its row type kept
    from .table_as_a_type_checker_reads_it import Table
else:
    Table = _Table


def _place_in_json(steps: Sequence[int | str]) -> Loc:
    """Returns the path of a fault in a table's JSON, from the steps pydantic gives for it (``WRITTEN_TABLE``).

    Pydantic puts the column's ``type`` word after its index, which is dropped: ``("columns", 1, "float", "values", 0)``
    is at ``("columns", 1, "values", 0)``. A key the JSON has no such thing as is part of the value, so the path stops
    there.
    """
    match steps:
        case ("columns", int(index), _, "name" | "type" | "values" as key, *row):
            return ("columns", index, key, *row)
        case ("columns", int(index), *_):
            return ("columns", index)
        case ("columns",):
            return ("columns",)
    return ()


class TableType(Type, of=_Table, value_class=pl.DataFrame):
    """The ``Type`` of a ``Table[R]`` hint, with or without ``| None``.

    A plain ``polars.DataFrame`` written as a hint is read as a bare ``Table``: a table with any columns.
    """

    @functools.cached_property
    def _row(self) -> Any:
        """The row type ``R``, or ``Any`` for a bare ``Table``."""
        return row_of(self.options[0])

    @functools.cached_property
    def fields(self) -> Mapping[str, Any]:
        """The type hint of each column, by name: the fields of the ``TypedDict`` ``R``. A bare ``Table`` has none,
        and so has a table whose row a graph filled in with any other type, which is read as a bare table."""
        return Type(self._row).fields if is_typed_dict(self._row) else {}

    @functools.cached_property
    def _named(self) -> tuple[str, str, tuple[type, ...]]:
        """The table's id, its title and the classes it names.

        The id lists the columns, like ``Table[customer: str, amount: float]``, or is just ``Table`` for a bare
        table. The title is always ``Table``, and a table names no class.
        """
        columns = self.fields
        return (
            f"Table[{', '.join(f'{column}: {Type(hint).text}' for column, hint in columns.items())}]"
            if columns
            else "Table",
            "Table",
            (),
        )

    @functools.cached_property
    def row(self) -> Type:
        """The type of one row: the ``TypedDict`` ``R``, or ``dict`` for a bare ``Table``."""
        return Type(dict if self._row is Any else self._row)

    def given_as_json(self, value: Any) -> Any:
        """Returns ``value`` as conductor's JSON for a table, which names the type of each column (``queued.py``)."""
        return None if value is None else given_as_json(value, self._cell_types)

    @functools.cached_property
    def _cell_types(self) -> dict[str, CellType]:
        """The type of each column the row type names, as a table keeps its cells. Empty for a bare ``Table``."""
        return {name: cell_type(hint) for name, hint in self.fields.items()}

    def _check_own_arguments(self) -> None:
        """Refuses a row type that names no columns, as ``Type._check_own_arguments`` says (``check_table_row``).

        The row is read as written, so a type variable a graph fills in is let through.
        """
        check_table_row(*get_args(self.hint))

    def _walked(self, steps: Loc) -> Walked | None:
        """Follows the first steps of a pydantic error's ``loc`` inside a table.

        The first one names the form the table was given in, such as ``"rows"``, and is dropped. A frame and a list of
        rows lead to this table. There a row's index stays on it, and a column's name leads to that column's type. A
        table's JSON is an object of its own, so what is wrong in it is at its path there, as in
        ``("columns", 1, "values", 0)``.
        """
        match steps:
            case ("frame" | "rows", *left):
                return Walked(self, (), None, tuple(left))
            # a cell its column's type refused: where the column is in the JSON, its name and the cell's row
            case ("written", "cells", index, str(name), row, *left) if name in self.fields:
                places = ("columns", index, "values", row)
                return Walked(Type(self.fields[name]), places, name, tuple(left))
            case ("written", *in_json):
                return Walked(UNTYPED, _place_in_json(in_json), None, ())
            case (int(row), *left):
                return Walked(self, (row,), None, tuple(left))
            case (str(name), *left) if name in self.fields:
                return Walked(Type(self.fields[name]), (name,), name, tuple(left))
        return None

    def _fault_in(
        self, part: str, kind: str, msg: str, in_cell: tuple[int | str, ...]
    ) -> tuple[str, str]:
        """Returns the error's type and message with the column ``part`` named in it.

        Rows that lack a column get pydantic's ``missing``, whose "Field required" doesn't say it is a column. It
        becomes ``column_missing``, the error a frame without the column gets. A field missing from a value inside
        a cell stays ``missing``, and its message names the field, which pydantic's doesn't: "column 'price': the
        field 'currency' is required".
        """
        if kind == "missing" and not in_cell:
            missing = column_missing(part)
            return missing.type, missing.message()
        if kind == "missing" and isinstance(field := in_cell[-1], str):
            return kind, f"column '{part}': the field '{field}' is required"
        return kind, f"column '{part}': {msg}"


def json_fallback(value: Any) -> Any:
    """Writes an object pydantic can't write by itself as JSON, where no type says what the value is.

    That happens for a value kept until its type is known (``untyped_as_json``), and for the inputs a waiting call
    shows. A frame is written as a table, its columns first converted the way a run stores them (``as_saved``).
    Any other object is written by its own class's schema (``json_by_its_class``). Pydantic's ``to_json`` calls it as
    its ``fallback``.

    Raises:
        TypeError: The object can't be written as JSON. Pydantic's ``to_json`` expects ``fallback`` to raise it.
        PydanticCustomError: ``column_not_saved`` if a column would come back changed from a saved run.
    """
    if not isinstance(value, pl.DataFrame):
        return json_by_its_class(value)
    return written_table(as_saved(value))


def untyped_as_json(value: Any) -> Any:
    """Returns ``value`` as the JSON data it can be read from later, where no type says yet what it is.

    It is for a value a host gives before it can be checked: an answer it queues, or the value of a graph input that
    no compiled node takes. A ``date`` becomes its ISO text, a dataclass or a pydantic model a mapping of its fields,
    and a frame its columns, each with the type of its cells (``json_fallback``).

    Raises:
        ValidationError: ``no_json_form`` or ``set_has_no_order``, as ``written_as_json`` raises them.
    """
    return written_as_json(
        UNTYPED.id,
        value,
        lambda: validate_as_json(UNTYPED.output_validator, value, fallback=json_fallback),
    )


def hash_fallback(value: Any) -> Any:
    """Writes an object pydantic can't write by itself, for a call's arguments to be hashed.

    A frame is written as ``{"table": digest}``. This keeps a large table from being written as JSON for every call
    that gets it, and ``table_digest`` works out each frame's digest once. Any other object is written by its own
    class's schema (``json_by_its_class``), as everywhere else. Pydantic's ``to_json`` calls it as its ``fallback``.

    Raises:
        TypeError: The object can't be written as JSON, so the call can't be hashed.
    """
    if not isinstance(value, pl.DataFrame):
        return json_by_its_class(value)
    return {"table": table_digest(value)}
