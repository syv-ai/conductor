"""The type of a graph input that the record declares.

The record writes the type by the ids of its types: ``Series[document]`` (``record/declared_type.py``). Here each id is
looked up, as a node's id is: among conductor's own types, then among the registry's (``registry.types``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypedDict
from weakref import WeakValueDictionary

from conductor._internal.base import with_arguments
from conductor._internal.port import Port
from conductor._internal.problem import (
    InvalidCallError,
    NodeDeclarationError,
    Problem,
    compile_problems,
    in_conductors_words,
    shape_error,
)
from conductor._internal.record import GraphInputRecord, hint_of
from conductor._internal.table import Table
from conductor._internal.types import OWN_TYPES, Type

#: A table's columns, each its name and its type.
_Columns = tuple[tuple[str, Type], ...]

#: The row type of each table, by its columns, for as long as something holds the type.
_ROWS: WeakValueDictionary[_Columns, type] = WeakValueDictionary()


def declared_port(name: str, declared: GraphInputRecord, types: Mapping[str, Any]) -> Port:
    """Returns a port of the type that the record declares for the graph input ``name``.

    Args:
        name: The graph input's name.
        declared: What the record says of it, a type among it.
        types: The registry's types, by id.

    Raises:
        InvalidCallError: An ``unknown_type`` for each id that names no type, or a ``graph_input_type_invalid`` for each
            type ``@node`` refuses, at the type in the record: the graph input's own, or a column's.
    """
    assert declared.type is not None, "the record declares the graph input's type"
    known: dict[str, Any] = {**types, **OWN_TYPES}
    unknown: list[Problem] = []

    def read(text: str, *loc: str | int) -> Any:
        ids: list[str] = []
        hint_of(text, ids.append)
        unknown.extend(
            compile_problems.unknown_type(name, *loc, type=type_id)
            for type_id in dict.fromkeys(ids)
            if type_id not in known
        )
        return hint_of(text, lambda type_id: known.get(type_id, Any))

    columns = [
        (each.name, Type(read(each.type, "columns", index, "type")))
        for index, each in enumerate(declared.columns or ())
    ]
    if columns:
        known["Table"] = _table_of(*columns)
    hint = read(declared.type, "type")
    if unknown:
        raise InvalidCallError(unknown)
    # a column a table doesn't keep is refused in a table of that column alone, which says which one it is
    refused = [
        problem
        for index, (column, each) in enumerate(zip(columns, declared.columns or ()))
        for problem in _refusals(name, _table_of(column), each.type, "columns", index, "type")
    ] or _refusals(name, hint, declared.type, "type")
    if refused:
        raise InvalidCallError(refused)
    return Port(name, hint, is_output=False)


def _refusals(name: str, hint: Any, written: str, *loc: str | int) -> list[Problem]:
    """Returns the problem of a type that ``@node`` refuses on an input, or none.

    Args:
        name: The graph input's name.
        hint: The type.
        written: The type as the record writes it.
        loc: Where the record writes it, inside the graph input.
    """
    try:
        Port(name, hint, is_output=False).whole.check_declared()
    except NodeDeclarationError as error:
        (refusal,) = error.problems
        refused = shape_error(in_conductors_words(refusal.type, refusal.msg.rstrip(".")))
        return [
            compile_problems.graph_input_type_invalid(
                name, *loc, type=written, reason=refused["msg"], errors=[refused]
            )
        ]
    return []


def _table_of(*columns: tuple[str, Type]) -> Any:
    """Returns the type of a table with ``columns``."""
    return with_arguments(Table, (_row_of(columns),))


def _row_of(columns: _Columns) -> Any:
    """Returns the row type of a table with ``columns``.

    Its name says its columns, since a call is reused by the names of the classes in its node's types. The same columns
    give the same type while anything holds it, so two graph inputs with the same columns have one row type.
    """
    if (made := _ROWS.get(columns)) is not None:
        return made
    written = ", ".join(f"{name}: {cells.reads_as}" for name, cells in columns)
    row: Any = TypedDict(f"Row[{written}]", {name: cells.hint for name, cells in columns})  # type: ignore[misc]
    row.__module__ = "conductor"
    return _ROWS.setdefault(columns, row)
