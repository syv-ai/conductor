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
    compile_problems,
    in_conductors_words,
    shape_error,
)
from conductor._internal.record import GraphInputRecord, as_written, hint_of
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
        InvalidCallError: An ``unknown_type`` for each id that names no type, or ``graph_input_type_invalid`` for a type
            ``@node`` refuses.
    """
    assert declared.type is not None, "the record declares the graph input's type"
    unknown: dict[str, None] = {}
    known: dict[str, Any] = {as_written(type_id): cls for type_id, cls in types.items()}
    known.update(OWN_TYPES)

    def named(type_id: str) -> Any:
        if type_id not in known:
            unknown[type_id] = None
        return known.get(type_id, Any)

    if declared.columns is not None:
        columns = tuple((each.name, Type(hint_of(each.type, named))) for each in declared.columns)
        known["Table"] = with_arguments(Table, (_row_of(columns),))
    hint = hint_of(declared.type, named)
    if unknown:
        raise InvalidCallError(
            compile_problems.unknown_type(graph_input=name, type=type_id) for type_id in unknown
        )
    try:
        port = Port(name, hint, is_output=False)
        port.whole.check_declared()
    except NodeDeclarationError as error:
        (refusal,) = error.problems
        refused = shape_error(in_conductors_words(refusal.type, refusal.msg.rstrip(".")))
        raise InvalidCallError(
            [
                compile_problems.graph_input_type_invalid(
                    graph_input=name, type=declared.type, reason=refused["msg"], errors=[refused]
                )
            ]
        ) from None
    return port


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
