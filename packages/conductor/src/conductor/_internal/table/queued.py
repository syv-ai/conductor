"""A table in an answer a host queues, written as JSON that reads back as the table itself."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import polars as pl

from conductor._internal.base import fields_of
from conductor._internal.problem import CellFault, cell_not_kept, no_json_form

from .cells import CellType, cell_type, cells_given, column_of, rows_of
from .read import as_saved
from .write import JSON_WORD, WORDS, written_table


def given_as_json(value: Any, columns: Mapping[str, CellType]) -> Any:
    """Returns ``value``, a table given by itself that its type takes, as conductor's JSON for one.

    The JSON names the type of each column whose own type doesn't, so a ``date`` in a column of ``Any`` reads back as
    one. No check of the row type's runs, so each still runs once, where the JSON is read.

    Args:
        value: The table, in any form a caller gives one in.
        columns: The type of each column the row type names, by name, and empty for a bare ``Table``.

    Raises:
        PydanticCustomError: ``no_json_form`` for a value a host's own check makes the table of.
    """
    if not isinstance(value, pl.DataFrame):
        if (given := _columns_given(value, columns)) is None:
            raise no_json_form(
                "a check made the table of a value that is neither its rows nor its JSON, and that JSON would change"
            )
        return {"columns": [_written(*column) for column in given]}
    named = value.select(name for name in value.columns if not columns or name in columns)
    held = named.select(pl.exclude(pl.Object))
    typed = frozenset(name for name, kept_as in columns.items() if kept_as.dtype is not None)
    objects = [
        _written(name, JSON_WORD, columns[name], named[name].to_list())
        for name in named.columns
        if name not in held.columns
    ]
    return {"columns": [*written_table(as_saved(held, typed))["columns"], *objects]}


def _written(name: str, word: str, kept_as: CellType, cells: list[Any]) -> dict[str, Any]:
    """Writes one column ``_columns_given`` yields, by the type polars picks where no type says what its cells are."""
    if word == JSON_WORD and kept_as.bare is Any:
        frame = as_saved(column_of(name, cells, kept_as).to_frame())
        (column,) = written_table(frame)["columns"]
        return dict(column)
    return {"name": name, "type": word, "values": cells_given(name, cells, kept_as)}


def _columns_given(
    value: Any, columns: Mapping[str, CellType]
) -> list[tuple[str, str, CellType, list[Any]]] | None:
    """Returns each column of ``value``, a table's rows or its JSON: its name, the word for its type (``WORDS``), which
    is ``json`` for rows, the type its cells are read by, and the cells. It is ``None`` for a value that is neither.

    Raises:
        PydanticCustomError: ``cell_key_not_text`` for a row's key that isn't text.
    """
    unknown = cell_type(Any)
    if isinstance(value, Mapping):
        written = value.get("columns")
        given = []
        for column in map(fields_of, written) if isinstance(written, list | tuple) else [None]:
            name, word, cells = ((column or {}).get(key) for key in ("name", "type", "values"))
            if not (isinstance(name, str) and isinstance(word, str) and word in WORDS):
                return None
            if not isinstance(cells, list | tuple):
                return None
            kept_as = columns.get(name, unknown) if word == JSON_WORD else cell_type(WORDS[word])
            given.append((name, word, kept_as, list(cells)))
        return given
    rows = rows_of(value)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        return None
    names = columns or dict.fromkeys(key for row in rows for key in row)
    for name in names:
        if not isinstance(name, str):
            fault = CellFault(
                "cell_key_not_text", "a row has a key that isn't text, which names no column"
            )
            raise cell_not_kept(type(name).__name__, "Any", fault)
    return [
        (name, JSON_WORD, columns.get(name, unknown), [row.get(name) for row in rows])
        for name in names
    ]
