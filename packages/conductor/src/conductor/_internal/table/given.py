"""A table a caller or a person gives, before its row type has read it.

A table given by itself is read as it is (``read.py``). Two others are written as JSON first, where a date is text: a
table inside another value, which is read from its JSON as every value is, and one in an answer a host queues.
``check_given`` refuses the first where its JSON would lose what a cell is. ``given_as_json`` writes the second with the
type of each column.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import polars as pl
from pydantic_core import PydanticCustomError

from conductor._internal.problem import cell_not_kept, no_json_form

from .cells import CellType, cell_type, cells_given, column_of, fields_of, rows_of
from .read import as_saved
from .write import JSON_WORD, WORDS, written_table


def check_given(value: Any, columns: Mapping[str, CellType]) -> None:
    """Refuses ``value``, a table given inside another value, with a cell that its JSON would make another value.

    Args:
        value: The table, as its rows or as conductor's JSON for one. A frame is refused where the value is written.
        columns: The type of each column the row type names, by name, and empty for a bare ``Table``.

    Raises:
        PydanticCustomError: ``table_cell_not_kept``, or as ``_columns_given`` raises it.
    """
    if isinstance(value, pl.DataFrame):
        return
    for name, _, kept_as, cells in _columns_given(value, columns):
        cells_given(name, cells, kept_as)


def given_as_json(value: Any, columns: Mapping[str, CellType]) -> Any:
    """Returns ``value``, a table given by itself that its type takes, as conductor's JSON for one.

    The JSON names the type of each column whose own type doesn't, so a ``date`` in a column of ``Any`` reads back as
    one. No check of the row type's runs, so each still runs once, where the JSON is read.

    Args:
        value: The table, in any form a caller gives one in.
        columns: As ``check_given`` takes them.
    """
    if not isinstance(value, pl.DataFrame):
        given = list(_columns_given(value, columns))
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
        frame = as_saved(pl.DataFrame([column_of(name, cells, kept_as)]))
        (column,) = written_table(frame)["columns"]
        return dict(column)
    return {"name": name, "type": word, "values": cells_given(name, cells, kept_as)}


def _columns_given(
    value: Any, columns: Mapping[str, CellType]
) -> Iterator[tuple[str, str, CellType, list[Any]]]:
    """Yields each column of ``value``, a table's rows or its JSON: its name, the word for its type (``WORDS``), which
    is ``json`` for rows, the type its cells are read by, and the cells.

    Raises:
        PydanticCustomError: ``no_json_form`` for a value that is no table yet, as one a host's own check makes a table
            of is, or ``table_cell_not_kept`` for a row's key that isn't text.
    """
    unknown = cell_type(Any)
    if isinstance(value, Mapping):
        written = value.get("columns")
        for column in map(fields_of, written) if isinstance(written, list | tuple) else [None]:
            name, word, cells = ((column or {}).get(key) for key in ("name", "type", "values"))
            if not (isinstance(name, str) and isinstance(word, str) and word in WORDS):
                raise _no_table()
            if not isinstance(cells, list | tuple):
                raise _no_table()
            kept_as = columns.get(name, unknown) if word == JSON_WORD else cell_type(WORDS[word])
            yield name, word, kept_as, list(cells)
        return
    rows = rows_of(value)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise _no_table()
    for name in columns or dict.fromkeys(key for row in rows for key in row):
        if not isinstance(name, str):
            raise cell_not_kept(
                type(name).__name__, "Any", "a row has a key that isn't text, which names no column"
            )
        yield name, JSON_WORD, columns.get(name, unknown), [row.get(name) for row in rows]


def _no_table() -> PydanticCustomError:
    """The refusal of a value that isn't a table's rows or its JSON, and that JSON would change."""
    return no_json_form(
        "a value given for a table is neither its rows nor its JSON, and holds a value JSON has no kind for, such as a date"
    )
