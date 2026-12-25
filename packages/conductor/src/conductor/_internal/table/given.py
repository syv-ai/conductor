"""A table a caller or a person gives, before its row type has read it.

A table given by itself is read as it is (``read.py``). Two others are written as JSON, where a date is text: a table
inside another value, which is read from its JSON as every value is, and one in an answer a host queues. ``check_given``
refuses the first where its JSON lost what a cell is. ``queued.py`` writes the second with the type of each column.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import polars as pl

from conductor._internal.problem import cell_not_kept

from .cells import CellType, cell_type, cells_given, fields_of, rows_of
from .write import JSON_WORD, WORDS


def check_given(value: Any, columns: Mapping[str, CellType]) -> bool:
    """Refuses ``value``, a table given inside another value, if its JSON made a cell of it another value.

    Args:
        value: What was given for the table. A frame is written with the type of each column, so it loses nothing.
        columns: The type of each column the row type names, by name, and empty for a bare ``Table``.

    Returns:
        Whether ``value`` is a table's rows or its JSON. A check of the host's may make a table of another value.

    Raises:
        PydanticCustomError: ``table_cell_not_kept``.
    """
    if isinstance(value, pl.DataFrame):
        return True
    if isinstance(value, Iterator) or (given := columns_given(value, columns)) is None:
        return False
    for name, _, kept_as, cells in given:
        cells_given(name, cells, kept_as)
    return True


def columns_given(
    value: Any, columns: Mapping[str, CellType]
) -> list[tuple[str, str, CellType, list[Any]]] | None:
    """Returns each column of ``value``, a table's rows or its JSON: its name, the word for its type (``WORDS``), which
    is ``json`` for rows, the type its cells are read by, and the cells. It is ``None`` for a value that is neither.

    Raises:
        PydanticCustomError: ``table_cell_not_kept`` for a row's key that isn't text.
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
            raise cell_not_kept(
                type(name).__name__, "Any", "a row has a key that isn't text, which names no column"
            )
    return [
        (name, JSON_WORD, columns.get(name, unknown), [row.get(name) for row in rows])
        for name in names
    ]
