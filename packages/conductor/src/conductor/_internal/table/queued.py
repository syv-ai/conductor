"""A table in an answer a host queues, written as JSON that reads back as the table itself."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import polars as pl

from conductor._internal.problem import no_json_form

from .cells import CellType, cells_given, column_of
from .given import columns_given
from .read import as_saved
from .write import JSON_WORD, written_table


def given_as_json(value: Any, columns: Mapping[str, CellType]) -> Any:
    """Returns ``value``, a table given by itself that its type takes, as conductor's JSON for one.

    The JSON names the type of each column whose own type doesn't, so a ``date`` in a column of ``Any`` reads back as
    one. No check of the row type's runs, so each still runs once, where the JSON is read.

    Args:
        value: The table, in any form a caller gives one in.
        columns: As ``check_given`` takes them.

    Raises:
        PydanticCustomError: ``no_json_form`` for a value a host's own check makes the table of.
    """
    if not isinstance(value, pl.DataFrame):
        if (given := columns_given(value, columns)) is None:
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
    """Writes one column ``columns_given`` yields, by the type polars picks where no type says what its cells are."""
    if word == JSON_WORD and kept_as.bare is Any:
        frame = as_saved(pl.DataFrame([column_of(name, cells, kept_as)]))
        (column,) = written_table(frame)["columns"]
        return dict(column)
    return {"name": name, "type": word, "values": cells_given(name, cells, kept_as)}
