"""How ``table-collect`` and ``series-stack`` put cells into a table: by conductor's own rule for them.

Polars has one type per column. Left to itself it changes a cell that isn't of it, so ``[1, "x"]`` becomes
``["1", "x"]``. Conductor's rule is that a cell keeps its value, or the table is refused (``python -m
conductor.about types``). So these nodes let conductor make each column of cells.
"""

from collections.abc import Mapping
from typing import Any

import polars as pl
from conductor import Table
from pydantic import TypeAdapter, ValidationError

__all__ = ["table_of"]

_TABLE: TypeAdapter[pl.DataFrame] = TypeAdapter(Table)


def table_of(columns: Mapping[str, pl.Series | list[Any]]) -> Any:
    """Makes the table a node returns from its columns, by name and in order.

    A column that is a polars ``Series`` is kept as it is. One that is a list of cells is made by conductor, as a
    column of a bare ``Table``. Where that is refused, the table is returned as conductor's JSON for one, with every
    cell as it was. Conductor then reads it by the type of the node's output. That keeps a ``list[date]`` the output
    declares, which a bare ``Table`` doesn't take. Any other cells fail the call with ``invalid_output``, which names
    the column and why.
    """
    cells = {name: column for name, column in columns.items() if isinstance(column, list)}
    try:
        made = _TABLE.validate_python(_as_json(cells)).get_columns()
    except ValidationError:
        return _as_json(
            {
                name: column.to_list() if isinstance(column, pl.Series) else column
                for name, column in columns.items()
            }
        )
    # paired by position and named by a dict, since a list of polars Series loses the name of a column named ""
    return pl.DataFrame({**columns, **dict(zip(cells, made, strict=True))})


def _as_json(columns: Mapping[str, list[Any]]) -> dict[str, Any]:
    """Returns conductor's JSON for a table. The word ``json`` says nothing of a column's cells."""
    return {
        "columns": [
            {"name": name, "type": "json", "values": cells} for name, cells in columns.items()
        ]
    }
