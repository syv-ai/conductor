"""Tables: a whole table passed along an edge as one value.

A node that works on many rows at once declares a ``Table`` input or output. Inside the node it is a plain
``polars.DataFrame``. ``Table[R]`` names its columns with a ``TypedDict`` ``R``, and a bare ``Table`` takes any
columns::

    class Invoice(TypedDict):
        customer: str
        amount: float

    @node("total", title="Total", description="Adds up the invoices.")
    def total(invoices: Table[Invoice]) -> float:
        return invoices["amount"].sum()

A table can arrive as a frame, as a list of rows (one dict per row) or as the JSON conductor writes for one.
It always reaches the node as a frame with exactly the columns ``R`` names.

The files:

- ``type.py``: the hint, and ``TableType``, how conductor reads it.
- ``read.py``: the one check of a table, which gives the frame and the cells it read, and which row types a table
  takes.
- ``cells.py``: which column types a table keeps, and how it keeps a cell of one.
- ``given.py``: a table a caller or a person gives, before its row type has read it.
- ``queued.py``: a table in an answer a host queues, as JSON.
- ``write.py``: a table as JSON, its hash, and the copy each run makes of one.
- ``table_as_a_type_checker_reads_it.pyi``: what a type checker sees for ``Table[R]``, a polars frame.

The full rules are in the reference: ``python -m conductor.about types``.
"""

from .read import is_bare_table_row, table_and_cells_schema
from .type import Table, TableType, hash_fallback, json_fallback, with_rows_checked
from .write import own_copy, written_columns

__all__ = [
    "Table",
    "TableType",
    "hash_fallback",
    "is_bare_table_row",
    "json_fallback",
    "own_copy",
    "table_and_cells_schema",
    "with_rows_checked",
    "written_columns",
]
