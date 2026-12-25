"""Nodes that start and end a loop: ``series-split``, ``series-collect`` and ``series-stack``.

A ``Series[T]`` is a list that a graph loops over. Wire it into an input that takes one ``T``, and that node is
called once for each item. Wire it into an input that takes the whole ``Series``, and that node is called once,
with every item in one list. That ends the loop.

Here is a small loop on ``["a", "b"]``::

    series-split -> text-uppercase -> series-collect

``text-uppercase`` is called twice, once for ``"a"`` and once for ``"b"``. ``series-collect`` is called once,
with ``["A", "B"]``. How loops work in full: ``python -m conductor.about one-or-many``.

``series-split`` starts a loop over a table's rows or a list's items. ``series-collect`` ends one and gives
back a list. ``series-stack`` ends a loop whose nodes return a table for each item, and puts those tables into one.
"""

import typing
from typing import Any

import polars as pl
from conductor import NodeRegistry, Policy, ProblemCatalogue, Series, Table

from conductor_nodes._cells import table_of

registry = NodeRegistry(category="series")

#: The kinds of problem the nodes that start and end a loop fail with: none.
PROBLEMS = ProblemCatalogue()


@registry.node(
    "series-split",
    title="Split",
    description="Takes a table or a list apart, so what follows runs once for each row or item.",
    policy=Policy(costs_nothing=True),
)
def split[T](value: Table[T] | list[T]) -> Series[T]:
    """Returns a table's rows, or a list's items, as a ``Series``.

    ``["a", "b"]`` gives the items ``"a"`` and ``"b"``. ``T`` is the type of one of them, so a ``Table[Contact]``
    gives ``Contact`` rows and a ``list[int]`` gives ``int`` items. Any other type wired in is a
    ``type_mismatch`` when the graph is compiled.
    """
    return typing.cast(
        "list[T]", value
    )  # a table returned here is read as the Series of its rows, so it needs no converting


@registry.node(
    "series-collect",
    title="Collect",
    description="Puts the result of each item into one list, so the next node gets all of them at once.",
    policy=Policy(costs_nothing=True),
)
def collect[T](values: Series[T]) -> Series[T]:
    """Returns the value of every item as one list, in the order of the items, such as ``["A", "B"]``.

    The result is a ``Series`` too, so you can wire it into an input that takes one item to start a new loop.

    You also need this node for a node inside a loop that must see every item. Say ``check(line, all_lines)`` is
    called once for each line. Wired straight from the loop, ``all_lines`` would get one value per call, which
    compiling refuses. Wire ``all_lines`` from ``series-collect`` instead, and every call gets ``["A", "B"]``.
    """
    return values


@registry.node(
    "series-stack",
    title="Stack",
    description="Puts the table of each item into one table, one under the other.",
    policy=Policy(costs_nothing=True),
)
def stack[R](tables: Series[Table[R]]) -> Table[R]:
    """Puts the tables of every item into one table, one under the other, in the order of the items.

    Each cell keeps its value. A column that is ``[1]`` in one table and ``[2.5]`` in another becomes ``[1.0, 2.5]``.
    One that is ``[1]`` and ``["x"]`` has no type a table can keep it as, and fails the call with ``invalid_output``.

    With no tables at all, it returns an empty table with no columns.
    """
    if not tables:
        return pl.DataFrame()
    schema = tables[0].schema
    names = schema.names()
    alike = all(table.schema == schema for table in tables)
    if alike or any(table.columns != names for table in tables):
        # no cell changes where the tables are alike, and polars refuses tables of different columns
        return pl.concat(tables, how="vertical_relaxed")
    return typing.cast(
        "Table[R]",
        table_of({name: _joined([table[name] for table in tables]) for name in names}),
    )


def _joined(parts: list[pl.Series]) -> pl.Series | list[Any]:
    """Joins the parts of one column, one from each table.

    Polars joins parts of one type, and parts of several types where none has a value, so no cell can change. A part of
    only ``None`` may have no type (``Null``), and goes with any. Any other parts are given as their cells, since polars
    would change a cell to join them: ``1`` over ``"x"`` becomes ``"1"``.
    """
    dtypes = {part.dtype for part in parts} - {pl.Null}
    if len(dtypes) > 1 and any(part.null_count() < len(part) for part in parts):
        return [cell for part in parts for cell in part.to_list()]
    return pl.concat([part.to_frame() for part in parts], how="vertical_relaxed").to_series()
