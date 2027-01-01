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
from typing import Annotated, Any

import polars as pl
from conductor import NodeError, NodeRegistry, Param, Policy, ProblemCatalogue, Series, Table

from conductor_nodes._cells import table_of

registry = NodeRegistry(category="series")

#: The kind of problem ``series-stack`` fails with. The other nodes here have none of their own.
PROBLEMS = ProblemCatalogue()

#: How many column names ``columns_differ`` lists of each sort, and how much of each name. A table may have thousands of
#: columns, and a problem is stored, streamed and shown to a person.
_NAMES_SHOWN, _NAME_SHOWN = 5, 40


@PROBLEMS.problem
def columns_differ(
    *, table: int, missing_count: int, missing: list[str], extra_count: int, extra: list[str]
) -> str:
    """The tables ``series-stack`` is given don't have the same columns in the same order.

    A stacked table has one list of columns, so each table needs them all. The problem compares the first table that
    differs with the first table.

    To fix it, make the node that returns the tables give each the same columns in the same order. A cell may be
    ``None``. When both counts are 0, only the order differs.

    Args:
        table: Which table it is, counted from 1.
        missing_count: How many of the first table's columns it doesn't have.
        missing: The names of those columns: the first 5, each cut after 40 characters.
        extra_count: How many columns it has that the first table doesn't.
        extra: The names of those columns, cut in the same way.
    """
    return (
        f"Table {table} doesn't have the first table's columns in the same order. It lacks {missing_count} of them "
        f"({', '.join(missing) or 'none'}) and has {extra_count} of its own ({', '.join(extra) or 'none'}). "
        "Give every table the same columns in the same order."
    )


@registry.node(
    "series-split",
    title="Split",
    description="Takes a table or a list apart, so what follows runs once for each row or item.",
    policy=Policy(costs_nothing=True),
)
def split[T](
    value: Annotated[Table[T] | list[T], Param(description="The table or the list to take apart.")],
) -> Series[T]:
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
def collect[T](
    values: Annotated[
        Series[T],
        Param(
            description="The results to put into the list, one for each item. They keep the order of the items."
        ),
    ],
) -> Series[T]:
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
def stack[R](
    tables: Annotated[
        Series[Table[R]],
        Param(
            description="The tables to put together, the first on top. Each must have the same columns in the same order."
        ),
    ],
) -> Table[R]:
    """Puts the tables of every item into one table, one under the other, in the order of the items.

    Each cell keeps its value. A column that is ``[1]`` in one table and ``[2.5]`` in another becomes ``[1.0, 2.5]``.
    One that is ``[1]`` and ``["x"]`` has no type a table can keep it as, and fails the call with ``invalid_output``.

    With no tables at all, it returns an empty table with no columns.

    Raises:
        NodeError: ``columns_differ`` if a table doesn't have the first one's columns in the same order.
    """
    if not tables:
        return pl.DataFrame()
    schema = tables[0].schema
    names = schema.names()
    if all(table.schema == schema for table in tables):
        return pl.concat(tables)
    for number, table in enumerate(tables, 1):
        columns = table.schema
        if columns.names() != names:
            missing = [name for name in names if name not in columns]
            extra = [name for name in columns if name not in schema]
            raise NodeError.from_problem(
                columns_differ(
                    table=number,
                    missing_count=len(missing),
                    missing=_shown(missing),
                    extra_count=len(extra),
                    extra=_shown(extra),
                )
            )
    return typing.cast(
        "Table[R]",
        table_of({name: _joined([table[name] for table in tables]) for name in names}),
    )


def _shown(names: list[str]) -> list[str]:
    """Returns the first few of ``names``, each cut to a length a message can have."""
    return [
        name if len(name) <= _NAME_SHOWN else f"{name[:_NAME_SHOWN]}..."
        for name in names[:_NAMES_SHOWN]
    ]


def _joined(parts: list[pl.Series]) -> pl.Series | list[Any]:
    """Joins the parts of one column, one from each table.

    Polars joins parts of one type, so no cell can change. A part of only ``None`` may have no type (``Null``), and is
    cast to that of the others. Parts of several types are given as their cells, since polars would change a cell to
    join them: ``1`` over ``"x"`` becomes ``"1"``. Where none of those parts has a value, the column gets the first
    one's type.
    """
    typed = [part for part in parts if part.dtype != pl.Null]
    dtypes = {part.dtype for part in typed}
    if len(dtypes) > 1:
        if any(part.null_count() < len(part) for part in typed):
            return [cell for part in parts for cell in part.to_list()]
        return typed[0].clear(sum(map(len, parts)))
    return pl.concat([part.cast(dtype) for dtype in dtypes or {pl.Null()} for part in parts])
