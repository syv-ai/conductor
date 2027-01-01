"""``table-collect``, a node that puts the rows of a loop back into one table, with new columns beside them.

Say a graph takes a table of contacts apart with ``series-split`` and greets each contact. ``table-collect`` puts the
greetings back beside the contacts::

    read-contacts -> series-split -> greet -> table-collect
    {"name": ["Ida", "Bo"]}  ->  {"name": ["Ida", "Bo"], "greeting": ["Hello Ida", "Hello Bo"]}

Wire ``series-split.result`` into ``rows``. The node is then called once, with every row in one table. Each
name you list in ``columns`` or ``constant_columns`` adds an input with that name, and a column with it too:

- A name in ``columns`` gets one value per row, from a node that runs once for each row, such as ``greet``.
  A row gets ``None`` if that node was skipped for it, or wasn't called because an argument was ``None``. If the
  number of values doesn't match the number of rows, the node fails with ``columns_not_aligned``.
- A name in ``constant_columns`` gets one value, and every row gets the same one. Think of a file's name, written
  on each of its lines.

``series-split`` and ``series-stack``, the nodes that take a table apart and stack tables, are in ``series.py``.
"""

import typing
from typing import Annotated, Any, TypedDict

from conductor import (
    NodeError,
    NodeRegistry,
    Param,
    Policy,
    ProblemCatalogue,
    Series,
    Table,
    type_fields,
)

from conductor_nodes._cells import table_of

registry = NodeRegistry(category="table")

#: The kinds of problem ``table-collect`` fails with.
PROBLEMS = ProblemCatalogue()


@PROBLEMS.problem
def column_named_twice(*, column: str) -> str:
    """A new column of ``table-collect`` is named twice, in ``columns``, in ``constant_columns`` or across the two.

    Each name is one input and one column. It is found when the graph is compiled, as a ``compute_hook_failed`` with
    this type as its ``ctx.error`` and its ``ctx`` as ``ctx.error_ctx``.

    To fix it, name each new column once.

    Args:
        column: The first name given twice.
    """
    return f"The column '{column}' is named twice. Name each new column once, in 'columns' or in 'constant_columns'."


@PROBLEMS.problem
def column_taken(*, column: str) -> str:
    """A new column of ``table-collect`` has the name of a column the rows already have.

    It is found when the graph is compiled, as a ``compute_hook_failed``, if the rows' type names their columns.
    Otherwise the call fails with it, once the rows show their columns.

    To fix it, give the new column another name.

    Args:
        column: The first new column whose name is taken.
    """
    return f"The rows already have a column '{column}'. Give the new column another name."


@PROBLEMS.problem
def columns_not_aligned(*, column: str, rows: int, values: int) -> str:
    """A column in the ``columns`` of ``table-collect`` doesn't have one value for each row.

    Such a column is wired from a node that runs once for each row. Here it ran for other rows, or for another
    number of items.

    To fix it, wire the column from a node that runs once for each of the same rows, or put a column with one value
    for every row in ``constant_columns``.

    Args:
        column: The column.
        rows: How many rows there are.
        values: How many values the column has.
    """
    return (
        f"The column '{column}' doesn't have one value for each row (values: {values}, rows: {rows}). "
        "Wire it from a node that runs once for each of the same rows."
    )


#: ``Table``, typed as ``Any``. ``_table`` builds a row type when the graph is compiled and writes ``Table[...]`` of
#: it, which a type checker can't follow.
_Table: Any = Table


def _column_inputs(columns: list[str], constant_columns: list[str]) -> dict[str, Any]:
    """Works out the inputs ``table-collect`` adds: one for each new column.

    A name in ``columns`` gets a ``Series[Any]`` input, one value per row. A name in ``constant_columns`` gets
    an ``Any`` input, one value for all of them.

    Raises:
        NodeError: ``column_named_twice`` if a name is given twice, in one list or across the two.
    """
    names = [*columns, *constant_columns]
    twice = [name for name in names if names.count(name) > 1]
    if twice:
        raise NodeError.from_problem(column_named_twice(column=twice[0]))
    per_row = Annotated[
        Series[Any], Param(description="The values of this new column, one for each row.")
    ]
    constant = Annotated[Any, Param(description="The value this new column has in every row.")]
    return {**dict.fromkeys(columns, per_row), **dict.fromkeys(constant_columns, constant)}


def _refuse_taken(new_columns: list[str], columns_of_rows: list[str]) -> None:
    """Checks that no new column has the name of a column the rows already have.

    ``_table`` calls it as the graph is compiled, when the row type names the columns. ``collect`` calls
    it again when the node runs, since a ``Table`` of any columns only shows its columns then.

    Raises:
        NodeError: ``column_taken`` if a new column's name is taken.
    """
    taken = [name for name in new_columns if name in columns_of_rows]
    if taken:
        raise NodeError.from_problem(column_taken(column=taken[0]))


def _table(rows: type, columns: list[str], **added: type) -> dict[str, Any]:
    """Works out the type of the table ``table-collect`` returns: the rows' columns, then the new ones.

    Conductor calls this when the graph is compiled. ``rows`` is the type of what is wired to ``rows``: a
    row type ``R``, from a ``Series[R]``, or a whole ``Table[R]``. ``added`` has the type of what is wired to each
    new column's input.

    Say ``R`` is a ``TypedDict`` ``Contact`` with ``name: str``, and ``greeting`` is in ``columns``, wired from a
    ``str``. The table's rows then have ``name: str`` and ``greeting: str | None``. A ``greeting`` may be ``None``,
    since a row gets ``None`` when ``greet`` wasn't called for it. ``R``'s columns are read with ``type_fields``, so a
    generic row ``Row[int]`` has its type argument filled in, and a column keeps its ``Annotated`` limits. If ``R``
    declares no columns, as for a bare ``Table``, the result is a ``Table`` of any columns.

    Raises:
        NodeError: ``column_taken`` if a new column has the name of a column the rows already have.
    """
    if typing.get_origin(rows) is Table:
        rows = typing.get_args(rows)[0]
    known = type_fields(rows)
    if not known:
        return {"result": Table}
    _refuse_taken(list(added), list(known))
    new = {
        name: arriving | None if name in columns else arriving for name, arriving in added.items()
    }
    return {"result": _Table[TypedDict("Collected", {**known, **new})]}  # type: ignore[operator]  # a row type built as the graph is compiled


@registry.node(
    "table-collect",
    title="Collect into a table",
    description="Puts the rows back into one table, with a new column for each result worked out per row.",
    compute_added_inputs=_column_inputs,
    compute_outputs=_table,
    policy=Policy(costs_nothing=True),
)
def collect(
    rows: Annotated[
        Table, Param(description="The rows to put into the table, such as the ones 'Split' gave.")
    ],
    columns: Annotated[
        list[str],
        Param(
            description="The names of new columns that get a value of their own in each row. Each name adds an input to wire those values to."
        ),
    ] = [],
    constant_columns: Annotated[
        list[str],
        Param(
            description="The names of new columns that get the same value in every row. Each name adds an input for that value."
        ),
    ] = [],
    **values: Any,
) -> dict[str, Any]:
    """Returns the table of ``rows`` with the new columns added after its own.

    The columns of ``columns`` come first, then those of ``constant_columns``. ``values`` has one argument for each
    new column, under its name. For a name in ``columns`` it is a list with one value per row. For a name in
    ``constant_columns`` it is one value. A column wired from a value returned once, the same for every row, goes
    in ``constant_columns``: under ``columns`` it is ``type_mismatch_series_given_one_value`` when the graph is compiled.

    Each new cell keeps its value. ``[1, 2.5]`` becomes ``[1.0, 2.5]``, but a column a table can't keep, such as
    ``[1, "x"]``, fails the call with ``invalid_output``. ``series-collect`` gives such values as a list instead.

    Raises:
        NodeError: ``column_taken`` if a new column has the name of a column the rows already have.
            ``columns_not_aligned`` if a column in ``columns`` doesn't have one value for each row.
    """
    _refuse_taken([*columns, *constant_columns], rows.columns)
    for name in columns:
        count = len(values[name])
        if count != rows.height:
            raise NodeError.from_problem(
                columns_not_aligned(column=name, rows=rows.height, values=count)
            )
    per_row = {name: list(values[name]) for name in columns}
    constant = {name: [values[name]] * rows.height for name in constant_columns}
    return {"result": table_of({**rows.to_dict(), **per_row, **constant})}
