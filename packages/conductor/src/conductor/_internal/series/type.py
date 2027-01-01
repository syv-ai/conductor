"""``Series[T]``, the hint a node author writes, and ``SeriesType``, how conductor reads that hint.

``Series`` itself does very little. It exists so pydantic can find the Series' schema, which ``read.py`` builds.
``SeriesType`` is the ``Type`` subclass for a Series: it gives the type of one item, the Series' id, and how a run
stores what a node returned for it.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Annotated, Any, get_args, get_origin

import polars as pl
from pydantic import Discriminator, GetCoreSchemaHandler, GetPydanticSchema, Tag
from pydantic_core import CoreSchema, core_schema

from conductor._internal.base import Loc, annotated, union_of, with_arguments
from conductor._internal.table import Table, is_bare_table_row, table_and_cells_schema
from conductor._internal.types import (
    Choice,
    Param,
    Type,
    Walked,
    is_typed_dict,
    split_hint,
    union_members,
)

from .read import series_schema
from .stored import SeriesItems, SeriesRows


def _stored_form(value: Any) -> str:
    """Says which form a stored Series of rows is in, by its class or its saved JSON's shape: a list is its items,
    and anything else a table."""
    return SeriesItems.__name__ if isinstance(value, list) else SeriesRows.__name__


class _Series[T]:
    """A list of values that a graph works through one item at a time.

    A node that returns ``Series[str]`` gives a list of strings. A node wired to it that takes a plain ``str`` is
    then called once for each item. A node that takes ``Series[str]`` gets the whole list at once. Either way, the
    node sees a plain ``list``, and so does a type checker.
    """

    # Named as a host imports it. The hash that decides whether a call can be reused includes this name, so it
    # must not change when an internal file moves.
    __module__, __qualname__ = "conductor", "Series"

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        """Returns the pydantic schema of ``Series[T]``, which ``read.py`` builds."""
        return series_schema(source, handler)


if TYPE_CHECKING:  # a type checker sees a Series as the list a node gets
    type Series[T] = list[T]
else:
    Series = _Series


def _with_items(series: Any, item: Any) -> Any:
    """Returns the bare hint ``series``, a ``Series`` with or without ``| None``, with items of the type ``item``."""
    return union_of(
        option if option is type(None) else with_arguments(get_origin(option) or option, (item,))
        for option in union_members(series)
    )


class SeriesType(Type, of=_Series):
    """The ``Type`` of a ``Series[T]`` hint, with or without ``| None``.

    Everything in a Series' ``Annotated`` is for its items: limits, choices, a title and any other metadata, such as
    a validator. So ``Annotated[Series[int], Param(ge=0)]`` is read as ``Series[Annotated[int, Param(ge=0)]]``: each
    item is at least 0.
    """

    @functools.cached_property
    def item(self) -> Type:
        """The type of one item, ``T``, with the Series' own metadata on it.

        The item's hint is read as written, so a type variable in it is kept for a graph to fill in. The item's own
        metadata comes first and the Series' after it, so the Series' wins where both set one thing, as pydantic's
        last one does.
        """
        bare, param, others = split_hint(self.hint)
        on_items = (*others, *([] if param == Param() else [param]))
        (series,) = (option for option in union_members(bare) if option is not type(None))
        item = (get_args(series) or (Any,))[0]
        return Type(annotated(item, *on_items))

    @functools.cached_property
    def _parts(self) -> tuple[Any, Param, tuple[Any, ...]]:
        """The closed hint taken apart as ``Type._parts`` does, with the Series' own metadata on its items
        (``item``)."""
        bare, param, others = split_hint(self.closed)
        if not others and param == Param():
            return bare, param, others
        return _with_items(bare, self.item.closed), Param(), ()

    def narrowed(self, choices: tuple[Choice, ...]) -> Type:
        """Returns this type with its items limited to ``choices``, as ``Type.narrowed`` says of one value."""
        return Type(_with_items(self.bare, self.item.narrowed(choices).hint))

    def _check_own_arguments(self) -> None:
        """Refuses the items' choices if they can't be read, as ``Type._check_own_arguments`` says.

        A ``Literal``'s values and an enum's members are read here; a ``Param``'s choices are read by every check
        on the items when ``Type.check_declared`` walks the Series' schema.
        """
        self.item.choices  # noqa: B018

    @functools.cached_property
    def _named(self) -> tuple[str, str, tuple[type, ...]]:
        """The Series' id, its title and the classes it names.

        The id is ``Series[int]``, or just ``Series`` when the items are ``Any``. The title is always ``Series``. The
        classes are the ones the item type names.
        """
        return (
            ("Series" if self.item.closed is Any else f"Series[{self.item.text}]"),
            "Series",
            self.item.classes,
        )

    @functools.cached_property
    def _table(self) -> Type | None:
        """The table type a node may return a frame as, for a Series of rows.

        A node that returns ``Series[Row]``, where ``Row`` is a ``TypedDict``, may return a ``polars.DataFrame``
        instead of a list of dicts. That frame is checked as a ``Table[Row]``. The same goes for a Series whose
        item is the row of a bare ``Table`` (``is_bare_table_row``), such as ``Series[dict]``: its frame is checked
        as a table with any columns. This is ``None`` for any other items, such as ``str`` or ``dict[str, int]``,
        and for rows with limits or choices.
        """
        item = self.item
        if item.limited or not (is_bare_table_row(item.bare) or is_typed_dict(item.bare)):
            return None
        table: Any = Table
        return Type(with_arguments(table, (item.bare,)))

    @functools.cached_property
    def stored_hint(self) -> Any:
        """The type hint a saved run uses to write and read back a stored Series of this type.

        It is ``SeriesItems[T | None]``. For a Series of rows ``R`` it is ``SeriesItems[R | None] | SeriesRows[R]``,
        since the node may have returned either a list or a frame. The saved JSON's shape picks the form: a list is
        the items, and anything else the table, so a saved table that no longer fits its rows reports the table's own
        fault, such as the column a cell is refused in, rather than that it isn't a list.
        """
        items: Any = SeriesItems
        stored = with_arguments(items, (union_of((self.item.closed, type(None))),))
        if self._table is None:
            return stored
        rows: Any = SeriesRows
        stored_rows = with_arguments(rows, (self.item.bare,))
        return annotated(
            union_of(
                (
                    annotated(stored, Tag(SeriesItems.__name__)),
                    annotated(stored_rows, Tag(SeriesRows.__name__)),
                )
            ),
            Discriminator(_stored_form),
        )

    @functools.cached_property
    def returned_schema(self) -> CoreSchema:
        """The schema that checks what a node returned for the Series, and converts it to how a run stores it.

        For ``Series[str]``, the return ``["a", "b"]`` becomes ``SeriesItems(["a", "b"])``. For ``Series[Row]``,
        where ``Row`` is a ``TypedDict``, a frame is checked as a ``Table[Row]`` and becomes a ``SeriesRows``, with the cells the check read. Anything
        else becomes a ``SeriesItems``.

        The class of the value picks the form. Pydantic puts the form's name first in an error's ``loc``, as in
        ``("SeriesRows", ...)``, and ``_walked`` uses that name to follow the rest of the ``loc``.
        """

        def as_items(items: list[Any] | None) -> SeriesItems | None:
            # a node may return None for a ``Series[T] | None``
            return items if items is None else SeriesItems(items)

        if self._table is None:
            return core_schema.no_info_after_validator_function(as_items, self.schema)

        def form_of(value: Any) -> str:
            return SeriesRows.__name__ if isinstance(value, pl.DataFrame) else SeriesItems.__name__

        def both_forms(_: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
            return core_schema.tagged_union_schema(
                {
                    SeriesItems.__name__: core_schema.no_info_after_validator_function(
                        as_items, handler.generate_schema(self.carried)
                    ),
                    SeriesRows.__name__: core_schema.no_info_after_validator_function(
                        lambda read: SeriesRows(*read),
                        table_and_cells_schema(table.carried, handler),
                    ),
                },
                discriminator=form_of,
            )

        # Both forms are built in one build, so the row and each class in its cells get one schema, which both use.
        # Pydantic names a class's schema by a ref that doesn't say the config it was built under, and refuses one
        # ref declared twice. The build goes through Type, so it is made under conductor's own config as every
        # type's is; the type is Any because the hook makes the whole schema.
        table = self._table
        return Type(Annotated[Any, GetPydanticSchema(both_forms)]).schema

    def _walked(self, steps: Loc) -> Walked | None:
        """Follows the first step of a pydantic error's ``loc``, as ``Type._walked`` does.

        For a Series of rows, the first step can be the name of a stored form, which ``returned_schema`` adds.
        That step is dropped from the ``loc``. ``"SeriesItems"`` leads to this type, and ``"SeriesRows"`` to the table
        type of the rows.
        """
        step, *left = steps
        if self._table is not None:
            if step == SeriesItems.__name__:
                return Walked(self, (), None, tuple(left))
            if step == SeriesRows.__name__:
                return Walked(self._table, (), None, tuple(left))
        return super()._walked(steps)
