"""Whether a table inside a value that was read from its JSON lost what a cell of it was.

Such a value is written as JSON, where a date is text, and a column that names no type keeps the text. So the value that
was read is looked at beside the one that was given, place by place. A cell is refused only where it is known to have
changed: it was given as something else, and what stands in its place is the very text that is as JSON. A table that
isn't in the place it was given in, or whose rows or columns aren't, is taken as it was read. A check of the host's may
have made it.
"""

from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Iterator
from enum import Enum
from typing import Any

import polars as pl
from pydantic import ValidationError
from pydantic_core import PydanticCustomError, PydanticSerializationError

from conductor._internal.base import JSON_LEAVES, Loc, fields_of, plain_json, without_root
from conductor._internal.problem import cell_became_text

from .type import json_by_its_class


def check_tables_inside(title: str, given: Any, read: Any) -> None:
    """Refuses ``given`` if a table in ``read``, which was read from its JSON, has a cell that became its text.

    Raises:
        ValidationError: ``table_cell_not_kept``, at the first such table, titled ``title``.
    """
    for loc, frame, table in _tables_beside(read, given):
        if (changed := _cell_that_became_text(frame, table)) is not None:
            refused = cell_became_text(*changed)
            raise ValidationError.from_exception_data(
                title, [{"type": refused, "loc": loc, "input": given}]
            )


def _tables_beside(read: Any, given: Any) -> Iterator[tuple[Loc, pl.DataFrame, Any]]:
    """Yields each table in ``read``, at any depth, with its place and what was given in that place."""
    read = without_root(read)
    if isinstance(read, pl.DataFrame):
        yield (), read, given
        return
    for step, part, part_given in _parts_beside(read, given):
        if type(part) in JSON_LEAVES:
            continue
        for loc, frame, table in _tables_beside(part, part_given):
            yield (step, *loc), frame, table


def _parts_beside(read: Any, given: Any) -> Iterator[tuple[int | str, Any, Any]]:
    """Yields each value directly inside ``read`` that has one in its place in ``given``, with the place and that value.

    An item is found by its index, if there are as many, and a field or a key by its text in JSON.
    """
    read_items, given_items = _items_of(read), _items_of(given)
    if read_items is not None and given_items is not None:
        if len(read_items) == len(given_items):
            for index, (part, part_given) in enumerate(zip(read_items, given_items, strict=True)):
                yield index, part, part_given
        return
    read_fields = _fields_by_text(read)
    given_fields = _fields_by_text(given) if read_fields else {}
    for name, part in read_fields.items():
        if name in given_fields:
            yield name, part, given_fields[name]


def _items_of(value: Any) -> list[Any] | None:
    """Returns the items of a list, a tuple, which is a list in JSON even if it is a named one, or a deque, or ``None``
    for any other value."""
    value = without_root(value)
    return list(value) if isinstance(value, list | tuple | deque) else None


def _fields_by_text(value: Any) -> dict[str, Any]:
    """Returns the fields of a value (``fields_of``) by the text each name is as JSON, or none for a value without."""
    try:
        fields = fields_of(value) or {}
    except Exception:  # noqa: BLE001  a host's own class, whose instance may lack a field it declares
        return {}
    if all(type(name) is str for name in fields):
        return fields
    return {_as_text(name): part for name, part in fields.items()}


def _as_text(key: Any) -> str:
    """Returns a dict's key as the text it is in JSON."""
    if type(key) in (str, int):
        return str(key)
    try:
        (text,) = dict(plain_json({key: None}))  # type: ignore[arg-type]  # a dict of one key
    except PydanticSerializationError:
        return str(key)
    return text


def _cell_that_became_text(frame: pl.DataFrame, table: Any) -> tuple[str, str] | None:
    """Returns the first column of ``frame`` with a cell that became its text, and the class of what was given for the
    cell, or ``None``. ``table`` is what was given for the frame."""
    columns = _cells_by_column(table)
    for name, dtype in frame.schema.items():
        cells = columns.get(name, [])
        # a column of any other type holds no text
        if not (dtype == pl.String or dtype.is_nested()) or len(cells) != frame.height:
            continue
        if set(map(type, cells)) <= JSON_LEAVES:
            continue
        for cell, kept in zip(cells, frame[name].to_list(), strict=True):
            if (kind := _became_text(cell, kept)) is not None:
                return name, kind
    return None


def _cells_by_column(table: Any) -> dict[str, list[Any]]:
    """Returns the cells of a table given as rows or as conductor's JSON, by column, or none for any other value."""
    if (rows := _items_of(table)) is not None:
        fields = [_fields_by_text(row) for row in rows]
        return {
            name: [row.get(name) for row in fields]
            for name in dict.fromkeys(itertools.chain(*fields))
        }
    written = [
        _fields_by_text(column) for column in _items_of(_fields_by_text(table).get("columns")) or []
    ]
    return {
        column["name"]: _items_of(column.get("values")) or []
        for column in written
        if isinstance(column.get("name"), str)
    }


def _became_text(given: Any, kept: Any) -> str | None:
    """Returns the class of the first value in ``given``, a cell, that stands in ``kept`` as its text, or ``None``."""
    if not isinstance(kept, str):
        inside = (_became_text(part, held) for _, held, part in _parts_beside(kept, given))
        return next((kind for kind in inside if kind is not None), None)
    given = without_root(given)
    while isinstance(given, Enum):
        given = given.value
    if given is None or isinstance(given, str | int | float):
        return None
    try:
        text = plain_json(given, fallback=json_by_its_class)
    except (PydanticSerializationError, PydanticCustomError):
        return None
    return type(given).__name__ if text == kept else None
