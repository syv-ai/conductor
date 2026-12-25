"""Whether a table inside a value that was read from its JSON lost what a cell of it was.

Such a value is written as JSON, where a date is text, and a column that names no type keeps the text. Pydantic knows
which tables it read, and by which row type: each table says so as it is read (``TablesRead``). So the value read says
where they are, whatever unions, aliases and checks its type has, and ``check_tables_inside`` looks at what was given in
the same place.

A host's own check, or a class with a core schema of its own, may put a table where nothing was given. Then no place
says what a cell was, and a table is refused only if it holds the very text that something given there became.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import is_dataclass
from enum import Enum
from types import FunctionType, ModuleType
from typing import Any, cast

import polars as pl
from pydantic import BaseModel, RootModel, ValidationError
from pydantic_core import PydanticCustomError, PydanticSerializationError

from conductor._internal.base import JSON_LEAVES, Loc, plain_json
from conductor._internal.problem import no_json_form

from .type import json_by_its_class


class TablesRead(dict[str, Any]):
    """The pydantic context of a value read from its JSON, in which each table read leaves its check of what was given.

    It is an empty dict, so a host's own check that asks for its context finds none.
    """

    def __init__(self) -> None:
        super().__init__()
        self._checks: dict[int, tuple[pl.DataFrame, Callable[[Any], bool]]] = {}

    def add(self, frame: pl.DataFrame, check: Callable[[Any], bool]) -> None:
        """Keeps ``check`` for ``frame``, which was read. It refuses a table given for the frame with
        ``PydanticCustomError``, and returns ``False`` for a value that is no table."""
        self._checks[id(frame)] = (frame, check)

    def check_of(self, frame: pl.DataFrame) -> Callable[[Any], bool] | None:
        """Returns the check of ``frame``, or ``None`` for one that no table read, such as one a host's check made."""
        kept = self._checks.get(id(frame))
        return None if kept is None else kept[1]


def check_tables_inside(title: str, given: Any, read: Any, tables: TablesRead) -> None:
    """Refuses ``given`` if a table in ``read``, which was read from its JSON, has a cell that was another value.

    Raises:
        ValidationError: ``table_cell_not_kept`` or ``no_json_form``, at the first such table, titled ``title``.
    """
    for loc, frame, part, in_place in _tables_beside(read, given, True, frozenset()):
        check = tables.check_of(frame) if in_place else None
        try:
            if not frame.height or (check is not None and check(part)):
                continue
            if _holds_a_text_made_from(part, frame):
                raise no_json_form(
                    "a table in it holds what a check made of a value JSON has no kind for, such as a date, or of an"
                    " iterator's: give that value as text, and an iterator's as a list"
                )
        except PydanticCustomError as refused:
            raise ValidationError.from_exception_data(
                title, [{"type": refused, "loc": loc, "input": given}]
            ) from None


def _tables_beside(
    read: Any, given: Any, in_place: bool, walked: frozenset[int]
) -> Iterator[tuple[Loc, pl.DataFrame, Any, bool]]:
    """Yields each table in ``read``, at any depth: its place, itself, and what was given there.

    ``in_place`` says whether ``given`` was given in the place of ``read``. If not, it is what holds everything that
    was given for ``read``.
    """
    if isinstance(read, pl.DataFrame):
        yield (), read, _without_root(given), in_place
        return
    if id(read) in walked:
        return
    walked |= {id(read)}
    if isinstance(read, RootModel):
        yield from _tables_beside(read.root, given, in_place, walked)
        return
    parts = _parts(read)
    if not parts:
        return
    beside, rest = _given_beside(_without_root(given), list(parts)) if in_place else ({}, given)
    for key, part in parts.items():
        there = key in beside
        inside = _tables_beside(part, beside[key] if there else rest, there, walked)
        yield from (
            ((key if isinstance(key, int) else _key_text(key), *loc), *found)
            for loc, *found in inside
        )  # type: ignore[misc]


def _given_beside(given: Any, keys: list[Any]) -> tuple[dict[Any, Any], Any]:
    """Returns what was given for each of ``keys``, the places in a value that was read, and the rest of ``given``."""
    if isinstance(given, str | bytes | Iterator) or given is None:
        return {}, given
    if not isinstance(given, Mapping) and _is_list(given):
        items = list(given)
        # a check of the host's may have left an item out, or put one in
        return (dict(zip(keys, items, strict=True)), ()) if len(items) == len(keys) else ({}, items)
    parts = _parts(given)
    if not parts:
        return {}, given
    by_text = {_key_text(key): key for key in parts}
    beside = {key: parts.pop(by_text[text]) for key in keys if (text := _key_text(key)) in by_text}
    return beside, parts


def _parts(value: Any) -> dict[Any, Any]:
    """Returns each value directly inside ``value``, by its key, its index or its field's name: of a mapping, a list, a
    model, a dataclass, a named tuple and any other object with attributes."""
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, tuple) and (names := getattr(value, "_fields", None)):
        return dict(zip(names, value, strict=True))
    if isinstance(value, BaseModel):
        return dict(value)
    if _is_list(value):
        return dict(enumerate(value))
    if type(value) in JSON_LEAVES or isinstance(value, type | ModuleType | FunctionType):
        return {}
    slots = [
        name
        for cls in type(value).__mro__
        for name in _as_names(cls.__dict__.get("__slots__", ()))
        if hasattr(value, name)
    ]
    return {**getattr(value, "__dict__", {}), **{name: getattr(value, name) for name in slots}}


def _as_names(slots: Any) -> Iterable[str]:
    """Returns the names a class's ``__slots__`` holds, which may be one text."""
    return (slots,) if isinstance(slots, str) else slots


def _is_list(value: Any) -> bool:
    """Whether ``value`` holds items in order, such as a list or a deque, and isn't a model, which gives its fields."""
    return isinstance(value, Iterable) and not isinstance(
        value, str | bytes | Iterator | Mapping | BaseModel | pl.DataFrame
    )


def _without_root(given: Any) -> Any:
    """Returns ``given``, or what a pydantic ``RootModel`` holds, which is what its JSON is."""
    while isinstance(given, RootModel):
        given = given.root
    return given


def _key_text(key: Any) -> str:
    """Returns a key as the text it is in JSON, by which a key that was read is found among those given."""
    if isinstance(key, str):
        return key
    try:
        written = plain_json({key: None})
    except PydanticSerializationError:
        return str(key)
    return str(next(iter(cast("dict[str, None]", written))))


def _holds_a_text_made_from(given: Any, frame: pl.DataFrame) -> bool:
    """Whether a cell of ``frame`` is, or holds, the text a value in ``given`` became as JSON. What an iterator gave
    isn't known any more, so a table made of one always does."""
    made = set(_texts_made(given, frozenset()))
    return None in made or not made.isdisjoint(_texts(frame.to_dicts()) if made else ())


def _texts_made(given: Any, walked: frozenset[int]) -> Iterator[str | None]:
    """Yields the text each value in ``given`` that is no text becomes as JSON, and ``None`` for an iterator."""
    if isinstance(given, Enum):
        given = given.value
    if given is None or isinstance(given, str | int | float | pl.DataFrame) or id(given) in walked:
        return
    if isinstance(given, Iterator):
        yield None
    elif isinstance(given, Mapping | BaseModel) or _is_list(given) or is_dataclass(given):
        for part in _parts(given).values():
            yield from _texts_made(part, walked | {id(given)})
    else:
        with contextlib.suppress(PydanticSerializationError, PydanticCustomError):
            text = plain_json(given, fallback=json_by_its_class)
            if isinstance(text, str):
                yield text


def _texts(cell: Any) -> Iterator[str]:
    """Yields each text in ``cell``, as polars gives one, at any depth."""
    if isinstance(cell, str):
        yield cell
    elif isinstance(cell, dict | list):
        for part in cell.values() if isinstance(cell, dict) else cell:
            yield from _texts(part)
