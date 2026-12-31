"""The type a graph record declares for a graph input, and how its text is read.

A graph input is an output whose value a caller gives, and a record may say its type::

    {"type": "int"}
    {"type": "Series[document]"}
    {"type": "Table", "columns": [{"name": "region", "type": "str"}, {"name": "amount", "type": "float | None"}]}

A type is written by its id: ``int``, ``Decimal`` or ``Table`` for one of conductor's own, and for a
host's its class's name, or the id its ``@host_type`` gives. A generic model's is written exactly as ``registry.types``
lists it: ``Box[int]``. Around
it go ``list[...]``, ``Series[...]`` and ``| None``, as in a node's Python signature.

A table's columns are written beside it, as a table's own JSON has them without their values. They are a list, so their
order is kept in a store that sorts the keys of an object.

A record doesn't know the types, as it doesn't know the nodes. So only how the text is written is checked here. Which
type an id names is found when the record is compiled (``graph/declared_type.py``).
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Callable
from typing import Annotated, Any

from pydantic import AfterValidator, Field
from pydantic_core import PydanticCustomError, PydanticKnownError

from conductor._internal.base import ConductorModel, union_of, with_arguments, writable_text
from conductor._internal.problem import conductor_error
from conductor._internal.series import Series
from conductor._internal.types import TYPE_ID

from .node import JSON_ONLY, WRITABLE

#: The start of a type's id, or one of the signs between them. The spaces between them mean nothing.
_WORD = re.compile(rf"{TYPE_ID.pattern}|\S")

_BRACKET = re.compile(r"[\[\]]")

#: The types another one is written inside, as in ``list[int]``.
_AROUND: dict[str, Any] = {"list": list, "Series": Series}

#: The most ``list[...]`` and ``Series[...]`` that may be inside one another. What reads a type calls itself once per
#: level or more, so this leaves most of the 1,000 calls Python allows to the host.
_MOST_NESTED = 20


def _not_a_type(text: str) -> PydanticCustomError:
    return conductor_error(
        "not_a_type",
        "'{text}' isn't written as a type is: a type's id, such as int, or list[...] or Series[...] of a type, with "
        "| None after one that may be None",
        {"text": writable_text(text)},
    )


def _words(text: str) -> list[str]:
    """Splits the text of a type into ids and the signs between them.

    The id of a generic model is one word with its brackets, exactly as it is written: ``box[int]``. Only what is in the
    brackets of a ``list`` or a ``Series`` is a type of its own.

    Raises:
        PydanticCustomError: ``not_a_type`` if the brackets of an id aren't closed.
    """
    words: list[str] = []
    at = 0
    while word := _WORD.search(text, at):
        at = word.end()
        if TYPE_ID.match(word[0]) and word[0] not in _AROUND and text.startswith("[", at):
            at = _after_brackets(text, at)
        words.append(text[word.start() : at])
    return words


def _after_brackets(text: str, start: int) -> int:
    depth = 0
    for bracket in _BRACKET.finditer(text, start):
        depth += 1 if bracket[0] == "[" else -1
        if depth == 0:
            return bracket.end()
    raise _not_a_type(text)


def hint_of(text: str, named: Callable[[str], Any]) -> Any:
    """Returns the type hint that ``text`` writes, such as ``int | None`` for ``"int | None"``.

    Args:
        text: The type.
        named: Returns the type with an id. It is called for each id in the text but the ``list`` and ``Series`` that
            another type is written inside.

    Raises:
        PydanticCustomError: ``not_a_type`` if the text isn't written as a type is.
    """
    words = deque(_words(text))
    if words.count("[") > _MOST_NESTED:
        raise _not_a_type(text)

    def take(*expected: str) -> None:
        for word in expected:
            if not words or words.popleft() != word:
                raise _not_a_type(text)

    def one() -> Any:
        type_id = words.popleft() if words else ""
        if not TYPE_ID.match(type_id):
            raise _not_a_type(text)
        if type_id in _AROUND and words and words[0] == "[":
            take("[")
            hint = with_arguments(_AROUND[type_id], (one(),))
            take("]")
        else:
            hint = named(type_id)
        if words and words[0] == "|":
            take("|", "None")
            hint = union_of((hint, type(None)))
        return hint

    hint = one()
    if words:
        raise _not_a_type(text)
    return hint


def _as_written(text: str) -> str:
    """Checks how the text of a type is written, and returns it with the spaces a Python signature has, so that one type
    is written one way in every record.

    Raises:
        PydanticCustomError: ``not_a_type``.
    """
    hint_of(text, lambda _: Any)
    return "".join(" | " if word == "|" else word for word in _words(text))


def names_a_table(text: str) -> bool:
    """Whether the type that ``text`` writes is a ``Table``, or a ``list`` or ``Series`` of one."""
    ids: list[str] = []
    hint_of(text, ids.append)
    return "Table" in ids


#: The text of a type, as a record declares it.
DeclaredType = Annotated[
    str,
    WRITABLE,
    AfterValidator(_as_written),
    Field(
        description="A type by its id: one of conductor's own, such as str, int, float, bool, date, Decimal, Any or "
        "Table, or one of the registry's. Or list[...] or Series[...] of a type, with | None after one that may be None.",
        examples=["str", "float | None", "list[int]", "Series[str]", "Table"],
    ),
]


class ColumnRecord(ConductorModel):
    """One column of a table that a graph input takes, as in ``{"name": "region", "type": "str"}``.

    Attributes:
        name: The column's name.
        type: The type of its cells, written as a graph input's: ``"str"``, or ``"float | None"`` for a column that
            may have blank cells.
    """

    model_config = ConductorModel.model_config | JSON_ONLY

    name: Annotated[str, WRITABLE]
    type: DeclaredType


def _check_columns(columns: tuple[ColumnRecord, ...]) -> tuple[ColumnRecord, ...]:
    """Checks that a table has columns, and that no two of them have one name.

    Raises:
        PydanticKnownError: ``too_short`` if there are no columns.
        PydanticCustomError: ``repeated_column``.
    """
    if not columns:
        raise PydanticKnownError(
            "too_short", {"field_type": "Tuple", "min_length": 1, "actual_length": 0}
        )
    seen: set[str] = set()
    for column in columns:
        if column.name in seen:
            raise conductor_error(
                "repeated_column", "the column '{column}' is listed twice", {"column": column.name}
            )
        seen.add(column.name)
    return columns


#: The columns of a table, in order. At least one: a table of any columns is one with no ``columns``.
DeclaredColumns = Annotated[
    tuple[ColumnRecord, ...],
    AfterValidator(_check_columns),
    Field(json_schema_extra={"minItems": 1}),
]
