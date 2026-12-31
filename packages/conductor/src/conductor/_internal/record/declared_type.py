"""The type a graph record declares for a graph input, and how its text is read.

A graph input is an output whose value a caller gives, and a record may say its type::

    {"type": "int"}
    {"type": "Series[str]"}
    {"type": "Table", "columns": [{"name": "region", "type": "str"}, {"name": "amount", "type": "float | None"}]}

A type is written as in a node's Python signature, of a few names (``NAMES``), ``list[...]``, ``Series[...]``, ``Table``
and ``| None``. A table's columns are written beside it, as a table's own JSON has them without their values. They are
a list, so their order is kept in a store that sorts the keys of an object.
"""

from __future__ import annotations

import re
from collections import deque
from typing import Annotated, Any, TypedDict
from weakref import WeakValueDictionary

from pydantic import AfterValidator, Field
from pydantic_core import PydanticCustomError, PydanticKnownError

from conductor._internal.base import ConductorModel, union_of, with_arguments, writable_text
from conductor._internal.port import Port
from conductor._internal.problem import NodeDeclarationError, conductor_error, in_conductors_words
from conductor._internal.series import Series
from conductor._internal.table import CELLS, Table
from conductor._internal.utils import comma_separated

from .node import JSON_ONLY, WRITABLE

#: The names a type is written with, each with the type it is: those a table's JSON has for its cells, and ``Any``.
NAMES: dict[str, Any] = {**{kind.__name__: kind for kind in CELLS}, "Any": Any}

#: One word of a type's text, or one of the signs between them. The spaces between them mean nothing.
_WORD = re.compile(r"\w+|\S")

#: The most ``list[...]`` and ``Series[...]`` that may be inside one another. What reads a type calls itself once per
#: level or more, so this leaves most of the 1,000 calls Python allows to the host.
_MOST_NESTED = 20

#: A table's columns, each its name and its type's text.
_Columns = tuple[tuple[str, str], ...]

#: The row type of each table, by its columns, for as long as something holds the type.
_ROWS: WeakValueDictionary[_Columns, type] = WeakValueDictionary()


def _not_a_type(text: str) -> PydanticCustomError:
    """Returns the error of a text that is no type a record can declare. It names the ones there are."""
    return conductor_error(
        "not_a_type",
        "'{text}' isn't a type a graph record can declare. It is one of {names}, or list[...] or "
        "Series[...] of one, with | None after one that may be None",
        {"text": writable_text(text), "names": comma_separated([*NAMES, "Table"])},
    )


def hint_of(text: str, columns: _Columns | None = None) -> Any:
    """Returns the type hint that ``text`` writes, such as ``int | None`` for ``"int | None"``.

    Args:
        text: The type.
        columns: The columns of the ``Table`` the text names, wherever it stands in it. ``None`` for a bare ``Table``.

    Raises:
        PydanticCustomError: ``not_a_type`` if the text writes no type.
    """
    words = deque(_WORD.findall(text))
    if words.count("[") > _MOST_NESTED:
        raise _not_a_type(text)

    def take(*expected: str) -> None:
        for word in expected:
            if not words or words.popleft() != word:
                raise _not_a_type(text)

    def one() -> Any:
        name = words.popleft() if words else ""
        hint: Any
        if name in ("list", "Series"):
            take("[")
            generic: Any = list if name == "list" else Series
            hint = with_arguments(generic, (one(),))
            take("]")
        elif name == "Table":
            hint = Table if columns is None else with_arguments(Table, (_row_of(columns),))
        elif name in NAMES:
            hint = NAMES[name]
        else:
            raise _not_a_type(text)
        if words and words[0] == "|":
            take("|", "None")
            hint = union_of((hint, type(None)))
        return hint

    hint = one()
    if words:
        raise _not_a_type(text)
    return hint


def _row_of(columns: _Columns) -> Any:
    """Returns the row type of a table with ``columns``.

    Its name says its columns, since a call is reused by the names of the classes in its node's types. The same columns
    give the same type while anything holds it, so two graph inputs with the same columns have one row type.
    """
    if (made := _ROWS.get(columns)) is not None:
        return made
    written = ", ".join(f"{name}: {text}" for name, text in columns)
    row: Any = TypedDict(f"Row[{written}]", {name: hint_of(text) for name, text in columns})  # type: ignore[misc]
    row.__module__ = "conductor"
    return _ROWS.setdefault(columns, row)


def check_declared(hint: Any) -> None:
    """Refuses a type a record declares that a node couldn't.

    Raises:
        PydanticCustomError: The code and the message ``@node`` refuses the type with, such as ``nested_series``.
    """
    try:
        Port("type", hint, is_output=False).whole.check_declared()
    except NodeDeclarationError as error:
        raise in_conductors_words(
            error.problems[0].type, error.problems[0].msg.rstrip(".")
        ) from None


def _as_written(text: str) -> str:
    """Checks the text of a type, and returns it with the spaces a Python signature has, so that one type is written one
    way in every record.

    Raises:
        PydanticCustomError: ``not_a_type``.
    """
    hint_of(text)
    return "".join(_WORD.findall(text)).replace("|", " | ")


#: The text of a type, as a record declares it.
DeclaredType = Annotated[
    str,
    AfterValidator(_as_written),
    Field(
        description="A type written as in a Python signature: "
        f"{comma_separated([*NAMES, 'Table'])}, or list[...] or Series[...] of a type, with | None after one that may "
        "be None.",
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
