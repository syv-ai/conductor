"""Nodes for JSON: ``json-parse``, ``json-stringify`` and ``json-get``.

A JSON value here is pydantic's ``JsonValue``: a text, number, yes or no, ``None``, or a list or dict of those.

A float that isn't finite has no JSON form. Python's ``json`` reads ``NaN``, ``Infinity`` and ``-Infinity``, reads
a number too large for a float, such as ``1e999``, as ``inf``, and writes ``inf`` and ``nan`` back. And Python neither
reads nor writes a whole number of more than 4,300 digits. These nodes refuse all of them: ``json-parse`` with
``number_unreadable``, ``json-stringify`` with ``number_unwritable``.
"""

import json
import math
import re
from json import JSONDecodeError
from typing import Annotated, NoReturn

from conductor import NodeError, NodeRegistry, Param, Policy, ProblemCatalogue
from conductor.widgets import Textarea
from pydantic import JsonValue

registry = NodeRegistry(category="json")

#: The kinds of problem the JSON nodes fail with.
PROBLEMS = ProblemCatalogue()

#: How much of a number that can't be read its problem quotes: enough to find it by. It can have thousands of digits.
_QUOTED = 40


@PROBLEMS.problem
def not_json(*, reason: str, position: int) -> str:
    """``json-parse`` got a text that isn't JSON, such as ``{``.

    To fix it, give it JSON text. ``ctx.position`` says where the text stops being JSON.

    Args:
        reason: Why the text isn't JSON, as Python's ``json`` says it.
        position: The character the text stops being JSON at, counted from 0.
    """
    return f"The text is not JSON: {reason.rstrip('.')}, at character {position}."


@PROBLEMS.problem
def number_unreadable(*, number: str) -> str:
    """``json-parse`` got a text with a number it can't read: ``NaN``, ``Infinity``, ``-Infinity`` or one too large.

    JSON has no number that isn't finite, so ``NaN`` and ``Infinity`` are refused, though Python's ``json`` reads
    them. A number too large for a float, such as ``1e999``, would be read as ``inf``. And Python doesn't read a whole
    number of more than 4,300 digits.

    To fix it, write the number as a text in the JSON, such as ``"NaN"``.

    Args:
        number: The number, as the text writes it. Only its first 40 characters, then ``...``, if it is longer.
    """
    return (
        f"The number {number} in the text can't be read: only a finite number that isn't too large can. Write it as a "
        "text instead, in quotes."
    )


@PROBLEMS.problem
def number_unwritable() -> str:
    """``json-stringify`` got a value that holds a number it can't write: ``nan``, ``inf`` or one too large.

    JSON has no number for ``nan`` and ``inf``. A ``math-multiply`` result too large for a float is ``inf``. And Python
    doesn't write a whole number of more than 4,300 digits.

    To fix it, change the node that made the value.
    """
    return (
        "The value can't be written as JSON: it holds NaN, Infinity or a whole number with too many digits. Change the "
        "node that made it."
    )


@PROBLEMS.problem
def not_one_value(*, path: str, value_type: str) -> str:
    """``json-get`` found a list or an object at its path, and it gives one text, number or yes or no.

    It is found when the node runs.

    To fix it, write a path to a value inside the list or the object, such as ``items.0.id``.

    Args:
        path: The path the node was given.
        value_type: The class name of what is there, ``list`` or ``dict``.
    """
    return (
        f"The path '{path}' leads to a {value_type}, not to one text, number or yes or no. Write a path to a value "
        "inside it."
    )


@registry.node(
    "json-parse",
    title="Read JSON",
    description="Reads JSON text into a value. Text that isn't JSON is an error.",
    policy=Policy(costs_nothing=True),
)
def parse(
    text: Annotated[
        str,
        Param(
            title="JSON text",
            widget=Textarea(),
            description='The JSON to read, such as {"name": "Ida"}.',
        ),
    ],
) -> Annotated[JsonValue, Param(title="Parsed")]:
    """Turns JSON text into a value.

    Raises:
        NodeError: ``not_json`` if the text isn't JSON. ``number_unreadable`` if it has ``NaN``, ``Infinity`` or
            ``-Infinity``, a number too large for a float, such as ``1e999``, or a whole number of more than 4,300
            digits.
    """
    try:
        parsed: JsonValue = json.loads(text, parse_constant=_unreadable, parse_float=_finite)
    except JSONDecodeError as error:
        raise NodeError.from_problem(not_json(reason=error.msg, position=error.pos)) from None
    # json.loads raises a plain ValueError for a whole number of too many digits, and doesn't say which. Reading the
    # text once more finds it, so a text that can be read never pays for the search.
    except ValueError:
        parsed = json.loads(text, parse_constant=_unreadable, parse_float=_finite, parse_int=_whole)
    return parsed


def _unreadable(number: str) -> NoReturn:
    """Refuses a number of the text, which ``json.loads`` calls this with for ``NaN``, ``Infinity`` and ``-Infinity``.

    Raises:
        NodeError: ``number_unreadable``, always.
    """
    quoted = number if len(number) <= _QUOTED else f"{number[:_QUOTED]}..."
    raise NodeError.from_problem(number_unreadable(number=quoted)) from None


def _finite(number: str) -> float:
    """Reads a number with a fraction or an exponent, which ``json.loads`` calls this with, as a float.

    Raises:
        NodeError: ``number_unreadable`` if the number is too large for a float, such as ``1e999``.
    """
    read = float(number)
    return read if math.isfinite(read) else _unreadable(number)


def _whole(number: str) -> int:
    """Reads a whole number, which ``json.loads`` calls this with.

    Raises:
        NodeError: ``number_unreadable`` if the number has more digits than Python reads.
    """
    try:
        return int(number)
    except ValueError:
        _unreadable(number)


@registry.node(
    "json-stringify",
    title="Write JSON",
    description="Writes a value out as JSON text.",
    policy=Policy(costs_nothing=True),
)
def stringify(
    value: JsonValue,
    indent: Annotated[
        int,
        Param(
            ge=0,
            le=8,
            description="How many spaces to indent each level by, from 0 to 8. 0 writes everything on one line.",
        ),
    ] = 0,
    sort_keys: Annotated[
        bool,
        Param(
            description="Whether to sort the names in each object. Otherwise they keep their order."
        ),
    ] = False,
) -> Annotated[str, Param(title="JSON")]:
    """Writes a value out as JSON text, all on one line unless ``indent`` is set.

    Raises:
        NodeError: ``number_unwritable`` if the value holds a number that isn't finite, such as a ``math-multiply``
            result too large for a float, or a whole number of more than 4,300 digits.
    """
    # A list that holds itself, which only a direct call can give, would be a ValueError too. Without the check for one
    # it is a RecursionError, so a ValueError is always about a number.
    try:
        return json.dumps(
            value,
            indent=indent or None,
            sort_keys=sort_keys,
            allow_nan=False,
            check_circular=False,
        )
    except ValueError:
        raise NodeError.from_problem(number_unwritable()) from None


@registry.node(
    "json-get",
    title="Get from JSON",
    description="Picks one text, number or yes or no out of JSON by its path, such as user.name. It gives null when nothing is there.",
    policy=Policy(costs_nothing=True),
)
def get_path(
    value: Annotated[
        JsonValue,
        Param(
            description="The JSON to look in, as a value. Read JSON text into one with 'Read JSON' first."
        ),
    ],
    path: Annotated[
        str,
        Param(
            description="The names that lead to the value, with a dot between them, such as user.name. A number picks an item of a list: 0 is the first and -1 the last. Left blank, it is the JSON itself."
        ),
    ],
) -> Annotated[str | int | float | bool | None, Param(title="Extracted")]:
    """Picks one text, number or yes or no out of a JSON value by a dotted path, such as ``user.name`` or
    ``items.0.id``.

    A number picks an item from a list, and ``-1`` is the last one. An empty path is the JSON value itself. If
    nothing is at the path, the node returns ``None``, which is JSON's null.

    Each part between the dots is a key exactly as written, spaces included, so ``" a"`` finds the key ``" a"``.
    A key with a dot in it can't be reached, since the dot always splits the path.

    Raises:
        NodeError: ``not_one_value`` if a list or an object is at the path.
    """
    current = value
    for segment in path.split(".") if path else ():
        if isinstance(current, dict):
            current = current.get(segment)
        elif (
            isinstance(current, list)
            and re.fullmatch(r"-?[0-9]+", segment)
            and -len(current) <= int(segment) < len(current)
        ):
            current = current[int(segment)]
        else:
            return None
    if isinstance(current, dict | list):
        raise NodeError.from_problem(not_one_value(path=path, value_type=type(current).__name__))
    return current
