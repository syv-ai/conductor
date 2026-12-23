"""Nodes for JSON: ``json-parse``, ``json-stringify`` and ``json-get``.

A JSON value here is pydantic's ``JsonValue``: a text, number, yes or no, ``None``, or a list or dict of those.

A float that isn't finite has no JSON form. Python's ``json`` reads ``NaN``, ``Infinity`` and ``-Infinity``, reads
a number too large for a float, such as ``1e999``, as ``inf``, and writes ``inf`` and ``nan`` back. These nodes
refuse all of them with ``not_json``.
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

#: The numbers Python's ``json`` reads that JSON doesn't have.
_CONSTANTS = ("NaN", "Infinity", "-Infinity")


@PROBLEMS.problem
def not_json(
    *, reason: str | None = None, position: int | None = None, number: str | None = None
) -> str:
    """``json-parse`` got a text that isn't JSON, or ``json-stringify`` a value JSON can't write.

    JSON has no number that isn't finite. So ``json-parse`` refuses ``NaN``, ``Infinity`` and ``-Infinity``, and a
    number too large for a float, such as ``1e999``, which Python would read as ``inf``. ``json-stringify`` refuses a
    value that holds ``inf`` or ``nan``, such as a ``math-multiply`` result too large for a float.

    It has five wordings, and the keys in ``ctx`` say which:

    - ``reason`` and ``position``: "The text is not JSON: {reason}, at character {position}.", for text Python's
      ``json`` can't read, such as ``{``.
    - ``reason`` alone: "The text is not JSON: {reason}.", for a number of more than 4,300 digits.
    - ``number``, one of ``NaN``, ``Infinity`` and ``-Infinity``: "The text is not JSON: {number} is not a number
      JSON has. Write it as a text instead: "{number}"."
    - ``number``, any other: "The text has the number {number}, which is too large for a float. Write it as a text
      instead: "{number}"."
    - no key: "The value is not JSON: it holds NaN or Infinity, a number JSON can't write. Change the node that made
      it.", from ``json-stringify``. This is the kind's ``sentence``, which is its wording with no key that may be
      left out.

    To fix it, give ``json-parse`` JSON text, with such a number written as a text, or change the node that made the
    value ``json-stringify`` got.

    Args:
        reason: Why the text isn't JSON, as Python's ``json`` says it.
        position: The character the text stops being JSON at, counted from 0.
        number: The number JSON doesn't have, as the text writes it: ``NaN``, ``Infinity``, ``-Infinity``, or one
            too large for a float.
    """
    if number in _CONSTANTS:
        return f'The text is not JSON: {number} is not a number JSON has. Write it as a text instead: "{number}".'
    if number is not None:
        return f'The text has the number {number}, which is too large for a float. Write it as a text instead: "{number}".'
    if reason is None:
        return "The value is not JSON: it holds NaN or Infinity, a number JSON can't write. Change the node that made it."
    if position is None:
        return f"The text is not JSON: {reason.rstrip('.')}."
    return f"The text is not JSON: {reason.rstrip('.')}, at character {position}."


@registry.node(
    "json-parse",
    title="Read JSON",
    description="Reads JSON text into a value. Text that isn't JSON is an error.",
    policy=Policy(costs_nothing=True),
)
def parse(
    text: Annotated[str, Param(title="JSON text", widget=Textarea())],
) -> Annotated[JsonValue, Param(title="Parsed")]:
    """Turns JSON text into a value.

    Raises:
        NodeError: ``not_json`` if the text isn't JSON, which ``NaN``, ``Infinity`` and ``-Infinity`` aren't, or
            if it has a number too large for a float, such as ``1e999``.
    """
    try:
        parsed: JsonValue = json.loads(text, parse_constant=_refuse_constant, parse_float=_finite)
    except JSONDecodeError as error:
        raise NodeError.from_problem(not_json(reason=error.msg, position=error.pos)) from None
    # json.loads raises a plain ValueError, not a JSONDecodeError, for a number of more than 4,300 digits
    except ValueError as error:
        raise NodeError.from_problem(not_json(reason=str(error))) from None
    return parsed


def _refuse_constant(constant: str) -> NoReturn:
    """Refuses ``NaN``, ``Infinity`` or ``-Infinity``, which ``json.loads`` calls this with.

    Raises:
        NodeError: ``not_json``, always.
    """
    raise NodeError.from_problem(not_json(number=constant))


def _finite(number: str) -> float:
    """Reads a number with a fraction or an exponent, which ``json.loads`` calls this with, as a float.

    Raises:
        NodeError: ``not_json`` if the number is too large for a float, such as ``1e999``.
    """
    read = float(number)
    if not math.isfinite(read):
        raise NodeError.from_problem(not_json(number=number))
    return read


@registry.node(
    "json-stringify",
    title="Write JSON",
    description="Writes a value out as JSON text.",
    policy=Policy(costs_nothing=True),
)
def stringify(
    value: JsonValue, indent: Annotated[int, Param(ge=0, le=8)] = 0, sort_keys: bool = False
) -> Annotated[str, Param(title="JSON")]:
    """Writes a value out as JSON text, all on one line unless ``indent`` is set.

    Raises:
        NodeError: ``not_json`` if the value holds a number that isn't finite, such as a ``math-multiply`` result
            too large for a float.
    """
    try:
        return json.dumps(value, indent=indent or None, sort_keys=sort_keys, allow_nan=False)
    except ValueError:
        raise NodeError.from_problem(not_json()) from None


@registry.node(
    "json-get",
    title="Get from JSON",
    description="Picks one value out of JSON by its path, such as user.name. It gives null when nothing is there.",
    policy=Policy(costs_nothing=True),
)
def get_path(value: JsonValue, path: str) -> Annotated[JsonValue, Param(title="Extracted")]:
    """Picks one value out of a JSON value by a dotted path, such as ``user.name`` or ``items.0.id``.

    A number picks an item from a list, and ``-1`` is the last one. An empty path gives the whole value. If
    nothing is at the path, the node returns ``None``, which is JSON's null.

    Each part between the dots is a key exactly as written, spaces included, so ``" a"`` finds the key ``" a"``.
    A key with a dot in it can't be reached, since the dot always splits the path.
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
    return current
