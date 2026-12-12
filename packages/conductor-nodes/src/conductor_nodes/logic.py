"""Nodes that answer yes or no: ``logic-compare``, ``logic-all``, ``logic-any``, ``logic-not`` and two older ones.

Wire the answer into ``control-decide.when`` to send a value one way or the other. ``logic-compare`` is the one
comparison: equal, greater, contains, matches a pattern, empty and the rest, picked by its ``relation``.
``logic-all`` and ``logic-any`` join several answers into one. ``logic-equals`` and ``logic-is-empty`` came before
``logic-compare``. They are deprecated, and kept as they were so the graphs that use them keep working.
"""

import math
from collections.abc import Callable, Sized
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Annotated, Any, Literal

import polars as pl
from conductor import Choice, Deprecation, NodeError, NodeRegistry, Param, Policy, ProblemCatalogue

from . import regex_ops

registry = NodeRegistry(category="logic")


def _empty(value: object) -> bool:
    """Whether ``value`` is ``None``, or has a length of 0, like ``""``, ``[]`` or a table with no rows."""
    return value is None or (isinstance(value, Sized) and len(value) == 0)


def _blank(value: object) -> bool:
    """Whether ``value`` is empty once a text is trimmed, so a text of only spaces is blank too."""
    return _empty(value.strip() if isinstance(value, str) else value)


def _is_nan(value: object) -> bool:
    """Whether ``value`` is a number that is not a number: a ``float`` NaN, or a ``Decimal`` NaN or sNaN."""
    if isinstance(value, float):
        return math.isnan(value)
    return isinstance(value, Decimal) and value.is_nan()


def _equal(value: Any, other: Any, ignore_case: bool) -> bool:
    """Whether ``value == other``, two texts in lower case when ``ignore_case`` is set.

    A NaN equals nothing, itself included, as Python says of a ``float`` NaN. It is checked first, since Python raises
    on ``==`` with a ``Decimal`` sNaN.
    """
    if _is_nan(value) or _is_nan(other):
        return False
    return bool(_folded(value, ignore_case) == _folded(other, ignore_case))


def _folded(value: Any, ignore_case: bool) -> Any:
    """Returns ``value`` in lower case when it is a text and ``ignore_case`` is set, and as it is otherwise."""
    return value.lower() if ignore_case and isinstance(value, str) else value


def _order_kind(value: object) -> str | None:
    """Says what kind of ordered value ``value`` is, or ``None`` when it has no order a person would expect.

    Two values can be put in order only when they are of the same kind. Numbers are one kind, so ``2`` and
    ``Decimal("2.5")`` can be. A date and a date with a time are two kinds. So are a date and time with a time zone
    and one without, which Python can't order. A yes or no has no order, and nor has a NaN.
    """
    if isinstance(value, bool) or _is_nan(value):
        return None
    if isinstance(value, int | float | Decimal):
        return "number"
    if isinstance(value, str):
        return "text"
    if isinstance(value, datetime):
        return "date and time" if value.tzinfo is None else "date and time with a time zone"
    if isinstance(value, date):
        return "date"
    return None


@dataclass(frozen=True)
class _Relation:
    """One relation ``logic-compare`` can test, such as "Is greater than".

    Attributes:
        title: What a person sees for it.
        takes: What it compares. ``"any"`` takes any two values, ``"text"`` two texts, and ``"order"`` two values of
            one ordered kind (see ``_order_kind``). ``"one"`` looks only at ``value``, and takes ``None``.
        test: Tests the relation on ``value``, ``other`` and ``ignore_case``.
    """

    title: str
    takes: Literal["any", "text", "order", "one"]
    test: Callable[[Any, Any, bool], bool]


#: Each relation of ``logic-compare``, by the id a graph gives it, in the order a person sees them.
_RELATIONS = {
    "equals": _Relation("Equals", "any", _equal),
    "not_equals": _Relation("Does not equal", "any", lambda a, b, i: not _equal(a, b, i)),
    "greater": _Relation("Is greater than", "order", lambda a, b, i: _folded(a, i) > _folded(b, i)),
    "less": _Relation("Is less than", "order", lambda a, b, i: _folded(a, i) < _folded(b, i)),
    "at_least": _Relation("Is at least", "order", lambda a, b, i: _folded(a, i) >= _folded(b, i)),
    "at_most": _Relation("Is at most", "order", lambda a, b, i: _folded(a, i) <= _folded(b, i)),
    "contains": _Relation("Contains", "text", lambda a, b, i: _folded(b, i) in _folded(a, i)),
    "starts_with": _Relation(
        "Starts with", "text", lambda a, b, i: _folded(a, i).startswith(_folded(b, i))
    ),
    "ends_with": _Relation(
        "Ends with", "text", lambda a, b, i: _folded(a, i).endswith(_folded(b, i))
    ),
    "matches": _Relation("Matches pattern", "text", lambda a, b, i: regex_ops.match(a, b, i)),
    "is_empty": _Relation("Is empty", "one", lambda a, b, i: _blank(a)),
    "is_not_empty": _Relation("Is not empty", "one", lambda a, b, i: not _blank(a)),
}


#: The kinds of problem the nodes that answer yes or no fail with. ``logic-compare``'s ``matches`` also fails with
#: ``invalid_pattern`` and ``pattern_timeout``, as ``regex-match`` does, and those are ``regex_ops.PROBLEMS``'.
PROBLEMS = ProblemCatalogue()


@PROBLEMS.problem
def not_a_single_value(*, relation: str, title: str, value_type: str, other_type: str) -> str:
    """``logic-compare`` got a table or a polars ``Series`` for a relation that compares two single values.

    Only ``is_empty`` and ``is_not_empty`` take a table or a ``Series``. It is found when the node runs.

    To fix it, compare one value per row, after a ``series-split``, or pick ``is_empty``.

    Args:
        relation: The relation's id, such as ``greater``.
        title: The relation's title, in the words the node declares, such as "Is greater than". A host that titles the
            relation in its own words looks it up by ``relation``.
        value_type: The class name of ``value``, such as ``DataFrame``.
        other_type: The class name of ``other``.
    """
    return (
        f"'{title}' compares two single values, and got {value_type} and {other_type}. "
        "Compare one value per row, or pick 'Is empty'."
    )


@PROBLEMS.problem
def not_text(*, relation: str, title: str, value_type: str, other_type: str) -> str:
    """``logic-compare`` got a value that isn't text for ``contains``, ``starts_with``, ``ends_with`` or ``matches``.

    It is found when the node runs.

    To fix it, wire two texts in, or pick a relation for the values you have.

    Args:
        relation: The relation's id, such as ``contains``.
        title: The relation's title, in the words the node declares, such as "Contains". A host that titles the
            relation in its own words looks it up by ``relation``.
        value_type: The class name of ``value``, such as ``int``.
        other_type: The class name of ``other``.
    """
    return (
        f"'{title}' compares two texts, and got {value_type} and {other_type}. "
        "Wire two texts in, or pick a relation for these values."
    )


@PROBLEMS.problem
def not_ordered(*, relation: str, title: str, value_type: str, other_type: str) -> str:
    """``logic-compare`` got two values that can't be put in order for ``greater``, ``less``, ``at_least`` or
    ``at_most``.

    Two numbers, two texts, two dates or two dates with a time can be put in order. A yes or no and a NaN can't, nor
    can two values of different kinds, such as a number and a text. It is found when the node runs.

    To fix it, wire two values of one of those kinds in, or pick ``equals``.

    Args:
        relation: The relation's id, such as ``greater``.
        title: The relation's title, in the words the node declares, such as "Is greater than". A host that titles the
            relation in its own words looks it up by ``relation``.
        value_type: The class name of ``value``, such as ``int``.
        other_type: The class name of ``other``.
    """
    return (
        f"'{title}' puts two numbers, texts or dates in order, and got {value_type} and {other_type}. "
        "Wire two values of one of those kinds in, or pick 'Equals'."
    )


def _check_operands(relation: str, value: object, other: object) -> None:
    """Checks that ``relation`` can compare ``value`` and ``other``, neither of them ``None``.

    Raises:
        NodeError: ``not_a_single_value`` if either is a table or a polars ``Series``. ``not_text`` if a text
            relation gets a value that isn't text. ``not_ordered`` if a relation that puts values in order gets two
            values that can't be: of no ordered kind, or of two kinds.
    """
    chosen = _RELATIONS[relation]
    given = {
        "relation": relation,
        "title": chosen.title,
        "value_type": type(value).__name__,
        "other_type": type(other).__name__,
    }
    if isinstance(value, pl.DataFrame | pl.Series) or isinstance(other, pl.DataFrame | pl.Series):
        raise NodeError.from_problem(not_a_single_value(**given))
    if chosen.takes == "text" and not (isinstance(value, str) and isinstance(other, str)):
        raise NodeError.from_problem(not_text(**given))
    if chosen.takes == "order" and (
        _order_kind(value) is None or _order_kind(value) != _order_kind(other)
    ):
        raise NodeError.from_problem(not_ordered(**given))


@registry.node(
    "logic-compare",
    title="Compare",
    description="Tells whether the value relates to the other value as you pick: equals, is greater than, contains, is empty and more.",
    policy=Policy(costs_nothing=True),
)
def compare[T](
    value: T | None,
    relation: Annotated[
        str,
        Param(
            title="Relation",
            choices=[
                Choice(relation_id, relation.title) for relation_id, relation in _RELATIONS.items()
            ],
        ),
    ],
    other: T | None = None,
    ignore_case: bool = False,
) -> Annotated[bool, Param(title="Holds")]:
    """Whether ``value`` stands in ``relation`` to ``other``, such as ``3`` ``greater`` ``2``.

    The relations:

    - ``equals`` and ``not_equals`` take any two values. A number and a text are never equal, and a NaN equals
      nothing.
    - ``greater``, ``less``, ``at_least`` and ``at_most`` take two numbers (``int``, ``float`` or ``Decimal``, mixed
      as you like), two texts (in alphabetical order, by code point), two dates, or two dates with a time. A
      ``float`` beside a ``Decimal`` is compared by its exact binary value, so ``0.1`` is a little more than
      ``Decimal("0.1")``. A NaN has no order.
    - ``contains``, ``starts_with``, ``ends_with`` and ``matches`` take two texts. Every text contains ``""``. For
      ``matches``, ``other`` is a regular expression, found anywhere in ``value``, as ``regex-match`` finds it.
    - ``is_empty`` and ``is_not_empty`` look only at ``value``, and ignore ``other``. Empty is ``None``, a text of
      only spaces, or anything with a length of 0: ``[]``, ``{}``, a table with no rows. ``0`` is not empty.

    A missing value makes every relation false, ``not_equals`` included, but ``is_empty`` and ``is_not_empty``.
    That holds for a ``None`` on either side, and for an ``other`` left out. So a value that is missing sends a
    ``control-decide`` down ``if_false``. To ask whether a value is missing, use ``is_empty``. A value from a branch
    not taken still skips the node, as it skips any node.

    A table or a polars ``Series`` is a single value only to ``is_empty`` and ``is_not_empty``.

    ``ignore_case`` compares two texts in lower case, for every relation. ``other`` takes the type of what is wired
    to ``value``, so after ``text-length``, a constant ``3`` is the number 3.

    Raises:
        NodeError: ``not_a_single_value`` if a relation but the two on emptiness gets a table or a polars
            ``Series``. ``not_text`` if a text relation gets a value that isn't text. ``not_ordered`` if ``greater``,
            ``less``, ``at_least`` or ``at_most`` gets two values that can't be put in order. ``invalid_pattern``
            or ``pattern_timeout`` from ``matches``, as ``regex-match`` raises them.
    """
    chosen = _RELATIONS[relation]
    if chosen.takes == "one":
        return chosen.test(value, other, ignore_case)
    if value is None or other is None:
        return False
    _check_operands(relation, value, other)
    return chosen.test(value, other, ignore_case)


def _yes_or_no_inputs(count: int) -> dict[str, type]:
    """Gives ``logic-all`` and ``logic-any`` one yes-or-no input for each of ``count``: ``value_1``, ``value_2``, ..."""
    return {f"value_{number}": bool for number in range(1, count + 1)}


#: How many yes-or-no values ``logic-all`` and ``logic-any`` join: a constant written in the graph.
_Count = Annotated[int, Param(title="How many", ge=1)]


@registry.node(
    "logic-all",
    title="All",
    description="Tells whether every one of the yes-or-no values is yes.",
    compute_added_inputs=_yes_or_no_inputs,
    policy=Policy(costs_nothing=True),
)
def all_of(count: _Count = 2, **values: bool) -> Annotated[bool, Param(title="All yes")]:
    """Whether every one of ``value_1`` to ``value_<count>`` is true: "this and that".

    ``count`` says how many inputs the node has, so it is a constant written in the graph. Each input must be wired
    or given. A value missing on one of them, ``None`` or a branch not taken, means the node isn't called, so neither
    way of a ``control-decide`` after it is taken.
    """
    return all(values.values())


@registry.node(
    "logic-any",
    title="Any",
    description="Tells whether at least one of the yes-or-no values is yes.",
    compute_added_inputs=_yes_or_no_inputs,
    policy=Policy(costs_nothing=True),
)
def any_of(count: _Count = 2, **values: bool) -> Annotated[bool, Param(title="Any yes")]:
    """Whether at least one of ``value_1`` to ``value_<count>`` is true: "this or that".

    ``count`` says how many inputs the node has, as for ``logic-all``, and a missing value means the same here.
    """
    return any(values.values())


@registry.node(
    "logic-not",
    title="Not",
    description="Turns yes into no and no into yes.",
    policy=Policy(costs_nothing=True),
)
def negate(value: bool) -> Annotated[bool, Param(title="Negated")]:
    """Turns yes into no and no into yes."""
    return not value


@registry.node(
    "logic-equals",
    title="Equals",
    description="Tells whether the value is the same as the other value.",
    policy=Policy(costs_nothing=True),
    deprecation=Deprecation(
        header="Use Compare",
        description="It counts a missing value as equal to another missing value, where Compare's equals is false.",
        alternative="logic-compare",
    ),
)
def equals[T](value: T, other: T) -> Annotated[bool, Param(title="Equal")]:
    """Whether ``value == other``.

    ``other`` takes the type of what is wired to ``value``. So after ``text-length``, a constant ``3`` is the
    number 3. Texts are compared exactly, upper and lower case included. To ignore case, put ``text-lowercase`` in
    front.
    """
    return value == other


@registry.node(
    "logic-is-empty",
    title="Is empty",
    description="Tells whether the value is missing, or is a text, list or table with nothing in it.",
    policy=Policy(costs_nothing=True),
    deprecation=Deprecation(
        header="Use Compare",
        description="It counts a text of only spaces as not empty, where Compare's is_empty counts it as empty.",
        alternative="logic-compare",
    ),
)
def is_empty(value: Any) -> Annotated[bool, Param(title="Empty")]:
    """Whether ``value`` is ``None``, or has a length of 0.

    So ``None``, ``""``, ``[]``, ``{}`` and a table with no rows are empty. ``0`` and ``False`` are not. A text of
    only spaces isn't empty either. Put ``text-trim`` in front to count it as empty.
    """
    return value is None or (isinstance(value, Sized) and len(value) == 0)
