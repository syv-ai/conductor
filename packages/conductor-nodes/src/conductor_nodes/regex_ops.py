"""Nodes for regular expressions: ``regex-match``, ``regex-replace`` and ``regex-extract``.

Some patterns make Python's ``re`` run practically forever. ``(a+)+$`` on a long run of a's is one. These nodes use
the ``regex`` package instead, which finishes many of those patterns. Not all: ``(a+)+$`` on 1,000 a's and a ``b``
still takes about a second.

So every search also has a timeout. It has to be inside the call: a search that holds the GIL can't be stopped
from outside.

A node fails with one of three kinds of problem, declared on ``PROBLEMS``:

- ``pattern_timeout`` if the search takes longer than ``TIMEOUT``.
- ``invalid_pattern`` if the pattern isn't a valid regular expression.
- ``invalid_replacement`` if a replacement refers to a group the pattern doesn't have.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated, Protocol

import regex
from conductor import NodeError, NodeRegistry, Param, Policy, Problem, ProblemCatalogue, Series
from conductor.widgets import Textarea
from regex import Pattern
from regex import error as RegexError

registry = NodeRegistry(category="regex")

#: The kinds of problem the regular-expression nodes fail with.
PROBLEMS = ProblemCatalogue()

#: How many seconds one search or replace may take before the node fails.
TIMEOUT = 2.0


@PROBLEMS.problem
def pattern_timeout() -> str:
    """A search for a pattern took longer than ``conductor_nodes.regex_ops.TIMEOUT`` seconds.

    Some patterns take practically forever on some texts, such as ``(a+)+$`` on a long run of a's, so every search
    has a timeout. ``regex-match``, ``regex-replace``, ``regex-extract`` and ``logic-compare``'s ``matches`` fail
    with it.

    To fix it, write a simpler pattern, without a repeat inside a repeat.
    """
    return "The pattern took too long on this text. Try a simpler pattern."


@PROBLEMS.problem
def invalid_pattern(*, reason: str) -> str:
    """A pattern isn't a valid regular expression.

    ``regex-match``, ``regex-replace``, ``regex-extract`` and ``logic-compare``'s ``matches`` fail with it.

    To fix it, correct the pattern where the reason says.

    Args:
        reason: What is wrong with the pattern, as the ``regex`` package says it, such as ``missing ) at position 1``.
    """
    return f"The pattern is not valid: {reason}."


@PROBLEMS.problem
def invalid_replacement(*, reason: str) -> str:
    """A replacement of ``regex-replace`` isn't valid, such as one that refers to a group the pattern doesn't have.

    A group may be named by its number, such as ``\\1``, or by its name, such as ``\\g<year>``.

    To fix it, refer only to the pattern's groups, such as ``\\1`` for the first.

    Args:
        reason: What is wrong with the replacement, as the ``regex`` package says it, such as ``invalid group
            reference``.
    """
    return f"The replacement is not valid: {reason}."


class _ReasonKind(Protocol):
    """A kind of problem whose one ``ctx`` key is ``reason``: ``invalid_pattern`` or ``invalid_replacement``."""

    def __call__(self, *, reason: str) -> Problem:
        """Makes the problem, with ``reason`` in its ``ctx``."""
        ...


@contextmanager
def _as_node_error(invalid: _ReasonKind = invalid_pattern) -> Iterator[None]:
    """Turns a timeout or a ``regex.error`` inside the ``with`` block into a ``NodeError``.

    A timeout becomes ``pattern_timeout``. A ``regex.error`` becomes ``invalid``, with the error as its reason.

    Args:
        invalid: The kind to fail with for a ``regex.error``: ``invalid_pattern`` or ``invalid_replacement``.
    """
    try:
        yield
    except TimeoutError:
        raise NodeError.from_problem(pattern_timeout()) from None
    except RegexError as error:
        raise NodeError.from_problem(invalid(reason=str(error))) from None


def _compiled(pattern: str, ignore_case: bool) -> Pattern[str]:
    """Compiles the pattern.

    Raises:
        NodeError: ``invalid_pattern`` if the pattern isn't a valid regular expression.
    """
    with _as_node_error():
        return regex.compile(pattern, flags=regex.IGNORECASE if ignore_case else 0)


@registry.node(
    "regex-match",
    title="Matches pattern",
    description="Tells whether a pattern is found anywhere in the text.",
    policy=Policy(costs_nothing=True),
)
def match(
    text: Annotated[str, Param(widget=Textarea())], pattern: str, ignore_case: bool = False
) -> Annotated[bool, Param(title="Matched")]:
    """Whether the pattern is found anywhere in the text."""
    compiled = _compiled(pattern, ignore_case)
    with _as_node_error():
        return compiled.search(text, timeout=TIMEOUT) is not None


@registry.node(
    "regex-replace",
    title="Replace pattern",
    description="Replaces everything in the text that matches a pattern.",
    policy=Policy(costs_nothing=True),
)
def replace_all(
    text: Annotated[str, Param(widget=Textarea())],
    pattern: str,
    replacement: Annotated[str, Param(title="Replace with")] = "",
    ignore_case: bool = False,
) -> str:
    """Replaces every match of the pattern with ``replacement``.

    ``replacement`` may refer to the pattern's groups, such as ``\\1``.
    """
    compiled = _compiled(pattern, ignore_case)
    with _as_node_error(invalid_replacement):
        try:
            return compiled.sub(replacement, text, timeout=TIMEOUT)
        # the regex package raises an IndexError, not a regex.error, for a group name the pattern doesn't have
        except IndexError as error:
            raise NodeError.from_problem(invalid_replacement(reason=str(error))) from None


@registry.node(
    "regex-extract",
    title="Find pattern",
    description="Finds every piece of the text that matches a pattern, so what follows runs once for each match.",
    policy=Policy(costs_nothing=True),
)
def extract(
    text: Annotated[str, Param(widget=Textarea())], pattern: str, ignore_case: bool = False
) -> Annotated[Series[str], Param(title="Matches")]:
    """Returns every match, as a ``Series``.

    If the pattern has groups, each item is what the first group matched, not the whole match. On ``"a1b22"``, the
    pattern ``\\d+`` gives ``["1", "22"]``, and ``([a-z])\\d`` gives ``["a", "b"]``. A group that matched nothing,
    such as ``(x)?``, gives ``""``.
    """
    compiled = _compiled(pattern, ignore_case)
    with _as_node_error():  # finditer is lazy, so a timeout is raised while the list is built
        return [
            m.groups(default="")[0] if compiled.groups else m.group(0)
            for m in compiled.finditer(text, timeout=TIMEOUT)
        ]
