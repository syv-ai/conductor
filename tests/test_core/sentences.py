"""The rule a kind's ``sentence`` is filled from a problem's ``ctx`` by, as the reference states it.

The reference ("How a sentence is filled", in "Problem and error codes") promises that the sentence, filled so, is the
problem's message. Each package's tests check its own catalogue with ``wrong_fills``, so the rule is written once.
"""

from __future__ import annotations

import re
import typing
from collections.abc import Mapping
from re import Match
from typing import Literal

from conductor import Problem, ProblemKind, RunStatus

#: A replacement field of a sentence, such as ``{node_id}``.
_FIELD = re.compile(r"\{(\w+)\}")


def filled(sentence: str, ctx: Mapping[str, object]) -> str:
    """Fills a sentence from ``ctx`` by the reference's rule.

    Each field takes its value as ``str`` writes it, but a list is its items joined by ``", "``, or ``"none"`` when it
    is empty, and a text with a full stop or a comma right after its field drops the full stops it ends with.
    """

    def value(field: Match[str]) -> str:
        found = ctx[field[1]]
        if isinstance(found, list):
            return ", ".join(str(item) for item in found) or "none"
        followed_by = sentence[field.end() : field.end() + 1]
        return (
            found.rstrip(".")
            if isinstance(found, str) and followed_by in (".", ",")
            else str(found)
        )

    return _FIELD.sub(value, sentence)


def wrong_fills(kind: ProblemKind[...], problem: Problem) -> list[str]:
    """The messages the kind's sentence, filled from their ``ctx``, doesn't give.

    It checks the problem and each problem ``_made_again`` makes from it, so every case of the rule is met.

    Returns:
        Each message the fill misses, beside what the fill gave. Empty when the sentence gives them all.
    """
    return [
        f"{made.msg!r} is filled as {filled(kind.sentence, made.ctx)!r}"
        for made in _made_again(kind, problem)
        if filled(kind.sentence, made.ctx) != made.msg
    ]


def _made_again(kind: ProblemKind[...], problem: Problem) -> list[Problem]:
    """The problem, and the problem made again by its kind with one change to its ``ctx`` each time.

    The changes meet each case of the rule, and what a second wording could turn on: a text with a quote in it, or
    empty, each value of a ``Literal``, each ``RunStatus`` for a ``status``, a ``reason`` that ends in a full stop, a
    whole number as 0, as 1 and as 2 more, a list empty and cut to its first item, each key that may be left out given
    or left out, and all of them left out.

    A kind takes the keys that are parts of ``loc`` first, by position, and the rest by name, and only one split of
    ``ctx`` fits its signature. The parts of ``loc`` that aren't keys aren't in the message, so they are left out.
    """
    hints = typing.get_type_hints(kind.ctx_type)
    optional = hints.keys() - kind.ctx_type.__required_keys__
    ctx = dict(problem.ctx)
    for by_place in range(len(ctx) + 1):
        places = list(ctx)[:by_place]
        try:
            again = _made(kind, places, ctx)
        except TypeError:
            continue
        break
    assert (again.msg, again.ctx) == (problem.msg, problem.ctx), (
        f"{kind.code} isn't made again from its ctx"
    )
    changed: list[dict[str, object]] = [{key: None for key in optional}]
    for key, hint in hints.items():
        found = ctx.get(key)
        if key in optional:
            changed.append({key: None if key in ctx else _a_value(hint)})
        # conductor's core types a ``status`` as ``str``, since its problems are in a layer below its runs
        values = RunStatus if key == "status" else hint
        if typing.get_origin(values) is Literal:
            changed += [{key: value} for value in typing.get_args(values)]
        elif isinstance(found, str):
            changed += [{key: f"{found} isn't"}, {key: ""}]
        if key == "reason" and isinstance(found, str):
            changed.append({key: f"{found.rstrip('.')}."})
        if isinstance(found, int) and not isinstance(found, bool):
            changed += [{key: 0}, {key: 1}, {key: found + 2}]
        if isinstance(found, list) and found and not isinstance(found[0], dict):
            changed += [{key: []}, {key: found[:1]}]
    return [problem, *(_made(kind, places, {**ctx, **change}) for change in changed)]


def _made(kind: ProblemKind[...], places: list[str], ctx: Mapping[str, object]) -> Problem:
    """Calls the kind with the keys in ``places`` by position and the rest by name."""
    return kind(
        *(ctx[key] for key in places),
        **{key: value for key, value in ctx.items() if key not in places},
    )


def _a_value(hint: object) -> object:
    """A value of the type of a key that may be left out, to give it."""
    return {str: "it", int: 2, float: 2.5}.get(hint, {})
