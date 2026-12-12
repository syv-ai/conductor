"""The rule a kind's ``sentence`` is filled from a problem's ``ctx`` by, as the reference states it.

The reference ("How a sentence is filled", in "Problem and error codes") promises that the sentence, filled so, is the
problem's message. Each package's tests check its own catalogue with ``wrong_fills``, so the rule is written once.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from re import Match

from conductor import Problem, ProblemKind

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

    It checks the problem, and the problem made again with each list in its ``ctx`` empty and cut to its first item,
    each text with a quote in it, and a ``reason`` that ends in a full stop, so every case of the rule is met.

    Returns:
        Each message the fill misses, beside what the fill gave. Empty when the sentence gives them all.
    """
    return [
        f"{made.msg!r} is filled as {filled(kind.sentence, made.ctx)!r}"
        for made in [problem, *_variants(kind, problem)]
        if filled(kind.sentence, made.ctx) != made.msg
    ]


def _variants(kind: ProblemKind[...], problem: Problem) -> Iterator[Problem]:
    """The problem made again by its kind, each time with one ``ctx`` value changed.

    A kind takes the keys that are parts of ``loc`` first, by position, and the rest by name, and only one split of
    ``ctx`` fits its signature. The parts of ``loc`` that aren't keys aren't in the message, so they are left out.
    """
    ctx = list(problem.ctx.items())
    for by_place in range(len(ctx) + 1):
        places, by_name = [value for _, value in ctx[:by_place]], dict(ctx[by_place:])
        try:
            again = kind(*places, **by_name)
        except TypeError:
            continue
        break
    assert (again.msg, again.ctx) == (problem.msg, problem.ctx), (
        f"{kind.code} isn't made again from its ctx"
    )
    for key, found in by_name.items():
        if isinstance(found, list) and found and not isinstance(found[0], dict):
            yield kind(*places, **{**by_name, key: []})
            yield kind(*places, **{**by_name, key: found[:1]})
        if isinstance(found, str):
            yield kind(*places, **{**by_name, key: f"{found} isn't"})
        if key == "reason" and isinstance(found, str):
            yield kind(*places, **{**by_name, key: f"{found.rstrip('.')}."})
