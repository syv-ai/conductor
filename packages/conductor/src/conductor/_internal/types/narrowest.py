"""Which one type a value has that goes to several inputs as it is.

A caller gives a graph input one value, and each input that takes the graph input gets that very value. So the graph
input has the narrowest type of those inputs: the one whose every value each of the others takes as it is, with
nothing checked or converted. For inputs of ``int``, ``int | None`` and ``Any`` that is ``int``.

A caller may give ``None``, so here it is a value like any other: ``str`` doesn't take a ``str | None``.
"""

from __future__ import annotations

from collections.abc import Iterable

from .type import Type


def narrowest(types: Iterable[Type]) -> Type:
    """Returns the narrowest of ``types``.

    A type variable counts as its bound, else as ``Any``. Of two types with the same values, the first is returned.
    ``types`` may have no narrowest, as ``int`` and ``str`` don't. Then the first is returned, or the narrowest of
    those that fit it, and ``not_taking`` has the others.

    Args:
        types: The types, at least one. One given many times is compared once.
    """
    found, *others = dict.fromkeys(types)
    for one in others:
        if found.holds(one, none_arrives=True) and not one.holds(found, none_arrives=True):
            found = one
    return found


def not_taking(given: Type, types: Iterable[Type]) -> frozenset[Type]:
    """Returns those of ``types`` that don't take each value of ``given`` as it is.

    ``int`` doesn't take a ``str``, and ``le=9`` doesn't take each value of ``ge=0``. A limit is compared only for
    being the same one, so ``ge=0`` doesn't take ``ge=5`` either. ``float`` doesn't take an ``int``, since it does so
    only by converting it.
    """
    return frozenset(
        one
        for one in dict.fromkeys(types)
        if one is not given and not one.holds(given, none_arrives=True)
    )
