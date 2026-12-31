"""Which one type a value has that goes to several inputs as it is.

A caller gives a graph input one value, and each input that takes the graph input gets that very value. So the graph
input has the narrowest type of those inputs: the one whose every value each of the others takes as it is, with
nothing checked or converted. For inputs of ``int``, ``int | None`` and ``Any`` that is ``int``.
"""

from __future__ import annotations

from collections.abc import Iterable

from .type import Type


def narrowest(types: Iterable[Type]) -> tuple[Type, frozenset[Type]]:
    """Returns the narrowest of ``types``, and those of them that don't take each of its values as it is.

    Where there are none of those, ``types`` agree on the narrowest. ``int`` and ``str`` don't, and neither do
    ``ge=0`` and ``le=9``, since each has values the other refuses. Then the first is returned, and the other is one
    that doesn't take it. ``int`` and ``float`` don't agree either, since a ``float`` input takes an ``int`` only by
    converting it.

    A type variable counts as its bound, else as ``Any``. Of two types with the same values, the first is returned.

    Args:
        types: The types, at least one. One given many times is compared once.
    """
    distinct = tuple(dict.fromkeys(types))
    found = distinct[0]
    for one in distinct[1:]:
        if _takes(found, one) and not _takes(one, found):
            found = one
    return found, frozenset(one for one in distinct if one is not found and not _takes(one, found))


def _takes(target: Type, source: Type) -> bool:
    """Says whether ``target`` takes each value of ``source`` as it is, ``None`` included.

    ``Type.holds`` leaves out a ``None`` that is the whole value, since a node isn't called for one that arrives on an
    edge. A caller may give one, so here it is a value like any other: ``str`` doesn't take a ``str | None``.
    """
    return target.holds(source) and (target.gives_none or not source.gives_none)
