"""Which type a graph input has when the record declares none.

A graph input is an output whose value a caller gives. Each input it feeds reads the value by its own type, as on an
edge from an output. So without a type of its own, a graph input gets the type of one of those inputs: the one whose
every value each of the others takes, converting it where an edge would. For ``int``, ``float`` and ``Any`` that is
``int``.

An edge may also carry values its input refuses, which is found on the call: an ``int`` to an input with ``ge=0``. A
type is only worked out here where no call can fail that way.
"""

from __future__ import annotations

from collections.abc import Iterable

from conductor._internal.port import Port
from conductor._internal.types import Type

from .edge_types import collects_and_expected_type
from .input import Edge


def takes_every_value(port: Port, edge: Edge) -> bool:
    """Says whether ``port`` takes every value ``edge`` may bring, converting it where it has to.

    An ``int`` brings ``float`` nothing it refuses. A ``Series[int]`` brings ``float`` one item per call, and
    ``Series[float]`` the whole list. As on any edge, a ``None`` the input doesn't take is no wrong value: the node isn't
    called for it.
    """
    collects, expected = collects_and_expected_type(port, [edge])
    return (edge.per_item or not collects) and expected.always_takes(edge.type)


def narrowest(ports: Iterable[Port]) -> Port:
    """Returns the input among ``ports`` whose type a graph input that feeds them all has.

    Each of the others takes every value of it (``takes_every_value``). Of two inputs that each take every value of the
    other, as ``int`` and ``int | None`` do, it is the one whose values are all values of the other as they are:
    ``int``. Of two types with the same values, it is the first. A type variable counts as its bound, else as ``Any``.

    ``ports`` may have no such input, as ``int`` and ``str`` don't. Then the first is returned, or the narrowest of those
    that fit it, and ``takes_every_value`` tells the others.

    Args:
        ports: The inputs, at least one. Those of a type met before are compared once.
    """
    by_type: dict[Type, Port] = {}
    for port in ports:
        by_type.setdefault(port.whole, port)
    found, *others = by_type.values()
    for one in others:
        if takes_every_value(found, _edge_of(one)) and (
            not takes_every_value(one, _edge_of(found))
            or (_holds(found, one) and not _holds(one, found))
        ):
            found = one
    return found


def _holds(port: Port, other: Port) -> bool:
    """Says whether every value of ``other`` is a value of ``port`` as it is, a ``None`` too."""
    return port.whole.holds(other.whole) and (port.whole.optional or not other.whole.optional)


def _edge_of(port: Port) -> Edge:
    """Returns the edge from a graph input that has the type of ``port``."""
    return Edge.from_graph_input(port.name, port)
