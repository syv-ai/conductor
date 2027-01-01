"""Which type a graph input has when the record declares none.

A graph input is an output whose value a caller gives. Each input it feeds reads the value by its own type, as on an
edge from an output. So without a type of its own, a graph input gets the type of one of those inputs, one that every
other input agrees with (``agrees``): the others take each of its values, converting it where an edge would. For
``int``, ``float`` and ``Any`` that is ``int``.

An edge may also carry values its input refuses, which is found on the call: an ``int`` to an input with ``ge=0``. A
type is only worked out here where no call can fail that way. A type variable counts as its bound, else as ``Any``.
"""

from __future__ import annotations

from collections.abc import Iterable

from conductor._internal.port import Port
from conductor._internal.types import Type

from .edge_types import collects_and_expected_type
from .input import Edge


def agreed_port(ports: Iterable[Port]) -> Port:
    """Returns the one of ``ports``, the inputs a graph input feeds, whose type the graph input gets.

    Every other input agrees with it, if they agree with one at all. If not, it is the first, or one further on that
    those before it agree with, and ``agrees`` tells which inputs don't. Only between types with the very same values
    does the order decide.

    Args:
        ports: The inputs, at least one. Those of a type met before are compared once.
    """
    by_type: dict[Type, Port] = {}
    for port in ports:
        by_type.setdefault(port.whole, port)
    found, *others = by_type.values()
    for one in others:
        if agrees(found, one) and not agrees(one, found):
            found = one
    return found


def agrees(port: Port, given: Port) -> bool:
    """Says whether ``port`` can read a graph input that has the type of ``given``, another input it feeds.

    ``port`` takes every value of that type. If ``given`` takes every value of ``port``'s type too, the type must also be
    the one with fewer values: ``int | None`` agrees with ``int``, and ``int`` doesn't agree with ``int | None``. So
    ``int | float`` and ``float | None`` don't agree either way, since each has values the other only converts or leaves
    out, and nothing says which of them a caller may give.
    """
    if port.whole == given.whole:
        return True
    return _takes_every_value(port, given) and (
        _holds(port, given) or not _takes_every_value(given, port)
    )


def _takes_every_value(port: Port, given: Port) -> bool:
    """Says whether ``port`` takes every value of a graph input that has the type of ``given``.

    An ``int`` brings ``float`` nothing it refuses. A ``Series[int]`` brings ``float`` one item per call, and
    ``Series[float]`` the whole list. As on any edge, a ``None`` the input doesn't take is no wrong value: the node isn't
    called for it.
    """
    edge = Edge.from_graph_input(given.name, given)
    collects, expected = collects_and_expected_type(port, [edge])
    return (edge.per_item or not collects) and expected.always_takes(edge.type)


def _holds(port: Port, given: Port) -> bool:
    """Says whether every value of ``given`` is a value of ``port`` as it is, a ``None`` too."""
    return port.whole.holds(given.whole) and (port.whole.optional or not given.whole.optional)
