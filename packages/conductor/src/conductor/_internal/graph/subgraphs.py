"""Compiling a graph record together with the subgraphs in it, for ``Graph.compile``.

A record names subgraphs as it names any node, and a subgraph's own record may name more. ``compile_record`` compiles
each of those records once, however many nodes use it, and a subgraph always before the graphs that use it. ``Compiler``
in ``compile.py`` compiles one record.

Take a graph with the nodes ``first`` and ``second``, which both use the subgraph ``loud``. The record of ``loud`` is
compiled once, and both nodes get that one compiled graph. Say ``loud`` has a node ``shout`` with a problem. The problem
is in the graph of ``loud`` alone. The outer graph has a ``subgraph_has_problems`` at ``("first",)`` and one at
``("second",)``.

A subgraph that contains itself, directly or through another, has no innermost graph to begin with. It is on a circle:
``loud`` uses ``calm``, which uses ``loud``. So the circles are found before anything is compiled, and a subgraph on one
isn't compiled.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from conductor._internal.node import SubgraphDefinition
from conductor._internal.record import GraphRecord

from .compile import Compiler
from .type import Definitions, Graph


def compile_record(record: GraphRecord, definitions: Definitions[Any]) -> Graph[Any]:
    """Compiles ``record``, and each subgraph in it once, and returns the graph.

    The subgraphs are found with a stack rather than by a call inside a call, so no depth of them raises. A subgraph is
    put on it again, with its compiler, before the subgraphs its own record names, so it comes after them in
    ``compilers``. The one exception is a subgraph on a circle, and those aren't compiled.

    Args:
        record: The graph record, which ``RecordValidator`` has read.
        definitions: The registry.
    """
    graphs: dict[tuple[str, int], Graph[Any]] = {}
    circles: dict[tuple[str, int], str] = {}
    outer = Compiler(record, definitions, graphs, circles, in_subgraph=False)
    compilers: dict[tuple[str, int], Compiler] = {}
    seen: set[tuple[str, int]] = set()
    stack: list[tuple[SubgraphDefinition, Compiler | None]] = [
        (definition, None) for definition in outer.subgraphs.values()
    ]
    while stack:
        definition, compiler = stack.pop()
        key = (definition.id, definition.version)
        if compiler is not None:  # the subgraphs it names are in compilers
            compilers[key] = compiler
        elif key not in seen:
            seen.add(key)
            compiler = Compiler(definition.graph, definitions, graphs, circles, in_subgraph=True)
            stack.append((definition, compiler))
            stack += [(inner, None) for inner in compiler.subgraphs.values()]
    circles |= _circles(compilers)
    for key, compiler in compilers.items():
        if key not in circles:
            graphs[key] = compiler.compile()
    return outer.compile()


def _circles(compilers: Mapping[tuple[str, int], Compiler]) -> dict[tuple[str, int], str]:
    """Returns the subgraphs that contain themselves, each with the first of its nodes, by id, that leads back to it.

    Two subgraphs are in one group when each contains the other, directly or through more. A subgraph contains itself
    when one of its nodes uses a subgraph of its own group, itself included. The groups are found by Kosaraju's
    algorithm: the subgraphs are taken outermost first, and each one's group is what uses it, directly or through more,
    and is in no group yet.

    Args:
        compilers: The compiler of each subgraph, by its id and version, each after the subgraphs it uses. On a circle,
            that is all but one of them.
    """
    used_by: dict[tuple[str, int], list[tuple[str, int]]] = {key: [] for key in compilers}
    for key, compiler in compilers.items():
        for inner in compiler.subgraphs.values():
            used_by[inner.id, inner.version].append(key)
    group: dict[tuple[str, int], tuple[str, int]] = {}
    for outermost in reversed(list(compilers)):
        stack = [outermost]
        while stack:
            key = stack.pop()
            if key not in group:
                group[key] = outermost
                stack += used_by[key]
    circles: dict[tuple[str, int], str] = {}
    for key, compiler in compilers.items():
        leading_back = [
            node_id
            for node_id, inner in compiler.subgraphs.items()
            if group[inner.id, inner.version] == group[key]
        ]
        if leading_back:
            circles[key] = min(leading_back)
    return circles
