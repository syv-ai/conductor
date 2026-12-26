"""Compiling a graph record together with the subgraphs in it, for ``Graph.compile``.

A record names subgraphs as it names any node, and a subgraph's own record may name more. ``compile_record`` compiles
each of those records once, however many nodes use it, and a subgraph always before the graphs that use it. ``Compiler``
in ``compile.py`` compiles one record.

Take a graph with the nodes ``first`` and ``second``, which both use the subgraph ``loud``. The record of ``loud`` is
compiled once, and both nodes get that one compiled graph. Say ``loud`` has a node ``shout`` with a problem. Then the
graph has that problem twice, at ``("first", "shout")`` and at ``("second", "shout")``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from conductor._internal.node import SubgraphDefinition
from conductor._internal.problem import Problem, compile_problems
from conductor._internal.record import GraphRecord

from .compile import Compiler, ProblemsInside
from .type import Definitions, Graph


def compile_record(record: GraphRecord, definitions: Definitions[Any]) -> Graph[Any]:
    """Compiles ``record``, and each subgraph in it once, and returns the graph.

    The records are compiled with a stack rather than by a call inside a call. A subgraph is put on it again, with its
    compiler, before the subgraphs its own record names, so it is compiled after them. The one exception is a subgraph
    that contains itself: the last one on the circle is compiled while the first still waits.

    Args:
        record: The graph record, which ``RecordValidator`` has read.
        definitions: The registry.
    """
    graphs: dict[tuple[str, int], Graph[Any]] = {}
    broken: dict[tuple[str, int], list[Problem | ProblemsInside]] = {}
    outer = Compiler(record, definitions, graphs, in_subgraph=False)
    seen: set[tuple[str, int]] = set()
    stack: list[tuple[SubgraphDefinition, Compiler | None]] = [
        (definition, None) for definition in outer.subgraphs
    ]
    while stack:
        definition, compiler = stack.pop()
        key = (definition.id, definition.version)
        if compiler is not None:  # the subgraphs it names are compiled
            compiler.compile()
            if compiler.problems:
                broken[key] = compiler.problems
            else:
                graphs[key] = compiler.graph([])
        elif key not in seen:
            seen.add(key)
            compiler = Compiler(definition.graph, definitions, graphs, in_subgraph=True)
            stack.append((definition, compiler))
            stack += [(inner, None) for inner in compiler.subgraphs]
    outer.compile()
    return outer.graph(_every_problem(outer.problems, broken))


def _every_problem(
    found: Sequence[Problem | ProblemsInside],
    broken: Mapping[tuple[str, int], Sequence[Problem | ProblemsInside]],
) -> list[Problem]:
    """Returns the problems of a graph, with those inside its subgraphs, each in the place of its subgraph node.

    A problem inside a subgraph has the ids of the subgraph nodes it is inside put in front of its ``loc``. The node
    that leads back to a subgraph it is inside gets ``subgraph_contains_itself``.

    Each node of the graph lists the problems of a subgraph once, at the first place inside it that uses the subgraph.
    A subgraph is mended in one place, and the places that use it can be many more than there are subgraphs.

    Args:
        found: What the graph's own compiler found.
        broken: What the compiler of each subgraph with problems found, by the subgraph's id and version.
    """
    problems: list[Problem] = []
    # the subgraphs the walk is inside, outermost first, each with the id of the node that uses it
    inside: dict[tuple[str, int], str] = {}
    listed: set[tuple[str, int]] = set()
    walks: list[Iterator[Problem | ProblemsInside]] = [iter(found)]
    while walks:
        match next(walks[-1], None):
            case None:
                walks.pop()
                if inside:
                    inside.popitem()
            case Problem() as problem if not inside:
                problems.append(problem)
            case Problem() as problem:
                loc = (*inside.values(), *problem.loc)
                problems.append(problem.model_copy(update={"loc": loc}))
            case ProblemsInside(node_id, subgraph):
                if not inside:
                    listed.clear()
                if subgraph in inside:
                    problems.append(
                        compile_problems.subgraph_contains_itself(
                            *inside.values(), node_id, node=subgraph[0]
                        )
                    )
                elif subgraph not in listed:
                    listed.add(subgraph)
                    inside[subgraph] = node_id
                    walks.append(iter(broken[subgraph]))
    return problems
