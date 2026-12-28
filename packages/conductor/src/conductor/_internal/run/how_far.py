"""``HowFar``, how far a run is to go, and what it asks for to get there.

Take the graph ``fetch -> answer`` beside ``letter -> mail``, where ``fetch`` and ``letter`` each take a graph input.
``up_to=["answer"]`` calls ``fetch`` and ``answer``. So it asks for what those two need: that neither has a problem,
and that ``fetch``'s graph input has a value. Whatever ``mail`` lacks doesn't matter. With no ``up_to``, a run asks for
all of it.

``graph.with_inputs`` asks before there is a run, and ``run.resume`` and ``run.stream`` ask again. A run doesn't keep
``up_to``, so what they ask for may be more.
"""

from __future__ import annotations

import functools
from collections.abc import Collection
from typing import Any

from conductor._internal.graph import Graph
from conductor._internal.problem import InvalidCallError, call_problems

from .blueprint import BlueprintFunctionNode, with_all_upstream
from .validator import NodeIdsValidator


class HowFar:
    """How far a run of one graph is to go: up to the nodes named by ``up_to=``, or all the way.

    Making one checks the ids alone. ``check_problems`` and ``check_inputs`` ask for the rest.
    """

    def __init__(self, graph: Graph[Any], up_to: Collection[str] | None, *, function: str) -> None:
        """Checks ``up_to``.

        Args:
            graph: The graph.
            up_to: The ids of the nodes to go up to, as ``run.resume`` takes them. ``None`` means all of the graph.
            function: The function ``up_to`` is given to, for a refusal's message.

        Raises:
            InvalidCallError: ``invalid_argument`` if ``up_to`` isn't a list of ids, and ``node_not_in_graph`` for an id
                the graph has no node for.
        """
        self._graph = graph
        self._named = None
        if up_to is not None:
            own_nodes = {(node_id,) for node_id in graph.record.nodes}
            self._named = NodeIdsValidator(own_nodes, function=function, argument="up_to")(up_to)

    @functools.cached_property
    def nodes(self) -> frozenset[BlueprintFunctionNode] | None:
        """The function nodes named and every one they need. ``None`` means every node.

        A subgraph node that a named one reads is gone into only as far as the nodes behind the outputs read.
        """
        if self._named is None:
            return None
        return with_all_upstream(self._graph._blueprint.function_nodes_of(self._named))

    @functools.cached_property
    def _graph_inputs(self) -> frozenset[str]:
        """The names of the graph inputs that ``nodes`` take."""
        return frozenset(name for node in self.nodes or () for _, name in node.graph_inputs)

    def needs(self, graph_input: str) -> bool:
        """Returns whether the graph input ``graph_input`` must have a value to get this far."""
        return self.nodes is None or graph_input in self._graph_inputs

    def check_problems(self) -> None:
        """Refuses the problems on the nodes named and on every node they read, or all of the graph's.

        Raises:
            InvalidCallError: Those problems, as ``graph.problems`` has them.
        """
        problems = self._graph.problems
        if self._named is not None:
            problems = self._graph._unfinished.problems_for([node_id for (node_id,) in self._named])
        if problems:
            raise InvalidCallError(problems)

    def check_inputs(self, missing: Collection[str]) -> None:
        """Refuses a run that lacks a graph input it needs to get this far.

        Args:
            missing: The names of the graph inputs the run has no value for.

        Raises:
            InvalidCallError: One ``missing_input`` for each.
        """
        needed = [name for name in missing if self.needs(name)]
        if needed:
            raise InvalidCallError(
                [call_problems.missing_input("inputs", name, name=name) for name in needed]
            )
