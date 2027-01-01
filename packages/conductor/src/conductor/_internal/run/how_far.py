"""``HowFar``, how far a run is to go, and what it asks for to get there.

Take the graph ``fetch -> answer`` beside ``letter -> mail``, where ``fetch`` and ``letter`` each take a graph input.
``up_to=["answer"]`` calls ``fetch`` and ``answer``. So it asks for what those two need: that neither has a problem,
and that ``fetch``'s graph input has a value. Whatever ``mail`` lacks doesn't matter. With no ``up_to``, a run asks for
all of it.

``graph.with_inputs`` asks before there is a run, and ``run.resume`` and ``run.stream`` ask again. A run doesn't keep
``up_to``, so what they ask for may be more. ``graph.inputs_up_to`` says which graph inputs that is, and asks for
nothing. So it has an answer also when one of the nodes can't be called.
"""

from __future__ import annotations

import functools
from collections.abc import Collection
from typing import Any

from conductor._internal.graph import Graph
from conductor._internal.problem import InvalidCallError, call_problems
from conductor._internal.record import NodeRecord, graph_inputs_taken, sources_read

from .blueprint import BlueprintFunctionNode, with_all_upstream
from .validator import NodeIdsValidator


class HowFar:
    """How far a run of one graph is to go: up to the nodes named by ``up_to=``, or all the way.

    Making one checks the ids alone. ``check_problems`` and ``check_inputs`` ask for the rest.

    Attributes:
        up_to: The ids named, each once, or ``None`` for all of the graph. What a host gives may be an iterator, which
            can be read only once. So whoever says ``up_to`` twice, as ``graph.run`` does, gives these on.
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
        self.up_to: frozenset[str] | None = None
        if up_to is not None:
            own_nodes = {(node_id,) for node_id in graph.record.nodes}
            named = NodeIdsValidator(own_nodes, function=function, argument="up_to")(up_to)
            self.up_to = frozenset(node_id for (node_id,) in named)

    @functools.cached_property
    def nodes(self) -> frozenset[BlueprintFunctionNode] | None:
        """The function nodes named and every one they need. ``None`` means every node.

        A subgraph node that a named one reads is gone into only as far as the nodes behind the outputs read. A node
        that can't be called has no function node, but those it reads are here.
        """
        if self.up_to is None:
            return None
        blueprint = self._graph._blueprint
        named = blueprint.function_nodes_of({(node_id,) for node_id in self.up_to})
        read = map(blueprint.function_node_returning, sources_read(self._uncallable))
        return with_all_upstream([*named, *(node for node in read if node is not None)])

    @functools.cached_property
    def _uncallable(self) -> list[NodeRecord]:
        """The record of each node that can't be called, of those named and those they need. A run is refused then."""
        return self._graph._unfinished.records_for(self.up_to or ())

    @functools.cached_property
    def _graph_inputs(self) -> frozenset[str]:
        """The names of the graph inputs that ``nodes`` take, and that the records of the nodes that can't be called name."""
        blueprint = self._graph._blueprint
        taken = frozenset(
            name for node in self.nodes or () for name in blueprint.graph_inputs_read_by(node)
        )
        return taken | graph_inputs_taken(self._uncallable)

    def needs(self, graph_input: str) -> bool:
        """Returns whether a node takes the graph input ``graph_input`` on the way, so it must have a value."""
        return self.nodes is None or graph_input in self._graph_inputs

    def check_problems(self) -> None:
        """Refuses the problems on the nodes named and on every node they read, or all of the graph's.

        Raises:
            InvalidCallError: Those problems, as ``graph.problems`` has them.
        """
        problems = self._graph.problems
        if self.up_to is not None:
            problems = self._graph._unfinished.problems_for(self.up_to)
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
                [call_problems.missing_input("inputs", name, graph_input=name) for name in needed]
            )
