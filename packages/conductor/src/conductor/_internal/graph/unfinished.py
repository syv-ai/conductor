"""What a problem in a graph stops: which nodes can't be called, and which graph inputs have no type.

A person draws a graph, and half of it isn't done yet. The nodes that are done can still be run, with ``up_to=``. Take
this graph, where ``loud`` has no value for its input::

    lines(text: str) -> Series[str]     # done
    loud(line: str) -> str              # input_has_no_value
    join(texts: Series[str]) -> str     # wired to loud.result

``loud`` can't be called, since a problem is on it. Nor can ``join``, since it reads ``loud``. ``lines`` can. This is
the one place that says so, and that says which problems stand in the way of a node (``Unfinished.problems_for``).
"""

from __future__ import annotations

from collections.abc import Collection, Iterator

from conductor._internal.problem import Problem, compile_problems
from conductor._internal.record import (
    GraphInputEntry,
    GraphRecord,
    NodeRecord,
    SourcesEntry,
    graph_inputs_taken,
)

#: The problems of a graph input itself, though each is reported at one of the node inputs that take it: inputs that
#: disagree on its type, and a default its type refuses.
_OF_A_GRAPH_INPUT = frozenset(
    {compile_problems.graph_input_used_two_ways.code, compile_problems.invalid_value.code}
)


class Unfinished:
    """What the problems of one compiled graph stop. In a graph with no problems, that is nothing.

    A node can't be called when a problem is on it, or when it reads such a node, at any distance. A problem of a graph
    input is on every node that takes it. The compiler reports it at one of them, and which one depends on their ids. A
    problem of the graph's own outputs, or of a graph input nobody takes, is on no node.

    Attributes:
        nodes: The ids of the nodes that can't be called.
        untyped_inputs: The graph inputs that have no type now, so a value given for one can't be checked. The nodes
            that take it didn't compile or disagree on its type, or no node takes it. They are sorted by name.
    """

    def __init__(
        self,
        record: GraphRecord,
        order: Collection[str],
        problems: list[Problem],
        typed_inputs: Collection[str],
    ) -> None:
        """Works out what the problems stop.

        Args:
            record: The graph's record.
            order: The id of every node of the record, in the order they run in.
            problems: The graph's problems.
            typed_inputs: The graph inputs that a compiled node gave a type.
        """
        self._record = record
        self._problems: list[tuple[Problem, frozenset[str]]] = []
        self.nodes: frozenset[str] = frozenset()
        self.untyped_inputs: tuple[str, ...] = ()
        if not problems:
            return
        self._problems = [(problem, self._nodes_with(problem)) for problem in problems]
        stopped = {node_id for _, node_ids in self._problems for node_id in node_ids}
        # Each node comes after those it reads. Only on a cycle it doesn't, and every node there has a problem.
        for node_id in order:
            if not stopped.isdisjoint(_read_by(record.nodes[node_id])):
                stopped.add(node_id)
        self.nodes = frozenset(stopped)
        used_two_ways = {
            problem.ctx["graph_input"]
            for problem in problems
            if problem.type == compile_problems.graph_input_used_two_ways.code
        }
        offered = record.inputs_offered.keys()
        not_taken = record.inputs.keys() - graph_inputs_taken(record.nodes.values())
        self.untyped_inputs = tuple(
            sorted((offered - (set(typed_inputs) - used_two_ways)) | not_taken)
        )

    def problems_for(self, node_ids: Collection[str]) -> list[Problem]:
        """Returns the problems on the nodes ``node_ids`` and on every node they read, in the graph's order.

        There are none exactly when all of ``node_ids`` can be called.
        """
        if self.nodes.isdisjoint(node_ids):
            return []
        needed: set[str] = set()
        stack = list(node_ids)
        while stack:
            # an edge may name a node the record doesn't have, which is a problem on the node it leads to
            if (node_id := stack.pop()) not in needed and node_id in self._record.nodes:
                needed.add(node_id)
                stack.extend(_read_by(self._record.nodes[node_id]))
        return [problem for problem, on in self._problems if not needed.isdisjoint(on)]

    def _nodes_with(self, problem: Problem) -> frozenset[str]:
        """Returns the ids of the nodes that ``problem`` is on."""
        if not problem.loc:
            return frozenset()
        node_id, *place = map(str, problem.loc)
        if problem.type in _OF_A_GRAPH_INPUT:
            entry = self._record.nodes[node_id].inputs.get(place[0])
            # a constant its input refuses is an ``invalid_value`` too, of its own node alone
            if isinstance(entry, GraphInputEntry):
                return self._taking(entry.graph_input)
        return frozenset({node_id})

    def _taking(self, graph_input: str) -> frozenset[str]:
        """Returns the ids of the nodes that take the graph input ``graph_input``."""
        return frozenset(
            node_id
            for node_id, node_record in self._record.nodes.items()
            if graph_input in graph_inputs_taken([node_record])
        )


def _read_by(node_record: NodeRecord) -> Iterator[str]:
    """Yields the id of each node that an edge into this one comes from."""
    for entry in node_record.inputs.values():
        if isinstance(entry, SourcesEntry):
            for source in entry.sources:
                yield source.node
