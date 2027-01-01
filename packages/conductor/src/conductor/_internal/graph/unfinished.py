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

from collections.abc import Collection

from conductor._internal.base import GraphInputEntry
from conductor._internal.problem import Problem, compile_problems
from conductor._internal.record import (
    GraphRecord,
    NodeRecord,
    graph_inputs_taken,
    sources_read,
)

#: The problems of a graph input itself, though each is reported at one of the node inputs that take it: inputs that
#: disagree on its type, and a default its type refuses.
_OF_A_GRAPH_INPUT = frozenset(
    {compile_problems.graph_input_used_two_ways.type, compile_problems.invalid_value.type}
)

#: The problems of the type a graph input declares. Each names the graph input, and is at no node.
_OF_A_DECLARED_TYPE = frozenset(
    {compile_problems.unknown_type.type, compile_problems.graph_input_type_invalid.type}
)


class Unfinished:
    """What the problems of one compiled graph stop. In a graph with no problems, that is nothing.

    A node can't be called when a problem is on it, or when it reads such a node, at any distance. A problem of a graph
    input is on every node that takes it. The compiler reports it at one of them, and which one depends on their ids, or
    at none where the type it declares can't be used. A problem of the graph's own outputs, or of a graph input nobody
    takes, is on no node.

    Attributes:
        nodes: The ids of the nodes that can't be called.
        untyped_inputs: The graph inputs that have no type now, so a value given for one can't be checked. The type
            it declares can't be used. Or it declares none, and the nodes that take it didn't compile or disagree on it,
            or no node takes it. They are sorted by name.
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
            typed_inputs: The graph inputs that the record or a compiled node gave a type.
        """
        self._record = record
        self._taking: dict[str, set[str]] = {}
        self._problems: list[tuple[Problem, frozenset[str]]] = []
        self.nodes: frozenset[str] = frozenset()
        self.untyped_inputs: tuple[str, ...] = ()
        if not problems:
            return
        for node_id, node_record in record.nodes.items():
            for graph_input in graph_inputs_taken([node_record]):
                self._taking.setdefault(graph_input, set()).add(node_id)
        self._problems = [(problem, self._nodes_with(problem)) for problem in problems]
        stopped = {node_id for _, node_ids in self._problems for node_id in node_ids}
        # Each node comes after those it reads. Only on a cycle it doesn't, and every node there has a problem.
        for node_id in order:
            if not stopped.isdisjoint(_nodes_read_by(record.nodes[node_id])):
                stopped.add(node_id)
        self.nodes = frozenset(stopped)
        used_two_ways = {
            problem.ctx["graph_input"]
            for problem in problems
            if problem.type == compile_problems.graph_input_used_two_ways.type
        }
        offered = record.inputs_offered.keys()
        not_taken = record.inputs.keys() - self._taking.keys() - set(typed_inputs)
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
                stack.extend(_nodes_read_by(self._record.nodes[node_id]))
        return [problem for problem, on in self._problems if not needed.isdisjoint(on)]

    def records_for(self, node_ids: Collection[str]) -> list[NodeRecord]:
        """Returns the record of each node that can't be called, of the nodes ``node_ids`` and every node they read.

        A node switched off reads no input, so it is left out, and so is a node that only it reads.
        """
        found: dict[str, NodeRecord] = {}
        # a node that can be called reads only nodes that can, so the walk ends there
        stack = [node_id for node_id in node_ids if node_id in self.nodes]
        while stack:
            node_id = stack.pop()
            node_record = self._record.nodes[node_id]
            if node_id not in found and not node_record.off:
                found[node_id] = node_record
                stack.extend(_nodes_read_by(node_record) & self.nodes)
        return list(found.values())

    def _nodes_with(self, problem: Problem) -> frozenset[str]:
        """Returns the ids of the nodes that ``problem`` is on."""
        if problem.type in _OF_A_DECLARED_TYPE:
            return frozenset(self._taking.get(str(problem.ctx["graph_input"]), ()))
        if not problem.loc:
            return frozenset()
        node_id, *place = map(str, problem.loc)
        if problem.type in _OF_A_GRAPH_INPUT:
            entry = self._record.nodes[node_id].inputs.get(place[0])
            # a constant its input refuses is an ``invalid_value`` too, of its own node alone
            if isinstance(entry, GraphInputEntry):
                return frozenset(self._taking[entry.graph_input])
        return frozenset({node_id})


def _nodes_read_by(node_record: NodeRecord) -> frozenset[str]:
    """Returns the id of each node that an edge into this one comes from."""
    return frozenset(source.node for source in sources_read([node_record]))
