"""Where a graph's outputs may have no value on a run, for ``graph.outputs`` to say so.

A place in a graph has no value when it is ``None``, or when it is skipped. Take ``find -> double``, where
``find(name: str) -> int | None`` and ``double(n: int) -> int``. When ``find`` returns ``None``, ``double`` isn't
called, and its output is ``None`` too, though its type is ``int``. No one type says that, so it is worked out from
the whole graph here.

The rules are the ones a run follows (``RunOutcomes`` in ``run/outcomes.py``), asked of the types and not of values:

- An output may be ``None`` when its own type takes ``None``, or when its node may be left out because an input whose
  type doesn't take ``None`` may get it.
- A branch of a node left out that way is skipped, not ``None``. A branch may be skipped on any call too, since the
  node may take another, and every output of a node switched off is. So is what reads one of them.
- A call of a node whose ``Policy`` says ``on_failure="skip"`` may fail, and then every output of it is skipped.
- An input that joins branches is skipped only when none of them is taken. So one that joins two of three may be
  skipped, and one that joins every branch of a node counts as always given a value (``_joined``). A call may give none
  of its branches a value, but no type says so. A node with one branch is the exception: it is there to be left out.
- An input that collects a loop leaves out what is missing per item. It gets no list at all only when the list
  looped over may be ``None``, or when something outside the loop may leave out every item.

So it matters how far into the loops a value is decided, and each question here names a ``depth``: the item is known
in that many of the loops around a node, outermost first. Say ``shout`` is inside the loop over ``lines.result``. At
depth 1 the question is what one call of ``shout`` gives. At depth 0 it is what every call gives, whichever the line.
A question about a node inside a subgraph may have the depth ``NOT_INSIDE``: no item is known, not even in the loops
around the subgraph node, so only what the subgraph node's inputs get has an answer.

``branches.py`` has another question about branches, which compiling asks: which of them a node needs, so that two
edges may share an input. Nothing here is worked out until a host asks for ``graph.outputs``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Literal, NamedTuple, assert_never

from conductor._internal.base import NodePath
from conductor._internal.port import Port

from .input import GRAPH, CollectingInput, ConstantInput, Edge, EdgeInput, Input, MissingInput
from .node import CompiledNode, CompiledSubgraphNode, RequiredBranch

#: The depth of a question about a node inside a subgraph, asked from outside the loops the subgraph node is in.
NOT_INSIDE = -1


class GraphInputGets(NamedTuple):
    """The reason "the graph input ``name`` gets ``None``, which it doesn't take", or "is skipped", for a subgraph's graph.
    With ``in_item``, one item of its list does.

    A subgraph is worked out once, for every node that uses it. So its reasons name its graph inputs, and each such
    node looks up what its own inputs may get (``WhyNoValue.with_inputs``).
    """

    name: str
    gets: Literal["none", "skipped"]
    in_item: bool = False


#: Why there may be no value somewhere: a branch may not be taken, a graph input may get none, or ``"inside"``, anything
#: else in the graph, such as an output whose type takes ``None`` or a node switched off. Only the first two are named,
#: since a join asks which branches are left out, and a subgraph node what its inputs get.
Reason = RequiredBranch | GraphInputGets | Literal["inside"]


class WhyNoValue(NamedTuple):
    """Why a place in a graph may have no value: the reasons for it, none for a place that always has one.

    Attributes:
        none: The reasons it may be ``None``.
        skipped: The reasons it may be skipped.
    """

    none: frozenset[Reason] = frozenset()
    skipped: frozenset[Reason] = frozenset()

    @classmethod
    def of_graph_input(cls, port: Port, *, in_subgraph: bool) -> WhyNoValue:
        """Returns the reasons of the graph input ``port``: a ``None`` its type takes, as an output of that type.

        A subgraph's also has what the subgraph node's input of that name gets.
        """
        given = _TAKES_NONE if port.whole.gives_none else cls()
        if not in_subgraph:
            return given
        return cls(
            given.none | {GraphInputGets(port.name, "none")},
            frozenset([GraphInputGets(port.name, "skipped")]),
        )

    @property
    def of_item(self) -> WhyNoValue:
        """The reasons of one item of a graph input's list, for the reasons of the graph input."""

        def in_item(reasons: frozenset[Reason]) -> frozenset[Reason]:
            return frozenset(
                reason._replace(in_item=True)
                for reason in reasons
                if isinstance(reason, GraphInputGets)
            )

        return WhyNoValue(in_item(self.none), in_item(self.skipped))

    def with_inputs(
        self, inputs: Mapping[str, WhyNoValue], items: Mapping[str, WhyNoValue]
    ) -> WhyNoValue:
        """Returns the reasons as the graph around a subgraph node has them, given what the node's ``inputs`` may get, and
        each of the ``items`` of those that get a list.

        A branch inside is just ``"inside"`` there, since no edge of that graph can join it with the others.
        """

        def from_outside(reasons: frozenset[Reason]) -> frozenset[Reason]:
            return _union(
                getattr((items if reason.in_item else inputs)[reason.name], reason.gets)
                if isinstance(reason, GraphInputGets)
                else _INSIDE
                for reason in reasons
            )

        return WhyNoValue(from_outside(self.none), from_outside(self.skipped))


_INSIDE: frozenset[Reason] = frozenset(["inside"])
_TAKES_NONE = WhyNoValue(none=_INSIDE)


class NoValues:
    """Where the nodes of one compiled graph may have no value.

    It goes through the nodes once, in the order they run in, and keeps what each needs for the nodes after it.
    """

    def __init__(
        self, nodes: Mapping[str, CompiledNode], graph_inputs: Mapping[str, WhyNoValue]
    ) -> None:
        """Works out every node.

        Args:
            nodes: The graph's nodes, each after the nodes it reads from.
            graph_inputs: Why each graph input may have no value, by name (``WhyNoValue.of_graph_input``).
        """
        self._nodes, self._graph_inputs = nodes, graph_inputs
        #: The same for the graph of each subgraph node, by node id. They come first, so a subgraph far inside others
        #: is worked out before what is around it, and never from within a question about it.
        self._inside = {
            node.id: node.inner._no_values_as_subgraph
            for node in nodes.values()
            if isinstance(node, CompiledSubgraphNode)
        }
        #: What a call of each function node may be, by node id and depth: left out for a ``None``, or skipped.
        self._calls: dict[tuple[str, int], WhyNoValue] = {}
        #: What each input of each subgraph node may get, by node id and depth.
        self._inputs: dict[tuple[str, int], dict[str, WhyNoValue]] = {}
        #: What one item of the list each input of each subgraph node gets may be, by node id.
        self._items: dict[str, dict[str, WhyNoValue]] = {}
        for node in nodes.values():
            if isinstance(node, CompiledSubgraphNode):
                self._items[node.id] = {
                    name: self._item(each) for name, each in node.inputs.items()
                }
            for depth in range(NOT_INSIDE, len(node.loops) + 1):
                inputs = {name: self._input(each, depth) for name, each in node.inputs.items()}
                if isinstance(node, CompiledSubgraphNode):
                    self._inputs[node.id, depth] = inputs
                else:
                    self._calls[node.id, depth] = WhyNoValue(
                        none=_union(each.none for each in inputs.values()),
                        skipped=_union(each.skipped for each in inputs.values()),
                    )

    def output(self, path: NodePath, output: str, depth: int) -> WhyNoValue:
        """Returns why ``output`` of the function node at ``path`` may have no value.

        Args:
            path: The node's path from this graph, such as ``("loud", "shout")`` for one inside the subgraph node
                ``loud``. ``GRAPH`` for a graph input.
            output: The output's name.
            depth: In how many of the loops around the node the item is known. More than there are is all of them.
        """
        if path == GRAPH:
            # one that only nodes switched off take isn't here
            return self._graph_inputs.get(output, WhyNoValue())
        node = self._nodes[path[0]]
        if node.off:
            return WhyNoValue(skipped=_INSIDE)
        around = min(depth, len(node.loops))
        if isinstance(node, CompiledSubgraphNode):
            inside = depth - len(node.loops) if around == len(node.loops) else NOT_INSIDE
            found = self._inside[node.id].output(path[1:], output, inside)
            return found.with_inputs(self._inputs[node.id, around], self._items[node.id])
        port, call = node.outputs[output], self._calls[node.id, around]
        # a node decides what it returns, and which branch it takes, per call, and never for every item of a loop
        returned = (
            _INSIDE if around == len(node.loops) and port.whole.gives_none else frozenset[Reason]()
        )
        failed = (
            _INSIDE
            if around == len(node.loops) and node.definition.policy.on_failure == "skip"
            else frozenset[Reason]()
        )
        if not port.is_branch:
            return WhyNoValue(call.none | returned, call.skipped | failed)
        not_taken = (
            frozenset([RequiredBranch(path, output, around)])
            if around == len(node.loops)
            else frozenset[Reason]()
        )
        return WhyNoValue(returned, call.skipped | call.none | not_taken | failed)

    def _input(self, node_input: Input, depth: int) -> WhyNoValue:
        """Returns why an input may get no value for one call, when the item is known in ``depth`` loops.

        A ``None`` that the input takes is a value. The input that an edge leads to decides that, by its own type. A
        node inside a subgraph gets what the subgraph node's input took, so a ``None`` refused there is no value here
        either.
        """
        found = self._arriving(node_input, depth)
        return self._read(node_input, found) if node_input.port.whole.optional else found

    def _item(self, node_input: Input) -> WhyNoValue:
        """Returns why one item of the list an input collects may be no value. An input that gets no list has none."""
        if not isinstance(node_input, CollectingInput):
            return WhyNoValue()
        inside = len(node_input.loops) + 1
        found = self._joined([self._edge(edge, inside) for edge in node_input.sources])
        return self._read(node_input, found) if node_input.port.keeps_none_items else found

    def _read(self, node_input: Input, found: WhyNoValue) -> WhyNoValue:
        """Returns ``found`` as an input that takes a ``None`` has it: with those refused by the subgraph node's input
        that the value came through."""
        refused_around = frozenset(
            reason
            for edge in node_input.sources
            if edge.is_from_graph_input
            for reason in found.none
            if isinstance(reason, GraphInputGets)
        )
        return found._replace(none=refused_around)

    def _arriving(self, node_input: Input, depth: int) -> WhyNoValue:
        """Returns why what arrives at an input may be no value, whether or not the input takes a ``None``."""
        match node_input:
            case ConstantInput() | MissingInput():
                return WhyNoValue()
            case EdgeInput(sources=edges):
                return self._joined([self._edge(edge, depth) for edge in edges])
            case CollectingInput(port=port, series=series, loops=loops, sources=edges):
                every_item = self._joined(
                    [self._edge(edge, min(depth, len(loops))) for edge in edges]
                )
                # Further out, the run asks only what every item gets. A graph input is in no loop of this graph, so
                # what its list lacks is known at any depth.
                known = depth >= len(loops) or series[0] == GRAPH
                collected = self.output(*series, depth) if known else WhyNoValue()
                none = collected.none if port.keeps_none_items else collected.none | every_item.none
                return WhyNoValue(none, collected.skipped | every_item.skipped)
            case _:
                assert_never(node_input)

    def _edge(self, edge: Edge, depth: int) -> WhyNoValue:
        """Returns why what ``edge`` carries may be no value, when the item is known in ``depth`` loops."""
        own_depth = len(edge.loops)
        if edge.per_item and depth > own_depth:
            # one item of a list that is there, or one field of it
            wired_to = edge.wired_to
            item = (
                edge.type
                if wired_to is None
                else self._nodes[wired_to.node].outputs[wired_to.output].type
            )
            none = _INSIDE if edge.type.gives_none or item.gives_none else frozenset[Reason]()
            if not edge.is_from_graph_input:
                return WhyNoValue(none)
            around = self._graph_inputs.get(edge.output, WhyNoValue()).of_item
            return WhyNoValue(none | around.none, around.skipped)
        value = self.output(edge.node, edge.output, depth)
        if edge.per_item or depth < own_depth or edge.field is None:
            return value
        return WhyNoValue(value.none | _INSIDE, value.skipped) if edge.type.gives_none else value

    def _joined(self, edges: list[WhyNoValue]) -> WhyNoValue:
        """Returns why an input may get no value from ``edges``, which come from different branches.

        On one call, the other edges are skipped when an edge's branch is taken. So a reason that takes the value from
        that edge then takes it from the input. A branch not taken is such a reason only when no other edge has a
        value instead: when every edge needs it, or when the edges leave a way open that none of them is on.
        """
        if len(edges) == 1:
            return edges[0]
        # further out than the branches are taken, an edge with no reasons has a value for some item
        if WhyNoValue() in edges:
            return WhyNoValue()
        ways = [
            frozenset(reason for reason in edge.skipped if isinstance(reason, RequiredBranch))
            for edge in edges
        ]
        needed_by_all = ways[0].intersection(*ways[1:])
        left_open = not self._one_is_always_taken([way - needed_by_all for way in ways])
        return WhyNoValue(
            _union(edge.none for edge in edges),
            _union(edge.skipped - way for edge, way in zip(edges, ways, strict=True))
            | needed_by_all
            | (_INSIDE if left_open else frozenset()),
        )

    def _one_is_always_taken(self, ways: list[frozenset[RequiredBranch]]) -> bool:
        """Whether every call goes one of ``ways``, each the branches that must be taken on it.

        Say ``route`` has the branches ``a`` and ``b``, and ``again`` reads ``b`` and has ``c`` and ``d``. The ways
        ``{a}``, ``{b, c}`` and ``{b, d}`` leave nothing open. Without the last, a call that takes ``b`` and ``d`` goes
        none of them. It looks for a node every way needs a branch of, and asks the same of the ways on each of
        that node's branches, until a way needs nothing more. A node with only one branch always leaves a way open.
        """
        # for each way, the branch it needs of each node; no call takes two branches of one node
        by_node = [{branch.node: branch.output for branch in way} for way in ways]
        possible = [
            taken for taken, way in zip(by_node, ways, strict=True) if len(taken) == len(way)
        ]
        to_ask = [possible]
        while to_ask:
            asked = to_ask.pop()
            if {} in asked:
                continue
            # a node every way needs is one the shortest way needs
            shortest = min(asked, key=len, default={})
            node = next((node for node in shortest if all(node in way for way in asked)), None)
            if node is None:
                return False
            by_branch: dict[str, list[dict[NodePath, str]]] = {
                name: [] for name, port in self._nodes[node[0]].outputs.items() if port.is_branch
            }
            if len(by_branch) == 1:
                return False
            for way in asked:
                by_branch[way.pop(node)].append(way)
            to_ask += by_branch.values()
        return True


def _union(reasons: Iterable[frozenset[Reason]]) -> frozenset[Reason]:
    """Returns every reason in ``reasons``."""
    return frozenset[Reason]().union(*reasons)
