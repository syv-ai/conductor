"""Where a graph's outputs may have no value on a run, for ``graph.outputs`` to say so.

A place in a graph has no value when it is ``None``, or when it is skipped. Take ``find -> double``, where
``find(name: str) -> int | None`` and ``double(n: int) -> int``. When ``find`` returns ``None``, ``double`` isn't
called, and its output is ``None`` too, though its type is ``int``. No one type says that, so it is worked out from
the whole graph here.

The rules are the ones a run follows (``RunOutcomes`` in ``run/outcomes.py``), asked of the types and not of values:

- An output may be ``None`` when its own type takes ``None``, or when its node may be left out because an input whose
  type doesn't take ``None`` may get it.
- A branch of a node left out that way is skipped, not ``None``. So is what reads only the branches of that node.
- An input that collects a loop leaves out what is missing per item. It gets no list at all only when the list
  looped over may be ``None``, or when something outside the loop may leave out every item.

So it matters how far into the loops a value is decided, and each question here names a ``depth``: the item is known
in that many of the loops around a node, outermost first. Say ``shout`` is inside the loop over ``lines.result``. At
depth 1 the question is what one call of ``shout`` gives. At depth 0 it is what every call gives, whichever the line.
A question about a node inside a subgraph may have the depth ``NOT_INSIDE``: no item is known, not even in the loops
around the subgraph node, so only what the subgraph node's inputs get has an answer.

A branch not taken is another matter. ``branches.py`` works those out when the graph is compiled, since compiling
checks edges by them. Nothing here is worked out until a host asks for ``graph.outputs``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Literal, NamedTuple, assert_never

from conductor._internal.base import NodePath

from .input import CollectingInput, ConstantInput, Edge, EdgeInput, GraphInput, Input, MissingInput
from .node import CompiledNode, CompiledSubgraphNode

#: The depth of a question about a node inside a subgraph, asked from outside the loops the subgraph node is in.
NOT_INSIDE = -1


class GraphInputGets(NamedTuple):
    """The reason "the graph input ``name`` gets ``None``", or "is skipped", for a subgraph's graph.

    A subgraph is worked out once, for every node that uses it. So its reasons name its graph inputs, and each such
    node looks up what its own inputs may get (``NoValue.with_inputs``).
    """

    name: str
    gets: Literal["none", "skipped"]


#: Why there may be no value somewhere. ``"type"`` is an output upstream, or the place itself, whose type takes ``None``.
Reason = GraphInputGets | Literal["type"]


class NoValue(NamedTuple):
    """Why a place in a graph may have no value. A place with no reasons always has one, but for a branch not taken.

    Attributes:
        none: The reasons it may be ``None``.
        skipped: The reasons it may be skipped because of a ``None``: a node that takes a branch is left out, so it
            takes none.
    """

    none: frozenset[Reason] = frozenset()
    skipped: frozenset[Reason] = frozenset()

    @classmethod
    def of_graph_input(cls, name: str) -> NoValue:
        """Returns the reasons of a subgraph's graph input: what the subgraph node's input ``name`` gets."""
        return cls(
            frozenset([GraphInputGets(name, "none")]), frozenset([GraphInputGets(name, "skipped")])
        )

    def with_inputs(self, inputs: Mapping[str, NoValue]) -> NoValue:
        """Returns the reasons as the graph around a subgraph node has them, given what the node's ``inputs`` may get."""

        def from_outside(reasons: frozenset[Reason]) -> frozenset[Reason]:
            return _union(
                frozenset([reason])
                if isinstance(reason, str)
                else getattr(inputs[reason.name], reason.gets)
                for reason in reasons
            )

        return NoValue(from_outside(self.none), from_outside(self.skipped))


_TAKES_NONE = NoValue(none=frozenset(["type"]))


class NoValues:
    """Where the nodes of one compiled graph may have no value.

    It goes through the nodes once, in the order they run in, and keeps what each needs for the nodes after it.
    """

    def __init__(
        self, nodes: Mapping[str, CompiledNode], graph_inputs: Mapping[str, NoValue]
    ) -> None:
        """Works out every node.

        Args:
            nodes: The graph's nodes, each after the nodes it reads from.
            graph_inputs: What each graph input may get, by name. One a caller gives isn't here: its value is of its
                type, and every input that takes it has that type.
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
        self._calls: dict[tuple[str, int], NoValue] = {}
        #: What each input of each subgraph node may get, by node id and depth.
        self._inputs: dict[tuple[str, int], dict[str, NoValue]] = {}
        for node in nodes.values():
            for depth in range(NOT_INSIDE, len(node.loops) + 1):
                inputs = {name: self._input(each, depth) for name, each in node.inputs.items()}
                if isinstance(node, CompiledSubgraphNode):
                    self._inputs[node.id, depth] = inputs
                else:
                    self._calls[node.id, depth] = NoValue(
                        none=_union(
                            inputs[name].none
                            for name, each in node.inputs.items()
                            if inputs[name].none and not each.port.whole.optional
                        ),
                        skipped=_union(each.skipped for each in inputs.values()),
                    )

    def output(self, path: NodePath, output: str, depth: int) -> NoValue:
        """Returns why ``output`` of the function node at ``path`` may have no value.

        Args:
            path: The node's path from this graph, such as ``("loud", "shout")`` for one inside the subgraph node
                ``loud``.
            output: The output's name.
            depth: In how many of the loops around the node the item is known. More than there are is all of them.
        """
        node = self._nodes[path[0]]
        around = min(depth, len(node.loops))
        if isinstance(node, CompiledSubgraphNode):
            inside = depth - len(node.loops) if around == len(node.loops) else NOT_INSIDE
            found = self._inside[node.id].output(path[1:], output, inside)
            return found.with_inputs(self._inputs[node.id, around])
        port, call = node.outputs[output], self._calls[node.id, around]
        # a type says what one call returns, so nothing about every item of a loop
        may_return_none = around == len(node.loops) and port.whole.optional
        own = _TAKES_NONE.none if may_return_none else frozenset[Reason]()
        if port.is_branch:
            return NoValue(own, call.skipped | call.none)
        return NoValue(call.none | own, call.skipped)

    def _input(self, node_input: Input, depth: int) -> NoValue:
        """Returns why an input may get no value for one call, when the item is known in ``depth`` loops."""
        match node_input:
            case ConstantInput() | MissingInput():
                return NoValue()
            case GraphInput(name=name):
                return self._graph_inputs.get(name, NoValue())
            case EdgeInput(sources=edges):
                return _any_of(self._edge(edge, depth) for edge in edges)
            case CollectingInput(port=port, series=series, loops=loops, sources=edges):
                every_item = _any_of(self._edge(edge, min(depth, len(loops))) for edge in edges)
                # further out, the run asks only what every item gets
                collected = self.output(*series, depth) if depth >= len(loops) else NoValue()
                none = collected.none if port.keeps_none_items else collected.none | every_item.none
                return NoValue(none, collected.skipped | every_item.skipped)
            case _:
                assert_never(node_input)

    def _edge(self, edge: Edge, depth: int) -> NoValue:
        """Returns why what ``edge`` carries may be no value, when the item is known in ``depth`` loops."""
        wired_to, own_depth = edge.wired_to, len(edge.loops)
        if edge.per_item and depth > own_depth:
            # one item of a list that is there, or one field of it
            item = self._nodes[wired_to.node].outputs[wired_to.output].type
            return _TAKES_NONE if edge.type.optional or item.optional else NoValue()
        value = self.output(edge.node, edge.output, depth)
        if edge.per_item or depth < own_depth or wired_to.field is None:
            return value
        return _any_of([value, _TAKES_NONE]) if edge.type.optional else value


def _any_of(places: Iterable[NoValue]) -> NoValue:
    """Returns the reasons of every one of ``places``."""
    none, skipped = zip(*places, strict=True)
    return NoValue(_union(none), _union(skipped))


def _union(reasons: Iterable[frozenset[Reason]]) -> frozenset[Reason]:
    """Returns every reason in ``reasons``."""
    return frozenset[Reason]().union(*reasons)
