"""The compiled inputs of a node: for each input, where its value comes from.

The compiler works this out once, when the graph is compiled, and every run uses it.

The example graph used in this file::

    lines(text: str) -> Series[str]            # called once; returns ["a", "b"]
    shout(line: str, mark: str = "!") -> str   # wired to lines.result: called once per line
    join(texts: Series[str]) -> str            # wired to shout.result: called once, with ["A!", "B!"]

Each input of a compiled node is an ``Input``, which is one of four kinds:

- ``shout.mark`` is a ``ConstantInput``. It's ``"!"`` on every call.
- ``shout.line`` is an ``EdgeInput``. Each call gets one value through an edge, here one item of ``lines.result``.
  ``lines.text`` is one too. A graph input is an output whose value the caller gives, and to the nodes of the graph it
  is an output of the graph itself, whose path is ``GRAPH``.
- ``join.texts`` is a ``CollectingInput``. A call gets one value per item of a loop, as a list. Here, that's what
  ``shout`` returned for each line.
- A ``MissingInput`` gets no value, because the graph has a problem there. Such a graph never runs.

Every kind has ``port``, ``sources`` and ``loops``, so code that only needs those doesn't have to check the kind.
``sources`` has one ``Edge`` per edge into the input. An input with no edge into it has no sources and no loops.

A loop means a node is called once per item of a list. A loop is named by that list: the path of the function
node that returns it, and the output's name. That's so even when the list comes out of a subgraph node, as in
``(("loud", "split"), "result")``. A list the caller gives is named by its graph input, as in ``(GRAPH, "texts")``.

A compiled input writes its paths from the graph its node is in, and a path always names a function node, never a
subgraph node. A subgraph is never called itself, only the functions inside it. One compiled subgraph may be used as
a node in many places. Its outer graph is the graph the subgraph node is in. ``in_outer_graph`` names an edge, an
input, a loop or a path of the subgraph's graph from its outer graph: the subgraph node's path goes in front of every
path, and its loops in front of every list of loops. A subgraph node names its outputs that way. The run blueprint
(``run/blueprint.py``) names every input inside a subgraph that way too, once per place, so a run reads full paths
only.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, ClassVar, final

from conductor._internal.base import NodePath, Source, place_text
from conductor._internal.port import Port
from conductor._internal.types import Type

#: The path of a graph itself, seen from its nodes. Its outputs there are the graph inputs. From the graph around it, it
#: is the path of the subgraph node (``path_in_outer_graph``), and they are that node's inputs.
GRAPH: NodePath = ()


@final
@dataclass(frozen=True, slots=True)
class Edge:
    """What one edge into an input carries, as compiled. An input has one ``Edge`` per edge.

    In ``lines -> shout -> join``, the edge from ``lines.result`` gives ``shout`` one item of the list per call::

        Edge(Source("lines", "result"), ("lines",), "result", (), Type(str), per_item=True)

    The edge from ``shout.result`` gives ``join`` what one call of ``shout`` returned. That call was inside the
    loop over ``lines.result``::

        Edge(Source("shout", "result"), ("shout",), "result", ((("lines",), "result"),), Type(str), per_item=False)

    Say ``shout`` is inside the subgraph node ``loud``, and the edge is wired to ``loud.result``. Then the edge is
    ``Edge(Source("loud", "result"), ("loud", "shout"), "result", ...)``. An edge from the field ``email`` of the
    output ``split.result`` has ``Source("split", "result", "email")``.

    Attributes:
        wired_to: What the graph record wires the edge to: an output, and the field of the record it returns, or
            ``None`` for the whole output. Problems name the edge by it. It always names the output as the graph the
            edge is drawn in does, even in an edge that ``in_outer_graph`` names from another graph. ``None`` for an
            edge from a graph input, which is always read whole.
        node: The path of the function node that returns the output. That's ``("shout",)``, or
            ``("loud", "shout")`` for an output of the subgraph node ``loud``. ``GRAPH`` for a graph input.
        output: The output's name on that function node.
        loops: The loops that function node is in, outermost first. Each is the node path and output of the list
            it loops over.
        type: The type of the value the edge carries.
        per_item: Whether the output is a ``Series`` that the edge gives one item of per call. If so, the node the
            edge leads to is inside the loop over it, ``(node, output)``.
    """

    wired_to: Source | None
    node: NodePath
    output: str
    loops: tuple[tuple[NodePath, str], ...]
    type: Type
    per_item: bool

    @classmethod
    def from_graph_input(cls, name: str, port: Port) -> Edge:
        """Returns the edge that reads the graph input ``name``, as it reads an output of the type of ``port``."""
        return cls(None, GRAPH, name, (), port.type, per_item=port.is_series)

    @property
    def is_from_graph_input(self) -> bool:
        """Whether the edge reads a graph input, of the graph it is drawn in."""
        return self.wired_to is None

    @property
    def field(self) -> str | None:
        """The field of the output's value the edge reads, or ``None`` for the whole value."""
        return None if self.wired_to is None else self.wired_to.field

    @property
    def text(self) -> str:
        """What the edge is wired to, as text: ``"lines.result"``, or ``"text"`` for a graph input."""
        return place_text(GRAPH, self.output) if self.wired_to is None else str(self.wired_to)

    @property
    def loops_of_value(self) -> tuple[tuple[NodePath, str], ...]:
        """The loops a node must be in to get one value from this edge, outermost first.

        These are the loops of the function node the edge comes from. For an edge that gives one item of a
        ``Series``, the loop over that ``Series`` is added at the end.
        """
        return (*self.loops, (self.node, self.output)) if self.per_item else self.loops

    def in_outer_graph(
        self, subgraph_path: NodePath, subgraph_loops: tuple[tuple[NodePath, str], ...]
    ) -> Edge:
        """Returns this edge of a subgraph's graph, named from the graph the subgraph node is in.

        The subgraph node's path goes in front of ``node``, and the loops follow the subgraph node's own. Say
        ``loud``'s graph has the edge from ``shout.result``, and ``loud`` is inside the loop over ``lines.result``.
        From outside, the edge's ``node`` is ``("loud", "shout")`` and its ``loops`` are
        ``((("lines",), "result"),)``.

        ``wired_to`` stays as it is, since it names the edge in the graph it was drawn in.

        Args:
            subgraph_path: The subgraph node's path in the graph it is in.
            subgraph_loops: The loops the subgraph node is in, named from that graph.
        """
        return replace(
            self,
            node=path_in_outer_graph(subgraph_path, self.node),
            loops=loops_in_outer_graph(subgraph_path, subgraph_loops, self.loops),
        )


def loops_in_outer_graph(
    subgraph_path: NodePath,
    subgraph_loops: tuple[tuple[NodePath, str], ...],
    loops: tuple[tuple[NodePath, str], ...],
) -> tuple[tuple[NodePath, str], ...]:
    """Returns loops of a subgraph's graph, named from the graph the subgraph node is in.

    They come after the subgraph node's own loops, and each list's node gets the subgraph node's path in front. Say
    ``loud`` is inside the loop over ``lines.result``, and its graph has the loop over ``split.result``. From
    outside, that's ``((("lines",), "result"), (("loud", "split"), "result"))``.

    Args:
        subgraph_path: The subgraph node's path in the graph it is in.
        subgraph_loops: The loops the subgraph node is in, named from that graph.
        loops: The loops as the subgraph's graph names them.
    """
    return (
        *subgraph_loops,
        *[(path_in_outer_graph(subgraph_path, node), output) for node, output in loops],
    )


def path_in_outer_graph(subgraph_path: NodePath, node_path: NodePath) -> NodePath:
    """Returns the path of a node of a subgraph's graph, named from the graph the subgraph node is in.

    ``("split",)`` inside ``loud`` is ``("loud", "split")`` from outside.

    Args:
        subgraph_path: The subgraph node's path in the graph it is in.
        node_path: The node's path as the subgraph's graph names it.
    """
    return (*subgraph_path, *node_path)


def inside_a_subgraph_node(node_path: NodePath) -> bool:
    """Returns whether the function node at ``node_path`` is inside a subgraph node, not drawn in the graph itself.

    A path always names a function node. One drawn in the graph is named by its id alone, like ``("split",)``. One
    inside a subgraph node is named with the subgraph node's path in front (``path_in_outer_graph``), like
    ``("loud", "split")``. So a path of more than one part is inside a subgraph node, and its first part is that
    subgraph node's id.
    """
    return len(node_path) > 1


# -- how an input gets its value ----------------------------------------------------------------


@final
@dataclass(frozen=True, slots=True)
class ConstantInput:
    """An input that gets the same value on every call of every run.

    The value is the constant written in the graph record, or else the input's default. In the example,
    ``shout.mark`` is ``ConstantInput(mark, "!")``.

    Attributes:
        port: The input, as its node declares it.
        value: The value, already checked and converted by the input's type. Each run gets its own copy of it, made
            when the run is made (``RunOutcomes.constants``), so the compiled graph's value is never handed to a node.
        sources: Always empty, since no edge leads to the input.
        loops: Always empty, since the value isn't made in a loop.
    """

    port: Port
    value: Any
    sources: ClassVar[tuple[Edge, ...]] = ()
    loops: ClassVar[tuple[tuple[NodePath, str], ...]] = ()


@final
@dataclass(frozen=True, slots=True)
class MissingInput:
    """An input that gets no value, because the graph has a problem there.

    For example, ``join.texts`` wired to an output that ``shout`` doesn't have. A graph like that never runs. The
    node is still kept in the compiled graph, so an editor can draw it with this input shown as unset.

    Attributes:
        port: The input, as its node declares it.
        sources: Always empty, since no usable edge leads to the input.
        loops: Always empty.
    """

    port: Port
    sources: ClassVar[tuple[Edge, ...]] = ()
    loops: ClassVar[tuple[tuple[NodePath, str], ...]] = ()


@final
@dataclass(frozen=True, slots=True)
class EdgeInput:
    """An input that gets one value through its edges on each call.

    In the example, ``shout.line`` gets one item of ``lines.result`` per call, so its ``loops`` is the loop over
    ``lines.result``. ``lines.text`` gets the value of the graph input ``text``, in no loop.

    Attributes:
        port: The input, as its node declares it.
        sources: What each edge into the input carries. With several edges, each comes from a different branch of
            one node, and a call gets the value from the branch that has one.
        loops: The loops the node must be in to get the value, outermost first. These come from the edges, which
            all have the same ones.
    """

    port: Port
    sources: tuple[Edge, ...]
    loops: tuple[tuple[NodePath, str], ...]

    def in_outer_graph(
        self, subgraph_path: NodePath, subgraph_loops: tuple[tuple[NodePath, str], ...]
    ) -> EdgeInput:
        """Returns this input of a node in a subgraph's graph, named from the graph the subgraph node is in.

        Its edges and loops are named as ``Edge.in_outer_graph`` names them.

        Args:
            subgraph_path: The subgraph node's path in the graph it is in.
            subgraph_loops: The loops the subgraph node is in, named from that graph.
        """
        return replace(
            self,
            sources=tuple(
                edge.in_outer_graph(subgraph_path, subgraph_loops) for edge in self.sources
            ),
            loops=loops_in_outer_graph(subgraph_path, subgraph_loops, self.loops),
        )


@final
@dataclass(frozen=True, slots=True)
class CollectingInput:
    """A ``Series`` input that gets one value per item of a loop, collected into a list.

    In the example, ``join.texts`` collects the loop over ``lines.result``. Its ``series`` is ``lines.result`` and
    its one source is ``shout.result``, so ``join`` is called once, with ``["A!", "B!"]``. A ``Table`` input wired
    to rows collects them the same way.

    Attributes:
        port: The input, as its node declares it.
        series: The list whose loop the input collects, as the node path and the output:
            ``(("lines",), "result")``.
        loops: The loops the node must be in to get the list, outermost first. These are the loops of the node
            that returns ``series``. The loop over ``series`` itself isn't one of them.
        sources: What each edge into the input carries for one item. Several edges come from different branches
            of one node, as for any input.
    """

    port: Port
    series: tuple[NodePath, str]
    loops: tuple[tuple[NodePath, str], ...]
    sources: tuple[Edge, ...]

    def in_outer_graph(
        self, subgraph_path: NodePath, subgraph_loops: tuple[tuple[NodePath, str], ...]
    ) -> CollectingInput:
        """Returns this input of a node in a subgraph's graph, named from the graph the subgraph node is in.

        Its ``series``, edges and loops are named as ``Edge.in_outer_graph`` names them.

        Args:
            subgraph_path: The subgraph node's path in the graph it is in.
            subgraph_loops: The loops the subgraph node is in, named from that graph.
        """
        return replace(
            self,
            series=(path_in_outer_graph(subgraph_path, self.series[0]), self.series[1]),
            loops=loops_in_outer_graph(subgraph_path, subgraph_loops, self.loops),
            sources=tuple(
                edge.in_outer_graph(subgraph_path, subgraph_loops) for edge in self.sources
            ),
        )


#: One input of a compiled node: one of the four kinds above.
Input = ConstantInput | MissingInput | EdgeInput | CollectingInput


def reads_whole_graph_input(node_input: EdgeInput | CollectingInput) -> bool:
    """Whether an input gets the whole value of a graph input on every call.

    A ``Series`` graph input is read whole by a ``Series`` or a ``Table`` input, and one item per call by any other.
    """
    edge = node_input.sources[0]
    return edge.is_from_graph_input and edge.per_item == isinstance(node_input, CollectingInput)
