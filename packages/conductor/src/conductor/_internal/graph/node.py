"""The nodes of a compiled graph.

There are two kinds. A ``CompiledFunctionNode`` is a node whose definition is a function, made with ``@node``. A
``CompiledSubgraphNode`` is a node whose definition is a whole other graph, made with ``subgraph()``. The compiler
in ``compile.py`` makes both.

The example graph used in this file::

    lines(text: str) -> Series[str]            # called once; returns ["a", "b"]
    shout(line: str, mark: str = "!") -> str   # wired to lines.result: called once per line
    join(texts: Series[str]) -> str            # wired to shout.result: called once, with ["A!", "B!"]

``shout`` compiles to a ``CompiledFunctionNode`` with ``id="shout"`` and ``loops=((("lines",), "result"),)``,
since it's called once per line. It has a compiled input for ``line`` (one item of ``lines.result``) and one for
``mark`` (the constant ``"!"``), and the output ``result: str``.

Nothing from a run is stored on a compiled node. It's made once, and every run uses it.
"""

from __future__ import annotations

import functools
import typing
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, NamedTuple

from conductor._internal.ask import AskValidator
from conductor._internal.base import SKIPPED, NodePath, Source, place_text, short_hash
from conductor._internal.node import (
    FunctionDefinition,
    ReturnValidator,
    SubgraphDefinition,
    code_text,
    return_shape,
)
from conductor._internal.port import Port, PortDescription

from .input import Edge, Input, path_in_outer_graph

if TYPE_CHECKING:
    from .type import Graph


class RequiredBranch(NamedTuple):
    """A branch that must be taken for a node to be called, or for an output to have a value.

    A branch is a function node's output whose default is ``SKIPPED`` (the reference has the rule, under
    "Branches"). Say ``route`` has the branches ``long`` and ``short``, and ``shout`` is wired to ``route.long``.
    Then ``shout`` is called only where ``route`` gave ``long`` a value, so it needs
    ``RequiredBranch(("route",), "long", depth=0)``.

    Compiling asks for these, to tell whether two edges may share an input: they may when they need different branches
    of one node drawn in the same graph, since those never both have a value. Two lists collected on different
    branches of one node are refused (``series_from_different_branches``), wherever that node is, a subgraph included.
    Describing a graph's outputs names a branch this way too, as a reason an output may be skipped (``no_value.py``).

    Attributes:
        node: The path of the function node the branch belongs to, from the graph being compiled. That's
            ``("route",)``, or ``("e", "route")`` for a node inside the subgraph node ``e``.
        output: The branch that must be taken.
        depth: How many loops that node is in. A node inside the loop over ``lines.result`` takes a branch once
            per line.
    """

    node: NodePath
    output: str
    depth: int

    def in_outer_graph(
        self, subgraph_path: NodePath, subgraph_loops: tuple[tuple[NodePath, str], ...]
    ) -> RequiredBranch:
        """Returns this branch of a subgraph's graph, named from the graph the subgraph node is in.

        Its node is named as ``path_in_outer_graph`` names it, and the loops the subgraph node is in count toward
        its depth, as ``loops_in_outer_graph`` puts them first.

        Args:
            subgraph_path: The subgraph node's path in the graph it is in.
            subgraph_loops: The loops the subgraph node is in, named from that graph.
        """
        return self._replace(
            node=path_in_outer_graph(subgraph_path, self.node),
            depth=len(subgraph_loops) + self.depth,
        )


class RequiredGraphInput(NamedTuple):
    """A graph input that must have a value for a node of a subgraph to be called.

    A subgraph is compiled once, for every node that uses it, so what its graph inputs get isn't known yet. A node
    inside names the ones it needs, and each subgraph node puts what its own input needs in their place
    (``CompiledSubgraphNode.required_by_input``). The graph inputs of a graph that is run always have a value, so nothing
    asks there.

    Attributes:
        name: The graph input.
    """

    name: str

    @property
    def depth(self) -> int:
        """Always 0: a graph input has one value for the whole graph, outside every loop."""
        return 0


@dataclass(frozen=True, kw_only=True)
class _CompiledNodeBase:
    """What both kinds of compiled node have. It's never made on its own.

    Attributes:
        id: The node's id in the graph record.
        loops: The loops the node is in, outermost first. Each is named by the node path and output of the list it
            loops over.
        inputs: The compiled input of each input, by name. Each one's ``port`` is the input as compiled. Inputs a
            ``compute_added_inputs`` hook added are included, and a type variable is replaced by the type
            that arrives.
        outputs: Each output, by name, as compiled: as the definition declares it, or as a ``compute_outputs``
            hook returned it.
        off: Whether the record switches the node off (``NodeRecord.off``). A run then never calls it, or any node
            inside it, and skips each of its calls.
    """

    id: str
    loops: tuple[tuple[NodePath, str], ...]
    inputs: dict[str, Input]
    outputs: dict[str, Port]
    off: bool

    def edge_reading(self, output: str) -> Edge:
        """Returns the edge that reads the whole of ``output``.

        Its ``node`` and ``output`` name the function node that returns the value, and the output there. Its
        ``loops`` are the loops that function node is in. For a function node, that's the node itself and its own
        loops. In the example, ``shout.edge_reading("result")`` has the ``node`` ``("shout",)`` and the loop over
        ``lines.result``.

        The ``node`` and ``output`` of ``lines.edge_reading("result")`` are ``("lines",)`` and ``"result"``. That's
        also how the loop over that list is named.
        """
        port = self.outputs[output]
        return Edge(
            Source(self.id, output),
            (self.id,),
            output,
            self.loops,
            port.type,
            per_item=port.is_series,
        )

    def described_outputs(self) -> dict[str, PortDescription]:
        """Returns each output as an editor shows it, by name.

        A waiting call shows its questions this way too, when its ``Ask`` sets no choices, suggestions or default.
        """
        return {name: port.description for name, port in self.outputs.items()}


@typing.final
@dataclass(frozen=True, kw_only=True)
class CompiledFunctionNode(_CompiledNodeBase):
    """A compiled node whose definition is a function, like ``shout`` in the example.

    Attributes:
        definition: The node definition, as its author declared it with ``@node``.
        required: What must be taken or have a value upstream for the node to be called. It is called with all its
            inputs, so it needs what each of them needs (``branches.py``).
    """

    definition: FunctionDefinition[..., Any]
    required: frozenset[RequiredBranch | RequiredGraphInput]

    @property
    def asks(self) -> bool:
        """Whether the node may stop to ask a person, as its ``@node(asks=True)`` says."""
        return self.definition.asks

    def code_fingerprint(self, outer_loops: tuple[tuple[NodePath, str], ...]) -> str:
        """Returns a short hash of what a call's outputs depend on, besides its arguments.

        That's the node's ``@node`` id and version, its code, the name and type of each input and output (limits and
        choices included), which outputs are branches, the loops it runs in, and whether it may ask a person.

        The loops it runs in are its own loops and, inside a subgraph, the loops the subgraph node is in. One
        compiled subgraph may be used in several places, so each blueprint node works its hash out with the loops
        of its own place (``BlueprintFunctionNode.code_fingerprint``). Moving a subgraph node into a loop changes
        the hash of every node inside it, as moving the nodes themselves into the loop would.

        The loops around the subgraph are written by their path in the outer graph, and the node's own loops by
        their path in its own graph, with ``"/"`` between the two. So a loop moved from around the subgraph node to
        inside its graph changes the hash too, even when the node that returns the list keeps its id. A node with
        no loops around its subgraph writes its own loops alone, so its hash is the same in every place it's used.

        A run can reuse calls from an earlier run (``with_inputs(previous=run)``), but only while this hash is the
        same. So the node is called again if it's redeclared under the same id and version with other code, an
        input or output of another type, limit or choice, other branches, other loops, or ``asks`` turned on or off.
        Branches are in it because an outcome that gave two outputs a value can't be reused once they are branches.

        ``asks`` is in the hash because the two kinds of node are reused differently. A node that may ask has each
        outcome reused once, in item order. One that may not has its outcomes reused any number of times. So the
        outcomes of one are never reused as the other's.

        The code is the function's own parsed source, so a new Python version keeps the hash, and the source of the
        definitions of its own package it uses, such as a prompt template or a helper (see ``read_code`` in
        ``node/source.py``). So a reworded prompt calls the node again. A function whose source can't be read, such
        as a lambda or one made by ``exec``, is hashed by its bytecode instead.

        Args:
            outer_loops: The loops around the subgraph this node is in, named from the outer graph. Empty for a node
                of the outer graph.
        """
        definition = self.definition
        ports = [
            (port.name, port.whole.reads_as)
            for port in (
                *(node_input.port for node_input in self.inputs.values()),
                *self.outputs.values(),
            )
        ]
        branches = [name for name, output in self.outputs.items() if output.is_branch]
        code = code_text(definition)
        # Each loop is written with place_text, like "e/split.result", not with repr. Waiting-call ids and saved
        # runs contain the hash, so it should change only when that text does.
        own = tuple([place_text(node, output) for node, output in self.loops])
        around = tuple([place_text(node, output) for node, output in outer_loops])
        loops = (*around, "/", *own) if around else own
        written = repr(
            (definition.id, definition.version, code, ports, branches, loops, definition.asks)
        )
        return short_hash(written.encode(), 8)

    @functools.cached_property
    def return_validator(self) -> ReturnValidator:
        """The validator that turns what the node's function returns into its outputs by name.

        For ``shout`` returning ``"B!"``, it gives ``{"result": "B!"}``. Built on the node's first call.
        """
        return ReturnValidator(return_shape(self.definition), self.outputs)

    @functools.cached_property
    def outputs_when_skipped(self) -> dict[str, Any]:
        """The outputs of the node when it isn't called because it's on a skipped branch.

        Every output is ``SKIPPED``. For ``shout``, that's ``{"result": SKIPPED}``.
        """
        return dict.fromkeys(self.outputs, SKIPPED)

    @functools.cached_property
    def outputs_when_none_input(self) -> dict[str, Any]:
        """The outputs of the node when it isn't called because an argument was ``None``, and its parameter doesn't
        take ``None``.

        An output that's a branch (``Port.is_branch``) is ``SKIPPED``, since it wasn't taken. Every other output
        is ``None``. For ``shout``, that's ``{"result": None}``. Say ``route`` has the branches ``short`` and
        ``long``, and one more output ``note`` that isn't a branch. Then it's
        ``{"short": SKIPPED, "long": SKIPPED, "note": None}``.
        """
        return {
            name: SKIPPED if output.is_branch else None for name, output in self.outputs.items()
        }

    @functools.cached_property
    def ask_validator(self) -> AskValidator:
        """The validator for an ``Ask`` the node raises. Built when the node first asks.

        It checks the ``Ask``'s choices, suggestions and default against the node's outputs, which the answer fills. If the node
        doesn't say ``asks=True``, every ``Ask`` is refused with ``ask_not_declared``.

        It's built here, after compiling, and not at ``@node``. That's because a generic node's outputs get their
        types when the graph is compiled. For ``pick[T](value: T) -> T``, ``choices=[1, 2]`` fits when ``value``
        comes from an ``int`` output, and is refused when it comes from a ``str`` one.
        """
        return AskValidator(self.outputs, asks=self.definition.asks)


@typing.final
@dataclass(frozen=True, kw_only=True)
class CompiledSubgraphNode(_CompiledNodeBase):
    """A compiled node whose definition is a subgraph.

    The subgraph's own record is compiled on its own, as ``inner``. When the graph runs, the function nodes inside
    it are called within this node's loops.

    The node's inputs and outputs are the graph inputs and outputs the subgraph's record declares, by name. It has
    no policy of its own (no retries, threads or timeouts), and its outputs are never reused as a whole. Each node
    inside follows its own policy, and a later run reuses the outputs of the nodes inside one by one. Both work just
    as they would if the nodes were drawn in the graph itself.

    The same goes for how a node outside gets its outputs. Take the subgraph ``documents -> lines -> shout``, used
    as the node ``e``. Its record declares the graph output ``shouted`` as ``shout.result``. ``lines`` is called
    once per document, and ``shout`` once per line. So a node outside wired to ``e.shouted`` is called once per line
    of each document if it takes one ``str``, and once per document if it takes a ``Series[str]``.

    ``outputs`` has the output as ``shout`` declares it (``str``), and ``edge_reading`` names the two loops. Its
    description says it's a list (``is_series``) of ``str``, with one level of list per loop.

    Attributes:
        definition: The node definition, as its author declared it with ``subgraph(...)``.
        inner: The subgraph's graph record, compiled on its own. It's never run on its own.
        required_by_input: What each input needs to have a value, by name. An output needs only what the inputs it
            reads inside need, since the nodes inside are called one by one.
        required_by_loops: What the lists the node loops over need. Every output needs that, since nothing inside is
            called without an item.
    """

    definition: SubgraphDefinition
    inner: Graph[Any]
    required_by_input: Mapping[str, frozenset[RequiredBranch | RequiredGraphInput]]
    required_by_loops: frozenset[RequiredBranch | RequiredGraphInput]

    @property
    def asks(self) -> bool:
        """Whether any function node inside the subgraph may stop to ask a person, at any depth (``inner.asks``)."""
        return self.inner.asks

    def edge_reading(self, output: str) -> Edge:
        """Returns the edge that reads the whole of ``output``.

        It's the edge that reads the graph output inside the subgraph, named from this graph
        (``Edge.in_outer_graph``). For ``e`` above, which is called once, ``edge_reading("shouted")`` has the
        ``node`` ``("e", "shout")``. Its ``loops`` are the loop over ``e/documents.result``, then the loop over
        ``e/lines.result``.

        A loop inside is named by the path of the node inside, from this graph, and its output. So two outputs
        returned in the same loop inside name the same loop. A node outside that reads both is then called once per
        item, with both values of that item.

        Say the subgraph ``s`` is ``chars -> upper``, and its record declares ``chars.result`` as the graph output
        ``parts``. Then ``s.edge_reading("parts")`` has the ``node`` ``("s", "chars")`` and the ``output``
        ``"result"``. That's also how ``upper``'s output names the loop over ``parts``.
        """
        edge = self.inner._edge_reading(output).in_outer_graph((self.id,), self.loops)
        return replace(edge, wired_to=Source(self.id, output), type=self.outputs[output].type)

    def described_outputs(self) -> dict[str, PortDescription]:
        """Returns each output as an editor shows it, by name: as its subgraph's graph describes its outputs (``inner.outputs``).

        For ``e`` above, ``shouted`` is described as ``shout``'s ``result``: the type ``str``, ``is_series`` true,
        and the ``loops`` ``["documents.result", "lines.result"]``. That's a list per document of a list per line
        of ``str``.
        """
        return dict(self.inner.outputs)


#: One node of a compiled graph: a function, or a subgraph.
CompiledNode = CompiledFunctionNode | CompiledSubgraphNode
