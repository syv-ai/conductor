"""The run blueprint: the plan every run of one graph follows.

A compiled graph can have subgraph nodes, but a subgraph is never called. Only the functions inside it are. So
conductor flattens a graph into a blueprint: every function node of the graph and of its subgraphs, in the order a
run tries them, with what each call reads. The ``Graph`` builds it when it is first needed and keeps it, and every
run of the graph shares it. Nothing in it belongs to one run.

The example in this file. ``loud`` is the subgraph ``strip -> shout``, used as one node of an outer graph::

    lines(text: str) -> Series[str]     # called once; returns ["a", "b"]
    loud                                # wired to lines.result: its nodes are called once per line
        strip(line: str) -> str
        shout(line: str) -> str
    join(texts: Series[str]) -> str     # wired to loud.result: called once, with ["A!", "B!"]

The compiled graph has three nodes: ``lines``, ``loud`` and ``join``. The blueprint has four function nodes:
``lines``, ``loud/strip``, ``loud/shout`` and ``join``, each a ``BlueprintFunctionNode``. It also has ``loud``
itself, as a ``BlueprintSubgraphNode`` with no outcomes of its own.

Inside a compiled graph, a node is named by its path from that graph. A run names it by its full path from the
outer graph instead, which is the subgraph node's path followed by the inner path. The blueprint names every node,
loop and input that way once, when it's built (``Edge.in_outer_graph``), so a run never asks which graph an input
was compiled in:

- ``join.texts`` is wired to ``loud.result``, which the function node ``("loud", "shout")`` returns. ``join`` is
  in the outer graph, so its path is already full.
- ``loud/shout``'s ``line`` reads ``("strip",)``, as ``loud``'s graph names it. In a run that is
  ``("loud", "strip")``.
- ``loud/strip``'s input is wired to a graph input of the subgraph. A call gets it as ``loud``'s input gives it, which
  is one item of ``lines.result``. ``loud``'s input reads the value first, by its own type, and then ``strip``'s does
  (``BlueprintInput``).
- ``loud/strip`` and ``loud/shout`` are inside the loop over ``lines.result``, because ``loud`` is. A blueprint
  node names its loops by full paths too.

``RunOutcomes`` in ``outcomes.py`` uses the blueprint to work out each call's arguments.
"""

from __future__ import annotations

import dataclasses
import functools
import typing
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from conductor._internal.base import (
    ItemIndexes,
    Loc,
    NodePath,
    Source,
    place_text,
)
from conductor._internal.graph import (
    GRAPH,
    CollectingInput,
    CompiledFunctionNode,
    CompiledNode,
    CompiledSubgraphNode,
    ConstantInput,
    EdgeInput,
    Graph,
    Input,
    MissingInput,
    loops_in_outer_graph,
    path_in_outer_graph,
    reads_whole_graph_input,
)
from conductor._internal.node import (
    EventValidator,
    FunctionDefinition,
    NodeDefinition,
    Policy,
    is_async,
    shared_running_calls,
)
from conductor._internal.port import Port

from .validator import EdgeValidator, ValueCheck


@typing.final
@dataclass(frozen=True, eq=False, slots=True)
class BlueprintInput:
    """One input of a node in a run: where its value comes from, and the inputs that read it on the way.

    ``loud/strip``'s ``line`` gets the whole of ``loud``'s ``line``, which gets one item of ``lines.result``. So its value
    comes through the edge into ``loud``, and two inputs read it, each by its own type: ``loud``'s, then ``strip``'s. A
    ``None`` that one of them doesn't take goes no further, and the node isn't called for it. That goes for an item too:
    in a loop over a list that a subgraph node's input gets, no node is called for a ``None`` item it doesn't keep.

    Attributes:
        origin: Where the value comes from, with every node and loop in it named by its full path. An edge in it from
            ``GRAPH`` reads a graph input a caller gives. One from the path of a subgraph node reads one item of a
            ``Series`` that node's input gives.
        series: The list whose items the input's list has, place by place: the one returned by a function node, given by
            a caller, or written as a constant. Every input that reads the list, or collects what was made of its items,
            names it alike, however many subgraphs are in between. ``None`` for an input that gets no list.
        takes_none: Whether every input that reads the value takes a ``None``.
        keeps_none_items: Whether every input that reads the list keeps its ``None`` items (``Port.keeps_none_items``).
        checks: What the value is checked and converted by on each call, in order. Empty when the types promise that
            every value is one of each type already, as nearly all do.
        upstream: Each function node whose outcomes the value is worked out from, with how many item indexes of the call
            its own calls share (``BlueprintFunctionNode.upstream``).
    """

    origin: ConstantInput | EdgeInput | CollectingInput
    series: tuple[NodePath, str] | None
    takes_none: bool
    keeps_none_items: bool
    checks: tuple[ValueCheck, ...]
    upstream: tuple[tuple[BlueprintFunctionNode, int], ...]

    @property
    def may_have_none_items(self) -> bool:
        """Whether a list the input gets may have a ``None`` item, which is left out unless each reader keeps it.

        A list given whole, by a constant or a graph input, has one only if its type says so. Nearly none does, and then
        no call looks for them.
        """
        origin = self.origin
        if self.series is None:
            return False
        if isinstance(origin, CollectingInput) and not reads_whole_graph_input(origin):
            return True
        item = origin.port.type if isinstance(origin, ConstantInput) else origin.sources[0].type
        return item.optional

    def read_whole_by(self, port: Port, checks: tuple[ValueCheck, ...]) -> BlueprintInput:
        """Returns what an input ``port`` inside a subgraph reads, when it gets the whole of what this input gets."""
        return dataclasses.replace(
            self,
            takes_none=self.takes_none and port.whole.optional,
            keeps_none_items=self.keeps_none_items and port.keeps_none_items,
            checks=(*self.checks, *checks),
        )


@dataclass(eq=False, slots=True, kw_only=True)
class _BlueprintNodeBase:
    """What both kinds of blueprint node have.

    It is never made on its own: every blueprint node is a ``BlueprintFunctionNode`` or a ``BlueprintSubgraphNode``.
    A subgraph may be used as a node in many places. A blueprint node is one node in one of those places. In the
    example, ``loud/shout`` is ``shout`` inside ``loud``.

    Attributes:
        parent: The subgraph node this node is directly inside. ``None`` for a node of the outer graph.
        node_path: The ids of the subgraph nodes this node is inside, outermost first, then its own id, such as
            ``("loud", "shout")``. A run stores the node's outcomes under it.
        loops: The loops the node is inside, outermost first: those of its subgraph node, then its own. Each is named by
            the list it runs over: the path of what gives it, and its name there. That is a function node and its
            output, ``GRAPH`` and a graph input, or a subgraph node and its input, for a loop inside the subgraph over the
            list that input gets. In the example, ``loud/shout`` has ``((("lines",), "result"),)``. The list of the loop
            at index ``n`` is in the first ``n`` loops itself, or in fewer.
        off: Whether the node is switched off, by its own record or by a subgraph node it is inside
            (``NodeRecord.off``). A run skips each call of a function node switched off, and reads none of its
            inputs.
    """

    parent: BlueprintSubgraphNode | None
    node_path: NodePath
    loops: tuple[tuple[NodePath, str], ...]
    off: bool


@typing.final
@dataclass(eq=False, slots=True, kw_only=True)
class BlueprintFunctionNode(_BlueprintNodeBase):
    """A function node in the blueprint: what a run calls and stores outcomes of.

    The arguments of one call come from three places. ``constants`` are known when the graph is compiled.
    ``graph_inputs`` are known when a run starts. ``edge_inputs`` are worked out from the run's outcomes for each
    call. An input wired to a graph input of a subgraph reads what the input of that name on the subgraph node gives
    (``BlueprintInput``).

    Attributes:
        compiled_node: The node as its own graph compiled it.
        code_fingerprint: What a call's outputs depend on besides its arguments, as a short hash
            (``CompiledFunctionNode.code_fingerprint``), with the loops around the subgraph the node is in. An
            earlier call is reused, and a waiting id still matches, only while it stays the same.
        constants: Every input by name, in the order declared. An input that is a constant has its value, and
            every other input has ``None``. Each run copies the values once, when it is made
            (``RunOutcomes.constants``), and a call's arguments start as a copy of the run's dict.
        graph_inputs: The inputs that get the whole value the caller gives on every call: each input's name, and the
            name of its graph input (``"text"``).
        edge_inputs: The inputs whose value is worked out for each call, by name, in the order declared. Each reads
            outputs of function nodes, or one item of a ``Series`` that a graph input or a subgraph node's input gives.
        without_none: The names of the inputs in ``constants`` and ``graph_inputs`` that may get a ``None`` they don't
            take. The node isn't called for one. Nearly always empty.
        lists_from_same_loop: The inputs that get a list, grouped by the list whose items theirs has
            (``BlueprintInput.series``), for each such list where one may have a ``None`` item. Each has its name and
            whether it takes ``None`` items. An item that is ``None`` for an input that doesn't take it is left out
            of every list in its group, so the lists of one group keep the same items.
        edge_validator: Checks, before each call, the inputs whose type is stricter than what arrives there
            (``validator.py``). ``None`` when no input is.
        looped_outputs: The node's ``Series`` outputs that some edge reads one item at a time, by output name. A run
            checks each against ``max_items``. The value is the output the reading edge is wired to: the node and
            output the reading node's graph knows the list by. That is this node, unless the reading node is outside
            a subgraph this node is inside. Then it is that subgraph node, and its output that gives the list. The
            ``item_limit`` problem names the list that way.
        upstream: Each function node whose outcomes a call of this node reads, with a number ``n``. The call at
            ``item_indexes`` reads that node's outcome at ``item_indexes[:n]``. If that node is inside more than
            ``n`` loops, the call reads every outcome whose item indexes start with those. In the example, ``join``
            has ``{loud/shout: 0, lines: 0}``: its one call reads every call of ``loud/shout``.
        downstream: Each function node that has this one in its ``upstream``, with its number there.
        position: The node's place in the order a run tries the function nodes in.
        all_upstream: Every function node upstream of this one, at any distance. ``None`` until ``all_upstream``
            works it out.
        most_at_once: How many calls may run at once: the policy's ``concurrency``, or 1 when it is ``None``. With
            ``None``, the 1 counts within one run and one place in a graph, not across the process.
        threaded: Whether calls are made on pool threads: when several may run at once, or each attempt has a time
            limit. The calls of an ``async def`` node are tasks on an event loop then.
        is_async: Whether the node's function is an ``async def``.
    """

    compiled_node: CompiledFunctionNode
    code_fingerprint: str
    constants: dict[str, Any]
    graph_inputs: tuple[tuple[str, str], ...]
    edge_inputs: dict[str, BlueprintInput]
    without_none: tuple[str, ...]
    lists_from_same_loop: tuple[tuple[tuple[str, bool], ...], ...]
    edge_validator: EdgeValidator | None
    upstream: dict[BlueprintFunctionNode, int]
    position: int
    looped_outputs: dict[str, Source] = dataclasses.field(default_factory=dict[str, Source])
    downstream: list[tuple[BlueprintFunctionNode, int]] = dataclasses.field(
        default_factory=list[tuple["BlueprintFunctionNode", int]]
    )
    all_upstream: frozenset[BlueprintFunctionNode] | None = None
    most_at_once: int = dataclasses.field(init=False)
    threaded: bool = dataclasses.field(init=False)
    is_async: bool = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        """Works out from the policy how the node is called."""
        self.most_at_once = 1 if self.policy.concurrency is None else self.policy.concurrency
        self.threaded = self.most_at_once > 1 or self.policy.attempt_timeout is not None
        self.is_async = is_async(self.compiled_node.definition)

    @property
    def policy(self) -> Policy:
        """The node's policy, as its definition declares it."""
        return self.compiled_node.definition.policy


@typing.final
@dataclass(eq=False, slots=True, kw_only=True)
class BlueprintSubgraphNode(_BlueprintNodeBase):
    """A subgraph node in the blueprint, such as ``loud`` in the example.

    It is never called, and a run stores no outcomes for it. What a run says about it, such as its results or that
    it is complete, comes from the nodes inside it.

    Attributes:
        compiled_node: The node as the outer graph compiled it.
        inputs: Each of its inputs, by name, which the nodes inside read as the subgraph's graph inputs.
        inner_nodes: The subgraph's nodes as blueprint nodes, by their id in the subgraph. Empty until they are
            made, which happens right after this node is.
    """

    compiled_node: CompiledSubgraphNode
    inputs: dict[str, BlueprintInput]
    inner_nodes: dict[str, BlueprintNode] = dataclasses.field(
        default_factory=dict[str, "BlueprintNode"]
    )


#: A node of the blueprint: a function, or a subgraph.
BlueprintNode = BlueprintFunctionNode | BlueprintSubgraphNode


@typing.final
@dataclass(eq=False, slots=True)
class UncallableNode:
    """A node of the outer graph that no call can be made of, since the graph has a problem there or upstream of it.

    A run shows it in its place among the others, with no value. A subgraph node here has none of the nodes inside it
    in the blueprint.

    Attributes:
        definition: The node definition its record names. ``None`` when the registry doesn't have it.
        compiled_node: The node, as its graph compiled it. ``None`` when it didn't compile.
    """

    definition: NodeDefinition | None
    compiled_node: CompiledNode | None

    @property
    def outputs(self) -> tuple[str, ...]:
        """The names of the outputs it is known to have. Empty when it didn't compile."""
        return () if self.compiled_node is None else tuple(self.compiled_node.outputs)

    def policy_of(self, path_inside: NodePath) -> Policy | None:
        """Returns the policy of this node, or of the function node at ``path_inside`` in it.

        It is ``None`` when it isn't known: the registry lacks the node, or a subgraph on the way has problems of its
        own, so it didn't compile.

        Args:
            path_inside: The ids that lead from this node to the function node. Empty for this node itself.
        """
        definition, compiled_node = self.definition, self.compiled_node
        for node_id in path_inside:
            if not isinstance(compiled_node, CompiledSubgraphNode):
                return None
            inner = compiled_node.inner
            definition, compiled_node = inner._definitions.get(node_id), inner._nodes.get(node_id)
        return definition.policy if isinstance(definition, FunctionDefinition) else None


def all_upstream(node: BlueprintFunctionNode) -> frozenset[BlueprintFunctionNode]:
    """Returns every function node upstream of ``node``, at any distance.

    It is worked out on the first call and stored on the node, since most nodes are never asked.
    """
    if node.all_upstream is None:
        node.all_upstream = with_all_upstream([node]) - {node}
    return node.all_upstream


def with_all_upstream(
    nodes: Iterable[BlueprintFunctionNode],
) -> frozenset[BlueprintFunctionNode]:
    """Returns ``nodes`` and every function node upstream of one of them, at any distance.

    That is every node whose outcomes a call of ``nodes`` reads, directly or through other nodes. It is one walk of
    the graph, however many ``nodes`` there are.
    """
    seen = set(nodes)
    stack = list(seen)
    while stack:
        for upstream_node in stack.pop().upstream:
            if upstream_node not in seen:
                seen.add(upstream_node)
                stack.append(upstream_node)
    return frozenset(seen)


def is_within(path: NodePath, paths: Collection[NodePath]) -> bool:
    """Returns whether ``path`` is one of ``paths``, or inside a subgraph node that is."""
    return any(path[:depth] in paths for depth in range(1, len(path) + 1))


def outcome_loc(node: BlueprintNode, item_indexes: ItemIndexes) -> Loc:
    """Returns the ``loc`` of the call of ``node`` at ``item_indexes``.

    A ``loc`` names a call the way a ``Problem`` does: each id of the node's path, followed by the item indexes of
    the loops that node adds. In the example, the call of ``loud/shout`` for the second line is
    ``("loud", 1, "shout")``. ``loud`` is inside the loop over ``lines.result``, and ``shout`` adds no loop of its
    own.

    Args:
        node: The node.
        item_indexes: The item indexes of the call. If they only cover the loops of the node's subgraph node, the
            ``loc`` ends at the node's id, as in ``("loud", 1, "shout")``.
    """
    if node.parent is None:
        return (node.compiled_node.id, *item_indexes)
    parent_depth = len(node.parent.loops)
    return (
        *outcome_loc(node.parent, item_indexes[:parent_depth]),
        node.compiled_node.id,
        *item_indexes[parent_depth:],
    )


@dataclass(frozen=True, eq=False)
class RunBlueprint:
    """The blueprint of one compiled graph, which every run of the graph follows.

    ``RunBlueprint.of(graph)`` builds it, and the ``Graph`` keeps it (``Graph._blueprint``).

    Attributes:
        function_nodes: Every function node of the graph and of its subgraphs, at any depth, by node path
            (``("loud", "shout")``). They are in the order a run tries them: each after the nodes upstream of it.
        nodes: Every blueprint node, function or subgraph, by node path (``("loud",)``, ``("loud", "shout")``). A node
            of a graph with problems that can't be called is here too, as an ``UncallableNode``.
        graph_inputs: The names of the graph inputs that need a value before the whole graph can run.
        is_runnable: Whether the graph has no problems.
        event_validator: Checks what a node emits against the registry's ``event_type``. ``None`` when the
            registry names none, and then a stream drops what a node emits.
    """

    function_nodes: dict[NodePath, BlueprintFunctionNode]
    nodes: dict[NodePath, BlueprintNode | UncallableNode]
    graph_inputs: tuple[str, ...]
    is_runnable: bool
    event_validator: EventValidator | None

    def graph_inputs_read_by(self, node: BlueprintFunctionNode) -> set[str]:
        """Returns the names of the graph inputs that a call of ``node`` reads, or that say how many calls it has."""
        lists = [
            *map(self.list_named, node.loops),
            *(each.series for each in node.edge_inputs.values()),
        ]
        return {
            *(name for _, name in node.graph_inputs),
            *(series[1] for series in lists if series is not None and series[0] == GRAPH),
        }

    def list_named(self, loop: tuple[NodePath, str]) -> tuple[NodePath, str]:
        """Returns the list that ``loop`` runs over, as what made it names it (``BlueprintInput.series``).

        Say ``loud``'s input ``lines`` is a ``Series`` wired to ``split.result``, and a node inside loops over it. That
        loop is ``(("loud",), "lines")``, and the list is ``(("split",), "result")``.
        """
        return _list_named(loop, self.nodes)

    @functools.cached_property
    def lists_given(self) -> dict[tuple[NodePath, str], ConstantInput | None]:
        """The lists some node loops over that no node returns, each with its constant, or ``None`` for one a caller
        gives. They are there when a run starts."""
        looped_over = {
            self.list_named(loop) for node in self.function_nodes.values() for loop in node.loops
        }
        given: dict[tuple[NodePath, str], ConstantInput | None] = {}
        for path, name in sorted(looped_over):
            if path == GRAPH:
                given[path, name] = None
            elif (
                isinstance(node := self.nodes[path], BlueprintSubgraphNode) and name in node.inputs
            ):
                origin = node.inputs[name].origin
                assert isinstance(origin, ConstantInput), "any other list is named by what made it"
                given[path, name] = origin
        return given

    @functools.cached_property
    def depths(self) -> dict[NodePath, int]:
        """How many loops each node that can be called is inside, by its path. The graph itself (``GRAPH``) is in none."""
        return {GRAPH: 0} | {
            path: len(node.loops)
            for path, node in self.nodes.items()
            if not isinstance(node, UncallableNode)
        }

    @functools.cached_property
    def lists_read_by_item(self) -> frozenset[tuple[NodePath, str]]:
        """The lists that some input reads one item of per call, by what made them. Only these count for ``max_items``.

        A node switched off reads no input, so a list that only such nodes run over isn't here.
        """
        inputs = [
            each
            for node in self.nodes.values()
            if not isinstance(node, UncallableNode)
            for each in (
                node.inputs if isinstance(node, BlueprintSubgraphNode) else node.edge_inputs
            ).values()
        ]
        return frozenset(
            self.list_named((edge.node, edge.output))
            for each in inputs
            if isinstance(each.origin, EdgeInput)
            for edge in each.origin.sources
            if edge.per_item
        )

    def keeps(self, path: NodePath) -> bool:
        """Returns whether a run keeps what the function node at ``path`` gave until the node can be called again.

        It does for a node that can't be called, or is inside one, unless the node's policy is known and says that it
        never reuses.
        """
        node = self.nodes.get(path[:1])
        if not isinstance(node, UncallableNode):
            return False
        policy = node.policy_of(path[1:])
        return policy is None or policy.reuse_when_inputs_match

    def function_nodes_of(self, paths: Collection[NodePath]) -> list[BlueprintFunctionNode]:
        """Returns the function nodes that the nodes at ``paths`` stand for.

        A function node stands for itself, and a subgraph node for every function node inside it, at any depth. In the
        example, ``{("loud",)}`` gives ``loud/strip`` and ``loud/shout``, and ``{("loud", "shout")}`` gives
        ``loud/shout`` alone.
        """
        return [node for path, node in self.function_nodes.items() if is_within(path, paths)]

    def function_node_returning(self, source: Source) -> BlueprintFunctionNode | None:
        """Returns the function node that returns the output ``source`` of a node of the outer graph.

        In the example, ``loud.result`` gives ``loud/shout``. It is ``None`` when the graph lacks the node, when the
        node can't be called, and when it is a subgraph node without that output.
        """
        node = self.nodes.get((source.node,))
        if isinstance(node, BlueprintFunctionNode):
            return node
        if isinstance(node, BlueprintSubgraphNode) and source.output in node.compiled_node.outputs:
            return self.function_nodes[node.compiled_node.edge_reading(source.output).node]
        return None

    @functools.cached_property
    def async_nodes(self) -> frozenset[BlueprintFunctionNode]:
        """The function nodes whose function is an ``async def``, so a ``resume()`` that may call one needs a loop."""
        return frozenset(node for node in self.function_nodes.values() if node.is_async)

    @functools.cached_property
    def threads(self) -> int:
        """How many calls may run on threads at once during one ``resume()``.

        It is the sum of ``most_at_once`` over the ``def`` nodes called on a pool thread. A node definition that sets
        ``concurrency`` is counted once, however many places use it, since its limit is shared.
        """
        counted = {
            shared_running_calls(node.compiled_node.definition) or node: node.most_at_once
            for node in self.function_nodes.values()
            if node.threaded and not node.is_async
        }
        return sum(counted.values())

    @classmethod
    def of(cls, graph: Graph[Any]) -> RunBlueprint:
        """Returns the blueprint of ``graph``. The nodes its problems stop have no function node in it."""
        functions: dict[NodePath, BlueprintFunctionNode] = {}
        nodes: dict[NodePath, BlueprintNode | UncallableNode] = {}
        _add_blueprint_nodes(graph, None, functions, {}, nodes)
        for node in functions.values():
            for upstream_node, shared_indexes in node.upstream.items():
                upstream_node.downstream.append((node, shared_indexes))
        return cls(
            functions, nodes, tuple(graph._inputs), graph.is_runnable, graph._event_validator
        )


def _add_blueprint_nodes(
    graph: Graph[Any],
    parent: BlueprintSubgraphNode | None,
    functions: dict[NodePath, BlueprintFunctionNode],
    subgraphs: dict[NodePath, BlueprintSubgraphNode],
    nodes: dict[NodePath, BlueprintNode | UncallableNode],
) -> dict[str, BlueprintNode]:
    """Makes the blueprint nodes of ``graph`` and of each subgraph in it, and adds them to ``functions`` and ``nodes``.

    In the example, called with the outer graph, it adds ``lines``, then ``loud``, then ``join``. For ``loud`` it
    calls itself with the subgraph, which adds ``loud/strip`` and ``loud/shout``.

    Args:
        graph: The compiled graph: the outer one, or a subgraph inside it.
        parent: The blueprint node of the subgraph node ``graph`` is used as. ``None`` for the outer graph.
        functions: The function nodes made so far, by node path, in the order a run tries them. Added to.
        subgraphs: The subgraph nodes made so far, by node path, each before the nodes inside it. Added to.
        nodes: Every blueprint node made so far, by node path. Added to.

    Returns:
        The blueprint nodes of ``graph`` itself, by their id in ``graph``.
    """
    graph_path, outer_loops = (parent.node_path, parent.loops) if parent is not None else ((), ())
    graph_nodes: dict[str, BlueprintNode] = {}
    for node_id, definition in graph._definitions.items():
        compiled_node = graph._nodes.get(node_id)
        node_path = path_in_outer_graph(graph_path, (node_id,))
        if compiled_node is None or node_id in graph._unfinished.nodes:
            nodes[node_path] = UncallableNode(definition, compiled_node)
            continue
        loops = loops_in_outer_graph(graph_path, outer_loops, compiled_node.loops)
        off = compiled_node.off or (parent is not None and parent.off)
        node: BlueprintNode
        if isinstance(compiled_node, CompiledSubgraphNode):
            node = BlueprintSubgraphNode(
                compiled_node=compiled_node,
                inputs=_inputs_of(compiled_node, parent, off, functions, subgraphs),
                parent=parent,
                node_path=node_path,
                loops=loops,
                off=off,
            )
            subgraphs[node_path] = node
            node.inner_nodes = _add_blueprint_nodes(
                compiled_node.inner, node, functions, subgraphs, nodes
            )
        else:
            node = functions[node_path] = _function_node(
                compiled_node, parent, node_path, loops, off, functions, subgraphs
            )
        graph_nodes[node_id] = nodes[node_path] = node
    return graph_nodes


def _function_node(
    compiled_node: CompiledFunctionNode,
    parent: BlueprintSubgraphNode | None,
    node_path: NodePath,
    loops: tuple[tuple[NodePath, str], ...],
    off: bool,
    functions: Mapping[NodePath, BlueprintFunctionNode],
    subgraphs: Mapping[NodePath, BlueprintSubgraphNode],
) -> BlueprintFunctionNode:
    """Returns the blueprint node of one function node.

    It works out where the node is, what each call of it reads, and which function nodes those values come from.

    A node switched off still waits for the list it loops over, which says how many calls it has.

    Args:
        compiled_node: The node, as its graph compiled it.
        parent: The subgraph node it is directly inside. ``None`` for a node of the outer graph.
        node_path: Its full path.
        loops: Every loop it is inside, named by full paths.
        off: Whether it is switched off, by its own record or by a subgraph node it is inside.
        functions: Every function node made so far, by node path. The nodes upstream of this one are among them.
        subgraphs: Every subgraph node made so far, by node path.
    """
    upstream: dict[BlueprintFunctionNode, int] = {}
    lists: dict[tuple[NodePath, str], list[tuple[str, BlueprintInput]]] = {}
    constants: dict[str, Any] = {}
    graph_inputs: list[tuple[str, str]] = []
    edge_inputs: dict[str, BlueprintInput] = {}
    without_none: list[str] = []
    inputs = _inputs_of(compiled_node, parent, off, functions, subgraphs)
    for name, blueprint_input in inputs.items():
        origin = blueprint_input.origin
        constants[name] = None
        if blueprint_input.series is not None:
            lists.setdefault(blueprint_input.series, []).append((name, blueprint_input))
        if isinstance(origin, ConstantInput):
            constants[name] = origin.value
            if origin.value is None and not blueprint_input.takes_none:
                without_none.append(name)
        elif reads_whole_graph_input(origin):
            graph_inputs.append((name, origin.sources[0].output))
            if not blueprint_input.takes_none:
                without_none.append(name)
        else:
            edge_inputs[name] = blueprint_input
        for upstream_node, shared_indexes in blueprint_input.upstream:
            upstream[upstream_node] = min(
                shared_indexes, upstream.get(upstream_node, shared_indexes)
            )
    if min(upstream.values(), default=0) < len(loops):
        # It reads a value made outside its innermost loop, which may exist before the list it loops over does,
        # so it waits for the node that returns that list too. That node waits for the loops around it, but a list no
        # node returns doesn't, so then the next loop out is waited for as well.
        for depth in reversed(range(len(loops))):
            for upstream_node, shared_indexes in _upstream_of_series(
                loops[depth], depth, functions, subgraphs
            ):
                upstream.setdefault(upstream_node, shared_indexes)
            if loops[depth][0] in functions:
                break
    return BlueprintFunctionNode(
        compiled_node=compiled_node,
        code_fingerprint=compiled_node.code_fingerprint(parent.loops if parent is not None else ()),
        parent=parent,
        node_path=node_path,
        loops=loops,
        off=off,
        constants=constants,
        graph_inputs=tuple(graph_inputs),
        edge_inputs=edge_inputs,
        without_none=tuple(without_none),
        lists_from_same_loop=tuple(
            tuple((name, each.keeps_none_items) for name, each in inputs_of_list)
            for inputs_of_list in lists.values()
            if any(each.may_have_none_items for _, each in inputs_of_list)
        ),
        edge_validator=EdgeValidator.of(inputs),
        upstream=upstream,
        position=len(functions),
    )


def _inputs_of(
    compiled_node: CompiledNode,
    parent: BlueprintSubgraphNode | None,
    off: bool,
    functions: Mapping[NodePath, BlueprintFunctionNode],
    subgraphs: Mapping[NodePath, BlueprintSubgraphNode],
) -> dict[str, BlueprintInput]:
    """Returns what each input of a node reads, by name.

    A node switched off reads no input, since no call of it is made. Its graph inputs may be none of the graph's
    (``GraphRecord.inputs_offered``).
    """
    if off:
        return {}
    return {
        name: _blueprint_input(
            ((*(parent.node_path if parent is not None else ()), compiled_node.id), name),
            node_input,
            parent,
            functions,
            subgraphs,
        )
        for name, node_input in compiled_node.inputs.items()
    }


def _blueprint_input(
    place: tuple[NodePath, str],
    node_input: Input,
    parent: BlueprintSubgraphNode | None,
    functions: Mapping[NodePath, BlueprintFunctionNode],
    subgraphs: Mapping[NodePath, BlueprintSubgraphNode],
) -> BlueprintInput:
    """Returns what one input of a node reads.

    An input that gets the whole of a subgraph's graph input reads what the subgraph node's input reads, and then reads
    it by its own type. Any other is named by full paths here (``in_outer_graph``), once.

    It also records each ``Series`` output that an input reads one item at a time. The output goes into the
    ``looped_outputs`` of the function node that returns it, named by the output the edge is wired to.

    Args:
        place: The input: the full path of its node, and its name.
        node_input: The input, as its graph compiled it.
        parent: The subgraph node its node is directly inside. ``None`` for a node of the outer graph.
        functions: Every function node made so far, by node path.
        subgraphs: Every subgraph node made so far, by node path.
    """
    if isinstance(node_input, MissingInput):
        raise RuntimeError(
            f"'{place_text(*place)}' gets no value, and no problem of the graph says so"
        )
    port = node_input.port
    if isinstance(node_input, ConstantInput):
        series = place if port.is_series else None
        # compiling checked the constant, so only a ``None`` it let through says anything of the type
        takes_none = node_input.value is None
        return BlueprintInput(node_input, series, takes_none, port.keeps_none_items, (), ())
    takes_none, keeps_none_items = port.whole.optional, port.keeps_none_items
    check = ValueCheck.of(node_input)
    checks: tuple[ValueCheck, ...] = () if check is None else (check,)
    if parent is not None and reads_whole_graph_input(node_input):
        return parent.inputs[node_input.sources[0].output].read_whole_by(port, checks)
    if parent is not None:
        node_input = node_input.in_outer_graph(parent.node_path, parent.loops)
    depth = len(node_input.loops)
    # the nodes the value comes from, each with how many loops that node is inside
    read: list[tuple[BlueprintFunctionNode, int]] = []
    sources = [functions[edge.node] for edge in node_input.sources if edge.node in functions]
    if isinstance(node_input, CollectingInput):
        read += _upstream_of_series(node_input.series, depth, functions, subgraphs)
        # A value from outside the loop, read by a node inside it, can mean no item will have a value.
        read += [
            (outside, shared)
            for inner in loop_body_of(node_input.series, sources)
            for outside, shared in inner.upstream.items()
            if node_input.series not in outside.loops
        ]
    read += [(source, min(len(source.loops), depth)) for source in sources]
    for edge in node_input.sources:
        if not edge.per_item or isinstance(node_input, CollectingInput):
            continue
        read += _upstream_of_series((edge.node, edge.output), depth - 1, functions, subgraphs)
        returned = edge
        if edge.node in subgraphs:
            # A ``None`` item that the subgraph node's input leaves out keeps its place, and no node is called for it.
            around = subgraphs[edge.node].inputs[edge.output]
            takes_none = takes_none and around.keeps_none_items
            checks = (*(one.of_item() for one in around.checks), *checks)
            returned = next((each for each in around.origin.sources if each.per_item), edge)
        if returned.wired_to is not None and returned.node in functions:
            functions[returned.node].looped_outputs.setdefault(returned.output, returned.wired_to)
    series = None
    if isinstance(node_input, CollectingInput):
        series = _list_named(node_input.series, subgraphs)
    return BlueprintInput(node_input, series, takes_none, keeps_none_items, checks, tuple(read))


def _list_named(
    loop: tuple[NodePath, str], nodes: Mapping[NodePath, BlueprintNode | UncallableNode]
) -> tuple[NodePath, str]:
    """Returns the list that ``loop`` runs over, as what made it names it (``RunBlueprint.list_named``)."""
    path, name = loop
    node = nodes.get(path)
    # a subgraph node switched off reads no input
    if isinstance(node, BlueprintSubgraphNode) and name in node.inputs:
        return node.inputs[name].series or loop
    return loop


def _upstream_of_series(
    series: tuple[NodePath, str],
    depth: int,
    functions: Mapping[NodePath, BlueprintFunctionNode],
    subgraphs: Mapping[NodePath, BlueprintSubgraphNode],
) -> list[tuple[BlueprintFunctionNode, int]]:
    """Returns the function nodes that a list looped over is worked out from, each with the item indexes shared.

    It is the node that returns the list, inside ``depth`` loops, or those the subgraph node's input reads. A list a
    caller gives, or a constant, is there from the start.
    """
    path, name = series
    if path in functions:
        return [(functions[path], depth)]
    if path in subgraphs and name in subgraphs[path].inputs:
        return list(subgraphs[path].inputs[name].upstream)
    return []


def loop_body_of(
    series: tuple[NodePath, str], sources: list[BlueprintFunctionNode]
) -> tuple[BlueprintFunctionNode, ...]:
    """Returns the function nodes inside the loop over ``series`` that a value read from ``sources`` depends on.

    They come in order, each after the nodes upstream of it. In the example, ``join.texts`` collects the loop over
    ``lines.result`` and reads ``loud/shout``, which reads ``loud/strip``. The result is
    ``(loud/strip, loud/shout)``.

    Args:
        series: The list looped over: the path of the function node that returns it, and the output's name.
        sources: The function nodes the value is read from.
    """
    loop_body: set[BlueprintFunctionNode] = set()
    stack = list(sources)
    while stack:
        inner = stack.pop()
        if series in inner.loops and inner not in loop_body:
            loop_body.add(inner)
            stack.extend(inner.upstream)
    return tuple(sorted(loop_body, key=lambda inner: inner.position))
