"""The branches a compiled node needs taken before it is called, and the edges that can't be wired together.

A branch is an output of a function node whose default is ``SKIPPED``: a call either returns a value there or skips
it. What reads only from a branch not taken isn't called. ``RequiredBranch`` is in ``node.py``.

Several edges may lead into one input only when they are different branches of one node, so at most one of them
has a value on a call.

Compiling asks what a node needs. Whether an output may be skipped on a run is another question, which ``no_value.py``
answers: a node that joins two of a node's three branches needs neither of them, and is skipped when the third is taken.

A node inside a subgraph may need a graph input too (``RequiredGraphInput``), which the subgraph node's own input fills.
So an output of a subgraph node needs the branches of the inputs it reads inside, and no others, as it would drawn flat.

Each function is given the nodes compiled so far, by id.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from conductor._internal.base import NodePath, place_text
from conductor._internal.problem import Problem, compile_problems

from .input import CollectingInput, Edge, GraphInput, Input, inside_a_subgraph_node
from .node import CompiledFunctionNode, CompiledNode, RequiredBranch, RequiredGraphInput


def conflicting_edges(
    node_id: str, inputs: Mapping[str, Input], nodes: Mapping[str, CompiledNode]
) -> tuple[set[str], list[Problem]]:
    """Finds the inputs whose edges can't be used together, and returns their names and a problem for each.

    Several edges into one input must never both have a value. Each pair has to need different branches of one
    node drawn in this graph, so they never both have a value. Otherwise it's ``several_edges_into_one_input``.
    A branch inside a subgraph node doesn't count here, since a subgraph node's outputs are never branches.
    They must also be in the same loops, so the one with the value is found at the same item indexes. Otherwise
    it's ``branches_from_different_loops``.

    Two collecting inputs are a problem too, when neither takes ``None`` items and all their edges are on
    different branches of one node (``series_from_different_branches``), a node inside a subgraph node included. An
    item that one list has no value for is left out of both lists, so both would always be empty.

    Args:
        node_id: The node.
        inputs: The compiled input of each input of the node, by name.
        nodes: The nodes compiled so far, by id: every node an edge into ``inputs`` comes from.
    """
    refused: set[str] = set()
    problems: list[Problem] = []
    for name, node_input in inputs.items():
        sources = node_input.sources
        if len(sources) < 2:
            continue
        loops_of_inputs = list(dict.fromkeys(s.loops_of_value for s in sources))
        if any(_taken_together([_drawn_here(_branches(s, nodes)) for s in sources])):
            problems.append(
                compile_problems.several_edges_into_one_input(
                    node_id, name, sources=[str(s.wired_to) for s in sources]
                )
            )
            refused.add(name)
        elif len(loops_of_inputs) > 1:
            series = [place_text(*loops[-1]) for loops in loops_of_inputs if loops]
            problems.append(
                compile_problems.branches_from_different_loops(node_id, name, series=series)
            )
            refused.add(name)
    # the collecting inputs whose edges come from inside a loop
    aligned = {
        name: node_input.sources
        for name, node_input in inputs.items()
        if isinstance(node_input, CollectingInput)
        and not node_input.port.keeps_none_items
        and name not in refused
    }
    if len(aligned) < 2:
        return refused, problems
    edges = [(name, edge) for name, sources in aligned.items() for edge in sources]
    together = _taken_together([_branches(edge, nodes) for _, edge in edges])
    # for each input, its own edges, and those that may have a value on a call where one of its own has, both as
    # _taken_together gives them: bit i is edges[i]
    own, beside = dict.fromkeys(aligned, 0), dict.fromkeys(aligned, 0)
    for i, (name, _) in enumerate(edges):
        own[name] |= 1 << i
        beside[name] |= together[i]
    names = list(aligned)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if not beside[a] & own[b]:
                problems.append(
                    compile_problems.series_from_different_branches(node_id, inputs=[a, b])
                )
                refused.update((a, b))
    return refused, problems


def required_by_input(
    node_input: Input, nodes: Mapping[str, CompiledNode], *, in_subgraph: bool
) -> frozenset[RequiredBranch | RequiredGraphInput]:
    """Returns what must be taken, or have a value, for ``node_input`` to have a value.

    That is what every edge into it needs. A collecting input needs only the branches taken outside the loop it
    collects. A branch taken per item inside the loop just leaves items out of the list. The node is still called.

    Args:
        node_input: The compiled input.
        nodes: The nodes compiled so far, by id: every node an edge into ``node_input`` comes from.
        in_subgraph: Whether the graph being compiled is a subgraph's, whose graph inputs may get no value.
    """
    if isinstance(node_input, GraphInput) and in_subgraph:
        return frozenset([RequiredGraphInput(node_input.name)])
    if not node_input.sources:
        return frozenset()
    each = [required_for(edge.node, edge.output, nodes) for edge in node_input.sources]
    shared = each[0].intersection(*each[1:])
    if isinstance(node_input, CollectingInput):
        return frozenset(needed for needed in shared if needed.depth <= len(node_input.loops))
    return shared


def required_for(
    path: NodePath, output: str, nodes: Mapping[str, CompiledNode]
) -> frozenset[RequiredBranch | RequiredGraphInput]:
    """Returns what must be taken, or have a value, for an output of a function node to have a value.

    That is what the node needs to be called. If ``output`` is a branch, it's added too, since it has a value only
    where the node gave it one.

    An output from inside a subgraph node needs what it needs inside, with each branch there named by the path of its
    node from this graph, and what the subgraph node's input needs in place of each graph input. Say the subgraph ``e``
    is ``route -> shout`` and ``route -> whisper``, one on each output of ``route``, and has a node ``sign`` that
    reads the graph input ``name`` alone. Then ``shout.result`` needs ``RequiredBranch(("e", "route"), "long", 0)``,
    and what the input ``text`` of ``e`` that ``route`` reads needs. ``sign.result`` needs only what the input
    ``name`` needs.

    Args:
        path: The node's path from this graph.
        output: The output's name.
        nodes: The nodes of this graph compiled so far, by id.
    """
    node = nodes[path[0]]
    if isinstance(node, CompiledFunctionNode):
        if not node.outputs[output].is_branch:
            return node.required
        return node.required | {RequiredBranch(path, output, len(node.loops))}
    needed = set(node.required_by_loops)
    for inside in required_for(path[1:], output, node.inner._nodes):
        if isinstance(inside, RequiredBranch):
            needed.add(inside.in_outer_graph((node.id,), node.loops))
        else:
            # one that only nodes switched off take is no input of the subgraph node
            needed |= node.required_by_input.get(inside.name, frozenset())
    return frozenset(needed)


def _drawn_here(branches: frozenset[RequiredBranch]) -> frozenset[RequiredBranch]:
    """Returns the branches of nodes drawn in the graph being compiled, leaving out those inside subgraph nodes."""
    return frozenset(branch for branch in branches if not inside_a_subgraph_node(branch.node))


def _branches(edge: Edge, nodes: Mapping[str, CompiledNode]) -> frozenset[RequiredBranch]:
    """Returns the branches that must be taken for the output ``edge`` reads to have a value."""
    return frozenset(
        needed
        for needed in required_for(edge.node, edge.output, nodes)
        if isinstance(needed, RequiredBranch)
    )


def _taken_together(ways: Sequence[frozenset[RequiredBranch]]) -> list[int]:
    """Returns, for each of ``ways``, which of the others may be taken on the same call.

    A way is the branches one edge needs. Two ways are never taken together when they need different branches of one
    node. Say ``route`` has the branches ``a`` and ``b``. Then ``{route.a}`` and ``{route.b}`` are never taken
    together, and each may be taken with a way that needs no branch of ``route``.

    Each answer is an ``int`` used as a set: bit ``j`` is on when the way may be taken with ``ways[j]``. So ``0`` means
    with none of them. The ways are grouped by the branches they need, and never compared pair by pair. In a long chain
    of if/else both the pairs and the branches of each way are many.

    Args:
        ways: The branches each edge needs.
    """
    # for each node, the ways that need each of its branches
    needing: dict[NodePath, dict[RequiredBranch, int]] = {}
    for i, way in enumerate(ways):
        for branch in way:
            of_node = needing.setdefault(branch.node, {})
            of_node[branch] = of_node.get(branch, 0) | 1 << i
    # For each branch, the ways that need another branch of its node: those before it, then those after it. A way that
    # needs two branches of one node is among them for both, so it isn't the ways of the node less the branch's own.
    elsewhere: dict[RequiredBranch, int] = {}
    for of_node in needing.values():
        for branches in (of_node, reversed(of_node)):
            passed = 0
            for branch in branches:
                elsewhere[branch] = elsewhere.get(branch, 0) | passed
                passed |= of_node[branch]
    every_way = (1 << len(ways)) - 1
    together: list[int] = []
    for i, way in enumerate(ways):
        never = 1 << i
        for branch in way:
            never |= elsewhere[branch]
        together.append(every_way & ~never)
    return together
