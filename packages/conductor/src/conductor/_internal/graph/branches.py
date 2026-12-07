"""The branches a compiled node needs taken before it is called, and the edges that can't be wired together.

A branch is an output of a function node whose default is ``SKIPPED``: a call either returns a value there or skips
it. What reads only from a branch not taken isn't called. A node switched off in the record counts as one that needs
a branch never taken (``Switch``). ``RequiredBranch`` and ``Switch`` are in ``node.py``.

Several edges may lead into one input only when they are different branches of one node, so at most one of them
has a value on a call.

Each function is given the nodes compiled so far, by id, and reads each upstream node's
``branches_required_for``.
"""

from __future__ import annotations

from collections.abc import Mapping

from conductor._internal.base import place_text
from conductor._internal.problem import Problem, compile_problems

from .input import CollectingInput, Edge, Input, inside_a_subgraph_node
from .node import CompiledNode, RequiredBranch, Switch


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
        branches = [_drawn_here(_required_for(s, nodes)) for s in sources]
        loops_of_inputs = list(dict.fromkeys(s.loops_of_value for s in sources))
        if not all(
            _never_together(a, b) for i, a in enumerate(branches) for b in branches[i + 1 :]
        ):
            problems.append(
                compile_problems.several_edges_into_one_input(
                    node_id, name, sources=[str(s.wired_to) for s in sources]
                )
            )
            refused.add(name)
        elif len(loops_of_inputs) > 1:
            series = [place_text(*loops[-1]) if loops else None for loops in loops_of_inputs[:2]]
            problems.append(
                compile_problems.branches_from_different_loops(node_id, name, series=series)
            )
            refused.add(name)
    # the collecting inputs whose edges come from inside a loop
    aligned = [
        (name, [_required_for(s, nodes) for s in node_input.sources])
        for name, node_input in inputs.items()
        if isinstance(node_input, CollectingInput)
        and not node_input.port.keeps_none_items
        and name not in refused
    ]
    for i, (a, branches_a) in enumerate(aligned):
        for b, branches_b in aligned[i + 1 :]:
            if all(_never_together(x, y) for x in branches_a for y in branches_b):
                problems.append(
                    compile_problems.series_from_different_branches(node_id, inputs=[a, b])
                )
                refused.update((a, b))
    return refused, problems


def required_branches(
    node_id: str, off: bool, inputs: Mapping[str, Input], nodes: Mapping[str, CompiledNode]
) -> frozenset[RequiredBranch | Switch]:
    """Returns what a node with these ``inputs`` needs to be called.

    For each input, those are the branches that every edge into it needs. A collecting input needs only the
    branches taken outside the loop it collects. A branch taken per item inside the loop just leaves items out of
    the list. The node is still called.

    A node the record switches off (``off``) also needs its own ``Switch``.

    Args:
        node_id: The node.
        off: Whether the record switches the node off.
        inputs: The compiled input of each input of the node, by name.
        nodes: The nodes compiled so far, by id: every node an edge into ``inputs`` comes from.
    """
    needed: set[RequiredBranch | Switch] = {Switch((node_id,))} if off else set()
    for node_input in inputs.values():
        if not node_input.sources:
            continue
        branches = [_required_for(s, nodes) for s in node_input.sources]
        shared = branches[0].intersection(*branches[1:])
        if isinstance(node_input, CollectingInput):
            shared = frozenset(branch for branch in shared if branch.depth <= len(node_input.loops))
        needed |= shared
    return frozenset(needed)


def _required_for(
    edge: Edge, nodes: Mapping[str, CompiledNode]
) -> frozenset[RequiredBranch | Switch]:
    """Returns the branches that must be taken for the output ``edge`` reads to have a value."""
    return nodes[edge.wired_to.node].branches_required_for(edge.wired_to.output)


def _drawn_here(branches: frozenset[RequiredBranch | Switch]) -> frozenset[RequiredBranch | Switch]:
    """Returns the branches of nodes drawn in the graph being compiled, leaving out those inside subgraph nodes."""
    return frozenset(branch for branch in branches if not inside_a_subgraph_node(branch.node))


def _never_together(
    a: frozenset[RequiredBranch | Switch], b: frozenset[RequiredBranch | Switch]
) -> bool:
    """Whether two sets of required branches can never both be taken.

    That's so when ``a`` needs one branch of a node and ``b`` a different branch of the same node. A ``Switch`` is
    no branch, so only the branches are compared.
    """
    return any(
        x.node == y.node and x.output != y.output
        for x in a
        if isinstance(x, RequiredBranch)
        for y in b
        if isinstance(y, RequiredBranch)
    )
