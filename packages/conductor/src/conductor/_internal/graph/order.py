"""The order a graph's nodes are compiled in.

Each node comes after the nodes its edges come from, so the compiler always knows a node's sources before it
compiles the node. The compiled graph keeps its nodes in this order too.

In ``lines -> shout -> join``, the order is ``lines``, ``shout``, ``join``. Where the edges leave a choice, the nodes
go by id, since a graph record doesn't order its nodes.
"""

from __future__ import annotations

import heapq
from collections.abc import Mapping

from conductor._internal.base import Source
from conductor._internal.problem import Problem, compile_problems


def node_order(
    position: Mapping[str, int], edges_into: Mapping[str, Mapping[str, tuple[Source, ...]]]
) -> tuple[list[str], list[Problem]]:
    """Returns the node ids in the order they're compiled, and a ``cycle`` problem for each node on a cycle.

    To go on past a cycle, its first node by id is put first. The edge into it from inside the cycle then comes from
    a node not compiled yet, so the input it leads to gets no value. The rest of the cycle follows in order.

    Args:
        position: Each node's index among the record's node ids, sorted.
        edges_into: For each node, the outputs the edges into each of its inputs come from, by input name.
    """
    order = list(position)
    reads = {
        n: frozenset(
            {source.node for sources in edges_into[n].values() for source in sources}
            & position.keys()
        )
        for n in order
    }
    downstream: dict[str, list[str]] = {n: [] for n in order}
    for n, sources in reads.items():
        for source in sources:
            downstream[source].append(n)
    waiting = {n: len(sources) for n, sources in reads.items()}
    ready = [position[n] for n in order if not waiting[n]]
    heapq.heapify(ready)
    done: list[str] = []
    problems: list[Problem] = []
    on_cycles: list[str] | None = None
    while len(done) < len(order):
        # every node not yet ordered is on a cycle or downstream of one
        if not ready:
            if on_cycles is None:
                stuck = {n for n in order if waiting[n]}
                # on a cycle, not only downstream of one
                on_cycles = [n for n in order if n in stuck and _reaches(n, n, downstream, stuck)]
                problems = [compile_problems.cycle(n) for n in on_cycles]
            first = next(n for n in on_cycles if waiting[n] > 0)
            waiting[first] = 0
            ready.append(position[first])
        n = order[heapq.heappop(ready)]
        done.append(n)
        for reader in downstream[n]:
            waiting[reader] -= 1
            if not waiting[reader]:
                heapq.heappush(ready, position[reader])
    return done, problems


def _reaches(start: str, goal: str, downstream: Mapping[str, list[str]], within: set[str]) -> bool:
    """Whether ``goal`` is downstream of ``start``, following only edges through the nodes in ``within``."""
    seen: set[str] = set()
    stack = list(downstream[start])
    while stack:
        n = stack.pop()
        if n == goal:
            return True
        if n in within and n not in seen:
            seen.add(n)
            stack.extend(downstream[n])
    return False
