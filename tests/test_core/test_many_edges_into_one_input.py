"""Tests graphs in which many edges join into one input, each on a branch of its own.

Edges may share an input only when no two of them ever have a value on the same call. So compiling asks that of every
two edges, and describing the outputs asks whether one of the edges always has a value. Both answers have to stay cheap
in a long chain of if/else, where each edge is on every branch above it.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest
from conductor import SKIPPED, Graph, NodeRegistry, Series, make_graph

REGISTRY = NodeRegistry()


@dataclass
class Way:
    yes: int = SKIPPED
    no: int = SKIPPED


@REGISTRY.node("check", title="Check", description="For a test.")
def check(n: int) -> Way:
    return Way(yes=n) if n % 2 else Way(no=n // 2)


@REGISTRY.node("add", title="Add", description="For a test.")
def add(n: int, m: int) -> int:
    return n + m


@REGISTRY.node("show", title="Show", description="For a test.")
def show(n: int) -> int:
    return n


@REGISTRY.node("numbers", title="Numbers", description="For a test.")
def numbers(n: int) -> Series[int]:
    return list(range(n))


@REGISTRY.node("total", title="Total", description="For a test.")
def total(these: Series[int], those: Series[int]) -> int:
    return sum(these) + sum(those)


def _chain(count: int) -> tuple[list[tuple[str, Any]], list[tuple[str, str]], list[str]]:
    """Returns the nodes and edges of a chain of if/else, and the ``count`` branches it ends in.

    Each ``check`` reads the ``no`` of the one before it, so the ends are every ``yes`` and the last ``no``.
    """
    ids = [f"c{index}" for index in range(count - 1)]
    edges = [(f"{one}.no", f"{after}.n") for one, after in zip(ids, ids[1:], strict=False)]
    return (
        [(each, check) for each in ids],
        edges,
        [*(f"{each}.yes" for each in ids), f"{ids[-1]}.no"],
    )


def _joined(count: int) -> Graph[None]:
    """Compiles a chain whose ``count`` ends all lead into one input."""
    nodes, edges, ends = _chain(count)
    record = make_graph(
        *nodes, ("end", show), edges=[*edges, *((end, "end.n") for end in ends)],
        inputs={"n": "c0.n"}, outputs={"result": "end.result"},
    )  # fmt: skip
    return Graph.compile(record, REGISTRY)


def _collected_in_two_lists(count: int) -> Graph[None]:
    """Compiles a chain inside a loop, with its first ends collected in one list and the others in another."""
    nodes, edges, ends = _chain(count)
    half = count // 2
    record = make_graph(
        ("loop", numbers), *nodes, ("end", total),
        edges=[
            ("loop.result", "c0.n"), *edges,
            *((end, "end.these") for end in ends[:half]), *((end, "end.those") for end in ends[half:]),
        ],
        inputs={"n": "loop.n"}, outputs={"result": "end.result"},
    )  # fmt: skip
    return Graph.compile(record, REGISTRY)


def _steps(work: Callable[[], object]) -> int:
    """Counts the calls ``work`` makes, of Python and of C, with each item a generator gives.

    It stands in for the time ``work`` takes, and is the same on every machine.
    """
    steps = 0

    def count(frame: object, event: str, arg: object) -> None:
        nonlocal steps
        steps += event in ("call", "c_call")

    sys.setprofile(count)
    try:
        work()
    finally:
        sys.setprofile(None)
    return steps


def _steps_to_describe(count: int) -> int:
    graph = _joined(count)
    return _steps(lambda: graph.outputs)


@pytest.mark.parametrize(
    "steps",
    [
        pytest.param(lambda count: _steps(lambda: _joined(count)), id="one input"),
        pytest.param(lambda count: _steps(lambda: _collected_in_two_lists(count)), id="two lists"),
        pytest.param(_steps_to_describe, id="the outputs described"),
    ],
)
def test_twice_the_edges_take_at_most_four_times_the_steps(steps: Callable[[int], int]) -> None:
    """The steps grow no faster than what the edges need, which in a chain is every branch above each of them.

    That is four times as much for twice the edges. Comparing the edges two by two, and the branches of each two in
    turn, takes sixteen times as many steps.
    """
    steps(4)  # what is worked out once for the nodes' types isn't counted

    assert steps(120) < 4 * steps(60)


def test_the_end_of_a_long_chain_that_is_taken_gives_the_joined_input_its_value() -> None:
    graph = _joined(100)

    assert graph.problems == []
    assert graph.outputs["result"].required
    assert graph.run_sync({"n": 3}).outputs == {"result": 3}
    assert graph.run_sync({"n": 3 * 2**40}).outputs == {"result": 3}


def test_edges_that_two_by_two_need_other_branches_of_some_node_share_an_input() -> None:
    """Every two of the three edges are parted by a node, and no one node parts them all."""
    graph = Graph.compile(
        make_graph(
            ("a", check), ("b", check), ("c", check),
            ("ab", add), ("bc", add), ("ca", add), ("end", show),
            edges=[
                ("a.yes", "ab.n"), ("b.yes", "ab.m"),
                ("b.no", "bc.n"), ("c.yes", "bc.m"),
                ("c.no", "ca.n"), ("a.no", "ca.m"),
                ("ab.result", "end.n"), ("bc.result", "end.n"), ("ca.result", "end.n"),
            ],
            inputs={"a": "a.n", "b": "b.n", "c": "c.n"}, outputs={"result": "end.result"},
        ),
        REGISTRY,
    )  # fmt: skip

    assert graph.problems == []
    assert not graph.outputs["result"].required
    assert graph.run_sync({"a": 1, "b": 3, "c": 4}).outputs == {"result": 4}


def test_an_edge_from_a_node_that_needs_two_branches_of_one_node_shares_an_input_with_either() -> (
    None
):
    """``never`` reads both branches of ``a``, so it is never called, and its edge never has a value."""
    graph = Graph.compile(
        make_graph(
            ("a", check), ("never", add), ("end", show),
            edges=[
                ("a.yes", "never.n"), ("a.no", "never.m"),
                ("a.yes", "end.n"), ("a.no", "end.n"), ("never.result", "end.n"),
            ],
            inputs={"n": "a.n"}, outputs={"result": "end.result"},
        ),
        REGISTRY,
    )  # fmt: skip

    assert graph.problems == []
    assert graph.run_sync({"n": 5}).outputs == {"result": 5}
    assert graph.run_sync({"n": 8}).outputs == {"result": 4}


def test_two_lists_that_share_one_branch_are_used_together_whatever_else_they_collect() -> None:
    """Both lists collect ``a.yes``, so an item on that branch is in both. ``those`` also collects ``a.no``."""
    graph = Graph.compile(
        make_graph(
            ("loop", numbers), ("a", check), ("end", total),
            edges=[
                ("loop.result", "a.n"),
                ("a.yes", "end.these"), ("a.yes", "end.those"), ("a.no", "end.those"),
            ],
            inputs={"n": "loop.n"}, outputs={"result": "end.result"},
        ),
        REGISTRY,
    )  # fmt: skip

    assert graph.problems == []
    assert graph.run_sync({"n": 4}).outputs == {"result": 8}  # 1 and 3, in both lists
