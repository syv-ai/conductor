"""Tests which branch an output of a subgraph node is on, when a branch leads into the subgraph.

Two edges may share an input only when they never both have a value. ``route`` has the branches ``small`` and ``big``.
The subgraph ``pair`` has two separate nodes inside: ``left`` reads its input ``a``, and ``right`` its input ``b``. With
``route.small`` wired to ``pair.b``, the output ``right`` is on that branch. ``left`` isn't: it has a value whichever
way ``route`` goes, as it has when the nodes are drawn in one graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
from conductor import (
    SKIPPED,
    Graph,
    InvalidCallError,
    NodeRegistry,
    Run,
    Series,
    make_graph,
    subgraph,
)

REGISTRY = NodeRegistry()


def _node(node_id: str) -> Any:
    return REGISTRY.node(node_id, title=node_id, description=node_id)


@dataclass
class Way:
    small: int = SKIPPED
    big: int = SKIPPED


@_node("route")
def route(n: int) -> Way:
    return Way(small=n) if n < 10 else Way(big=n)


@_node("inc")
def inc(n: int) -> int:
    return n + 1


@_node("add")
def add(n: int, m: int) -> int:
    return n + m


@_node("upto")
def upto(n: int) -> Series[int]:
    return list(range(n))


@_node("total")
def total(values: Series[int]) -> int:
    return sum(values)


@_node("totals")
def totals(these: Series[int], those: Series[int]) -> int:
    return sum(these) + sum(those)


def _subgraph(node_id: str, *nodes: Any, **wired: Any) -> None:
    REGISTRY.add(subgraph(node_id, make_graph(*nodes, **wired), title=node_id, description=node_id))


_subgraph(
    "pair", ("left", inc), ("right", inc), edges=[],
    inputs={"a": "left.n", "b": "right.n"}, outputs={"left": "left.result", "right": "right.result"},
)  # fmt: skip
_subgraph(
    "pair-inside", ("in", REGISTRY["pair"]), edges=[],
    inputs={"a": "in.a", "b": "in.b"}, outputs={"left": "in.left", "right": "in.right"},
)  # fmt: skip
_subgraph(
    "either", ("way", route), ("small", inc), ("both", add), ("joined", inc),
    edges=[("way.small", "small.n"), ("way.big", "both.n"), ("small.result", "joined.n"), ("both.result", "joined.n")],
    inputs={"a": "way.n", "b": "both.m"}, outputs={"joined": "joined.result"},
)  # fmt: skip


def graph_with(
    node: str, *, edges: list[tuple[str, str]], more: tuple[Any, ...] = (), **wired: Any
) -> Graph[None]:
    """Compiles ``route``, the subgraph ``node`` as ``s``, ``more`` nodes, and ``out``, wired with ``edges``."""
    nodes = (("route", route), ("s", REGISTRY[node]), *more, ("out", wired.pop("out", inc)))
    return Graph.compile(
        make_graph(*nodes, edges=edges, outputs={"out": "out.result"}, **wired), REGISTRY
    )


def problems(graph: Graph[None]) -> list[tuple[str, tuple[str | int, ...]]]:
    return [(problem.type, problem.loc) for problem in graph.problems]


@pytest.mark.parametrize(
    ("node", "output"),
    [("pair", "left"), ("pair-inside", "left"), ("either", "joined")],
    ids=["not-read", "not-read-two-deep", "read-on-one-way-inside-only"],
)
def test_an_output_that_has_a_value_without_the_branch_shares_no_input_with_another_branch(
    node: str, output: str
):
    """The branch leads into ``b``, which the output does without. So it may have a value beside ``route.big``, and a
    run would have to drop one of the two."""
    graph = graph_with(
        node,
        edges=[("route.small", "s.b"), (f"s.{output}", "out.n"), ("route.big", "out.n")],
        inputs={"x": ["route.n", "s.a"]},
    )
    assert problems(graph) == [("several_edges_into_one_input", ("nodes", "out", "inputs", "n"))]


@pytest.mark.parametrize("node", ["pair", "pair-inside"])
def test_an_output_that_reads_the_branch_shares_an_input_with_another(node: str):
    """``right`` reads ``b``, so it has a value only when ``route`` gave ``small`` one."""
    graph = graph_with(
        node,
        edges=[("route.small", "s.b"), ("s.right", "out.n"), ("route.big", "out.n")],
        inputs={"x": ["route.n", "s.a"]},
    )
    assert graph.problems == []
    assert graph.run_sync({"x": 1}).outputs == {"out": 3}
    assert graph.run_sync({"x": 10}).outputs == {"out": 11}


def test_an_output_made_per_item_of_a_list_on_a_branch_is_on_that_branch():
    """The subgraph node is called per item of a list made from ``route.small``. Without the list nothing inside is
    called, so ``left`` is on the branch too, though it doesn't read the item."""
    graph = graph_with(
        "pair",
        more=(("list", upto), ("sum", total)),
        edges=[
            ("route.small", "list.n"),
            ("list.result", "s.b"),
            ("s.left", "sum.values"),
            ("sum.result", "out.n"),
            ("route.big", "out.n"),
        ],
        inputs={"x": ["route.n", "s.a"]},
    )
    assert graph.problems == []
    assert graph.run_sync({"x": 2}).outputs == {"out": 7}
    assert graph.run_sync({"x": 10}).outputs == {"out": 11}


def test_two_lists_may_be_collected_when_one_has_every_item():
    """``route`` runs per item, and ``left`` has a value for each. So the items ``route`` sent ``big`` are in both
    lists, and the two inputs aren't ``series_from_different_branches``. ``right`` is on the other branch, so with it
    they are."""
    edges = [
        ("list.result", "route.n"),
        ("list.result", "s.a"),
        ("route.small", "s.b"),
        ("route.big", "out.those"),
    ]
    whole, never = (
        graph_with(
            "pair", more=(("list", upto),), out=totals, edges=[*edges, (f"s.{output}", "out.these")]
        )
        for output in ("left", "right")
    )
    assert whole.problems == []
    assert whole.run_sync({"n": 12}).outputs == {"out": 11 + 12 + 10 + 11}
    assert problems(never) == [("series_from_different_branches", ("nodes", "out"))]


def test_a_saved_run_of_a_refused_graph_is_refused_with_the_graphs_problems():
    """A graph with problems loads no run, so the problem names what to fix in the graph."""
    wired = [("route.small", "s.b"), ("route.big", "out.n")]
    inputs = {"x": ["route.n", "s.a"]}
    taken = graph_with("pair", edges=[*wired, ("s.right", "out.n")], inputs=inputs)
    refused = graph_with("pair", edges=[*wired, ("s.left", "out.n")], inputs=inputs)
    with pytest.raises(InvalidCallError) as raised:
        Run.from_json(taken.run_sync({"x": 1}).to_json(), refused)
    assert raised.value.problems == refused.problems
