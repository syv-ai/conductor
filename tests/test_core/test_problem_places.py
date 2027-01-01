"""Where a problem is: the path in the graph record for a graph's, and the argument first for a call's.

An editor marks a fault by its ``loc`` alone. So the ``loc`` of a problem of a graph leads to the entry in the record
it is about, or to where the entry would be when the record leaves it out.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import pytest
from conductor import (
    Ask,
    Context,
    Graph,
    GraphRecord,
    InvalidCallError,
    NodeRegistry,
    Problem,
    Series,
    Upgrade,
    make_graph,
    node,
)
from pydantic import ValidationError


class HostContext:
    """A context class for the nodes that ask for one."""


@dataclass
class Halves[T]:
    """Two outputs, one with a default that fits only a number."""

    first: T
    second: T = 0  # type: ignore[assignment]


@dataclass
class Plan:
    """Two questions."""

    hours: int
    note: str


registry = NodeRegistry(context_type=HostContext)


@registry.node("shout")
def shout(line: str, mark: str = "!") -> str:
    return line.upper() + mark


@registry.node("count")
def count(n: int) -> int:
    return n


@registry.node("halve")
def halve[T](whole: T) -> Halves[T]:
    return Halves[T](whole)  # type: ignore[arg-type]


@registry.node("wrong-context")
def wrong_context(ctx: Context[int]) -> int:
    return ctx


@registry.node("plan", asks=True)
def plan(task: str) -> Plan:
    raise Ask(f"How long does {task} take?")


@registry.node("approve", asks=True)
def approve(amount: int) -> bool:
    raise Ask(f"Approve {amount}?")


@registry.node("lines")
def lines(text: str) -> Series[str]:
    return text.split()


def named_by_text(names: str) -> dict[str, Any]:
    return {name: str for name in names.split(",")}


@registry.node("pick", compute_outputs=named_by_text)
def pick(names: str) -> dict[str, str]:
    return {name: name for name in names.split(",")}


def problems(record: Mapping[str, object]) -> list[tuple[str, tuple[str | int, ...]]]:
    return [(each.type, each.loc) for each in Graph.compile(record, registry).problems]


def refused(call: Callable[[], object]) -> list[Problem]:
    with pytest.raises(InvalidCallError) as caught:
        call()
    return caught.value.problems


def places(call: Callable[[], object]) -> list[tuple[str, tuple[str | int, ...]]]:
    return [(each.type, each.loc) for each in refused(call)]


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        pytest.param(
            {"nodes": {"s": {"node": "nowhere"}}}, ("unknown_node", ("nodes", "s")), id="a node"
        ),
        pytest.param(
            {"nodes": {"c": {"node": "count", "inputs": {"n": {"constant": "many"}}}}},
            ("invalid_value", ("nodes", "c", "inputs", "n")),
            id="a node's input",
        ),
        pytest.param(
            {"nodes": {"c": {"node": "count"}}},
            ("input_has_no_value", ("nodes", "c", "inputs", "n")),
            id="an input the record leaves out",
        ),
        pytest.param(
            {"nodes": {"inputs": {"node": "count"}}},
            ("input_has_no_value", ("nodes", "inputs", "inputs", "n")),
            id="a node with the id inputs",
        ),
        pytest.param(
            {"inputs": {"spare": {}}},
            ("graph_input_not_used", ("inputs", "spare")),
            id="a graph input",
        ),
        pytest.param(
            {
                "inputs": {"n": {"default": "many"}},
                "nodes": {"c": {"node": "count", "inputs": {"n": {"graph_input": "n"}}}},
            },
            ("graph_input_default_invalid", ("inputs", "n")),
            id="a graph input's default",
        ),
        pytest.param(
            {"inputs": {"n": {"type": "int", "default": "many"}}},
            ("graph_input_default_invalid", ("inputs", "n")),
            id="the default of a graph input no node takes",
        ),
        pytest.param(
            {"inputs": {"n": {"type": "integer"}}},
            ("unknown_type", ("inputs", "n", "type")),
            id="a graph input's type",
        ),
        pytest.param(
            {"inputs": {"n": {"type": "Series[Series[int]]"}}},
            ("graph_input_type_invalid", ("inputs", "n", "type")),
            id="a type no input can have",
        ),
        pytest.param(
            {"nodes": {"w": {"node": "wrong-context"}}},
            ("context_does_not_fit", ("nodes", "w")),
            id="a context, which has no place in the record",
        ),
        pytest.param(
            {"nodes": {"p": {"node": "pick", "inputs": {"names": {"constant": "a.b"}}}}},
            ("compute_hook_returned_invalid", ("nodes", "p")),
            id="a port a hook gives, which has no place in the record",
        ),
    ],
)
def test_a_problem_of_a_graph_is_at_its_path_in_the_record(
    record: dict[str, Any], expected: tuple[str, tuple[str | int, ...]]
) -> None:
    assert problems(record) == [expected]


def test_a_problem_of_a_graph_output_is_at_the_graph_output() -> None:
    record = {
        "nodes": {"s": {"node": "shout", "inputs": {"line": {"constant": "a"}}}},
        "outputs": {
            "p": {"node": "s", "output": "nothing"},
            "q": {"node": "ghost", "output": "result"},
        },
    }
    assert [loc for _, loc in problems(record)] == [("outputs", "p"), ("outputs", "q")]


def test_a_problem_of_a_nodes_own_output_is_at_the_node_and_names_the_output() -> None:
    record = {
        "nodes": {
            "s": {"node": "shout", "inputs": {"line": {"constant": "a"}}},
            "h": {
                "node": "halve",
                "inputs": {"whole": {"sources": [{"node": "s", "output": "result"}]}},
            },
        }
    }
    [problem] = Graph.compile(record, registry).problems
    assert (problem.type, problem.loc) == ("output_default_bound_invalid", ("nodes", "h"))
    assert problem.ctx["output"] == "second"


def test_a_fault_in_the_type_of_a_column_is_at_that_columns_type() -> None:
    """Every column with a fault has a problem of its own, also when two name the same type."""
    columns = [
        {"name": "region", "type": "str"},
        {"name": "amount", "type": "money"},
        {"name": "vat", "type": "money"},
    ]
    unknown = {"inputs": {"sales": {"type": "Table", "columns": columns}}}
    assert problems(unknown) == [
        ("unknown_type", ("inputs", "sales", "columns", 1, "type")),
        ("unknown_type", ("inputs", "sales", "columns", 2, "type")),
    ]
    not_kept = [
        *columns[:1],
        {"name": "tags", "type": "Series[str]"},
        {"name": "p", "type": "Path"},
    ]
    assert problems({"inputs": {"sales": {"type": "Table", "columns": not_kept}}}) == [
        ("graph_input_type_invalid", ("inputs", "sales", "columns", 1, "type")),
        ("graph_input_type_invalid", ("inputs", "sales", "columns", 2, "type")),
    ]


def test_a_default_its_type_refuses_stops_every_node_that_takes_the_graph_input() -> None:
    record = {
        "inputs": {"n": {"default": "many"}},
        "nodes": {
            "a": {"node": "count", "inputs": {"n": {"graph_input": "n"}}},
            "b": {"node": "count", "inputs": {"n": {"graph_input": "n"}}},
            "c": {"node": "count", "inputs": {"n": {"constant": 1}}},
        },
    }
    graph = Graph.compile(record, registry)
    for stopped in ("a", "b"):
        assert places(lambda stopped=stopped: graph.run_sync({"n": 1}, up_to=[stopped])) == [
            ("graph_input_default_invalid", ("inputs", "n"))
        ]
    assert graph.run_sync({"n": 1}, up_to=["c"]).results["c"]["result"] == 1


def test_a_run_of_a_graph_with_problems_is_refused_with_them_as_they_are() -> None:
    graph = Graph.compile({"nodes": {"c": {"node": "count"}}}, registry)
    assert refused(graph.run_sync) == graph.problems


# -- a call ------------------------------------------------------------------


def test_a_refused_answer_is_at_the_answer_and_the_question() -> None:
    run = Graph.compile(make_graph(plan), registry).run_sync({"task": "painting"})
    waiting_id = run.waiting[0].id
    assert places(lambda: run.with_answers({waiting_id: {"hours": "two", "colour": "red"}})) == [
        ("invalid_answer_to_question", ("answers", waiting_id, "hours")),
        ("missing_answer", ("answers", waiting_id, "note")),
        ("unknown_question", ("answers", waiting_id, "colour")),
    ]
    assert places(lambda: run.with_answers({"gone": 1})) == [("not_waiting", ("answers", "gone"))]


def test_one_answer_given_alone_has_the_place_it_has_in_a_mapping() -> None:
    run = Graph.compile(make_graph(approve), registry).run_sync({"amount": 5})
    waiting_id = run.waiting[0].id
    expected = [("invalid_answer", ("answers", waiting_id))]
    assert places(lambda: run.with_answers(waiting_id, "yes")) == expected
    assert places(lambda: run.with_answers({waiting_id: "yes"})) == expected


def test_a_fault_in_the_shape_of_a_record_is_as_pydantic_says_it_for_the_record() -> None:
    record = {
        "nodes": {
            "a.b": {"node": "shout"},
            "s": {"node": "shout", "version": "2", "foo": 1},
        },
        "outputs": {"p": {"output": "result"}},
    }
    with pytest.raises(ValidationError) as of_the_model:
        GraphRecord.model_validate(record)
    assert [(p.type, p.loc, p.msg) for p in refused(lambda: Graph.compile(record, registry))] == [
        (error["type"], error["loc"], error["msg"]) for error in of_the_model.value.errors()
    ]


def test_a_refused_decline_is_at_the_argument() -> None:
    run = Graph.compile(make_graph(approve), registry).run_sync({"amount": 5})
    assert places(lambda: run.with_decline("gone")) == [("not_waiting", ("waiting_id",))]
    assert places(lambda: run.with_decline(5)) == [  # type: ignore[arg-type]
        ("invalid_argument", ("waiting_id",))
    ]


def test_a_node_id_the_graph_lacks_is_at_its_index_in_the_argument() -> None:
    graph = Graph.compile(make_graph(approve), registry)
    assert places(lambda: graph.run_sync({"amount": 5}, up_to=["approve", "gone"])) == [
        ("node_not_in_graph", ("up_to", 1))
    ]


def test_a_missing_context_is_at_the_argument_and_names_the_node() -> None:
    signed = NodeRegistry(context_type=HostContext)

    @signed.node("sign")
    def sign(ctx: Context[HostContext]) -> str:
        return "signed"

    signed.subgraph("signing", make_graph(sign))
    graph = Graph.compile(make_graph(("s", signed["signing"])), signed)
    [problem] = refused(graph.run_sync)
    assert (problem.type, problem.loc) == ("context_missing", ("context",))
    assert problem.ctx["node_id"] == "s/sign"


def test_make_graph_says_which_argument_names_a_node_it_was_not_given() -> None:
    assert places(lambda: make_graph(shout, count, edges=[("shout.result", "gone.n")])) == [
        ("node_not_in_graph", ("edges", 0, 1))
    ]


def test_an_upgrade_names_the_node_by_its_path_in_the_record() -> None:
    @node("wave")
    def wave_v1(name: str) -> str:
        return name

    @node("wave", replaces=wave_v1, upgrade=Upgrade(renamed_inputs={"name": "first"}))
    def wave(first: str) -> str:
        return first

    waving = NodeRegistry()
    waving.add(wave)
    record = make_graph(("w", wave_v1))
    assert places(lambda: waving.upgrade(record, "w", to=3)) == [
        ("cannot_move_to_version", ("nodes", "w"))
    ]
    assert places(lambda: waving.upgrade(record, "gone")) == [("node_not_in_graph", ("node_id",))]
