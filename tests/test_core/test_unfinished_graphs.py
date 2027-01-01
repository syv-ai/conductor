"""Tests for running up to one node of an unfinished graph: one with a problem, or with an input that has no value.

With ``up_to``, a run asks only for what the named nodes need. What a node gave before it broke is kept, and reused
once it is mended.

In most tests ``a`` is the node a person presses, and the others stand beside it. ``WHOLE`` is a graph with no problem. Each call is written down in ``CALLS``.
"""

import asyncio
import json
from collections.abc import Callable, Collection, Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import date
from random import Random
from threading import Event
from typing import Any, TypedDict

import polars as pl
import pytest
from conductor import (
    SKIPPED,
    Ask,
    Graph,
    InvalidCallError,
    NodeError,
    NodeRegistry,
    Policy,
    Run,
    RunError,
    Series,
    Table,
    host_type,
    subgraph,
)
from conductor.events import RunCheckpoint, RunEnd

CALLS: list[tuple[str, Any]] = []


@pytest.fixture(autouse=True)
def _no_calls_yet() -> None:
    CALLS.clear()


def _called() -> list[tuple[str, Any]]:
    """Returns the calls made since it was last asked."""
    made = list(CALLS)
    CALLS.clear()
    return made


class Row(TypedDict):
    name: str
    due: date


@host_type("person", title="Person")
@dataclass(frozen=True)
class Person:
    name: str
    born: date


@dataclass(frozen=True)
class Way:
    left: str = SKIPPED
    right: str = SKIPPED


def _names(names: str) -> dict[str, Any]:
    if "!" in names:
        raise NodeError("A name can't have a '!'.")
    return dict.fromkeys(names.split(","), str)


def _registry(
    *without: str, broken_subgraph: bool = False, never_reuse: Collection[str] = ()
) -> NodeRegistry[None]:
    """Returns the nodes the tests use, but those ``without`` names, as after a deploy that lost them.

    The nodes ``never_reuse`` names have a policy that says so, as after a deploy that gave them one.
    """
    registry: NodeRegistry[None] = NodeRegistry()

    def node(name: str, **options: Any) -> Callable[[Any], Any]:
        if name in without:
            return lambda function: function
        if name in never_reuse:
            options["policy"] = Policy(reuse_when_inputs_match=False)
        return registry.node(name, title=name, description="For a test.", **options)

    @node("upper")
    def upper(text: str) -> str:
        CALLS.append(("upper", text))
        return text.upper()

    @node("day")
    def day(text: str) -> date:
        CALLS.append(("day", text))
        return date(2026, 1, len(text))

    @node("lines")
    def lines(text: str) -> Series[str]:
        CALLS.append(("lines", text))
        return text.split()

    @node("double")
    def double(number: int) -> int:
        CALLS.append(("double", number))
        return 2 * number

    @node("endless")
    def endless(number: float) -> float:
        CALLS.append(("endless", number))
        return float("inf")

    @node("approve", asks=True)
    def approve(text: str) -> bool:
        CALLS.append(("approve", text))
        raise Ask(f"{text}?")

    @node("mail", policy=Policy(reuse_when_inputs_match=False))
    def mail(text: str) -> str:
        CALLS.append(("mail", text))
        return "sent"

    @node("fetch", policy=Policy(on_failure="skip"))
    def fetch(text: str) -> str:
        CALLS.append(("fetch", text))
        if text == "b":
            raise NodeError("No answer.")
        return text

    @node("way")
    def way(text: str) -> Way:
        CALLS.append(("way", text))
        return Way(right=text)

    @node("named", compute_outputs=_names)
    def named(names: str, text: str) -> dict[str, str]:
        CALLS.append(("named", names))
        return dict.fromkeys(names.split(","), text)

    @node("two")
    def two(one: str, other: str) -> str:
        CALLS.append(("two", one))
        return one + other

    @node("rows")
    def rows(table: Table[Row]) -> int:
        CALLS.append(("rows", table.height))
        return table.height

    @node("columns")
    def columns(table: Table) -> str:
        return str(table.schema["due"])

    @node("born")
    def born(person: Person) -> date:
        CALLS.append(("born", person.name))
        return person.born

    @node("memory")
    def memory(text: str) -> object:
        CALLS.append(("memory", text))
        return object()

    @node("free", policy=Policy(costs_nothing=True))
    def free(text: str) -> str:
        CALLS.append(("free", text))
        return text

    inner = {
        "inputs": {"text": {}, "other": {}},
        "nodes": {
            "first": {
                "node": "upper",
                "inputs": {} if broken_subgraph else {"text": _given("text")},
            },
            "second": {"node": "upper", "inputs": {"text": _given("other")}},
        },
        "outputs": {
            "one": {"node": "first", "output": "result"},
            "two": {"node": "second", "output": "result"},
        },
    }
    registry.add(subgraph("pair", inner, title="Pair", description="For a test."))
    return registry


def _given(name: str) -> dict[str, str]:
    return {"graph_input": name}


def _from(*places: str) -> dict[str, Any]:
    """Returns the entry of an input wired to ``places``, such as ``"lines.result"``."""
    pairs = [place.split(".") for place in places]
    return {"sources": [{"node": node, "output": output} for node, output in pairs]}


def _node(name: str, **inputs: Any) -> dict[str, Any]:
    return {"node": name, "inputs": inputs}


A = _node("upper", text=_given("text"))

WHOLE: dict[str, Any] = {
    "a": A,
    "b": _node("day", text=_given("text")),
    "c": _node("double", number={"constant": 3}),
    "l": _node("lines", text=_given("text")),
    "p": _node("upper", text=_from("l.result")),
    "s": _node("pair", text=_from("p.result"), other=_given("text")),
    "q": _node("approve", text=_given("text")),
    "n": _node("named", names={"constant": "x,y"}, text=_given("text")),
    "k": _node("upper", text={"constant": "k"}),
}


def _graph(
    nodes: Mapping[str, Any],
    registry: NodeRegistry[None] | None = None,
    inputs: Mapping[str, Any] | None = None,
    outputs: Mapping[str, str] | None = None,
) -> Graph[None]:
    record = {
        "inputs": {"text": {}} if inputs is None else inputs,
        "nodes": nodes,
        "outputs": {
            name: {"node": place.split(".")[0], "output": place.split(".")[1]}
            for name, place in (outputs or {}).items()
        },
    }
    return Graph.compile(record, registry or _registry())


def _with(**changed: Any) -> dict[str, Any]:
    """Returns the nodes of ``WHOLE`` with some of them changed, and without those that are ``None``."""
    return {id: node for id, node in {**deepcopy(WHOLE), **changed}.items() if node is not None}


def _refused(call: Callable[[], object]) -> list[tuple[str, tuple[Any, ...]]]:
    with pytest.raises(InvalidCallError) as refused:
        call()
    return [(problem.type, problem.loc) for problem in refused.value.problems]


def _saved_and_read(run: Run[None]) -> Run[None]:
    """Returns the run read back from its JSON, which must give the same run."""
    read = Run.from_json(run.to_json(), run.graph)
    assert read.to_json() == run.to_json()
    assert (read.results, read.progress, read.status, dict(read.inputs)) == (
        run.results,
        run.progress,
        run.status,
        dict(run.inputs),
    )
    return read


TEXT = {"text": "hej du"}


# -- each kind of problem, where it stands ------------------------------------------------------------------------

#: Each problem on the node ``x``, or on no node: the nodes that have it, and what else the graph is compiled with.
NO_VALUE = {"x": _node("upper")}
ON_A_NODE: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    "input_has_no_value": (NO_VALUE, {}),
    "unknown_node": ({"x": _node("gone", text=_given("text"))}, {}),
    "unknown_version": ({"x": {**A, "version": 9}}, {}),
    "unknown_input": ({"x": _node("upper", text=_given("text"), more={"constant": 1})}, {}),
    "invalid_value": ({"x": _node("double", number={"constant": "three"})}, {}),
    "edge_names_missing_node": ({"x": _node("upper", text=_from("gone.result"))}, {}),
    "unknown_output": ({"o": A, "x": _node("upper", text=_from("o.gone"))}, {}),
    "type_mismatch": ({"o": A, "x": _node("double", number=_from("o.result"))}, {}),
    "graph_input_not_declared": ({"x": _node("upper", text=_given("gone"))}, {}),
    "cycle": ({"x": _node("upper", text=_from("x.result"))}, {}),
    "compute_hook_failed": (
        {"x": _node("named", names={"constant": "!"}, text={"constant": "k"})},
        {},
    ),
    "subgraph_has_problems": (
        {"x": _node("pair", text=_given("text"), other=_given("text"))},
        {"registry": lambda: _registry(broken_subgraph=True)},
    ),
}


def _reading_x(kind: str) -> dict[str, Any]:
    """Returns a node that reads ``x``, by the output it has or would have."""
    output = {"subgraph_has_problems": "one", "compute_hook_failed": "gone"}.get(kind, "result")
    return _node("upper", text=_from(f"x.{output}"))


@pytest.mark.parametrize("kind", ON_A_NODE)
def test_a_problem_stops_its_node_and_those_after_it_and_no_other(kind: str) -> None:
    nodes, options = ON_A_NODE[kind]
    options = {name: make() for name, make in options.items()}
    after = {"y": _reading_x(kind), "z": _node("upper", text=_from("y.result"))}
    before = {"a": A, "beside": _node("upper", text=_from("a.result"))}
    graph = _graph({**before, **nodes, **after}, **options)
    on_x = [
        (problem.type, problem.loc)
        for problem in graph.problems
        if problem.loc[:2] == ("nodes", "x")
    ]
    assert [type for type, _ in on_x] == [kind]

    run = graph.run_sync({"text": "t"}, up_to=["beside"])
    assert run.results["beside"] == {"result": "T"} and run.status == "ready"
    assert set(graph.describe().nodes) == set(run.results) and run.progress.total is None
    for named in ("x", "y", "z"):
        for call in (
            lambda named=named: graph.with_inputs(TEXT, up_to=[named]),
            lambda named=named: graph.run_sync(TEXT, up_to=["a", named]),
            lambda named=named: run.resume_sync(up_to=[named]),
            lambda named=named: run.stream(up_to=[named]),
            lambda named=named: run.again_sync(up_to=[named]),
        ):
            assert on_x[0] in _refused(call)
            assert {loc[1] for _, loc in _refused(call)} <= {"x", "y", "z"}
    for call in (
        lambda: graph.with_inputs(TEXT),
        lambda: graph.run_sync(TEXT),
        run.resume_sync,
        run.stream,
        run.again_sync,
        run.with_inputs,
        run.estimate_sync,
    ):
        assert _refused(call) == [(problem.type, problem.loc) for problem in graph.problems]
    _saved_and_read(run)


@pytest.mark.parametrize(
    ("options", "problem"),
    [
        ({"outputs": {"o": "gone.result"}}, ("graph_output_names_missing_node", ("outputs", "o"))),
        ({"outputs": {"o": "a.gone"}}, ("graph_output_not_found", ("outputs", "o"))),
        ({"inputs": {"text": {}, "spare": {}}}, ("graph_input_not_used", ("inputs", "spare"))),
    ],
)
def test_a_problem_on_no_node_stops_none_but_the_run_is_never_complete(
    options: dict[str, Any], problem: tuple[str, tuple[str, ...]]
) -> None:
    graph = _graph({"a": A}, **options)
    run = graph.run_sync(TEXT, up_to=["a"])

    assert run.results == {"a": {"result": "HEJ DU"}} and run.progress.finished == 1
    assert run.status == "ready" and _saved_and_read(run).status == "ready"
    assert _refused(run.resume_sync) == [problem]
    with pytest.raises(RunError):
        run.outputs


@pytest.mark.parametrize("ids", [("first", "second"), ("second", "first")])
def test_a_graph_input_used_two_ways_stops_every_node_that_takes_it(ids: tuple[str, str]) -> None:
    """The problem is reported at the later of the two by id, so the other one is tried in both orders."""
    text, number = ids
    nodes = {text: _node("upper", text=_given("n")), number: _node("double", number=_given("n"))}
    graph = _graph({"a": A, **nodes}, inputs={"text": {}, "n": {}})

    for named in ids:
        assert [
            type for type, _ in _refused(lambda named=named: graph.run_sync(TEXT, up_to=[named]))
        ] == ["graph_input_used_two_ways"]
    # its value has no one type to be checked by, so it is kept
    run = graph.run_sync({**TEXT, "n": 3}, up_to=["a"])
    assert run.results["a"] == {"result": "HEJ DU"} and run.inputs["n"] == 3


def test_a_default_that_is_refused_stops_every_node_that_takes_the_graph_input() -> None:
    nodes = {
        "a": A,
        "x": _node("double", number=_given("n")),
        "y": _node("double", number=_given("n")),
    }
    graph = _graph(nodes, inputs={"text": {}, "n": {"default": "three"}})

    for named in ("x", "y"):
        assert _refused(lambda named=named: graph.run_sync({**TEXT, "n": 3}, up_to=[named])) == [
            ("invalid_value", ("inputs", "n"))
        ]
    assert graph.run_sync(TEXT, up_to=["a"]).status == "ready"


def test_only_the_problems_in_the_way_are_told_and_each_once() -> None:
    nodes = {
        "a": A,
        "x": _node("upper"),
        "y": _node("double", number={"constant": "three"}),
        "z": _node("named", names={"constant": "n"}, text=_from("x.result")),
        "both": _node("pair", text=_from("x.result"), other=_from("z.n")),
    }
    graph = _graph(nodes, outputs={"o": "gone.result"})

    assert _refused(lambda: graph.run_sync(TEXT, up_to=["both", "z"])) == [
        ("input_has_no_value", ("nodes", "x", "inputs", "text"))
    ]
    assert _refused(lambda: graph.run_sync(TEXT, up_to=["both", "y"])) == [
        ("input_has_no_value", ("nodes", "x", "inputs", "text")),
        ("invalid_value", ("nodes", "y", "inputs", "number")),
    ]


def test_a_problem_inside_a_loop_and_a_subgraph_stops_no_other_node_of_the_loop() -> None:
    nodes = {
        "l": _node("lines", text=_given("text")),
        "each": _node("upper", text=_from("l.result")),
        "x": _node("double", number=_from("l.result")),
        "pair": _node("pair", text=_from("each.result"), other=_from("l.result")),
        "bad": _node("pair", text=_from("l.result"), other=_from("x.result")),
    }
    run = _graph(nodes).run_sync(TEXT, up_to=["pair"])

    assert run.results["pair"] == {"one": ["HEJ", "DU"], "two": ["HEJ", "DU"]}
    assert run.results["bad"] == {"one": None, "two": None}
    assert "bad/first" not in run.results and "pair/first" in run.results


def test_a_node_that_cant_be_called_is_shown_in_its_place_among_the_others() -> None:
    nodes = {
        "a": _node("upper", text=_from("x.result")),
        "l": _node("lines", text=_given("text")),
        "x": _node("upper"),
        "z": _node("gone"),
    }
    run = _graph(nodes).run_sync(TEXT, up_to=["l"])

    in_order = list(run.graph.describe().nodes)
    assert in_order == ["l", "x", "a", "z"]
    assert list(run.results) == list(run.progress.nodes) == in_order
    assert run.results == {
        "l": {"result": ["hej", "du"]},
        "x": {"result": None},
        "a": {"result": None},
        "z": {},
    }
    assert json.loads(run.results_to_json()) == run.results
    counts = run.progress.nodes
    assert (counts["x"].total, counts["x"].known, counts["x"].finished) == (None, 0, 0)
    assert (run.progress.total, run.progress.finished, run.progress.known) == (None, 1, 1)


# -- graph inputs -------------------------------------------------------------------------------------------------


def _two_inputs(**options: Any) -> Graph[None]:
    nodes = {"a": A, "b": _node("double", number=_given("n"))}
    return _graph(nodes, inputs={"text": {}, "n": {}}, **options)


def test_a_wrong_or_an_unknown_input_is_refused_wherever_it_is_taken() -> None:
    graph = _two_inputs()

    assert _refused(lambda: graph.run_sync({**TEXT, "n": "three"}, up_to=["a"])) == [
        ("invalid_input", ("inputs", "n"))
    ]
    assert _refused(lambda: graph.run_sync({**TEXT, "m": 3}, up_to=["a"])) == [
        ("unknown_graph_input", ("inputs", "m"))
    ]
    assert _refused(lambda: graph.run_sync({"n": "three", "m": 3}, up_to=["a"])) == [
        ("unknown_graph_input", ("inputs", "m")),
        ("missing_input", ("inputs", "text")),
        ("invalid_input", ("inputs", "n")),
    ]


def test_a_run_with_an_input_missing_is_saved_and_goes_on_once_it_is_given() -> None:
    run = _saved_and_read(_two_inputs().run_sync(TEXT, up_to=["a"]))

    assert dict(run.inputs) == TEXT and run.status == "ready"
    assert run.estimate_sync(up_to=["a"]).nodes["a"].total == 1
    assert _refused(lambda: run.resume_sync(up_to=["b"])) == [("missing_input", ("inputs", "n"))]
    assert _called() == [("upper", "hej du")]
    assert run.again_sync({"n": 2}).results["b"] == {"result": 4} and _called() == [("double", 2)]


def test_a_missing_input_on_a_branch_not_taken_still_keeps_the_run_from_being_complete() -> None:
    nodes = {
        "a": _node("way", text=_given("text")),
        "b": _node("two", one=_from("a.left"), other=_given("n")),
    }
    graph = _graph(nodes, inputs={"text": {}, "n": {}})

    run = _saved_and_read(graph.run_sync(TEXT, up_to=["a"]))
    # every call has its outcome, since the one on the branch is skipped
    assert run.progress.finished == run.progress.total == 2
    assert run.status == "ready" and _refused(run.resume_sync) == [
        ("missing_input", ("inputs", "n"))
    ]
    assert run.again_sync({"n": "x"}).status == "complete"


def test_a_subgraph_asks_only_for_the_inputs_of_the_outputs_that_are_read() -> None:
    nodes = {
        "a": _node("fetch", text=_given("text")),
        "b": _node("pair", text=_from("a.result"), other=_given("other")),
    }
    graph = _graph(nodes, inputs={"text": {}, "other": {}})

    # only the node behind "two" takes the missing input
    run = graph.run_sync({"text": "x"}, up_to=["a"])
    assert run.status == "ready" and run.results["b"] == {"one": None, "two": None}
    reads_one = _graph(
        {**nodes, "c": _node("upper", text=_from("b.one"))}, inputs=graph.record.inputs
    )
    assert reads_one.run_sync({"text": "x"}, up_to=["c"]).results["c"] == {"result": "X"}


@pytest.mark.parametrize(
    ("given", "takes"),
    [
        (3, "double"),
        ({"name": "Ida", "born": "2000-01-02"}, "born"),
        (Person("Ida", date(2000, 1, 2)), "born"),
        ([{"name": "Ida", "due": "2026-01-02"}], "rows"),
        (pl.DataFrame({"name": ["Ida"], "due": [date(2026, 1, 2)]}), "rows"),
    ],
)
def test_the_value_of_an_input_with_no_type_is_kept_and_checked_once_it_has_one(
    given: object, takes: str
) -> None:
    """Its one node was lost in a deploy. An editor gives the same inputs at each press."""
    port = {"double": "number", "born": "person", "rows": "table"}[takes]
    nodes = {"a": A, "b": _node(takes, **{port: _given("n")})}
    inputs: dict[str, Any] = {"text": {}, "n": {}}
    whole, broken = (_graph(nodes, r, inputs) for r in (_registry(), _registry(takes)))
    first = whole.run_sync({**TEXT, "n": given})
    _called()

    run = _saved_and_read(broken.run_sync({**TEXT, "n": given}, previous=first, up_to=["a"]))
    run = _saved_and_read(run.again_sync(up_to=["a"]))
    assert _called() == []
    for mended in (
        whole.run_sync(run.inputs, previous=run),
        Run.from_json(run.to_json(), whole).resume_sync(),
    ):
        assert mended.status == "complete" and mended.results == first.results
        assert _called() == []


def test_a_date_kept_in_rows_for_a_bare_table_is_its_text_and_in_a_frame_a_date() -> None:
    """The value is kept as JSON, which has no dates, and a bare table names no type of its columns."""
    nodes = {"a": A, "b": _node("columns", table=_given("n"))}
    inputs: dict[str, Any] = {"text": {}, "n": {}}
    whole, broken = (_graph(nodes, r, inputs) for r in (_registry(), _registry("columns")))
    rows = [{"due": date(2026, 1, 2)}]

    for given, column in ((rows, "String"), (pl.DataFrame(rows), "Date")):
        run = broken.run_sync({**TEXT, "n": given}, up_to=["a"])
        assert whole.run_sync(run.inputs).results["b"] == {"result": column}


def test_a_wrong_value_kept_for_an_input_with_no_type_is_refused_once_it_has_one() -> None:
    run = _two_inputs(registry=_registry("double")).run_sync({**TEXT, "n": "three"}, up_to=["a"])

    assert run.inputs["n"] == "three"
    whole = _two_inputs()
    assert _refused(lambda: whole.with_inputs(run.inputs, previous=run, up_to=["a"])) == [
        ("invalid_input", ("inputs", "n"))
    ]
    with pytest.raises(InvalidCallError) as refused:
        Run.from_json(run.to_json(), whole)
    (problem,) = refused.value.problems
    assert problem.type == "saved_run_unreadable" and problem.ctx["where"] == "inputs.n"


def test_a_value_json_cant_write_is_refused_for_an_input_with_no_type_too() -> None:
    graph = _two_inputs(registry=_registry("double"))

    for wrong in (object(), {1, 2}, float("inf"), [float("nan")]):
        assert _refused(lambda wrong=wrong: graph.run_sync({**TEXT, "n": wrong}, up_to=["a"])) == [
            ("invalid_input", ("inputs", "n"))
        ]


def test_the_value_of_an_input_nobody_takes_any_more_is_kept() -> None:
    """A person deletes the one node that took it, and presses another."""
    first = _two_inputs().run_sync({**TEXT, "n": 3})
    graph = _graph({"a": A}, inputs={"text": {}, "n": {}})

    run = _saved_and_read(graph.run_sync(first.inputs, previous=first, up_to=["a"]))
    assert dict(run.inputs) == {**TEXT, "n": 3} and _called() == [
        ("upper", "hej du"),
        ("double", 3),
    ]


def test_values_of_inputs_with_no_type_come_after_the_others_by_name() -> None:
    """So a run is saved as the same text in every process."""
    unused = [f"n{number}" for number in range(8)]
    graph = _graph({"a": A}, inputs=dict.fromkeys([*unused, "text"], {}))

    run = graph.run_sync({**dict.fromkeys(reversed(unused), 1), **TEXT}, up_to=["a"])
    assert list(run.inputs) == ["text", *unused]


def test_an_input_only_nodes_switched_off_take_is_refused_as_before() -> None:
    nodes = {"a": A, "b": {**_node("double", number=_given("n")), "off": True}, **NO_VALUE}
    graph = _graph(nodes, inputs={"text": {}, "n": {}})

    assert _refused(lambda: graph.run_sync({**TEXT, "n": 3}, up_to=["a"])) == [
        ("unknown_graph_input", ("inputs", "n"))
    ]


# -- where up_to is said ------------------------------------------------------------------------------------------


def test_up_to_said_at_one_of_the_two_places_only_is_refused_and_calls_nothing() -> None:
    graph = _graph({"a": A, **NO_VALUE})
    no_value = [("input_has_no_value", ("nodes", "x", "inputs", "text"))]

    assert _refused(lambda: graph.with_inputs(TEXT).resume_sync(up_to=["a"])) == no_value
    ready = graph.with_inputs(TEXT, up_to=["a"])
    assert _refused(ready.resume_sync) == _refused(ready.stream) == no_value
    assert _refused(lambda: ready.with_inputs().resume_sync(up_to=["a"])) == no_value
    assert ready.with_inputs(up_to=["a"]).resume_sync(up_to=["a"]).results["a"] == {
        "result": "HEJ DU"
    }
    assert _called() == [("upper", "hej du")]


def test_a_wrong_up_to_is_refused_where_it_is_given() -> None:
    graph = _graph({"a": A, **NO_VALUE})
    run = graph.run_sync(TEXT, up_to=["a"])

    for call in (
        graph.with_inputs,
        graph.run_sync,
        run.with_inputs,
        run.again_sync,
        run.resume_sync,
        run.stream,
    ):
        assert _refused(lambda call=call: call(up_to="a")) == [("invalid_argument", ("up_to",))]
        assert _refused(lambda call=call: call(up_to=["gone"])) == [
            ("node_not_in_graph", ("up_to", 0))
        ]


def test_the_ids_may_come_from_an_iterator_which_is_read_only_once() -> None:
    graph = _graph({"a": A, "b": WHOLE["b"], **NO_VALUE})
    run = graph.run_sync({"text": "x"}, up_to=["a", "b"])
    _called()

    for press in (
        lambda **said: graph.run_sync(TEXT, **said),
        lambda **said: graph.run_sync(TEXT, previous=run, **said),
        lambda **said: run.again_sync(TEXT, **said),
        lambda **said: graph.with_inputs(TEXT, up_to=["a"]).resume_sync(**said),
        lambda **said: _streamed(graph.with_inputs(TEXT, up_to=["a"]), **said)[-1].run,
    ):
        for up_to in (iter(["a"]), (node for node in ["a"]), {"a": 1}.keys()):
            assert press(up_to=up_to).results["a"] == {"result": "HEJ DU"}
            assert _called() == [("upper", "hej du")]
    for forget in (iter(["a"]), (node for node in ["a"])):
        run.again_sync(up_to=iter(["a"]), forget=forget)
        assert _called() == [("upper", "x")]


def _fails() -> Iterator[str]:
    yield "a"
    raise ValueError("The database is gone.")


@pytest.mark.parametrize(
    ("make", "at"),
    [(lambda: "a", []), (lambda: {"a": 1}, []), (lambda: 3, []), (lambda: [1], [0])]
    + [(lambda: iter(["a", 1]), [1]), (_fails, [1])],
)
def test_what_is_no_list_of_ids_is_refused_alike_wherever_it_is_given(
    make: Callable[[], Any], at: list[int]
) -> None:
    graph = _graph({"a": A, **NO_VALUE})
    run = graph.run_sync(TEXT, up_to=["a"])
    _called()

    for call in (graph.with_inputs, graph.run_sync, run.with_inputs, run.again_sync):
        with pytest.raises(InvalidCallError) as refused:
            call(TEXT, up_to=make())
        (problem,) = refused.value.problems
        assert (problem.type, problem.loc) == ("invalid_argument", ("up_to",))
        assert problem.ctx["function"] == "graph.with_inputs"
        assert [error["loc"] for error in problem.ctx["errors"]] == [at]
    assert _called() == []


def test_an_empty_up_to_asks_for_nothing_and_shows_what_still_holds() -> None:
    first = _graph({"a": A, "b": WHOLE["b"]}).run_sync(TEXT)
    _called()
    graph = _graph({"a": A, "b": _node("day")})

    assert graph.run_sync(up_to=[]).results == {"a": {"result": None}, "b": {"result": None}}
    run = graph.run_sync(TEXT, previous=first, up_to=[])
    assert run.results == {"a": {"result": "HEJ DU"}, "b": {"result": None}} and _called() == []


def test_in_an_estimate_up_to_a_node_one_is_called_only_if_both_allow_it() -> None:
    nodes = {"f": _node("free", text=_given("text")), "a": _node("upper", text=_from("f.result"))}
    graph = _graph({**nodes, "g": _node("free", text=_given("text")), **NO_VALUE})

    progress = graph.with_inputs(TEXT, up_to=["a"]).estimate_sync(up_to=["a"])
    assert _called() == [("free", "hej du")] and progress.nodes["a"].finished == 0


def _streamed(run: Run[None], **options: Any) -> list[Any]:
    async def go() -> list[Any]:
        return [event async for event in run.stream(**options)]

    return asyncio.run(go())


def test_a_stream_gives_the_run_a_resume_gives_and_its_checkpoints_read_back() -> None:
    first = _graph(WHOLE).run_sync(TEXT)
    graph = _graph(_with(b=_node("day")))
    ready = graph.with_inputs({"text": "ny"}, previous=first, up_to=["p"])

    events = _streamed(ready, up_to=["p"], checkpoint_every=0)
    checkpoints = [event.run for event in events if isinstance(event, RunCheckpoint)]
    end = events[-1]
    assert isinstance(end, RunEnd) and end.status == "ready"
    assert end.run.to_json() == ready.resume_sync(up_to=["p"]).to_json()
    assert checkpoints and all(
        Run.from_json(saved.to_json(), graph).resume_sync(up_to=["p"]).results == end.run.results
        for saved in checkpoints
    )


def test_a_run_handed_back_goes_on_when_up_to_is_said_again() -> None:
    graph = _graph({"a": A, **NO_VALUE})
    hand_back = Event()
    hand_back.set()

    (*_, last) = _streamed(graph.with_inputs(TEXT, up_to=["a"]), up_to=["a"], hand_back=hand_back)
    assert last.run.status == "running" and _called() == []
    read = Run.from_json(last.run.to_json(), graph)
    assert _refused(read.resume_sync) == [("input_has_no_value", ("nodes", "x", "inputs", "text"))]
    assert read.resume_sync(up_to=["a"]).results["a"] == {"result": "HEJ DU"}


@pytest.mark.parametrize("end", ["cancelled", "declined"])
def test_a_run_that_ended_for_good_is_given_as_it_is(end: str) -> None:
    """It calls nothing, so it needs nothing."""
    graph = _graph({"a": A, "q": WHOLE["q"], **NO_VALUE})
    run = graph.run_sync(TEXT, up_to=["a", "q"])
    assert run.status == "waiting"
    run = run.with_cancel() if end == "cancelled" else run.with_decline(run.waiting[0])
    _called()

    for ended in (run, _saved_and_read(run)):
        for given in (
            ended.resume_sync(),
            ended.resume_sync(up_to=["x"]),
            _streamed(ended)[-1].run,
        ):
            assert given.status == end and given.to_json() == run.to_json()
    assert _called() == []


# -- keep and mend ------------------------------------------------------------------------------------------------

BROKEN: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    "no value": (_with(b=_node("day")), {}),
    "unknown node": (WHOLE, {"registry": lambda: _registry("day")}),
    "unknown version": (_with(b={**WHOLE["b"], "version": 9}), {}),
    "unknown input": (_with(b=_node("day", text=_given("text"), more={"constant": 1})), {}),
    "wrong type, and no loop any more": (_with(p=_node("upper", text=_from("c.result"))), {}),
    "missing source": (_with(p=_node("upper", text=_from("gone.result"))), {}),
    "constant refused": (_with(c=_node("double", number={"constant": "three"})), {}),
    "cycle": (_with(p=_node("upper", text=_from("s.one"))), {}),
    "subgraph broken": (WHOLE, {"registry": lambda: _registry(broken_subgraph=True)}),
    "hook failed": (_with(n=_node("named", names={"constant": "!"}, text=_given("text"))), {}),
    "a question's node": (_with(q=_node("approve")), {}),
    "two ways": (_with(c=_node("double", number=_given("text"))), {}),
    "several": (_with(b=_node("day"), l=_node("lines"), q=_node("approve")), {}),
    "no node's": (WHOLE, {"outputs": lambda: {"o": "gone.result"}}),
}


@pytest.fixture(name="answered")
def _answered() -> Run[None]:
    run = _graph(WHOLE).run_sync(TEXT)
    run = run.with_answers(run.waiting[0], True).resume_sync()
    assert run.status == "complete"
    _called()
    return run


@pytest.mark.parametrize("problem", BROKEN)
@pytest.mark.parametrize("presses", [1, 3])
def test_what_a_node_gave_before_it_broke_is_reused_once_it_is_mended(
    problem: str, presses: int, answered: Run[None]
) -> None:
    """Another node is pressed meanwhile, and the run is saved and read back after each press."""
    nodes, options = BROKEN[problem]
    graph = _graph(nodes, **{name: make() for name, make in options.items()})
    assert graph.problems
    run, sizes = answered, []
    for _ in range(presses):
        run = _saved_and_read(graph.run_sync(TEXT, previous=run, up_to=["k"]))
        sizes.append(len(run.to_json()))

    # what is kept doesn't pile up
    assert len(set(sizes)) == 1
    mended = _graph(WHOLE).run_sync(TEXT, previous=run)
    assert mended.results == answered.results and _called() == []
    assert mended.asked == answered.asked


def test_a_node_changed_while_it_was_broken_is_called_again(answered: Run[None]) -> None:
    run = _graph(_with(c=_node("double", number={"constant": "three"}))).run_sync(
        TEXT, previous=answered, up_to=["a"]
    )

    changed = _graph(_with(c=_node("double", number={"constant": 4}))).run_sync(TEXT, previous=run)
    assert changed.results["c"] == {"result": 8} and _called() == [("double", 4)]
    # another type of node under the same id, whose types refuse what was kept
    other = _graph(_with(c=_node("day", text={"constant": "k"}))).run_sync(TEXT, previous=run)
    assert other.results["c"] == {"result": date(2026, 1, 1)} and _called() == [("day", "k")]


def test_a_node_pressed_meanwhile_with_other_inputs_keeps_nothing_from_the_broken_one(
    answered: Run[None],
) -> None:
    broken = _graph(_with(b=_node("day")))
    run = broken.run_sync({"text": "ny"}, previous=answered, up_to=["a"])
    assert _called() == [("upper", "ny")]

    mended = _graph(WHOLE).run_sync({"text": "ny"}, previous=run, up_to=["b"])
    assert mended.results["b"] == {"result": date(2026, 1, 2)} and _called() == [("day", "ny")]


def test_what_a_node_could_still_reuse_when_it_broke_is_kept_too() -> None:
    """``b`` isn't pressed for the new text, so what it gave for the old one is only what it may reuse."""
    whole = _graph({"a": A, "b": WHOLE["b"]})
    pressed = whole.run_sync(TEXT).again_sync({"text": "ny"}, up_to=["a"])
    _called()

    run = _graph({"a": A, "b": _node("day")}).run_sync(
        {"text": "ny"}, previous=pressed, up_to=["a"]
    )
    mended = whole.run_sync(TEXT, previous=_saved_and_read(run), up_to=["b"])
    assert mended.results["b"] == {"result": date(2026, 1, 6)} and _called() == []


def _kept(run: Run[None]) -> set[str]:
    """Returns the nodes that ``run`` keeps something for until they are mended, as its save says."""
    return set(json.loads(run.to_json())["unfinished"])


@pytest.mark.parametrize("read_back", [False, True])
def test_a_node_that_never_reuses_after_a_deploy_loses_what_was_kept(read_back: bool) -> None:
    """It doesn't get it back when a later deploy lets it reuse again."""
    whole = {"a": A, "b": WHOLE["b"], "s": WHOLE["s"], "p": WHOLE["k"]}
    broken = {**whole, "b": _node("day"), "s": _node("pair", text=_from("p.result"))}
    run = _graph(broken).run_sync(TEXT, previous=_graph(whole).run_sync(TEXT), up_to=["a"])
    assert _kept(run) == {"b", "s/first", "s/second"}

    deployed = _graph(broken, _registry(never_reuse=["day", "upper"]))
    if read_back:
        assert _kept(Run.from_json(run.to_json(), deployed)) == set()
    run = deployed.run_sync(TEXT, previous=run, up_to=["a"])
    assert _kept(run) == set()
    _called()

    assert _graph(whole).run_sync(TEXT, previous=run).status == "complete"
    assert ("day", "hej du") in _called()


@pytest.mark.parametrize("lost", ["the node", "a node of the subgraph"])
def test_a_node_whose_definition_isnt_known_keeps_it_until_it_is_forgotten(lost: str) -> None:
    """Nothing says whether it may reuse now. Once it is mended, its policy does."""
    whole = {"a": _node("free", text=_given("text")), "b": WHOLE["b"], "s": WHOLE["s"]}
    whole["s"] = _node("pair", text=_given("text"), other=_given("text"))
    gone, path, forgotten = {
        "the node": ("day", "b", "b"),
        "a node of the subgraph": ("upper", "s/first", "s"),
    }[lost]
    broken = _graph(whole, _registry(gone))
    run = broken.run_sync(TEXT, previous=_graph(whole).run_sync(TEXT), up_to=["a"])
    assert path in _kept(run)
    assert _kept(run.again_sync(up_to=["a"], forget=[forgotten])) == set()
    _called()

    never = _graph(whole, _registry(never_reuse=[gone]))
    never.run_sync(TEXT, previous=run)
    assert {name for name, _ in _called()} == {gone}


def test_a_node_that_never_reuses_keeps_nothing_and_a_forgotten_one_drops_it() -> None:
    whole = {"a": A, "m": _node("mail", text=_given("text")), "s": WHOLE["b"]}
    broken = {**whole, "m": _node("mail"), "s": _node("day")}
    first = _graph(whole).run_sync(TEXT)
    _called()

    run = _graph(broken).run_sync(TEXT, previous=first, up_to=["a"])
    assert _graph(whole).run_sync(TEXT, previous=run).status == "complete"
    assert _called() == [("mail", "hej du")]
    for again in (
        _graph(broken).run_sync(TEXT, previous=first, forget=["s"], up_to=["a"]),
        run.again_sync(forget=["s"], up_to=["a"]),
    ):
        _graph(whole).run_sync(TEXT, previous=again, up_to=["s"])
        assert _called() == [("day", "hej du")]


def test_forgetting_a_broken_subgraph_node_forgets_every_node_inside_it() -> None:
    whole = {"a": A, "s": _node("pair", text=_given("text"), other={"constant": "o"})}
    first = _graph(whole).run_sync(TEXT)
    broken = _graph(whole, _registry(broken_subgraph=True))
    _called()

    run = broken.run_sync(TEXT, previous=first, up_to=["a"])
    assert _graph(whole).run_sync(TEXT, previous=run).status == "complete" and _called() == []
    _graph(whole).run_sync(TEXT, previous=run.again_sync(forget=["s"], up_to=["a"]))
    assert sorted(_called()) == [("upper", "hej du"), ("upper", "o")]


def test_a_question_that_waits_comes_back_with_its_id_when_its_node_is_mended() -> None:
    first = _graph(WHOLE).run_sync(TEXT)
    (asked,) = first.waiting
    _called()

    run = _saved_and_read(
        _graph(_with(q=_node("approve"))).run_sync(TEXT, previous=first, up_to=["a"])
    )
    assert run.waiting == [] and run.status == "ready"
    assert _refused(lambda: run.with_answers(asked, True)) == [
        ("not_waiting", ("answers", asked.id))
    ]
    mended = _graph(WHOLE).run_sync(TEXT, previous=run)
    assert [waiting.id for waiting in mended.waiting] == [asked.id] and _called() == []
    assert mended.with_answers(asked, True).resume_sync().status == "complete"


def test_a_question_beside_a_broken_node_waits_and_takes_its_answer() -> None:
    graph = _graph(_with(b=_node("day")))
    run = _saved_and_read(graph.run_sync(TEXT, up_to=["q"]))

    assert run.status == "waiting"
    run = run.with_answers(run.waiting[0], False).resume_sync(up_to=["q"])
    assert run.results["q"] == {"result": False} and run.status == "ready"


def test_answers_per_item_are_each_kept_once() -> None:
    whole = {
        "a": A,
        "l": _node("lines", text={"constant": "x x y"}),
        "q": _node("approve", text=_from("l.result")),
    }
    run = _graph(whole).run_sync(TEXT)
    run = run.with_answers(dict(zip([w.id for w in run.waiting[:2]], [True, False], strict=True)))
    run = run.resume_sync()
    _called()

    broken = _graph({**whole, "l": _node("lines")})
    kept = _saved_and_read(broken.run_sync(TEXT, previous=run, up_to=["a"]))
    mended = _graph(whole).run_sync(TEXT, previous=kept)
    assert mended.results["q"] == {"result": [True, False, None]} and _called() == []
    assert mended.waiting == run.waiting


def test_a_failed_call_is_made_again_and_the_others_of_its_node_are_kept() -> None:
    whole = {
        "a": A,
        "l": _node("lines", text={"constant": "x b y"}),
        "f": _node("fetch", text=_from("l.result")),
        "after": _node("upper", text=_from("f.result")),
    }
    first = _graph(whole).run_sync(TEXT)
    assert len(first.failed_calls) == 1
    _called()

    broken = _graph({**whole, "f": _node("fetch", text=_from("l.result"), more={"constant": 1})})
    kept = _saved_and_read(broken.run_sync(TEXT, previous=first, up_to=["a"]))
    mended = _graph(whole).run_sync(TEXT, previous=kept)
    assert mended.results == first.results and _called() == [("fetch", "b")]


def test_a_broken_branch_keeps_the_way_that_was_taken() -> None:
    whole = {
        "a": A,
        "w": _node("way", text=_given("text")),
        "left": _node("upper", text=_from("w.left")),
        "right": _node("upper", text=_from("w.right")),
    }
    first = _graph(whole).run_sync(TEXT)
    assert first.status == "complete"
    _called()

    broken = _graph({**whole, "w": _node("way")})
    run = _saved_and_read(broken.run_sync(TEXT, previous=first, up_to=["a"]))
    assert _graph(whole).run_sync(TEXT, previous=run).results == first.results and _called() == []


def test_a_node_taken_out_and_put_back_is_called_again_as_in_a_whole_graph(
    answered: Run[None],
) -> None:
    broken = _with(b=_node("day"))
    run = _graph(broken).run_sync(TEXT, previous=answered, up_to=["a"])
    without = _graph(_with(b=None, c=_node("double"))).run_sync(TEXT, previous=run, up_to=["a"])

    assert "b" not in without.results
    _graph(WHOLE).run_sync(TEXT, previous=without)
    assert _called() == [("day", "hej du")]


def test_a_node_broken_and_mended_many_times_keeps_what_it_gave_once(answered: Run[None]) -> None:
    whole, broken = (
        _graph(WHOLE),
        _graph(_with(b=_node("day"), l=_node("lines"), q=_node("approve"))),
    )
    run, sizes = answered, []
    for _ in range(4):
        run = Run.from_json(broken.run_sync(TEXT, previous=run, up_to=["a"]).to_json(), broken)
        sizes.append(len(run.to_json()))
        run = whole.run_sync(TEXT, previous=run, up_to=["a"])
    assert len(set(sizes)) == 1 and _called() == []


def test_an_infinite_number_is_kept_and_a_value_with_no_json_form_is_not() -> None:
    whole = {
        "a": A,
        "h": _node("endless", number={"constant": 1}),
        "m": _node("memory", text={"constant": "k"}),
    }
    first = _graph(whole).run_sync(TEXT)
    _called()

    more = {"constant": 1}
    broken = _graph(
        {
            "a": A,
            "h": _node("endless", number={"constant": 1}, more=more),
            "m": _node("memory", text={"constant": "k"}, more=more),
        }
    )
    run = broken.run_sync(TEXT, previous=first, up_to=["a"])
    for kept in (run, _saved_and_read(run)):
        mended = _graph(whole).run_sync(TEXT, previous=kept)
        assert mended.results["h"] == {"result": float("inf")} and _called() == [("memory", "k")]


# -- the saved run ------------------------------------------------------------------------------------------------


def test_only_the_run_of_an_unfinished_graph_says_so_in_its_save() -> None:
    whole = {"a": A, "b": WHOLE["b"]}
    first = _graph(whole).run_sync(TEXT)
    assert "unfinished" not in json.loads(first.to_json())
    assert "unfinished" not in json.loads(_graph(whole).run_sync(TEXT, up_to=["a"]).to_json())

    empty = _graph({"a": A, **NO_VALUE}).run_sync(TEXT, up_to=["a"])
    assert json.loads(empty.to_json())["unfinished"] == {}
    kept = _graph({"a": A, "b": _node("day")}).run_sync(TEXT, previous=first, up_to=["a"])
    saved = json.loads(kept.to_json())
    assert saved["format"] == 1 and list(saved["unfinished"]) == ["b"]
    assert saved["unfinished"]["b"] | {"fingerprints": []} == {
        "states": ["done"],
        "outputs": {"result": ["2026-01-06"]},
        "fingerprints": [],
        "item_indexes": [[]],
    }


def test_a_run_of_a_whole_graph_that_a_deploy_broke_is_refused_with_its_problems() -> None:
    nodes = {"a": A, "b": WHOLE["b"]}
    whole, broken = _graph(nodes), _graph(nodes, _registry("day"))
    assert whole.fingerprint == broken.fingerprint

    unknown = [("unknown_node", ("nodes", "b"))]
    for run in (whole.run_sync(TEXT), whole.run_sync(TEXT, up_to=["a"]), whole.with_inputs(TEXT)):
        assert _refused(lambda run=run: Run.from_json(run.to_json(), broken)) == unknown
    for text in ("", "[]", "{}", '{"unfinished": null}', '{"unfinished": {}}'):
        assert _refused(lambda text=text: Run.from_json(text, broken)) == unknown


def test_an_unfinished_run_is_read_after_a_deploy_that_mends_and_not_after_one_that_breaks_more() -> (
    None
):
    nodes = {"a": A, "b": WHOLE["b"], "c": WHOLE["c"]}
    first = _graph(nodes).run_sync(TEXT)
    broken = _graph(nodes, _registry("day"))
    saved = broken.run_sync(TEXT, previous=first, up_to=["a"]).to_json()
    _called()

    mended = Run.from_json(saved, _graph(nodes)).resume_sync()
    assert mended.status == "complete" and mended.results == first.results and _called() == []
    more = _graph(nodes, _registry("day", "double"))
    assert _refused(lambda: Run.from_json(saved, more)) == [
        ("unknown_node", ("nodes", "b")),
        ("unknown_node", ("nodes", "c")),
    ]


def test_an_unfinished_run_of_another_graph_or_format_is_refused_as_that() -> None:
    graph = _graph({"a": A, **NO_VALUE})
    saved = graph.run_sync(TEXT, up_to=["a"]).to_json()

    other = _graph({"a": A, "x": _node("day")})
    assert _refused(lambda: Run.from_json(saved, other)) == [
        ("saved_run_of_another_graph", ("saved_run",))
    ]
    assert _refused(lambda: Run.from_json(saved.replace('"format":1', '"format":2'), graph)) == [
        ("saved_run_of_another_format", ("saved_run",))
    ]


def test_a_saved_run_that_lacks_an_input_and_isnt_unfinished_is_refused_at_the_input() -> None:
    graph = _two_inputs()
    saved = json.loads(graph.run_sync({**TEXT, "n": 3}).to_json())
    del saved["inputs"]["n"]

    with pytest.raises(InvalidCallError) as refused:
        Run.from_json(json.dumps(saved), graph)
    assert refused.value.problems[0].ctx["where"] == "inputs.n"


# -- against the graph a host cuts out itself ---------------------------------------------------------------------


def _random_graphs(seed: int, count: int) -> Iterator[tuple[dict[str, Any], dict[str, Any], str]]:
    """Yields graphs of up to eight nodes: the whole one, the same with one node broken, and a node to press."""
    random = Random(seed)
    while count:
        nodes: dict[str, Any] = {}
        depth: dict[str, int] = {}
        for id in [f"n{number}" for number in range(random.randint(3, 8))]:
            above = random.choice([None, *nodes])
            entry = _given("text") if above is None else _from(f"{above}.result")
            kind = random.choice(["upper", "upper", "fetch", "lines", "approve"])
            if kind == "approve" or (kind == "lines" and above is not None and depth[above]):
                kind = "upper"
            nodes[id] = _node(kind, text=entry)
            depth[id] = (0 if above is None else depth[above]) + (kind == "lines")
        hurt = random.choice(list(nodes))
        broken = {
            **nodes,
            hurt: random.choice(
                [
                    _node(nodes[hurt]["node"]),
                    _node("gone", **nodes[hurt]["inputs"]),
                    {**nodes[hurt], "version": 9},
                ]
            ),
        }
        stopped = {hurt}
        for id in nodes:
            if set(_sources(nodes[id])) & stopped:
                stopped.add(id)
        if left := [id for id in nodes if id not in stopped]:
            count -= 1
            yield nodes, broken, random.choice(left)


def _sources(node: dict[str, Any]) -> list[str]:
    return [source["node"] for source in node["inputs"]["text"].get("sources", ())]


def test_a_press_gives_and_calls_what_the_graph_cut_down_to_the_node_does() -> None:
    for nodes, broken, pressed in _random_graphs(seed=47, count=150):
        first = _graph(nodes).run_sync({"text": "a b c"})
        needed = [pressed]
        for id in needed:
            needed += _sources(nodes[id])
        for text in ("a b c", "a z"):
            _called()
            run = _graph(broken).run_sync({"text": text}, previous=first, up_to=[pressed])
            made = _called()
            cut = _graph({id: nodes[id] for id in needed}).run_sync({"text": text}, previous=first)
            assert sorted(made) == sorted(_called()), nodes
            assert all(run.results[id] == cut.results[id] for id in needed), nodes
            mended = _graph(nodes).run_sync({"text": "a b c"}, previous=_saved_and_read(run))
            assert mended.results == first.results, nodes
