"""The type of a graph input: the narrowest of the inputs it feeds, which fills in type variables as an output's does.

One amount goes to an input of ``int`` and to one of ``T``. The graph input is an ``int``, and so is ``T``.
"""

from collections.abc import Sequence
from datetime import date, datetime
from typing import Annotated, Any, Literal, TypedDict

import pytest
from conductor import (
    Choice,
    Graph,
    InvalidCallError,
    Param,
    Series,
    Table,
    make_graph,
    node,
    subgraph,
)
from pydantic import ConfigDict, with_config

from tests.test_core.nodes import registry_of


@node("whole", title="Whole", description="For a test.")
def whole(value: int) -> int:
    return value


@node("letters", title="Letters", description="For a test.")
def letters() -> str:
    return "a"


@node("same", title="Same", description="For a test.")
def same[T](value: T) -> T:
    return value


@node("pair", title="Pair", description="For a test.")
def pair[T](value: T, other: T) -> T:
    return value


def _sharing(*nodes: Any, others: dict[str, Any] | None = None) -> Graph:
    """Compiles a graph whose graph input ``x`` is the ``value`` of each of ``nodes``, whose ids are ``n0`` and on."""
    records: dict[str, Any] = {
        f"n{i}": {
            "node": one.id,
            "inputs": {"value": {"graph_input": "x"}, **(others or {}).get(one.id, {})},
        }
        for i, one in enumerate(nodes)
    }
    outputs = {
        one.id: {"node": f"n{i}", "output": "result"}
        for i, one in enumerate(nodes)
        if "result" in one.outputs
    }
    return Graph.compile(
        {
            "inputs": {"x": {}},
            "nodes": {**records, "letters": {"node": "letters"}},
            "outputs": outputs,
        },
        registry_of(letters, *nodes),
    )


def _types(graph: Graph) -> tuple[str, dict[str, str]]:
    assert graph.problems == []
    return graph.inputs["x"].type, {name: port.type for name, port in graph.outputs.items()}


@pytest.mark.parametrize("nodes", [(whole, same), (same, whole)])
def test_a_graph_input_binds_a_type_variable_to_the_type_another_input_says(nodes: Any) -> None:
    graph = _sharing(*nodes)

    assert _types(graph) == ("int", {"whole": "int", "same": "int"})
    assert graph.run({"x": 5}).outputs == {"whole": 5, "same": 5}


@pytest.mark.parametrize("nodes", [(pair, same), (same, pair)])
def test_a_graph_input_only_type_variables_take_binds_none_and_has_the_type_the_edges_give(
    nodes: Any,
) -> None:
    graph = _sharing(
        *nodes, others={"pair": {"other": {"sources": [{"node": "letters", "output": "result"}]}}}
    )

    assert _types(graph) == ("str", {"pair": "str", "same": "Any"})


def test_a_graph_input_and_an_edge_that_bind_one_variable_make_a_union() -> None:
    graph = _sharing(
        whole,
        pair,
        others={"pair": {"other": {"sources": [{"node": "letters", "output": "result"}]}}},
    )

    assert _types(graph) == ("int", {"whole": "int", "pair": "str | int"})


def test_a_series_given_as_a_graph_input_binds_a_variable_only_at_a_series() -> None:
    """A type variable stands for one value, and an input of ``T`` gets the whole list."""

    @node("total", title="Total", description="For a test.")
    def total(value: Series[int]) -> int:
        return sum(value)

    @node("first", title="First", description="For a test.")
    def first[T](value: Series[T]) -> T:
        return value[0]

    @node("fan", title="Fan", description="For a test.")
    def fan[T](value: T) -> Series[T]:
        return [value]

    graph = _sharing(total, first, fan)

    assert _types(graph) == ("int", {"total": "int", "first": "int", "fan": "Any"})
    assert graph.run({"x": [1, 2]}).outputs == {"total": 3, "first": 1, "fan": [[1, 2]]}


def test_a_hook_gets_the_type_of_a_graph_input_and_is_called_once() -> None:
    calls: list[str] = []

    def columns(names: list[str]) -> dict[str, Any]:
        calls.append("inputs")
        return {name: Any for name in names}

    def outputs(value: type, **added: type) -> dict[str, Any]:
        calls.append("outputs")
        return {"result": value, **added}

    @node(
        "hooked",
        title="Hooked",
        description="For a test.",
        compute_added_inputs=columns,
        compute_outputs=outputs,
    )
    def hooked[T](value: T, names: list[str], **more: Any) -> dict[str, Any]:
        return {"result": value, **more}

    graph = _sharing(
        whole,
        hooked,
        others={"hooked": {"names": {"constant": ["more"]}, "more": {"graph_input": "x"}}},
    )

    assert calls == ["inputs", "outputs"]
    assert [port.type for port in graph.describe().nodes["n1"].outputs] == ["int", "int"]


def test_a_subgraph_node_and_a_node_switched_off_say_the_type_of_a_graph_input_as_any_node_does() -> (
    None
):
    inner = subgraph("inner", title="Inner", description="For a test.")(make_graph(whole))
    record: dict[str, Any] = {
        "inputs": {"x": {}},
        "nodes": {
            "a": {"node": "same", "inputs": {"value": {"graph_input": "x"}}},
            "b": {"node": "inner", "inputs": {"value": {"graph_input": "x"}}},
        },
        "outputs": {"o": {"node": "a", "output": "result"}},
    }
    off = {**record, "nodes": {**record["nodes"], "b": {**record["nodes"]["b"], "off": True}}}

    for one in (record, off):
        graph = Graph.compile(one, registry_of(whole, same, inner))
        assert _types(graph) == ("int", {"o": "int"})


def test_a_none_a_caller_gives_reaches_an_input_of_a_type_variable_that_the_graph_input_binds() -> (
    None
):
    @node("maybe", title="Maybe", description="For a test.")
    def maybe(value: int | None) -> int:
        return 0 if value is None else value

    graph = _sharing(maybe, same)
    record = graph.record.model_dump(mode="json")
    record["inputs"]["x"]["default"] = None

    assert graph.run({"x": None}).outputs == {"maybe": 0, "same": None}
    assert Graph.compile(record, registry_of(letters, maybe, same)).run().status == "complete"


def test_a_limit_is_the_same_beside_none() -> None:
    limited = Annotated[int, Param(ge=0)]

    @node("limited", title="Limited", description="For a test.")
    def one(value: limited) -> int:
        return value

    @node("either", title="Either", description="For a test.")
    def either(value: limited | None) -> int:
        return value or 0

    assert _types(_sharing(either, one))[0] == "int"
    with pytest.raises(InvalidCallError):
        _sharing(either, one).run({"x": -1})


def test_a_choice_keeps_the_registrys_title_beside_an_input_with_no_choices() -> None:
    @node("join", title="Join", description="For a test.")
    def join(value: Annotated[str, Param(choices=[Choice(id=", ", title="Comma")])]) -> str:
        return value

    @node("plain", title="Plain", description="For a test.")
    def plain(value: str) -> str:
        return value

    titled = registry_of(join, plain).with_titles(
        nodes={"join": {"inputs": {"value": {"choices": {", ": "Komma"}}}}}
    )
    given = {"inputs": {"value": {"graph_input": "x"}}}
    graph = Graph.compile(
        {
            "inputs": {"x": {}},
            "nodes": {"a": {"node": "plain", **given}, "b": {"node": "join", **given}},
        },
        titled,
    )

    assert [choice.title for choice in graph.inputs["x"].choices or ()] == ["Komma"]


type _Json = dict[str, _Json] | list[_Json] | int
type _JsonAgain = dict[str, _JsonAgain] | list[_JsonAgain] | int


class _Tree(TypedDict):
    name: str
    kids: "list[_Tree]"


class _TreeAgain(TypedDict):
    name: str
    kids: "list[_TreeAgain]"


class _Forest(TypedDict):
    name: int
    kids: "list[_Forest]"


def _taking(node_id: str, hint: Any) -> Any:
    def taken(value: Any) -> Any:
        return value

    taken.__annotations__ = {"value": hint, "return": hint}
    return node(node_id, title=node_id, description="For a test.")(taken)


@pytest.mark.parametrize(
    ("one", "other", "fits"),
    [(_Json, _JsonAgain, True), (_Tree, _TreeAgain, True), (_Tree, _Forest, False)],
)
def test_two_types_that_hold_themselves_fit_when_all_that_is_in_them_does(
    one: Any, other: Any, fits: bool
) -> None:
    first, second = _taking("first", one), _taking("second", other)
    shared = _sharing(first, second)
    wired = Graph.compile(make_graph(first, second), registry_of(first, second))

    assert [problem.type for problem in shared.problems] == (
        [] if fits else ["graph_input_used_two_ways"]
    )
    assert [problem.type for problem in wired.problems] == ([] if fits else ["type_mismatch"])


@with_config(ConfigDict(extra="allow"))
class _Open(TypedDict):
    a: int


class _Closed(TypedDict):
    a: int


@pytest.mark.parametrize(
    ("given", "taken", "value", "outcome"),
    [
        (datetime, date, datetime(2020, 1, 1, 3), "invalid_edge_value"),
        (datetime, date, datetime(2020, 1, 1), date(2020, 1, 1)),
        (tuple[int, str], Sequence[int], (1, "a"), "invalid_edge_value"),
        (_Open, dict[str, int], {"a": 1, "b": "x"}, "invalid_edge_value"),
        (_Open, _Closed, {"a": 1, "b": "x"}, {"a": 1}),
    ],
)
def test_a_value_that_an_input_would_change_or_refuse_is_checked_on_an_edge_and_never_shared(
    given: Any, taken: Any, value: Any, outcome: Any
) -> None:
    def gives() -> Any:
        return value

    gives.__annotations__ = {"return": given}
    source = node("gives", title="Gives", description="For a test.")(gives)
    narrow, wide = _taking("narrow", given), _taking("wide", taken)
    run = Graph.compile(make_graph(source, wide), registry_of(source, wide)).run()

    assert (run.cause.type if run.cause else run.outputs["result"]) == outcome
    assert [p.type for p in _sharing(narrow, wide).problems] == ["graph_input_used_two_ways"]


# -- a subgraph's nodes act as they would drawn in the outer graph -----------------------


def _seen(node_id: str, hint: Any) -> Any:
    """A node that returns what it gets, as text."""

    def seen(value: Any) -> str:
        return repr(value)

    seen.__annotations__ = {"value": hint, "return": str}
    return node(node_id, title=node_id, description="For a test.")(seen)


@pytest.mark.parametrize(
    ("returned", "value", "one", "other"),
    [
        (int | None, None, int | None, int),
        (Series[int | None], [1, None], int | None, int),
        (Series[int | None], [1, None], Series[int | None], Series[int]),
        (Series[int | None], [None], Series[int | None], Series[int]),
        (int, -1, int, Annotated[int, Param(ge=0)]),
        (str, "c", str, Literal["a", "b"]),
        (Series[int], [1, 2], list[int] | int, int),
        (Table[_Closed], [{"a": 1}], Table, Table[_Closed]),
    ],
)
def test_nodes_inside_a_subgraph_get_what_they_would_drawn_in_the_outer_graph(
    returned: Any, value: Any, one: Any, other: Any
) -> None:
    """Two inputs share a graph input of the subgraph, which has the narrower of their types.

    Each goes by its own type all the same: whether it takes a ``None``, keeps one in a list, or refuses a value. The
    graph's description of what may be missing says the same.
    """

    def gives() -> Any:
        return value

    gives.__annotations__ = {"return": returned}
    source = node("gives", title="Gives", description="For a test.")(gives)
    a, b = _seen("a", one), _seen("b", other)
    registry = registry_of(source, a, b)
    ends = {"a": "a.result", "b": "b.result"}
    wide = make_graph(a, b, edges=[], inputs={"x": ["a.value", "b.value"]}, outputs=ends)
    inner = subgraph("inner", title="Inner", description="For a test.")(wide)
    outer = subgraph("outer", title="Outer", description="For a test.")(
        make_graph(inner, inputs={"x": "inner.x"}, outputs={"a": "inner.a", "b": "inner.b"})
    )
    registry.add(inner, outer)
    flat = Graph.compile(
        make_graph(
            source,
            a,
            b,
            edges=[("gives.result", "a.value"), ("gives.result", "b.value")],
            outputs=ends,
        ),
        registry,
    )
    expected = flat.run()

    for used in (inner, outer):
        graph = Graph.compile(
            make_graph(
                source,
                used,
                edges=[("gives.result", f"{used.id}.x")],
                outputs={"a": f"{used.id}.a", "b": f"{used.id}.b"},
            ),
            registry,
        )
        assert graph.problems == []
        run = graph.run()
        path = "inner" if used is inner else "outer/inner"
        assert {name: run.results.get(f"{path}/{name}") for name in "ab"} == {
            name: expected.results.get(name) for name in "ab"
        }
        assert (run.status, run.cause and run.cause.type) == (
            expected.status,
            expected.cause and expected.cause.type,
        )
        assert [
            (graph.outputs[name].required, graph.outputs[name].json_schema) for name in "ab"
        ] == [(flat.outputs[name].required, flat.outputs[name].json_schema) for name in "ab"]


def test_an_any_beside_a_series_inside_a_subgraph_gets_the_whole_list() -> None:
    @node("gives", title="Gives", description="For a test.")
    def gives() -> Series[int | None]:
        return [1, None]

    every, some = _seen("every", Any), _seen("some", Series[int])
    inner = subgraph("inner", title="Inner", description="For a test.")(
        make_graph(
            every,
            some,
            edges=[],
            inputs={"x": ["every.value", "some.value"]},
            outputs={"every": "every.result", "some": "some.result"},
        )
    )
    graph = Graph.compile(
        make_graph(
            gives,
            inner,
            edges=[("gives.result", "inner.x")],
            outputs={"every": "inner.every", "some": "inner.some"},
        ),
        registry_of(gives, every, some, inner),
    )

    assert graph.run().outputs == {"every": "[1, None]", "some": "[1]"}
