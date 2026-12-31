"""The type of a graph input: the narrowest of the inputs it feeds, which fills in type variables as an output's does.

One amount goes to an input of ``int`` and to one of ``T``. The graph input is an ``int``, and so is ``T``.
"""

from typing import Any

import pytest
from conductor import Graph, Series, make_graph, node, subgraph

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
