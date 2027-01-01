"""Tests which loop each node of a compiled graph runs in.

Compiling works the loops out from the declared types alone. Take ``documents -> upper -> count``, where
``documents`` returns ``Series[str]``, ``upper`` takes one ``str`` and ``count`` takes a ``Series``. Then ``upper``
is called once per document, and ``count`` is called once, with every result.

The rules are short:

- An output of type ``Series[str]`` wired into an input that takes one ``str`` starts a loop. That node, and every
  node after it, is called once per item.
- An input of type ``Series`` or ``Table`` collects the loop. Its node is called once, with every item.
- A node inside a loop may also read an output from outside it. That value is the same for every item.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypedDict

import pytest
from conductor import (
    SKIPPED,
    Graph,
    GraphRecord,
    InvalidCallError,
    NodeRegistry,
    Series,
    Source,
    SubgraphSource,
    Table,
    host_type,
    make_graph,
    node,
    subgraph,
)


class Contact(TypedDict):
    name: str
    email: str | None


class Named(TypedDict):
    name: str


class Aged(TypedDict):
    name: str
    age: int


def _node(node_id: str):
    return node(node_id, title=node_id.capitalize(), description=f"The {node_id} node.")


@_node("contacts")
def contacts(path: str) -> Table[Contact]: ...


@_node("rows")
def rows(table: Table[Contact]) -> Series[Contact]: ...


@_node("send")
def send(email: str) -> bool: ...


@_node("collect")
def collect(records: Table[Named], sent: Series[bool | None]) -> Table: ...


@_node("names")
def names(table: Table[Named]) -> int: ...


@_node("ages")
def ages(table: Table[Aged]) -> int: ...


@_node("documents")
def documents(folder: str) -> Series[str]: ...


@_node("lines")
def lines(document: str) -> Series[str]: ...


@_node("count")
def count(items: Series[str]) -> int: ...


@_node("total")
def total(counts: Series[int]) -> int: ...


@_node("pair")
def pair(a: str, b: str) -> str: ...


@_node("pair-or-alone")
def pair_or_alone(a: str, b: str | None) -> str: ...


@_node("upper")
def upper(text: str) -> str: ...


@_node("both")
def both(first: Series[str], second: Series[str]) -> int: ...


@dataclass(frozen=True)
class Way:
    yes: str = SKIPPED
    no: str = SKIPPED


@_node("decide")
def decide(text: str) -> Way: ...


@dataclass(frozen=True)
class Size:
    small: str = SKIPPED
    large: str = SKIPPED


@_node("measure")
def measure(text: str) -> Size: ...


@_node("anything")
def anything(value: Any) -> Any: ...


@_node("height")
def height(table: Table) -> int: ...


@_node("sheets")
def sheets(folder: str) -> Series[Table[Contact]]: ...


@_node("sheet")
def sheet(text: str) -> Table[Contact]: ...


@_node("stacked")
def stacked(tables: Series[Table[Contact]]) -> Table[Contact]: ...


@_node("mappings")
def mappings(folder: str) -> Series[dict[str, int]]: ...


@_node("unknowns")
def unknowns(folder: str) -> Series[Any]: ...


@host_type("person", title="Person")
@dataclass(frozen=True)
class Person:
    name: str


@_node("people")
def people(folder: str) -> Series[Person]: ...


REGISTRY = NodeRegistry()
for _definition in (
    contacts,
    rows,
    send,
    collect,
    names,
    ages,
    documents,
    lines,
    count,
    total,
    pair,
    pair_or_alone,
    upper,
    both,
    decide,
    measure,
    anything,
    height,
    sheets,
    sheet,
    stacked,
    mappings,
    unknowns,
    people,
):
    REGISTRY.add(_definition)


def record_of(
    nodes: Mapping[str, str],
    edges: Sequence[tuple[str, str]],
    registry: NodeRegistry = REGISTRY,
    **given: Any,
) -> GraphRecord:
    """Returns a graph record made with ``make_graph``.

    Args:
        nodes: The definition id in ``registry``, by node id.
        edges: Pairs like ``("d.result", "u.text")``. The source may name one field of a record, as in
            ``("d.result.name", "u.text")``.
        registry: Where the definitions are found.
        given: Passed on to ``make_graph``: ``constants``, ``inputs`` and ``outputs``.
    """
    return make_graph(
        *((node_id, registry[name]) for node_id, name in nodes.items()), edges=list(edges), **given
    )


def compile_graph(
    nodes: Mapping[str, str],
    edges: Sequence[tuple[str, str]],
    registry: NodeRegistry = REGISTRY,
    **given: Any,
):
    """Returns the graph ``record_of`` makes, compiled."""
    return Graph.compile(record_of(nodes, edges, registry, **given), registry)


def input_sources(graph, node_id: str) -> dict[str, tuple[str, str | None]]:
    """Returns where each input of ``node_id`` gets its value, as ``graph.describe()`` says.

    For example, ``{"text": ("item", Source("d", "result"))}`` means ``text`` gets one item of ``d.result`` per call.
    ``("collected", Source("d", "result"))`` means it gets the whole loop at once.
    """
    return {
        i.port.name: (i.source.mode, i.source.series)
        for i in graph.describe().nodes[node_id].inputs.values()
    }


def problems(graph) -> list[tuple[str, tuple]]:
    return [(p.type, p.loc) for p in graph.problems]


# -- starting a loop, reading into one, and collecting one --------------------------------------------------


def test_a_series_wired_to_an_input_of_one_value_starts_a_loop_that_its_downstream_nodes_are_inside():
    graph = compile_graph(
        {"d": "documents", "u": "upper", "v": "upper"},
        [("d.result", "u.text"), ("u.result", "v.text")],
    )
    assert graph.is_runnable
    assert {n: d.per_item_of for n, d in graph.describe().nodes.items()} == {
        "d": None,
        "u": Source("d", "result"),
        "v": Source("d", "result"),
    }
    assert input_sources(graph, "u") == {"text": ("item", Source("d", "result"))}


def test_nested_loops_are_collected_one_level_at_a_time():
    graph = compile_graph(
        {"d": "documents", "l": "lines", "u": "upper", "c": "count", "t": "total"},
        [
            ("d.result", "l.document"),
            ("l.result", "u.text"),
            ("u.result", "c.items"),
            ("c.result", "t.counts"),
        ],
    )
    assert graph.is_runnable
    assert {n: d.per_item_of for n, d in graph.describe().nodes.items()} == {
        "d": None,
        "l": Source("d", "result"),
        "u": Source("l", "result"),
        "c": Source("d", "result"),
        "t": None,
    }
    assert input_sources(graph, "c") == {
        "items": ("collected", Source("l", "result"))
    } and input_sources(graph, "t") == {"counts": ("collected", Source("d", "result"))}


def test_a_series_wired_to_a_series_input_is_collected_like_the_outputs_of_its_own_loop():
    graph = compile_graph(
        {"d": "documents", "u": "upper", "b": "both"},
        [("d.result", "u.text"), ("d.result", "b.first"), ("u.result", "b.second")],
    )
    assert graph.is_runnable and graph.describe().nodes["b"].per_item_of is None
    assert input_sources(graph, "b") == {
        "first": ("collected", Source("d", "result")),
        "second": ("collected", Source("d", "result")),
    }


def test_an_input_wired_to_the_outer_series_of_a_nested_loop_gets_its_item_as_an_outer_value():
    graph = compile_graph(
        {"d": "documents", "l": "lines", "c": "count", "p": "pair", "u": "upper"},
        [
            ("d.result", "l.document"),
            ("l.result", "c.items"),
            ("l.result", "p.a"),
            ("d.result", "p.b"),
        ],
        outputs={"count": "c.result", "pair": "p.result", "upper": "u.result"},
    )
    assert graph.is_runnable
    assert input_sources(graph, "p") == {
        "a": ("item", Source("l", "result")),
        "b": ("outer_value", Source("d", "result")),
    }


# -- what is refused -------------------------------------------------------------------------------


def test_two_nodes_wired_to_one_series_are_inside_the_same_loop():
    graph = compile_graph(
        {"d": "documents", "u": "upper", "v": "upper", "p": "pair"},
        [("d.result", "u.text"), ("d.result", "v.text"), ("u.result", "p.a"), ("v.result", "p.b")],
    )
    assert graph.is_runnable and graph.describe().nodes["p"].per_item_of == Source("d", "result")


def test_a_series_input_wired_to_a_source_that_runs_once_is_refused_and_described_as_missing():
    graph = compile_graph({"u": "upper", "c": "count"}, [("u.result", "c.items")])
    assert [(p.type, p.loc) for p in graph.problems] == [
        ("type_mismatch_series_given_one_value", ("nodes", "c", "inputs", "items"))
    ]
    assert graph.describe().nodes["c"].per_item_of is None
    assert input_sources(graph, "c") == {"items": ("missing", None)}


def test_problems_of_every_kind_come_cycles_first_then_per_node_edges_one_value_and_nesting_in_that_order():
    @_node("tri")
    def tri(a: str, b: str, s: Series[str], t: Series[str]) -> str: ...

    registry = NodeRegistry()
    registry.add(*REGISTRY.values(), tri)
    graph = compile_graph(
        {
            **{"d1": "documents", "d2": "documents", "t0": "upper", "u1": "upper", "u2": "upper"},
            **{"x": "tri", "c1": "upper", "c2": "upper", "k": "count"},
        },
        [
            ("d1.result", "x.a"),
            ("d2.result", "x.b"),
            ("t0.result", "x.s"),
            ("u1.result", "x.t"),
            ("u2.result", "x.t"),
            ("c1.result", "c2.text"),
            ("c2.result", "c1.text"),
            ("c1.result", "k.items"),
        ],
        registry,
        constants={
            "d1.folder": "a",
            "d2.folder": "b",
            "t0.text": "t",
            "u1.text": "u",
            "u2.text": "v",
        },
        outputs={"x": "x.result", "k": "k.result"},
    )
    assert problems(graph) == [
        ("cycle", ("nodes", "c1")),
        ("cycle", ("nodes", "c2")),
        ("several_edges_into_one_input", ("nodes", "x", "inputs", "t")),
        ("type_mismatch_series_given_one_value", ("nodes", "x", "inputs", "s")),
        ("series_not_nested", ("nodes", "x")),
        ("type_mismatch_series_given_one_value", ("nodes", "k", "inputs", "items")),
    ]


def test_a_series_of_the_wrong_item_type_is_a_type_mismatch_between_the_two_series_types():
    graph = compile_graph({"d": "documents", "t": "total"}, [("d.result", "t.counts")])
    assert (
        graph.problems[0].type,
        graph.problems[0].ctx["got"],
        graph.problems[0].ctx["expected"],
    ) == ("type_mismatch", "Series[str]", "Series[int]")


# -- a table is one value --------------------------------------------------------------------------


def test_a_table_is_passed_whole_and_starts_no_loop():
    graph = compile_graph({"c": "contacts", "n": "names"}, [("c.result", "n.table")])
    assert (
        graph.is_runnable
        and graph.describe().nodes["n"].per_item_of is None
        and input_sources(graph, "n") == {"table": ("one_value", None)}
    )


def test_a_table_fits_a_table_input_by_its_columns_and_the_mismatch_names_both():
    graph = compile_graph({"c": "contacts", "a": "ages"}, [("c.result", "a.table")])
    assert problems(graph) == [("type_mismatch_missing_column", ("nodes", "a", "inputs", "table"))]
    assert graph.problems[0].ctx["got"] == "Table[name: str, email: str | None]"
    assert graph.problems[0].ctx["expected"] == "Table[name: str, age: int]"


def test_a_table_on_an_input_of_one_text_is_a_type_mismatch():
    graph = compile_graph({"c": "contacts", "u": "upper"}, [("c.result", "u.text")])
    assert problems(graph) == [
        ("type_mismatch_whole_table_or_list", ("nodes", "u", "inputs", "text"))
    ]


def test_an_input_of_any_type_takes_a_table_as_the_one_value_it_is():
    graph = compile_graph({"c": "contacts", "a": "anything"}, [("c.result", "a.value")])
    assert graph.is_runnable and graph.describe().nodes["a"].per_item_of is None


def test_a_table_input_collects_records_in_step_with_a_series_input_from_the_same_loop():
    graph = compile_graph(
        {"c": "contacts", "r": "rows", "s": "send", "k": "collect"},
        [
            ("c.result", "r.table"),
            ("r.result.email", "s.email"),
            ("r.result", "k.records"),
            ("s.result", "k.sent"),
        ],
    )
    assert graph.is_runnable
    assert (
        graph.describe().nodes["s"].per_item_of == Source("r", "result")
        and graph.describe().nodes["k"].per_item_of is None
    )
    assert input_sources(graph, "k") == {
        "records": ("collected", Source("r", "result")),
        "sent": ("collected", Source("r", "result")),
    }


@pytest.mark.parametrize(
    "source",
    ["rows", "mappings", "unknowns"],
    ids=["records of declared columns", "mappings", "items of any type"],
)
def test_a_table_input_of_any_columns_collects_a_series_whose_items_can_be_records(source: str):
    graph = compile_graph(
        {"c": "contacts", "s": source, "h": "height"},
        [*([("c.result", "s.table")] if source == "rows" else []), ("s.result", "h.table")],
        outputs={"height": "h.result"},
    )
    assert (
        graph.is_runnable
        and graph.describe().nodes["h"].per_item_of is None
        and input_sources(graph, "h") == {"table": ("collected", Source("s", "result"))}
    )


@pytest.mark.parametrize(
    ("nodes", "edges", "got"),
    [
        ({"s": "upper"}, [("s.result", "h.table")], "str"),
        ({"s": "documents"}, [("s.result", "h.table")], "Series[str]"),
        (
            {"d": "documents", "s": "upper"},
            [("d.result", "s.text"), ("s.result", "h.table")],
            "str",
        ),
        ({"s": "people"}, [("s.result", "h.table")], "Series[person]"),
    ],
    ids=[
        "one text",
        "a series of texts",
        "a text returned per item",
        "a series of a dataclass, which no table input collects",
    ],
)
def test_a_table_input_of_any_columns_refuses_values_that_are_not_records(
    nodes: dict, edges: list, got: str
):
    graph = compile_graph({**nodes, "h": "height"}, edges)
    assert problems(graph) == [("type_mismatch", ("nodes", "h", "inputs", "table"))]
    assert (graph.problems[0].ctx["got"], graph.problems[0].ctx["expected"]) == (got, "Table")


def test_a_table_input_wired_to_a_series_of_tables_starts_a_loop_over_the_tables():
    graph = compile_graph(
        {"s": "sheets", "h": "height", "n": "names"},
        [("s.result", "h.table"), ("s.result", "n.table")],
        outputs={"height": "h.result", "names": "n.result"},
    )
    assert graph.is_runnable
    assert {
        n: (graph.describe().nodes[n].per_item_of, input_sources(graph, n)["table"])
        for n in ("h", "n")
    } == {
        "h": (Source("s", "result"), ("item", Source("s", "result"))),
        "n": (Source("s", "result"), ("item", Source("s", "result"))),
    }


def test_a_table_returned_per_item_is_read_per_item_and_a_series_of_tables_input_collects_them():
    graph = compile_graph(
        {"d": "documents", "t": "sheet", "h": "height", "k": "stacked"},
        [("d.result", "t.text"), ("t.result", "h.table"), ("t.result", "k.tables")],
        outputs={"height": "h.result", "stacked": "k.result"},
    )
    assert graph.is_runnable
    assert (graph.describe().nodes["h"].per_item_of, graph.describe().nodes["k"].per_item_of) == (
        Source("d", "result"),
        None,
    )
    assert input_sources(graph, "k") == {"tables": ("collected", Source("d", "result"))}
    whole = compile_graph({"s": "sheets", "k": "stacked"}, [("s.result", "k.tables")])
    assert whole.is_runnable and input_sources(whole, "k") == {
        "tables": ("collected", Source("s", "result"))
    }


def test_an_output_of_any_type_wired_to_a_table_input_is_one_value_or_collected_from_its_loop():
    once = compile_graph({"a": "anything", "h": "height"}, [("a.result", "h.table")])
    assert once.is_runnable and input_sources(once, "h") == {"table": ("one_value", None)}
    per_item = compile_graph(
        {"d": "documents", "a": "anything", "h": "height"},
        [("d.result", "a.value"), ("a.result", "h.table")],
    )
    assert (
        per_item.is_runnable
        and per_item.describe().nodes["h"].per_item_of is None
        and input_sources(per_item, "h") == {"table": ("collected", Source("d", "result"))}
    )
    items = compile_graph({"u": "unknowns", "h": "height"}, [("u.result", "h.table")])
    assert items.is_runnable and input_sources(items, "h") == {
        "table": ("collected", Source("u", "result"))
    }


def test_an_edge_may_name_one_field_of_a_record_and_the_description_lists_the_fields_there_are():
    graph = compile_graph(
        {"c": "contacts", "r": "rows", "s": "send"},
        [("c.result", "r.table"), ("r.result.phone", "s.email")],
    )
    assert problems(graph) == [("unknown_output_field", ("nodes", "s", "inputs", "email"))]
    assert graph.problems[0].ctx == {
        "node_id": "s",
        "input": "email",
        "source": "r.result.phone",
        "field": "phone",
    }
    (described,) = graph.describe().nodes["r"].outputs.values()
    (record,) = described.json_schema["$defs"].values()
    assert list(record["properties"]) == ["name", "email"]


# -- several edges into one input ------------------------------------------------------------------


def test_two_edges_into_one_series_input_from_nodes_that_both_run_are_refused():
    edges = [
        ("d.result", "u.text"),
        ("d.result", "v.text"),
        ("u.result", "c.items"),
        ("v.result", "c.items"),
    ]
    graph = compile_graph({"d": "documents", "u": "upper", "v": "upper", "c": "count"}, edges)
    assert problems(graph) == [("several_edges_into_one_input", ("nodes", "c", "inputs", "items"))]


def test_edges_from_both_branches_of_one_node_into_a_series_input_collect_one_loop():
    edges = [
        ("d.result", "w.text"),
        ("w.yes", "u.text"),
        ("w.no", "v.text"),
        ("u.result", "c.items"),
        ("v.result", "c.items"),
    ]
    graph = compile_graph(
        {"d": "documents", "w": "decide", "u": "upper", "v": "upper", "c": "count"}, edges
    )
    assert graph.is_runnable and input_sources(graph, "c") == {
        "items": ("collected", Source("d", "result"))
    }


def test_edges_from_two_branches_into_one_input_from_different_loops_are_refused():
    edges = [
        ("w.yes", "a.folder"),
        ("w.no", "b.folder"),
        ("a.result", "u.text"),
        ("b.result", "u.text"),
    ]
    graph = compile_graph({"w": "decide", "a": "documents", "b": "documents", "u": "upper"}, edges)
    assert problems(graph) == [("branches_from_different_loops", ("nodes", "u", "inputs", "text"))]
    assert graph.problems[0].ctx["series"] == ["a.result", "b.result"]


def test_edges_from_a_branch_inside_a_loop_and_one_in_no_loop_into_one_input_name_the_one_loop():
    edges = [("w.yes", "a.folder"), ("a.result", "u.text"), ("w.no", "u.text")]
    graph = compile_graph({"w": "decide", "a": "documents", "u": "upper"}, edges)

    assert problems(graph) == [("branches_from_different_loops", ("nodes", "u", "inputs", "text"))]
    assert graph.problems[0].ctx["series"] == ["a.result"]


def test_edges_from_three_branches_into_one_input_name_every_loop_past_the_one_in_no_loop():
    """The branch in no loop has nothing to name, and it hides neither the loop before it nor the one after it."""
    # an input's sources are in the order of their node ids, so `ab` comes between the two loops
    edges = [
        ("w.yes", "a.folder"),
        ("w.no", "ab.text"),
        ("ab.no", "b.folder"),
        ("a.result", "u.text"),
        ("ab.yes", "u.text"),
        ("b.result", "u.text"),
    ]
    graph = compile_graph(
        {"w": "decide", "ab": "decide", "a": "documents", "b": "documents", "u": "upper"}, edges
    )

    assert problems(graph) == [("branches_from_different_loops", ("nodes", "u", "inputs", "text"))]
    assert graph.problems[0].ctx["series"] == ["a.result", "b.result"]


# -- the graph's inputs ----------------------------------------------------------------------------


def test_an_input_is_a_graph_input_only_where_its_entry_says_so_and_one_with_no_entry_is_a_problem_on_any_node():
    record = {
        "inputs": {"text": {}},
        "nodes": {
            "u": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
            "p": {
                "node": "pair",
                "inputs": {"a": {"sources": [{"node": "u", "output": "result"}]}},
            },
            "v": {"node": "upper"},
        },
    }
    graph = Graph.compile(record, REGISTRY)
    assert list(graph.inputs) == ["text"] and problems(graph) == [
        ("input_has_no_value", ("nodes", "p", "inputs", "b")),
        ("input_has_no_value", ("nodes", "v", "inputs", "text")),
    ]


def test_a_graph_input_of_a_series_is_given_whole_and_starts_no_loop():
    graph = compile_graph({"c": "count"}, [])
    assert (
        graph.is_runnable
        and graph.inputs["items"].is_series
        and graph.describe().nodes["c"].per_item_of is None
    )
    assert input_sources(graph, "c") == {"items": ("graph_input", None)}


def test_a_list_given_to_a_graph_input_of_one_value_is_refused_saying_how_a_loop_is_made():
    graph = compile_graph({"u": "upper"}, [])
    with pytest.raises(InvalidCallError) as refused:
        graph.run_sync({"text": ["a", "b", "c"]})
    (problem,) = refused.value.problems
    assert (problem.type, problem.loc, problem.ctx) == (
        "invalid_input_list_for_one_value",
        ("inputs", "text"),
        {"graph_input": "text", "expected": "str", "length": 3},
    )
    assert "only loops over a Series" in problem.msg


# -- a subgraph is one node ------------------------------------------------------------------------


def _with_subgraph(inner_nodes: dict[str, str], inner_edges: list[tuple[str, str]]) -> NodeRegistry:
    """Returns a registry of this file's nodes, plus a subgraph ``inner``.

    ``inner`` is built from ``inner_nodes`` and ``inner_edges``.
    """
    registry = NodeRegistry()
    registry.add_subregistry(REGISTRY)
    registry.add(
        subgraph(
            "inner", record_of(inner_nodes, inner_edges), title="Inner", description="A subgraph."
        )
    )
    return registry


def test_a_subgraph_is_one_node_with_the_inputs_and_outputs_its_record_declares():
    registry = _with_subgraph({"u": "upper", "v": "upper"}, [("u.result", "v.text")])
    graph = compile_graph(
        {"d": "documents", "e": "inner", "c": "count"},
        [("d.result", "e.text"), ("e.result", "c.items")],
        registry,
    )
    assert graph.is_runnable
    described = graph.describe().nodes["e"]
    assert list(described.inputs) == ["text"] and [o.name for o in described.outputs.values()] == [
        "result"
    ]
    assert graph.describe().nodes["e"].per_item_of == Source("d", "result") and input_sources(
        graph, "c"
    ) == {"items": ("collected", Source("d", "result"))}


def test_an_output_inside_a_loop_of_a_subgraph_is_offered_as_a_series():
    registry = _with_subgraph({"d": "documents", "u": "upper"}, [("d.result", "u.text")])
    graph = compile_graph({"e": "inner", "c": "count"}, [("e.result", "c.items")], registry)
    assert graph.is_runnable and graph.describe().nodes["e"].outputs["result"].is_series
    assert input_sources(graph, "c") == {
        "items": ("collected", SubgraphSource(node="e", inside=Source("d", "result")))
    }


def test_the_inputs_a_subgraph_declares_are_given_by_the_outer_graphs_inputs_as_any_nodes_are():
    registry = _with_subgraph({"p": "pair"}, [])
    record = {
        "inputs": {"first": {}, "second": {}},
        "nodes": {
            "e": {
                "node": "inner",
                "inputs": {"a": {"graph_input": "first"}, "b": {"graph_input": "second"}},
            }
        },
    }
    graph = Graph.compile(record, registry)
    assert list(graph.inputs) == ["first", "second"] and graph.inputs["first"].type == "str"


def test_an_input_with_no_value_inside_a_subgraph_is_a_problem_of_the_subgraphs_own_graph():
    registry = NodeRegistry()
    registry.add_subregistry(REGISTRY)
    inner = {
        "inputs": {
            "text": {}
        },  # Written by hand, since make_graph would turn the unwired p.b into a graph input.
        "nodes": {
            "u": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
            "p": {
                "node": "pair",
                "inputs": {"a": {"sources": [{"node": "u", "output": "result"}]}},
            },
        },
        "outputs": {"result": {"node": "p", "output": "result"}},
    }
    registry.add(
        subgraph(
            "inner", GraphRecord.model_validate(inner), title="Inner", description="A subgraph."
        )
    )
    assert problems(compile_graph({"e": "inner"}, [], registry)) == [
        ("subgraph_has_problems", ("nodes", "e"))
    ]
    assert problems(Graph.compile(inner, registry)) == [
        ("input_has_no_value", ("nodes", "p", "inputs", "b"))
    ]


def test_the_graph_fingerprint_changes_with_its_subgraphs():
    one = compile_graph({"e": "inner"}, [], _with_subgraph({"u": "upper"}, []))
    other = compile_graph(
        {"e": "inner"}, [], _with_subgraph({"u": "upper", "v": "upper"}, [("u.result", "v.text")])
    )
    assert one.fingerprint != other.fingerprint
