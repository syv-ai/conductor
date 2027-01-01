"""A graph input is an output whose value a caller gives.

It has the type of one of the inputs it feeds: the one whose every value each of the others takes. Each input reads the
value by its own type, by the rules of an edge from an output of that type.
"""

import sys
from collections.abc import Sequence
from datetime import date, datetime
from enum import Enum
from typing import Annotated, Any, Literal, TypedDict

import pytest
from conductor import (
    SKIPPED,
    Ask,
    Choice,
    Column,
    Graph,
    GraphInputEntry,
    GraphInputRecord,
    InvalidCallError,
    NodeRegistry,
    Param,
    Problem,
    Run,
    Series,
    Source,
    SubgraphSource,
    Table,
    Upgrade,
    host_type,
    make_graph,
    node,
    subgraph,
)
from pydantic import AwareDatetime, BaseModel, ConfigDict, with_config
from pytest import MonkeyPatch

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
        if one.describe().outputs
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
    assert graph.run_sync({"x": 5}).outputs == {"whole": 5, "same": 5}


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

    assert _types(graph) == ("int", {"whole": "int", "pair": "int | str"})


@node("total", title="Total", description="For a test.")
def total(value: Series[int]) -> int:
    return sum(value)


def test_a_series_given_as_a_graph_input_is_looped_over_by_a_node_that_takes_one_item() -> None:
    """A node that takes the list gets it whole. Each other is called once per item, whatever it takes."""

    @node("first", title="First", description="For a test.")
    def first[T](value: Series[T]) -> T:
        return value[0]

    @node("half", title="Half", description="For a test.")
    def half(value: float) -> float:
        return value / 2

    @node("any", title="Any", description="For a test.")
    def any_value(value: Any) -> Any:
        return value

    graph = _sharing(total, first, half, any_value, same)
    described = graph.describe()

    assert graph.inputs["x"].is_series
    assert _types(graph) == (
        "int",
        {"total": "int", "first": "int", "half": "float", "any": "Any", "same": "int"},
    )
    assert {name: one.per_item_of for name, one in described.nodes.items()} == {
        "n0": None,
        "n1": None,
        "n2": GraphInputEntry(graph_input="x"),
        "n3": GraphInputEntry(graph_input="x"),
        "n4": GraphInputEntry(graph_input="x"),
        "letters": None,
    }
    assert [described.nodes[one].inputs["value"].source.model_dump() for one in ("n0", "n2")] == [
        {"mode": "graph_input", "series": None},
        {"mode": "item", "series": {"graph_input": "x"}},
    ]
    assert graph.outputs["half"].loops == [GraphInputEntry(graph_input="x")]
    assert graph.run_sync({"x": [1, 2]}).outputs == {
        "total": 3,
        "first": 1,
        "half": [0.5, 1.0],
        "any": [1, 2],
        "same": [1, 2],
    }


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
    assert [port.type for port in graph.describe().nodes["n1"].outputs.values()] == ["int", "int"]


def test_a_subgraph_node_and_a_node_switched_off_say_the_type_of_a_graph_input_as_any_node_does() -> (
    None
):
    inner = subgraph("inner", make_graph(whole), title="Inner", description="For a test.")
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

    assert graph.run_sync({"x": None}).outputs == {"maybe": 0, "same": None}
    assert Graph.compile(record, registry_of(letters, maybe, same)).run_sync().status == "complete"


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
        _sharing(either, one).run_sync({"x": -1})


def test_a_choice_keeps_the_registrys_title_beside_an_input_with_no_choices() -> None:
    @node("join", title="Join", description="For a test.")
    def join(value: Annotated[str, Param(choices=[Choice(id=", ", title="Comma")])]) -> str:
        return value

    @node("plain", title="Plain", description="For a test.")
    def plain(value: str) -> str:
        return value

    titled = registry_of(join, plain).with_titles(
        nodes={"join": {"inputs": {"value": {"choices": {", ": {"title": "Komma"}}}}}}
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
    ],
)
def test_a_value_an_input_may_refuse_is_checked_on_an_edge_and_never_shared(
    given: Any, taken: Any, value: Any, outcome: Any
) -> None:
    def gives() -> Any:
        return value

    gives.__annotations__ = {"return": given}
    source = node("gives", title="Gives", description="For a test.")(gives)
    narrow, wide = _taking("narrow", given), _taking("wide", taken)
    run = Graph.compile(make_graph(source, wide), registry_of(source, wide)).run_sync()

    assert (run.cause.type if run.cause else run.outputs["result"]) == outcome
    assert [p.type for p in _sharing(narrow, wide).problems] == ["graph_input_used_two_ways"]


def test_a_datetime_that_has_to_have_a_time_zone_is_the_narrower_and_an_edge_checks_it() -> None:
    @node("clock", title="Clock", description="For a test.")
    def clock() -> datetime:
        return datetime(2020, 1, 1)

    aware, plain = _taking("aware", AwareDatetime), _taking("plain", datetime)
    run = Graph.compile(make_graph(clock, aware), registry_of(clock, aware)).run_sync()

    assert run.cause is not None and run.cause.type == "invalid_edge_value"
    shared = _sharing(plain, aware)
    assert shared.problems == []
    with pytest.raises(InvalidCallError):
        shared.run_sync({"x": datetime(2020, 1, 1)})


# -- a subgraph node's input has one type, which reads what arrives for every node inside -----------


def _seen(node_id: str, hint: Any) -> Any:
    """A node that returns what it gets, as text."""

    def seen(value: Any) -> str:
        return f"{type(value).__name__} {value!r}"

    seen.__annotations__ = {"value": hint, "return": str}
    return node(node_id, title=node_id, description="For a test.")(seen)


@pytest.mark.parametrize(
    ("returned", "value", "wide", "narrow"),
    [
        (int | None, None, int | None, int),
        (int | None, 1, int | None, int),
        (Series[int | None], [1, None], int | None, int),
        (Series[int | None], [1, None], Series[int | None], Series[int]),
        (int, -1, int, Annotated[int, Param(ge=0)]),
        (int, 1, Any, float),
        (datetime, datetime(2020, 1, 1), Any, date),
        (Any, "a", Any, int),
    ],
)
@pytest.mark.parametrize("levels", [1, 2])
def test_each_node_inside_a_subgraph_gets_the_value_the_narrowest_of_their_types_gives(
    returned: Any, value: Any, wide: Any, narrow: Any, levels: int
) -> None:
    """Both inputs share a graph input of the subgraph. They get what the narrower one gets on its own.

    The description of the graph's outputs says the same of what may be missing as the one of that input alone.
    """

    def gives() -> Any:
        return value

    gives.__annotations__ = {"return": returned}
    source = node("gives", title="Gives", description="For a test.")(gives)
    a, b = _seen("a", wide), _seen("b", narrow)
    ends = {"a": "a.result", "b": "b.result"}
    used = subgraph(
        "s1",
        make_graph(a, b, edges=[], inputs={"x": ["a.value", "b.value"]}, outputs=ends),
        title="Inner",
        description="For a test.",
    )
    registry = registry_of(source, a, b, used)
    if levels == 2:
        used = subgraph(
            "s2",
            make_graph(used, inputs={"x": "s1.x"}, outputs={"a": "s1.a", "b": "s1.b"}),
            title="Outer",
            description="For a test.",
        )
        registry.add(used)
    alone = Graph.compile(make_graph(source, b, outputs={"b": "b.result"}), registry)
    graph = Graph.compile(
        make_graph(
            source,
            used,
            edges=[("gives.result", f"{used.id}.x")],
            outputs={"a": f"{used.id}.a", "b": f"{used.id}.b"},
        ),
        registry,
    )
    expected, run = alone.run_sync(), graph.run_sync()

    assert graph.problems == []
    assert (run.status, run.cause and run.cause.type) == (
        expected.status,
        expected.cause and expected.cause.type,
    )
    if run.status == "complete":
        assert run.outputs == {"a": expected.outputs["b"], "b": expected.outputs["b"]}
    for name in ends:
        shown, own = graph.outputs[name], alone.outputs["b"]
        assert (shown.required, shown.json_schema) == (own.required, own.json_schema)


def test_a_node_inside_a_subgraph_is_called_per_item_of_a_list_its_node_is_given() -> None:
    """A table takes the rows of the list as one table, and an input of any type gets each row."""

    @node("rows", title="Rows", description="For a test.")
    def rows() -> Series[_Closed]:
        return [{"a": 1}, {"a": 2}]

    a, b = _seen("a", Any), _seen("b", Series[_Closed])
    used = subgraph(
        "used",
        make_graph(
            a,
            b,
            edges=[],
            inputs={"x": ["a.value", "b.value"]},
            outputs={"a": "a.result", "b": "b.result"},
        ),
        title="Used",
        description="For a test.",
    )
    graph = Graph.compile(
        make_graph(rows, used, outputs={"a": "used.a", "b": "used.b"}),
        registry_of(rows, a, b, used),
    )

    assert graph.outputs["a"].loops == [
        SubgraphSource(node="used", inside=GraphInputEntry(graph_input="x"))
    ]
    assert graph.run_sync().outputs == {
        "a": ["dict {'a': 1}", "dict {'a': 2}"],
        "b": "list [{'a': 1}, {'a': 2}]",
    }


def test_a_hook_inside_a_subgraph_is_told_the_type_of_the_value_its_node_gets() -> None:
    def passed(value: type) -> dict[str, Any]:
        return {"result": value}

    @node("hooked", title="Hooked", description="For a test.", compute_outputs=passed)
    def hooked(value: Any) -> dict[str, Any]:
        return {"result": value}

    @node("one", title="One", description="For a test.")
    def one() -> int:
        return 1

    real = _seen("real", float)
    inner = subgraph(
        "inner",
        make_graph(
            hooked,
            real,
            edges=[],
            inputs={"x": ["hooked.value", "real.value"]},
            outputs={"passed": "hooked.result", "seen": "real.result"},
        ),
        title="Inner",
        description="For a test.",
    )
    graph = Graph.compile(
        make_graph(
            one,
            inner,
            edges=[("one.result", "inner.x")],
            outputs={"passed": "inner.passed", "seen": "inner.seen"},
        ),
        registry_of(one, hooked, real, inner),
    )
    run = graph.run_sync()

    assert graph.outputs["passed"].type == "float"
    assert run.status == "complete" and type(run.outputs["passed"]) is float


def test_a_type_with_a_variable_and_extra_keys_binds_what_its_keys_say() -> None:
    @node("opened", title="Opened", description="For a test.")
    def opened() -> _Open:
        return {"a": 1}

    @node("values", title="Values", description="For a test.")
    def values[T](value: dict[str, T]) -> T:
        return next(iter(value.values()))

    graph = Graph.compile(make_graph(opened, values), registry_of(opened, values))

    assert graph.outputs["result"].type == "int"


type _Name = str


def test_a_variable_in_two_members_of_a_union_is_bound_by_the_member_that_fits() -> None:
    @node("pair", title="Pair", description="For a test.")
    def pair() -> tuple[_Name, str]:
        return ("a", "b")

    @node("first", title="First", description="For a test.")
    def first[T](value: tuple[T, int] | tuple[T, str]) -> T:
        return value[0]

    graph = Graph.compile(make_graph(pair, first), registry_of(pair, first))

    assert graph.outputs["result"].type == "str"


# -- each input reads the value by its own type ----------------------------------------------------


class _Sale(TypedDict):
    region: str
    amount: int


class _Region(TypedDict):
    region: str


class _Amount(TypedDict):
    amount: float


def _wrapped(inner: Any, levels: int) -> tuple[Any, list[Any]]:
    """The subgraph ``inner`` inside ``levels`` more, each passing on its input ``x``, and every one of them."""
    made = [inner]
    for level in range(levels):
        ports = {name: f"{made[-1].id}.{name}" for name in ("a", "b")}
        made.append(
            subgraph(
                f"level{level}",
                make_graph(made[-1], inputs={"x": f"{made[-1].id}.x"}, outputs=ports),
                title="Level",
                description="For a test.",
            )
        )
    return made[-1], made


@pytest.mark.parametrize(
    ("narrow", "wide", "value", "seen"),
    [
        (int, float, 2, ("int 2", "float 2.0")),
        (int, float | None, 2, ("int 2", "float 2.0")),
        (list[int], list[float], [1], ("list [1]", "list [1.0]")),
        (Literal[1, 2], float, 2, ("int 2", "float 2.0")),
        (_Sale, _Region, {"region": "n", "amount": 1}, None),
        (Series[int], Series[float], [1, 2], ("list [1, 2]", "list [1.0, 2.0]")),
        (Annotated[int, Param(ge=0)], Annotated[float, Param(ge=0)], 2, ("int 2", "float 2.0")),
    ],
)
@pytest.mark.parametrize("levels", [None, 0, 1])
def test_each_input_of_a_graph_input_reads_the_value_by_its_own_type(
    narrow: Any, wide: Any, value: Any, seen: Any, levels: int | None
) -> None:
    a, b = _seen("a", narrow), _seen("b", wide)
    ends = {"a": "a.result", "b": "b.result"}
    record = make_graph(a, b, edges=[], inputs={"x": ["a.value", "b.value"]}, outputs=ends)
    registry = registry_of(a, b)
    if levels is not None:
        used, made = _wrapped(subgraph("in", record, title="In", description="For a test."), levels)
        registry.add(*made)
        ports = {"a": f"{used.id}.a", "b": f"{used.id}.b"}
        record = make_graph(used, inputs={"x": f"{used.id}.x"}, outputs=ports)
    graph = Graph.compile(record, registry)
    alone = Graph.compile(make_graph(a), registry)
    run = graph.run_sync({"x": value})

    assert graph.problems == []
    assert graph.inputs["x"].type == alone.inputs["value"].type
    assert run.inputs == {"x": value}
    if seen is None:
        assert run.outputs == {"a": f"dict {value}", "b": "dict {'region': 'n'}"}
    else:
        assert run.outputs == dict(zip("ab", seen, strict=True))
    assert Run.from_json(run.to_json(), graph).outputs == run.outputs


def test_a_table_with_more_columns_goes_to_inputs_that_name_fewer() -> None:
    @node("regions", title="Regions", description="For a test.")
    def regions(value: Table[_Region]) -> list[str]:
        return value.columns

    @node("amounts", title="Amounts", description="For a test.")
    def amounts(value: Table[_Amount]) -> float:
        return float(value["amount"].sum()) / 2

    @node("sales", title="Sales", description="For a test.")
    def sales(value: Table[_Sale]) -> int:
        return value.height

    graph = _sharing(regions, sales, amounts)
    rows = [{"region": "n", "amount": 3}]

    assert graph.inputs["x"].type == "Table[region: str, amount: int]"
    assert graph.run_sync({"x": rows}).outputs == {
        "regions": ["region"],
        "sales": 1,
        "amounts": 1.5,
    }
    assert [p.type for p in _sharing(regions, amounts).problems] == ["graph_input_used_two_ways"]


def test_a_none_calls_no_node_whose_input_does_not_take_it() -> None:
    @node("maybe", title="Maybe", description="For a test.")
    def maybe(value: int | None) -> str:
        return repr(value)

    @node("half", title="Half", description="For a test.")
    def half(value: float) -> float:
        return value / 2

    graph = _sharing(maybe, half)
    run = graph.run_sync({"x": None})

    assert graph.inputs["x"].json_schema == {"anyOf": [{"type": "integer"}, {"type": "null"}]}
    assert (graph.outputs["maybe"].required, graph.outputs["half"].required) == (True, False)
    assert run.outputs == {"maybe": "None", "half": None}
    assert [(call.loc, call.input) for call in run.none_input_calls] == [(("n1",), "value")]


def test_lists_that_come_from_one_graph_input_keep_the_same_items() -> None:
    @node("both", title="Both", description="For a test.")
    def both(value: Series[int | None], other: Series[float]) -> str:
        return f"{value} {other}"

    graph = _sharing(both, others={"both": {"other": {"graph_input": "x"}}})

    assert graph.run_sync({"x": [1, None, 3]}).outputs == {"both": "[1, 3] [1.0, 3.0]"}


def test_a_run_keeps_what_the_caller_gave_and_reuses_a_call_by_it() -> None:
    calls: list[str] = []

    @node("half", title="Half", description="For a test.")
    def half(value: float) -> float:
        calls.append("half")
        return value / 2

    @node("ask", title="Ask", description="For a test.", asks=True)
    def ask(value: float) -> str:
        raise Ask("Right?")

    graph = _sharing(whole, half, ask)
    run = Run.from_json(graph.run_sync({"x": 3}).to_json(), graph)
    (waiting,) = run.waiting

    assert (waiting.inputs, run.inputs) == ({"value": 3}, {"x": 3})
    done = run.with_answers({waiting.id: "yes"}).resume_sync()
    assert done.outputs == {"whole": 3, "half": 1.5, "ask": "yes"}
    assert done.again_sync().outputs == done.outputs
    assert calls == ["half"]


def test_a_list_a_caller_gives_is_held_to_the_item_limit() -> None:
    graph = _sharing(total, same)
    run = graph.run_sync({"x": [1, 2, 3]}, max_items=2)

    assert run.status == "stopped" and run.cause is not None
    assert (run.cause.type, run.cause.loc) == ("item_limit", ("inputs", "x"))
    assert run.cause.ctx is not None and run.cause.ctx["series"] == "x"
    assert run.with_max_items(3).resume_sync().outputs == {"total": 6, "same": [1, 2, 3]}
    # nothing loops over it here
    assert _sharing(total).run_sync({"x": [1, 2, 3]}, max_items=2).outputs == {"total": 6}


def test_a_graph_input_a_node_loops_over_is_needed_to_run_up_to_that_node() -> None:
    graph = _sharing(total, same)

    assert list(graph.inputs_up_to(["n1"])) == ["x"]
    with pytest.raises(InvalidCallError) as refused:
        graph.run_sync({}, up_to=["n1"])
    assert refused.value.problems[0].type == "missing_input"
    assert graph.run_sync({}, up_to=["letters"]).results["n1"] == {"result": None}


def test_a_subgraph_node_given_a_constant_list_calls_a_node_inside_per_item() -> None:
    a, b = _seen("a", Series[int]), _seen("b", float)
    used = subgraph(
        "used",
        make_graph(
            a,
            b,
            edges=[],
            inputs={"x": ["a.value", "b.value"]},
            outputs={"a": "a.result", "b": "b.result"},
        ),
        title="Used",
        description="For a test.",
    )
    graph = Graph.compile(
        make_graph(used, constants={"used.x": [1, 2]}, outputs={"b": "used.b"}),
        registry_of(a, b, used),
    )
    run = graph.run_sync()

    assert run.outputs == {"a": "list [1, 2]", "b": ["float 1.0", "float 2.0"]}
    assert graph.run_sync(max_items=1).cause == Problem(
        type="item_limit",
        loc=("nodes", "used", "inputs", "x"),
        msg="used.x has 2 items, more than this run's max_items of 1. Raise max_items and resume the run.",
        ctx={"series": "used.x", "items": 2, "max_items": 1},
    )


def test_a_constant_list_inside_a_loop_is_gone_through_for_each_item_of_it() -> None:
    """The node that reads only the constant list still has a call per item of the list its subgraph runs over."""

    @node("lines", title="Lines", description="For a test.")
    def lines() -> Series[int]:
        return [1, 2]

    a, b = _seen("a", Series[int]), _seen("b", float)
    used = subgraph(
        "used",
        make_graph(
            a,
            b,
            ("whole", whole),
            edges=[],
            inputs={"x": ["a.value", "b.value"], "y": "whole.value"},
            outputs={"a": "a.result", "b": "b.result", "y": "whole.result"},
        ),
        title="Used",
        description="For a test.",
    )
    graph = Graph.compile(
        make_graph(
            lines,
            used,
            edges=[("lines.result", "used.y")],
            constants={"used.x": [1, 2]},
            outputs={"b": "used.b"},
        ),
        registry_of(lines, whole, a, b, used),
    )

    assert graph.outputs["b"].loops == [
        Source("lines", "result"),
        SubgraphSource(node="used", inside=GraphInputEntry(graph_input="x")),
    ]
    assert graph.run_sync().outputs["b"] == [["float 1.0", "float 2.0"]] * 2


def test_a_field_an_item_lacks_fails_the_call_for_that_item_inside_a_subgraph() -> None:
    @node("people", title="People", description="For a test.")
    def people() -> Series[dict[str, Any]]:
        return [{"name": "Ida"}, {}]

    a, b = _seen("a", Series[Any]), _seen("b", Any)
    used = subgraph(
        "used",
        make_graph(b, a, edges=[], inputs={"x": ["a.value", "b.value"]}, outputs={"b": "b.result"}),
        title="Used",
        description="For a test.",
    )
    graph = Graph.compile(
        make_graph(people, used, edges=[("people.result.name", "used.x")]),
        registry_of(people, a, b, used),
    )
    run = graph.run_sync(up_to=["used"])

    assert run.cause is not None
    assert run.cause.type == "invalid_edge_value_no_such_field"


_REGION_AND_AMOUNT = [{"name": "region", "type": "str"}, {"name": "amount", "type": "float | None"}]


def _declared(declared: dict[str, Any], *nodes: Any, **entries: Any) -> Graph:
    """Compiles a graph whose graph input ``x`` is declared, and is the ``value`` of each of ``nodes``."""
    return Graph.compile(
        {
            "inputs": {"x": declared},
            "nodes": {
                one.id: {"node": one.id, "inputs": {"value": {"graph_input": "x"}, **entries}}
                for one in nodes
            },
            "outputs": {one.id: {"node": one.id, "output": "result"} for one in nodes},
        },
        registry_of(*nodes),
    )


@node("half", title="Half", description="For a test.")
def half(value: float) -> float:
    return value / 2


@node("few", title="Few", description="For a test.")
def few(value: Annotated[int, Param(le=3)]) -> int:
    return value


@node("sort", title="Sort", description="For a test.")
def sort[R](value: Table[R], by: Column[R]) -> Table[R]:
    return value.sort(by)


@pytest.mark.parametrize(
    ("declared", "shown", "is_series"),
    [
        ("int", "int", False),
        (" list[ int|None ] ", "list[int | None]", False),
        ("Series[date] | None", "date", True),
        ("Any", "Any", False),
        ("Decimal | None", "Decimal", False),
        ("Table", "Table", False),
        ("list", "list", False),
        ("dict", "dict", False),
        ("UUID", "UUID", False),
        ("HttpUrl", "HttpUrl", False),
    ],
)
def test_a_declared_type_is_the_graph_inputs_and_binds_a_type_variable(
    declared: str, shown: str, is_series: bool
) -> None:
    graph = _declared({"type": declared}, same)

    assert graph.problems == []
    assert (graph.inputs["x"].type, graph.inputs["x"].is_series) == (shown, is_series)
    assert graph.outputs["same"].type == shown


def test_a_node_that_does_not_take_a_declared_type_has_the_problem_an_edge_gives() -> None:
    graph = _declared({"type": "float"}, whole, half)

    [problem] = graph.problems
    assert (problem.type, problem.loc) == ("type_mismatch", ("nodes", "whole", "inputs", "value"))
    assert problem.ctx["source"] == "x"
    assert graph.inputs["x"].type == "float"


def test_what_an_edge_checks_on_the_call_is_checked_on_the_call_for_a_declared_type() -> None:
    graph = _declared({"type": "int"}, few, half)

    assert graph.problems == []
    assert graph.run_sync({"x": 2}).outputs == {"few": 2, "half": 1.0}
    cause = graph.run_sync({"x": 5}).cause
    assert cause is not None
    assert (cause.type, cause.loc) == ("invalid_edge_value", ("few",))


def test_a_declared_table_names_its_columns() -> None:
    declared = {"type": "Table", "columns": _REGION_AND_AMOUNT}
    graph = _declared(declared, sort, by={"constant": "amount"})

    assert graph.problems == []
    assert graph.inputs["x"].type == "Table[region: str, amount: float | None]"
    rows = [{"region": "b", "amount": 2}, {"region": "a", "amount": 1}]
    assert graph.run_sync({"x": rows}).outputs["sort"].rows() == [("a", 1.0), ("b", 2.0)]
    [problem] = _declared(declared, sort, by={"constant": "amont"}).problems
    assert (problem.type, problem.loc) == ("invalid_value", ("nodes", "sort", "inputs", "by"))


@pytest.mark.parametrize("declared", ["Table | None", "list[Table]", "Series[Table]"])
def test_columns_are_those_of_the_table_wherever_it_stands(declared: str) -> None:
    graph = _declared({"type": declared, "columns": _REGION_AND_AMOUNT}, same)

    assert "Table[region: str, amount: float | None]" in graph.inputs["x"].type


@pytest.mark.parametrize(
    ("declared", "at", "error"),
    [
        ({"type": ""}, ("type",), "not_a_type"),
        ({"type": "int | str"}, ("type",), "not_a_type"),
        ({"type": "list[]"}, ("type",), "not_a_type"),
        ({"type": "box[int"}, ("type",), "not_a_type"),
        ({"type": "box[int]]"}, ("type",), "not_a_type"),
        ({"type": "2"}, ("type",), "not_a_type"),
        ({"type": "int]"}, ("type",), "not_a_type"),
        ({"type": "list[" * 5000}, ("type",), "not_a_type"),
        ({"type": "int", "columns": _REGION_AND_AMOUNT}, (), "columns_without_a_table"),
        ({"columns": _REGION_AND_AMOUNT}, (), "columns_without_a_table"),
        ({"type": "Tables", "columns": _REGION_AND_AMOUNT}, (), "columns_without_a_table"),
        ({"type": "box[Table]", "columns": _REGION_AND_AMOUNT}, (), "columns_without_a_table"),
        ({"type": "box[\ud800]"}, ("type",), "no_json_form"),
        ({"type": "Table", "columns": []}, ("columns",), "too_short"),
        (
            {"type": "Table", "columns": _REGION_AND_AMOUNT[:1] * 2},
            ("columns",),
            "repeated_column",
        ),
        (
            {"type": "Table", "columns": [{"name": "a", "type": "int | str"}]},
            ("columns", 0, "type"),
            "not_a_type",
        ),
    ],
)
def test_a_type_not_written_as_one_is_a_problem_of_the_record(
    declared: dict[str, Any], at: tuple[str | int, ...], error: str
) -> None:
    with pytest.raises(InvalidCallError) as refused:
        _declared(declared, same)

    [problem] = refused.value.problems
    assert (problem.type, problem.loc) == (error, ("inputs", "x", *at))


@host_type("document", title="Document")
class Document(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str


@host_type("status.v2-draft", title="Status")
class Status(Enum):
    OPEN = "open"
    DONE = "done"


@node("read", title="Read", description="For a test.")
def read(value: Document) -> str:
    return value.text


def test_the_graph_says_whether_a_caller_gives_one_of_a_hosts_type_or_a_series() -> None:
    one, several = (
        _declared({"type": "document"}, read),
        _declared({"type": "Series[document]"}, read),
    )

    assert (one.problems, several.problems) == ([], [])
    assert (one.inputs["x"].type, one.inputs["x"].is_series) == ("document", False)
    assert (several.inputs["x"].type, several.inputs["x"].is_series) == ("document", True)
    assert one.run_sync({"x": {"text": "a"}}).outputs == {"read": "a"}
    run = several.run_sync({"x": [{"text": "a"}, Document(text="b")]})
    assert run.outputs == {"read": ["a", "b"]}
    assert Run.from_json(run.to_json(), several).outputs == run.outputs


@host_type("pair", title="Pair")
class Pair[A, B](BaseModel):
    model_config = ConfigDict(frozen=True)

    a: A
    b: B


_Spaced = TypedDict("_Spaced", {"a name": int})
_Joined = TypedDict("_Joined", {"aname": int})
_Wide = TypedDict("_Wide", {f"f{n}": list[int] for n in range(25)})  # type: ignore[misc]


@pytest.mark.parametrize(
    ("of", "a", "wrong"),
    [
        (Pair[int, str], 1, "one"),
        (Pair[int | None, str], None, "one"),
        (Pair[list[Pair[int, str]], str], [{"a": 1, "b": "x"}], 1),
        (Pair[_Spaced, str], {"a name": 1}, 1),
        (Pair[_Wide, str], {f"f{n}": [n] for n in range(25)}, 1),
    ],
)
def test_a_generic_models_id_is_declared_as_the_registry_lists_it(
    of: type, a: object, wrong: object
) -> None:
    registry = NodeRegistry(types=[of])
    registry.add(same)
    [type_id] = registry.types
    graph = _of_type(f"Series[{type_id}]", registry)

    assert (graph.problems, graph.inputs["x"].type) == ([], type_id)
    value = {"a": a, "b": "x"}
    assert graph.run_sync({"x": [value]}).outputs == {"same": [of(**value)]}
    with pytest.raises(InvalidCallError):
        graph.run_sync({"x": [value | {"a": wrong}]})


def test_two_ids_that_differ_by_a_space_are_two_types() -> None:
    registry = NodeRegistry(types=[Pair[_Spaced, str], Pair[_Joined, str]])
    registry.add(same)

    for type_id in registry.types:
        assert _of_type(type_id, registry).inputs["x"].type == type_id


def _of_type(type_id: str, registry: NodeRegistry) -> Graph:
    return Graph.compile(
        {
            "inputs": {"x": {"type": type_id}},
            "nodes": {"same": {"node": "same", "inputs": {"value": {"graph_input": "x"}}}},
            "outputs": {"same": {"node": "same", "output": "result"}},
        },
        registry,
    )


def test_a_column_may_be_of_a_hosts_type() -> None:
    columns = [{"name": "status", "type": "status.v2-draft"}, {"name": "of", "type": "document"}]
    registry = NodeRegistry(types=[Status])
    registry.add(read, same)
    graph = Graph.compile(
        {
            "inputs": {"x": {"type": "Table", "columns": columns}},
            "nodes": {"same": {"node": "same", "inputs": {"value": {"graph_input": "x"}}}},
            "outputs": {"same": {"node": "same", "output": "result"}},
        },
        registry,
    )

    assert graph.problems == []
    assert graph.inputs["x"].type == "Table[status: status.v2-draft, of: document]"
    run = graph.run_sync({"x": [{"status": "open", "of": {"text": "a"}}]})
    assert run.outputs["same"].rows() == [("open", {"text": "a"})]
    with pytest.raises(InvalidCallError):
        graph.run_sync({"x": [{"status": "shut", "of": {"text": "a"}}]})


@pytest.mark.parametrize(
    ("declared", "unknown"),
    [
        ({"type": "itn"}, {("type",): "itn"}),
        ({"type": "Series[document]"}, {("type",): "document"}),
        ({"type": "dict[str,int]"}, {("type",): "dict[str,int]"}),
        (
            {
                "type": "Table",
                "columns": [{"name": name, "type": f"list[{name}]"} for name in ("a", "int", "b")],
            },
            {("columns", 0, "type"): "a", ("columns", 2, "type"): "b"},
        ),
    ],
)
def test_an_id_that_names_no_type_is_a_problem_where_the_record_writes_it(
    declared: dict[str, Any], unknown: dict[tuple[str | int, ...], str]
) -> None:
    graph = _declared(declared, same)

    assert [(problem.type, problem.loc, problem.ctx) for problem in graph.problems] == [
        ("unknown_type", ("inputs", "x", *where), {"graph_input": "x", "type": type_id})
        for where, type_id in unknown.items()
    ]
    assert graph.inputs == {}


@pytest.mark.parametrize(
    ("declared", "where", "written", "error"),
    [
        ({"type": "Series[Series[int]]"}, ("type",), "Series[Series[int]]", "nested_series"),
        ({"type": "set"}, ("type",), "set", "type_not_supported_set"),
        (
            {"type": "Table", "columns": [{"name": "a", "type": "Series[int]"}]},
            ("columns", 0, "type"),
            "Series[int]",
            "table_cell_not_kept",
        ),
    ],
)
def test_a_type_no_node_could_declare_is_a_problem_where_the_record_writes_it(
    declared: dict[str, Any], where: tuple[str | int, ...], written: str, error: str
) -> None:
    [problem] = _declared(declared, same).problems

    assert (problem.type, problem.loc) == ("graph_input_type_invalid", ("inputs", "x", *where))
    assert (problem.ctx["graph_input"], problem.ctx["type"]) == ("x", written)
    assert [fault["type"] for fault in problem.ctx["errors"]] == [error]


def test_a_type_whose_package_is_not_installed_is_a_problem_of_the_graph(
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "email_validator", None)

    [problem] = _declared({"type": "list[NameEmail]"}, same).problems

    assert problem.type == "graph_input_type_invalid"
    assert problem.ctx["errors"][0]["type"] == "type_not_supported"
    assert "email-validator" in problem.ctx["reason"]


def test_a_graph_whose_type_is_unknown_runs_up_to_the_nodes_that_do_not_take_it() -> None:
    graph = Graph.compile(
        {
            "inputs": {"x": {"type": "itn"}, "y": {}},
            "nodes": {
                "n": {"node": "whole", "inputs": {"value": {"graph_input": "x"}}},
                "m": {"node": "whole", "inputs": {"value": {"graph_input": "x"}}},
                "other": {"node": "whole", "inputs": {"value": {"graph_input": "y"}}},
            },
        },
        registry_of(whole),
    )

    assert [problem.type for problem in graph.problems] == ["unknown_type"]
    assert graph.run_sync({"y": 1}, up_to=["other"]).results["other"] == {"result": 1}
    for stopped in ("n", "m"):
        with pytest.raises(InvalidCallError) as refused:
            graph.run_sync({"y": 1}, up_to=[stopped])
        assert [problem.type for problem in refused.value.problems] == ["unknown_type"]


def test_a_subgraph_finds_its_types_in_the_registry_the_graph_is_compiled_with() -> None:
    inner = subgraph(
        "inner",
        {
            "inputs": {"x": {"type": "Series[document]"}},
            "nodes": {"same": {"node": "same", "inputs": {"value": {"graph_input": "x"}}}},
            "outputs": {"same": {"node": "same", "output": "result"}},
        },
        title="Inner",
        description="For a test.",
    )
    record = make_graph(inner)
    without = registry_of(same, inner)
    registry = NodeRegistry(types=[Document])
    registry.add_subregistry(without)

    assert [problem.type for problem in Graph.compile(record, without).problems] == [
        "subgraph_has_problems"
    ]
    graph = Graph.compile(record, registry)
    assert graph.problems == []
    assert graph.run_sync({"x": [{"text": "a"}]}).outputs == {"same": [Document(text="a")]}


def test_one_id_is_another_class_in_another_registry() -> None:
    @host_type("document", title="Document")
    class Other(BaseModel):
        model_config = ConfigDict(frozen=True)

        page: int

    record = {
        "inputs": {"x": {"type": "Table", "columns": [{"name": "of", "type": "document"}]}},
        "nodes": {"same": {"node": "same", "inputs": {"value": {"graph_input": "x"}}}},
        "outputs": {"same": {"node": "same", "output": "result"}},
    }
    graphs = []
    for document in (Document, Other):
        registry = NodeRegistry(types=[document])
        registry.add(same)
        graphs.append(Graph.compile(record, registry))

    assert graphs[0].fingerprint == graphs[1].fingerprint
    assert graphs[0].run_sync({"x": [{"of": {"text": "a"}}]}).status == "complete"
    assert graphs[1].run_sync({"x": [{"of": {"page": 1}}]}).status == "complete"


def test_a_declared_type_is_in_the_fingerprint_however_it_is_spaced() -> None:
    bare, declared = _declared({}, whole), _declared({"type": "int | None"}, whole)

    assert bare.record.model_dump(mode="json")["inputs"] == {"x": {}}
    assert bare.fingerprint != declared.fingerprint
    assert _declared({"type": "int|None"}, whole).fingerprint == declared.fingerprint


def test_a_declared_graph_input_that_nothing_takes_is_one_a_caller_gives() -> None:
    graph = Graph.compile(
        {
            "inputs": {"x": {}, "later": {"type": "int"}, "a": {"type": "str", "default": "b"}},
            "nodes": {"whole": {"node": "whole", "inputs": {"value": {"graph_input": "x"}}}},
            "outputs": {},
        },
        registry_of(whole),
    )

    assert graph.problems == []
    assert {name: port.type for name, port in graph.inputs.items()} == {
        "x": "int",
        "a": "str",
        "later": "int",
    }
    with pytest.raises(InvalidCallError) as refused:
        graph.run_sync({"x": 1})
    assert [problem.loc for problem in refused.value.problems] == [("inputs", "later")]
    assert graph.run_sync({"x": 1, "later": 2}).status == "complete"


@pytest.mark.parametrize("nodes", [(), (half,), (half, whole)])
def test_a_default_a_declared_type_refuses_is_at_the_graph_input_whatever_takes_it(
    nodes: tuple[Any, ...],
) -> None:
    graph = _declared({"type": "int", "default": "many"}, *nodes)

    assert [(problem.type, problem.loc) for problem in graph.problems] == [
        ("graph_input_default_invalid", ("inputs", "x"))
    ]


def test_a_subgraph_that_declares_a_type_lets_a_none_in_to_the_nodes_that_take_it() -> None:
    @node("fill", title="Fill", description="For a test.")
    def fill(value: int | None) -> int:
        return value or 0

    def used(declared: dict[str, Any]) -> Graph:
        inner = subgraph(
            "used", _declared(declared, fill, whole).record, title="Used", description="For a test."
        )
        return Graph.compile(
            make_graph(inner, constants={"used.x": None})
            if declared
            else make_graph(maybe_none, inner),
            registry_of(fill, whole, maybe_none, inner),
        )

    @node("maybe_none", title="Maybe none", description="For a test.")
    def maybe_none() -> int | None:
        return None

    assert used({}).run_sync().outputs == {"fill": None, "whole": None}
    graph = used({"type": "int | None"})
    assert graph.describe().nodes["used"].inputs["x"].port.json_schema["anyOf"][1] == {
        "type": "null"
    }
    assert graph.run_sync().outputs == {"fill": 0, "whole": None}


def test_a_run_with_a_declared_type_is_read_back_and_reuses_its_calls() -> None:
    called: list[int] = []

    @node("same", title="Same", description="For a test.")
    def same[T](value: T) -> T:
        called.append(1)
        return value

    graph = _declared({"type": "Table", "columns": _REGION_AND_AMOUNT}, same)
    run = graph.run_sync({"x": [{"region": "a", "amount": 1}]})

    compiled_again = _declared({"type": "Table", "columns": _REGION_AND_AMOUNT}, same)
    back = Run.from_json(run.to_json(), compiled_again)

    assert back.outputs["same"].rows() == [("a", 1.0)]
    assert back.again_sync().status == "complete"
    assert called == [1]


def test_an_upgrade_that_drops_the_only_taker_keeps_a_graph_input_with_a_type() -> None:
    @node("greet", title="Greet", description="For a test.")
    def greet(name: str, mark: str, end: str) -> str:
        return name + mark + end

    @node(
        "greet",
        version=2,
        replaces=greet,
        upgrade=Upgrade(dropped_inputs=("mark", "end")),
        title="Greet",
        description="For a test.",
    )
    def greet_2(name: str) -> str:
        return name

    registry: NodeRegistry[Any] = registry_of(greet_2)
    record = make_graph(greet).model_copy(
        update={
            "inputs": {
                "name": GraphInputRecord(),
                "mark": GraphInputRecord(type="str"),
                "end": GraphInputRecord(),
            }
        }
    )

    assert registry.upgrade(record, "greet").inputs == {
        "name": GraphInputRecord(),
        "mark": GraphInputRecord(type="str"),
    }


@node("number", title="Number", description="For a test.")
def number(value: str) -> int | None:
    return int(value) if value.isdigit() else None


@node("zipped", title="Zipped", description="For a test.")
def zipped(texts: Series[str], numbers: Series[int]) -> str:
    return ", ".join(f"{text}={n}" for text, n in zip(texts, numbers, strict=True))


_ZIPPED: dict[str, Any] = {
    "inputs": {"texts": {}},
    "nodes": {
        "number": {"node": "number", "inputs": {"value": {"graph_input": "texts"}}},
        "zipped": {
            "node": "zipped",
            "inputs": {
                "texts": {"graph_input": "texts"},
                "numbers": {"sources": [{"node": "number", "output": "result"}]},
            },
        },
    },
    "outputs": {"zipped": {"node": "zipped", "output": "result"}},
}


def test_a_list_stays_paired_with_what_a_node_made_of_its_items() -> None:
    inner = subgraph("inner", _ZIPPED, title="Inner", description="For a test.")
    around = subgraph("around", make_graph(inner), title="Around", description="For a test.")

    @node("give", title="Give", description="For a test.")
    def give() -> Series[str]:
        return ["1", "x", "3"]

    registry = registry_of(number, zipped, inner, around, give)
    given = ["1", "x", "3"]

    assert Graph.compile(_ZIPPED, registry).run_sync({"texts": given}).outputs == {
        "zipped": "1=1, 3=3"
    }
    for used in (inner, around):
        by_constant = make_graph(used, constants={f"{used.id}.texts": given})
        assert Graph.compile(by_constant, registry).run_sync().outputs == {"zipped": "1=1, 3=3"}
        by_edge = make_graph(give, used)
        assert Graph.compile(by_edge, registry).run_sync().outputs == {"zipped": "1=1, 3=3"}


def test_a_none_item_a_subgraph_leaves_out_keeps_its_place_inside() -> None:
    @node("give", title="Give", description="For a test.")
    def give() -> Series[int | None]:
        return [1, None, 3]

    @node("both", title="Both", description="For a test.")
    def both(all: Series[int], halves: Series[float]) -> str:
        return f"{all} {halves}"

    record: dict[str, Any] = {
        "inputs": {"x": {"type": "Series[int]"}, "beside": {"type": "Series[float]"}},
        "nodes": {
            "half": {"node": "half", "inputs": {"value": {"graph_input": "x"}}},
            "both": {
                "node": "both",
                "inputs": {
                    "all": {"graph_input": "x"},
                    "halves": {"sources": [{"node": "half", "output": "result"}]},
                },
            },
            "across": {
                "node": "both",
                "inputs": {"all": {"graph_input": "x"}, "halves": {"graph_input": "beside"}},
            },
        },
        "outputs": {
            name: {"node": name, "output": "result"} for name in ("half", "both", "across")
        },
    }
    inner = subgraph("inner", record, title="Inner", description="For a test.")
    graph = Graph.compile(
        make_graph(
            give,
            half,
            inner,
            edges=[
                ("give.result", "half.value"),
                ("give.result", "inner.x"),
                ("half.result", "inner.beside"),
            ],
        ),
        registry_of(give, half, both, inner),
    )

    assert graph.problems == []
    run = graph.run_sync()
    assert run.outputs["half"] == [0.5, None, 1.5]
    assert run.outputs["both"] == run.outputs["across"] == "[1, 3] [0.5, 1.5]"
    assert ("inner", "half", 1) in [call.loc for call in run.none_input_calls]
    schema = graph.outputs["half"].json_schema
    assert schema == {
        "type": "array",
        "items": {"anyOf": [{"type": "number"}, {"type": "null"}]},
    }


_LEAVES_NONE_OUT = [
    (Series[int | None], Series[int] | None),
    (int | float, float | None),
]


@pytest.mark.parametrize("hints", [*_LEAVES_NONE_OUT, *(pair[::-1] for pair in _LEAVES_NONE_OUT)])
def test_two_types_that_only_convert_each_others_values_cannot_share_a_graph_input(
    hints: tuple[Any, Any],
) -> None:
    graph = _sharing(_seen("a", hints[0]), _seen("b", hints[1]))

    assert [problem.type for problem in graph.problems] == ["graph_input_used_two_ways"]


@pytest.mark.parametrize("swapped", [False, True])
def test_a_type_variable_is_read_by_its_bound_whichever_node_comes_first(swapped: bool) -> None:
    @node("bounded", title="Bounded", description="For a test.")
    def bounded[B: float](value: B) -> B:
        return value

    nodes = [_seen("anything", Series[Any]), bounded]
    graph = _sharing(*(nodes[::-1] if swapped else nodes))

    assert [problem.type for problem in graph.problems] == ["graph_input_used_two_ways"]


def test_the_items_of_a_list_only_a_switched_off_node_runs_over_are_not_limited() -> None:
    record = make_graph(
        total,
        whole,
        edges=[],
        inputs={"x": ["total.value", "whole.value"]},
        outputs={"total": "total.result", "whole": "whole.result"},
    )
    off = record.nodes["whole"].model_copy(update={"off": True})
    graph = Graph.compile(
        record.model_copy(update={"nodes": {**record.nodes, "whole": off}}),
        registry_of(total, whole),
    )

    run = graph.run_sync({"x": [1, 2, 3]}, max_items=2)

    assert run.status == "complete"
    assert run.results["total"] == {"result": 6}


def test_the_first_input_that_got_a_none_is_named_wherever_it_came_from() -> None:
    @node("add", title="Add", description="For a test.")
    def add(a: int, b: int) -> int:
        return a + b

    @node("nothing", title="Nothing", description="For a test.")
    def nothing() -> int | None:
        return None

    graph = Graph.compile(
        {
            "inputs": {"b": {"type": "int | None"}},
            "nodes": {
                "nothing": {"node": "nothing"},
                "add": {
                    "node": "add",
                    "inputs": {
                        "a": {"sources": [{"node": "nothing", "output": "result"}]},
                        "b": {"graph_input": "b"},
                    },
                },
            },
        },
        registry_of(add, nothing),
    )

    assert [call.input for call in graph.run_sync({"b": None}).none_input_calls] == ["a"]


@pytest.mark.parametrize("other", ["Table | None", "Series[Table]"])
def test_tables_with_the_same_columns_have_one_row_type(other: str) -> None:
    @node("join", title="Join", description="For a test.")
    def join[R](a: Table[R], b: Table[R]) -> Table[R]:
        return a

    graph = Graph.compile(
        {
            "inputs": {
                "a": {"type": "Table", "columns": _REGION_AND_AMOUNT},
                "b": {"type": other, "columns": _REGION_AND_AMOUNT},
            },
            "nodes": {
                "join": {
                    "node": "join",
                    "inputs": {name: {"graph_input": name} for name in ("a", "b")},
                }
            },
            "outputs": {"joined": {"node": "join", "output": "result"}},
        },
        registry_of(join),
    )

    assert graph.problems == []
    assert graph.outputs["joined"].type == "Table[region: str, amount: float | None]"


@pytest.mark.parametrize("deep", [21, 170, 900])
def test_a_type_nested_too_deep_is_no_type(deep: int) -> None:
    with pytest.raises(InvalidCallError) as refused:
        _declared({"type": "list[" * deep + "int" + "]" * deep}, same)

    assert refused.value.problems[0].type == "not_a_type"


def test_the_json_schema_tells_an_editor_how_a_type_is_written() -> None:
    schema = GraphInputRecord.model_json_schema()["properties"]["type"]["anyOf"][0]

    assert "Decimal" in schema["description"]
    assert "Series[str]" in schema["examples"]


def test_what_collects_from_a_subgraph_switched_off_is_skipped() -> None:
    inner = subgraph(
        "inner",
        {
            "inputs": {"x": {"type": "Series[int]"}},
            "nodes": {"whole": {"node": "whole", "inputs": {"value": {"graph_input": "x"}}}},
            "outputs": {"whole": {"node": "whole", "output": "result"}},
        },
        title="Inner",
        description="For a test.",
    )
    record = make_graph(inner, total)
    off = record.nodes["inner"].model_copy(update={"off": True})
    graph = Graph.compile(
        record.model_copy(update={"nodes": {**record.nodes, "inner": off}}),
        registry_of(whole, total, inner),
    )

    run = graph.run_sync()

    assert run.status == "complete"
    assert run.outputs == {"result": None}


@pytest.mark.parametrize("way", ["caller", "constant", "edge"])
def test_a_subgraph_called_per_item_pairs_a_whole_list_with_what_was_made_of_it(way: str) -> None:
    @node("names", title="Names", description="For a test.")
    def names() -> Series[str]:
        return ["ann", "bo"]

    @node("scores", title="Scores", description="For a test.")
    def scores() -> Series[int | None]:
        return [1, None, 3]

    @node("greet", title="Greet", description="For a test.")
    def greet(name: str, score: int) -> str:
        return f"{name}{score}"

    @node("paired", title="Paired", description="For a test.")
    def paired(scores: Series[int], texts: Series[str]) -> str:
        return " ".join(f"{score}:{text}" for score, text in zip(scores, texts, strict=True))

    inner = subgraph(
        "each",
        {
            "inputs": {"name": {}, "scores": {"type": "Series[int | None]"}},
            "nodes": {
                "greet": {
                    "node": "greet",
                    "inputs": {"name": {"graph_input": "name"}, "score": {"graph_input": "scores"}},
                },
                "paired": {
                    "node": "paired",
                    "inputs": {
                        "scores": {"graph_input": "scores"},
                        "texts": {"sources": [{"node": "greet", "output": "result"}]},
                    },
                },
            },
            "outputs": {"paired": {"node": "paired", "output": "result"}},
        },
        title="Each",
        description="For a test.",
    )
    given: dict[str, Any] = {
        "caller": {"graph_input": "scores"},
        "constant": {"constant": [1, None, 3]},
        "edge": {"sources": [{"node": "scores", "output": "result"}]},
    }
    graph = Graph.compile(
        {
            "inputs": {"scores": {"type": "Series[int | None]"}},
            "nodes": {
                "names": {"node": "names"},
                "scores": {"node": "scores"},
                "each": {
                    "node": "each",
                    "inputs": {
                        "name": {"sources": [{"node": "names", "output": "result"}]},
                        "scores": given[way],
                    },
                },
            },
            "outputs": {"paired": {"node": "each", "output": "paired"}},
        },
        registry_of(names, scores, greet, paired, inner),
    )

    assert graph.problems == []
    run = graph.run_sync({"scores": [1, None, 3]})
    assert run.outputs == {"paired": ["1:ann1 3:ann3", "1:bo1 3:bo3"]}


def test_a_branch_inside_a_subgraph_that_reads_a_list_that_may_be_none_is_not_required() -> None:
    @node("maybe", title="Maybe", description="For a test.")
    def maybe() -> Series[int] | None:
        return None

    @node("numbers", title="Numbers", description="For a test.")
    def numbers() -> Series[int]:
        return [1, 2]

    @node(
        "way",
        title="Way",
        description="For a test.",
        compute_outputs=lambda: {"p": (int, SKIPPED), "q": (int, SKIPPED)},
    )
    def way(value: Series[int | None]) -> dict[str, Any]:
        return {"p": 1}

    inner = subgraph(
        "inner",
        {
            "inputs": {"one": {}, "list": {}},
            "nodes": {
                "whole": {"node": "whole", "inputs": {"value": {"graph_input": "one"}}},
                "way": {"node": "way", "inputs": {"value": {"graph_input": "list"}}},
            },
            "outputs": {
                "whole": {"node": "whole", "output": "result"},
                "p": {"node": "way", "output": "p"},
            },
        },
        title="Inner",
        description="For a test.",
    )
    graph = Graph.compile(
        make_graph(
            maybe,
            numbers,
            inner,
            edges=[("numbers.result", "inner.one"), ("maybe.result", "inner.list")],
        ),
        registry_of(maybe, numbers, whole, way, inner),
    )

    assert graph.problems == []
    assert not graph.outputs["p"].required
    assert graph.run_sync().outputs["p"] is None


@pytest.mark.parametrize("from_a_node", [False, True])
def test_a_list_whose_items_only_a_switched_off_node_reads_is_not_limited(
    from_a_node: bool,
) -> None:
    @node("list", title="List", description="For a test.")
    def returned(value: Series[int]) -> Series[int]:
        return value

    source = (
        {"sources": [{"node": "list", "output": "result"}]} if from_a_node else {"graph_input": "x"}
    )
    graph = Graph.compile(
        {
            "inputs": {"x": {"type": "Series[int]"}},
            "nodes": {
                "list": {"node": "list", "inputs": {"value": {"graph_input": "x"}}},
                "off": {"node": "whole", "inputs": {"value": source}, "off": True},
                "after": {
                    "node": "whole",
                    "inputs": {"value": {"sources": [{"node": "off", "output": "result"}]}},
                },
            },
        },
        registry_of(returned, whole),
    )

    assert graph.run_sync({"x": [1, 2, 3]}, max_items=2).status == "complete"
