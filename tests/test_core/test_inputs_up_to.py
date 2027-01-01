"""Tests for ``graph.inputs_up_to``: the graph inputs that a run up to some nodes takes.

An editor shows these fields for the node a person is about to run. They go by the rule ``up_to=`` goes by, so a value
for each that is required is enough for ``graph.with_inputs(..., up_to=)``.
"""

from collections.abc import Callable, Collection, Iterator
from random import Random
from typing import Any

import pytest
from conductor import Graph, InvalidCallError, NodeRegistry, Series, subgraph


def _registry() -> NodeRegistry[None]:
    registry: NodeRegistry[None] = NodeRegistry()

    @registry.node("one", title="One", description="For a test.")
    def one(text: str) -> str:
        return text

    @registry.node("two", title="Two", description="For a test.")
    def two(first: str = "-", second: str = "-") -> str:
        return first + second

    @registry.node("double", title="Double", description="For a test.")
    def double(number: int) -> int:
        return 2 * number

    @registry.node("lines", title="Lines", description="For a test.")
    def lines(text: str) -> Series[str]:
        return text.split()

    pair = {
        "inputs": {"left": {}, "right": {}, "unread": {}},
        "nodes": {
            "l": _node("one", text=_given("left")),
            "r": _node("one", text=_given("right")),
            "u": _node("one", text=_given("unread")),
        },
        "outputs": {
            "left": {"node": "l", "output": "result"},
            "right": {"node": "r", "output": "result"},
        },
    }
    registry.add(subgraph("pair", pair, title="Pair", description="For a test."))
    # its input ``right`` reaches only a node switched off, two subgraphs down
    nested = {
        "inputs": {"left": {}, "right": {}},
        "nodes": {
            "p": _node("pair", left=_given("left"), right=_given("right"), unread=_given("left")),
            "q": _node("pair", left=_from("p.right"), right=_from("p.right"), unread=_given("left"))
            | {"off": True},
        },
        "outputs": {
            "left": {"node": "p", "output": "left"},
            "right": {"node": "p", "output": "right"},
        },
    }
    registry.add(subgraph("nested", nested, title="Nested", description="For a test."))
    return registry


def _given(name: str) -> dict[str, str]:
    return {"graph_input": name}


def _from(*places: str) -> dict[str, Any]:
    """Returns the entry of an input wired to ``places``, such as ``"fetch.result"``."""
    pairs = [place.split(".") for place in places]
    return {"sources": [{"node": node, "output": output} for node, output in pairs]}


def _node(name: str, **inputs: Any) -> dict[str, Any]:
    return {"node": name, "inputs": inputs}


def _graph(nodes: dict[str, Any], **inputs: dict[str, Any]) -> Graph[None]:
    """Compiles a graph of ``nodes``. It declares each graph input they take, with what ``inputs`` says of one."""
    taken = {
        entry["graph_input"]
        for node in nodes.values()
        for entry in node["inputs"].values()
        if "graph_input" in entry
    }
    record = {"inputs": dict.fromkeys(taken, {}) | inputs, "nodes": nodes}
    return Graph.compile(record, _registry())


def _names(graph: Graph[None], *up_to: str) -> list[str]:
    return list(graph.inputs_up_to(up_to))


def _refused(call: Callable[[], object]) -> list[tuple[str, tuple[Any, ...]]]:
    with pytest.raises(InvalidCallError) as refused:
        call()
    return [(problem.type, problem.loc) for problem in refused.value.problems]


def test_it_has_what_the_named_nodes_and_those_they_read_take() -> None:
    graph = _graph(
        {
            "fetch": _node("one", text=_given("url")),
            "answer": _node("two", first=_from("fetch.result"), second=_given("question")),
            "mail": _node("two", first=_from("answer.result"), second=_given("address")),
        }
    )

    assert _names(graph, "fetch") == ["url"]
    assert _names(graph, "answer") == ["url", "question"]
    assert _names(graph, "mail") == ["url", "question", "address"]
    assert _names(graph) == []


def test_an_input_with_a_default_is_there_and_need_not_be_given() -> None:
    graph = _graph(
        {"a": _node("two", first=_given("text"), second=_given("mark"))}, mark={"default": "!"}
    )

    fields = graph.inputs_up_to(["a"])
    assert {name: port.required for name, port in fields.items()} == {"text": True, "mark": False}
    assert graph.run_sync({"text": "x"}, up_to=["a"]).results["a"] == {"result": "x!"}


def test_the_order_and_the_descriptions_are_those_of_inputs() -> None:
    """Neither the record's order nor that of the ids decides it."""
    graph = _graph(
        {
            "z": _node("one", text=_given("last")),
            "b": _node("two", second=_given("y"), first=_given("x")),
            "a": _node("one", text=_from("b.result")),
            "other": _node("one", text=_given("outside")),
        },
        last={"title": "Last", "description": "Comes last.", "display": {"row": 3}},
        x={"default": "d"},
    )

    fields = graph.inputs_up_to(["z", "a"])
    assert list(fields.items()) == [(k, v) for k, v in graph.inputs.items() if k != "outside"]
    assert fields["last"].title == "Last" and fields["last"].display == {"row": 3}


def test_the_mapping_is_read_only() -> None:
    graph = _graph({"a": _node("one", text=_given("text"))})

    for fields in (graph.inputs_up_to(["a"]), graph.inputs_up_to(None)):
        with pytest.raises(TypeError):
            fields["more"] = fields["text"]  # type: ignore[index]
    assert list(graph.inputs) == ["text"]


def test_a_node_switched_off_takes_nothing_named_or_on_the_way() -> None:
    graph = _graph(
        {
            "before": _node("one", text=_given("x")),
            "off": _node("two", first=_from("before.result"), second=_given("y")) | {"off": True},
            "after": _node("two", first=_from("off.result"), second=_given("z")),
        }
    )

    assert _names(graph, "off") == []
    assert _names(graph, "after") == ["z"]
    assert _names(graph, "before", "after") == ["x", "z"]


def test_a_node_switched_off_inside_a_loop_needs_the_list_it_runs_per_item_of() -> None:
    graph = _graph(
        {
            "lines": _node("lines", text=_given("x")),
            "off": _node("two", first=_from("lines.result"), second=_given("y")) | {"off": True},
        },
    )

    assert _names(graph, "off") == ["x"]
    assert _refused(lambda: graph.with_inputs(up_to=["off"])) == [
        ("missing_input", ("inputs", "x"))
    ]


@pytest.mark.parametrize("name", ["pair", "nested"])
def test_only_the_part_of_a_subgraph_that_is_read_takes_its_inputs(name: str) -> None:
    more = {"unread": _given("u")} if name == "pair" else {}
    graph = _graph(
        {
            "s": _node(name, left=_given("l"), right=_given("r"), **more),
            "reads": _node("one", text=_from("s.left")),
        }
    )

    assert _names(graph, "reads") == ["l"]
    assert _names(graph, "s") == list(graph.inputs)
    assert graph.with_inputs({"l": "x"}, up_to=["reads"]).status == "ready"


# -- a graph with problems ----------------------------------------------------------------------------------------


def test_a_problem_elsewhere_changes_nothing() -> None:
    graph = _graph(
        {
            "a": _node("one", text=_given("text")),
            "broken": _node("double", number=_given("n")),
            "unwired": _node("one"),
        },
        n={"default": "three"},
        spare={},
    )

    assert not graph.is_runnable
    assert _names(graph, "a") == ["text"]
    assert graph.run_sync({"text": "x"}, up_to=["a"]).results["a"] == {"result": "x"}


def test_a_node_that_cant_be_called_takes_what_its_record_names_and_those_it_reads_take() -> None:
    graph = _graph(
        {
            "fetch": _node("one", text=_given("url")),
            "s": _node("pair", left=_given("l"), right=_given("r"), unread=_given("u")),
            "broken": _node(
                "two", first=_from("fetch.result"), second=_given("q"), gone=_from("s.left")
            ),
            "after": _node("two", first=_from("broken.result"), second=_given("z")),
            "other_part": _node("two", first=_from("s.right"), gone=_given("q")),
            "beside": _node("one", text=_given("outside")),
        }
    )

    assert _refused(lambda: graph.with_inputs(up_to=["after"])) == [
        ("unknown_input", ("nodes", "broken", "inputs", "gone"))
    ]
    assert set(_names(graph, "broken")) == {"url", "l", "q"}
    assert set(_names(graph, "after")) == {"url", "l", "q", "z"}
    assert set(_names(graph, "other_part")) == {"r", "q"}


def test_a_subgraph_that_cant_be_called_takes_all_its_inputs_whichever_output_is_read() -> None:
    def names(**broken: Any) -> set[str]:
        graph = _graph(
            {
                "z": _node("one", text=_given("z"), **broken),
                "s": _node("pair", left=_given("l"), right=_from("z.result"), unread=_given("u")),
                "reads": _node("one", text=_from("s.left")),
            }
        )
        return set(_names(graph, "reads"))

    assert names() == {"l"}
    assert names(gone=_given("z")) == {"l", "u", "z"}


def test_a_node_switched_off_in_a_loop_takes_nothing_once_it_cant_be_called() -> None:
    def names(**broken: Any) -> list[str]:
        off = _node("one", text=_from("lines.result"), **broken) | {"off": True}
        return _names(_graph({"lines": _node("lines", text=_given("x")), "off": off}), "off")

    assert names() == ["x"]
    assert names(gone=_given("x")) == []


def test_edges_to_what_isnt_there_lead_nowhere() -> None:
    graph = _graph(
        {
            "fetch": _node("one", text=_given("url")),
            "s": _node("pair", left=_given("l"), right=_given("r"), unread=_given("u")),
            "no_node": _node("two", first=_from("gone.result"), second=_given("a")),
            "no_output": _node("two", first=_from("fetch.gone"), second=_given("b")),
            "no_part": _node("two", first=_from("s.gone"), second=_given("c")),
        }
    )

    assert _names(graph, "no_node") == ["a"]
    assert set(_names(graph, "no_output")) == {"url", "b"}
    assert _names(graph, "no_part") == ["c"]


def test_a_node_switched_off_that_cant_be_called_takes_nothing_either() -> None:
    graph = _graph(
        {
            "before": _node("one", text=_given("x")),
            "off": _node("two", first=_from("before.result"), second=_given("y"), gone=_given("y"))
            | {"off": True},
            "after": _node("two", first=_from("off.result"), second=_given("z")),
        }
    )

    assert not graph.is_runnable
    assert _names(graph, "off") == []
    assert _names(graph, "after") == ["z"]


def test_every_node_on_a_cycle_takes_what_the_cycle_does() -> None:
    graph = _graph(
        {
            "a": _node("two", first=_from("b.result"), second=_given("x")),
            "b": _node("two", first=_from("a.result"), second=_given("y")),
            "self": _node("two", first=_from("self.result"), second=_given("z")),
        }
    )

    assert {problem.type for problem in graph.problems} == {"cycle"}
    assert set(_names(graph, "a")) == set(_names(graph, "b")) == {"x", "y"}
    assert _names(graph, "self") == ["z"]


def test_an_input_with_no_type_for_now_isnt_there_as_it_isnt_in_inputs() -> None:
    graph = _graph(
        {
            "gone": _node("no-such-node", text=_given("untyped"), more=_given("text")),
            "a": _node("one", text=_given("text")),
        }
    )

    assert list(graph.inputs) == ["text"]
    assert _names(graph, "gone") == ["text"]


# -- what up_to= takes --------------------------------------------------------------------------------------------


def test_none_is_all_of_the_graph_and_an_iterator_is_read_once() -> None:
    graph = _graph(
        {
            "a": _node("one", text=_given("x")),
            "b": _node("one", text=_given("y")),
            "c": _node("one"),
        }
    )

    assert graph.inputs_up_to(None) == graph.inputs
    given: list[Collection[str] | Iterator[str]] = [("b",), {"b"}, iter(["b"]), {"b": 1}.keys()]
    for up_to in given:
        assert list(graph.inputs_up_to(up_to)) == ["y"]  # type: ignore[arg-type]


@pytest.mark.parametrize("up_to", ["a", 3, {"a": 1}, [1], ["a", "gone", "s/l"]])
def test_it_refuses_what_up_to_refuses_in_the_same_way(up_to: Any) -> None:
    """Only the function named differs."""
    graph = _graph(
        {
            "a": _node("one", text=_given("x")),
            "s": _node("pair", left=_given("x"), right=_given("x"), unread=_given("x")),
        }
    )
    refusals = []
    for call in (lambda: graph.inputs_up_to(up_to), lambda: graph.with_inputs(up_to=up_to)):
        with pytest.raises(InvalidCallError) as refused:
            call()
        refusals.append(refused.value.problems)

    ours, theirs = refusals
    assert [(p.type, p.loc) for p in ours] == [(p.type, p.loc) for p in theirs]
    if isinstance(up_to, list) and "gone" in up_to:
        assert [(p.type, p.loc, p.ctx) for p in ours] == [
            ("node_not_in_graph", ("up_to", index), {"node_id": id})
            for index, id in ((1, "gone"), (2, "s/l"))
        ]
        return
    (problem,), (other,) = ours, theirs
    assert (problem.type, problem.loc) == ("invalid_argument", ("up_to",))
    assert problem.ctx == {**other.ctx, "function": "graph.inputs_up_to"}


# -- against up_to= itself ----------------------------------------------------------------------------------------


def _random_graph(random: Random) -> Graph[None]:
    """Returns a graph of up to eight nodes: some switched off, some subgraphs, and in many a node with a problem."""
    nodes: dict[str, Any] = {}
    for id in [f"n{number}" for number in range(random.randint(2, 8))]:
        kind = random.choice(["two", "two", "pair", "nested"])
        ports = {"two": ("first", "second"), "pair": ("left", "right", "unread")}
        inputs: dict[str, Any] = {}
        for port in ports.get(kind, ("left", "right")):
            above = random.choice([None, *nodes])
            if above is None:
                inputs[port] = _given(f"g{random.randrange(5)}")
            else:
                output = (
                    "result" if nodes[above]["node"] == "two" else random.choice(["left", "right"])
                )
                inputs[port] = _from(f"{above}.{output}")
        if random.random() < 0.1:
            inputs["gone"] = _given("g0")
        nodes[id] = _node(kind, **inputs) | {"off": random.random() < 0.15}
    return _graph(nodes, g1={"default": "d"})


def test_a_value_for_each_required_one_is_what_up_to_asks_for() -> None:
    random = Random(48)
    pressed = refused = 0
    for _ in range(300):
        graph = _random_graph(random)
        nodes = list(graph.record.nodes)
        up_to = random.sample(nodes, random.randint(1, 2))
        fields = graph.inputs_up_to(up_to)
        required = {name: "x" for name, port in fields.items() if port.required}
        if problems := _problems_up_to(graph, up_to):
            refused += 1
            assert "missing_input" not in problems
            continue
        pressed += 1
        assert graph.with_inputs(required, up_to=up_to).status == "ready"
        for name in required:
            rest = {other: "x" for other in required if other != name}
            assert _refused(lambda rest=rest: graph.with_inputs(rest, up_to=up_to)) == [
                ("missing_input", ("inputs", name))
            ]
    assert pressed > 100 and refused > 20


def _problems_up_to(graph: Graph[None], up_to: list[str]) -> list[str]:
    """Returns the kinds of problem ``up_to=`` refuses when every graph input has a value."""
    try:
        graph.with_inputs(dict.fromkeys(graph.inputs, "x"), up_to=up_to)
    except InvalidCallError as refused:
        return [problem.type for problem in refused.problems]
    return []
