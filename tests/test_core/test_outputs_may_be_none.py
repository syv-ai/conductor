"""Tests that ``graph.outputs`` says which outputs of a complete run may be ``None`` or skipped.

A node isn't called when an input whose type doesn't take ``None`` gets it, and its outputs are then ``None``. So an
output typed ``int`` may be ``None`` on a run, because of a node upstream. ``graph.outputs`` describes such an output
as one typed ``int | None``. An output may also be missing because a run took another branch, and is described as one
that may be skipped.

The sample nodes return ``None`` for 0: ``find`` in place of a number, ``find-list`` in place of a list, and so on.
``double`` takes an ``int``, so it isn't called for a ``None``. Most tests compile a graph, look at a description, and
run the graph to see the ``None`` it speaks of.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from random import Random
from typing import Annotated, Any, Literal, TypedDict, cast

import pytest
from conductor import (
    SKIPPED,
    Ask,
    Graph,
    GraphRecord,
    NodeRegistry,
    Param,
    PortDescription,
    Series,
    Table,
    make_graph,
    subgraph,
)
from pydantic import MISSING, BeforeValidator, WithJsonSchema

REGISTRY = NodeRegistry()


def _node(node_id: str, **declared: Any) -> Any:
    return REGISTRY.node(node_id, title=node_id, description=node_id, **declared)


class Row(TypedDict):
    sure: int
    maybe: int | None


@dataclass
class Way:
    even: int = SKIPPED
    odd: int = SKIPPED
    seen: int = 0


@_node("find")
def find(n: int) -> int | None:
    return n or None


@_node("anything")
def anything(n: int) -> Any:
    return n or None


@_node("double")
def double(n: int) -> int:
    return n * 2


@_node("size")
def size(n: Annotated[int, Param(ge=0)]) -> Annotated[int, Param(ge=0, title="Size")]:
    return n


@_node("letter")
def letter(n: int) -> Literal["a", "b"]:
    return "a" if n % 2 else "b"


@_node("zero-if-none")
def zero_if_none(n: int | None) -> int:
    return n or 0


@_node("add")
def add(n: int, m: int) -> int:
    return n + m


@_node("same")
def same[T](value: T) -> T:
    return value


@_node("row")
def row(n: int) -> Row:
    return {"sure": n, "maybe": n or None}


@_node("route")
def route(n: int) -> Way:
    return Way(odd=n, seen=n) if n % 2 else Way(even=n, seen=n)


@dataclass
class Third:
    low: int = SKIPPED
    middle: int = SKIPPED
    high: int = SKIPPED


@_node("thirds")
def thirds(n: int) -> Third:
    if n % 3 == 0:
        return Third(low=n)
    return Third(middle=n) if n % 3 == 1 else Third(high=n)


@dataclass
class OneWay:
    only: int = SKIPPED


@_node("maybe-one")
def maybe_one(n: int) -> OneWay:
    return OneWay(only=n) if n > 4 else OneWay()


@_node("zero-for-none")
def zero_for_none(
    n: int,
) -> Annotated[int, BeforeValidator(lambda value: 0 if value is None else value)]:
    return n


@_node("zeros-for-none")
def zeros_for_none(
    n: int,
) -> Series[Annotated[int, BeforeValidator(lambda value: 0 if value is None else value)]]:
    return list(range(n))


@_node("no-way")
def no_way(n: int) -> Way:
    return Way()


@_node("numbers")
def numbers(n: int) -> Series[int]:
    return list(range(n))


@_node("find-list")
def find_list(n: int) -> Series[int] | None:
    return list(range(n)) or None


@_node("gaps")
def gaps(n: int) -> Series[int | None]:
    return [i or None for i in range(n)]


@_node("rows")
def rows(n: int) -> Series[Row]:
    return [{"sure": i, "maybe": i or None} for i in range(n)]


@_node("total")
def total(values: Series[int]) -> int:
    return sum(values)


@_node("places")
def places(values: Series[int | None]) -> int:
    return len(values)


@_node("total-or-none")
def total_or_none(values: Series[int] | None) -> int:
    return sum(values or [])


@_node("height")
def height(table: Table[Row]) -> int:
    return table.height


@_node("ask-number", asks=True)
def ask_number(n: int) -> int:
    raise Ask(f"Which number after {n}?")


def compile_wired(wired: dict[str, dict[str, str | list[str]]], /, *outputs: str) -> Graph[None]:
    """Compiles a graph. ``wired`` has each node as ``"id: definition"``, with a place per input, such as
    ``"f.result"``, or the name of a graph input."""
    nodes: dict[str, Any] = {}
    inputs: set[str] = set()
    for named, given in wired.items():
        node_id, _, definition = named.partition(": ")
        entries: dict[str, Any] = {}
        for name, sources in given.items():
            if isinstance(sources, str) and "." not in sources:
                inputs.add(sources)
                entries[name] = {"graph_input": sources}
                continue
            entries[name] = {
                "sources": [
                    _source(each) for each in ([sources] if isinstance(sources, str) else sources)
                ]
            }
        nodes[node_id] = {"node": definition, "version": 1, "inputs": entries}
    graph = Graph.compile(
        {
            "nodes": nodes,
            "inputs": {name: {} for name in inputs},
            "outputs": {place.replace(".", "_"): _source(place) for place in outputs},
        },
        REGISTRY,
    )
    assert graph.problems == []
    return graph


def _source(place: str) -> dict[str, str]:
    return dict(zip(("node", "output", "field"), place.split("."), strict=False))


def takes_null(port: PortDescription) -> set[int]:
    """Returns where the ``json_schema`` of ``port`` takes ``null``: 0 for the whole value, 1 for an item of its
    outermost list, and so on."""
    found: set[int] = set()
    level, schema = 0, cast("dict[str, Any] | None", port.json_schema)
    while schema is not None:
        members = schema.get("anyOf", [schema])
        if {"type": "null"} in members or {} in members:
            found.add(level)
        level, schema = (
            level + 1,
            next((each["items"] for each in members if "items" in each), None),
        )
    return found


def said(port: PortDescription) -> tuple[bool, object, set[int]]:
    """Returns what a description says of a missing value: ``required``, ``default``, and where the schema takes null."""
    return port.required, port.default, takes_null(port)


#: Never ``None``. May be ``None``, or so may the whole list. The list may be ``None``, and so may its items. A list whose
#: items may be. An output that may be skipped, and a list that may be, whose items may be ``None``.
NEVER = (True, MISSING, set[int]())
MAY_BE_NONE = (False, None, {0})
LIST_AND_ITEMS_MAY_BE_NONE = (False, None, {0, 1})
ITEMS_MAY_BE_NONE = (True, MISSING, {1})
MAY_BE_SKIPPED = (False, MISSING, {0})
LIST_MAY_BE_SKIPPED_ITEMS_NONE = (False, MISSING, {0, 1})

EVEN_AND_ODD: dict[str, dict[str, str | list[str]]] = {
    "f: find": {"n": "x"},
    "r: route": {"n": "f.result"},
}
ITEMS: dict[str, dict[str, str | list[str]]] = {"l: numbers": {"n": "x"}}
THIRDS: dict[str, dict[str, str | list[str]]] = {"r: thirds": {"n": "x"}}
#: ``high`` of the first node goes on to the two branches of a second.
TREE: dict[str, dict[str, str | list[str]]] = {**THIRDS, "again: route": {"n": "r.high"}}


@pytest.mark.parametrize(
    ("wired", "output", "expected", "x", "value"),
    [
        pytest.param({"d: double": {"n": "x"}}, "d.result", NEVER, 0, 0, id="nothing-upstream"),
        pytest.param({"f: find": {"n": "x"}}, "f.result", MAY_BE_NONE, 0, None, id="its-own-type"),
        pytest.param(
            {"f: find": {"n": "x"}, "d: double": {"n": "f.result"}},
            "d.result", MAY_BE_NONE, 0, None, id="left-out",
        ),
        pytest.param(
            {"f: anything": {"n": "x"}, "d: double": {"n": "f.result"}},
            "d.result", MAY_BE_NONE, 0, None, id="any-counts",
        ),
        pytest.param(
            {"f: find": {"n": "x"}, "a: double": {"n": "f.result"}, "b: same": {"value": "a.result"},
             "c: add": {"n": "x", "m": "b.result"}},
            "c.result", MAY_BE_NONE, 0, None, id="through-several-nodes",
        ),
        pytest.param(
            {"f: find": {"n": "x"}, "z: zero-if-none": {"n": "f.result"}, "d: double": {"n": "z.result"}},
            "d.result", NEVER, 0, 0, id="an-input-that-takes-none-ends-it",
        ),
        pytest.param(
            {"r: row": {"n": "x"}, "d: double": {"n": "r.result.maybe"}},
            "d.result", MAY_BE_NONE, 0, None, id="a-field-that-may-be-none",
        ),
        pytest.param(
            {"r: row": {"n": "x"}, "d: double": {"n": "r.result.sure"}},
            "d.result", NEVER, 0, 0, id="a-field-that-never-is",
        ),
        pytest.param(
            {"f: find": {"n": "x"}, "r: row": {"n": "f.result"}, "d: double": {"n": "r.result.sure"}},
            "d.result", MAY_BE_NONE, 0, None, id="a-field-of-what-was-not-made",
        ),
        pytest.param(EVEN_AND_ODD, "r.seen", MAY_BE_NONE, 0, None, id="beside-branches"),
        pytest.param(EVEN_AND_ODD, "r.even", MAY_BE_SKIPPED, 0, None, id="a-branch"),
        pytest.param(
            {**EVEN_AND_ODD, "m: double": {"n": ["r.even", "r.odd"]}},
            "m.result", MAY_BE_SKIPPED, 0, None, id="both-ways-skipped-for-a-none",
        ),
        pytest.param(
            {"r: route": {"n": "x"}, "m: double": {"n": ["r.even", "r.odd"]}},
            "m.result", NEVER, 0, 0, id="both-ways-joined",
        ),
        pytest.param(
            {"r: route": {"n": "x"}, "f: find": {"n": "r.even"}, "m: double": {"n": ["f.result", "r.odd"]}},
            "m.result", MAY_BE_NONE, 0, None, id="one-of-several-edges",
        ),
        pytest.param(
            {"r: route": {"n": "x"}, "f: find": {"n": "r.even"}, "d: double": {"n": "f.result"}},
            "d.result", MAY_BE_SKIPPED, 1, None, id="a-skip-wins",
        ),
        pytest.param(
            {**THIRDS, "m: double": {"n": ["r.low", "r.middle", "r.high"]}},
            "m.result", NEVER, 2, 4, id="every-branch-joined",
        ),
        pytest.param(
            {"r: route": {"n": "x"}, "o: maybe-one": {"n": "r.odd"}, "m: double": {"n": ["o.only", "r.even"]}},
            "m.result", MAY_BE_SKIPPED, 1, None, id="a-node-with-one-branch-may-take-none",
        ),
        pytest.param(
            {**ITEMS, "r: route": {"n": "l.result"}},
            "r.odd", ITEMS_MAY_BE_NONE, 2, [None, 1], id="a-branch-per-item-leaves-the-list-there",
        ),
        pytest.param(
            {"r: route": {"n": "x"}, "l: numbers": {"n": "r.odd"}, "d: double": {"n": "l.result"}},
            "d.result", MAY_BE_SKIPPED, 2, None, id="a-list-on-a-branch",
        ),
        pytest.param(
            {**ITEMS, "r: route": {"n": "x"}, "a: add": {"n": "l.result", "m": "r.odd"}},
            "a.result", LIST_MAY_BE_SKIPPED_ITEMS_NONE, 2, None, id="a-branch-that-every-item-reads",
        ),
        pytest.param(
            {**ITEMS, "f: find": {"n": "l.result"}, "z: zero-for-none": {"n": "f.result"}},
            "z.result", ITEMS_MAY_BE_NONE, 2, [None, 1], id="a-type-whose-check-takes-none",
        ),
        pytest.param(
            {**THIRDS, "m: double": {"n": ["r.low", "r.middle"]}},
            "m.result", MAY_BE_SKIPPED, 2, None, id="two-of-three-branches-joined",
        ),
        pytest.param(
            {**THIRDS, "m: double": {"n": ["r.low", "r.middle"]}, "d: double": {"n": "m.result"}},
            "d.result", MAY_BE_SKIPPED, 2, None, id="after-two-of-three",
        ),
        pytest.param(
            {**TREE, "m: double": {"n": ["r.low", "r.middle", "again.even", "again.odd"]}},
            "m.result", NEVER, 2, 4, id="branches-of-branches-joined",
        ),
        pytest.param(
            {**TREE, "m: double": {"n": ["r.low", "r.middle", "again.odd"]}},
            "m.result", MAY_BE_SKIPPED, 2, None, id="one-branch-of-a-branch-left-open",
        ),
        pytest.param(
            {**TREE, "j: double": {"n": ["again.even", "again.odd"]},
             "m: double": {"n": ["r.low", "r.middle", "j.result"]}},
            "m.result", NEVER, 2, 8, id="joined-in-two-steps",
        ),
        pytest.param(
            {**TREE, "o: double": {"n": "again.odd"}, "m: double": {"n": ["r.low", "r.middle", "o.result"]}},
            "m.result", MAY_BE_SKIPPED, 2, None, id="skipped-on-the-way-to-the-join",
        ),
        pytest.param(
            {**ITEMS, "r: thirds": {"n": "l.result"}, "m: double": {"n": ["r.low", "r.middle"]}},
            "m.result", ITEMS_MAY_BE_NONE, 3, [0, 2, None], id="two-of-three-per-item",
        ),
        pytest.param(
            {**ITEMS, "r: thirds": {"n": "l.result"}, "t: total": {"values": ["r.low", "r.middle"]}},
            "t.result", NEVER, 3, 1, id="collecting-two-of-three",
        ),
        pytest.param(
            {**THIRDS, "m: double": {"n": ["r.low", "r.middle"]}, "l: numbers": {"n": "n"},
             "a: add": {"n": "l.result", "m": "m.result"}, "t: total": {"values": "a.result"}},
            "t.result", MAY_BE_SKIPPED, 2, None, id="collecting-what-two-of-three-give-every-item",
        ),
        pytest.param(ITEMS, "l.result", NEVER, 0, [], id="a-list"),
        pytest.param({"l: gaps": {"n": "x"}}, "l.result", ITEMS_MAY_BE_NONE, 2, [None, 1], id="a-list-of-maybes"),
        pytest.param({"l: find-list": {"n": "x"}}, "l.result", MAY_BE_NONE, 0, None, id="a-list-or-none"),
        pytest.param(
            {"f: find": {"n": "x"}, "l: numbers": {"n": "f.result"}},
            "l.result", MAY_BE_NONE, 0, None, id="a-list-not-made",
        ),
        pytest.param(
            {**ITEMS, "f: find": {"n": "l.result"}}, "f.result", ITEMS_MAY_BE_NONE, 2, [None, 1],
            id="per-item",
        ),
        pytest.param(
            {**ITEMS, "f: find": {"n": "l.result"}, "d: double": {"n": "f.result"}},
            "d.result", ITEMS_MAY_BE_NONE, 2, [None, 2], id="left-out-per-item",
        ),
        pytest.param(
            {"l: find-list": {"n": "x"}, "d: double": {"n": "l.result"}},
            "d.result", MAY_BE_NONE, 0, None, id="no-list-to-loop-over",
        ),
        pytest.param(
            {"l: rows": {"n": "x"}, "d: double": {"n": "l.result.maybe"}},
            "d.result", ITEMS_MAY_BE_NONE, 2, [None, 2], id="a-field-per-item",
        ),
        pytest.param(
            {**ITEMS, "f: find": {"n": "l.result"}, "t: total": {"values": "f.result"}},
            "t.result", NEVER, 1, 0, id="collecting-leaves-items-out",
        ),
        pytest.param(
            {"l: rows": {"n": "x"}, "t: total": {"values": "l.result.maybe"}},
            "t.result", NEVER, 1, 0, id="collecting-a-field-leaves-items-out",
        ),
        pytest.param(
            {"l: find-list": {"n": "x"}, "t: total": {"values": "l.result"}},
            "t.result", MAY_BE_NONE, 0, None, id="collecting-no-list",
        ),
        pytest.param(
            {"l: find-list": {"n": "x"}, "t: total-or-none": {"values": "l.result"}},
            "t.result", NEVER, 0, 0, id="collecting-a-list-or-none",
        ),
        pytest.param(
            {"l: numbers": {"n": "n"}, "f: find": {"n": "x"}, "a: add": {"n": "l.result", "m": "f.result"},
             "t: total": {"values": "a.result"}},
            "t.result", MAY_BE_NONE, 0, None, id="collecting-what-every-item-lacks",
        ),
        pytest.param(
            {"l: numbers": {"n": "n"}, "f: find": {"n": "x"}, "a: add": {"n": "l.result", "m": "f.result"},
             "t: places": {"values": "a.result"}},
            "t.result", NEVER, 0, 3, id="collecting-with-places-kept",
        ),
        pytest.param(
            {"l: find-list": {"n": "x"}, "r: route": {"n": "l.result"}, "t: total": {"values": "r.odd"}},
            "t.result", MAY_BE_SKIPPED, 0, None, id="collecting-branches-of-no-list",
        ),
        pytest.param(
            {**ITEMS, "r: route": {"n": "l.result"}, "t: total": {"values": "r.odd"}},
            "t.result", NEVER, 1, 0, id="collecting-a-branch",
        ),
        pytest.param(
            {"l: rows": {"n": "x"}, "h: height": {"table": "l.result"}},
            "h.result", NEVER, 0, 0, id="collecting-rows",
        ),
        pytest.param(
            {"g: gaps": {"n": "x"}, "l: numbers": {"n": "g.result"}},
            "l.result", ITEMS_MAY_BE_NONE, 2, [None, [0]], id="a-list-inside-a-list-not-made",
        ),
    ],
)  # fmt: skip
def test_an_output_is_described_as_a_run_may_give_it(
    wired: dict[str, dict[str, str | list[str]]],
    output: str,
    expected: tuple[bool, object, bool],
    x: int,
    value: object,
):
    """The schema says where ``None`` may be, and ``required`` and ``default`` whether the whole may be missing.

    A run with the graph input ``x`` shows the value in question.
    """
    graph = compile_wired(wired, output)
    ((name, described),) = graph.outputs.items()
    assert said(described) == expected
    assert graph.describe().outputs == graph.outputs
    inputs = {"x": x, "n": 3} if "n" in graph.inputs else {"x": x}
    assert graph.run_sync(inputs).outputs == {name: value}


def test_an_output_that_may_be_none_is_described_as_one_of_its_type_or_none():
    """An ``int`` whose node may be left out has the description of an ``int | None``, but for its own title and
    limits, which stay. The type's id is the same, as it is for the two types."""
    graph = compile_wired(
        {"f: find": {"n": "x"}, "d: double": {"n": "f.result"}, "s: size": {"n": "f.result"}},
        "f.result",
        "d.result",
        "s.result",
    )
    own_type, left_out, limited = graph.outputs.values()
    assert left_out == own_type.model_copy(update={"name": "d_result"})
    assert json.loads(left_out.model_dump_json())["default"] is None
    assert (limited.title, limited.type) == ("Size", "int")
    assert limited.json_schema == {"anyOf": [{"type": "integer", "minimum": 0}, {"type": "null"}]}


def test_a_type_that_makes_something_else_of_none_gives_no_none():
    """The check of ``zero-for-none``'s output takes ``None`` and gives 0, so the node never gives ``None`` itself."""
    graph = compile_wired(
        {
            "z: zero-for-none": {"n": "x"},
            "l: zeros-for-none": {"n": "x"},
            "d: double": {"n": "l.result"},
        },
        "z.result",
        "d.result",
    )
    assert [said(port) for port in graph.outputs.values()] == [NEVER, NEVER]


@pytest.mark.parametrize(
    ("written", "takes"),
    [
        ({"type": ["integer", "null"]}, True),
        ({"enum": [1, None]}, True),
        ({"not": {"type": "null"}}, False),
        ({"if": {"type": "null"}, "then": False}, False),
        ({"oneOf": [{"type": "integer"}, {"type": "null"}]}, True),
        ({"oneOf": [{"type": "null"}, {}]}, False),
    ],
)
def test_a_schema_a_host_writes_gets_null_unless_it_surely_takes_it(
    written: dict[str, Any], takes: bool
):
    """A schema that takes ``null`` stays as written. One that doesn't, or may not, gets it beside it, which does no
    harm where it wasn't needed."""

    def own(n: int) -> int:
        return n

    own.__annotations__["return"] = Annotated[int, WithJsonSchema(written)]
    registry = NodeRegistry()
    node = registry.node("own", title="Own", description="For a test.")(own)
    registry.add(find)
    graph = Graph.compile(make_graph(find, node), registry)
    (port,) = graph.outputs.values()
    expected = written if takes else {"anyOf": [*written.get("anyOf", [written]), {"type": "null"}]}
    assert port.json_schema == expected


def test_joining_every_branch_is_required_though_a_call_may_take_none():
    """No type says that a call may give none of its node's branches a value, and an if and an else is the common
    shape, so what joins them is described as always there. The reference names the exception beside the promise."""
    graph = compile_wired(
        {"r: no-way": {"n": "x"}, "m: double": {"n": ["r.even", "r.odd"]}}, "m.result"
    )
    assert said(graph.outputs["m_result"]) == NEVER
    assert graph.run_sync({"x": 1}).outputs == {"m_result": None}


def test_an_output_with_choices_that_may_be_none_may_be_missing_too():
    """A question whose type has choices must be answered, ``None`` or not. A graph's output asks no one anything, so
    ``required`` says of it what it says of every other: whether a run may give ``None``."""
    graph = compile_wired({"f: find": {"n": "x"}, "l: letter": {"n": "f.result"}}, "l.result")
    described = graph.outputs["l_result"]
    assert said(described) == MAY_BE_NONE
    assert [choice.id for choice in described.choices or ()] == ["a", "b"]
    assert graph.run_sync({"x": 0}).outputs == {"l_result": None}


def _add_subgraph(node_id: str, graph: Graph[None]) -> None:
    REGISTRY.add(subgraph(node_id, graph.record, title=node_id, description=node_id))


_add_subgraph("doubled", compile_wired({"d: double": {"n": "n"}}, "d.result"))
_add_subgraph(
    "found", compile_wired({"f: find": {"n": "n"}, "d: double": {"n": "f.result"}}, "d.result")
)
_add_subgraph("filled", compile_wired({"z: zero-if-none": {"n": "n"}}, "z.result"))
_add_subgraph("two-ways", compile_wired(
    {"r: route": {"n": "n"}, "e: double": {"n": ["r.even", "r.odd"]}, "o: double": {"n": "m"}},
    "e.result", "o.result",
))  # fmt: skip
_add_subgraph("doubled-list", compile_wired(
    {"l: find-list": {"n": "n"}, "a: add": {"n": "l.result", "m": "m"}}, "a.result"
))  # fmt: skip
_add_subgraph("two-of-three", compile_wired(
    {"r: thirds": {"n": "n"}, "m: double": {"n": ["r.low", "r.middle"]}}, "m.result"
))  # fmt: skip
_add_subgraph("around", compile_wired({"in: doubled": {"n": "n"}}, "in.d_result"))


@pytest.mark.parametrize(
    ("node", "source", "output", "expected", "value"),
    [
        ("doubled", "f.result", "d_result", MAY_BE_NONE, None),
        ("doubled", "x", "d_result", NEVER, 0),
        ("around", "f.result", "in_d_result", MAY_BE_NONE, None),
        ("around", "x", "in_d_result", NEVER, 0),
        ("found", "x", "d_result", MAY_BE_NONE, None),
        ("filled", "f.result", "z_result", NEVER, 0),
    ],
)
def test_a_none_goes_into_a_subgraph_and_out_of_it(
    node: str, source: str, output: str, expected: tuple[bool, object, bool], value: object
):
    """A subgraph node's output may be ``None`` for a ``None`` made inside, or for one its input gets from outside."""
    graph = compile_wired({"f: find": {"n": "x"}, f"s: {node}": {"n": source}}, f"s.{output}")
    assert said(graph.outputs[f"s_{output}"]) == expected
    assert graph.run_sync({"x": 0}).outputs == {f"s_{output}": value}


def test_only_what_reads_the_input_inside_may_be_none():
    """``two-ways`` reads ``n`` for one output and ``m`` for the other. A ``None`` into ``n`` skips the first, which
    joins both ways of a node that takes neither, and leaves the second as it is."""
    graph = compile_wired(
        {"f: find": {"n": "x"}, "s: two-ways": {"n": "f.result", "m": "x"}},
        "s.e_result",
        "s.o_result",
    )
    assert said(graph.outputs["s_e_result"]) == MAY_BE_SKIPPED
    assert said(graph.outputs["s_o_result"]) == NEVER
    assert graph.run_sync({"x": 0}).outputs == {"s_e_result": None, "s_o_result": 0}


def test_an_output_of_a_subgraph_is_skipped_only_with_an_input_it_reads():
    """``two-ways`` reads ``m`` for its second output alone, so a branch into ``n`` leaves that one be."""
    graph = compile_wired(
        {**THIRDS, "s: two-ways": {"n": "r.low", "m": "x"}}, "s.e_result", "s.o_result"
    )
    assert said(graph.outputs["s_e_result"]) == MAY_BE_SKIPPED
    assert said(graph.outputs["s_o_result"]) == NEVER
    assert graph.run_sync({"x": 1}).outputs == {"s_e_result": None, "s_o_result": 2}


def test_two_of_three_branches_joined_inside_a_subgraph_may_be_skipped():
    """The way left open inside shows on the subgraph node, in its palette entry and in the graph around it."""
    graph = compile_wired(
        {"s: two-of-three": {"n": "x"}, "d: double": {"n": "s.m_result"}}, "d.result"
    )
    (port,) = graph.describe().nodes["s"].outputs.values()
    assert (said(port), said(graph.outputs["d_result"])) == (MAY_BE_SKIPPED, MAY_BE_SKIPPED)
    assert graph.run_sync({"x": 2}).outputs == {"d_result": None}


def test_a_loop_inside_a_subgraph_says_whether_the_list_or_its_items_may_be_none():
    """The list is made inside, from ``n``, and every item is left out for a ``None`` into ``m``."""
    graph = compile_wired(
        {"f: find": {"n": "x"}, "s: doubled-list": {"n": "n", "m": "f.result"},
         "t: total": {"values": "s.a_result"}, "p: total": {"values": "own.result"},
         "own: numbers": {"n": "n"}},
        "s.a_result", "t.result", "p.result",
    )  # fmt: skip
    outputs = graph.outputs
    assert said(outputs["s_a_result"]) == LIST_AND_ITEMS_MAY_BE_NONE
    assert (said(outputs["t_result"]), said(outputs["p_result"])) == (MAY_BE_NONE, NEVER)
    assert graph.run_sync({"x": 0, "n": 2}).outputs["s_a_result"] == [None, None]
    assert graph.run_sync({"x": 1, "n": 0}).outputs["s_a_result"] is None


def test_a_subgraph_in_a_loop_leaves_out_per_item():
    """The subgraph node is called per item, so a ``None`` inside it is one item's, and collecting leaves it out."""
    graph = compile_wired(
        {**ITEMS, "s: found": {"n": "l.result"}, "t: total": {"values": "s.d_result"}},
        "s.d_result", "t.result",
    )  # fmt: skip
    per_item, collected = graph.outputs.values()
    assert (said(per_item), said(collected)) == (ITEMS_MAY_BE_NONE, NEVER)
    assert graph.run_sync({"x": 2}).outputs == {"s_d_result": [None, 2], "t_result": 2}


def test_a_nodes_own_ports_say_what_a_call_of_it_gives():
    """A graph's outputs say what a run gives. A node's say what one call gives, in ``graph.describe().nodes`` as in
    the palette, so ``double`` is an ``int`` though it may be left out here. A subgraph's are its graph's outputs, so
    ``found`` says what is left out inside it, and ``doubled`` nothing of what its input gets here."""
    graph = compile_wired(
        {"f: find": {"n": "x"}, "d: double": {"n": "f.result"}, "in: found": {"n": "x"},
         "out: doubled": {"n": "f.result"}},
        "d.result", "in.d_result", "out.d_result",
    )  # fmt: skip
    palette = REGISTRY.describe().nodes
    nodes = graph.describe().nodes
    assert [said(port) for port in graph.outputs.values()] == [MAY_BE_NONE] * 3
    for node_id, expected in {"d": NEVER, "in": MAY_BE_NONE, "out": NEVER}.items():
        (port,) = nodes[node_id].outputs.values()
        assert said(port) == expected
        assert nodes[node_id].outputs == palette[nodes[node_id].node].outputs


def test_a_question_asks_for_the_type_itself():
    """A question is about the answer, which is an ``int``. That the node may be left out changes only what the graph
    gives."""
    graph = compile_wired({"f: find": {"n": "x"}, "q: ask-number": {"n": "f.result"}}, "q.result")
    (waiting,) = graph.run_sync({"x": 1}).waiting
    assert said(waiting.questions[0]) == NEVER
    assert said(graph.outputs["q_result"]) == MAY_BE_NONE


def test_a_graph_with_a_problem_is_described_all_the_same():
    """An input with a problem gets nothing, so it makes no output ``None``."""
    record = make_graph(("d", double), ("f", find), edges=[("f.nope", "d.n")])
    graph = Graph.compile(record, REGISTRY)
    assert [problem.type for problem in graph.problems] == ["unknown_output"]
    assert said(graph.outputs["result"]) == NEVER


#: The branches of each node that has some.
BRANCHES = (("only",), ("even", "odd"), ("low", "middle", "high"))


def _random_graph(chance: Random, nodes: list[str]) -> Graph[None]:
    """Returns a graph of up to ten nodes wired at random, with every output a graph output. A node whose edges don't
    compile is left out."""
    ports = REGISTRY.describe().nodes
    of_rows: set[str] = set()
    wired: dict[str, dict[str, str | list[str]]] = {
        "n0: find": {"n": "x"},
        "n1: double": {"n": "x"},
    }
    places = ["n0.result", "n1.result"]
    graph = compile_wired(wired, *places)
    for index in range(2, 30):
        if len(wired) == 10:
            break
        definition = chance.choice(nodes)
        given: dict[str, str | list[str]] = {}
        for port in ports[definition].inputs.values():
            source = chance.choice(places)
            field = chance.choice([".sure", ".maybe"]) if source in of_rows else ""
            node_id, _, output = source.partition(".")
            branches = next((names for names in BRANCHES if output in names), ())
            if len(branches) > 1 and chance.random() < 0.6:
                ways = chance.sample(branches, chance.randint(2, len(branches)))
                given[port.name] = [f"{node_id}.{way}" for way in ways]
            else:
                given[port.name] = source + field
        added = {**wired, f"n{index}: {definition}": given}
        outputs = [f"n{index}.{port.name}" for port in ports[definition].outputs.values()]
        try:
            graph = compile_wired(added, *places, *outputs)
        except AssertionError:
            continue
        wired, places = added, [*places, *outputs]
        if definition in ("row", "rows"):
            of_rows.update(outputs)
    return graph


def _nones(value: Any, levels: int) -> Iterator[int]:
    """Yields the level of each ``None`` in a value of ``levels`` lists inside one another: 0 for the whole."""
    if value is None:
        yield 0
    elif levels:
        for item in value:
            yield from (1 + level for level in _nones(item, levels - 1))


@pytest.mark.parametrize("seed", range(40))
def test_a_run_gives_only_what_the_outputs_say(seed: int):
    """Whatever the graph, a run gives ``None`` only where the description says it may, and skips no output that is
    ``required``."""
    chance = Random(seed)
    nodes = [
        node.id
        for node in REGISTRY.describe().nodes.values()
        if not node.asks and node.id not in ("height", "no-way")
    ]
    graph = _random_graph(chance, nodes)
    for x in range(5):
        for name, value in graph.run_sync({"x": x}).outputs.items():
            port = graph.outputs[name]
            levels = len(port.loops) or int(port.is_series)
            found = set(_nones(value, levels))
            assert 0 not in found or not port.required, (name, value)
            assert found <= takes_null(port), (name, value)


def test_a_long_graph_is_described_without_many_calls_inside_one_another():
    """Fifty subgraphs inside one another are described from a call that is deep already."""
    registry = NodeRegistry()
    registry.add(find, double)
    innermost = make_graph(("f", find), ("d", double), edges=[("f.result", "d.n")])
    registry.add(subgraph("level-0", innermost, title="Level", description="Level"))
    for level in range(1, 49):
        inside = {"node": f"level-{level - 1}", "version": 1}
        record = GraphRecord.model_validate(
            {
                "nodes": {
                    "a": {**inside, "inputs": {"n": {"graph_input": "n"}}},
                    "b": {
                        **inside,
                        "inputs": {"n": {"sources": [{"node": "a", "output": "result"}]}},
                    },
                },
                "inputs": {"n": {}},
                "outputs": {"result": {"node": "b", "output": "result"}},
            }
        )
        registry.add(subgraph(f"level-{level}", record, title="Level", description="Level"))

    def called_from(depth: int, work: Callable[[], object]) -> object:
        return called_from(depth - 1, work) if depth else work()

    record = GraphRecord.model_validate(
        {
            "nodes": {
                "top": {"node": "level-48", "version": 1, "inputs": {"n": {"graph_input": "n"}}}
            },
            "inputs": {"n": {}},
            "outputs": {"result": {"node": "top", "output": "result"}},
        }
    )
    outputs: Any = called_from(600, lambda: Graph.compile(record, registry).outputs)
    assert said(outputs["result"]) == MAY_BE_NONE
