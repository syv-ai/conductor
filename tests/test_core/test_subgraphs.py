"""Tests for subgraphs: a graph used as one node of another graph.

From outside, a subgraph is one node. Inside, its nodes should behave just as they would if every node were in one
graph.

So most tests run a graph with a subgraph node ``e``, and check that it gives the same result as the same nodes in
one graph. Take ``shout-inner``, which is ``upper -> exclaim``. Inside a loop over ``words`` and given ``"ab cd"``,
``e``'s output ``result`` is ``["AB!", "CD!"]``. That is what ``exclaim.result`` is in the graph
``words -> upper -> exclaim``.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from asyncio import Event
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Annotated, Any

import polars as pl
import pytest
from conductor import (
    PROBLEMS,
    SKIPPED,
    Ask,
    ExternalError,
    Graph,
    GraphDescription,
    GraphInputRecord,
    GraphRecord,
    InvalidCallError,
    NodeDefinition,
    NodeError,
    NodeRecord,
    NodeRegistry,
    Param,
    Policy,
    PortDescription,
    Problem,
    Run,
    RunError,
    Series,
    Source,
    SubgraphDefinition,
    SubgraphSource,
    Table,
    make_graph,
    node,
    subgraph,
)
from conductor.events import (
    NodeComplete,
    NodeFailed,
    NodeRetry,
    NodeStart,
    NodeWaiting,
    RunCheckpoint,
    RunEnd,
)
from pydantic import MISSING
from pytest import LogCaptureFixture

from tests.test_core.nodes import input_entry, registry_of

CALLS: Counter[str] = Counter()
AT_ONCE = {"now": 0, "peak": 0}
_LOCK = Lock()
_FAILED_ONCE: set[str] = set()


@pytest.fixture(autouse=True)
def _reset_counters():
    CALLS.clear()
    _FAILED_ONCE.clear()
    AT_ONCE.update(now=0, peak=0)


def _node(node_id: str, **options: Any):
    return node(node_id, title=node_id.capitalize(), description=f"The {node_id} node.", **options)


@_node("words")
def words(text: str) -> Series[str]:
    CALLS["words"] += 1
    return text.split()


@_node("sentences")
def sentences(text: str) -> Series[str]:
    return text.split(";")


@_node("chars")
def chars(text: str) -> Series[str]:
    return list(text)


@_node("upper")
def upper(text: str) -> str:
    CALLS["upper"] += 1
    return text.upper()


@_node("exclaim")
def exclaim(text: str) -> str:
    CALLS["exclaim"] += 1
    return text + "!"


@_node("greet")
def greet(text: str, greeting: str = "hello") -> str:
    return f"{greeting} {text}"


@_node("count")
def count(items: Series[str]) -> int:
    return len(items)


@_node("ask", asks=True)
def ask(text: str) -> str:
    CALLS["ask"] += 1
    raise Ask(f"What about {text}?")


@_node("fetch", policy=Policy(concurrency=2))
def fetch(text: str) -> str:
    with _LOCK:
        CALLS["fetch"] += 1
        AT_ONCE["now"] += 1
        AT_ONCE["peak"] = max(AT_ONCE["peak"], AT_ONCE["now"])
    time.sleep(0.15)
    with _LOCK:
        AT_ONCE["now"] -= 1
    return text + "?"


@_node("flaky", policy=Policy(retries=2, retry_delay=0.01))
def flaky(text: str) -> str:
    CALLS["flaky"] += 1
    if text not in _FAILED_ONCE:
        _FAILED_ONCE.add(text)
        raise ExternalError("the service was away")
    return text + "~"


@_node("stuck", policy=Policy(attempt_timeout=0.1))
def stuck(text: str) -> str:
    CALLS["stuck"] += 1
    if text == "slow":
        time.sleep(0.5)
    return text


@_node("boom")
def boom(text: str) -> str:
    CALLS["boom"] += 1
    if text == "BAD":
        raise NodeError("this one is bad")
    return text


@_node("stamp", policy=Policy(reuse_when_inputs_match=False))
def stamp(text: str) -> str:
    CALLS["stamp"] += 1
    return text


@_node("stagger", policy=Policy(concurrency=4, reuse_when_inputs_match=False))
def stagger(text: str) -> str:
    """Returns later the sooner it was called, so the calls of one ``resume()`` finish in reverse order."""
    with _LOCK:
        CALLS["stagger"] += 1
        order = CALLS["stagger"]
    time.sleep(max(0.0, 0.2 - 0.05 * order))
    return text


@_node("maybe")
def maybe(text: str) -> str | None:
    return None if text == "none" else text


@dataclass(frozen=True)
class Way:
    short: str = SKIPPED
    long: str = SKIPPED


@_node("decide")
def decide(text: str) -> Way:
    return Way(short=text) if len(text) < 3 else Way(long=text)


def _columns(names: str) -> dict[str, Any]:
    return {name: str for name in names.split(",")}


@_node("columns", compute_outputs=_columns)
def columns(text: str, names: str = "a") -> dict[str, Any]:
    return dict.fromkeys(names.split(","), text)


@_node("table")
def table(text: str) -> Table:
    raise NotImplementedError


@_node("letters")
def letters(text: str) -> Table:
    return pl.DataFrame({"letter": list(text)})


@_node("height")
def height(table: Table) -> int:
    return table.height


@_node("record")
def record(text: str) -> Any:
    return {"letter": text}


@_node("sheets")
def sheets(text: str) -> Series[Table]:
    return [pl.DataFrame({"letter": list(word)}) for word in text.split()]


@_node("note")
def note(text: str) -> None:
    CALLS["note"] += 1


@_node("show")
def show(value: Any) -> str:
    return str(value)


@_node("pair")
def pair(first: Series[str], second: Series[str]) -> int:
    return len(first)


def _sources(node_id: str, output: str) -> dict[str, Any]:
    return {"sources": [{"node": node_id, "output": output}]}


def chain(
    *nodes: tuple[str, str], inputs: Sequence[str] = ("text",), outputs: Sequence[str] = ("result",)
) -> dict[str, Any]:
    """Returns a record of nodes in a line, each reading the ``result`` of the one before into its ``text``.

    Each of ``inputs`` is an input of the first node, and a graph input of the same name. Each of ``outputs`` is an
    output of the last node, and a graph output of the same name.
    """
    (first, _), (last, _) = nodes[0], nodes[-1]
    records = {
        node_id: {"node": definition_id, "inputs": {"text": _sources(before[0], "result")}}
        for before, (node_id, definition_id) in zip(nodes, nodes[1:], strict=False)
    }
    return {
        "inputs": {name: {} for name in inputs},
        "nodes": {
            first: {
                "node": nodes[0][1],
                "inputs": {name: {"graph_input": name} for name in inputs},
            },
            **records,
        },
        "outputs": {name: {"node": last, "output": name} for name in outputs},
    }


def side_by_side(*nodes: tuple[str, str]) -> dict[str, Any]:
    """Returns a record of nodes side by side, each given the graph input ``text``.

    Each node's ``result`` is a graph output, named after the node.
    """
    return {
        "inputs": {"text": {}},
        "nodes": {
            node_id: {"node": definition_id, "inputs": {"text": {"graph_input": "text"}}}
            for node_id, definition_id in nodes
        },
        "outputs": {node_id: {"node": node_id, "output": "result"} for node_id, _ in nodes},
    }


#: Each subgraph's graph record, by the node definition id it is registered under.
INNER = {
    "shout-inner": chain(("up", "upper"), ("ex", "exclaim")),
    "greet-inner": {
        "inputs": {"text": {}, "greeting": {"default": "hello"}},
        "nodes": {
            "g": {
                "node": "greet",
                "inputs": {
                    "text": {"graph_input": "text"},
                    "greeting": {"graph_input": "greeting"},
                },
            }
        },
        "outputs": {"result": {"node": "g", "output": "result"}},
    },
    "asking-inner": chain(("up", "upper"), ("q", "ask")),
    "fetch-inner": chain(("f", "fetch"), ("up", "upper")),
    "flaky-inner": chain(("f", "flaky")),
    "stuck-inner": chain(("s", "stuck"), ("up", "upper")),
    "boom-inner": chain(("up", "upper"), ("b", "boom")),
    "maybe-inner": chain(("m", "maybe"), ("up", "upper")),
    "lines-inner": chain(("w", "words"), ("q", "ask")),  # a question per word of what it is given
    "fetch-words-inner": chain(("w", "words"), ("f", "fetch")),  # a call on a thread per word
    "upper-fetch-inner": chain(
        ("up", "upper"), ("f", "fetch")
    ),  # its last node is the one on threads
    "two-asks-inner": side_by_side(("f", "asking-inner"), ("g", "asking-inner")),
    "three-asks-inner": side_by_side(
        ("f", "asking-inner"), ("g", "asking-inner"), ("h", "asking-inner")
    ),
    "wrapping": chain(("in", "asking-inner")),  # a subgraph inside a subgraph
    "shout-wrapping": chain(
        ("in", "shout-inner")
    ),  # a subgraph inside a subgraph, with no question
    "greet-each-word-inner": {
        "inputs": {
            "text": {},
            "greeting": {},
        },  # loops over the words of its text, and greets each with the subgraph's greeting
        "nodes": {
            "w": {"node": "words", "inputs": {"text": {"graph_input": "text"}}},
            "g": {
                "node": "greet",
                "inputs": {
                    "text": _sources("w", "result"),
                    "greeting": {"graph_input": "greeting"},
                },
            },
        },
        "outputs": {"result": {"node": "g", "output": "result"}},
    },
    "deep-inner": chain(
        ("w", "words"), ("c", "chars"), ("up", "upper")
    ),  # its output is inside two loops
    "series-per-item-inner": chain(("w", "words"), ("c", "chars")),  # a Series returned per word
    "chars-and-upper-inner": {
        "inputs": {"text": {}},  # a Series, and a value per item of it
        "nodes": {
            "c": {"node": "chars", "inputs": {"text": {"graph_input": "text"}}},
            "up": {"node": "upper", "inputs": {"text": _sources("c", "result")}},
        },
        "outputs": {
            "chars": {"node": "c", "output": "result"},
            "upper": {"node": "up", "output": "result"},
        },
    },
    "table-per-item-inner": chain(("w", "words"), ("t", "table")),
    "letters-per-word-inner": chain(("w", "words"), ("t", "letters")),
    "record-per-word-inner": chain(
        ("w", "words"), ("r", "record")
    ),  # each word's value is declared Any
    "columns-inner": chain(
        ("c", "columns"), outputs=("a",)
    ),  # its first node has an input a hook reads, and an output a hook adds
    "broken-inner": chain(("up", "upper"), ("x", "no-such-node")),
    "stamped-inner": chain(("s", "stamp"), ("up", "upper")),
    "staggered-inner": chain(("s", "stagger"), ("q", "ask")),
    "count-inner": chain(("n", "count"), inputs=("items",)),  # its one node collects
    "quiet-inner": chain(("n", "note"), outputs=()),  # it has no output
    "self-a": chain(("x", "self-b")),
    "self-b": chain(("y", "self-a")),
    "deciding-inner": {
        "inputs": {"text": {}},
        "nodes": {
            "d": {"node": "decide", "inputs": {"text": {"graph_input": "text"}}},
            "s": {"node": "exclaim", "inputs": {"text": _sources("d", "short")}},
            "l": {"node": "upper", "inputs": {"text": _sources("d", "long")}},
        },
        "outputs": {
            "short": {"node": "s", "output": "result"},
            "long": {"node": "l", "output": "result"},
        },
    },
    "words-deciding-inner": {
        "inputs": {"text": {}},
        "nodes": {
            "w": {"node": "words", "inputs": {"text": {"graph_input": "text"}}},
            "d": {"node": "decide", "inputs": {"text": _sources("w", "result")}},
            "s": {"node": "exclaim", "inputs": {"text": _sources("d", "short")}},
            "l": {"node": "upper", "inputs": {"text": _sources("d", "long")}},
        },
        "outputs": {
            "short": {"node": "s", "output": "result"},
            "long": {"node": "l", "output": "result"},
        },
    },
    "deciding-twice-inner": {
        "inputs": {"text": {}},
        "nodes": {
            "d": {"node": "decide", "inputs": {"text": {"graph_input": "text"}}},
            "s": {"node": "exclaim", "inputs": {"text": _sources("d", "short")}},
            "s2": {"node": "upper", "inputs": {"text": _sources("d", "short")}},
        },
        "outputs": {
            "exclaimed": {"node": "s", "output": "result"},
            "shouted": {"node": "s2", "output": "result"},
        },
    },
}

REGISTRY = registry_of(
    words,
    sentences,
    chars,
    upper,
    exclaim,
    greet,
    count,
    ask,
    fetch,
    flaky,
    stuck,
    boom,
    maybe,
    decide,
    columns,
    table,
    stamp,
    stagger,
    letters,
    height,
    sheets,
    record,
    note,
    show,
    pair,
)
for _id, _record in INNER.items():
    REGISTRY.add(
        subgraph(
            _id,
            GraphRecord.model_validate(_record),
            title=_id.capitalize(),
            description=f"The {_id} node.",
        )
    )


def compile_graph(
    nodes: Mapping[str, str],
    edges: Sequence[tuple[str, str]] = (),
    *,
    constants: Mapping[str, Any] | None = None,
    defaults: Mapping[str, Any] | None = None,
    inputs: Mapping[str, str] | None = None,
    outputs: Mapping[str, str] | None = None,
):
    """Compiles ``make_graph`` of ``nodes``, joined by exactly ``edges``, and returns the graph.

    ``nodes`` maps each node id to the id of its definition in ``REGISTRY``. The graph gets these ``constants``,
    ``defaults``, graph ``inputs`` and ``outputs``.
    """
    record = make_graph(
        *((node_id, REGISTRY[definition_id]) for node_id, definition_id in nodes.items()),
        edges=list(edges),
        constants=constants or {},
        defaults=defaults or {},
        inputs=inputs or {},
        outputs=outputs or {},
    )
    return Graph.compile(record, REGISTRY)


def inner_nodes(inner: str) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Returns the nodes of the subgraph ``inner`` and the edges between them, to copy into another graph."""
    nodes = {node_id: record["node"] for node_id, record in INNER[inner]["nodes"].items()}
    edges = [
        (f"{source['node']}.{source['output']}", f"{node_id}.{name}")
        for node_id, record in INNER[inner]["nodes"].items()
        for name, entry in record["inputs"].items()
        for source in entry.get("sources", ())
    ]
    return nodes, edges


def inside_a_loop(inner: str, splitter: str = "words"):
    """Returns a graph where ``splitter`` feeds the subgraph ``inner``, so the subgraph node is called once per item."""
    graph = compile_graph({"w": splitter, "e": inner}, [("w.result", "e.text")])
    assert not graph.problems, graph.problems
    return graph


def in_one_graph(inner: str, splitter: str = "words"):
    """Returns the inner nodes of ``inner`` in one graph after ``splitter``, with no subgraph.

    This is what ``inside_a_loop`` must behave like.
    """
    record = INNER[inner]
    first = next(
        node_id
        for node_id, node_record in record["nodes"].items()
        if "text" in node_record["inputs"] and "graph_input" in node_record["inputs"]["text"]
    )
    nodes, edges = inner_nodes(inner)
    graph = compile_graph({"outer": splitter, **nodes}, [("outer.result", f"{first}.text"), *edges])
    assert not graph.problems, graph.problems
    return graph


def stream(run, hand_back_when=None, **options):
    async def go():
        hand_back, events = Event(), []
        async for event in run.stream(hand_back=hand_back, **options):
            events.append(event)
            if hand_back_when is not None and hand_back_when(event):
                hand_back.set()
        return events

    return asyncio.run(go())


def problems(graph) -> list[tuple[str, tuple]]:
    return [(p.type, p.loc) for p in graph.problems]


# -- compiling: a subgraph is one node with its inner nodes' inputs and outputs --------------------


def test_a_subgraph_node_offers_the_inputs_and_outputs_its_record_declares():
    graph = compile_graph({"e": "shout-inner"})
    assert list(graph.inputs) == ["text"]
    described = graph.describe().nodes["e"]
    assert list(described.inputs) == ["text"] and [o.name for o in described.outputs.values()] == [
        "result"
    ]
    two = compile_graph({"a": "shout-inner", "b": "shout-inner"}, [("a.result", "b.text")])
    assert two.is_runnable


def test_an_edge_reads_a_subgraph_output_by_its_declared_name():
    graph = compile_graph({"e": "columns-inner", "u": "upper"}, [("e.a", "u.text")])
    assert graph.is_runnable and list(graph.outputs) == ["result"]
    assert problems(compile_graph({"e": "shout-inner", "u": "upper"}, [("e.ex", "u.text")])) == [
        ("unknown_output", ("nodes", "u", "inputs", "text"))
    ]


def test_an_unwired_required_input_of_a_subgraph_node_is_a_problem_as_on_any_node():
    record = {
        "inputs": {"text": {}},  # written out: make_graph would make the open e.text a graph input
        "nodes": {
            "w": {"node": "words", "inputs": {"text": {"graph_input": "text"}}},
            "e": {"node": "greet-inner", "inputs": {"greeting": _sources("w", "result")}},
            "x": {"node": "shout-inner", "inputs": {"text": {"graph_input": "text"}}},
        },
        "outputs": {"e": {"node": "e", "output": "result"}, "x": {"node": "x", "output": "result"}},
    }
    assert problems(Graph.compile(record, REGISTRY)) == [
        ("input_has_no_value", ("nodes", "e", "inputs", "text"))
    ]


def test_an_inner_input_a_hook_reads_is_set_inside_and_not_offered():
    assert list(compile_graph({"e": "columns-inner"}).inputs) == ["text"]
    with_constant = compile_graph({"e": "columns-inner"}, constants={"e.names": "a,b"})
    assert problems(with_constant) == [("unknown_input", ("nodes", "e", "inputs", "names"))]


def test_a_node_that_uses_a_broken_subgraph_has_one_problem_and_no_ports():
    graph = inside_a_loop_with_problems("broken-inner")
    assert problems(graph) == [("subgraph_has_problems", ("nodes", "e"))]
    described = graph.describe().nodes["e"]
    assert not described.found
    assert described.inputs == {} and described.outputs == {}


def inside_a_loop_with_problems(inner: str):
    return compile_graph({"w": "words", "e": inner}, [("w.result", "e.text")])


def test_a_subgraph_that_contains_itself_is_refused_at_each_node_that_uses_it():
    graph = Graph.compile({"nodes": {"e": {"node": "self-a"}, "f": {"node": "self-b"}}}, REGISTRY)
    assert [(p.type, p.loc, p.ctx) for p in graph.problems] == [
        (
            "subgraph_contains_itself",
            ("nodes", "e"),
            {"node_id": "e", "node": "self-a", "version": 1, "through": "x"},
        ),
        (
            "subgraph_contains_itself",
            ("nodes", "f"),
            {"node_id": "f", "node": "self-b", "version": 1, "through": "y"},
        ),
    ]


def _nested(
    levels: Sequence[Mapping[str, Mapping[str, str]]], *definitions: NodeDefinition
) -> NodeRegistry[None]:
    """A registry of ``definitions`` and a subgraph per name in each of ``levels``, whose nodes, by id, are given as
    the ids of the definitions they use. Each takes the graph input ``text``."""
    registry = registry_of(*definitions)
    for level in levels:
        for name, nodes in level.items():
            record = {
                "inputs": {"text": {}},
                "nodes": {
                    node_id: {"node": used, "inputs": {"text": {"graph_input": "text"}}}
                    for node_id, used in nodes.items()
                },
                "outputs": {"result": {"node": next(iter(nodes)), "output": "result"}},
            }
            registry.add(subgraph(name, record, title=name, description="For a test."))
    return registry


def _a_and_b(registry: NodeRegistry[None], a: str, b: str) -> Graph[None]:
    """A graph of the nodes ``a`` and ``b``, which use the subgraphs with those ids."""
    record = make_graph(
        ("a", registry[a]),
        ("b", registry[b]),
        edges=[],
        inputs={"text": ["a.text", "b.text"]},
        outputs={"a": "a.result", "b": "b.result"},
    )
    return Graph.compile(record, registry)


@node("question", title="Question", description="For a test.", asks=True)
def question(text: str) -> str:
    raise Ask("Go on?")


def _counting(calls: list[str]) -> NodeDefinition:
    """A node whose hook is called each time a record that uses it is compiled."""

    def outputs(kind: str) -> dict[str, type]:
        calls.append(kind)
        return {"result": str}

    @node("counted", title="Counted", description="For a test.", compute_outputs=outputs)
    def counted(text: str, kind: str = "k") -> dict[str, str]:
        return {"result": text}

    return counted


def test_a_subgraph_is_compiled_once_however_many_ways_lead_to_it():
    """Each of eight levels has two subgraphs that both use both below, so 256 ways lead to the innermost one."""
    calls: list[str] = []
    levels = [{"left0": {"in": "counted"}, "right0": {"in": "counted"}}] + [
        {
            side: {"l": f"left{level - 1}", "r": f"right{level - 1}"}
            for side in (f"left{level}", f"right{level}")
        }
        for level in range(1, 9)
    ]
    registry = _nested(levels, _counting(calls))
    calls.clear()
    graph = Graph.compile(make_graph(registry["left8"]), registry)

    assert graph.problems == []
    assert calls == ["k", "k"]


def test_subgraphs_that_all_contain_each_other_give_one_problem_for_each_node_that_uses_one():
    """Nine subgraphs that each name every one of them have a million ways round. Only the outer graph is compiled."""
    calls: list[str] = []
    names = [f"g{i}" for i in range(9)]
    level = {name: {"own": "counted"} | {f"to-{to}": to for to in names} for name in names}
    registry = _nested([level], _counting(calls))
    calls.clear()
    graph = Graph.compile(make_graph(registry["g0"]), registry)

    assert problems(graph) == [("subgraph_contains_itself", ("nodes", "g0"))] and calls == []


def _broken(*levels: Mapping[str, Mapping[str, str]]) -> NodeRegistry[None]:
    """A registry with the subgraph ``broken``, whose graph has two problems, and ``levels`` as ``_nested`` takes them."""
    return _nested(
        [{"broken": {"gone": "nowhere", "lost": "nowhere", "fine": "upper"}}, *levels], upper
    )


def test_a_broken_subgraphs_problems_are_in_its_own_graph_and_one_is_on_each_node_that_uses_it():
    """``left`` and ``both`` fail only because of ``broken``, so each has one problem for each node that leads to it."""
    registry = _broken(
        {"left": {"x": "broken", "y": "broken"}, "right": {"z": "broken"}},
        {"both": {"l": "left", "r": "right"}},
    )
    graph = _a_and_b(registry, "both", "broken")

    assert problems(graph) == [
        ("subgraph_has_problems", ("nodes", "a")),
        ("subgraph_has_problems", ("nodes", "b")),
    ]
    assert [(p.ctx["node"], p.ctx["version"], p.ctx["count"]) for p in graph.problems] == [
        ("both", 1, 2),
        ("broken", 1, 2),
    ]
    assert {name: problems(_own_graph(registry, name)) for name in ("both", "left", "broken")} == {
        "both": [
            ("subgraph_has_problems", ("nodes", "l")),
            ("subgraph_has_problems", ("nodes", "r")),
        ],
        "left": [
            ("subgraph_has_problems", ("nodes", "x")),
            ("subgraph_has_problems", ("nodes", "y")),
        ],
        "broken": [("unknown_node", ("nodes", "gone")), ("unknown_node", ("nodes", "lost"))],
    }


def _own_graph(registry: NodeRegistry[None], subgraph_id: str) -> Graph[None]:
    """The graph of the newest version of a subgraph, compiled by itself."""
    definition = registry[subgraph_id]
    assert isinstance(definition, SubgraphDefinition)
    return Graph.compile(definition.graph, registry)


def test_what_is_wrong_beside_a_broken_subgraph_is_still_told():
    """The node ``off`` is switched off, and ``reads`` has an edge from the broken node, whose outputs aren't known."""
    fed = {"text": {"constant": "a"}}
    graph = Graph.compile(
        {
            "nodes": {
                "e": {"node": "broken", "inputs": {"nope": {"constant": 1}}},
                "off": {"node": "broken", "off": True},
                "reads": {
                    "node": "upper",
                    "inputs": {"text": {"sources": [{"node": "e", "output": "result"}]}},
                },
                "unfed": {"node": "upper"},
                "fine": {"node": "upper", "inputs": fed},
            },
            "outputs": {"result": {"node": "e", "output": "result"}},
        },
        _broken(),
    )
    assert sorted(problems(graph)) == [
        ("input_has_no_value", ("nodes", "unfed", "inputs", "text")),
        ("subgraph_has_problems", ("nodes", "e")),
        ("subgraph_has_problems", ("nodes", "off")),
    ]


def test_an_input_of_a_subgraph_node_with_no_value_is_on_the_node():
    graph = Graph.compile({"nodes": {"e": {"node": "s"}}}, _nested([{"s": {"in": "upper"}}], upper))
    assert problems(graph) == [("input_has_no_value", ("nodes", "e", "inputs", "text"))]


def _run_the_line_in(message: str, registry: NodeRegistry[None]) -> list[Problem]:
    """Runs the Python at the end of a message, as a developer who pastes it does."""
    _, line = message.split("To read them: ")
    return eval(line, {"Graph": Graph, "registry": registry})


@pytest.mark.parametrize(
    "subgraph_id", ["broken", "it's", 'a "b"', "back\\slash", "ny linje\n", "ø {x}"]
)
def test_the_line_in_the_message_lists_the_problems_of_the_subgraph(subgraph_id: str):
    """An id may have any quote or a backslash in it, so the line writes it as Python does."""
    registry = _nested([{subgraph_id: {"gone": "nowhere"}}])
    with pytest.raises(InvalidCallError) as refused:
        Graph.compile(make_graph(("e", registry[subgraph_id])), registry).run_sync({"text": "a"})

    (problem,) = refused.value.problems
    assert problem.ctx["node"] == subgraph_id
    assert [(p.type, p.loc) for p in _run_the_line_in(problem.msg, registry)] == [
        ("unknown_node", ("nodes", "gone"))
    ]
    assert PROBLEMS.words(problem) == problem.msg


def test_the_line_in_the_message_leads_through_the_levels_to_the_problem():
    registry = _nested([{"broken": {"gone": "nowhere"}}, {"outer": {"in": "broken"}}])
    (first,) = Graph.compile(make_graph(registry["outer"]), registry).problems
    (second,) = _run_the_line_in(first.msg, registry)
    (last,) = _run_the_line_in(second.msg, registry)

    assert [(p.type, p.loc) for p in (first, second, last)] == [
        ("subgraph_has_problems", ("nodes", "outer")),
        ("subgraph_has_problems", ("nodes", "in")),
        ("unknown_node", ("nodes", "gone")),
    ]


def _wraps(node_ids: str, used: str, version: int = 1) -> GraphRecord:
    """A graph with a node per letter of ``node_ids``, in that order. Each uses ``used`` at ``version``."""
    fed = {"text": {"graph_input": "text"}}
    return GraphRecord.model_validate(
        {
            "inputs": {"text": {}},
            "nodes": {
                node_id: {"node": used, "version": version, "inputs": fed} for node_id in node_ids
            },
            "outputs": {"result": {"node": node_ids[0], "output": "result"}},
        }
    )


@pytest.mark.parametrize("wrong", [1, 2])
def test_the_line_in_the_message_reads_the_version_the_graph_uses(wrong: int):
    """The subgraph has two versions. One of them compiles, and the graph uses the other."""
    used = {1: "upper", 2: "upper", wrong: "nowhere"}
    loud_v1 = subgraph("loud", _wraps("x", used[1]), title="Loud", description="For a test.")
    loud_v2 = subgraph(
        "loud", _wraps("x", used[2]), title="Loud", description="For a test.", replaces=loud_v1
    )
    registry = registry_of(upper, loud_v2)
    (problem,) = Graph.compile(make_graph(loud_v2.versions[wrong]), registry).problems

    assert problem.ctx["version"] == wrong
    assert [p.type for p in _run_the_line_in(problem.msg, registry)] == ["unknown_node"]


def test_a_subgraph_left_out_of_the_palette_is_warned_about_with_the_line_that_lists_its_problems(
    caplog: LogCaptureFixture,
):
    """The broken version isn't the newest, so no warning of its own names what is wrong with it."""
    wrong = subgraph(
        "loud", '{"nodes": {"gone": {"node": "nowhere"}}}', title="Loud", description="For a test."
    )
    fixed = subgraph(
        "loud", make_graph(upper), title="Loud", description="For a test.", replaces=wrong
    )
    uses = subgraph("uses", make_graph(wrong), title="Uses", description="For a test.")
    registry = registry_of(upper, fixed, uses)

    assert "uses" not in list(registry.describe().nodes)
    (warning,) = caplog.messages
    (inside,) = _run_the_line_in(warning, registry)
    assert [p.type for p in _run_the_line_in(inside.msg, registry)] == ["unknown_node"]


CIRCLES: dict[str, dict[str, dict[str, str]]] = {
    "itself": {"p": {"own": "upper", "again": "p"}},
    "through-another": {"p": {"x": "q"}, "q": {"y": "p"}},
    "two-ways-back": {"p": {"x": "q", "z": "r"}, "q": {"y": "p"}, "r": {"y": "p", "on": "q"}},
    "two-circles-with-one-between": {
        "p": {"x": "q", "m": "between"},
        "q": {"y": "p"},
        "between": {"on": "r"},
        "r": {"again": "r", "own": "upper"},
    },
}


@pytest.mark.parametrize("used", CIRCLES.values(), ids=CIRCLES.keys())
def test_what_a_circle_s_problem_says_is_true_of_each_subgraph_and_mending_it_ends_the_circle(
    used: dict[str, dict[str, str]],
):
    """``ctx.through`` is a node of the subgraph that leads back to it.

    That node is replaced by ``upper`` until the subgraph compiles, following ``subgraph_has_problems`` to the circles
    further in.
    """

    def contained(start: str, uses: Mapping[str, Mapping[str, str]]) -> set[str]:
        """Every subgraph ``start`` is, or contains at any depth."""
        found, left = set[str](), [start]
        while left:
            if (name := left.pop()) in uses and name not in found:
                found.add(name)
                left += uses[name].values()
        return found

    for name in used:
        uses = {each: dict(nodes) for each, nodes in used.items()}
        for _ in range(sum(map(len, uses.values()))):
            registry = _nested([uses], upper)
            found = Graph.compile(make_graph(("e", registry[name])), registry).problems
            while found and found[0].type == "subgraph_has_problems":
                found = _run_the_line_in(found[0].msg, registry)
            if not found:
                break
            circle, through = str(found[0].ctx["node"]), str(found[0].ctx["through"])
            assert found[0].type == "subgraph_contains_itself"
            assert circle in contained(uses[circle][through], uses)
            assert (
                f"subgraph '{circle}' (version 1)" in found[0].msg
                and f"'{through}'" in found[0].msg
            )
            uses[circle][through] = "upper"
        else:
            pytest.fail("removing each node the problems name didn't end the circles")


def test_a_subgraph_between_two_circles_is_on_neither():
    registry = _nested([CIRCLES["two-circles-with-one-between"]], upper)
    assert problems(_a_and_b(registry, "p", "between")) == [
        ("subgraph_contains_itself", ("nodes", "a")),
        ("subgraph_has_problems", ("nodes", "b")),
    ]


def _chain(subgraphs: int, *innermost: str) -> tuple[Graph[None], NodeRegistry[None]]:
    """A graph with ``subgraphs`` subgraphs inside one another, each with ``upper`` beside the one it uses, and
    ``innermost`` in the last."""
    levels = [{"s1": {"in": "upper"} | {each: each for each in innermost}}]
    levels += [{f"s{n}": {"in": f"s{n - 1}", "own": "upper"}} for n in range(2, subgraphs + 1)]
    registry = _nested(levels, upper, question)
    return Graph.compile(make_graph(registry[f"s{subgraphs}"]), registry), registry


def _called_deep[T](calls: int, function: Callable[[], T]) -> T:
    """Calls ``function`` from inside ``calls`` more calls, as a web server's middleware does."""
    return function() if not calls else _called_deep(calls - 1, function)


@pytest.mark.parametrize("subgraphs", [51, 1_500, 5_000])
def test_a_graph_nested_too_deep_is_a_problem_on_the_node_that_adds_one_too_many(subgraphs: int):
    """Compiling goes through the records one at a time, so no depth raises. The limit counts from the innermost
    subgraph, so the subgraph with 50 inside it is refused wherever it is used."""
    graph, registry = _chain(subgraphs)

    outermost = "subgraphs_nested_too_deep" if subgraphs == 51 else "subgraph_has_problems"
    assert problems(graph) == [(outermost, ("nodes", f"s{subgraphs}"))]
    (problem,) = Graph.compile(make_graph(registry["s51"]), registry).problems
    assert (problem.type, problem.loc) == ("subgraphs_nested_too_deep", ("nodes", "s51"))
    assert problem.ctx["node"] == "s51" and problem.ctx["limit"] == 50
    assert len(graph.describe().nodes) == 1
    assert Graph.compile(make_graph(registry["s50"]), registry).problems == []


def test_a_long_circle_of_subgraphs_is_a_problem_and_never_raises():
    names = [f"c{n}" for n in range(2_000)]
    following = [*names[1:], names[0]]
    registry = _nested([{name: {"on": after} for name, after in zip(names, following)}])

    graph = Graph.compile(make_graph(registry["c0"]), registry)
    assert problems(graph) == [("subgraph_contains_itself", ("nodes", "c0"))]


def test_everything_a_graph_at_the_limit_is_asked_works_from_a_call_deep_already():
    """A host calls from inside a web server, so what is within the limit works with little of the stack left."""

    def ask_everything() -> dict[str, Any]:
        graph, registry = _chain(50, "question")
        assert graph.problems == [] and graph.asks
        assert len(graph.fingerprint) == 16 and graph.node_count == 51
        assert GraphRecord.model_validate_json(graph.record.model_dump_json()) == graph.record
        assert GraphDescription.model_validate_json(graph.describe().model_dump_json())
        assert len(registry.describe().nodes) == 52
        assert list(graph.values_of(int, inputs={"text": "a"})) == []
        waiting = Run.from_json(graph.run_sync({"text": "a"}).to_json(), graph)
        (call,) = waiting.waiting
        run = waiting.with_answers({call.id: "yes"}).resume_sync()
        assert repr(run) and run.progress and run.results["s50"]
        assert Run.from_json(run.to_json(), graph).to_json() == run.to_json()
        asyncio.run(_streamed(graph))
        return graph.run_sync({"text": "a"}, previous=run.again_sync()).outputs

    assert _called_deep(600, ask_everything) == {"result": "A"}


def test_node_count_is_the_function_nodes_a_run_has_each_use_of_a_subgraph_counted():
    """A subgraph node counts as what is inside it and not itself, and a node switched off counts."""
    levels = [
        {"pair": {"x": "upper", "y": "upper"}},
        {"outer": {"p": "pair", "q": "pair", "own": "upper"}},
    ]
    registry = _nested(levels, upper)
    record = _a_and_b(registry, "outer", "pair").record.model_dump(mode="json")
    record["nodes"]["b"]["off"] = True
    graph = Graph.compile(record, registry)

    counted = graph.with_inputs({"text": "a"}).progress.nodes
    subgraph_nodes = {"a", "a/p", "a/q", "b"}
    assert graph.is_runnable and graph.node_count == len(counted.keys() - subgraph_nodes) == 7


def test_node_count_counts_a_node_that_didnt_compile_as_one():
    """No run lays out a node nobody can find, nor the inside of a subgraph with problems. A subgraph node that
    compiled counts as usual, though it lacks an input here."""
    levels = [
        {"pair": {"x": "upper", "y": "upper"}},
        {"broken": {"x": "upper", "y": "upper", "z": "gone"}},
    ]
    nodes = {"found": "pair", "broken": "broken", "gone": "gone"}
    record = {"nodes": {node_id: {"node": used} for node_id, used in nodes.items()}}
    graph = Graph.compile(record, _nested(levels, upper))

    assert [each.found for each in graph.describe().nodes.values()].count(False) == 2
    assert graph.node_count == 2 + 1 + 1


def test_node_count_lays_nothing_out():
    """48 graphs inside one another that each use the next one twice come to 2**48 nodes, which no computer lays out."""
    levels = [{"s1": {"x": "upper", "y": "upper"}}]
    levels += [{f"s{n}": {"x": f"s{n - 1}", "y": f"s{n - 1}"}} for n in range(2, 48)]
    registry = _nested(levels, upper)

    assert _a_and_b(registry, "s47", "s47").node_count == 2**48


async def _streamed(graph: Graph[None]) -> None:
    async for _ in graph.with_inputs({"text": "a"}).stream():
        pass


def test_a_subgraphs_new_version_may_contain_its_previous_version():
    loud_v1 = subgraph("loud", make_graph(upper), title="Loud", description="For a test.")
    loud_v2 = subgraph(
        "loud",
        make_graph(("first", loud_v1), ("then", upper), edges=[("first.result", "then.text")]),
        title="Loud",
        description="For a test.",
        replaces=loud_v1,
    )
    graph = Graph.compile(make_graph(loud_v2), registry_of(upper, loud_v2))
    assert problems(graph) == []
    assert graph.run_sync({"text": "hi"}).outputs == {"result": "HI"}


def test_a_subgraph_that_contains_its_own_version_is_still_refused():
    loud_v1 = subgraph("loud", make_graph(upper), title="Loud", description="For a test.")
    looping = GraphRecord.model_validate(
        {
            "inputs": {"text": {}},
            "nodes": {
                "again": {"node": "loud", "version": 2, "inputs": {"text": {"graph_input": "text"}}}
            },
            "outputs": {"result": {"node": "again", "output": "result"}},
        }
    )
    loud_v2 = subgraph("loud", looping, title="Loud", description="For a test.", replaces=loud_v1)
    graph = Graph.compile(make_graph(loud_v2), registry_of(upper, loud_v2))
    assert problems(graph) == [("subgraph_contains_itself", ("nodes", "loud"))]


def test_a_circle_is_told_with_the_version_used_and_the_first_node_by_id_that_leads_back():
    """The record lists ``b`` first, and ``a`` leads back too. The version before it is on no circle."""
    loud_v1 = subgraph("loud", make_graph(upper), title="Loud", description="For a test.")
    loud_v2 = subgraph(
        "loud", _wraps("bac", "loud", 2), title="Loud", description="For a test.", replaces=loud_v1
    )
    (problem,) = Graph.compile(make_graph(loud_v2), registry_of(upper, loud_v2)).problems

    assert problem.type == "subgraph_contains_itself"
    assert problem.ctx == {"node_id": "loud", "node": "loud", "version": 2, "through": "a"}


@pytest.mark.parametrize(
    "given",
    [
        lambda record: record,
        lambda record: record.model_dump_json(),
        lambda record: record.model_dump_json().encode(),
        lambda record: record.model_dump(mode="json"),
    ],
    ids=["record", "text", "bytes", "dict"],
)
def test_a_subgraph_and_an_upgrade_take_a_record_in_every_form_graph_compile_does(given):
    record = make_graph(upper)
    registry = NodeRegistry()
    registry.add(upper)
    loud = registry.subgraph("loud", given(record), title="Loud", description="For a test.")
    assert (registry["loud"], loud.graph) == (loud, record)
    assert registry.upgrade(given(record), "upper") == Graph.compile(given(record), registry).record


def test_a_record_of_the_wrong_shape_given_to_a_subgraph_is_refused_as_graph_compile_refuses_it():
    with pytest.raises(InvalidCallError) as refused:
        subgraph("loud", {"nodes": {"shout": {}}}, title="Loud", description="For a test.")
    with pytest.raises(InvalidCallError) as by_compile:
        Graph.compile({"nodes": {"shout": {}}}, NodeRegistry())
    assert refused.value.problems == by_compile.value.problems


def test_a_subgraph_keeps_its_own_record_so_changing_the_callers_does_not_change_it():
    record = make_graph(upper)
    loud = subgraph("loud", record, title="Loud", description="For a test.")
    record.nodes["b"] = NodeRecord(node="exclaim", inputs={"text": input_entry({"constant": "x"})})  # type: ignore[index]
    record.nodes["upper"].inputs["text"] = input_entry({"constant": "y"})  # type: ignore[index]
    assert list(loud.graph.nodes) == ["upper"]
    assert loud.graph.nodes["upper"].inputs["text"] == input_entry({"graph_input": "text"})
    graph = Graph.compile(make_graph(loud), registry_of(upper, exclaim, loud))
    assert graph.run_sync({"text": "hi"}).outputs == {"result": "HI"}


def test_an_output_returned_inside_loops_is_offered_as_one_series_per_loop():
    deep = compile_graph(
        {"e": "deep-inner", "n": "count", "x": "exclaim"},
        [("e.result", "n.items"), ("e.result", "x.text")],
        outputs={"n": "n.result", "x": "x.result"},
    )
    assert deep.is_runnable and (
        deep.describe().nodes["n"].per_item_of,
        deep.describe().nodes["x"].per_item_of,
    ) == (
        SubgraphSource(node="e", inside=Source("w", "result")),
        SubgraphSource(node="e", inside=Source("c", "result")),
    )  # each loop is named by its series inside
    described = {
        inner: compile_graph({"e": inner}).describe().nodes["e"].outputs["result"]
        for inner in ("lines-inner", "deep-inner", "series-per-item-inner")
    }
    assert [(output.is_series, output.type) for output in described.values()] == [
        (True, "str"),
        (True, "str"),
        (True, "str"),
    ]  # the value inside; loops says how deep
    assert [output.loops for output in described.values()] == [
        [Source("w", "result")],
        [Source("w", "result"), Source("c", "result")],
        [Source("w", "result"), Source("c", "result")],
    ]


def test_a_place_inside_subgraph_nodes_is_named_as_each_of_their_graphs_names_it():
    """The node is always one of the graph's own, and ``inside`` is what the ``loops`` of the subgraph's output say."""

    @node("split")
    def split(text: str) -> Series[str]:
        return text.split()

    @node("loud")
    def loud(word: str) -> str:
        return word.upper()

    @node("total")
    def total(words: Series[str]) -> int:
        return len(words)

    each = subgraph(
        "each",
        make_graph(
            *(loud, total),
            edges=[],
            inputs={"words": ["loud.word", "total.words"]},
            outputs={"result": "loud.result", "total": "total.result"},
        ),
    )
    each_split = subgraph(
        "each-split", make_graph(split, loud, edges=[("split.result", "loud.word")])
    )
    both = subgraph(
        "both",
        make_graph(
            *(each, each_split),
            edges=[],
            inputs={"words": "each.words", "text": "each-split.text"},
            outputs={"given": "each.result", "split": "each-split.result"},
        ),
    )
    registry = registry_of(split, loud, total, each, each_split, both)
    graph = Graph.compile(
        make_graph(
            *(both, loud, loud),
            edges=[("both.given", "loud-1.word"), ("both.split", "loud-2.word")],
            outputs={"given": "both.given", "one": "loud-1.result", "two": "loud-2.result"},
        ),
        registry,
    )
    nodes = graph.describe().nodes
    given = {"node": "each", "inside": {"graph_input": "words"}}
    split_inside = {"node": "each-split", "inside": {"node": "split", "output": "result"}}
    assert nodes["loud-1"].model_dump(mode="json")["per_item_of"] == {
        "node": "both",
        "inside": given,
    }
    assert nodes["loud-2"].model_dump(mode="json")["per_item_of"] == {
        "node": "both",
        "inside": split_inside,
    }
    outputs = nodes["both"].model_dump(mode="json")["outputs"]
    assert [outputs[name]["loops"] for name in ("given", "split")] == [[given], [split_inside]]
    place = nodes["loud-1"].per_item_of
    assert isinstance(place, SubgraphSource)
    assert place.node in nodes and nodes["both"].outputs["given"].loops == [place.inside]
    assert nodes["loud-1"].inputs["word"].source.series == place
    assert graph.outputs["given"].loops == [place]
    saved = graph.describe().model_dump_json()
    assert type(graph.describe()).model_validate_json(saved) == graph.describe()
    assert graph.run_sync({"words": ["a"], "text": "b c"}).outputs == {
        "given": ["A"],
        "one": ["A"],
        "two": ["B", "C"],
    }


def test_a_series_from_a_subgraph_and_a_value_per_item_of_it_pair_up_item_by_item_as_in_one_graph():
    inside = compile_graph(
        {"e": "chars-and-upper-inner", "g": "greet"},
        [("e.chars", "g.text"), ("e.upper", "g.greeting")],
        outputs={"g": "g.result"},
    )
    inner, inner_edges = inner_nodes("chars-and-upper-inner")
    one_graph = compile_graph(
        {**inner, "g": "greet"},
        [*inner_edges, ("c.result", "g.text"), ("up.result", "g.greeting")],
        outputs={"g": "g.result"},
    )
    assert problems(inside) == problems(one_graph) == []
    assert (
        inside.describe().nodes["g"].per_item_of,
        one_graph.describe().nodes["g"].per_item_of,
    ) == (
        SubgraphSource(node="e", inside=Source("c", "result")),
        Source("c", "result"),
    )  # one loop, named by its series inside
    assert (
        inside.run_sync({"text": "ab"}).outputs
        == one_graph.run_sync({"text": "ab"}).outputs
        == {"g": ["A a", "B b"]}
    )


def test_a_table_returned_per_item_inside_a_subgraph_is_offered_as_a_series_of_tables():
    graph = compile_graph({"e": "table-per-item-inner"})
    tables = graph.describe().nodes["e"].outputs["result"]
    assert graph.problems == [] and (tables.is_series, tables.type, tables.loops) == (
        True,
        "Table",
        [Source("w", "result")],
    )


def test_a_branch_inside_a_subgraph_is_not_a_branch_of_the_subgraph_node():
    """A branch is a function node's output. A subgraph node's outputs are never branches.

    So two of its outputs can't share an input, even when they come from two branches of one node inside. Each may
    still be skipped, so ``describe()`` shows it as an output that may be skipped: ``"required": false`` with no
    ``default``. The skip reaches the nodes after the subgraph node.
    """
    last = compile_graph({"e": subgraph_of("decide")})
    assert {
        output.name: (output.required, output.default)
        for output in last.describe().nodes["e"].outputs.values()
    } == {"long": (False, MISSING), "short": (False, MISSING)}
    downstream = compile_graph({"e": "deciding-inner"}).describe().nodes["e"].outputs.values()
    # read from nodes after the branches inside, so they may be skipped too
    assert {output.name: output.required for output in downstream} == {
        "short": False,
        "long": False,
    }
    plain = compile_graph({"e": "shout-inner"}).describe().nodes["e"].outputs.values()
    assert [(output.name, output.required) for output in plain] == [("result", True)]
    joined = compile_graph(
        {"e": subgraph_of("decide"), "j": "exclaim"}, [("e.short", "j.text"), ("e.long", "j.text")]
    )
    assert problems(joined) == [("several_edges_into_one_input", ("nodes", "j", "inputs", "text"))]
    one = compile_graph({"e": subgraph_of("decide"), "j": "exclaim"}, [("e.long", "j.text")])
    assert one.run_sync({"text": "ab"}).results["j"] == {
        "result": None
    }  # "ab" is short, so j is skipped


def test_two_outputs_on_different_branches_inside_a_subgraph_are_merged_inside_it():
    """Wired outside, two outputs of one subgraph node can't share an input. Drawn flat, the same branches can.

    To merge them, merge inside the subgraph: ``deciding-inner`` wired as one graph runs as before.
    """
    inside = compile_graph(
        {"w": "words", "e": "deciding-inner", "j": "exclaim"},
        [("w.result", "e.text"), ("e.short", "j.text"), ("e.long", "j.text")],
    )
    inner, inner_edges = inner_nodes("deciding-inner")
    one_graph = compile_graph(
        {"w": "words", **inner, "j": "exclaim", "n": "count"},
        [
            ("w.result", "d.text"),
            *inner_edges,
            ("s.result", "j.text"),
            ("l.result", "j.text"),
            ("j.result", "n.items"),
        ],
    )
    assert problems(inside) == [("several_edges_into_one_input", ("nodes", "j", "inputs", "text"))]
    assert problems(one_graph) == []
    ran_flat = one_graph.run_sync({"text": "ab long cd"})
    assert ran_flat.results["j"] == {"result": ["ab!!", "LONG!", "cd!!"]}
    assert ran_flat.results["n"] == {"result": 3}


def test_two_collected_branches_of_a_loop_inside_a_subgraph_cannot_share_one_input_as_in_one_graph():
    collecting = [("n1.result", "g.value"), ("n2.result", "g.value")]
    nodes = {"n1": "count", "n2": "count", "g": "show"}
    inside = compile_graph(
        {"e": "words-deciding-inner", **nodes},
        [("e.short", "n1.items"), ("e.long", "n2.items"), *collecting],
    )
    inner, inner_edges = inner_nodes("words-deciding-inner")
    one_graph = compile_graph(
        {**inner, **nodes},
        [*inner_edges, ("s.result", "n1.items"), ("l.result", "n2.items"), *collecting],
    )
    # n1 and n2 are both called, whichever branch d took for a word. So both have a value, and g.value would get two
    assert (
        problems(inside)
        == problems(one_graph)
        == [("several_edges_into_one_input", ("nodes", "g", "inputs", "value"))]
    )


def test_two_lists_collected_from_different_branches_inside_a_subgraph_are_refused_as_in_one_graph():
    inside = compile_graph(
        {"w": "words", "e": "deciding-inner", "p": "pair"},
        [("w.result", "e.text"), ("e.short", "p.first"), ("e.long", "p.second")],
    )
    inner, inner_edges = inner_nodes("deciding-inner")
    one_graph = compile_graph(
        {"w": "words", **inner, "p": "pair"},
        [("w.result", "d.text"), *inner_edges, ("s.result", "p.first"), ("l.result", "p.second")],
    )
    # a word is short or long, so each list leaves some words out. p takes one item of each, but no word is in both.
    # The compiler follows each output of the subgraph node to the branch it needs inside.
    assert (
        problems(inside)
        == problems(one_graph)
        == [("series_from_different_branches", ("nodes", "p"))]
    )


def subgraph_of(node_id: str) -> str:
    """Returns the id of a subgraph made of the one node ``node_id``, and registers it the first time.

    The subgraph passes its ``text`` to the node, and returns the node's ``short`` and ``long``.
    """
    subgraph_id = f"only-{node_id}"
    if subgraph_id not in REGISTRY:
        record = chain(("d", node_id), outputs=("short", "long"))
        REGISTRY.add(
            subgraph(
                subgraph_id,
                GraphRecord.model_validate(record),
                title=subgraph_id.capitalize(),
                description=f"The {subgraph_id} node.",
            )
        )
    return subgraph_id


# -- running: once and per item, and constants, defaults and edges on a subgraph node --------------


def test_a_subgraph_runs_once_or_per_item_as_its_nodes_do_in_one_graph():
    run = compile_graph({"e": "shout-inner"}).run_sync({"text": "ab"})
    assert run.status == "complete" and run.outputs == {"result": "AB!"}
    graph = inside_a_loop("shout-inner")
    assert graph.describe().nodes["e"].per_item_of == Source("w", "result")
    run = graph.run_sync({"text": "ab cd"})
    assert run.status == "complete" and run.results["e"] == {"result": ["AB!", "CD!"]}
    assert (
        run.results["e"]["result"]
        == in_one_graph("shout-inner").run_sync({"text": "ab cd"}).results["ex"]["result"]
    )
    two = compile_graph({"a": "shout-inner", "b": "shout-inner"}, [("a.result", "b.text")])
    assert two.run_sync({"text": "x"}).outputs == {"result": "X!!"}


def test_two_uses_of_one_subgraph_keep_their_own_outcomes_when_one_is_called_once_and_one_per_item():
    """Two uses of one subgraph keep their own outcomes, when one is called once and the other once per item.

    ``shout-inner`` is compiled once and used twice. Each use has its own calls, and still does after a save.
    """
    graph = compile_graph(
        {"w": "words", "a": "shout-inner", "b": "shout-inner"},
        [("w.result", "b.text")],
        inputs={"once": "a.text", "text": "w.text"},
        outputs={"a": "a.result", "b": "b.result"},
    )
    run = graph.run_sync({"once": "xy", "text": "ab cd"})
    assert run.outputs == {"a": "XY!", "b": ["AB!", "CD!"]}
    assert Run.from_json(run.to_json(), graph).results == run.results


def test_a_constant_a_default_and_an_edge_on_a_subgraph_node_act_as_on_any_node():
    graph = compile_graph(
        {"w": "words", "e": "greet-inner"},
        [("w.result", "e.text")],
        constants={"e.greeting": "hej"},
    )
    assert graph.run_sync({"text": "ab cd"}).results["e"]["result"] == ["hej ab", "hej cd"]
    first = compile_graph({"e": "greet-inner"}, defaults={"e.greeting": "hi"})
    assert first.inputs["greeting"].default == "hi"
    assert first.run_sync({"text": "ab"}).outputs == {
        "result": "hi ab"
    }  # the subgraph node's default, offered to the caller
    assert first.run_sync({"text": "ab", "greeting": "yo"}).outputs == {"result": "yo ab"}
    assert inside_a_loop("greet-inner").run_sync({"text": "ab"}).results["e"]["result"] == [
        "hello ab"
    ]  # the default greet-inner's record gives greeting
    wired = compile_graph(
        {"w": "words", "g": "upper", "e": "greet-inner"},
        [("w.result", "e.text"), ("w.result", "g.text"), ("g.result", "e.greeting")],
    )
    assert wired.run_sync({"text": "ab cd"}).results["e"]["result"] == ["AB ab", "CD cd"]


def test_an_output_two_loops_deep_is_the_same_nested_list_alone_and_inside_a_subgraph():
    alone = (
        Graph.compile(INNER["deep-inner"], REGISTRY).run_sync({"text": "ab cd"}).outputs["result"]
    )
    assert alone == [["A", "B"], ["C", "D"]]  # two loops deep: a list for each word, in item order
    graph = compile_graph(
        {"e": "deep-inner", "n": "count", "x": "exclaim"},
        [("e.result", "n.items"), ("e.result", "x.text")],
        outputs={"n": "n.result", "x": "x.result"},
    )
    run = graph.run_sync({"text": "ab cd"})
    assert run.results["e"]["result"] == alone and run.results["n"]["result"] == [
        2,
        2,
    ]  # count is called once per word
    assert run.results["x"]["result"] == [["A!", "B!"], ["C!", "D!"]]
    assert compile_graph({"e": "series-per-item-inner"}).run_sync({"text": "ab cd"}).outputs == {
        "result": [["a", "b"], ["c", "d"]]
    }


def test_a_skipped_branch_inside_a_subgraph_skips_the_nodes_downstream_as_in_one_graph():
    graph = compile_graph(
        {"w": "words", "e": subgraph_of("decide"), "s": "exclaim", "l": "upper"},
        [("w.result", "e.text"), ("e.short", "s.text"), ("e.long", "l.text")],
        outputs={"s": "s.result", "l": "l.result"},
    )
    run = graph.run_sync({"text": "ab long"})
    assert (
        run.status == "complete"
        and run.results["s"]["result"] == ["ab!", None]
        and run.results["l"]["result"] == [None, "LONG"]
    )
    assert run.results["e"] == {"short": ["ab", None], "long": [None, "long"]}
    inside = compile_graph(
        {"w": "words", "e": "deciding-inner", "n": "count"},
        [("w.result", "e.text"), ("e.short", "n.items")],
    )
    assert (
        inside.run_sync({"text": "ab long cd"}).results["n"]["result"] == 2
    )  # the item whose branch was skipped is left out of what count collects


def test_an_item_whose_branch_was_skipped_outside_skips_the_inner_nodes_for_that_item():
    graph = compile_graph(
        {"w": "words", "d": "decide", "e": "shout-inner", "n": "count"},
        [("w.result", "d.text"), ("d.short", "e.text"), ("e.result", "n.items")],
    )
    run = graph.run_sync({"text": "ab long cd"})
    assert run.status == "complete" and run.results["e"] == {"result": ["AB!", None, "CD!"]}
    # skipped, not None: the item is left out of what count collects
    assert run.results["n"]["result"] == 2 and run.none_input_calls == []
    assert CALLS["upper"] == 2 and CALLS["exclaim"] == 2


def test_a_subgraph_nodes_count_adds_up_the_calls_and_skipped_calls_of_the_nodes_inside_it():
    """A subgraph node is never called itself, so its ``NodeComplete`` count is its inner nodes' added up.

    It was skipped when every call inside it was: ``skipped`` equals ``finished``.
    """
    graph = compile_graph(
        {"w": "words", "d": "decide", "e": "shout-inner", "x": "exclaim"},
        [("w.result", "d.text"), ("d.short", "e.text"), ("d.short", "x.text")],
        outputs={"e": "e.result", "x": "x.result"},
    )

    def complete(text: str) -> dict[tuple, tuple[int, int]]:
        return {
            e.loc: (e.count.finished, e.count.skipped)
            for e in stream(graph.with_inputs({"text": text}))
            if isinstance(e, NodeComplete) and e.loc not in {("w",), ("d",)}
        }

    assert complete("ab long cd") == {
        ("x",): (3, 1),
        ("e", "up"): (3, 1),
        ("e", "ex"): (3, 1),
        ("e",): (6, 2),
    }
    every_one_skipped = stream(graph.with_inputs({"text": "long longer"}))
    assert [e.loc for e in every_one_skipped if isinstance(e, NodeStart)] == [
        ("w",),
        ("d",),
    ]  # a skipped node is never started
    assert {
        e.loc: (e.count.finished, e.count.skipped)
        for e in every_one_skipped
        if isinstance(e, NodeComplete)
    } == {
        ("w",): (1, 0),
        ("d",): (2, 0),
        ("x",): (2, 2),
        ("e", "up"): (2, 2),
        ("e", "ex"): (2, 2),
        ("e",): (4, 4),
    }
    once = compile_graph({"e": "words-deciding-inner"}, inputs={"text": "e.text"})
    assert [
        (e.count.finished, e.count.skipped)
        for e in stream(once.with_inputs({"text": "ab long"}))
        if isinstance(e, NodeComplete) and e.loc == ("e",)
    ] == [(7, 2)]  # words, two decisions, and four calls after them, one per skipped branch
    skipped_once = compile_graph(
        {"d": "decide", "e": "shout-inner"}, [("d.short", "e.text")], inputs={"text": "d.text"}
    )
    assert [
        (e.count.finished, e.count.skipped)
        for e in stream(skipped_once.with_inputs({"text": "long"}))
        if isinstance(e, NodeComplete) and e.loc == ("e",)
    ] == [(2, 2)]
    nested = compile_graph(
        {"w": "words", "d": "decide", "e": "shout-wrapping"},
        [("w.result", "d.text"), ("d.short", "e.text")],
    )
    nested_complete = {
        e.loc: (e.count.finished, e.count.skipped)
        for e in stream(nested.with_inputs({"text": "ab long"}))
        if isinstance(e, NodeComplete)
    }
    assert (nested_complete[("e", "in")], nested_complete[("e",)]) == (
        (4, 2),
        (4, 2),
    )  # the calls inside a subgraph inside count too
    greeted = compile_graph(
        {"s": "sentences", "d": "decide", "e": "greet-each-word-inner"},
        [("s.result", "d.text"), ("s.result", "e.text"), ("d.short", "e.greeting")],
    )
    greeted_complete = {
        e.loc: (e.count.finished, e.count.skipped)
        for e in stream(greeted.with_inputs({"text": "hi;long one"}))
        if isinstance(e, NodeComplete)
    }
    assert (greeted_complete[("e", "g")], greeted_complete[("e",)]) == (
        (3, 2),
        (5, 2),
    )  # two calls of words and three greetings, two of them skipped


def test_a_series_input_inside_a_subgraph_collects_the_loop_its_subgraph_node_is_wired_to():
    graph = compile_graph(
        {"w": "words", "up": "upper", "e": "count-inner"},
        [("w.result", "up.text"), ("up.result", "e.items")],
    )
    assert graph.describe().nodes["e"].per_item_of is None
    assert graph.run_sync({"text": "ab cd ef"}).outputs == {"result": 3}
    per_document = compile_graph(
        {"s": "sentences", "w": "words", "e": "count-inner"},
        [("s.result", "w.text"), ("w.result", "e.items")],
    )
    assert per_document.run_sync({"text": "a b;c"}).outputs == {"result": [2, 1]}


def test_an_inner_node_given_none_is_listed_as_a_none_input_call_by_its_node_path():
    run = inside_a_loop("maybe-inner").run_sync({"text": "a none b"})
    assert run.status == "complete" and run.results["e"]["result"] == ["A", None, "B"]
    assert [(n.loc, n.input) for n in run.none_input_calls] == [(("e", 1, "up"), "text")]
    assert reads_the_same_saved_and_read_back(run)
    none_in = compile_graph(
        {"w": "words", "m": "maybe", "e": "shout-inner"},
        [("w.result", "m.text"), ("m.result", "e.text")],
    ).run_sync({"text": "a none"})
    assert none_in.results["e"]["result"] == ["A!", None]
    assert [(n.loc, n.input) for n in none_in.none_input_calls] == [
        (("e", 1, "up"), "text"),
        (("e", 1, "ex"), "text"),
    ]  # the nodes inside, as in one graph
    one_graph = compile_graph(
        {"w": "words", "m": "maybe", "up": "upper", "ex": "exclaim"},
        [("w.result", "m.text"), ("m.result", "up.text"), ("up.result", "ex.text")],
    ).run_sync({"text": "a none"})
    assert [(n.loc, n.input) for n in one_graph.none_input_calls] == [
        (("up", 1), "text"),
        (("ex", 1), "text"),
    ]


def test_the_item_limit_applies_inside_a_subgraph_and_is_raised_on_resume():
    graph = inside_a_loop("deep-inner")
    run = graph.run_sync({"text": "ab cdef"}, max_items=3)
    assert (
        run.status == "stopped"
        and run.cause.type == "item_limit"
        and run.cause.loc == ("e", 1, "c", 0)
    )
    resumed = Run.from_json(run.to_json(), graph).with_max_items(10).resume_sync()
    assert resumed.status == "complete" and resumed.results["e"]["result"] == [
        [["A", "B"]],
        [["C", "D", "E", "F"]],
    ]
    assert (
        Run.from_json(run.to_json(), graph).resume_sync().status == "stopped"
    )  # the item limit saved with the run still applies inside


# -- waiting inside, saved, and read back in another process ---------------------------------------

_CHILD = """
import importlib.util, json, sys
from conductor import Run
spec = importlib.util.spec_from_file_location("subgraph_nodes", {module!r})
nodes = importlib.util.module_from_spec(spec)
sys.modules["subgraph_nodes"] = nodes
spec.loader.exec_module(nodes)
graph = nodes.inside_a_loop("asking-inner")
run = Run.from_json(open({path!r}).read(), graph)
ids = [w.id for w in run.waiting]
half = run.with_answers(ids[0], "first").resume_sync()
open({path!r}, "w").write(half.to_json())
print(json.dumps({{"status": half.status, "ids": ids, "left": [w.id for w in half.waiting], "calls": dict(nodes.CALLS)}}))
"""


def test_a_waiting_subgraph_inside_a_loop_is_half_answered_in_another_process_and_finished(
    tmp_path: Path,
):
    graph = inside_a_loop("asking-inner")
    run = graph.run_sync({"text": "ab cd"})
    assert run.status == "waiting"
    ids = [w.id for w in run.waiting]
    assert ids[0].startswith("e@0/q~") and ids[1].startswith("e@1/q~")
    assert [w.loc for w in run.waiting] == [("e", 0, "q"), ("e", 1, "q")]
    assert run.results["e"] == {
        "result": [None, None]
    }  # the subgraph node's outputs are None until every inner call has an outcome
    path = tmp_path / "run.json"
    path.write_text(run.to_json())
    CALLS.clear()
    child = subprocess.run(
        [sys.executable, "-c", _CHILD.format(module=__file__, path=str(path))],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert child.returncode == 0, child.stderr
    assert json.loads(child.stdout) == {
        "status": "waiting",
        "ids": ids,
        "left": ids[1:],
        "calls": {},
    }  # the other process calls nothing again
    done = Run.from_json(path.read_text(), graph).with_answers(ids[1], "second").resume_sync()
    assert done.status == "complete" and done.results["e"]["result"] == ["first", "second"]
    assert CALLS == {}
    assert (
        Run.from_json(done.to_json(), graph).outputs == done.outputs
    )  # the subgraph node has no outcome of its own: its outputs are read from the inner outcomes
    assert sorted(json.loads(done.to_json())["outcomes"]) == [
        "e/q",
        "e/up",
        "w",
    ]  # an inner node is saved as any node is, under its node path


def test_a_wrong_answer_inside_a_subgraph_is_refused_at_the_id_it_was_given_for():
    graph = inside_a_loop("asking-inner")
    run = graph.run_sync({"text": "ab cd"})
    first, second = (w.id for w in run.waiting)
    with pytest.raises(InvalidCallError) as refused:
        run.with_answers(
            {"e@5/q": "x", "e@1/q~00000000": "y", "e@0/up": "z", "e@x/q": "w", "e@1/q@x": "v"}
        )
    assert [(p.type, p.loc) for p in refused.value.problems] == [
        ("not_waiting", ("answers", "e@5/q")),
        ("answer_stale", ("answers", "e@1/q~00000000")),
        ("not_waiting", ("answers", "e@0/up")),
        ("not_waiting", ("answers", "e@x/q")),
        ("not_waiting", ("answers", "e@1/q@x")),
    ]
    assert refused.value.problems[1].ctx["current"] == second
    with pytest.raises(InvalidCallError) as twice:
        run.with_answers({first: "a", "e@0/q": "b"})
    assert [(p.type, p.loc) for p in twice.value.problems] == [
        ("answer_given_twice", ("answers", "e@0/q"))
    ]
    assert run.with_answers("e@1/q", "by place").resume_sync().results["e"]["result"] == [
        None,
        "by place",
    ]
    with pytest.raises(InvalidCallError) as misplaced:
        run.with_answers("e/q@1", "an index after the node outside whose loop it is")
    assert [(p.type, p.loc) for p in misplaced.value.problems] == [
        ("not_waiting", ("answers", "e/q@1"))
    ]


@pytest.mark.parametrize(
    "waiting_id",
    [
        "",
        "~00000000",
        "/q",
        "e@0//q",
        "e@0/q/",
        "e@0/q.x",
        "e@01/q",
        "e@+1/q",
        "e@ 1/q",
        "e@1_0/q",
        "e@١/q",
    ],
    ids=[
        "empty",
        "no-node-id",
        "an-empty-node-id",
        "an-empty-node-id-after-an-index",
        "an-empty-node-id-at-the-end",
        "a-node-id-with-a-dot",
        "an-index-with-a-leading-zero",
        "an-index-with-a-plus",
        "an-index-with-a-space",
        "an-index-with-an-underscore",
        "an-index-in-another-script",
    ],
)
def test_a_waiting_id_with_a_node_id_or_an_item_index_the_run_would_not_write_names_no_call(
    waiting_id: str,
):
    """A node id is a name. An index Python's ``int`` reads, but that the run would write otherwise, names no item."""
    run = inside_a_loop("asking-inner").run_sync({"text": "ab cd"})
    with pytest.raises(InvalidCallError) as refused:
        run.with_answers(waiting_id, "x")
    assert [(p.type, p.loc) for p in refused.value.problems] == [
        ("not_waiting", ("answers", waiting_id))
    ]


# -- policy: an inner node is called, retried, timed out and cancelled as in one graph -------------


def test_an_inner_nodes_concurrency_limit_counts_its_calls_across_every_item_of_the_loop():
    run = inside_a_loop("fetch-inner").run_sync({"text": "a b c d e f"})
    assert run.status == "complete" and run.results["e"]["result"] == [
        "A?",
        "B?",
        "C?",
        "D?",
        "E?",
        "F?",
    ]
    # Policy(concurrency=2): two at once in the whole run, not two per item
    assert CALLS["fetch"] == 6 and AT_ONCE["peak"] == 2
    AT_ONCE.update(now=0, peak=0)
    assert (
        in_one_graph("fetch-inner").run_sync({"text": "a b c d e f"}).status == "complete"
        and AT_ONCE["peak"] == 2
    )


def test_a_hand_back_inside_a_subgraph_keeps_the_calls_on_threads_and_resume_repeats_none():
    graph = inside_a_loop("fetch-inner")
    events = stream(
        graph.with_inputs({"text": "a b c d"}),
        hand_back_when=lambda e: isinstance(e, NodeStart) and e.loc == ("e", "f"),
    )
    left = events[-1].run
    assert left.status == "running"
    assert (
        CALLS["fetch"] in (1, 2)
    )  # the calls that had a thread when the hand back came. Those still waiting for a thread were dropped
    assert left.results["e"] == {"result": [None, None, None, None]}
    resumed = Run.from_json(left.to_json(), graph).resume_sync()
    assert resumed.status == "complete" and resumed.results["e"]["result"] == [
        "A?",
        "B?",
        "C?",
        "D?",
    ]
    assert CALLS["fetch"] == 4  # the calls with an outcome were not made again


def test_the_run_timeout_stops_the_calls_inside_a_subgraph():
    graph = inside_a_loop("fetch-inner")
    run = graph.run_sync({"text": "a b c d"}, timeout=0.05)
    assert run.status == "timed_out" and run.cause.type == "run_timed_out"
    assert CALLS["fetch"] in (1, 2)  # the calls that had a thread before the deadline
    assert (
        Run.from_json(run.to_json(), graph).resume_sync().status == "complete"
        and CALLS["fetch"] == 4
    )


def test_an_inner_node_is_retried_by_its_own_policy():
    events = stream(inside_a_loop("flaky-inner").with_inputs({"text": "a b"}))
    assert events[-1].run.status == "complete" and events[-1].run.results["e"]["result"] == [
        "a~",
        "b~",
    ]
    assert CALLS["flaky"] == 4
    retries = sorted((e.loc, e.attempt, e.cause.loc) for e in events if isinstance(e, NodeRetry))
    assert retries == [
        (("e", "f"), 1, ("e", 0, "f")),
        (("e", "f"), 1, ("e", 1, "f")),
    ]  # the event names the node, and its cause the call


def test_an_inner_nodes_attempt_timeout_fails_the_run_at_its_node_path_and_keeps_the_other_items_outcomes():
    graph = inside_a_loop("stuck-inner")
    run = graph.run_sync({"text": "ok slow"})
    assert run.status == "failed" and run.cause.type == "timeout" and run.cause.loc == ("e", 1, "s")
    assert run.results["e"]["result"] == ["OK", None]
    CALLS.clear()
    assert Run.from_json(run.to_json(), graph).resume_sync().status == "failed" and CALLS == {
        "stuck": 1
    }  # only the call that failed


def test_a_failure_inside_a_subgraph_keeps_the_other_inner_outcomes_for_resume():
    graph = inside_a_loop("boom-inner")
    events = stream(graph.with_inputs({"text": "ok bad cd"}))
    run = events[-1].run
    assert (
        run.status == "failed" and run.cause.loc == ("e", 1, "b") and run.cause.type == "node_error"
    )
    assert run.results["e"] == {"result": ["OK", None, None]}
    assert reads_the_same_saved_and_read_back(run)
    assert [(e.loc, e.cause.loc) for e in events if isinstance(e, NodeFailed)] == [
        (("e", "b"), ("e", 1, "b"))
    ]  # the event names the node, and its cause the call
    again = Run.from_json(run.to_json(), graph).resume_sync()
    # only the failed call is made again
    assert again.status == "failed" and CALLS["upper"] == 3 and CALLS["boom"] == 3


def test_a_checkpoint_taken_mid_run_resumes_with_no_inner_call_repeated():
    graph = inside_a_loop("fetch-inner")
    events = stream(graph.with_inputs({"text": "a b c d"}), checkpoint_every=0.01)
    assert events[-1].run.status == "complete" and CALLS["fetch"] == 4
    mid = next(
        e.run
        for e in events
        if isinstance(e, RunCheckpoint) and 0 < _outcome_count(e.run, "e", "f") < 4
    )
    assert mid.status == "running"
    with_outcome = _outcome_count(mid, "e", "f")
    resumed = Run.from_json(
        mid.to_json(), graph
    ).resume_sync()  # as a process that died during the run would
    assert resumed.status == "complete" and resumed.results["e"]["result"] == [
        "A?",
        "B?",
        "C?",
        "D?",
    ]
    # only the calls the checkpoint has no outcome for
    assert CALLS["fetch"] == 4 + (4 - with_outcome)


def _outcome_count(run, subgraph_node: str, node_id: str) -> int:
    """Returns how many calls of the inner node ``node_id`` of ``subgraph_node`` have an outcome in ``run``."""
    return run.progress.nodes[f"{subgraph_node}/{node_id}"].finished


# -- one address: a node path and item indexes -----------------------------------------------------


def test_an_inner_node_sends_its_events_once_by_its_node_path_as_in_one_graph():
    events = stream(inside_a_loop("asking-inner").with_inputs({"text": "ab cd"}))
    starts = [e.loc for e in events if isinstance(e, NodeStart)]
    assert starts == [
        ("w",),
        ("e",),
        ("e", "up"),
        ("e", "q"),
    ]  # once per node, however many items: the subgraph node first
    assert [(e.loc, e.count.finished) for e in events if isinstance(e, NodeComplete)] == [
        (("w",), 1),
        (("e", "up"), 2),
    ]
    flat_events = stream(in_one_graph("asking-inner").with_inputs({"text": "ab cd"}))
    assert [e.loc for e in flat_events if isinstance(e, NodeStart)] == [("outer",), ("up",), ("q",)]
    waiting = [e.waiting for e in events if isinstance(e, NodeWaiting)]
    assert [w.id for w in waiting] == [w.id for w in events[-1].run.waiting] and waiting[1].loc == (
        "e",
        1,
        "q",
    )
    assert {e.loc for e in events if isinstance(e, (NodeStart, NodeComplete, NodeWaiting))} == {
        ("w",),
        ("e",),
        ("e", "up"),
        ("e", "q"),
    }  # node paths only, no item index
    assert {e.loc for e in events if isinstance(e, NodeWaiting)} == {
        ("e", "q")
    }  # the event names the node, and its waiting call the call
    assert isinstance(events[-1], RunEnd) and events[-1].status == "waiting"
    answered = events[-1].run.with_answers({w.id: "yes" for w in waiting})
    later = stream(answered)
    assert not [
        e for e in later if isinstance(e, NodeStart)
    ]  # every node started in the first resume()
    assert [(e.loc, e.count.finished) for e in later if isinstance(e, NodeComplete)] == [
        (("e", "q"), 2),
        (("e",), 4),
    ]  # the subgraph node's count is its inner nodes' added up: up's two calls and q's two


def test_a_subgraph_inside_a_subgraph_is_addressed_by_its_node_path():
    graph = inside_a_loop("wrapping")
    assert list(graph.outputs) == ["result"]
    run = graph.run_sync({"text": "ab cd"})
    ids = [w.id for w in run.waiting]
    assert (
        ids[0].startswith("e@0/in/q~")
        and ids[1].startswith("e@1/in/q~")
        and run.waiting[1].loc == ("e", 1, "in", "q")
    )
    with pytest.raises(InvalidCallError) as refused:
        run.with_answers("e@1/in/q~00000000", "x")
    assert refused.value.problems[0].loc == ("answers", "e@1/in/q~00000000")
    done = (
        Run.from_json(run.with_answers({ids[1]: "two"}).resume_sync().to_json(), graph)
        .with_answers(ids[0], "one")
        .resume_sync()
    )
    assert (
        done.status == "complete"
        and done.outputs == {"result": ["one", "two"]}
        and CALLS["upper"] == 2
    )


# -- reuse: again reuses inside a subgraph what it reuses in one graph -----------------------------


def test_again_calls_inside_a_subgraph_only_what_it_calls_in_one_graph_after_a_change_or_an_insert():
    for graph, at in (
        (inside_a_loop("shout-inner"), ("e", "result")),
        (in_one_graph("shout-inner"), ("ex", "result")),
    ):
        run = graph.run_sync({"text": "ab cd ef"})
        CALLS.clear()
        assert run.again_sync({"text": "ab xx ef"}).results[at[0]][at[1]] == ["AB!", "XX!", "EF!"]
        assert CALLS == {"words": 1, "upper": 1, "exclaim": 1}
        CALLS.clear()
        assert run.again_sync({"text": "zz ab cd ef"}).results[at[0]][at[1]] == [
            "ZZ!",
            "AB!",
            "CD!",
            "EF!",
        ]
        assert CALLS == {"words": 1, "upper": 1, "exclaim": 1}
        CALLS.clear()
        assert (
            Run.from_json(run.again_sync({"text": "ab"}).to_json(), graph)
            .again_sync({"text": "ab cd"})
            .status
            == "complete"
        )
        assert CALLS == {
            "words": 2,
            "upper": 1,
            "exclaim": 1,
        }  # outcomes of the previous run that were not reused are saved, and reused later


def test_an_inner_node_whose_policy_forbids_reuse_is_called_again_by_again():
    run = inside_a_loop("stamped-inner").run_sync({"text": "ab cd"})
    CALLS.clear()
    assert run.again_sync().results["e"]["result"] == ["AB", "CD"]
    assert CALLS == {
        "stamp": 2
    }  # the subgraph node is never reused whole: stamp is called again, upper is reused


def test_two_documents_with_the_same_line_each_keep_their_own_answer_inside_a_subgraph():
    graph = inside_a_loop("lines-inner", "sentences")  # a question per word of each document
    run = graph.run_sync({"text": "a b;a c"})
    run = run.with_answers(
        {w.id: f"doc{w.loc[1]}:{w.inputs['text']}" for w in run.waiting}
    ).resume_sync()
    assert run.status == "complete" and run.results["e"]["result"] == [
        ["doc0:a", "doc0:b"],
        ["doc1:a", "doc1:c"],
    ]
    changed = run.again_sync({"text": "a b d;a c"})
    assert [w.loc[:2] for w in changed.waiting] == [
        ("e", 0)
    ] * 3  # document 0 changed, so its lines are asked again, as in one graph
    assert changed.with_answers({w.id: "new" for w in changed.waiting}).resume_sync().results["e"][
        "result"
    ] == [["new", "new", "new"], ["doc1:a", "doc1:c"]]
    inserted = run.again_sync({"text": "x;a b;a c"})
    assert [(w.loc, w.inputs["text"]) for w in inserted.waiting] == [(("e", 0, "q", 0), "x")]
    assert inserted.with_answers(inserted.waiting[0], "x").resume_sync().results["e"]["result"] == [
        ["x"],
        ["doc0:a", "doc0:b"],
        ["doc1:a", "doc1:c"],
    ]
    swapped = run.again_sync({"text": "a c;a b"})
    assert swapped.status == "complete" and swapped.results["e"]["result"] == [
        ["doc1:a", "doc1:c"],
        ["doc0:a", "doc0:b"],
    ]
    flat_run = in_one_graph("lines-inner", "sentences").run_sync({"text": "a b;a c"})
    flat_run = flat_run.with_answers(
        {w.id: f"doc{w.loc[1]}:{w.inputs['text']}" for w in flat_run.waiting}
    ).resume_sync()
    assert flat_run.again_sync({"text": "a c;a b"}).results["q"]["result"] == [
        ["doc1:a", "doc1:c"],
        ["doc0:a", "doc0:b"],
    ]  # the same, in one graph


def test_identical_items_reuse_their_answers_in_item_order_whichever_thread_finishes_first():
    graph = inside_a_loop("staggered-inner")
    run = graph.run_sync({"text": "ab ab ab"})
    run = run.with_answers({w.id: f"answer {w.loc[1]}" for w in run.waiting}).resume_sync()
    assert run.results["e"]["result"] == ["answer 0", "answer 1", "answer 2"]
    CALLS.clear()
    again = Run.from_json(
        run.to_json(), graph
    ).again_sync()  # stagger is called again, and its first call returns last
    assert again.status == "complete" and CALLS["stagger"] == 3 and CALLS["ask"] == 0
    assert again.results["e"]["result"] == ["answer 0", "answer 1", "answer 2"]
    CALLS.clear()
    longer = run.again_sync({"text": "zz ab ab ab"})
    assert [w.loc for w in longer.waiting] == [("e", 0, "q")]
    assert longer.results["e"]["result"] == [None, "answer 0", "answer 1", "answer 2"]


def test_reuse_reaches_a_subgraph_inside_a_subgraph_and_forget_forgets_every_inner_outcome():
    graph = inside_a_loop("wrapping")
    run = graph.run_sync({"text": "ab cd"})
    done = run.with_answers({w.id: w.inputs["text"].lower() for w in run.waiting}).resume_sync()
    assert done.outputs == {"result": ["ab", "cd"]}
    CALLS.clear()
    longer = done.again_sync({"text": "ab cd ef"})
    assert longer.status == "waiting" and CALLS == {"words": 1, "upper": 1, "ask": 1}
    assert [w.id.partition("~")[0] for w in longer.waiting] == ["e@2/in/q"]
    CALLS.clear()
    forgotten = done.with_inputs(forget=["e"]).resume_sync()
    assert forgotten.status == "waiting" and CALLS == {"upper": 2, "ask": 2}


@pytest.mark.parametrize("inner", ["shout-inner", "asking-inner", "wrapping"])
def test_results_name_each_inner_node_by_its_path_with_what_it_gave(inner):
    """``run.progress.nodes`` has the same names in the same order, and the JSON the same shape."""
    run = inside_a_loop(inner).run_sync({"text": "ab cd"})

    assert list(run.results) == list(run.progress.nodes)
    assert json.loads(run.results_to_json()) == run.results
    assert run.results["w"] == {"result": ["ab", "cd"]}
    returned = "e/in/up" if inner == "wrapping" else "e/up"
    assert run.results[returned] == {"result": ["AB", "CD"]}


@pytest.mark.parametrize(
    "inner",
    [
        "shout-inner",
        "maybe-inner",
        "lines-inner",
        "series-per-item-inner",
        "boom-inner",
    ],
)
def test_an_inner_node_shows_what_it_would_in_one_graph_whatever_loops_are_inside(inner):
    ids = inner_nodes(inner)[0]
    for text in ("ab cde", "a", ""):
        shown = inside_a_loop(inner).run_sync({"text": text}).results
        expected = in_one_graph(inner).run_sync({"text": text}).results
        assert {i: shown[f"e/{i}"] for i in ids} == {i: expected[i] for i in ids}


def test_an_inner_node_on_a_branch_not_taken_shows_none_for_that_item():
    run = inside_a_loop("words-deciding-inner").run_sync({"text": "ab cdefghij"})
    assert run.status == "complete"
    for branch, node_id in (("short", "s"), ("long", "l")):
        assert run.results[f"e/{node_id}"]["result"] == run.results["e"][branch]


def test_results_as_json_refuse_an_inner_value_with_no_json_form_at_its_path():
    @node("opens", title="Opens", description="For a test.")
    def opens(text: str) -> Any:
        return object()

    @node("closes", title="Closes", description="For a test.")
    def closes(handle: Any) -> str:
        return "closed"

    inside = subgraph(
        "inside", make_graph(opens, closes), title="Inside", description="For a test."
    )
    run = Graph.compile(make_graph(inside), registry_of(opens, closes, inside)).run_sync(
        {"text": "a"}
    )

    assert run.outputs_to_json() == '{"result":"closed"}'
    with pytest.raises(RunError) as refused:
        run.results_to_json()
    assert [(p.type, p.loc, p.ctx) for p in refused.value.problems] == [
        (
            "run_unwritable",
            ("results", "inside/opens", "result"),
            {"where": "inside/opens.result"},
        )
    ]


def test_forget_takes_one_inner_node_by_its_path_at_any_depth():
    graph = inside_a_loop("wrapping")
    run = graph.run_sync({"text": "ab cd"})
    done = run.with_answers({w.id: w.inputs["text"].lower() for w in run.waiting}).resume_sync()

    for forget, called in (
        (["e/in/up"], {"upper": 2}),
        (["e/in/q"], {"ask": 2}),
        (["e/in"], {"upper": 2, "ask": 2}),
        (["e/in/up", "e"], {"upper": 2, "ask": 2}),
    ):
        CALLS.clear()
        again = Run.from_json(done.to_json(), graph).again_sync(forget=forget)
        assert called == CALLS
        assert again.status == ("waiting" if "ask" in called else "complete")


@pytest.mark.parametrize("path", ["e/nope", "nope/up", "e/", "/e", "e//in", "e/in/up/x", "up", ""])
def test_forget_refuses_a_path_that_names_no_node(path):
    run = inside_a_loop("wrapping").run_sync({"text": "ab"})
    with pytest.raises(InvalidCallError) as refused:
        run.with_inputs(forget=["e/in/up", path])
    assert [(p.type, p.loc) for p in refused.value.problems] == [
        ("node_not_in_graph", ("forget", 1))
    ]


def test_a_previous_run_of_another_graph_is_reused_inside_a_subgraph_whose_nodes_are_unchanged():
    run = inside_a_loop("shout-inner").run_sync({"text": "ab cd"})
    edited = compile_graph(
        {"w": "words", "e": "shout-inner", "n": "count"},
        [("w.result", "e.text"), ("e.result", "n.items")],
    )
    CALLS.clear()
    assert (
        edited.with_inputs({"text": "ab cd"}, previous=run).resume_sync().results["n"]["result"]
        == 2
    )
    assert CALLS == {}


@pytest.mark.parametrize(
    ("nodes", "edges", "text", "series", "result"),
    [
        (
            {"w": "words", "t": "letters", "h": "height"},
            [("w.result", "t.text"), ("t.result", "h.table")],
            "ab c",
            Source("w", "result"),
            [2, 1],
        ),
        (
            {"e": "letters-per-word-inner", "h": "height"},
            [("e.result", "h.table")],
            "ab c",
            SubgraphSource(node="e", inside=Source("w", "result")),
            [2, 1],
        ),
        (
            {"s": "sheets", "h": "height"},
            [("s.result", "h.table")],
            "ab c",
            Source("s", "result"),
            [2, 1],
        ),
        (
            {"w": "words", "r": "record", "h": "height"},
            [("w.result", "r.text"), ("r.result", "h.table")],
            "ab c d",
            None,
            3,
        ),
        (
            {"e": "record-per-word-inner", "h": "height"},
            [("e.result", "h.table")],
            "ab c d",
            None,
            3,
        ),
    ],
    ids=[
        "tables in one graph",
        "tables returned inside a subgraph",
        "tables returned as a Series of tables",
        "records in one graph",
        "records returned inside a subgraph",
    ],
)
def test_values_returned_per_item_reach_a_table_input_wherever_they_are_returned(
    nodes: dict[str, str], edges: list[tuple[str, str]], text: str, series: str | None, result: Any
):
    """A table returned per item reaches a table input one per item; a value of any other type returned per item is
    collected into one table of records."""
    graph = compile_graph(nodes, edges)
    assert not graph.problems, graph.problems
    run = graph.run_sync({"text": text})
    assert (graph.describe().nodes["h"].per_item_of, run.status, run.results["h"]["result"]) == (
        series,
        "complete",
        result,
    )


# -- a subgraph node reads the same on a run and on that run saved and read back -------------------


def what_a_host_reads(run) -> tuple[Any, ...]:
    """Returns everything a host reads of ``run``."""
    waiting = [waiting_call.model_dump() for waiting_call in run.waiting]
    none_input_calls = [call.model_dump() for call in run.none_input_calls]
    return (
        run.status,
        run.results,
        waiting,
        none_input_calls,
        run.outputs if run.status == "complete" else None,
    )


def reads_the_same_saved_and_read_back(run) -> bool:
    assert what_a_host_reads(run) == what_a_host_reads(Run.from_json(run.to_json(), run.graph))
    return True


@pytest.mark.parametrize("inner", ["asking-inner", "lines-inner", "wrapping", "staggered-inner"])
@pytest.mark.parametrize("per_item", [False, True], ids=["once", "per item"])
def test_a_subgraph_reads_the_same_saved_and_read_back_whenever_it_waits_and_after_each_answer(
    inner: str, per_item: bool
):
    graph = inside_a_loop(inner, "sentences") if per_item else compile_graph({"e": inner})
    run = graph.run_sync({"text": "ab cd;ef"})
    assert run.status == "waiting" and reads_the_same_saved_and_read_back(run)
    while run.status == "waiting":
        first, *rest = run.waiting
        one = run.with_answers(
            first, "yes"
        )  # one answer, not resumed: what it completes reads the same saved and read back
        assert reads_the_same_saved_and_read_back(one) and what_a_host_reads(
            run
        ) == what_a_host_reads(
            Run.from_json(run.to_json(), run.graph)
        )  # and the run it was given to is unchanged
        answered = one.with_answers({waiting_call.id: "yes" for waiting_call in rest})
        assert reads_the_same_saved_and_read_back(answered)
        run = answered.resume_sync()
        assert reads_the_same_saved_and_read_back(run)
    assert run.status == "complete"


def test_an_answer_inside_a_subgraph_shows_in_its_results_before_resume_as_in_one_graph():
    in_subgraph, one_graph = (
        compile_graph({"e": "asking-inner"}).run_sync({"text": "a"}),
        compile_graph({"up": "upper", "q": "ask"}, [("up.result", "q.text")]).run_sync(
            {"text": "a"}
        ),
    )
    assert in_subgraph.with_answers(in_subgraph.waiting[0], "yes").results == {
        "e/up": {"result": "A"},
        "e/q": {"result": "yes"},
        "e": {"result": "yes"},
    }
    assert one_graph.with_answers(one_graph.waiting[0], "yes").results == {
        "up": {"result": "A"},
        "q": {"result": "yes"},
    }
    # the run the answer was given to has none
    assert in_subgraph.results["e"] == in_subgraph.results["e/q"] == {"result": None}


def test_the_item_limit_names_the_inner_call_that_returned_a_series_a_node_outside_loops_over():
    """The loc is the call inside the subgraph that returned the series, as a failure of that call's loc is.

    The series is named by the subgraph's output, ``e.result``, since the loop is outside the subgraph.
    """
    alone = compile_graph(
        {"e": "series-per-item-inner", "up": "upper"}, [("e.result", "up.text")]
    ).run_sync({"text": "ab cdef"}, max_items=3)
    in_a_loop = compile_graph(
        {"s": "sentences", "e": "series-per-item-inner", "up": "upper"},
        [("s.result", "e.text"), ("e.result", "up.text")],
    ).run_sync({"text": "a;b cdef"}, max_items=3)

    assert (alone.cause.type, alone.cause.loc, alone.cause.ctx["series"]) == (
        "item_limit",
        ("e", "c", 1),
        "e.result",
    )
    assert (in_a_loop.cause.type, in_a_loop.cause.loc) == ("item_limit", ("e", 1, "c", 1))


def test_a_run_stopped_at_the_item_limit_keeps_the_calls_on_threads_inside_a_subgraph_in_its_results():
    graph = compile_graph(
        {"e": "fetch-words-inner", "many": "words", "each": "upper"},
        [("many.result", "each.text")],
        inputs={"few": "e.text", "many": "many.text"},
        outputs={"e": "e.result", "each": "each.result"},
    )
    stopped = graph.run_sync({"few": "a b", "many": "x y z"}, max_items=2)
    assert stopped.status == "stopped" and stopped.cause.loc == ("many",)
    assert stopped.results["e"] == {"result": ["a?", "b?"]} and reads_the_same_saved_and_read_back(
        stopped
    )


def test_every_checkpoint_inside_a_subgraph_read_back_reads_the_same_saved_again_whichever_calls_returned():
    graph = inside_a_loop("upper-fetch-inner")
    events = stream(graph.with_inputs({"text": "a b c d"}), checkpoint_every=0.01)
    read_back = [
        Run.from_json(event.run.to_json(), graph)
        for event in events
        if isinstance(event, RunCheckpoint)
    ]  # running only while the stream goes on
    assert read_back and all(
        run.status != "running" and reads_the_same_saved_and_read_back(run) for run in read_back
    )


@pytest.mark.parametrize("inner", ["two-asks-inner", "three-asks-inner"])
@pytest.mark.parametrize("per_item", [False, True], ids=["once", "per item"])
def test_answers_given_at_once_to_subgraphs_side_by_side_inside_another_complete_the_outer_subgraph(
    inner: str, per_item: bool
):
    nodes = {"w": "words", "e": inner} if per_item else {"e": inner}
    graph = compile_graph(
        nodes,
        [("w.result", f"e.{name}") for name in compile_graph({"e": inner}).inputs]
        if per_item
        else [],
    )
    assert not graph.problems, graph.problems
    run = graph.run_sync(dict.fromkeys(graph.inputs, "ab cd"))
    answered = run.with_answers({waiting_call.id: "yes" for waiting_call in run.waiting})
    assert reads_the_same_saved_and_read_back(answered)
    assert all(
        value == (["yes", "yes"] if per_item else "yes") for value in answered.results["e"].values()
    )
    # all but the first: no subgraph around it completes
    some = run.with_answers({waiting_call.id: "yes" for waiting_call in run.waiting[1:]})
    assert reads_the_same_saved_and_read_back(some) and reads_the_same_saved_and_read_back(
        some.with_answers(run.waiting[0], "yes")
    )


def test_a_subgraph_used_twice_runs_one_node_with_one_code_fingerprint_asking_one_question_in_two_places():
    """Two uses of one subgraph, neither inside a loop, call the same nodes with the same code.

    So the calls of the node inside each one, given the same inputs, have one fingerprint in a saved run, and their
    waiting ids differ only by where the call is.
    """
    run = Graph.compile(INNER["two-asks-inner"], REGISTRY).run_sync({"text": "ab"})
    outcomes = json.loads(run.to_json())["outcomes"]
    assert outcomes["f/up"]["fingerprints"] == outcomes["g/up"]["fingerprints"]
    assert outcomes["f/q"]["fingerprints"] == outcomes["g/q"]["fingerprints"]
    first, second = (waiting_call.id.split("~") for waiting_call in run.waiting)
    assert (first[0], second[0]) == ("f/q", "g/q") and first[1] == second[1]


def test_a_node_inside_a_subgraph_is_called_again_when_the_subgraph_node_moves_into_a_loop_as_in_one_graph():
    """A node's code fingerprint covers the loops it runs in, those around its subgraph node too.

    So an earlier call made once for the whole text isn't reused once the call is per word, even with the same
    argument. The same goes for the node drawn in the graph itself.
    """
    for once, per_word in [
        (compile_graph({"e": "shout-inner"}), inside_a_loop("shout-inner")),
        (
            compile_graph({"up": "upper"}),
            compile_graph({"w": "words", "up": "upper"}, [("w.result", "up.text")]),
        ),
    ]:
        first = once.run_sync({"text": "ab"})
        CALLS.clear()
        per_word.with_inputs({"text": "ab"}, previous=first).resume_sync()
        assert CALLS["upper"] == 1


def _split_and_upper(loop_inside_the_subgraph: bool) -> Graph[Any]:
    """Returns ``split -> s`` with ``s`` the subgraph of ``upper``, or ``s`` alone with ``split -> upper`` inside.

    Either way ``upper`` is called once per word, and it is ``s/upper`` in a run.
    """
    registry = registry_of(words, upper)
    inner = (
        make_graph(words, upper, edges=[("words.result", "upper.text")])
        if loop_inside_the_subgraph
        else make_graph(upper)
    )
    registry.add(subgraph("s", inner, title="S", description="The s node."))
    record = (
        make_graph(registry["s"], inputs={"text": "s.text"}, outputs={"r": "s.result"})
        if loop_inside_the_subgraph
        else make_graph(
            words, registry["s"], edges=[("words.result", "s.text")], outputs={"r": "s.result"}
        )
    )
    graph = Graph.compile(record, registry)
    assert not graph.problems, graph.problems
    return graph


def test_a_loop_moved_from_around_a_subgraph_node_to_inside_its_graph_calls_the_node_inside_again():
    """The loops around the subgraph and those inside it are hashed apart, so the two never write the same text.

    Drawn in one graph, the loop inside would be over ``s/words.result``, not ``words.result``.
    """
    around, inside = _split_and_upper(False), _split_and_upper(True)
    first = around.run_sync({"text": "ab cd"})
    assert first.outputs == inside.run_sync({"text": "ab cd"}).outputs == {"r": ["AB", "CD"]}
    CALLS.clear()
    inside.with_inputs({"text": "ab cd"}, previous=first).resume_sync()
    assert CALLS["upper"] == 2


def test_three_hundred_answers_given_at_once_inside_one_subgraph_complete_it():
    run = compile_graph({"e": "lines-inner"}).run_sync(
        {"text": " ".join(f"w{i}" for i in range(300))}
    )
    answered = run.with_answers({waiting_call.id: "yes" for waiting_call in run.waiting})
    assert answered.results["e"] == {
        "result": ["yes"] * 300
    } and reads_the_same_saved_and_read_back(answered)


def _said_of(events, node_id: str) -> list[tuple[str, tuple]]:
    return [
        (event.type, event.loc) for event in events if getattr(event, "loc", ())[:1] == (node_id,)
    ]


def test_a_subgraph_with_no_output_sends_the_same_events_on_a_fresh_run_and_on_one_read_back_before_any_call():
    graph = compile_graph({"e": "quiet-inner"})
    said = [
        ("node_start", ("e",)),
        ("node_start", ("e", "n")),
        ("node_complete", ("e", "n")),
        ("node_complete", ("e",)),
    ]
    assert _said_of(stream(graph.with_inputs({"text": "x"})), "e") == said
    assert (
        _said_of(stream(Run.from_json(graph.with_inputs({"text": "x"}).to_json(), graph)), "e")
        == said
    )


def test_a_subgraph_with_no_output_completes_when_its_inner_nodes_do_and_not_before():
    graph = compile_graph({"q": "ask", "e": "quiet-inner"}, [("q.result", "e.text")])
    CALLS.clear()
    waiting = graph.run_sync({"text": "x"})
    first = stream(graph.with_inputs({"text": "x"}))
    assert (waiting.status, _said_of(first, "e"), CALLS["note"]) == ("waiting", [], 0)
    for run in (waiting, Run.from_json(waiting.to_json(), graph)):
        said = _said_of(stream(run.with_answers(run.waiting[0].id, "y")), "e")
        assert said == [
            ("node_start", ("e",)),
            ("node_start", ("e", "n")),
            ("node_complete", ("e", "n")),
            ("node_complete", ("e",)),
        ]


def test_a_subgraph_of_no_nodes_runs_to_empty_results_as_a_graph_of_no_nodes_does():
    registry = registry_of(upper)
    registry.add(
        subgraph(
            "nothing",
            GraphRecord.model_validate({"nodes": {}}),
            title="Nothing",
            description="The nothing node.",
        )
    )
    alone = Graph.compile({"nodes": {}}, registry).run_sync()
    graph = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {
                "u": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
                "e": {"node": "nothing"},
            },
        },
        registry,
    )
    run = graph.run_sync({"text": "x"})
    assert graph.problems == [] and (alone.status, alone.results) == ("complete", {})
    assert (run.status, run.results) == ("complete", {"u": {"result": "X"}, "e": {}})
    assert Run.from_json(run.to_json(), graph).results == run.results


# -- the labels on a graph's own ports ---------------------------------------------


@node("shout-labelled", title="Shout", description="For a test.")
def shout_labelled(line: Annotated[str, Param(title="Line", description="One line.")]) -> str:
    return line.upper()


def _labelled_record(**input_labels: Any) -> GraphRecord:
    """``shout-labelled`` on its own, its graph input ``text`` labelled with ``input_labels``, and its graph output
    titled "Loud text" and carrying a ``display``."""
    return GraphRecord.model_validate(
        {
            "inputs": {"text": input_labels},
            "nodes": {"s": {"node": "shout-labelled", "inputs": {"line": {"graph_input": "text"}}}},
            "outputs": {
                "result": {
                    "node": "s",
                    "output": "result",
                    "title": "Loud text",
                    "display": {"x": 1},
                }
            },
        }
    )


def _labels(port: PortDescription) -> tuple[str | None, str | None, dict[str, Any]]:
    return port.title, port.description, port.display


def test_a_graph_port_shows_its_records_labels_and_else_the_labels_of_the_node_port_behind_it():
    """A graph input's or output's title and description are the record's, where it gives them, and else the node
    port's. ``display`` is the record's alone, passed on as it is."""
    registry = registry_of(shout_labelled)
    relabelled = Graph.compile(_labelled_record(title="Text", display={"y": 2}), registry)
    plain = Graph.compile(_labelled_record(), registry)

    assert _labels(relabelled.inputs["text"]) == ("Text", "One line.", {"y": 2})
    assert _labels(plain.inputs["text"]) == ("Line", "One line.", {})
    assert _labels(plain.outputs["result"]) == ("Loud text", None, {"x": 1})
    assert "display" not in plain.inputs["text"].model_dump(mode="json")


def test_a_subgraph_nodes_ports_show_the_labels_its_record_gives_its_graph_ports():
    """Wherever a subgraph node's ports are shown, in the palette and in the graph that uses it, they carry the
    labels its record gives. A graph input of the outer graph that feeds one shows its title, while the ``display``
    stays with the record that declares it."""
    registry = registry_of(shout_labelled)
    registry.subgraph(
        "loud",
        _labelled_record(title="Text", display={"y": 2}),
        title="Loud",
        description="For a test.",
    )
    outer = Graph.compile(make_graph(registry["loud"]), registry)
    described = outer.describe().nodes["loud"]
    palette = registry.describe().nodes["loud"]

    assert [_labels(port) for port in palette.inputs.values()] == [("Text", "One line.", {"y": 2})]
    assert [_labels(port) for port in palette.outputs.values()] == [("Loud text", None, {"x": 1})]
    assert [_labels(node_input.port) for node_input in described.inputs.values()] == [
        ("Text", "One line.", {"y": 2})
    ]
    assert [_labels(port) for port in described.outputs.values()] == [("Loud text", None, {"x": 1})]
    assert _labels(outer.inputs["text"]) == ("Text", "One line.", {})


def test_two_subgraph_inputs_with_other_labels_share_one_graph_input_titled_by_the_outer_record_or_their_agreement():
    """Labels never stop a graph from compiling. Two subgraph inputs whose records give one graph input other
    titles and displays still share it. It shows the outer record's title, else the title both give, else none."""
    registry = registry_of(shout_labelled)
    registry.subgraph(
        "left",
        _labelled_record(title="Text", display={"x": 1}),
        title="Left",
        description="For a test.",
    )
    registry.subgraph(
        "right", _labelled_record(title="Words"), title="Right", description="For a test."
    )
    registry.subgraph(
        "same", _labelled_record(title="Text"), title="Same", description="For a test."
    )

    def sharing(other: str, **outer_labels: Any) -> Graph[None]:
        record = make_graph(
            registry["left"],
            registry[other],
            edges=[],
            inputs={"text": ("left.text", f"{other}.text")},
            outputs={"left": "left.result", other: f"{other}.result"},
        )
        labelled = record.model_copy(update={"inputs": {"text": GraphInputRecord(**outer_labels)}})
        return Graph.compile(labelled, registry)

    assert [graph.problems for graph in (sharing("right"), sharing("same"))] == [[], []]
    assert sharing("right").inputs["text"].title is None
    assert sharing("same").inputs["text"].title == "Text"
    assert sharing("right", title="Input").inputs["text"].title == "Input"
