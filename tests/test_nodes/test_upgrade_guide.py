"""Runs the functions of ``docs/upgrading-to-5.0.md``: the one that rewrites graphs of 4.7, and the one that lists runs."""

import json
import re
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import conductor_nodes
import pytest
from conductor import Graph, NodeRegistry

GUIDE = Path(__file__).parents[2] / "docs" / "upgrading-to-5.0.md"


def _pasted(name: str) -> Any:
    """The function of that name, as a reader pastes the block it is in."""
    blocks = re.findall(r"```python\n(.*?)```", GUIDE.read_text(), re.S)
    (block,) = [block for block in blocks if f"def {name}(" in block]
    page: dict[str, Any] = {}
    exec(compile(block, str(GUIDE), "exec"), page)
    return page[name]


@pytest.fixture(scope="module")
def for_5_0() -> Callable[[dict[str, Any]], dict[str, Any]]:
    rewrite: Callable[[dict[str, Any]], dict[str, Any]] = _pasted("for_5_0")
    return rewrite


def _from(node: str, output: str = "result") -> dict[str, Any]:
    return {"sources": [{"node": node, "output": output}]}


def _switch(cases: Any) -> dict[str, Any]:
    """A record of 4.7 with one ``control-switch``, whose last output is a graph output."""
    inputs = {
        "value": {"constant": "x"},
        "case": {"graph_input": "kind"},
        "cases": {"constant": cases},
    }
    return {
        "inputs": {"kind": {}},
        "nodes": {"switch": {"node": "control-switch", "inputs": inputs}},
        "outputs": {"rest": {"node": "switch", "output": "other"}},
    }


def test_a_graph_of_4_7_gives_the_outputs_it_gave(for_5_0):
    """The outputs expected here are those 4.7.0 gave for the record as it is written here."""
    record = {
        "inputs": {"n": {}, "text": {}},
        "nodes": {
            "above": {
                "node": "logic-compare",
                "inputs": {
                    "value": {"graph_input": "n"},
                    "relation": {"constant": "greater"},
                    "other": {"constant": 3},
                },
            },
            "decide": {
                "node": "control-decide",
                "inputs": {"value": {"graph_input": "text"}, "when": _from("above")},
            },
            "upper": {"node": "text-uppercase", "inputs": {"text": _from("decide", "if_true")}},
            "lower": {"node": "text-lowercase", "inputs": {"text": _from("decide", "if_false")}},
            "label": {
                "node": "control-choose",
                "inputs": {
                    "when": _from("above"),
                    "if_true": {"constant": "High"},
                    "if_false": {"constant": "Low"},
                },
            },
            "list": {"node": "text-list", "inputs": {"items": {"constant": ["a", "b"]}}},
            "join": {"node": "text-join", "inputs": {"parts": _from("list")}},
        },
        "outputs": {
            "upper": {"node": "upper", "output": "result"},
            "lower": {"node": "lower", "output": "result"},
            "joined": {"node": "join", "output": "result"},
            "label": {"node": "label", "output": "result"},
        },
    }

    graph = Graph.compile(for_5_0(record), conductor_nodes.registry)

    assert graph.problems == []
    assert graph.run_sync({"n": 5, "text": "Hi"}).outputs == {
        "upper": "HI",
        "lower": None,
        "joined": "a, b",
        "label": "High",
    }
    assert graph.run_sync({"n": 1, "text": "Hi"}).outputs == {
        "upper": None,
        "lower": "hi",
        "joined": "a, b",
        "label": "Low",
    }


def test_a_switch_of_4_7_sends_what_no_case_takes_to_else(for_5_0):
    graph = Graph.compile(for_5_0(_switch(["invoice"])), conductor_nodes.registry)

    assert graph.problems == []
    assert graph.run_sync({"kind": "letter"}).outputs == {"rest": "x"}
    assert graph.run_sync({"kind": "invoice"}).outputs == {"rest": None}


def test_a_case_called_else_gets_another_name_and_still_takes_the_text_else(for_5_0):
    """The outputs expected here are those 4.7.0 gave for the record as it is written here."""
    record = _switch(["else", "else_case"])
    record["nodes"]["up"] = {"node": "text-uppercase", "inputs": {"text": _from("switch", "else")}}
    record["outputs"] |= {
        "up": {"node": "up", "output": "result"},
        "else": {"node": "switch", "output": "else"},
        "else_case": {"node": "switch", "output": "else_case"},
    }

    graph = Graph.compile(for_5_0(record), conductor_nodes.registry)

    def given(kind: str) -> dict[str, Any]:
        outputs = graph.run_sync({"kind": kind}).outputs
        return {name: value for name, value in outputs.items() if value is not None}

    assert graph.problems == []
    assert given("else") == {"up": "X", "else": "x"}
    assert given("else_case") == {"else_case": "x"}
    assert given("letter") == {"rest": "x"}


@pytest.mark.parametrize(
    "record",
    [{}, _switch(None), _switch("abc"), _switch([1])],
    ids=["no-nodes", "no-cases", "a-text", "a-number"],
)
def test_a_draft_that_is_not_done_is_rewritten_with_its_faults_left_in(for_5_0, record):
    cases = record.get("nodes", {}).get("switch", {}).get("inputs", {}).get("cases")

    new = for_5_0(record)

    assert new.get("nodes", {}).get("switch", {}).get("inputs", {}).get("cases") == cases


def test_the_runs_to_end_are_those_of_a_graph_that_changes_itself_or_in_a_subgraph():
    def joined(**inputs: Any) -> dict[str, Any]:
        return {"nodes": {"join": {"node": "text-join", "inputs": inputs}}}

    def using(subgraph: str) -> dict[str, Any]:
        return {"nodes": {"sub": {"node": subgraph}}}

    registry = NodeRegistry()
    registry.add_subregistry(conductor_nodes.registry)
    registry.subgraph("old", joined())
    registry.subgraph("deep", using("old"))
    registry.subgraph("same", joined(separator={"constant": " "}))
    runs = {
        "switch": ("waiting", _switch(["invoice"])),
        "join": ("failed", joined()),
        "dash": ("running", joined(separator={"constant": "-"})),
        "wired": ("waiting", joined(separator={"graph_input": "by"})),
        "deep": ("waiting", using("deep")),
        "ended": ("complete", joined()),
        "space": ("waiting", joined(separator={"constant": " "})),
        "same": ("waiting", using("same")),
        "gone": ("waiting", using("a-node-you-took-out")),
    }

    with closing(sqlite3.connect(":memory:")) as connection:
        connection.execute("CREATE TABLE runs (id TEXT, status TEXT, graph TEXT)")
        connection.executemany(
            "INSERT INTO runs VALUES (?, ?, ?)",
            [(run_id, status, json.dumps(graph)) for run_id, (status, graph) in runs.items()],
        )
        found = list(_pasted("runs_to_end")(connection, registry))

    assert found == [
        ("switch", "waiting"),
        ("join", "failed"),
        ("dash", "running"),
        ("wired", "waiting"),
        ("deep", "waiting"),
    ]
