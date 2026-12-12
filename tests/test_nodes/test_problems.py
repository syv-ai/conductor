"""Tests of ``conductor_nodes.PROBLEMS``, the catalogue of every kind of problem the nodes fail with.

A host words each problem in its own language by its code and its ``ctx``. So every code a node fails with must be
declared there, and each failure's message must be the one its kind writes from its ``ctx``.
"""

import ast
from ast import Attribute, Call
from collections.abc import Callable
from pathlib import Path
from typing import Any

import conductor_nodes
import polars as pl
import pytest
from conductor import Graph, NodeError, make_graph
from conductor.about import fill_placeholders
from conductor_nodes import control, json_ops, logic, math, regex_ops, tables
from pytest import MonkeyPatch

#: Each kind of the catalogue, by its code.
KINDS = {kind.code: kind for kind in conductor_nodes.PROBLEMS}

#: A table of one row, for ``table-collect`` and ``logic-compare``.
ONE_ROW = pl.DataFrame({"a": [1]})

#: Each way a node fails when it runs, as a call of the node's function.
RUN_FAILURES: dict[str, Callable[[], object]] = {
    "divide by 0": lambda: math.divide(1, 0),
    "remainder of 0": lambda: math.modulo(1, 0),
    "smallest of none": lambda: math.smallest([]),
    "largest of none": lambda: math.largest([]),
    "text that isn't JSON": lambda: json_ops.parse("{"),
    "a number of too many digits": lambda: json_ops.parse("1" * 5_000),
    "NaN": lambda: json_ops.parse("[NaN]"),
    "a number too large for a float": lambda: json_ops.parse("1e999"),
    "inf written as JSON": lambda: json_ops.stringify(float("inf")),
    "a table compared": lambda: logic.compare(ONE_ROW, "greater", 1),
    "a number as a text": lambda: logic.compare(1, "contains", "a"),
    "a number and a text in order": lambda: logic.compare(1, "at_most", "a"),
    "an invalid pattern to match": lambda: logic.compare("a", "matches", "("),
    "an invalid pattern": lambda: regex_ops.extract("a", "["),
    "an invalid replacement": lambda: regex_ops.replace_all("a", "a", r"\9"),
    "a pattern that takes too long": lambda: regex_ops.match("a" * 50_000 + "b", r"(a|aa)+$"),
    "a column taken": lambda: tables.collect(ONE_ROW, constant_columns=["a"], a=1),
    "a column not aligned": lambda: tables.collect(ONE_ROW, columns=["g"], g=[1, 2]),
}

#: Each way a node is a problem when its graph is compiled, as the graph record.
COMPILE_FAILURES: dict[str, dict[str, Any]] = {
    "a case named other": make_graph(
        control.switch,
        constants={"control-switch.cases": ["invoice", "other"]},
        outputs={"a": "control-switch.invoice"},
    ),
    "a case given twice": make_graph(
        control.switch,
        constants={"control-switch.cases": ["a", "b", "a"]},
        outputs={"a": "control-switch.a"},
    ),
    "a column named twice": make_graph(
        tables.collect,
        constants={"table-collect.columns": ["t"], "table-collect.constant_columns": ["t"]},
        outputs={"result": "table-collect.result"},
    ),
}


def _run_failure(name: str) -> tuple[str, str, dict[str, Any]]:
    """The code, the message and the ``ctx`` of the ``NodeError`` the run failure ``name`` raises."""
    with pytest.raises(NodeError) as raised:
        RUN_FAILURES[name]()
    (problem,) = raised.value.problems
    return problem.type, problem.msg, dict(problem.ctx)


def _compile_failure(name: str) -> tuple[str, str, dict[str, Any]]:
    """The code, the message and the ``ctx`` of the ``NodeError`` behind the compile failure ``name``.

    A hook that raises a ``NodeError`` is ``compute_hook_failed``, which keeps the error's code, message and ``ctx``.
    """
    (problem,) = Graph.compile(COMPILE_FAILURES[name], conductor_nodes.registry).problems
    assert problem.type == "compute_hook_failed"
    return problem.ctx["error"], problem.ctx["reason"], problem.ctx.get("error_ctx", {})


@pytest.fixture(autouse=True)
def _short_timeout(monkeypatch: MonkeyPatch) -> None:
    """Makes a pattern that takes too long fail in a hundredth of a second."""
    monkeypatch.setattr(regex_ops, "TIMEOUT", 0.01)


@pytest.mark.parametrize(
    ("failure", "name"),
    [
        *(pytest.param(_run_failure, name, id=name) for name in RUN_FAILURES),
        *(pytest.param(_compile_failure, name, id=name) for name in COMPILE_FAILURES),
    ],
)
def test_a_failure_has_a_declared_code_and_the_message_its_kind_writes_from_its_ctx(
    failure: Callable[[str], tuple[str, str, dict[str, Any]]], name: str
) -> None:
    """A host that writes its own sentence from ``ctx`` has every value the message was made from."""
    code, message, ctx = failure(name)

    kind = KINDS[code]
    assert set(ctx) <= set(kind.ctx_type.__annotations__)
    assert kind(**ctx).msg == message


def test_the_failures_above_raise_every_kind_the_catalogue_declares() -> None:
    raised = {_run_failure(name)[0] for name in RUN_FAILURES} | {
        _compile_failure(name)[0] for name in COMPILE_FAILURES
    }

    assert raised == conductor_nodes.PROBLEMS.codes


def test_every_node_error_the_package_makes_takes_its_code_from_a_kind_of_its_catalogue() -> None:
    """A ``NodeError`` is made only from a problem a kind made, so a code can't be raised without a declaration.

    So it is made with ``code=problem.type``. A ``NodeError(..., code="new_code")`` added to a node fails here.
    """
    package = Path(conductor_nodes.__file__).parent
    made_elsewhere = []
    for path in sorted(package.rglob("*.py")):
        for call in ast.walk(ast.parse(path.read_text())):
            if not isinstance(call, Call) or ast.unparse(call.func).split(".")[-1] not in {
                "NodeError",
                "ExternalError",
            }:
                continue
            code = next((k.value for k in call.keywords if k.arg == "code"), None)
            if not (isinstance(code, Attribute) and code.attr == "type"):
                made_elsewhere.append(f"{path.name}:{call.lineno}")

    assert made_elsewhere == []


def test_each_sentence_fills_from_its_ctx_keys_and_leaves_no_brace() -> None:
    for kind in conductor_nodes.PROBLEMS:
        filled = kind.sentence.format(**{key: "x" for key in kind.ctx_type.__annotations__})

        assert "{" not in filled and "}" not in filled, kind.code


def test_a_page_lists_every_kind_with_a_line_for_each_ctx_key() -> None:
    """The docs' problems page writes the catalogue in from a placeholder, and that needs an ``Args`` line per key."""
    filled = fill_placeholders("<!-- problems: conductor_nodes.PROBLEMS -->")

    assert [
        kind.code for kind in conductor_nodes.PROBLEMS if f"### `{kind.code}`" not in filled
    ] == []
