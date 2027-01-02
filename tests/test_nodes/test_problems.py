"""Tests of ``conductor_nodes.PROBLEMS``, the catalogue of every kind of problem the nodes fail with.

A host words each problem in its own language by its type and its ``ctx``. So every type a node fails with must be
declared there, and each failure's message must be the one its kind writes from its ``ctx``.
"""

import ast
import importlib
from ast import Attribute, Call, Module, Name, expr, walk
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import conductor_nodes
import polars as pl
import pytest
from conductor import (
    PROBLEMS,
    Graph,
    GraphRecord,
    NodeError,
    Problem,
    ProblemCatalogue,
    ProblemKind,
    make_graph,
)
from conductor.about import fill_placeholders
from conductor_nodes import control, json_ops, logic, math, regex_ops, series, tables, text
from pytest import MonkeyPatch

from tests.test_core.sentences import wrong_fills

#: The function behind ``NodeError.from_problem`` and ``ExternalError.from_problem``.
_FROM_PROBLEM = vars(NodeError)["from_problem"].__func__

#: What a name that isn't in a module's namespace stands for.
_UNKNOWN = object()

#: Each kind of the catalogue, by its type.
KINDS = {kind.type: kind for kind in conductor_nodes.PROBLEMS}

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
    "a number of too many digits written as JSON": lambda: json_ops.stringify([10**4_300]),
    "a table compared": lambda: logic.compare(ONE_ROW, "greater", 1),
    "a number as a text": lambda: logic.compare(1, "contains", "a"),
    "a number and a text in order": lambda: logic.compare(1, "at_most", "a"),
    "an invalid pattern to match": lambda: logic.compare("a", "matches", "("),
    "an invalid pattern": lambda: regex_ops.extract("a", "["),
    "an invalid replacement": lambda: regex_ops.replace_all("a", "a", r"\9"),
    "a group name the pattern doesn't have": lambda: regex_ops.replace_all("a", "(a)", r"\g<x>"),
    "a pattern that takes too long": lambda: regex_ops.match("a" * 50_000 + "b", r"(a|aa)+$"),
    "a column taken": lambda: tables.collect(ONE_ROW, constant_columns=["a"], a=1),
    "tables of other columns": lambda: series.stack([ONE_ROW, pl.DataFrame({"b": [1], "c": [2]})]),
    "tables with their columns in another order": lambda: series.stack(
        [pl.DataFrame({"a": [1], "b": [2]}), pl.DataFrame({"b": [1], "a": [2]})]
    ),
    "a column not aligned": lambda: tables.collect(ONE_ROW, columns=["g"], g=[1, 2]),
}

#: Each way a node is a problem when its graph is compiled, as the graph record.
COMPILE_FAILURES: dict[str, GraphRecord] = {
    "a case named else": make_graph(
        control.switch,
        constants={"control-switch.cases": [{"name": "invoice"}, {"name": "else"}]},
    ),
    "a case with a name no port can have": make_graph(
        control.switch,
        constants={"control-switch.cases": [{"name": "3.5"}]},
    ),
    "a case given twice": make_graph(
        control.switch,
        constants={"control-switch.cases": [{"name": "a"}, {"name": "b"}, {"name": "a"}]},
    ),
    "two cases that match one text": make_graph(
        control.switch,
        constants={"control-switch.cases": [{"name": "a"}, {"name": "b", "equals": "a"}]},
    ),
    "a place with a name no input can have": make_graph(
        text.template, constants={"text-template.template": "{{a.b}}"}
    ),
    "a place named as the node's own input": make_graph(
        text.template, constants={"text-template.template": "{{template}}"}
    ),
    "a place with no end": make_graph(text.template, constants={"text-template.template": "{{a"}),
    "a column named twice": make_graph(
        tables.collect,
        constants={"table-collect.columns": ["t"], "table-collect.constant_columns": ["t"]},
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

    A hook that raises a ``NodeError`` is ``compute_hook_failed``, which keeps the error's type, message and ``ctx``.
    """
    (problem,) = Graph.compile(COMPILE_FAILURES[name], conductor_nodes.registry).problems
    assert problem.type == "compute_hook_failed"
    error_ctx = problem.ctx.get("error_ctx", {})
    assert isinstance(error_ctx, dict)
    return str(problem.ctx["error"]), str(problem.ctx["reason"]), error_ctx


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
    """A host that writes its own sentence from ``ctx`` has every value the message was made from.

    The kind's ``sentence``, filled from ``ctx`` as the reference says, is the message itself.
    """
    code, message, ctx = failure(name)

    kind = KINDS[code]
    assert set(ctx) <= set(kind.ctx_type.__annotations__)
    assert kind(**ctx).msg == message
    assert wrong_fills(kind, Problem(type=code, msg=message, ctx=ctx)) == []


def test_the_failures_above_raise_every_kind_the_catalogue_declares() -> None:
    raised = {_run_failure(name)[0] for name in RUN_FAILURES} | {
        _compile_failure(name)[0] for name in COMPILE_FAILURES
    }

    assert raised == conductor_nodes.PROBLEMS.types


def _resolved(expression: expr, module: ModuleType) -> object:
    """What a name, or a dotted name, in a module's source stands for in the module, or ``_UNKNOWN``.

    A local name, such as a function's parameter, isn't in the module's namespace, so it is ``_UNKNOWN``.
    """
    if isinstance(expression, Name):
        return getattr(module, expression.id, _UNKNOWN)
    if isinstance(expression, Attribute):
        owner = _resolved(expression.value, module)
        return _UNKNOWN if owner is _UNKNOWN else getattr(owner, expression.attr, _UNKNOWN)
    return _UNKNOWN


def _declared(found: object) -> bool:
    """Whether ``found`` is one of the kinds of ``conductor_nodes.PROBLEMS``."""
    return any(found is kind for kind in conductor_nodes.PROBLEMS)


def _faults(module: ModuleType, tree: Module) -> list[str]:
    """Every place in a module's source that could fail a node with a type ``conductor_nodes.PROBLEMS`` doesn't have.

    Names are resolved in the module's namespace, so an alias such as ``Fail`` for ``NodeError``, or a subclass of it,
    is found as what it is. So is ``from_problem`` under another name.
    """
    faults = []
    for found in walk(tree):
        where = f"{module.__name__}:{getattr(found, 'lineno', '?')}"
        if isinstance(found, Name | Attribute):
            meant = _resolved(found, module)
            if isinstance(meant, ProblemKind) and not _declared(meant):
                faults.append(
                    f"{where} uses the kind {meant.type}, which conductor_nodes.PROBLEMS doesn't have"
                )
        if not isinstance(found, Call):
            continue
        callee = _resolved(found.func, module)
        if callee is Problem or (
            isinstance(found.func, Attribute) and _resolved(found.func.value, module) is Problem
        ):
            faults.append(f"{where} builds a Problem by hand")
        if isinstance(callee, type) and issubclass(callee, NodeError):
            faults.append(f"{where} makes a {callee.__name__} with a type of its own")
        if getattr(callee, "__func__", None) is _FROM_PROBLEM or (
            isinstance(found.func, Attribute) and found.func.attr == "from_problem"
        ):
            (problem,) = [*found.args, *(keyword.value for keyword in found.keywords)]
            if not (isinstance(problem, Call) and _declared(_resolved(problem.func, module))):
                faults.append(f"{where} raises a problem no kind of conductor_nodes.PROBLEMS made")
    return faults


def test_every_node_error_the_package_raises_is_made_from_a_kind_of_its_catalogue() -> None:
    """Each module fails a node only with ``NodeError.from_problem(kind(...))``, for a kind of the catalogue.

    In each module of ``conductor_nodes``, the test finds a ``NodeError`` or ``ExternalError`` made directly, under any
    name or as a subclass; a ``Problem`` built by hand; a kind that isn't in ``conductor_nodes.PROBLEMS``; and a
    ``from_problem`` given anything but a call of a declared kind the module names. ``from_problem`` is found by
    what it resolves to in the module's namespace, or by its name where it doesn't resolve, as on a local variable.
    So the test misses a class or a kind declared inside a function, a
    ``from_problem`` kept in a local variable under another name, and anything reached through ``getattr`` or
    ``exec``.
    """
    package = Path(conductor_nodes.__file__).parent
    faults = [
        fault
        for path in sorted(package.glob("*.py"))
        for fault in _faults(
            importlib.import_module(
                "conductor_nodes" if path.stem == "__init__" else f"conductor_nodes.{path.stem}"
            ),
            ast.parse(path.read_text()),
        )
    ]

    assert faults == []


def test_each_sentence_fills_from_its_ctx_keys_and_leaves_no_brace() -> None:
    for kind in conductor_nodes.PROBLEMS:
        filled = kind.sentence.format(**{key: "x" for key in kind.ctx_type.__annotations__})

        assert "{" not in filled and "}" not in filled, kind.type


def test_a_page_lists_every_kind_with_a_line_for_each_ctx_key() -> None:
    """The docs' problems page writes the catalogue in from a placeholder, and that needs an ``Args`` line per key."""
    filled = fill_placeholders("<!-- problems: conductor_nodes.PROBLEMS -->")

    assert [
        kind.type for kind in conductor_nodes.PROBLEMS if f"### `{kind.type}`" not in filled
    ] == []


def test_a_host_words_a_nodes_failure_in_the_catalogue_it_joins_with_conductors() -> None:
    worded = ProblemCatalogue.joined(PROBLEMS, conductor_nodes.PROBLEMS).reword(
        {"division_by_zero": "Man kan ikke dele med 0."}
    )
    failed = Graph.compile(
        make_graph(conductor_nodes.math.divide), conductor_nodes.registry
    ).run_sync({"a": 1.0, "b": 0.0})

    assert failed.cause is not None
    assert worded.words(failed.cause) == "Man kan ikke dele med 0."
