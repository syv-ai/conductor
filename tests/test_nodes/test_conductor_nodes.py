"""Tests of the nodes in ``conductor_nodes``, each run inside a graph.

They check what each node returns, and how it fails when it can't do its job.
"""

from typing import Any

import conductor_nodes
import pytest
from conductor import (
    SKIPPED,
    Graph,
    GraphRecord,
    InvalidCallError,
    NodeDescription,
    NodeRegistry,
    PortDescription,
    Run,
    Source,
    make_graph,
    subgraph,
)
from conductor_nodes import control, json_ops, logic, regex_ops, series, text
from conductor_nodes.control import Case
from pytest import MonkeyPatch


def _run(node_id: str, **values: Any) -> dict[str, Any]:
    """Runs one node of the registry on its own and returns its results.

    The node is put in a graph by itself, and each of ``values`` is given to it as a constant. The run must complete.
    """
    record = make_graph(
        conductor_nodes.registry[node_id],
        constants={f"{node_id}.{name}": value for name, value in values.items()},
    )
    run = Graph.compile(record, conductor_nodes.registry).run_sync()
    assert run.status == "complete", run.cause
    return run.results[node_id]


@pytest.mark.parametrize(
    ("node_id", "values", "expected"),
    [
        ("text-uppercase", {"text": "hello"}, "HELLO"),
        ("text-length", {"text": "hello"}, 5),
        ("text-concat", {"a": "foo", "b": "bar", "separator": "-"}, "foo-bar"),
        ("text-join", {"parts": ["a", "b", "c"]}, "a\n\nb\n\nc"),
        ("math-add", {"a": 2, "b": 3}, 5),
        ("math-divide", {"a": 10, "b": 4}, 2.5),
        ("math-round", {"value": 3.7}, 4),
        ("math-round", {"value": 2.5}, 3),
        ("math-round", {"value": -2.5}, -3),
        ("math-round", {"value": 0.125, "decimals": 2}, 0.13),
        ("math-min", {"values": [3, 1, 2]}, 1),
        ("logic-not", {"value": True}, False),
        ("json-parse", {"text": '{"a": 1, "b": [2, 3]}'}, {"a": 1, "b": [2, 3]}),
        ("json-stringify", {"value": {"b": 2, "a": 1}, "sort_keys": True}, '{"a": 1, "b": 2}'),
        ("json-get", {"value": {"user": {"name": "Ada"}}, "path": "user.name"}, "Ada"),
        ("json-get", {"value": {"a": 1}, "path": "does.not.exist"}, None),
        ("json-get", {"value": {"items": [1, 2, 3]}, "path": "items.-1"}, 3),
        ("json-get", {"value": {"items": [1, 2, 3]}, "path": "items.--1"}, None),
        ("json-get", {"value": {"items": [1, 2, 3]}, "path": "items.\u00b2"}, None),
        ("json-get", {"value": {" a": 1, "a": 2}, "path": " a"}, 1),
        ("json-get", {"value": {"user": {" name": "Ada"}}, "path": "user. name"}, "Ada"),
        ("json-get", {"value": {"items": [1, 2, 3]}, "path": "items. 1"}, None),
        ("json-get", {"value": {"paid": False}, "path": "paid"}, False),
        ("json-get", {"value": "Ada", "path": ""}, "Ada"),
        ("regex-match", {"text": "Hello", "pattern": "hello", "ignore_case": True}, True),
        ("regex-replace", {"text": "a1b2c3", "pattern": r"\d", "replacement": "-"}, "a-b-c-"),
        ("regex-extract", {"text": "b ab", "pattern": r"(a)?b"}, ["", "a"]),
    ],
)
def test_a_node_gives_its_result(node_id: str, values: dict[str, Any], expected: Any) -> None:
    assert _run(node_id, **values) == {"result": expected}


def test_a_series_returned_inside_a_loop_starts_a_nested_loop_and_a_series_input_collects_only_its_own_items_series() -> (
    None
):
    graph = Graph.compile(
        make_graph(
            text.split,
            regex_ops.extract,
            text.join,
            edges=[
                ("text-split.result", "regex-extract.text"),
                ("regex-extract.result", "text-join.parts"),
            ],
            constants={
                "text-split.separator": ",",
                "regex-extract.pattern": r"\d+",
                "text-join.separator": ", ",
            },
        ),
        conductor_nodes.registry,
    )

    assert graph.describe().nodes["regex-extract"].loops_over == Source("text-split", "result")
    assert graph.describe().nodes["text-join"].loops_over == Source("text-split", "result")
    assert graph.run_sync({"text": "a1,b2 3,c"}).outputs == {"result": ["1", "2, 3", ""]}


#: Each separator of ``text-join`` by its title, in the order a person sees them.
SEPARATORS = {
    "Blank line": "\n\n",
    "New line": "\n",
    "Space": " ",
    "Comma": ", ",
    "Nothing": "",
}


def test_the_separator_of_join_is_picked_from_a_list_a_host_can_title() -> None:
    """Every id is only whitespace, a comma or nothing, so its title is all a person can go by."""

    def separator(registry: NodeRegistry[None]) -> PortDescription:
        described = registry["text-join"].describe().model_dump_json()
        return NodeDescription.model_validate_json(described).inputs["separator"]

    declared = separator(conductor_nodes.registry)
    assert {choice.title: choice.id for choice in declared.choices or ()} == SEPARATORS
    assert declared.json_schema["enum"] == list(SEPARATORS.values())
    assert (declared.default, declared.widget) == ("\n\n", {"type": "dropdown"})

    danish = {
        "\n\n": {"title": "Tom linje"},
        " ": {"title": "Mellemrum"},
        "": {"title": "Ingenting"},
    }
    titled = conductor_nodes.registry.reword(
        nodes={"text-join": {"inputs": {"separator": {"choices": danish}}}}
    )
    assert [choice.title for choice in separator(titled).choices or ()] == [
        "Tom linje",
        "New line",
        "Mellemrum",
        "Comma",
        "Ingenting",
    ]


@pytest.mark.parametrize("separator", SEPARATORS.values(), ids=SEPARATORS)
def test_a_separator_is_kept_as_it_is_in_a_record_and_in_a_saved_run(separator: str) -> None:
    """The parts are joined by it whether the graph gives it or the caller does, and a run read back says the same."""
    given = make_graph(
        text.text_list,
        text.join,
        edges=[("text-list.result", "text-join.parts")],
        constants={"text-list.items": ["a", "b"]},
        inputs={"between": "text-join.separator"},
    )
    fixed = make_graph(
        text.text_list,
        text.join,
        edges=[("text-list.result", "text-join.parts")],
        constants={"text-list.items": ["a", "b"], "text-join.separator": separator},
    )
    graph = Graph.compile(
        GraphRecord.model_validate_json(given.model_dump_json()), conductor_nodes.registry
    )
    written = Graph.compile(
        GraphRecord.model_validate_json(fixed.model_dump_json()), conductor_nodes.registry
    )

    run = graph.run_sync({"between": separator})
    assert run.outputs == written.run_sync().outputs == {"result": f"a{separator}b"}
    assert Run.from_json(run.to_json(), graph).again_sync().outputs == run.outputs


def test_a_separator_that_isnt_on_the_list_is_an_invalid_value() -> None:
    record = make_graph(text.join, constants={"text-join.separator": " + "})

    assert [(p.type, p.loc) for p in Graph.compile(record, conductor_nodes.registry).problems] == [
        ("invalid_value", ("nodes", "text-join", "inputs", "separator"))
    ]


def test_an_if_sends_its_value_down_then_or_else_and_the_other_way_is_skipped() -> None:
    graph = Graph.compile(
        make_graph(
            control.if_,
            text.uppercase,
            edges=[("control-if.then", "text-uppercase.text")],
        ),
        conductor_nodes.registry,
    )

    assert {
        output.name: output.required
        for output in graph.describe().nodes["control-if"].outputs.values()
    } == {"then": False, "else": False}
    taken = graph.run_sync({"value": "hi", "then": True})
    assert taken.outputs == {"result": "HI"} and taken.results["control-if"] == {
        "then": "hi",
        "else": None,
    }
    assert graph.run_sync({"value": "hi", "then": False}).outputs == {"result": None}


def test_an_if_after_a_subgraph_is_written_with_the_ports_its_cases_give() -> None:
    """``make_graph`` can't know the type the subgraph gives, and the names of the ways don't go by it."""
    loud = subgraph(
        "loud", make_graph(text.uppercase), title="Loud", description="Writes a text in capitals."
    )
    registry = NodeRegistry()
    registry.add_subregistry(conductor_nodes.registry)
    registry.add(loud)

    graph = Graph.compile(
        make_graph(loud, control.if_, edges=[("loud.result", "control-if.value")]), registry
    )

    assert graph.problems == []
    assert graph.run_sync({"text": "hi", "then": True}).outputs == {"then": "HI", "else": None}

    # wrong cases are told as what they are, though the type isn't known either
    with pytest.raises(InvalidCallError) as refused:
        make_graph(
            loud,
            control.if_,
            edges=[("loud.result", "control-if.value")],
            constants={"control-if.cases": [{"name": "a"}, {"name": "a"}]},
        )
    assert [(p.type, p.loc, p.ctx.get("error")) for p in refused.value.problems] == [
        ("compute_hook_failed", ("nodes", "control-if"), "case_given_twice"),
        ("hook_outputs_not_named", ("nodes", "control-if"), None),
    ]


def _if_or_switch(node_id: str, cases: object, **conditions: bool | None) -> Graph[None]:
    """A graph of one ``control-if`` or ``control-switch`` with these cases, and the output of each way it has."""
    given = {"value": "x", "cases": cases, **conditions}
    if node_id == "control-switch":
        given["case"] = "a"
    record = {
        "nodes": {
            "way": {
                "node": node_id,
                "inputs": {name: {"constant": value} for name, value in given.items()},
            }
        }
    }
    return Graph.compile(record, conductor_nodes.registry)


@pytest.mark.parametrize(
    ("large", "seven", "taken"),
    [
        (True, True, "large"),
        (True, False, "large"),
        (False, True, "seven"),
        (False, False, "else"),
    ],
)
def test_an_if_with_several_cases_takes_the_first_one_that_holds(
    large: bool, seven: bool, taken: str
) -> None:
    graph = _if_or_switch(
        "control-if", [{"name": "large"}, {"name": "seven"}], large=large, seven=seven
    )

    assert graph.run_sync().results["way"] == {
        name: "x" if name == taken else None for name in ("large", "seven", "else")
    }


def test_an_if_with_a_condition_nothing_is_wired_to_is_a_problem_when_compiled() -> None:
    graph = _if_or_switch("control-if", [{"name": "large"}, {"name": "seven"}], large=True)

    assert [(p.type, p.loc) for p in graph.problems] == [
        ("input_has_no_value", ("nodes", "way", "inputs", "seven"))
    ]


@pytest.mark.parametrize(
    ("large", "seven", "taken"),
    [(None, True, "seven"), (None, False, "else"), (False, None, "else"), (True, None, "large")],
)
def test_a_condition_that_is_none_isnt_yes_so_the_next_case_is_tried_and_then_else(
    large: bool | None, seven: bool | None, taken: str
) -> None:
    graph = _if_or_switch(
        "control-if", [{"name": "large"}, {"name": "seven"}], large=large, seven=seven
    )

    assert graph.problems == []
    assert graph.run_sync().results["way"] == {
        name: "x" if name == taken else None for name in ("large", "seven", "else")
    }


@pytest.mark.parametrize(
    ("node_id", "inputs"),
    [
        ("logic-not", ["value"]),
        ("logic-all", ["value_1", "value_2"]),
        ("logic-any", ["value_1", "value_2"]),
    ],
)
def test_a_none_that_reaches_the_if_through_not_all_or_any_goes_to_else_too(
    node_id: str, inputs: list[str]
) -> None:
    """None of the three is called with a ``None``, so each gives ``None``, whatever its other input is."""
    registry = NodeRegistry()
    registry.add_subregistry(conductor_nodes.registry)

    @registry.node("unknown", title="Unknown", description="Says neither yes nor no.")
    def unknown() -> bool | None:
        return None

    missing, *others = inputs
    record = {
        "nodes": {
            "unknown": {"node": "unknown"},
            "joined": {
                "node": node_id,
                "inputs": {
                    missing: {"sources": [{"node": "unknown", "output": "result"}]},
                    **{name: {"constant": True} for name in others},
                },
            },
            "way": {
                "node": "control-if",
                "inputs": {
                    "value": {"constant": "x"},
                    "then": {"sources": [{"node": "joined", "output": "result"}]},
                },
            },
        }
    }

    run = Graph.compile(record, registry).run_sync()

    assert run.results["joined"] == {"result": None}
    assert run.results["way"] == {"then": None, "else": "x"}


def test_a_condition_from_a_way_not_taken_skips_the_if() -> None:
    record = {
        "nodes": {
            "outer": {
                "node": "control-if",
                "inputs": {"value": {"constant": True}, "then": {"constant": False}},
            },
            "inner": {
                "node": "control-if",
                "inputs": {
                    "value": {"constant": "x"},
                    "then": {"sources": [{"node": "outer", "output": "then"}]},
                },
            },
        },
        "outputs": {"else": {"node": "inner", "output": "else"}},
    }

    run = Graph.compile(record, conductor_nodes.registry).run_sync()

    assert run.status == "complete"
    assert run.results["inner"] == {"then": None, "else": None}


def test_if_else_if_else_by_the_length_of_a_text() -> None:
    """The comparisons are ``logic-compare`` and "and" is ``logic-all``: one yes or no is wired in per case."""
    graph = Graph.compile(
        make_graph(
            text.length,
            ("long", logic.compare),
            ("not-short", logic.compare),
            ("not-long", logic.compare),
            ("medium", logic.all_of),
            ("way", control.if_),
            edges=[
                ("text-length.result", "long.value"),
                ("text-length.result", "not-short.value"),
                ("text-length.result", "not-long.value"),
                ("not-short.result", "medium.value_1"),
                ("not-long.result", "medium.value_2"),
                ("text-length.result", "way.value"),
                ("long.result", "way.long"),
                ("medium.result", "way.medium"),
            ],
            constants={
                "long.relation": "greater",
                "long.other": 5,
                "not-short.relation": "at_least",
                "not-short.other": 3,
                "not-long.relation": "at_most",
                "not-long.other": 5,
                "way.cases": [{"name": "long"}, {"name": "medium"}],
            },
            outputs={"long": "way.long", "medium": "way.medium", "short": "way.else"},
        ),
        conductor_nodes.registry,
    )

    assert graph.problems == []
    assert [graph.run_sync({"text": "x" * count}).outputs for count in (6, 4, 2)] == [
        {"long": 6, "medium": None, "short": None},
        {"long": None, "medium": 4, "short": None},
        {"long": None, "medium": None, "short": 2},
    ]


@pytest.mark.parametrize("node_id", ["control-if", "control-switch"])
@pytest.mark.parametrize(
    ("names", "error", "ctx"),
    [
        (["a", "else"], "case_name_taken", {"case": "else"}),
        (["a", "b", "a"], "case_given_twice", {"case": "a"}),
        (["a", "3.5"], "case_name_invalid", {"case": "3.5", "separators": "'.', '/', '@', '~'"}),
        ([""], "case_name_invalid", {"case": "", "separators": "'.', '/', '@', '~'"}),
    ],
)
def test_a_case_no_way_can_be_named_after_is_a_problem_when_compiled(
    node_id: str, names: list[str], error: str, ctx: dict[str, str]
) -> None:
    graph = _if_or_switch(node_id, [{"name": name} for name in names])

    (problem,) = [p for p in graph.problems if p.type == "compute_hook_failed"]
    assert (problem.loc, problem.ctx["error"], problem.ctx["error_ctx"]) == (
        ("nodes", "way"),
        error,
        ctx,
    )


@pytest.mark.parametrize("node_id", ["control-if", "control-switch"])
@pytest.mark.parametrize(
    ("cases", "fault"),
    [
        ([], "too_short"),
        (["a"], "dict_type"),
        ([{"title": "A"}], "missing"),
        ([{"name": "a", "titel": "A"}], "extra_forbidden"),
        ([{"name": "a", "title": " "}], "string_pattern_mismatch"),
        ([{"name": "a", "title": "\x1c"}], "string_pattern_mismatch"),
    ],
    ids=[
        "no-case",
        "a-plain-text",
        "no-name",
        "a-misspelt-key",
        "a-blank-title",
        "a-title-python-strips",
    ],
)
def test_cases_of_another_shape_are_an_invalid_value_when_compiled(
    node_id: str, cases: list[object], fault: str
) -> None:
    (problem,) = [
        p for p in _if_or_switch(node_id, cases, a=True).problems if p.type == "invalid_value"
    ]

    assert problem.loc == ("nodes", "way", "inputs", "cases")
    assert [error["type"] for error in problem.ctx["errors"]] == [fault]


def _switched(cases: list[dict[str, str]], case: str) -> list[str]:
    """The ways that get the value of a ``control-switch`` with ``cases`` when it is given the text ``case``."""
    record = {
        "inputs": {"case": {}},
        "nodes": {
            "way": {
                "node": "control-switch",
                "inputs": {
                    "value": {"constant": "x"},
                    "case": {"graph_input": "case"},
                    "cases": {"constant": cases},
                },
            }
        },
    }
    graph = Graph.compile(record, conductor_nodes.registry)
    assert graph.problems == []
    return [name for name, value in graph.run_sync({"case": case}).results["way"].items() if value]


@pytest.mark.parametrize(
    ("case", "taken"),
    [("3.5", "v3_5"), ("else", "no"), ("plain", "plain"), ("v3_5", "else"), ("no", "else")],
)
def test_a_case_of_a_switch_matches_its_equals_or_else_its_name(case: str, taken: str) -> None:
    """A case with an ``equals`` does not match its name, so ``v3_5`` and ``no`` go to ``else``."""
    cases = [
        {"name": "v3_5", "equals": "3.5"},
        {"name": "no", "equals": "else"},
        {"name": "plain"},
    ]

    assert _switched(cases, case) == [taken]


def test_a_case_may_be_named_as_the_text_another_matches_when_it_matches_another_text() -> None:
    swapped = [{"name": "a", "equals": "b"}, {"name": "b", "equals": "a"}]

    assert (_switched(swapped, "a"), _switched(swapped, "b")) == (["b"], ["a"])


@pytest.mark.parametrize(
    "cases",
    [
        [{"name": "a", "equals": "3.5"}, {"name": "b", "equals": "3.5"}],
        [{"name": "a", "equals": "b"}, {"name": "b"}],
        [{"name": "b"}, {"name": "a", "equals": "b"}],
    ],
    ids=["one-equals-twice", "the-name-of-a-later-case", "the-name-of-an-earlier-case"],
)
def test_two_cases_of_a_switch_that_match_one_text_are_a_problem_when_compiled(
    cases: list[dict[str, str]],
) -> None:
    (problem,) = _if_or_switch("control-switch", cases).problems

    assert (problem.type, problem.loc) == ("compute_hook_failed", ("nodes", "way"))
    assert problem.ctx["error"] == "case_text_given_twice"
    assert problem.ctx["error_ctx"] == {"text": cases[0].get("equals", cases[0]["name"])}


def test_a_case_of_an_if_takes_no_equals() -> None:
    graph = _if_or_switch("control-if", [{"name": "a", "equals": "3.5"}], a=True)

    (problem,) = [p for p in graph.problems if p.type == "invalid_value"]
    assert problem.loc == ("nodes", "way", "inputs", "cases")
    assert [error["type"] for error in problem.ctx["errors"]] == ["extra_forbidden"]


@pytest.mark.parametrize("name", ["value", "cases"])
def test_a_case_named_as_an_input_of_its_node_is_refused_by_the_if_and_taken_by_the_switch(
    name: str,
) -> None:
    """On ``control-if`` a case is an input too. On ``control-switch`` it is an output alone, so nothing clashes."""
    record = {"way": {"node": "control-if", "inputs": {"cases": {"constant": [{"name": name}]}}}}
    refused = Graph.compile({"nodes": record}, conductor_nodes.registry)

    assert [(p.type, p.ctx["error"]) for p in refused.problems if "error" in p.ctx] == [
        ("compute_hook_failed", "case_name_taken")
    ]
    assert _if_or_switch("control-switch", [{"name": name}]).problems == []


def test_a_cases_title_is_on_its_ports_and_rewording_it_breaks_no_edge() -> None:
    """The title is part of ``cases``, so rewording it calls the node again. That costs nothing, and the nodes after
    it get the same value, so their calls are reused."""
    called: list[str] = []
    registry = NodeRegistry()
    registry.add_subregistry(conductor_nodes.registry)

    @registry.node("tell", title="Tell", description="Tells a text.")
    def tell(line: str) -> str:
        called.append(line)
        return line

    def titled(title: str) -> Graph[None]:
        record = make_graph(
            control.if_,
            tell,
            edges=[("control-if.large", "tell.line")],
            constants={
                "control-if.value": "x",
                "control-if.cases": [{"name": "large", "title": title}],
                "control-if.large": True,
            },
        )
        return Graph.compile(record, registry)

    before, after = titled("More than 1.5 million"), titled("A lot")
    node = before.describe().nodes["control-if"]
    assert [(each.port.name, each.port.title) for each in node.inputs.values()][-1] == (
        "large",
        "More than 1.5 million",
    )
    assert [(port.name, port.title) for port in node.outputs.values()] == [
        ("large", "More than 1.5 million"),
        ("else", None),
    ]

    first = before.run_sync()
    assert after.run_sync(previous=first).outputs == first.outputs == {"result": "x"}
    assert called == ["x"]


def test_compare_reads_the_other_value_by_the_type_wired_to_its_value() -> None:
    graph = Graph.compile(
        make_graph(
            text.length,
            logic.compare,
            edges=[("text-length.result", "logic-compare.value")],
            constants={"logic-compare.relation": "equals", "logic-compare.other": 3},
        ),
        conductor_nodes.registry,
    )

    assert [
        (each.port.name, each.port.type)
        for each in graph.describe().nodes["logic-compare"].inputs.values()
    ] == [
        ("value", "int"),
        ("relation", "str"),
        ("other", "int"),
        ("ignore_case", "bool"),
    ]


@pytest.mark.parametrize(
    ("path", "value_type"), [("user", "dict"), ("items", "list"), ("", "dict")]
)
def test_get_fails_on_a_list_or_an_object_since_it_gives_one_value(
    path: str, value_type: str
) -> None:
    graph = Graph.compile(
        make_graph(json_ops.get_path, constants={"json-get.path": path}), conductor_nodes.registry
    )

    run = graph.run_sync({"value": {"user": {"name": "Ida"}, "items": []}})

    assert run.status == "failed" and run.cause is not None
    assert run.cause.type == "not_one_value"
    assert (run.cause.ctx["path"], run.cause.ctx["value_type"]) == (path, value_type)


def test_what_get_finds_goes_into_a_comparison_and_a_template() -> None:
    graph = Graph.compile(
        make_graph(
            json_ops.get_path,
            logic.compare,
            text.template,
            edges=[
                ("json-get.result", "logic-compare.value"),
                ("json-get.result", "text-template.amount"),
            ],
            constants={
                "json-get.path": "amount",
                "logic-compare.relation": "greater",
                "logic-compare.other": 100,
                "text-template.template": "{{amount}} kr.",
            },
            outputs={"large": "logic-compare.result", "text": "text-template.result"},
        ),
        conductor_nodes.registry,
    )

    assert graph.problems == []
    assert graph.run_sync({"value": {"amount": 250}}).outputs == {"large": True, "text": "250 kr."}


def test_is_empty_is_true_for_nothing_found_by_get() -> None:
    graph = Graph.compile(
        make_graph(json_ops.get_path, logic.is_empty, constants={"json-get.path": "user.name"}),
        conductor_nodes.registry,
    )

    assert graph.run_sync({"value": {"user": {}}}).outputs == {"result": True}
    assert graph.run_sync({"value": {"user": {"name": "Ida"}}}).outputs == {"result": False}


def test_a_switch_sends_each_item_down_its_cases_branch_and_the_node_after_them_takes_the_one_taken() -> (
    None
):
    graph = Graph.compile(
        make_graph(
            series.split,
            control.switch,
            text.uppercase,
            series.collect,
            edges=[
                ("series-split.result.label", "control-switch.case"),
                ("series-split.result.text", "control-switch.value"),
                ("control-switch.invoice", "text-uppercase.text"),
                ("control-switch.receipt", "text-uppercase.text"),
                ("control-switch.else", "text-uppercase.text"),
                ("text-uppercase.result", "series-collect.values"),
            ],
            constants={"control-switch.cases": [{"name": "invoice"}, {"name": "receipt"}]},
        ),
        conductor_nodes.registry,
    )
    documents = [
        {"label": "invoice", "text": "a"},
        {"label": "receipt", "text": "b"},
        {"label": "letter", "text": "c"},
    ]

    run = graph.run_sync({"value": documents})

    assert [
        output.name for output in graph.describe().nodes["control-switch"].outputs.values()
    ] == [
        "invoice",
        "receipt",
        "else",
    ]
    assert run.outputs == {"result": ["A", "B", "C"]}
    assert run.results["control-switch"] == {
        "invoice": ["a", None, None],
        "receipt": [None, "b", None],
        "else": [None, None, "c"],
    }


def test_a_switch_matches_a_cases_name_and_never_its_title() -> None:
    cases: list[Case] = [{"name": "invoice", "title": "Bill"}]

    assert control.switch("x", "invoice", cases) == {"invoice": "x", "else": SKIPPED}
    assert control.switch("x", "Bill", cases) == {"invoice": SKIPPED, "else": "x"}


def test_default_gives_the_fallback_for_nothing_found_and_the_value_otherwise() -> None:
    graph = Graph.compile(
        make_graph(
            json_ops.get_path,
            control.default,
            constants={"json-get.path": "user.name", "control-default.fallback": "nobody"},
        ),
        conductor_nodes.registry,
    )

    assert graph.run_sync({"value": {"user": {}}}).outputs == {"result": "nobody"}
    assert graph.run_sync({"value": {"user": {"name": "Ida"}}}).outputs == {"result": "Ida"}


def test_the_ways_of_an_if_take_the_type_that_arrives_on_its_value() -> None:
    graph = Graph.compile(
        make_graph(
            text.length,
            control.if_,
            edges=[("text-length.result", "control-if.value")],
        ),
        conductor_nodes.registry,
    )

    outputs = graph.describe().nodes["control-if"].outputs
    assert [(port.name, port.type) for port in outputs.values()] == [
        ("then", "int"),
        ("else", "int"),
    ]


@pytest.mark.parametrize(
    ("node_id", "values", "code"),
    [
        ("math-divide", {"a": 1, "b": 0}, "division_by_zero"),
        ("math-max", {"values": []}, "no_numbers"),
        ("json-parse", {"text": "{not json"}, "not_json"),
        ("json-parse", {"text": "1" * 5_000}, "number_unreadable"),
        ("json-parse", {"text": "[NaN, 1]"}, "number_unreadable"),
        ("json-parse", {"text": '{"a": Infinity}'}, "number_unreadable"),
        ("json-parse", {"text": "-Infinity"}, "number_unreadable"),
        ("json-parse", {"text": "1e999"}, "number_unreadable"),
        ("json-parse", {"text": "-1e999"}, "number_unreadable"),
        ("json-parse", {"text": "[1e400]"}, "number_unreadable"),
        ("regex-match", {"text": "a", "pattern": "("}, "invalid_pattern"),
    ],
)
def test_a_failure_says_what_went_wrong_in_a_code_of_its_own(
    node_id: str, values: dict[str, Any], code: str
) -> None:
    record = make_graph(
        conductor_nodes.registry[node_id],
        constants={f"{node_id}.{name}": value for name, value in values.items()},
    )
    run = Graph.compile(record, conductor_nodes.registry).run_sync()

    assert run.status == "failed" and run.cause is not None and run.cause.type == code


def test_a_replacement_that_names_a_group_the_pattern_lacks_is_its_own_error_not_the_patterns() -> (
    None
):
    record = make_graph(
        regex_ops.replace_all,
        constants={
            "regex-replace.text": "a",
            "regex-replace.pattern": "a",
            "regex-replace.replacement": r"\9",
        },
    )

    cause = Graph.compile(record, conductor_nodes.registry).run_sync().cause
    assert cause is not None and cause.type == "invalid_replacement" and "pattern" not in cause.msg


def test_an_empty_separator_is_refused_at_the_input_before_the_node_runs() -> None:
    graph = Graph.compile(
        make_graph(text.split, defaults={"text-split.separator": "\n"}), conductor_nodes.registry
    )

    with pytest.raises(InvalidCallError) as refused:
        graph.run_sync({"text": "a,b", "separator": ""})
    assert [(p.type, p.loc) for p in refused.value.problems] == [
        ("invalid_input", ("inputs", "separator"))
    ]


def test_an_empty_needle_is_refused_at_the_input_before_the_node_runs() -> None:
    graph = Graph.compile(
        make_graph(text.replace, constants={"text-replace.text": "ab"}), conductor_nodes.registry
    )

    with pytest.raises(InvalidCallError) as refused:
        graph.run_sync({"needle": ""})
    assert [(p.type, p.loc) for p in refused.value.problems] == [
        ("invalid_input", ("inputs", "needle"))
    ]


def test_a_pattern_that_takes_too_long_fails_its_node_instead_of_freezing_the_run(
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr(regex_ops, "TIMEOUT", 0.01)
    record = make_graph(
        regex_ops.match,
        constants={"regex-match.text": "a" * 50_000 + "b", "regex-match.pattern": r"(a|aa)+$"},
    )

    run = Graph.compile(record, conductor_nodes.registry).run_sync()
    assert run.cause is not None and run.cause.type == "pattern_timeout"


def test_text_or_parsed_json_can_be_wired_into_a_json_value_and_a_json_null_is_written_as_null() -> (
    None
):
    for source, value in ((text.uppercase, "x"), (json_ops.parse, "null")):
        graph = Graph.compile(
            make_graph(
                source, json_ops.stringify, edges=[(f"{source.id}.result", "json-stringify.value")]
            ),
            conductor_nodes.registry,
        )
        assert graph.problems == []
        assert graph.run_sync({"text": value}).outputs == {
            "result": '"X"' if value == "x" else "null"
        }


def test_a_number_read_json_cant_read_is_named_as_the_text_writes_it_and_cut_when_it_is_long() -> (
    None
):
    """A text of digits inside quotes is no number, so it is never the one named."""
    graph = Graph.compile(make_graph(json_ops.parse), conductor_nodes.registry)
    digits = "7" * 5_000

    for given, number in (
        ("[1, NaN]", "NaN"),
        ('{"a": -1e999}', "-1e999"),
        (f'["{"8" * 5_000}", 1, {digits}]', f"{digits[:40]}..."),
        (f"[{digits}.5]", f"{digits[:40]}..."),
    ):
        cause = graph.run_sync({"text": given}).cause
        assert cause is not None
        assert (cause.type, cause.ctx) == ("number_unreadable", {"number": number})


def test_a_number_that_isnt_finite_is_refused_by_write_json_since_json_has_no_way_to_write_it() -> (
    None
):
    graph = Graph.compile(
        make_graph(
            conductor_nodes.math.multiply,
            json_ops.stringify,
            edges=[("math-multiply.result", "json-stringify.value")],
        ),
        conductor_nodes.registry,
    )

    assert graph.run_sync({"a": 2, "b": 3}).outputs == {"result": "6.0"}
    cause = graph.run_sync({"a": 1e308, "b": 10}).cause
    assert cause is not None and (cause.type, cause.loc) == (
        "number_unwritable",
        ("json-stringify",),
    )
