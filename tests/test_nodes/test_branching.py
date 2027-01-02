"""Tests of the nodes an if/else is built from: ``logic-compare``, ``logic-is-empty``, ``logic-all`` and the rest.

Each node runs inside a graph. A value of a typed kind, such as a ``Decimal`` or a ``date``, is wired in from a node
that returns that type, since a constant at a type variable is read as JSON and would arrive as text.
"""

from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

import conductor_nodes
import polars as pl
import pytest
from conductor import Graph, NodeError, NodeRegistry, Run, Table, make_graph
from conductor_ai import NodeToolset
from conductor_nodes import logic, text

from tests.test_ai.scripted import agent_of, told

#: The kinds of value a test wires into ``logic-compare``, each by the id of a node that returns one.
_GIVERS = {
    bool: "give-bool",
    int: "give-int",
    float: "give-float",
    Decimal: "give-decimal",
    str: "give-text",
    date: "give-date",
    datetime: "give-datetime",
    list: "give-list",
}


def _registry() -> NodeRegistry:
    """Every node of ``conductor_nodes``, and a node per kind of ``_GIVERS`` that returns its input as that kind."""
    registry = NodeRegistry()
    registry.add_subregistry(conductor_nodes.registry)

    @registry.node("give-bool", title="Yes or no", description="Gives a yes or no.")
    def give_bool(value: bool) -> bool:
        return value

    @registry.node("give-int", title="Whole number", description="Gives a whole number.")
    def give_int(value: int) -> int:
        return value

    @registry.node("give-float", title="Number", description="Gives a number.")
    def give_float(value: float) -> float:
        return value

    @registry.node("give-decimal", title="Decimal", description="Gives a decimal number.")
    def give_decimal(value: Decimal) -> Decimal:
        return value

    @registry.node("give-text", title="Text", description="Gives a text.")
    def give_text(value: str) -> str:
        return value

    @registry.node("give-date", title="Date", description="Gives a date.")
    def give_date(value: date) -> date:
        return value

    @registry.node("give-datetime", title="Date and time", description="Gives a date and time.")
    def give_datetime(value: datetime) -> datetime:
        return value

    @registry.node("give-list", title="List", description="Gives a list of texts.")
    def give_list(value: list[str]) -> list[str]:
        return value

    @registry.node("no-rows", title="No rows", description="Gives a table of no rows.")
    def no_rows() -> Table:
        return pl.DataFrame({"name": []}, schema={"name": pl.String})

    return registry


REGISTRY = _registry()


def _operand(node_id: str, value: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Returns the input entry that gives ``value`` to ``logic-compare``, and the nodes it needs.

    ``None`` is a constant. Any other value comes from the node of its kind in ``_GIVERS``, called ``node_id``.
    """
    if value is None:
        return {"constant": None}, {}
    given = value.isoformat() if isinstance(value, date) else value
    given = str(given) if isinstance(given, Decimal) else given
    giver = {"node": _GIVERS[type(value)], "inputs": {"value": {"constant": given}}}
    return {"sources": [{"node": node_id, "output": "result"}]}, {node_id: giver}


def _compare(value: Any, relation: str, other: Any = None, *, ignore_case: bool = False) -> Run:
    """Runs ``logic-compare`` on ``value`` and ``other``, each wired in as its own type."""
    value_entry, value_nodes = _operand("value", value)
    other_entry, other_nodes = _operand("other", other)
    record = {
        "nodes": {
            **value_nodes,
            **other_nodes,
            "compare": {
                "node": "logic-compare",
                "inputs": {
                    "value": value_entry,
                    "relation": {"constant": relation},
                    "other": other_entry,
                    "ignore_case": {"constant": ignore_case},
                },
            },
        },
        "outputs": {"result": {"node": "compare", "output": "result"}},
    }
    graph = Graph.compile(record, REGISTRY)
    assert graph.problems == []
    return graph.run_sync()


def _holds(value: Any, relation: str, other: Any = None, *, ignore_case: bool = False) -> bool:
    """Whether ``logic-compare`` says ``value`` stands in ``relation`` to ``other``. The run must complete."""
    run = _compare(value, relation, other, ignore_case=ignore_case)
    answer = run.outputs.get("result")
    assert run.status == "complete" and isinstance(answer, bool), run.cause
    return answer


def _refusal(value: Any, relation: str, other: Any = None) -> str:
    """The code ``logic-compare`` fails with on ``value`` and ``other``."""
    run = _compare(value, relation, other)
    assert run.status == "failed" and run.cause is not None
    return run.cause.type


ORDERED_PAIRS = [
    pytest.param(1, 2, id="int"),
    pytest.param(1.5, 2.25, id="float"),
    pytest.param(Decimal("1.10"), Decimal("1.2"), id="decimal"),
    pytest.param(1, Decimal("1.5"), id="int-and-decimal"),
    pytest.param(1.5, 2, id="float-and-int"),
    pytest.param(date(2026, 1, 31), date(2026, 2, 1), id="date"),
    pytest.param(datetime(2026, 1, 1, 9), datetime(2026, 1, 1, 10), id="datetime"),
    pytest.param(
        datetime(2026, 1, 1, 9, tzinfo=UTC), datetime(2026, 1, 1, 10, tzinfo=UTC), id="aware"
    ),
    pytest.param("apple", "banana", id="text"),
]


@pytest.mark.parametrize(("smaller", "larger"), ORDERED_PAIRS)
def test_the_ordering_relations_put_numbers_decimals_dates_and_texts_in_order(
    smaller: Any, larger: Any
) -> None:
    assert [
        _holds(smaller, relation, larger) for relation in ("greater", "less", "at_least", "at_most")
    ] == [
        False,
        True,
        False,
        True,
    ]
    assert [
        _holds(larger, relation, smaller) for relation in ("greater", "less", "at_least", "at_most")
    ] == [
        True,
        False,
        True,
        False,
    ]
    assert [
        _holds(smaller, relation, smaller)
        for relation in ("greater", "less", "at_least", "at_most")
    ] == [
        False,
        False,
        True,
        True,
    ]


@pytest.mark.parametrize(("smaller", "larger"), ORDERED_PAIRS)
def test_equals_and_not_equals_tell_the_same_value_from_another(smaller: Any, larger: Any) -> None:
    assert (_holds(smaller, "equals", smaller), _holds(smaller, "not_equals", smaller)) == (
        True,
        False,
    )
    assert (_holds(smaller, "equals", larger), _holds(smaller, "not_equals", larger)) == (
        False,
        True,
    )


def test_a_number_equals_the_same_number_of_another_kind_but_never_a_text() -> None:
    assert _holds(2, "equals", Decimal("2.0")) is True
    assert _holds(2, "equals", "2") is False


@pytest.mark.parametrize(
    ("relation", "other", "expected"),
    [
        ("contains", "voice", True),
        ("contains", "VOICE", False),
        ("contains", "", True),
        ("starts_with", "Inv", True),
        ("starts_with", "voice", False),
        ("ends_with", "7", True),
        ("ends_with", "Inv", False),
        ("matches", r"\d+$", True),
        ("matches", r"^\d", False),
    ],
)
def test_the_text_relations_search_the_text(relation: str, other: str, expected: bool) -> None:
    assert _holds("Invoice 7", relation, other) is expected


@pytest.mark.parametrize(
    ("value", "relation", "other"),
    [
        ("Invoice", "equals", "INVOICE"),
        ("Invoice", "not_equals", "invoice"),
        ("Invoice", "contains", "VOICE"),
        ("Invoice", "starts_with", "inV"),
        ("Invoice", "ends_with", "ICE"),
        ("Invoice", "matches", "^inv"),
        ("Banana", "greater", "apple"),
    ],
)
def test_ignore_case_compares_two_texts_in_lower_case(
    value: str, relation: str, other: str
) -> None:
    expected = relation != "not_equals"
    assert _holds(value, relation, other, ignore_case=True) is expected
    assert _holds(value, relation, other) is not expected


@pytest.mark.parametrize(
    ("value", "empty"),
    [
        (None, True),
        ("", True),
        ("  \n", True),
        ([], True),
        (" a ", False),
        (0, False),
        (False, False),
        (["a"], False),
    ],
)
def test_is_empty_counts_none_a_blank_text_and_a_length_of_0_as_empty(
    value: Any, empty: bool
) -> None:
    """``logic-not`` after it gives "is not empty"."""
    entry, nodes = _operand("value", value)
    record = {
        "nodes": {
            **nodes,
            "empty": {"node": "logic-is-empty", "inputs": {"value": entry}},
            "filled": {
                "node": "logic-not",
                "inputs": {"value": {"sources": [{"node": "empty", "output": "result"}]}},
            },
        },
        "outputs": {
            "empty": {"node": "empty", "output": "result"},
            "filled": {"node": "filled", "output": "result"},
        },
    }

    assert Graph.compile(record, REGISTRY).run_sync().outputs == {
        "empty": empty,
        "filled": not empty,
    }


def test_a_table_with_no_rows_is_empty() -> None:
    graph = Graph.compile(make_graph(REGISTRY["no-rows"], logic.is_empty), REGISTRY)

    assert graph.run_sync().outputs == {"result": True}


@pytest.mark.parametrize(
    "relation",
    [
        "equals",
        "not_equals",
        "greater",
        "less",
        "at_least",
        "at_most",
        "contains",
        "starts_with",
        "ends_with",
        "matches",
    ],
)
def test_a_missing_value_on_either_side_makes_every_relation_false(
    relation: str,
) -> None:
    assert _holds(None, relation, "a") is False
    assert _holds("a", relation, None) is False
    assert _holds(None, relation, None) is False


@pytest.mark.parametrize(
    ("value", "relation", "other"),
    [
        (7, "contains", 7),
        ("7", "starts_with", 7),
        (2026, "matches", "2026"),
    ],
)
def test_a_text_relation_on_a_value_that_isnt_text_fails_with_not_text(
    value: Any, relation: str, other: Any
) -> None:
    assert _refusal(value, relation, other) == "not_text"


@pytest.mark.parametrize(
    ("value", "other"),
    [
        (1, "2"),
        (datetime(2026, 1, 1, 9), datetime(2026, 1, 1, 9, tzinfo=UTC)),
        (True, False),
    ],
)
def test_an_ordering_relation_on_values_that_cant_be_put_in_order_fails_with_not_ordered(
    value: Any, other: Any
) -> None:
    assert _refusal(value, "greater", other) == "not_ordered"


@pytest.mark.parametrize(
    ("value", "other"),
    [(date(2026, 1, 1), datetime(2026, 1, 1, 9)), (date(2026, 1, 1), "2026-01-02")],
)
def test_a_date_wired_beside_a_date_and_time_or_a_text_is_refused_when_the_graph_is_compiled(
    value: Any, other: Any
) -> None:
    value_entry, value_nodes = _operand("value", value)
    other_entry, other_nodes = _operand("other", other)
    record = {
        "nodes": {
            **value_nodes,
            **other_nodes,
            "compare": {
                "node": "logic-compare",
                "inputs": {
                    "value": value_entry,
                    "relation": {"constant": "less"},
                    "other": other_entry,
                },
            },
        }
    }

    assert [p.type for p in Graph.compile(record, REGISTRY).problems] == [
        "union_members_alike_bound"
    ]


def test_matches_fails_with_invalid_pattern_as_regex_match_does() -> None:
    assert _refusal("a", "matches", "(") == "invalid_pattern"


def test_a_relation_that_isnt_one_of_the_choices_is_refused_when_the_graph_is_compiled() -> None:
    record = {
        "nodes": {
            "compare": {
                "node": "logic-compare",
                "inputs": {
                    "value": {"constant": 1},
                    "relation": {"constant": "bigger"},
                    "other": {"constant": 2},
                },
            }
        }
    }

    assert [(p.type, p.loc) for p in Graph.compile(record, REGISTRY).problems] == [
        ("invalid_value", ("nodes", "compare", "inputs", "relation"))
    ]


def test_each_relation_is_a_titled_choice_so_a_host_can_show_and_translate_it() -> None:
    described = conductor_nodes.registry.describe().nodes["logic-compare"]
    relation = described.inputs["relation"]

    assert relation.choices is not None
    assert [(choice.id, choice.title) for choice in relation.choices] == [
        ("equals", "Equals"),
        ("not_equals", "Does not equal"),
        ("greater", "Is greater than"),
        ("less", "Is less than"),
        ("at_least", "Is at least"),
        ("at_most", "Is at most"),
        ("contains", "Contains"),
        ("starts_with", "Starts with"),
        ("ends_with", "Ends with"),
        ("matches", "Matches pattern"),
    ]


def test_a_graph_that_gives_no_other_value_is_refused_when_it_is_compiled() -> None:
    record = {
        "nodes": {
            "compare": {
                "node": "logic-compare",
                "inputs": {"value": {"constant": 1}, "relation": {"constant": "equals"}},
            }
        }
    }

    assert [(p.type, p.loc) for p in Graph.compile(record, REGISTRY).problems] == [
        ("input_has_no_value", ("nodes", "compare", "inputs", "other"))
    ]


@pytest.mark.parametrize("also_is_empty", [False, True])
def test_a_graph_input_with_no_type_can_feed_a_comparison_and_a_name_in_a_template(
    also_is_empty: bool,
) -> None:
    """Each takes more than JSON's own kinds, and the two sets of types have to fit together."""
    name = {"graph_input": "name"}
    nodes: dict[str, Any] = {
        "letter": {
            "node": "text-template",
            "inputs": {"template": {"constant": "Dear {{name}}"}, "name": name},
        },
        "is-ida": {
            "node": "logic-compare",
            "inputs": {
                "value": name,
                "relation": {"constant": "equals"},
                "other": {"constant": "Ida"},
            },
        },
    }
    expected: dict[str, Any] = {"letter": "Dear Ida", "is-ida": True}
    if also_is_empty:
        nodes["empty"] = {"node": "logic-is-empty", "inputs": {"value": name}}
        expected["empty"] = False
    record = {
        "inputs": {"name": {}},
        "nodes": nodes,
        "outputs": {node_id: {"node": node_id, "output": "result"} for node_id in nodes},
    }
    graph = Graph.compile(record, REGISTRY)

    assert graph.problems == []
    assert graph.run_sync({"name": "Ida"}).outputs == expected


def test_other_takes_the_type_wired_to_value() -> None:
    record = {
        "nodes": {
            "count": {"node": "give-int", "inputs": {"value": {"constant": 3}}},
            "compare": {
                "node": "logic-compare",
                "inputs": {
                    "value": {"sources": [{"node": "count", "output": "result"}]},
                    "relation": {"constant": "at_least"},
                    "other": {"constant": 3},
                },
            },
        },
        "outputs": {"result": {"node": "compare", "output": "result"}},
    }
    graph = Graph.compile(record, REGISTRY)

    assert {
        each.port.name: each.port.type
        for each in graph.describe().nodes["compare"].inputs.values()
        if each.port.name != "relation"
    } == {
        "value": "int",
        "other": "int",
        "ignore_case": "bool",
    }
    assert graph.run_sync().outputs == {"result": True}


def _joined(node_id: str, values: list[bool]) -> bool:
    """Runs ``logic-all`` or ``logic-any`` on ``values``, one input each, and returns its answer."""
    inputs = {
        f"value_{number}": {"constant": value} for number, value in enumerate(values, start=1)
    }
    record = {
        "nodes": {
            "join": {"node": node_id, "inputs": {"count": {"constant": len(values)}, **inputs}}
        },
        "outputs": {"result": {"node": "join", "output": "result"}},
    }
    run = Graph.compile(record, REGISTRY).run_sync()
    answer = run.outputs.get("result")
    assert run.status == "complete" and isinstance(answer, bool), run.cause
    return answer


@pytest.mark.parametrize(
    ("values", "every", "some"),
    [
        ([True], True, True),
        ([False], False, False),
        ([True, True], True, True),
        ([True, False], False, True),
        ([False, False], False, False),
        ([True, True, False], False, True),
        ([True, True, True], True, True),
    ],
)
def test_all_is_true_when_every_value_is_and_any_when_one_is(
    values: list[bool], every: bool, some: bool
) -> None:
    assert (_joined("logic-all", values), _joined("logic-any", values)) == (every, some)


@pytest.mark.parametrize("node_id", ["logic-all", "logic-any"])
def test_count_gives_the_node_one_input_per_value_and_each_must_get_one(node_id: str) -> None:
    record = {
        "nodes": {
            "join": {
                "node": node_id,
                "inputs": {"count": {"constant": 3}, "value_1": {"constant": True}},
            }
        }
    }
    graph = Graph.compile(record, REGISTRY)

    assert list(graph.describe().nodes["join"].inputs) == [
        "count",
        "value_1",
        "value_2",
        "value_3",
    ]
    assert [(p.type, p.loc) for p in graph.problems] == [
        ("input_has_no_value", ("nodes", "join", "inputs", "value_2")),
        ("input_has_no_value", ("nodes", "join", "inputs", "value_3")),
    ]


def test_a_count_below_one_is_refused_when_the_graph_is_compiled() -> None:
    record = {"nodes": {"join": {"node": "logic-all", "inputs": {"count": {"constant": 0}}}}}

    assert [(p.type, p.loc) for p in Graph.compile(record, REGISTRY).problems] == [
        ("invalid_value", ("nodes", "join", "inputs", "count"))
    ]


def test_choose_gives_the_first_value_when_the_switch_is_on_and_the_second_when_it_is_off() -> None:
    record = {
        "inputs": {"when": {}},
        "nodes": {
            "choose": {
                "node": "control-choose",
                "inputs": {
                    "when": {"graph_input": "when"},
                    "then": {"constant": "High"},
                    "otherwise": {"constant": "Low"},
                },
            }
        },
        "outputs": {"result": {"node": "choose", "output": "result"}},
    }
    graph = Graph.compile(record, REGISTRY)

    assert graph.run_sync({"when": True}).outputs == {"result": "High"}
    assert graph.run_sync({"when": False}).outputs == {"result": "Low"}


def test_a_none_is_no_yes_to_an_if_and_a_choose_wired_from_one_answer() -> None:
    """Both take the second way, so the value and the text chosen for its way stay together."""
    record = {
        "inputs": {"answer": {}},
        "nodes": {
            "way": {
                "node": "control-if",
                "inputs": {"value": {"constant": "x"}, "then": {"graph_input": "answer"}},
            },
            "label": {
                "node": "control-choose",
                "inputs": {
                    "when": {"graph_input": "answer"},
                    "then": {"constant": "High"},
                    "otherwise": {"constant": "Low"},
                },
            },
        },
        "outputs": {
            "then": {"node": "way", "output": "then"},
            "else": {"node": "way", "output": "else"},
            "label": {"node": "label", "output": "result"},
        },
    }
    graph = Graph.compile(record, REGISTRY)

    assert graph.problems == []
    assert graph.run_sync({"answer": True}).outputs == {"then": "x", "else": None, "label": "High"}
    assert graph.run_sync({"answer": None}).outputs == {"then": None, "else": "x", "label": "Low"}


def test_choose_is_skipped_when_its_yes_or_no_is_from_a_branch_not_taken() -> None:
    record = {
        "nodes": {
            "decide": {
                "node": "control-if",
                "inputs": {"value": {"constant": True}, "then": {"constant": False}},
            },
            "choose": {
                "node": "control-choose",
                "inputs": {
                    "when": {"sources": [{"node": "decide", "output": "then"}]},
                    "then": {"constant": "High"},
                    "otherwise": {"constant": "Low"},
                },
            },
        },
        "outputs": {"result": {"node": "choose", "output": "result"}},
    }

    run = Graph.compile(record, REGISTRY).run_sync()

    assert run.status == "complete" and run.outputs == {"result": None}


def test_choose_wired_from_a_branch_not_taken_is_skipped() -> None:
    record = {
        "nodes": {
            "decide": {
                "node": "control-if",
                "inputs": {"value": {"constant": "x"}, "then": {"constant": False}},
            },
            "choose": {
                "node": "control-choose",
                "inputs": {
                    "when": {"constant": True},
                    "then": {"sources": [{"node": "decide", "output": "then"}]},
                    "otherwise": {"constant": "y"},
                },
            },
        },
        "outputs": {"result": {"node": "choose", "output": "result"}},
    }

    run = Graph.compile(record, REGISTRY).run_sync()

    assert run.status == "complete" and run.outputs == {"result": None}


def test_an_operand_from_a_branch_not_taken_skips_the_comparison() -> None:
    record = {
        "nodes": {
            "decide": {
                "node": "control-if",
                "inputs": {"value": {"constant": "x"}, "then": {"constant": False}},
            },
            "compare": {
                "node": "logic-compare",
                "inputs": {
                    "value": {"sources": [{"node": "decide", "output": "then"}]},
                    "relation": {"constant": "equals"},
                    "other": {"constant": "x"},
                },
            },
        },
        "outputs": {"result": {"node": "compare", "output": "result"}},
    }

    run = Graph.compile(record, REGISTRY).run_sync()

    assert run.status == "complete" and run.outputs == {"result": None}


#: An if/else as a host's editor would build it from one card: "if the amount is greater than 1000, the invoice
#: goes up in capitals and is labelled High, else it goes down in small letters and is labelled Low". The amount is
#: read from JSON, so it may be missing, and a missing amount takes the else way.
IF_ELSE = {
    "inputs": {"invoice": {}, "title": {}},
    "nodes": {
        "amount": {
            "node": "json-get",
            "inputs": {"value": {"graph_input": "invoice"}, "path": {"constant": "amount"}},
        },
        "large": {
            "node": "logic-compare",
            "inputs": {
                "value": {"sources": [{"node": "amount", "output": "result"}]},
                "relation": {"constant": "greater"},
                "other": {"constant": 1000},
            },
        },
        "decide": {
            "node": "control-if",
            "inputs": {
                "value": {"graph_input": "title"},
                "then": {"sources": [{"node": "large", "output": "result"}]},
            },
        },
        "label": {
            "node": "control-choose",
            "inputs": {
                "when": {"sources": [{"node": "large", "output": "result"}]},
                "then": {"constant": "High"},
                "otherwise": {"constant": "Low"},
            },
        },
        "up": {
            "node": "text-uppercase",
            "inputs": {"text": {"sources": [{"node": "decide", "output": "then"}]}},
        },
        "down": {
            "node": "text-lowercase",
            "inputs": {"text": {"sources": [{"node": "decide", "output": "else"}]}},
        },
        "labelled": {
            "node": "text-concat",
            "inputs": {
                "a": {
                    "sources": [
                        {"node": "up", "output": "result"},
                        {"node": "down", "output": "result"},
                    ]
                },
                "b": {"sources": [{"node": "label", "output": "result"}]},
                "separator": {"constant": ": "},
            },
        },
    },
    "outputs": {"result": {"node": "labelled", "output": "result"}},
}


@pytest.mark.parametrize(
    ("invoice", "expected"),
    [
        ({"amount": 1200}, "INVOICE 7: High"),
        ({"amount": 1000}, "invoice 7: Low"),
        ({"amount": 999.5}, "invoice 7: Low"),
        ({}, "invoice 7: Low"),
    ],
)
def test_a_comparison_into_a_decision_with_a_fixed_value_per_way_through_choose(
    invoice: dict[str, Any], expected: str
) -> None:
    graph = Graph.compile(IF_ELSE, REGISTRY)

    assert graph.problems == []
    assert graph.run_sync({"invoice": invoice, "title": "Invoice 7"}).outputs == {
        "result": expected
    }


def test_two_comparisons_joined_by_all_decide_together() -> None:
    record = {
        "inputs": {"text": {}},
        "nodes": {
            "text": {"node": "give-text", "inputs": {"value": {"graph_input": "text"}}},
            "starts": {
                "node": "logic-compare",
                "inputs": {
                    "value": {"sources": [{"node": "text", "output": "result"}]},
                    "relation": {"constant": "starts_with"},
                    "other": {"constant": "INV"},
                    "ignore_case": {"constant": True},
                },
            },
            "ends": {
                "node": "logic-compare",
                "inputs": {
                    "value": {"sources": [{"node": "text", "output": "result"}]},
                    "relation": {"constant": "ends_with"},
                    "other": {"constant": "7"},
                },
            },
            "both": {
                "node": "logic-all",
                "inputs": {
                    "value_1": {"sources": [{"node": "starts", "output": "result"}]},
                    "value_2": {"sources": [{"node": "ends", "output": "result"}]},
                },
            },
            "decide": {
                "node": "control-if",
                "inputs": {
                    "value": {"sources": [{"node": "text", "output": "result"}]},
                    "then": {"sources": [{"node": "both", "output": "result"}]},
                },
            },
        },
        "outputs": {"result": {"node": "decide", "output": "then"}},
    }
    graph = Graph.compile(record, REGISTRY)

    assert graph.run_sync({"text": "inv-7"}).outputs == {"result": "inv-7"}
    assert graph.run_sync({"text": "rcpt-7"}).outputs == {"result": None}
    assert graph.run_sync({"text": "inv-8"}).outputs == {"result": None}


@pytest.mark.parametrize(
    ("value", "relation", "other", "expected"),
    [
        (Decimal("NaN"), "equals", Decimal("NaN"), False),
        (Decimal("sNaN"), "equals", Decimal(1), False),
        (Decimal("sNaN"), "not_equals", Decimal(1), True),
        (float("nan"), "equals", float("nan"), False),
    ],
)
def test_a_nan_equals_nothing_and_an_snan_raises_nothing(
    value: Any, relation: str, other: Any, expected: bool
) -> None:
    assert conductor_nodes.logic.compare(value, relation, other) is expected


@pytest.mark.parametrize("nan", [Decimal("NaN"), Decimal("sNaN"), float("nan")])
def test_a_nan_has_no_order_so_ordering_it_fails_with_not_ordered(nan: Any) -> None:
    with pytest.raises(NodeError) as raised:
        conductor_nodes.logic.compare(nan, "less", 1)

    assert [problem.type for problem in raised.value.problems] == ["not_ordered"]


@pytest.mark.parametrize("giver", ["give-list", "no-rows"])
def test_a_list_or_a_table_is_no_single_value_so_it_is_refused_when_the_graph_is_compiled(
    giver: str,
) -> None:
    graph = Graph.compile(
        make_graph(
            REGISTRY[giver],
            logic.compare,
            edges=[(f"{giver}.result", "logic-compare.value")],
            constants={"logic-compare.relation": "equals", "logic-compare.other": "a"},
        ),
        REGISTRY,
    )

    (problem,) = [p for p in graph.problems if p.type != "input_has_no_value"]
    assert problem.type.startswith("type_mismatch")
    assert problem.loc == ("nodes", "logic-compare", "inputs", "value")


def test_a_graph_input_can_feed_a_comparison_and_a_node_that_takes_a_text() -> None:
    graph = Graph.compile(
        make_graph(
            text.uppercase,
            logic.compare,
            edges=[],
            constants={"logic-compare.relation": "equals", "logic-compare.other": "Ida"},
            inputs={"name": ["text-uppercase.text", "logic-compare.value"]},
            outputs={"upper": "text-uppercase.result", "same": "logic-compare.result"},
        ),
        REGISTRY,
    )

    assert graph.problems == []
    assert graph.inputs["name"].type == "str"
    assert graph.run_sync({"name": "Ida"}).outputs == {"upper": "IDA", "same": True}


def test_a_model_gives_a_comparison_two_single_values() -> None:
    """A date comes only from a node, so the tool's schema has no place for one."""
    single = [{"type": kind} for kind in ("string", "integer", "number", "boolean", "null")]
    toolset = NodeToolset(REGISTRY, ["logic-compare"])

    inputs = toolset.tools["logic-compare"].tool_def.parameters_json_schema["properties"]
    assert (inputs["value"]["anyOf"], inputs["other"]["anyOf"]) == (single, single)

    lists = {"value": [1], "relation": "equals", "other": [1]}
    ((outcome, problems),) = told(agent_of(toolset, [("logic-compare", lists)]).run_sync("Compare"))
    assert outcome == "retried"
    assert [problem["loc"] for problem in problems] == [["inputs", "value"], ["inputs", "other"]]


def test_a_float_beside_a_decimal_is_compared_by_its_exact_binary_value() -> None:
    assert _holds(0.1, "greater", Decimal("0.1")) is True
    assert _holds(0.1, "equals", Decimal("0.1")) is False


def test_a_hosts_titles_reach_a_relation_of_logic_compare_and_leave_the_module_registry_as_it_was():
    titled = conductor_nodes.registry.reword(
        nodes={
            "logic-compare": {
                "inputs": {
                    "relation": {
                        "title": "Forhold",
                        "choices": {"greater": {"title": "Er større end"}},
                    }
                }
            }
        }
    )

    compare = titled.describe().nodes["logic-compare"]
    relation = compare.inputs["relation"]
    titles = {choice.id: choice.title for choice in relation.choices}
    assert (relation.title, titles["greater"], titles["equals"]) == (
        "Forhold",
        "Er større end",
        "Equals",
    )
    untitled = conductor_nodes.registry.describe().nodes["logic-compare"]
    assert untitled.inputs["relation"].title == "Relation"


def test_a_host_titles_the_ways_of_an_if_and_the_values_of_all():
    """Only the words change: a case the graph's author titled keeps that title."""
    danish = conductor_nodes.registry.reword(
        nodes={
            "control-if": {
                "inputs": {"then": {"title": "Hvis"}},
                "outputs": {"then": {"title": "Så"}, "else": {"title": "Ellers"}},
            },
            "logic-all": {"inputs": {"value_1": {"title": "Første"}}},
        }
    )

    def titles(cases: list[dict[str, str]] | None) -> list[tuple[str, str | None]]:
        given = {} if cases is None else {"cases": {"constant": cases}}
        record = {
            "nodes": {
                "both": {
                    "node": "logic-all",
                    "inputs": {"value_1": {"constant": True}, "value_2": {"constant": True}},
                },
                "if": {
                    "node": "control-if",
                    "inputs": {
                        "value": {"constant": "x"},
                        "then": {"sources": [{"node": "both", "output": "result"}]},
                        **given,
                    },
                },
            }
        }
        graph = Graph.compile(record, danish)
        assert graph.problems == []
        nodes = graph.describe().nodes
        ports = [
            *(each.port for name in ("both", "if") for each in nodes[name].inputs.values()),
            *nodes["if"].outputs.values(),
        ]
        return [
            (p.name, p.title) for p in ports if p.name in ("value_1", "value_2", "then", "else")
        ]

    values = [("value_1", "Første"), ("value_2", None)]
    assert titles(None) == [*values, ("then", "Hvis"), ("then", "Så"), ("else", "Ellers")]
    assert titles([{"name": "then", "title": "Over 1.000"}]) == [
        *values,
        ("then", "Over 1.000"),
        ("then", "Over 1.000"),
        ("else", "Ellers"),
    ]
