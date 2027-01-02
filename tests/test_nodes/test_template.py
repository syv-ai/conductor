"""Tests of ``text-template``: a text with names in double braces, where each name is an input of the node."""

from datetime import date
from decimal import Decimal
from enum import Enum, Flag, StrEnum
from typing import Any

import conductor_nodes
import pytest
from conductor import Graph, InvalidCallError, NodeRegistry, Series, Table, make_graph
from conductor_ai import NodeToolset
from conductor_nodes import text
from pydantic import BaseModel

from tests.test_ai.scripted import agent_of, succeeded, told


def _compiled(template: str) -> Graph[None]:
    """Compiles a graph of one ``text-template`` with this template."""
    return Graph.compile(
        make_graph(text.template, constants={"text-template.template": template}),
        conductor_nodes.registry,
    )


def _filled(template: str, **values: Any) -> str:
    """Returns the text a template gives with those values."""
    run = _compiled(template).run_sync(values)
    assert run.status == "complete", run.cause
    filled = run.outputs["result"]
    assert isinstance(filled, str)
    return filled


def test_each_name_is_an_input_once_in_the_order_the_template_has_them() -> None:
    graph = _compiled("Dear {{name}}, you owe {{ amount }} kr. Yours, {{sender}}. PS: {{name}}!")

    assert graph.problems == []
    assert list(graph.inputs) == ["name", "amount", "sender"]
    assert graph.run_sync({"name": "Ida", "amount": 250, "sender": "Bo"}).outputs == {
        "result": "Dear Ida, you owe 250 kr. Yours, Bo. PS: Ida!"
    }


@pytest.mark.parametrize(
    "name", ["beløb", "kundens fornavn", "Årets største ønske", "values", "a-b"]
)
def test_a_name_is_any_a_graph_input_can_have(name: str) -> None:
    assert list(_compiled("{{" + name + "}}").inputs) == [name]
    assert _filled("<{{ " + name + " }}>", **{name: "x"}) == "<x>"


@pytest.mark.parametrize(
    ("template", "filled"),
    [
        ("no names", "no names"),
        ("", ""),
        ('{"kunde": {"navn": "{{a}}", "antal": {{b}}}}', '{"kunde": {"navn": "A", "antal": B}}'),
        ("{{{a}}}", "{A}"),
        ("{{a}}{{b}}", "AB"),
        ("{a} }} {", "{a} }} {"),
    ],
)
def test_text_around_the_names_is_kept_single_braces_too(template: str, filled: str) -> None:
    """A prompt often has JSON in it."""
    names = _compiled(template).inputs
    assert _filled(template, **{name: name.upper() for name in names}) == filled


def test_a_value_is_put_in_as_it_is_and_never_filled_in_itself() -> None:
    assert _filled(r"{{a}}|{{b}}", a=r"{{b}} \1", b=1.5) == r"{{b}} \1|1.5"


class _Guest(BaseModel):
    name: str
    age: int


class _Named(_Guest):
    def __str__(self) -> str:
        return f"{self.name}, {self.age}"


class _NamedToo(_Named):
    pass


class _Status(StrEnum):
    OPEN = "open"


class _StatusToo(str, Enum):  # noqa: UP042  a host may have written it so
    OPEN = "open"


class _Flags(Flag):
    OPEN = 1


class _Plain(Enum):
    OPEN = "open"


def _fed(returns: Any, value: object) -> Graph[None]:
    """Compiles a graph where a node that returns ``value``, declared as ``returns``, feeds the template ``<{{x}}>``."""
    registry = NodeRegistry()
    registry.add_subregistry(text.registry)

    def source() -> Any:
        return value

    source.__annotations__["return"] = returns
    return Graph.compile(
        make_graph(
            registry.node("source")(source),
            text.template,
            edges=[("source.result", "text-template.x")],
            constants={"text-template.template": "<{{x}}>"},
        ),
        registry,
    )


@pytest.mark.parametrize(
    ("returns", "value", "written"),
    [
        (date, date(2027, 1, 2), "2027-01-02"),
        (Decimal, Decimal("2.50"), "2.50"),
        (bool, True, "True"),
        (_Named, _Named(name="Ida", age=30), "Ida, 30"),
        (_NamedToo, _NamedToo(name="Bo", age=31), "Bo, 31"),
        (_Status, _Status.OPEN, "open"),
        (_StatusToo, _StatusToo.OPEN, "open"),
    ],
)
def test_a_value_from_a_node_is_written_as_its_class_says(
    returns: Any, value: object, written: str
) -> None:
    assert _fed(returns, value).run_sync({}).outputs == {"result": f"<{written}>"}


@pytest.mark.parametrize(
    ("returns", "value"),
    [
        (_Guest, _Guest(name="Ida", age=30)),
        (_Plain, _Plain.OPEN),
        (_Flags, _Flags.OPEN),
        (bytes, b"ab"),
        (list[str], ["a", "b"]),
        (dict[str, int], {"a": 1}),
        (Table, [{"a": 1}]),
    ],
)
def test_a_value_that_does_not_say_how_it_reads_is_a_problem_when_the_graph_is_compiled(
    returns: Any, value: object
) -> None:
    (problem,) = _fed(returns, value).problems

    assert problem.type.startswith("type_mismatch")
    assert problem.loc == ("nodes", "text-template", "inputs", "x")


def test_the_type_of_a_value_is_one_the_registry_describes_so_a_host_can_word_it() -> None:
    (value,) = _compiled("{{x}}").inputs.values()

    own = value.type.split(" | ")[-1]
    assert text.registry.describe().types[own].title == "Has its own __str__"


def test_the_function_called_in_plain_code_takes_any_value() -> None:
    assert text.template("On {{day}}", day=date(2027, 1, 2)) == "On 2027-01-02"


def test_two_braces_are_written_by_a_value_that_is_two_braces() -> None:
    assert _filled("Write {{open}}name}} {{x}}", open="{{", x=1) == "Write {{name}} 1"


def test_a_graph_input_can_feed_a_name_and_a_node_that_takes_a_text() -> None:
    graph = Graph.compile(
        make_graph(
            text.uppercase,
            text.template,
            edges=[],
            constants={"text-template.template": "Dear {{name}}"},
            inputs={"name": ["text-uppercase.text", "text-template.name"]},
            outputs={"upper": "text-uppercase.result", "letter": "text-template.result"},
        ),
        conductor_nodes.registry,
    )

    assert graph.problems == []
    assert graph.inputs["name"].type == "str"
    assert graph.run_sync({"name": "Ida"}).outputs == {"upper": "IDA", "letter": "Dear Ida"}


def test_a_name_with_no_value_is_missing_when_the_graph_is_called() -> None:
    with pytest.raises(InvalidCallError) as refused:
        _compiled("{{a}} {{b}}").run_sync({"a": "x"})

    assert [(p.type, p.loc) for p in refused.value.problems] == [("missing_input", ("inputs", "b"))]


_NAME_RULE = (
    "A name can't be empty, and can't contain any of '.', '/', '@', '~'. Write a name such as 'customer' between "
    "the braces."
)


@pytest.mark.parametrize(
    ("template", "error", "message"),
    [
        ("Hi {{a.b}}", "template_name_invalid", f"'{{{{a.b}}}}' can't be filled in. {_NAME_RULE}"),
        ("Hi {{}}", "template_name_invalid", f"'{{{{}}}}' can't be filled in. {_NAME_RULE}"),
        (
            "Hi {{" + "a." * 5_000 + "}}",
            "template_name_invalid",
            f"'{{{{{'a.' * 14}' can't be filled in. {_NAME_RULE}",
        ),
        ("Hi {{ }}", "template_name_invalid", f"'{{{{ }}}}' can't be filled in. {_NAME_RULE}"),
        (
            "Hi {{ template }}",
            "template_name_taken",
            "'{{ template }}' can't be filled in, since the node uses that name itself. Write another name between "
            "the braces.",
        ),
        *(
            (
                template,
                "template_braces_without_name",
                f"'{shown}' has two opening braces that don't start a name. Write a name with no braces in it, then two "
                "closing braces.",
            )
            for template, shown in [
                ("Hi {{a", "{{a"),
                ("Hi {{a}, and {{b}}", "{{a}, and"),
                ("Hi {{a and {{b}}", "{{a and"),
                ("Hi {{a\nYours", "{{a"),
                ("Hi {{" + "a" * 100, "{{" + "a" * 28),
                ("Hi {{", "{{"),
                ("Hi {{{{a}}}}", "{{"),
                ("Hi {{a_{1}}}", "{{a_{1}}}"),
                ("Hi {{a{b}}}", "{{a{b}}}"),
            ]
        ),
    ],
)
def test_what_is_wrong_with_a_template_is_said_when_the_graph_is_compiled(
    template: str, error: str, message: str
) -> None:
    (problem,) = _compiled(template).problems

    assert (problem.type, problem.loc) == ("compute_hook_failed", ("nodes", "text-template"))
    assert problem.ctx["error"] == error
    assert problem.msg.endswith(f": {message}")


def test_a_loop_wired_to_a_name_gives_one_text_for_each_item() -> None:
    registry = NodeRegistry()
    registry.add_subregistry(text.registry)

    @registry.node("guests")
    def guests() -> Series[str]:
        return ["Ida", "Bo"]

    graph = Graph.compile(
        make_graph(
            guests,
            text.template,
            edges=[("guests.result", "text-template.name")],
            constants={"text-template.template": "Dear {{name}}, come on {{day}}."},
        ),
        registry,
    )

    assert graph.run_sync({"day": "Friday"}).outputs == {
        "result": ["Dear Ida, come on Friday.", "Dear Bo, come on Friday."]
    }


def test_a_subgraph_that_sets_the_template_is_an_agents_tool_and_the_model_gives_the_values() -> (
    None
):
    registry = NodeRegistry()
    registry.add_subregistry(text.registry)
    registry.subgraph(
        "write-reminder",
        make_graph(
            text.template,
            constants={"text-template.template": "Dear {{name}}, pay {{amount}} kr."},
        ),
    )
    toolset = NodeToolset(registry, ["write-reminder"])

    schema = toolset.tools["write-reminder"].tool_def.parameters_json_schema
    assert schema["required"] == ["name", "amount"]
    assert "{{name}}" in schema["properties"]["name"]["description"]
    assert schema["properties"]["name"]["anyOf"] == [
        {"type": "string"},
        {"type": "integer"},
        {"type": "number"},
        {"type": "boolean"},
    ]

    calls = [("write-reminder", {"name": "Ida", "amount": 250})]
    assert told(agent_of(toolset, calls).run_sync("Remind Ida")) == [
        succeeded({"result": "Dear Ida, pay 250 kr."})
    ]


def test_a_subgraph_that_declares_its_inputs_tells_the_model_what_each_value_is() -> None:
    registry = NodeRegistry()
    registry.add_subregistry(text.registry)
    amount = {"type": "int", "description": "What they owe, in kroner."}
    registry.subgraph(
        "write-reminder",
        {
            "inputs": {"amount": amount},
            "nodes": {
                "text": {
                    "node": "text-template",
                    "inputs": {
                        "template": {"constant": "Pay {{amount}} kr."},
                        "amount": {"graph_input": "amount"},
                    },
                }
            },
            "outputs": {"text": {"node": "text", "output": "result"}},
        },
    )
    toolset = NodeToolset(registry, ["write-reminder"])

    schema = toolset.tools["write-reminder"].tool_def.parameters_json_schema
    assert schema["properties"]["amount"] == {**amount, "type": "integer"}
    assert told(agent_of(toolset, [("write-reminder", {"amount": 250})]).run_sync("x")) == [
        succeeded({"text": "Pay 250 kr."})
    ]
