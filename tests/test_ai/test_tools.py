"""The tools a ``NodeToolset`` makes of a registry: their names, schemas and descriptions."""

from __future__ import annotations

import json
import re
from typing import Annotated, Literal, TypedDict

import conductor_nodes
import pytest
from conductor import Choice, NodeRegistry, Param, Series, Table, make_graph
from conductor_ai import NodeToolset
from pydantic import BaseModel, Discriminator
from pydantic_ai import Agent, ToolDefinition, UserError
from pydantic_ai.models.test import TestModel

from tests.test_ai.scripted import agent_of, succeeded, told

Customer = Annotated[
    str,
    Param(
        title="Customer",
        description="Who pays.",
        choices=[
            Choice("u1", "Ida"),
            Choice("u2", "Bo", "Away until Monday"),
            Choice("u3", "u3", "Pays by invoice"),
            "other",
        ],
    ),
]


class Person(TypedDict):
    name: str


def definitions(toolset: NodeToolset[object]) -> dict[str, ToolDefinition]:
    """Returns each tool's definition as a model is given it, by name."""
    return {name: tool.tool_def for name, tool in toolset.tools.items()}


def test_a_node_is_a_tool_with_its_inputs_as_the_schema() -> None:
    registry = NodeRegistry()

    @registry.node("cut-text", tags=["text"])
    def cut(text: str, length: Annotated[int, Param(ge=1)] = 3) -> str:
        """Keeps the first letters of a text.

        Args:
            text: The text to cut.
        """
        return text[:length]

    [tool] = definitions(NodeToolset(registry, registry)).values()
    assert tool.name == "cut-text"
    assert tool.description == "Cut text\nKeeps the first letters of a text."
    assert tool.parameters_json_schema == {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "The text to cut."},
            "length": {"type": "integer", "minimum": 1, "default": 3},
        },
        "required": ["text"],
        "additionalProperties": False,
    }
    assert tool.metadata == {
        "id": "cut-text",
        "version": 1,
        "category": "",
        "tags": ["text"],
        "extra": {},
        "asks": False,
        "native_in_code_mode": False,
    }


def test_a_node_with_no_description_has_its_title_as_the_tools() -> None:
    registry = NodeRegistry()

    @registry.node("n1", title="Cut a text")
    def cut(text: str) -> str:
        return text

    assert definitions(NodeToolset(registry, registry))["n1"].description == "Cut a text"


def test_a_model_reads_an_inputs_title_and_what_its_choices_say_in_the_description() -> None:
    registry = NodeRegistry()

    @registry.node("bill")
    def bill(c: Customer) -> str:
        return c

    schema = definitions(NodeToolset(registry, registry))["bill"].parameters_json_schema
    assert schema["properties"]["c"]["description"] == (
        "Customer\nWho pays.\nu1: Ida\nu2: Bo - Away until Monday\nu3: Pays by invoice"
    )


class Server(BaseModel):
    type: Literal["server"]
    kind: Annotated[
        str, Param(title="Kind", choices=[Choice("pg", "Postgres", "One server"), "lite"])
    ]


class File(BaseModel):
    type: Literal["file"]
    form: Annotated[str, Param(choices=[Choice("csv", "A table")])]


class Backup(BaseModel):
    to: Server


def test_a_model_reads_what_the_choices_of_a_models_field_say_once_where_the_field_is() -> None:
    registry = NodeRegistry()

    @registry.node("save")
    def save(
        one: Server, either: Annotated[Server | File, Discriminator("type")], many: list[Backup]
    ) -> str:
        return ""

    schema = definitions(NodeToolset(registry, registry))["save"].parameters_json_schema
    kind = schema["$defs"]["Server"]["properties"]["kind"]
    assert kind["description"] == "pg: Postgres - One server"
    assert schema["$defs"]["File"]["properties"]["form"]["description"] == "csv: A table"
    assert json.dumps(schema).count("Postgres") == 1


def test_a_registrys_own_words_for_a_choice_reach_the_model_also_for_each_item_of_a_series() -> (
    None
):
    registry = NodeRegistry()

    @registry.node("bill")
    def bill(c: Customer, all_of_them: Series[Customer]) -> str:
        return c

    port = {"title": "Kunde", "choices": {"u1": {"title": "Fru Ida"}}}
    danish = registry.reword(nodes={"bill": {"inputs": {"c": port, "all_of_them": port}}})
    said = definitions(NodeToolset(danish, danish))["bill"].parameters_json_schema["properties"]
    words = "u1: Fru Ida\nu2: Bo - Away until Monday\nu3: Pays by invoice"
    assert said["c"]["description"] == f"Kunde\nWho pays.\n{words}"
    assert said["all_of_them"]["items"]["description"] == words


def test_a_table_is_offered_as_rows_first() -> None:
    registry = NodeRegistry()

    @registry.node("greet")
    def greet(people: Table[Person]) -> str:
        return " ".join(people["name"])

    toolset = NodeToolset(registry, registry)
    schema = definitions(toolset)["greet"].parameters_json_schema
    assert schema["properties"]["people"]["anyOf"][0]["type"] == "array"
    calls = [("greet", {"people": [{"name": "Ida"}, {"name": "Bo"}]})]
    assert told(agent_of(toolset, calls).run_sync("x")) == [succeeded({"result": "Ida Bo"})]


# --- names -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("node_id", "name"),
    [
        ("cut-text", "cut-text"),
        ("Cut_2", "Cut_2"),
        ("version:3f2a", "version_3f2a"),
        ("klip tekst æøå", "klip_tekst____"),
        ("3d", "_3d"),
        ("-x", "_-x"),
        ("æ3", "_3"),
        ("a" * 80, "a" * 64),
        ("3" * 80, "_" + "3" * 63),
    ],
)
def test_a_tool_has_a_name_every_provider_takes(node_id: str, name: str) -> None:
    registry = NodeRegistry()
    registry.node(node_id)(len_of)

    [tool] = definitions(NodeToolset(registry, registry)).values()
    assert tool.name == name
    assert re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]{0,63}", tool.name)
    assert tool.metadata is not None
    assert tool.metadata["id"] == node_id


def len_of(text: str) -> int:
    return len(text)


def spaced_registry() -> NodeRegistry[None]:
    """A subgraph whose inputs a person named, as no Python function could."""
    registry = NodeRegistry()

    @registry.node("join")
    def join(a: str, b: str = "!") -> str:
        return f"{a} {b}"

    registry.subgraph(
        "greet",
        make_graph(join, inputs={"første navn": "join.a", "efternavn": "join.b"}),
    )
    return registry


def test_an_inputs_name_is_one_every_provider_takes_and_its_own_name_is_described() -> None:
    toolset = NodeToolset(spaced_registry(), ["greet"])
    schema = definitions(toolset)["greet"].parameters_json_schema
    assert list(schema["properties"]) == ["f_rste_navn", "efternavn"]
    assert schema["properties"]["f_rste_navn"]["description"] == "første navn"
    assert "description" not in schema["properties"]["efternavn"]

    calls = [("greet", {"f_rste_navn": "Ida"})]
    assert told(agent_of(toolset, calls).run_sync("x")) == [succeeded({"result": "Ida !"})]


def test_a_refused_input_is_named_as_the_model_knows_it() -> None:
    calls = [("greet", {"f_rste_navn": 3})]
    [(outcome, problems)] = told(
        agent_of(NodeToolset(spaced_registry(), ["greet"]), calls).run_sync("x")
    )
    assert outcome == "retried"
    assert [problem["loc"] for problem in problems] == [["inputs", "f_rste_navn"]]


def test_names_a_model_cannot_tell_apart_are_refused_where_the_toolset_is_made() -> None:
    registry = NodeRegistry()
    registry.node("cut text")(len_of)
    registry.node("cut:text")(len_of)
    registry.node("cut")(len_of)
    registry.subgraph(
        "sub",
        make_graph(
            ("a", registry["cut"]),
            ("b", registry["cut"]),
            edges=[],
            inputs={"på": "a.text", "pø": "b.text"},
            outputs={"a": "a.result", "b": "b.result"},
        ),
    )

    with pytest.raises(UserError) as refused:
        NodeToolset(registry, registry)
    assert "'cut text' and 'cut:text' are both named 'cut_text'" in str(refused.value)
    assert "'sub' has the inputs 'på' and 'pø', both named 'p_'" in str(refused.value)


def test_only_the_nodes_offered_need_names_of_their_own() -> None:
    registry = NodeRegistry()
    registry.node("cut text")(len_of)
    registry.node("cut:text")(len_of)
    assert list(NodeToolset(registry, ["cut:text"]).tools) == ["cut_text"]


@pytest.mark.parametrize("name", ["ctx", "self", "call", "graph"])
def test_an_input_may_have_any_name_a_python_parameter_has(name: str) -> None:
    registry = NodeRegistry()
    registry.node("len")(len_of)
    registry.subgraph("sub", make_graph(registry["len"], inputs={name: "len.text"}))

    calls = [("sub", {name: "abc"})]
    result = agent_of(NodeToolset(registry, registry), calls).run_sync("x")
    assert told(result) == [succeeded({"result": 3})]


# --- which nodes are tools ---------------------------------------------------


def guarded() -> NodeRegistry[None]:
    """A node only a graph's author can set up, and a subgraph that sets it up."""
    registry = NodeRegistry()

    @registry.node("shape")
    def shape(text: str, mode: Annotated[str, Param(constant_only=True)]) -> str:
        return text.upper() if mode == "upper" else text

    registry.subgraph("upper", make_graph(shape, constants={"shape.mode": "upper"}))
    return registry


def test_only_the_nodes_named_are_offered_and_a_subgraph_still_runs_the_others() -> None:
    toolset = NodeToolset(guarded(), ["upper"])
    assert set(toolset.tools) == {"upper"}
    result = agent_of(toolset, [("upper", {"text": "a"})]).run_sync("x")
    assert told(result) == [succeeded({"result": "A"})]


def test_a_registrys_filter_picks_the_tools_and_a_subgraph_still_finds_its_nodes() -> None:
    registry = guarded()
    toolset = NodeToolset(registry, registry.filter(lambda node: node.id.startswith("up")))
    result = agent_of(toolset, [("upper", {"text": "a"})]).run_sync("x")
    assert told(result) == [succeeded({"result": "A"})]


def test_a_named_node_that_cannot_be_a_tool_is_refused_where_the_toolset_is_made() -> None:
    with pytest.raises(UserError, match="'shape' can't be a tool: 'mode' gets no value"):
        NodeToolset(guarded(), ["shape", "upper"])


def test_a_named_subgraph_whose_graph_is_broken_is_refused() -> None:
    registry = guarded()
    registry.remove("shape")
    with pytest.raises(UserError, match="'upper' can't be a tool"):
        NodeToolset(registry, ["upper"])


def test_a_named_node_the_registry_does_not_have_is_refused() -> None:
    with pytest.raises(KeyError, match="uper"):
        NodeToolset(guarded(), ["uper"])


def test_a_constant_only_input_with_a_default_is_not_offered() -> None:
    registry = NodeRegistry()

    @registry.node("shape")
    def shape(text: str, mode: Annotated[str, Param(constant_only=True)] = "upper") -> str:
        return text.upper() if mode == "upper" else text

    [tool] = definitions(NodeToolset(registry, registry)).values()
    assert list(tool.parameters_json_schema["properties"]) == ["text"]


def test_the_ready_made_nodes_are_tools_and_a_model_can_call_each() -> None:
    """``TestModel`` calls every tool with arguments made from its schema.

    So the schemas are ones a model can fill in, inputs a hook adds included. A made-up value a node itself refuses,
    such as an unknown column, is a failure the model is told of.
    """
    registry = conductor_nodes.registry
    toolset = NodeToolset(
        registry, [node_id for node_id in registry if node_id != "control-switch"]
    )
    assert set(definitions(toolset)["logic-all"].parameters_json_schema["properties"]) == {
        "value_1",
        "value_2",
    }

    result = Agent(TestModel(), toolsets=[toolset], retries={"tools": 3}).run_sync("x")
    assert len(told(result)) >= len(toolset.tools)
