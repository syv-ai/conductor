"""Tests for ``registry.retitle``, a host's own words for the nodes of a registry.

A host that shows nodes in another language gives each node, port and choice a title of its own, by id, instead of
declaring the node again. Every place a host reads the node shows those titles, and nothing a run computes or saves
changes.
"""

from typing import Annotated, Literal

import pytest
from conductor import (
    Ask,
    Graph,
    NodeDeclarationError,
    NodeRegistry,
    Param,
    Run,
    make_graph,
    node,
    subgraph,
)

DANISH = {
    "case": {
        "title": "Store og små",
        "description": "Skifter mellem store og små bogstaver.",
        "inputs": {
            "text": {"title": "Tekst", "description": "Teksten, der skal skiftes."},
            "mode": {"title": "Måde", "choices": {"upper": "Store"}},
        },
        "outputs": {"result": {"title": "Skiftet"}},
    },
}


def _registry() -> NodeRegistry[None]:
    registry = NodeRegistry()

    @registry.node("case", title="Case", description="Changes the case of a text.")
    def case(
        text: Annotated[str, Param(title="Text")],
        mode: Annotated[Literal["upper", "lower"], Param(title="Mode")] = "upper",
    ) -> Annotated[str, Param(title="Changed")]:
        return text.upper() if mode == "upper" else text.lower()

    @registry.node("strip", title="Strip", description="Strips a text.")
    def strip(text: Annotated[str, Param(title="Text")]) -> str:
        return text.strip()

    return registry


def _ports(ports) -> list[tuple]:
    return [
        (port.name, port.title, port.description, port.choices and [c.title for c in port.choices])
        for port in ports
    ]


def test_the_palette_shows_a_registrys_own_titles_and_keeps_the_nodes_words_elsewhere():
    registry = _registry()
    registry.retitle(DANISH)

    case, strip = registry.describe().nodes
    assert (case.title, case.description) == (
        "Store og små",
        "Skifter mellem store og små bogstaver.",
    )
    assert _ports(case.inputs) == [
        ("text", "Tekst", "Teksten, der skal skiftes.", None),
        ("mode", "Måde", None, ["Store", "lower"]),
    ]
    assert _ports(case.outputs) == [("result", "Skiftet", None, None)]
    assert (strip.title, _ports(strip.inputs)) == ("Strip", [("text", "Text", None, None)])


def test_a_compiled_graph_shows_the_titles_in_its_description_inputs_and_outputs():
    """``graph.inputs`` takes the title the ports behind a graph input agree on, so retitling one of two ports that
    share it leaves the graph input untitled, as two ports titled apart always do."""
    registry = _registry()
    registry.retitle(DANISH)
    record = make_graph(registry["case"], defaults={"case.text": "a", "case.mode": "upper"})
    graph = Graph.compile(record, registry)

    described = graph.describe().nodes["case"]
    assert _ports(input.port for input in described.inputs) == _ports(
        registry.describe().nodes[0].inputs
    )
    assert _ports(described.outputs) == [("result", "Skiftet", None, None)]
    assert _ports(graph.inputs.values()) == [
        ("text", "Tekst", "Teksten, der skal skiftes.", None),
        ("mode", "Måde", None, ["Store", "lower"]),
    ]
    assert _ports(graph.outputs.values()) == [("result", "Skiftet", None, None)]

    shared = make_graph(
        registry["case"],
        registry["strip"],
        edges=[],
        inputs={"line": ["case.text", "strip.text"]},
        outputs={"cased": "case.result", "stripped": "strip.result"},
    )
    assert Graph.compile(shared, registry).inputs["line"].title is None


def test_a_port_retitled_on_one_node_shares_a_graph_input_with_the_same_port_unretitled():
    """A choice's title is only what a person reads, so it never makes two inputs disagree on one graph input."""
    registry = NodeRegistry()

    @registry.node("left", title="Left", description="For a test.")
    def left(mode: Literal["upper", "lower"]) -> str:
        return mode

    @registry.node("right", title="Right", description="For a test.")
    def right(mode: Literal["upper", "lower"]) -> str:
        return mode

    registry.retitle({"left": {"inputs": {"mode": {"choices": {"upper": "Store"}}}}})
    record = make_graph(
        left,
        right,
        edges=[],
        inputs={"mode": ["left.mode", "right.mode"]},
        outputs={"left": "left.result", "right": "right.result"},
    )

    graph = Graph.compile(record, registry)
    assert graph.problems == []
    assert [c.title for c in graph.inputs["mode"].choices] == ["Store", "lower"]


def test_a_subgraph_node_shows_the_titles_of_the_nodes_inside_and_its_own():
    registry = _registry()
    inner = make_graph(registry["case"], defaults={"case.text": "a"})
    registry.add(subgraph("shout", title="Shout", description="For a test.")(inner))
    registry.retitle({**DANISH, "shout": {"title": "Råb"}})

    shout = next(n for n in registry.describe().nodes if n.id == "shout")
    assert shout.title == "Råb"
    assert _ports(shout.inputs) == [("text", "Tekst", "Teksten, der skal skiftes.", None)]
    assert _ports(shout.outputs) == [("result", "Skiftet", None, None)]

    outer = Graph.compile(make_graph(registry["shout"], defaults={"shout.text": "a"}), registry)
    assert _ports(outer.describe().nodes["shout"].outputs) == _ports(shout.outputs)


def test_a_subregistrys_titles_come_along_and_the_registrys_own_go_on_top():
    sub = _registry()
    sub.retitle({"case": {"title": "Versaler", "inputs": {"text": {"title": "Streng"}}}})
    registry = NodeRegistry()
    registry.add_subregistry(sub)
    registry.retitle({"case": {"title": "Store og små"}})

    case = registry.describe().nodes[0]
    assert (case.title, case.inputs[0].title) == ("Store og små", "Streng")
    assert registry.filter(lambda _: True).describe().nodes[0].title == "Store og små"
    assert sub.describe().nodes[0].title == "Versaler"


def test_every_version_of_a_node_is_retitled_each_port_where_it_declares_it():
    @node("greet", title="Greet", description="For a test.")
    def greet_v1(name: str) -> str:
        return name

    @node("greet", title="Greet", description="For a test.", replaces=greet_v1)
    def greet(name: str, polite: bool = False) -> str:
        return name

    registry = NodeRegistry()
    registry.add(greet)
    registry.retitle({"greet": {"title": "Hils", "inputs": {"name": {"title": "Navn"}}}})

    older = registry["greet"].versions[1]
    assert older.title == "Hils"
    graph = Graph.compile(
        make_graph(registry["greet"], defaults={"greet.name": "a"}).model_copy(deep=True),
        registry,
    )
    assert graph.inputs["name"].title == "Navn"


def test_a_choice_whose_id_isnt_text_is_keyed_by_its_json_text():
    registry = NodeRegistry()

    @registry.node("level", title="Level", description="For a test.")
    def level(value: Literal[1, 2]) -> int:
        return value

    registry.retitle({"level": {"inputs": {"value": {"choices": {"1": "Én"}}}}})
    assert [c.title for c in registry.describe().nodes[0].inputs[0].choices] == ["Én", "2"]


@pytest.mark.parametrize(
    ("titles", "fault"),
    [
        ({"cse": {"title": "x"}}, ("not_in_registry", ["titles", "cse", "[key]"])),
        (
            {"case": {"inputs": {"txt": {"title": "x"}}}},
            ("not_in_registry", ["titles", "case", "inputs", "txt", "[key]"]),
        ),
        (
            {"case": {"outputs": {"text": {"title": "x"}}}},
            ("not_in_registry", ["titles", "case", "outputs", "text", "[key]"]),
        ),
        (
            {"case": {"inputs": {"mode": {"choices": {"up": "x"}}}}},
            ("not_in_registry", ["titles", "case", "inputs", "mode", "choices", "up", "[key]"]),
        ),
        ({"case": {"title": " "}}, ("blank_text", ["titles", "case", "title"])),
        (
            {"case": {"inputs": {"mode": {"choices": {"upper": ""}}}}},
            ("blank_text", ["titles", "case", "inputs", "mode", "choices", "upper"]),
        ),
        ({"case": {"titel": "x"}}, ("extra_forbidden", ["titles", "case", "titel"])),
    ],
    ids=[
        "no-such-node",
        "no-such-input",
        "an-input-named-as-an-output",
        "no-such-choice",
        "a-blank-title",
        "a-blank-choice-title",
        "a-misspelt-key",
    ],
)
def test_a_title_for_nothing_in_the_registry_or_a_blank_one_is_refused(titles, fault):
    registry = _registry()
    with pytest.raises(NodeDeclarationError) as refused:
        registry.retitle(titles)

    (problem,) = refused.value.problems
    assert problem.type == "invalid_declaration_argument"
    assert [(error["type"], error["loc"]) for error in problem.ctx["errors"]] == [fault]
    assert registry.describe().nodes[0].title == "Case"


def test_a_subgraphs_ports_are_titled_in_its_record_so_a_title_for_one_is_refused():
    registry = _registry()
    registry.add(
        subgraph("shout", title="Shout", description="For a test.")(make_graph(registry["case"]))
    )
    with pytest.raises(NodeDeclarationError) as refused:
        registry.retitle({"shout": {"inputs": {"text": {"title": "Tekst"}}}})

    assert [error["type"] for error in refused.value.problems[0].ctx["errors"]] == [
        "not_in_registry"
    ]


def test_titles_change_no_fingerprint_no_result_and_no_saved_run():
    """A run of a graph compiled before the titles is saved the same, loads into one compiled after them, and its
    calls are reused there, since each node's code fingerprint is the same."""
    calls: list[str] = []

    def registry_counting_calls() -> NodeRegistry[None]:
        registry = NodeRegistry()

        @registry.node("count", title="Count", description="For a test.")
        def count(text: Annotated[str, Param(title="Text")]) -> int:
            calls.append(text)
            return len(text)

        return registry

    plain, titled = registry_counting_calls(), registry_counting_calls()
    titled.retitle({"count": {"title": "Tæl", "inputs": {"text": {"title": "Tekst"}}}})
    record = make_graph(plain["count"], defaults={"count.text": "ab"})
    before, after = Graph.compile(record, plain), Graph.compile(record, titled)

    assert after.fingerprint == before.fingerprint
    run_before, run_after = before.run(), after.run()
    assert run_after.outputs == run_before.outputs == {"result": 2}
    assert run_after.to_json() == run_before.to_json()
    assert Run.from_json(run_before.to_json(), after).to_json() == run_before.to_json()
    after.run(previous=run_before)
    assert calls == ["ab", "ab"]


def test_a_waiting_question_shows_the_titles_and_the_saved_run_keeps_the_nodes_own():
    def registry_with_pick() -> NodeRegistry[None]:
        registry = NodeRegistry()

        @registry.node("pick", title="Pick", description="For a test.", asks=True)
        def pick(text: str) -> Annotated[Literal["yes", "no"], Param(title="Answer")]:
            raise Ask("Keep it?", choices=["yes", "no"])

        return registry

    plain, titled = registry_with_pick(), registry_with_pick()
    titled.retitle(
        {"pick": {"outputs": {"result": {"title": "Svar", "choices": {"yes": "Ja", "no": "Nej"}}}}}
    )
    record = make_graph(plain["pick"], defaults={"pick.text": "a"})
    run_plain = Graph.compile(record, plain).run({"text": "a"})
    run_titled = Graph.compile(record, titled).run({"text": "a"})

    (question,) = run_titled.waiting[0].questions
    assert (question.title, [c.title for c in question.choices]) == ("Svar", ["Ja", "Nej"])
    assert run_titled.to_json() == run_plain.to_json()
