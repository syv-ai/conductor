"""Tests for ``registry.with_titles``, a host's own words for the nodes, types and categories of a registry.

A host that shows nodes in another language gives each node, port, choice, type and category a title of its own, by id,
instead of declaring the node again. Every place a host reads the node shows those titles, and nothing a run computes
or saves changes.
"""

from typing import Annotated, Literal

import pytest
from conductor import (
    Ask,
    Choice,
    Graph,
    NodeDeclarationError,
    NodeRegistry,
    Param,
    Run,
    host_type,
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
    registry = registry.with_titles(nodes=DANISH)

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
    registry = registry.with_titles(nodes=DANISH)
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


def _left_and_right() -> NodeRegistry[None]:
    registry = NodeRegistry()

    @registry.node("left", title="Left", description="For a test.")
    def left(mode: Literal["upper", "lower"]) -> str:
        return mode

    @registry.node("right", title="Right", description="For a test.")
    def right(mode: Literal["upper", "lower"]) -> str:
        return mode

    return registry


def _sharing_mode(registry: NodeRegistry[None], first: str, second: str) -> Graph[None]:
    record = make_graph(
        registry[first],
        registry[second],
        edges=[],
        inputs={"mode": [f"{first}.mode", f"{second}.mode"]},
        outputs={first: f"{first}.result", second: f"{second}.result"},
    )
    return Graph.compile(record, registry)


@pytest.mark.parametrize(
    "order", [("left", "right"), ("right", "left")], ids=["left-first", "right-first"]
)
def test_a_graph_input_shows_a_choice_title_only_where_every_port_behind_it_agrees(order):
    """A choice's title follows the rule a port's title does, whichever node comes first. A title is only what a
    person reads, so it never makes two inputs disagree on one graph input."""
    base = _left_and_right()
    one = base.with_titles(nodes={"left": {"inputs": {"mode": {"choices": {"upper": "Store"}}}}})
    both = base.with_titles(
        nodes={
            "left": {"inputs": {"mode": {"choices": {"upper": "Store"}}}},
            "right": {"inputs": {"mode": {"choices": {"upper": "Store"}}}},
        }
    )

    graph = _sharing_mode(one, *order)
    assert graph.problems == []
    assert [c.title for c in graph.inputs["mode"].choices] == ["upper", "lower"]
    assert [c.title for c in _sharing_mode(both, *order).inputs["mode"].choices] == [
        "Store",
        "lower",
    ]


def test_titles_go_on_a_new_registry_and_leave_the_one_they_came_from_as_it_was():
    """One registry can serve several languages, and a module's registry is never retitled for the whole process."""
    base = _registry()
    danish = base.with_titles(nodes=DANISH)
    german = base.with_titles(nodes={"case": {"title": "Groß und klein"}})

    assert [n.describe().title for n in (base["case"], danish["case"], german["case"])] == [
        "Case",
        "Store og små",
        "Groß und klein",
    ]
    assert base.describe().nodes[0].inputs[0].title == "Text"


def test_a_subgraph_node_shows_the_titles_of_the_nodes_inside_and_its_own():
    registry = _registry()
    inner = make_graph(registry["case"], defaults={"case.text": "a"})
    registry.add(subgraph("shout", title="Shout", description="For a test.")(inner))
    registry = registry.with_titles(nodes={**DANISH, "shout": {"title": "Råb"}})

    shout = next(n for n in registry.describe().nodes if n.id == "shout")
    assert shout.title == "Råb"
    assert _ports(shout.inputs) == [("text", "Tekst", "Teksten, der skal skiftes.", None)]
    assert _ports(shout.outputs) == [("result", "Skiftet", None, None)]

    outer = Graph.compile(make_graph(registry["shout"], defaults={"shout.text": "a"}), registry)
    assert _ports(outer.describe().nodes["shout"].outputs) == _ports(shout.outputs)


def test_a_subregistrys_titles_come_along_and_the_registrys_own_go_on_top():
    sub = _registry()
    sub = sub.with_titles(
        nodes={"case": {"title": "Versaler", "inputs": {"text": {"title": "Streng"}}}}
    )
    registry = NodeRegistry()
    registry.add_subregistry(sub)
    registry = registry.with_titles(nodes={"case": {"title": "Store og små"}})

    case = registry.describe().nodes[0]
    assert (case.title, case.inputs[0].title) == ("Store og små", "Streng")
    assert (
        registry.with_titles(nodes={"case": {"title": "Igen"}}).describe().nodes[0].inputs[0].title
        == "Streng"
    )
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
    registry = registry.with_titles(
        nodes={"greet": {"title": "Hils", "inputs": {"name": {"title": "Navn"}}}}
    )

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

    registry = registry.with_titles(
        nodes={"level": {"inputs": {"value": {"choices": {"1": "Én"}}}}}
    )
    assert [c.title for c in registry.describe().nodes[0].inputs[0].choices] == ["Én", "2"]


@pytest.mark.parametrize(
    ("titles", "fault"),
    [
        ({"cse": {"title": "x"}}, ("not_in_registry", ["nodes", "cse", "[key]"])),
        (
            {"case": {"inputs": {"txt": {"title": "x"}}}},
            ("not_in_registry", ["nodes", "case", "inputs", "txt", "[key]"]),
        ),
        (
            {"case": {"outputs": {"text": {"title": "x"}}}},
            ("not_in_registry", ["nodes", "case", "outputs", "text", "[key]"]),
        ),
        (
            {"case": {"inputs": {"mode": {"choices": {"up": "x"}}}}},
            ("not_in_registry", ["nodes", "case", "inputs", "mode", "choices", "up", "[key]"]),
        ),
        ({"case": {"title": " "}}, ("blank_text", ["nodes", "case", "title"])),
        (
            {"case": {"inputs": {"mode": {"choices": {"upper": ""}}}}},
            ("blank_text", ["nodes", "case", "inputs", "mode", "choices", "upper"]),
        ),
        ({"case": {"titel": "x"}}, ("extra_forbidden", ["nodes", "case", "titel"])),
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
        registry.with_titles(nodes=titles)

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
        registry.with_titles(nodes={"shout": {"inputs": {"text": {"title": "Tekst"}}}})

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
    titled = titled.with_titles(
        nodes={"count": {"title": "Tæl", "inputs": {"text": {"title": "Tekst"}}}}
    )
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
    titled = titled.with_titles(
        nodes={
            "pick": {
                "outputs": {"result": {"title": "Svar", "choices": {"yes": "Ja", "no": "Nej"}}}
            }
        }
    )
    record = make_graph(plain["pick"], defaults={"pick.text": "a"})
    run_plain = Graph.compile(record, plain).run({"text": "a"})
    run_titled = Graph.compile(record, titled).run({"text": "a"})

    (question,) = run_titled.waiting[0].questions
    assert (question.title, [c.title for c in question.choices]) == ("Svar", ["Ja", "Nej"])
    assert run_titled.to_json() == run_plain.to_json()


def test_an_asks_own_choice_title_wins_over_the_registrys():
    """The ``Ask`` is the more specific of the two, so the registry titles only a choice it leaves as its type has
    it."""
    registry = NodeRegistry()

    @registry.node("pick", title="Pick", description="For a test.", asks=True)
    def pick(text: str) -> Literal["yes", "no"]:
        raise Ask("Keep it?", choices=[Choice("yes", "Yes, keep it"), "no"])

    titled = registry.with_titles(
        nodes={"pick": {"outputs": {"result": {"choices": {"yes": "Ja", "no": "Nej"}}}}}
    )
    run = Graph.compile(make_graph(titled["pick"], defaults={"pick.text": "a"}), titled).run()

    (question,) = run.waiting[0].questions
    assert [c.title for c in question.choices] == ["Yes, keep it", "Nej"]


def _categorized() -> NodeRegistry[None]:
    logic = NodeRegistry(category="logic")

    @logic.node("negate", title="Negate", description="For a test.")
    def negate(value: bool) -> bool:
        return not value

    registry = _registry()
    registry.add_subregistry(logic)

    @registry.node("loop", title="Loop", description="For a test.", category="control")
    def loop(value: str) -> str:
        return value

    return registry


def test_a_category_shows_the_title_with_titles_gives_it_and_else_its_id():
    """A node with no category adds none, so ``case`` and ``strip`` add nothing."""
    registry = _categorized()
    assert registry.describe().categories == {"logic": "logic", "control": "control"}

    danish = registry.with_titles(categories={"logic": "Logik"})
    assert danish.describe().categories == {"logic": "Logik", "control": "control"}
    assert registry.describe().categories["logic"] == "logic"
    assert [n.category for n in danish.describe().nodes] == ["", "", "logic", "control"]


def test_a_categorys_title_comes_with_a_subregistry_and_given_again_goes_on_top():
    sub = _categorized().with_titles(categories={"logic": "Logik", "control": "Styring"})
    registry = NodeRegistry()
    registry.add_subregistry(sub)
    assert registry.describe().categories == {"logic": "Logik", "control": "Styring"}

    retitled = registry.with_titles(
        nodes={"case": {"title": "Store og små"}}, categories={"logic": "Logisk"}
    )
    assert retitled.describe().categories == {"logic": "Logisk", "control": "Styring"}


def test_where_both_registries_title_one_category_the_registrys_own_wins():
    host = _categorized().filter(lambda n: n.id == "negate")
    host = host.with_titles(categories={"logic": "Logik"})
    other = NodeRegistry(category="logic")

    @other.node("both", title="Both", description="For a test.")
    def both(value: bool) -> bool:
        return value

    host.add_subregistry(other.with_titles(categories={"logic": "Logic (en)"}))
    assert host.describe().categories == {"logic": "Logik"}


def _filtered(registry: NodeRegistry[None]) -> NodeRegistry[None]:
    return registry.filter(lambda n: n.category != "logic")


def _removed(registry: NodeRegistry[None]) -> NodeRegistry[None]:
    registry.remove("negate")
    return registry


def _replaced(registry: NodeRegistry[None]) -> NodeRegistry[None]:
    @node("negate", title="Negate", description="For a test.", category="text")
    def negate(value: bool) -> bool:
        return not value

    registry.replace(negate)
    return registry


@pytest.mark.parametrize(
    "drop", [_filtered, _removed, _replaced], ids=["filter", "remove", "replace"]
)
def test_a_categorys_title_goes_once_no_node_has_the_category(drop):
    """A title held for a category no node has would come back with the category, or win over a subregistry's own
    title for it, though the palette never showed it."""
    titled = _categorized().with_titles(categories={"logic": "Logik"})
    without = drop(titled)
    assert "logic" not in without.describe().categories
    with pytest.raises(NodeDeclarationError):
        without.with_titles(categories={"logic": "Logik"})

    logic = NodeRegistry(category="logic")

    @logic.node("again", title="Again", description="For a test.")
    def again(value: bool) -> bool:
        return value

    without.add_subregistry(logic.with_titles(categories={"logic": "Logic (en)"}))
    assert without.describe().categories["logic"] == "Logic (en)"


def test_a_subgraph_the_palette_leaves_out_adds_no_category():
    """An editor draws a group per category, so a category with no node listed would be an empty group."""
    registry = _categorized()
    registry.add(
        subgraph("broken", title="Broken", description="For a test.", category="hidden")(
            {"nodes": {"x": {"node": "gone"}}}
        )
    )
    described = registry.describe()
    assert "broken" not in [n.id for n in described.nodes]
    assert described.categories == {"logic": "logic", "control": "control"}


def test_faults_in_titles_and_categories_are_refused_together_titles_first():
    with pytest.raises(NodeDeclarationError) as refused:
        _categorized().with_titles(nodes={"cse": {"title": "x"}}, categories={"lgic": "Logik"})

    assert [error["loc"] for error in refused.value.problems[0].ctx["errors"]] == [
        ["nodes", "cse", "[key]"],
        ["categories", "lgic", "[key]"],
    ]


@pytest.mark.parametrize(
    ("categories", "fault"),
    [
        ({"lgic": "Logik"}, ("not_in_registry", ["categories", "lgic", "[key]"])),
        ({"": "Andet"}, ("not_in_registry", ["categories", "", "[key]"])),
        ({"logic": " "}, ("blank_text", ["categories", "logic"])),
        ({"logic": 1}, ("string_type", ["categories", "logic"])),
    ],
    ids=["no-such-category", "no-category", "a-blank-title", "not-text"],
)
def test_a_title_for_a_category_no_node_has_or_a_blank_one_is_refused(categories, fault):
    registry = _categorized()
    with pytest.raises(NodeDeclarationError) as refused:
        registry.with_titles(categories=categories)

    (problem,) = refused.value.problems
    assert problem.type == "invalid_declaration_argument"
    assert [(error["type"], error["loc"]) for error in problem.ctx["errors"]] == [fault]


@host_type("money", title="Money")
class Money(float):
    pass


@node("weigh", title="Weigh", description="For a test.")
def weigh(text: str, times: int = 1) -> list[float]:
    return [float(len(text))] * times


@node("price", title="Price", description="For a test.")
def price(text: str) -> Money:
    return Money(len(text))


def _weighing(*types: type) -> NodeRegistry[None]:
    registry = NodeRegistry(types=types)
    registry.add(weigh, price)
    return registry


def _type_titles(registry: NodeRegistry[None]) -> dict[str, str]:
    return {t.id: t.title for t in registry.describe().types}


def test_a_type_shows_the_title_with_titles_gives_it_and_else_its_own():
    """Conductor's own types and a host's are titled by one rule. The ``float`` inside ``list[float]`` is a type of
    its own."""
    registry = _weighing()
    danish = registry.with_titles(types={"str": "Tekst", "float": "Tal", "money": "Beløb"})

    assert _type_titles(danish) == {
        "str": "Tekst",
        "int": "Whole number",
        "list": "List",
        "float": "Tal",
        "money": "Beløb",
    }
    assert _type_titles(registry)["str"] == "Text"
    assert _type_titles(registry)["money"] == "Money"


def test_a_types_title_comes_with_a_subregistry_and_the_registrys_own_wins():
    sub = _weighing().with_titles(types={"str": "Streng", "int": "Heltal"})
    registry = _registry().with_titles(types={"str": "Tekst"})
    registry.add_subregistry(sub)

    titles = _type_titles(registry)
    assert (titles["str"], titles["int"], titles["list"]) == ("Tekst", "Heltal", "List")
    assert _type_titles(registry.filter(lambda _: True)) == titles
    assert _type_titles(sub)["str"] == "Streng"

    again = registry.with_titles(types={"str": "Ord"})
    assert (_type_titles(again)["str"], _type_titles(again)["int"]) == ("Ord", "Heltal")


@pytest.mark.parametrize("named", [(), (Money,)], ids=["only-used", "named-by-the-host"])
def test_a_types_title_goes_once_the_type_does(named):
    """A type the host named stays in the registry when no node uses it, and so does its title."""
    registry = _weighing(*named).with_titles(types={"money": "Beløb", "str": "Tekst"})
    registry.remove("price")
    registry.add(price)

    assert _type_titles(registry)["money"] == ("Beløb" if named else "Money")
    assert _type_titles(registry)["str"] == "Tekst"


@pytest.mark.parametrize(
    ("types", "fault"),
    [
        ({"strr": "Tekst"}, ("not_in_registry", ["types", "strr", "[key]"])),
        ({"bool": "Ja eller nej"}, ("not_in_registry", ["types", "bool", "[key]"])),
        ({"Any": "Alt"}, ("not_in_registry", ["types", "Any", "[key]"])),
        ({"str": " "}, ("blank_text", ["types", "str"])),
        ({"str": 1}, ("string_type", ["types", "str"])),
    ],
    ids=["no-such-type", "a-type-no-node-uses", "any", "a-blank-title", "not-text"],
)
def test_a_title_for_a_type_the_registry_doesnt_have_or_a_blank_one_is_refused(types, fault):
    with pytest.raises(NodeDeclarationError) as refused:
        _weighing().with_titles(types=types)

    (problem,) = refused.value.problems
    assert problem.type == "invalid_declaration_argument"
    assert [(error["type"], error["loc"]) for error in problem.ctx["errors"]] == [fault]
