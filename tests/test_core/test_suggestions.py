"""Tests for suggestions: values an input or a question proposes, beside any other value its type takes.

Choices limit a value. Suggestions don't: an editor shows them beside a box a person may write in. They are on
``Param(suggestions=)`` or ``Ask(suggestions=)``, and each is a value its type takes.
"""

import json
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

import pytest
from conductor import (
    SKIPPED,
    Ask,
    Choice,
    Graph,
    NodeDeclarationError,
    NodeRegistry,
    Param,
    PortDescription,
    Run,
    Series,
    Waiting,
    make_graph,
    node,
)
from pydantic import AfterValidator, BaseModel

from tests.test_core.nodes import registry_of

DATABASES = [Choice("pg", "Postgres", "One server, SQL"), Choice("lite", "SQLite")]
#: ``DATABASES`` as JSON.
SHOWN = [
    {"id": "pg", "title": "Postgres", "description": "One server, SQL"},
    {"id": "lite", "title": "SQLite", "description": None},
]


def _asking(returns: Any, **ask: Any) -> Run[None]:
    """A run that waits for the answer to ``Ask("Which?", **ask)``, raised by a node that returns ``returns``."""

    @node("q", title="Q", description="For a test.", asks=True)
    def q() -> returns:
        raise Ask("Which?", **ask)

    return Graph.compile(make_graph(q), registry_of(q)).run_sync()


def _suggested(port: PortDescription) -> Any:
    return port.model_dump(mode="json")["suggestions"]


def _ids(port: PortDescription) -> list[object] | None:
    return None if port.suggestions is None else [each.id for each in port.suggestions]


def _given(run: Run[None], answer: Any) -> Any:
    return run.with_answers(run.waiting[0], answer).resume_sync().outputs["result"]


def _takes(hint: Any) -> Any:
    """A node whose one input ``x`` is of ``hint``."""

    @node("takes", title="Takes", description="For a test.")
    def takes(x: hint) -> str:
        return repr(x)

    return takes


@pytest.mark.parametrize(
    ("returns", "ask"),
    [
        (Annotated[str, Param(suggestions=DATABASES)], {}),
        (str, {"suggestions": DATABASES}),
        (Annotated[str, Param(suggestions=DATABASES)], {"suggestions": ["pg", "lite"]}),
    ],
    ids=["on-the-type", "on-the-ask", "on-both-by-id"],
)
def test_a_question_shows_its_suggestions_and_takes_any_other_value_too(returns, ask):
    run = _asking(returns, **ask)
    (question,) = run.waiting[0].questions

    assert _suggested(question) == SHOWN
    assert (question.choices, question.json_schema) == (None, {"type": "string"})
    assert [_given(run, answer) for answer in ("pg", "duckdb")] == ["pg", "duckdb"]


def test_an_inputs_suggestions_limit_nothing():
    """Not a constant, not a caller's value, not an edge, and not what an output may be wired to."""
    takes = _takes(Annotated[str, Param(suggestions=DATABASES)])

    @node("says", title="Says", description="For a test.")
    def says() -> Literal["duckdb"]:
        return "duckdb"

    registry = registry_of(takes, says)
    constant = Graph.compile(make_graph(takes, constants={"takes.x": "duckdb"}), registry)
    called = Graph.compile(make_graph(takes), registry)
    wired = Graph.compile(make_graph(says, takes, edges=[("says.result", "takes.x")]), registry)

    assert _suggested(takes.describe().inputs["x"]) == SHOWN
    assert constant.run_sync().outputs == {"result": "'duckdb'"}
    assert called.run_sync({"x": "duckdb"}).outputs == {"result": "'duckdb'"}
    assert wired.run_sync().outputs == {"result": "'duckdb'"}


@pytest.mark.parametrize(
    ("returns", "ask"),
    [
        (str, {}),
        (str, {"suggestions": []}),
        (Annotated[str, Param(suggestions=[])], {}),
        (Annotated[str, Param(suggestions=DATABASES)], {"suggestions": []}),
    ],
    ids=["not-given", "empty-on-the-ask", "empty-on-the-type", "an-ask-takes-away-its-types"],
)
def test_with_no_suggestions_they_are_null_and_any_value_is_taken(returns, ask):
    """An empty list limits nothing, so it is no mistake, as an empty list of choices is: an agent may have no idea
    to propose."""
    run = _asking(returns, **ask)
    loaded = Run.from_json(run.to_json(), run.graph)
    for waiting in (run.waiting[0], loaded.waiting[0]):
        (question,) = json.loads(waiting.model_dump_json())["questions"]
        assert question["suggestions"] is None
    assert _given(loaded, "duckdb") == "duckdb"
    (record,) = loaded.with_answers("q", "duckdb").asked
    assert record.questions[0].suggestions is None


@pytest.mark.parametrize("on_the_type", [True, False], ids=["on-the-type", "on-the-ask"])
def test_suggestions_for_several_are_of_one_item_each(on_the_type):
    run = (
        _asking(Annotated[Series[str], Param(suggestions=DATABASES)])
        if on_the_type
        else _asking(Series[str], suggestions=DATABASES)
    )
    assert _suggested(run.waiting[0].questions[0]) == SHOWN
    assert _given(run, ["pg", "duckdb"]) == ["pg", "duckdb"]


def test_on_several_outputs_an_ask_gives_suggestions_by_name():
    @dataclass
    class Plan:
        database: str
        days: int
        why: str = SKIPPED

    run = _asking(Plan, suggestions={"database": ["pg"], "days": [1, 5]}, default={"days": 1})
    assert [_ids(question) for question in run.waiting[0].questions] == [["pg"], [1, 5], None]
    answered = run.with_answers("q", {"database": "duckdb", "days": 3}).resume_sync()
    assert answered.results["q"] == {"database": "duckdb", "days": 3, "why": None}


def test_suggestions_are_kept_with_the_question_in_a_saved_run_and_in_a_stored_waiting_call():
    run = _asking(str, suggestions=DATABASES)
    graph = run.graph
    loaded = Run.from_json(run.to_json(), graph)
    assert loaded.waiting == run.waiting
    assert Waiting.model_validate_json(run.waiting[0].model_dump_json()) == run.waiting[0]
    assert loaded.to_json() == run.to_json()

    answered = Run.from_json(loaded.with_answers("q", "duckdb").to_json(), graph)
    assert _suggested(answered.asked[0].questions[0]) == SHOWN


@pytest.mark.parametrize(
    ("hint", "suggestions", "fault"),
    [
        (int, ["many"], ("int_type", [0])),
        (Annotated[str, Param(max_length=3)], ["pg", "lite"], ("string_too_long", [1])),
        (str, "pg", ("list_type", [])),
        (str, ["pg", "pg"], ("choice_twice", [])),
        (Annotated[str, Param(choices=["pg"])], ["lite"], ("not_a_choice", [0])),
        (Literal["pg"], ["lite"], ("literal_error", [0])),
        (Any, [object()], ("no_json_form", [0])),
    ],
    ids=[
        "wrong-type",
        "over-a-limit",
        "text",
        "twice",
        "no-choice",
        "no-literal",
        "no-json",
    ],
)
def test_a_suggestion_its_type_refuses_is_refused_where_it_is_written(hint, suggestions, fault):
    """By the rules of a choice, so a person is never offered a value that is refused once it is picked."""
    with pytest.raises(NodeDeclarationError) as refused:
        _takes(Annotated[hint, Param(suggestions=suggestions)])
    (problem,) = refused.value.problems
    assert problem.type == "suggestions_invalid"
    assert [(error["type"], error["loc"]) for error in problem.ctx["errors"]] == [fault]

    run = _asking(hint, suggestions=suggestions)
    assert (run.status, run.cause.type) == ("failed", "invalid_ask")
    assert [(error["type"], error["loc"]) for error in run.cause.ctx["errors"]] == [
        (fault[0], ["suggestions", "result", *fault[1]])
    ]


def test_a_suggestion_beside_choices_is_one_of_them():
    """Choices limit the value, so a suggestion, a value that is taken, is a choice. A bare one has the choice's
    title."""
    choices = [*DATABASES, Choice("duck", "DuckDB")]
    typed = _takes(Annotated[str, Param(choices=choices, suggestions=["pg", "lite"])])
    assert _suggested(typed.describe().inputs["x"]) == SHOWN

    asked = _asking(str, choices=choices, suggestions=["pg", "lite"])
    assert _suggested(asked.waiting[0].questions[0]) == SHOWN
    refused = _asking(str, choices=["pg"], suggestions=["lite"])
    assert refused.cause.ctx["reason"] == (
        "the suggestions for 'result' are wrong (the value is not \"pg\")"
    )


def test_an_ask_that_gives_choices_takes_its_types_suggestions_away():
    """An ``Ask``'s list says all there is to pick from, so one value is never shown under two titles."""
    typed = Annotated[str, Param(suggestions=DATABASES)]
    (question,) = _asking(typed, choices=["pg", "duck"]).waiting[0].questions

    assert question.suggestions is None
    # a bare choice has the title the type gives the value
    assert [choice.title for choice in question.choices or ()] == ["Postgres", "duck"]


def test_an_asks_suggestions_replace_its_types():
    run = _asking(Annotated[str, Param(suggestions=DATABASES)], suggestions=["lite", "duck"])
    (question,) = run.waiting[0].questions
    assert [(each.id, each.title) for each in question.suggestions or ()] == [
        ("lite", "SQLite"),
        ("duck", "duck"),
    ]


def test_a_graph_input_shows_the_suggestions_the_inputs_of_its_type_agree_on():
    """As it shows their widget. Suggestions are no part of a type, so they never keep two inputs apart."""

    def shown(*hints: Any) -> list[object] | None:
        registry = NodeRegistry()
        for number, hint in enumerate(hints):

            @registry.node(f"n{number}", title="N", description="For a test.")
            def takes(x: hint) -> str:
                return repr(x)

        nodes = [registry[f"n{number}"] for number in range(len(hints))]
        record = make_graph(
            *nodes,
            edges=[],
            inputs={"x": [f"{n.id}.x" for n in nodes]},
            outputs={n.id: f"{n.id}.result" for n in nodes},
        )
        graph = Graph.compile(record, registry)
        assert graph.problems == []
        return _ids(graph.inputs["x"])

    pg = Annotated[str, Param(suggestions=["pg"])]
    assert shown(pg) == ["pg"]
    assert shown(pg, Annotated[str, Param(suggestions=["pg"], title="X")]) == ["pg"]
    assert shown(pg, Annotated[str, Param(suggestions=["lite"])]) is None
    assert shown(pg, str) is None
    assert shown(pg, Any) == ["pg"]


def test_with_titles_titles_a_suggestion_as_it_does_a_choice():
    """By the value's id, under ``choices``, in an input, a graph input and a question. An ``Ask``'s own words win."""
    registry = NodeRegistry()
    typed = Annotated[str, Param(suggestions=DATABASES)]

    @registry.node("pick", title="Pick", description="For a test.", asks=True)
    def pick(like: typed) -> typed:
        raise Ask("Which?", suggestions=["pg", Choice("lite", "A file")])

    words = {"choices": {"pg": {"description": "Én server"}, "lite": {"title": "SQLite (fil)"}}}
    danish = registry.with_titles(
        nodes={"pick": {"inputs": {"like": words}, "outputs": {"result": words}}}
    )
    graph = Graph.compile(make_graph(danish["pick"]), danish)
    (question,) = graph.run_sync({"like": "pg"}).waiting[0].questions

    def texts(port: PortDescription) -> list[tuple[str, str | None]]:
        return [(each.title, each.description) for each in port.suggestions or ()]

    titled = [("Postgres", "Én server"), ("SQLite (fil)", None)]
    assert texts(danish["pick"].describe().inputs["like"]) == titled
    assert texts(graph.inputs["like"]) == titled
    assert texts(question) == [("Postgres", "Én server"), ("A file", None)]

    with pytest.raises(NodeDeclarationError) as refused:
        registry.with_titles(nodes={"pick": {"inputs": {"like": {"choices": {"duck": {}}}}}})
    assert refused.value.problems[0].ctx["errors"][0]["type"] == "not_in_registry"


def test_suggestions_inside_a_type_are_examples_in_its_json_schema():
    """There is no description of a list's item or a model's field to show them in."""

    class Connection(BaseModel):
        database: Annotated[str, Param(suggestions=DATABASES)]

    class Row(TypedDict):
        database: Annotated[str, Param(suggestions=DATABASES)]

    item = {"type": "string", "examples": ["pg", "lite"]}
    empty = _takes(list[Annotated[str, Param(suggestions=[])]]).describe().inputs["x"]
    assert empty.json_schema == {"type": "array", "items": {"type": "string"}}
    listed = _takes(list[Annotated[str, Param(suggestions=DATABASES)]])
    assert listed.describe().inputs["x"].json_schema == {"type": "array", "items": item}
    for fields in (Connection, Row):
        schema: Any = _takes(fields).describe().inputs["x"].json_schema
        assert schema["properties"]["database"] == {**item, "title": "Database"}


@pytest.mark.parametrize(
    "inside",
    [
        list[Annotated[int, Param(suggestions=["many"])]],
        list[Annotated[str, AfterValidator(lambda text: int(text)), Param(suggestions=["many"])]],
    ],
    ids=["the-type", "a-check-beside-it"],
)
def test_a_suggestion_inside_a_type_is_checked_too(inside):
    with pytest.raises(NodeDeclarationError) as refused:
        _takes(inside)
    assert refused.value.problems[0].type == "suggestions_invalid"


def test_suggestions_inside_a_type_dont_keep_two_types_apart():
    """An edge between them needs no check, as titles there don't matter to one."""
    suggesting, plain = list[Annotated[str, Param(suggestions=["a"])]], list[str]

    def wired(source: Any, target: Any) -> Any:
        @node("says", title="Says", description="For a test.")
        def says() -> source:
            return ["z"]

        takes = _takes(target)
        record = make_graph(says, takes, edges=[("says.result", "takes.x")])
        return Graph.compile(record, registry_of(says, takes)).run_sync().outputs

    assert wired(suggesting, plain) == wired(plain, suggesting) == {"result": "['z']"}


def test_suggestions_on_an_open_type_are_those_the_type_a_graph_gives_it_takes():
    """A suggestion that doesn't fit is left out, as one a saved question offers is after a deploy."""
    registry = NodeRegistry()

    @registry.node("count", title="Count", description="For a test.")
    def count() -> int:
        return 1

    @registry.node("same", title="Same", description="For a test.")
    def same[T](
        value: T,
        other: Annotated[T, Param(suggestions=["none", 0])],
        others: list[Annotated[T, Param(suggestions=["none", 0])]],
    ) -> str:
        return repr(other)

    graph = Graph.compile(make_graph(count, same, edges=[("count.result", "same.value")]), registry)
    assert _ids(same.describe().inputs["other"]) == ["none", 0]
    bound = graph.describe().nodes["same"].inputs
    assert _ids(bound["other"].port) == [0]
    assert bound["others"].port.json_schema["items"] == {"type": "integer", "examples": [0]}


def test_a_deploy_that_tightens_a_type_leaves_out_a_saved_suggestion_and_the_record_keeps_it():
    def graph(returns: Any) -> Graph[None]:
        @node("q", title="Q", description="For a test.", asks=True)
        def q() -> returns:
            raise Ask("Which?", suggestions=["pg", "duckdb"])

        return Graph.compile(make_graph(q), registry_of(q))

    saved = graph(str).run_sync().to_json()
    back = Run.from_json(saved, graph(Annotated[str, Param(max_length=3)]))

    assert back.to_json() == saved
    assert _ids(back.waiting[0].questions[0]) == ["pg"]
    answered = back.with_answers(back.waiting[0], "abc")
    assert _ids(answered.asked[0].questions[0]) == ["pg", "duckdb"]


def test_suggestions_change_no_fingerprint():
    """They change what a person is shown, not what a value is checked by."""

    def waiting_id(suggestions: list[str] | None) -> str:
        return _asking(Annotated[str, Param(suggestions=suggestions)]).waiting[0].id

    assert waiting_id(["pg"]) == waiting_id(None)
