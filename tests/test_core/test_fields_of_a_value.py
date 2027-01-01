"""Tests for ``fields`` and ``one_of``: what a description says a value is made of.

A question or an input whose type is a model has a description of each of its fields, and one whose type is a union of
models a description of each member. Each is a ``PortDescription``, so an editor draws a form, and a follow-up, with the
code that draws one question.
"""

import dataclasses
from typing import Annotated, Any, Literal, NotRequired, TypedDict

import pytest
from conductor import (
    Ask,
    Choice,
    Graph,
    InvalidCallError,
    Param,
    PortDescription,
    Series,
    Table,
    make_graph,
    node,
)
from conductor.widgets import Textarea
from pydantic import (
    MISSING,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    RootModel,
    computed_field,
    model_validator,
)

from tests.test_core.nodes import registry_of


class Approve(BaseModel):
    decision: Literal["approve"]


class Reject(BaseModel):
    decision: Literal["reject"]
    reason: Annotated[str, Param(title="Why?", widget=Textarea(), suggestions=["Too dear"])]
    who: Annotated[str, Param(choices=[Choice("ida", "Ida B.")])] = "ida"


Decision = Annotated[Approve | Reject, Field(discriminator="decision")]


class Line(BaseModel):
    text: str
    count: int = Field(1, ge=1, title="Count", description="How many there are.")


def _input(hint: Any) -> PortDescription:
    """The description of an input of type ``hint``, which reads back from its JSON the same."""

    @node("takes", title="Takes", description="For a test.")
    def takes(x: hint) -> str:
        return repr(x)

    described = takes.describe().inputs["x"]
    assert PortDescription.model_validate_json(described.model_dump_json()) == described
    return described


def _output(hint: Any) -> PortDescription:
    @node("gives", title="Gives", description="For a test.")
    def gives() -> hint:
        raise NotImplementedError

    return gives.describe().outputs["result"]


def _by_name(fields: list[PortDescription] | None) -> dict[str, PortDescription]:
    assert fields is not None
    return {field.name: field for field in fields}


def test_a_follow_up_is_a_union_of_models_each_member_with_its_fields():
    @node("review", title="Review", description="For a test.", asks=True)
    def review() -> Decision:
        raise Ask("Approve?")

    run = Graph.compile(make_graph(review), registry_of(review)).run_sync()
    (question,) = run.waiting[0].questions
    assert question.fields is None
    assert [(one.name, one.title, one.type) for one in question.one_of or ()] == [
        ("Approve", "Approve", "Approve"),
        ("Reject", "Reject", "Reject"),
    ]

    approve, reject = (_by_name(one.fields) for one in question.one_of or ())
    assert [choice.id for choice in approve["decision"].choices or ()] == ["approve"]
    assert list(reject) == ["decision", "reason", "who"]
    reason, who = reject["reason"], reject["who"]
    assert (reason.title, reason.required, reason.widget) == (
        "Why?",
        True,
        {"type": "textarea", "rows": 4},
    )
    assert [each.id for each in reason.suggestions or ()] == ["Too dear"]
    assert (who.choices, who.default, who.required) == ((Choice("ida", "Ida B."),), "ida", False)

    answer = {"decision": "reject", "reason": "Too dear"}
    assert run.with_answers("review", answer).resume_sync().outputs == {
        "result": Reject(decision="reject", reason="Too dear")
    }
    with pytest.raises(InvalidCallError):
        run.with_answers("review", {"decision": "reject"})


@dataclasses.dataclass
class DataclassOfLine:
    text: str
    count: Annotated[int, Param(title="Count", description="How many there are.", ge=1)] = 1


class TypedDictOfLine(TypedDict):
    text: str
    count: NotRequired[
        Annotated[int, Param(title="Count", description="How many there are.", ge=1)]
    ]


@pytest.mark.parametrize(
    "hint", [Line, DataclassOfLine, TypedDictOfLine, Line | None, Series[Line]]
)
def test_a_field_is_described_as_an_input_is(hint):
    """A model, a dataclass and a ``TypedDict`` alike. For a ``Series``, the fields are one item's."""
    described = _input(hint)
    assert described.one_of is None
    text, count = _by_name(described.fields).values()

    assert (text.type, text.title, text.required, text.json_schema) == (
        "str",
        None,
        True,
        {"type": "string"},
    )
    assert (count.type, count.title, count.description, count.required, count.json_schema) == (
        "int",
        "Count",
        "How many there are.",
        False,
        {"type": "integer", "minimum": 1},
    )
    # a TypedDict has no defaults, so a key that may be left out has none
    assert count.default == (MISSING if hint is TypedDictOfLine else 1)


def test_a_field_says_what_its_model_makes_of_it():
    """Its schema, default and whether it is required are the model's, not what its type says alone."""

    class Short(BaseModel):
        model_config = ConfigDict(str_max_length=5)

        name: str
        maybe: int | None
        length: int = Field(default_factory=lambda data: len(data["name"]))

    name, maybe, length = _by_name(_input(Short).fields).values()
    assert name.json_schema == {"type": "string", "maxLength": 5}
    assert (maybe.required, maybe.default) == (True, MISSING)
    assert (length.required, length.default) == (False, MISSING)


def test_a_model_inside_a_model_has_its_own_fields():
    class Order(BaseModel):
        first: Line
        decision: Decision

    first, decision = _by_name(_input(Order).fields).values()
    assert list(_by_name(first.fields)) == ["text", "count"]
    assert [one.name for one in decision.one_of or ()] == ["Approve", "Reject"]
    assert "$defs" not in _by_name(first.fields)["text"].json_schema


class Comment(BaseModel):
    text: str
    about: "Comment | None" = None


def test_a_type_inside_itself_is_described_without_its_fields_there():
    text, about = _by_name(_input(Comment).fields).values()
    assert (text.type, about.type) == ("str", "Comment")
    assert about.fields is None
    assert about.json_schema["$defs"]


type Reply = Decision


@pytest.mark.parametrize("hint", [Reply, Reply | None])
def test_an_alias_is_read_as_what_it_stands_for(hint):
    assert [one.name for one in _input(hint).one_of or ()] == ["Approve", "Reject"]


class Later(BaseModel):
    decision: Literal["later", "never"]


def test_a_union_inside_a_union_lists_every_member_once():
    nested = Annotated[Later | Decision, Field(discriminator="decision")]
    described = _input(nested).one_of or ()
    assert [(one.name, list(_by_name(one.fields))) for one in described] == [
        ("Later", ["decision"]),
        ("Approve", ["decision"]),
        ("Reject", ["decision", "reason", "who"]),
    ]


class Whole(RootModel[int]):
    pass


class Priced(BaseModel):
    net: int

    @computed_field
    @property
    def gross(self) -> int:
        return self.net * 2


class Stamped(BaseModel):
    """Takes other keys than its fields, and says so in its schema."""

    model_config = ConfigDict(
        json_schema_extra=lambda schema: schema.update(properties={"text": {"type": "string"}})
    )
    stamp: str

    @model_validator(mode="before")
    @classmethod
    def read(cls, given: Any) -> Any:
        return {"stamp": given["text"]} if isinstance(given, dict) and "text" in given else given


class Parcel(BaseModel):
    """Has a field no input could be: conductor refuses ``ge`` on a ``str``, and pydantic takes it."""

    name: str
    height: Annotated[str, Field(ge="a")]


class Row(TypedDict):
    a: str


type Tree = dict[str, Tree] | int


@pytest.mark.parametrize(
    "hint",
    [
        str,
        dict[str, int],
        list[Line],
        Table[Row],
        Line | str,
        Whole,
        Stamped,
        Parcel,
        Tree,
        JsonValue,
        Annotated[Line, Param(choices=[Line(text="a"), Line(text="b")])],
    ],
)
def test_a_type_that_isnt_an_object_of_its_fields_has_none(hint):
    """Then ``json_schema`` alone says what a value is. A value with choices is picked whole."""
    described = _input(hint)
    assert (described.fields, described.one_of) == (None, None)


def test_fields_go_by_what_is_given_or_written_as_the_schema_does():
    """An output's schema has what a model works out too, which isn't a field."""
    assert list(_by_name(_input(Priced).fields)) == ["net"]
    assert _output(Priced).fields is None
    assert list(_by_name(_output(Line).fields)) == ["text", "count"]


def test_an_ask_that_offers_whole_values_shows_no_fields():
    @node("pick", title="Pick", description="For a test.", asks=True)
    def pick(offer: bool) -> Line:
        raise Ask("Which?", choices=[Line(text="a")] if offer else None)

    graph = Graph.compile(make_graph(pick), registry_of(pick))
    (offered,) = graph.run_sync({"offer": True}).waiting[0].questions
    (open_,) = graph.run_sync({"offer": False}).waiting[0].questions
    assert (offered.fields, list(_by_name(open_.fields))) == (None, ["text", "count"])
