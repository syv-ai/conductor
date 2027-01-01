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
    host_type,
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


class Person(BaseModel):
    name: str
    firm: "Firm | None" = None


class Firm(BaseModel):
    name: str
    boss: Person


type Members = list[Person]


class Club(TypedDict):
    name: str
    first: "Annotated[Solo | Duo, Field(discriminator='size')]"
    members: Members


class Solo(BaseModel):
    size: Literal[1]
    club: Club


class Duo(BaseModel):
    size: Literal[2]


@pytest.mark.parametrize(
    ("hint", "leading_back", "others"),
    [
        (Comment, ["about"], ["text"]),
        (Person, ["firm"], ["name"]),
        (Firm, ["boss"], ["name"]),
        (Club, ["first"], ["name", "members"]),
    ],
    ids=["itself", "through-another", "from-the-other", "a-member-of-a-union"],
)
def test_a_field_that_leads_back_to_its_type_says_so_in_its_schema_alone(
    hint, leading_back, others
):
    """So a description of a type that holds itself ends, whatever it holds itself through."""
    fields = _by_name(_input(hint).fields)
    assert sorted(fields) == sorted([*leading_back, *others])
    for name in leading_back:
        assert (fields[name].fields, fields[name].one_of) == (None, None)
        assert fields[name].json_schema["$defs"]


type Filter = Annotated[
    Equals | Less | Not | And | Or | Xor | Nand | Nor, Field(discriminator="op")
]


class Equals(BaseModel):
    op: Literal["eq"]
    value: str


class Less(BaseModel):
    op: Literal["lt"]
    value: int


class Not(BaseModel):
    op: Literal["not"]
    of: Filter


class And(BaseModel):
    op: Literal["and"]
    left: Filter
    right: Filter


class Or(And):
    op: Literal["or"]


class Xor(And):
    op: Literal["xor"]


class Nand(And):
    op: Literal["nand"]


class Nor(And):
    op: Literal["nor"]


def test_a_union_whose_members_hold_it_is_described_once():
    """A filter is a common type. Written out at each place it is in, this one comes to 140 MB."""
    described = _input(Filter)
    members = _by_name(described.one_of)
    assert list(_by_name(members["Equals"].fields)) == ["op", "value"]
    left = _by_name(members["And"].fields)["left"]
    assert (left.type, left.one_of) == ("Filter", None)
    assert len(described.model_dump_json()) < 200_000


type Reply = Decision


@pytest.mark.parametrize("hint", [Reply, Reply | None])
def test_an_alias_is_read_as_what_it_stands_for(hint):
    assert [one.name for one in _input(hint).one_of or ()] == ["Approve", "Reject"]


class Unless(BaseModel):
    op: Literal["unless"]
    of: "Rule"


class Within(BaseModel):
    op: Literal["within"]
    days: int


type Rule = Annotated[Unless | Within, Field(discriminator="op")]


type Yes = Annotated[Approve, Field(title="Let it through")]


def test_a_member_written_as_an_alias_is_named_as_the_mapping_names_it():
    described = _input(Annotated[Yes | Reject, Field(discriminator="decision")])
    leads_to = described.json_schema["discriminator"]["mapping"].values()
    assert [f"#/$defs/{one.name}" for one in described.one_of or ()] == list(leads_to)
    assert [one.name for one in described.one_of or ()] == ["Yes", "Reject"]


def test_describing_a_type_changes_nothing_for_a_node_declared_later():
    """A description only reads a host's classes. Completing one would change how pydantic builds the next type.

    No other test may use ``Rule``, since pydantic completes a class once.
    """
    assert _input(Rule).one_of
    for hint in (Rule | None, list[Rule], Series[Rule], dict[str, Rule]):
        written = _input(hint).json_schema["$defs"]
        assert written.keys() == {"Rule", "Unless", "Within"}
        assert written["Rule"]["discriminator"]["mapping"] == {
            "unless": "#/$defs/Unless",
            "within": "#/$defs/Within",
        }


@pytest.mark.parametrize(
    "hint",
    [Comment, Comment | None, list[Comment], Person, Person | None, Filter, Series[Filter]],
)
def test_every_definition_of_a_json_schema_is_a_type_of_the_hosts(hint):
    """Each says what a type is. One that only led to another would give a type two names."""
    definitions = _input(hint).json_schema["$defs"]
    assert "Fields" not in definitions
    assert all(definition.keys() != {"$ref"} for definition in definitions.values())


class Labels(BaseModel):
    words: Series[Literal["new", "old"]]
    lines: Series[Line] | None = None


def test_a_series_in_a_model_is_described_as_a_series_on_a_port():
    """Its schema is the whole list's. Its type, choices and fields are one item's."""
    words, lines = _by_name(_input(Labels).fields).values()
    on_a_port = _input(Series[Literal["new", "old"]])
    for described in (words, on_a_port):
        assert (described.is_series, described.type, described.json_schema) == (
            True,
            "str",
            {"type": "array", "items": {"type": "string", "enum": ["new", "old"]}},
        )
        assert [choice.id for choice in described.choices or ()] == ["new", "old"]
    assert (lines.is_series, lines.type) == (True, "Line")
    assert list(_by_name(lines.fields)) == ["text", "count"]


class Cat(BaseModel):
    """An animal that purrs."""

    kind: Literal["cat"] = "cat"
    lives: int = 9


class Dog(BaseModel):
    kind: Literal["dog"] = "dog"
    name: str


Pet = Annotated[Cat | Dog, Field(discriminator="kind")]


@pytest.mark.parametrize("hint", [Pet, Pet | None])
def test_the_field_that_tells_a_union_apart_is_required_though_it_has_a_default(hint):
    """An answer without it is refused, since nothing says which member it is. Alone, the model fills it in."""

    @node("pick", title="Pick", description="For a test.", asks=True)
    def pick() -> hint:
        raise Ask("Which?")

    run = Graph.compile(make_graph(pick), registry_of(pick)).run_sync()
    (question,) = run.waiting[0].questions
    cat = _by_name(question.one_of)["Cat"]
    kind, lives = _by_name(cat.fields).values()
    assert (kind.required, kind.default) == (True, "cat")
    assert (lives.required, lives.default) == (False, 9)
    assert cat.json_schema["required"] == ["kind"]
    with pytest.raises(InvalidCallError):
        run.with_answers("pick", {"lives": 9})
    assert run.with_answers("pick", {"kind": "cat"}).resume_sync().outputs == {"result": Cat()}

    alone, _ = _by_name(_input(Cat).fields).values()
    assert (alone.required, alone.default) == (False, "cat")


def test_a_json_schema_requires_the_field_that_tells_its_union_apart():
    """It is said of the union, so a model's own definition is the same in it and on its own."""

    class Visit(BaseModel):
        pet: Pet
        cat: Cat

    schema = _input(Visit).json_schema
    assert schema["properties"]["pet"]["required"] == ["kind"]
    assert "required" not in schema["$defs"]["Cat"]


class Keep(TypedDict):
    """Nothing changes."""

    move: Literal["keep"]


class SellAll(TypedDict):
    move: Literal["sell"]


@host_type("swap-one", title="Swap it")
class Swap(BaseModel):
    move: Literal["swap"]


def _another_keep() -> Any:
    class Keep(TypedDict):
        move: Literal["hold"]

    return Keep


def test_each_member_has_a_name_of_its_own_and_its_types_title():
    """Two ``TypedDict``s of the same fields have one type id, so the name is the one the JSON schema knows it by."""
    described = _input(
        Annotated[Keep | SellAll | Swap | _another_keep(), Field(discriminator="move")]
    )
    members = described.one_of or ()
    assert [(one.title, one.type) for one in members] == [
        ("Keep", "{move: str}"),
        ("Sell all", "{move: str}"),
        ("Swap it", "swap-one"),
        ("Keep", "{move: str}"),
    ]
    assert [one.name for one in members][1:3] == ["SellAll", "Swap"]
    by_tag = described.json_schema["discriminator"]["mapping"]
    assert [f"#/$defs/{one.name}" for one in members] == [
        by_tag[tag] for tag in ("keep", "sell", "swap", "hold")
    ]
    assert len({one.name for one in members}) == 4


def test_a_member_is_described_by_its_json_schema():
    """As a field is: a class's docstring is the description pydantic gives it there."""
    members = _by_name(_input(Pet).one_of)
    assert members["Cat"].description == "An animal that purrs."
    assert members["Dog"].description is None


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
