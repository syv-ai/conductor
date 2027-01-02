"""Tests that the values a run passes around are checked against their types.

Two kinds of value are checked. The first is what a node returns, which must match its declared return type. The
second is a value on an edge, when the source's type is too loose to say whether the target's input takes it.

A value that doesn't fit fails a node for that item. A bad return fails the node that returned it, with
``invalid_output``. A bad value on an edge fails the node it goes into, with ``invalid_edge_value``. Neither message
quotes the value, since it may be private.

A value that is already of its declared class is kept as it is. Anything else is read strictly by its type. So a
model may be returned as a dict, but ``"12"`` is never an ``int``, and ``12.0`` never goes in an ``int`` column.
"""

import asyncio
import datetime
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from threading import Event
from typing import Annotated, Any, Literal, NamedTuple, TypeAliasType, TypedDict, TypeVar

import polars as pl
import pytest
from conductor import (
    JSON_CONFIG,
    SKIPPED,
    Ask,
    Graph,
    GraphOutputRecord,
    GraphRecord,
    InvalidCallError,
    NodeRecord,
    NodeRegistry,
    Param,
    Policy,
    Problem,
    Run,
    RunError,
    Series,
    Source,
    Table,
    host_type,
    make_graph,
    node,
)
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    JsonValue,
    OnErrorOmit,
    PlainSerializer,
    PlainValidator,
    RootModel,
    Tag,
    ValidationError,
    WrapValidator,
    computed_field,
    field_validator,
    model_validator,
)
from pydantic.dataclasses import dataclass as pydantic_dataclass
from pydantic.experimental.pipeline import validate_as
from pydantic_core import PydanticCustomError, core_schema

from tests.test_core.nodes import input_entry, registry_of

SECRET = "cpr-1234567890"


def _returning(returned: Any, return_type: Any) -> Any:
    """Runs a graph of one node, ``g``, that returns ``returned`` and is declared ``-> return_type``."""

    def give() -> return_type:  # type: ignore[valid-type]
        return returned

    definition = node("give", title="Give", description="For a test.")(give)
    outputs = {
        port.name: GraphOutputRecord(node="g", output=port.name)
        for port in definition.describe().outputs.values()
    }
    return Graph.compile(
        GraphRecord(nodes={"g": NodeRecord(node="give")}, outputs=outputs), registry_of(definition)
    ).run_sync()


def _feeding(returned: Any, return_type: Any, sink: Any) -> Any:
    """Runs node ``a``, which returns ``returned``, wired into the one input of ``sink`` as node ``b``."""

    def give() -> return_type:  # type: ignore[valid-type]
        return returned

    definition = node("give", title="Give", description="For a test.")(give)
    (name,) = (port.name for port in sink.describe().inputs.values())
    return Graph.compile(
        GraphRecord(
            nodes={
                "a": NodeRecord(node="give"),
                "b": NodeRecord(
                    node=sink.id, inputs={name: input_entry({"sources": [Source("a", "result")]})}
                ),
            },
            outputs={
                port.name: GraphOutputRecord(node="b", output=port.name)
                for port in sink.describe().outputs.values()
            },
        ),
        registry_of(definition, sink),
    ).run_sync()


# -- what a node returns ----------------------------------------------------------


@pytest.mark.parametrize(
    ("returned", "return_type"),
    [(42, str), ("abc", Series[str]), (None, str), (float("nan"), int), ("x", None)],
    ids=[
        "an-int-for-a-str",
        "a-str-for-a-series",
        "none-without-the-hint",
        "nan-for-an-int",
        "a-value-from-no-outputs",
    ],
)
def test_a_return_that_is_not_the_declared_type_fails_the_node_that_returned_it(
    returned, return_type
):
    """A wrong return fails at ``g`` itself, never further on.

    So ``-> str`` returning ``42`` fails at ``g``, and ``"abc"`` for a ``Series`` is refused, not read as three items.
    """
    run = _returning(returned, return_type)

    assert (run.status, run.cause.type, run.cause.loc) == ("failed", "invalid_output", ("g",))
    assert run.results["g"] == ({"result": None} if return_type is not None else {})


def test_returning_none_needs_the_hint():
    assert _returning(None, str | None).status == "complete"


@pytest.mark.parametrize(
    ("returned", "return_type"),
    [([1], list[int] | None), ("a", Literal["a", "b"] | None)],
    ids=["a-list", "a-literal"],
)
def test_an_optional_output_of_a_type_that_is_not_a_class_is_read_by_its_type(
    returned, return_type
):
    """``-> list[int] | None`` returning ``[1]`` is read just as ``-> list[int]`` reads it.

    It isn't compared against the class ``NoneType`` and refused.
    """
    run = _returning(returned, return_type)

    assert run.status == "complete"
    assert run.results["g"]["result"] == returned


def test_a_value_read_as_its_type_is_kept_as_the_type():
    """A value is converted to the type its node declares.

    A model returned as a dict becomes the model. An int returned for a ``float`` becomes a float. A ``str`` returned
    for ``class Text(str)`` becomes a ``Text``.
    """

    @host_type("Point", title="Point")
    class Point(BaseModel, frozen=True):
        x: int

    @host_type("Text", title="Text")
    class Text(str):
        pass

    assert _returning({"x": 1}, Point).results["g"]["result"] == Point(x=1)
    assert type(_returning(3, float).results["g"]["result"]) is float
    assert type(_returning("a", Text).results["g"]["result"]) is Text


class Shape(dict):  # type: ignore[type-arg]
    pass


@host_type("Square", title="Square")
class Square(Shape):
    """A type whose own check takes any mapping with a ``side`` and gives it back as it is, so its values are never
    of the class ``Square``, as pydantic's ``EmailStr`` gives a ``str``."""

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> Any:
        def with_a_side(value: Any) -> Any:
            if not isinstance(value, dict) or "side" not in value:
                raise PydanticCustomError("no_side", "a square has a side")
            return value

        return core_schema.no_info_plain_validator_function(with_a_side)


def test_an_answer_is_what_its_types_own_check_gives_whatever_its_class():
    @node("square", title="Square", description="For a test.", asks=True)
    def square() -> Square:
        raise Ask("Which square?")

    waiting = Graph.compile(
        make_graph(("g", square)),
        registry_of(square),
    ).run_sync()
    answered = waiting.answer(waiting.waiting[0].id, {"side": 2}).resume_sync()

    assert (answered.status, answered.outputs) == ("complete", {"result": {"side": 2}})
    with pytest.raises(InvalidCallError) as refused:
        waiting.answer(waiting.waiting[0].id, {"corner": 2})
    assert [(p.type, p.ctx["reason"]) for p in refused.value.problems] == [
        ("invalid_answer", "The value did not pass its type's own check")
    ]


def test_an_asks_choice_is_what_its_types_own_check_gives_as_an_answer_is():
    @node("square", title="Square", description="For a test.", asks=True)
    def square() -> Square:
        raise Ask("Which square?", choices=[{"side": 2}])

    run = Graph.compile(
        make_graph(("g", square)),
        registry_of(square),
    ).run_sync()

    assert run.status == "waiting"
    assert [choice.id for choice in run.waiting[0].questions[0].choices] == [{"side": 2}]


def test_a_value_its_types_own_check_gives_as_another_class_is_returned_saved_and_read_back():
    run = _returning(Shape(side=2), Square)

    assert (run.status, run.outputs) == ("complete", {"result": {"side": 2}})
    assert Run.from_json(run.to_json(), run.graph).outputs == {"result": {"side": 2}}


@host_type("Shout", title="Shout")
class Shout(str):
    """A host's ``str`` subclass whose own check takes only capitals, while its constructor checks nothing."""

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> Any:
        def capitals(value: str) -> str:
            if not value.isupper():
                raise PydanticCustomError("not_shouted", "a shout is in capitals")
            return cls(value)

        return core_schema.no_info_after_validator_function(capitals, core_schema.str_schema())


def test_a_hosts_class_built_by_hand_is_still_checked_by_its_own_check():
    """A value of exactly a host's class is checked like any other, since its constructor may check nothing: a run
    that kept ``Shout("hi")`` as it is could not be read back."""
    refused = _returning(Shout("hi"), Shout)
    taken = _returning(Shout("HI"), Shout)

    assert (refused.status, refused.cause.type, refused.cause.ctx["errors"][0]["type"]) == (
        "failed",
        "invalid_output",
        "not_shouted",
    )
    assert type(taken.outputs["result"]) is Shout
    assert Run.from_json(taken.to_json(), taken.graph).outputs == {"result": "HI"}


@host_type("Hue", title="Hue")
class Hue:
    """A host's class whose own schema reads only text, so it refuses a ``Hue`` itself."""

    def __init__(self, name: str) -> None:
        self.name = name

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> Any:
        return core_schema.no_info_after_validator_function(cls, core_schema.str_schema())


def test_a_class_whose_own_schema_refuses_its_own_value_cant_be_returned_and_the_reason_says_so():
    """What a node returns is checked by its type's own schema, so a schema must take a value of its own class, as
    pydantic asks; the reason names that fault, since pydantic's own message speaks only of text."""
    run = _returning(Hue("red"), Hue)

    assert (run.status, run.cause.type, run.cause.ctx["errors"][0]["type"]) == (
        "failed",
        "invalid_output",
        "string_type",
    )
    assert run.cause.ctx["reason"] == (
        "the type's own check refuses a Hue, a value of its own class (Input should be a valid string)"
    )


@host_type("Tint", title="Tint")
class Tint:
    """A host's class whose own check refuses every value and writes the value into its message."""

    def __repr__(self) -> str:
        return f"Tint({SECRET})"

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> Any:
        def unread(value: Any) -> Any:
            raise ValueError(f"cannot read {value!r}")

        return core_schema.no_info_plain_validator_function(unread)


def test_the_reason_for_a_refused_value_of_its_own_class_quotes_nothing_of_the_value():
    """The reason quotes the error's message without the value, as every refusal does, since a host's check may write
    the value into its own message."""
    run = _returning(Tint(), Tint)

    assert run.cause.ctx["reason"] == (
        "the type's own check refuses a Tint, a value of its own class (The value did not pass its type's own check)"
    )
    assert SECRET not in run.cause.msg


@dataclass(frozen=True)
class Pair:
    name: str
    count: int


def test_a_node_returning_something_other_than_its_dataclass_fails_naming_the_class():
    run = _returning(("a", 1), Pair)

    assert (run.cause.type, run.cause.loc) == ("invalid_output", ("g",))
    assert "Pair" in run.cause.ctx["reason"] and "tuple" in run.cause.ctx["reason"]


@dataclass(frozen=True)
class OnlyResult:
    result: str


def test_a_dataclass_whose_one_field_is_named_result_is_spread_like_any_dataclass_of_outputs():
    assert _returning(OnlyResult("hi"), OnlyResult).results["g"] == {"result": "hi"}

    run = _returning("hi", OnlyResult)

    assert (run.cause.type, run.cause.loc) == (
        "invalid_output",
        ("g",),
    ) and "OnlyResult" in run.cause.ctx["reason"]


@dataclass(frozen=True)
class NoFields:
    pass


def test_a_dataclass_with_no_fields_is_returned_as_itself_and_none_is_refused():
    """A dataclass with no fields declares no outputs, like ``-> None``.

    But the node must still return the dataclass, never ``None``.
    """
    assert _returning(NoFields(), NoFields).results["g"] == {}

    run = _returning(None, NoFields)

    assert (run.cause.type, run.cause.loc) == (
        "invalid_output",
        ("g",),
    ) and "NoFields" in run.cause.ctx["reason"]


def test_a_hook_that_gives_the_one_output_result_is_returned_as_a_mapping():
    @node(
        "named-result",
        title="Named result",
        description="For a test.",
        compute_outputs=lambda: {"result": str},
    )
    def named_result() -> Any:
        return {"result": "hi"}

    graph = Graph.compile(
        {
            "nodes": {"c": {"node": "named-result"}},
            "outputs": {"result": {"node": "c", "output": "result"}},
        },
        registry_of(named_result),
    )

    assert graph.run_sync().results["c"] == {"result": "hi"}


def test_a_call_whose_second_output_is_invalid_writes_none_of_its_outputs():
    run = _returning(Pair("ok", "many"), Pair)  # type: ignore[arg-type]

    assert (run.cause.type, run.cause.ctx["output"]) == ("invalid_output", "count")
    assert run.results["g"] == {"name": None, "count": None}
    assert "g" not in json.loads(run.to_json())["outcomes"]


def test_a_refused_output_is_named_ctx_output_as_every_problem_names_a_nodes_output():
    run = _returning(Pair("ok", "many"), Pair)  # type: ignore[arg-type]

    assert list(run.cause.ctx) == ["reason", "output", "errors"]
    assert json.loads(run.cause.model_dump_json())["ctx"]["output"] == "count"


def _computed(returned: Any) -> Any:
    @node(
        "computed",
        title="Computed",
        description="For a test.",
        compute_outputs=lambda: {"name": str, "age": int},
    )
    def computed() -> Any:
        return returned

    return Graph.compile(
        {
            "nodes": {"c": {"node": "computed"}},
            "outputs": {
                "name": {"node": "c", "output": "name"},
                "age": {"node": "c", "output": "age"},
            },
        },
        registry_of(computed),
    ).run_sync()


def test_a_node_with_computed_outputs_returns_exactly_them_as_a_mapping():
    assert _computed({"name": "Ida", "age": 3}).results["c"] == {"name": "Ida", "age": 3}
    for returned, named, error in (
        ({"name": "Ida"}, "age", {"type": "missing", "loc": ["age"], "msg": "Field required"}),
        (
            {"name": "Ida", "age": 3, "more": 1},
            None,
            {"type": "extra_forbidden", "loc": ["[key]"], "msg": "Extra inputs are not permitted"},
        ),
        (
            {"name": "Ida", "age": 3, 1: 1},
            None,
            {"type": "invalid_key", "loc": ["[key]"], "msg": "Keys should be strings"},
        ),
    ):
        run = _computed(returned)
        assert (run.cause.type, run.cause.ctx.get("output"), run.cause.ctx["errors"]) == (
            "invalid_output",
            named,
            [error],
        )
    assert _computed(["Ida", 3]).cause.type == "invalid_output"


def test_a_key_that_is_no_output_is_never_quoted_since_data_may_have_built_it():
    """A node may build its mapping's keys from data, such as a person's e-mail address. So a key that is no output is
    refused at ``"[key]"``, with no ``ctx.output``, and the message and reason don't quote it, as a key that isn't text
    is refused wherever conductor reads a mapping."""
    run = _computed({"ida@example.com": 1, "name": "Ida", "age": 3, "beta": 2})

    assert "ida@example.com" not in run.cause.model_dump_json()
    assert (run.cause.ctx.get("output"), run.cause.ctx["reason"], run.cause.ctx["errors"]) == (
        None,
        "a key of the mapping the node returned isn't one of its outputs",
        [{"type": "extra_forbidden", "loc": ["[key]"], "msg": "Extra inputs are not permitted"}],
    )


def test_a_mapping_may_leave_a_branch_out_as_an_answer_may():
    """A branch left out of a returned mapping is skipped, as when a person's answer to the node leaves it out."""

    @node(
        "routed_by_hook",
        title="Routed by hook",
        description="For a test.",
        compute_outputs=lambda: {"long": (str, SKIPPED), "short": (str, SKIPPED)},
    )
    def routed_by_hook() -> Any:
        return {"long": "a line"}

    run = Graph.compile(
        {
            "nodes": {"r": {"node": "routed_by_hook"}},
            "outputs": {
                "long": {"node": "r", "output": "long"},
                "short": {"node": "r", "output": "short"},
            },
        },
        registry_of(routed_by_hook),
    ).run_sync()

    assert (run.status, run.results["r"]) == ("complete", {"long": "a line", "short": None})


@dataclass(frozen=True)
class Routed:
    count: int = 0
    long: str = SKIPPED
    short: str = SKIPPED


def test_a_return_that_gives_no_branch_a_value_skips_every_branch():
    """A call gives a value to at most one branch, so it may give none.

    A return with only ``count`` skips ``long`` and ``short``. Returning ``SKIPPED`` skips ``count`` too.
    """
    assert _returning(Routed(count=2), Routed).results["g"] == {
        "count": 2,
        "long": None,
        "short": None,
    }
    assert _returning(SKIPPED, Routed).results["g"] == {"count": None, "long": None, "short": None}


def test_a_return_that_skips_an_output_that_is_not_a_branch_is_refused():
    """Only a branch, an output whose default is ``SKIPPED``, may be ``SKIPPED`` in a return.

    ``count`` defaults to 0, so it isn't a branch. The reason says only what is wrong; ``invalid_output``'s fix on
    the problems page says what to write instead.
    """
    run = _returning(Routed(count=SKIPPED, long="a"), Routed)

    assert (run.cause.type, run.cause.ctx["output"], run.cause.ctx["reason"]) == (
        "invalid_output",
        "count",
        "'count' is SKIPPED, but it isn't a branch: its default isn't SKIPPED",
    )


@host_type("skip-parcel", title="Parcel")
@dataclass(frozen=True)
class Parcel:
    weight: float
    fragile: bool


@host_type("skip-box", title="Box")
@dataclass(frozen=True)
class Box:
    value: Any


@dataclass(frozen=True)
class Inner:
    count: int = SKIPPED


@host_type("skip-outer", title="Outer")
@dataclass(frozen=True)
class Outer:
    inner: Inner


@pytest.mark.parametrize(
    ("returned", "return_type"),
    [
        (Parcel(1.0, SKIPPED), Parcel),
        (Box(SKIPPED), Box),
        (Outer(Inner()), Outer),
        ([1, [2, SKIPPED]], Series[Any]),
        ({"a": SKIPPED}, dict[str, Any]),
    ],
    ids=["a-field", "an-any-field", "a-nested-default", "inside-a-series-item", "a-dict-value"],
)
def test_skipped_inside_a_returned_value_is_refused_when_the_run_is_saved(returned, return_type):
    """``SKIPPED`` is an output's whole value or an item of a ``Series``. Inside a value it has no JSON form, but a
    return isn't searched for it, so the run completes and saving it, or its outputs, is ``run_unwritable``, whose
    message names that cause. A model's or dataclass's instance is taken without its fields checked again, so a
    field built as ``SKIPPED`` gets this far, and so does a default of a nested dataclass."""
    run = _returning(returned, return_type)
    assert run.status == "complete"

    for save, where in (
        (run.to_json, "g.result"),
        (run.outputs_to_json, "result"),
        (run.results_to_json, "g.result"),
    ):
        with pytest.raises(RunError) as refused:
            save()
        (problem,) = refused.value.problems
        assert (problem.type, problem.ctx["where"]) == ("run_unwritable", where)
        assert "SKIPPED inside a value" in problem.msg


@node("pass-on-one", title="Pass on one", description="For a test.")
def _pass_on_one(values: Any) -> Any:
    return values[1]


@node("pass-on-all", title="Pass on all", description="For a test.")
def _pass_on_all(values: Any) -> Series[Any]:
    return list(values)


@node("shown", title="Shown", description="For a test.")
def _shown(value: Any) -> str:
    return "shown"


@pytest.mark.parametrize(
    ("passer", "shown"),
    [(_pass_on_one, None), (_pass_on_all, ["shown", None])],
    ids=["whole", "as-a-series-item"],
)
def test_a_node_that_passes_on_skipped_from_inside_a_value_skips_what_it_feeds_until_the_run_is_saved(
    passer: Any, shown: Any
) -> None:
    """A node typed ``Any`` that passes on ``SKIPPED`` taken from inside a value, whole or as a ``Series`` item,
    skips what it feeds as a branch not taken. The run reads ``complete`` in memory, and only saving it is
    ``run_unwritable``, at the value that holds ``SKIPPED``."""
    give = _giving([1, SKIPPED], Any)
    run = Graph.compile(
        make_graph(give, passer, _shown, outputs={"shown": "shown.result"}),
        registry_of(give, passer, _shown),
    ).run_sync()

    assert (run.status, run.outputs["shown"]) == ("complete", shown)
    with pytest.raises(RunError) as refused:
        run.to_json()
    (problem,) = refused.value.problems
    assert (problem.type, problem.ctx["where"]) == ("run_unwritable", "give.result")


@pytest.mark.parametrize(
    ("returned", "return_type", "output", "error"),
    [
        (Routed(count=SKIPPED, long="a"), Routed, "count", "skipped_not_a_branch"),
        (Routed(long="a", short="b"), Routed, "short", "several_branches_given"),
        ({"count": 1}, Routed, None, "not_the_class"),
        ("a", None, None, "none_required"),
    ],
    ids=[
        "skipped-not-a-branch",
        "two-branches",
        "not-the-class",
        "none-required",
    ],
)
def test_a_return_of_the_wrong_shape_says_why_in_one_error_by_its_code(
    returned: Any, return_type: Any, output: str | None, error: str
) -> None:
    """A fault in the shape of a return is ``invalid_output`` with its one error in ``ctx.errors``, as every value
    refusal has, so a host reads the code there, such as ``several_branches_given`` as an answer gives it."""
    cause = _returning(returned, return_type).cause

    assert (cause.type, cause.ctx.get("output"), [e["type"] for e in cause.ctx["errors"]]) == (
        "invalid_output",
        output,
        [error],
    )
    assert (
        cause.ctx["errors"][0]["loc"] == [] and cause.ctx["errors"][0]["msg"] == cause.ctx["reason"]
    )


def test_skipped_as_a_branch_and_as_a_series_item_is_still_taken():
    """The walk looks below an output's whole value and a ``Series``'s items, so a branch and a skipped item stay as
    they were, and a table's cells aren't walked."""
    assert _returning(Routed(long="a"), Routed).results["g"] == {
        "count": 0,
        "long": "a",
        "short": None,
    }
    assert _returning([1, SKIPPED, 3], Series[int]).outputs == {"result": [1, None, 3]}
    assert _returning(pl.DataFrame({"a": [1, 2]}), Table).status == "complete"


def test_a_return_of_several_outputs_is_checked_for_its_shape_before_its_values():
    """When both branches have a value, that is the problem reported.

    ``count`` is wrong too, and it is declared first, but the shape of the return is checked before its values.
    """
    run = _returning(Routed(long="a", short="b", count="many"), Routed)  # type: ignore[arg-type]

    assert (run.cause.type, run.cause.ctx["output"]) == ("invalid_output", "short")
    assert run.cause.ctx["reason"] == (
        "'long' and 'short' both have a value, but they default to SKIPPED, so they are branches of one node"
    )
    assert _returning(Routed(long="a", count=2), Routed).results["g"] == {
        "count": 2,
        "long": "a",
        "short": None,
    }


@dataclass(frozen=True)
class Routed3:
    long: str = SKIPPED
    medium: str = SKIPPED
    short: str = SKIPPED


def test_a_return_giving_three_branches_a_value_names_all_three():
    run = _returning(Routed3(long="a", medium="b", short="c"), Routed3)

    assert run.cause.type == "invalid_output"
    assert run.cause.ctx["reason"].startswith(
        "'long', 'medium' and 'short' all have a value, but they default to SKIPPED"
    )
    assert (
        _returning(Routed3(long="a", medium="b"), Routed3)
        .cause.ctx["reason"]
        .startswith("'long' and 'medium' both have a value")
    )


class Entry(TypedDict):
    item: str
    amount: int


@dataclass(frozen=True)
class Squares:
    first: Square
    lines: Series[Entry]


def test_an_output_of_several_is_refused_as_its_own_type_says_naming_the_output():
    run = _returning(Squares(Shape(corner=2), [{"item": "a", "amount": 1}]), Squares)  # type: ignore[arg-type]

    assert (run.cause.ctx["output"], run.cause.ctx["errors"][0]["type"]) == ("first", "no_side")
    run = _returning(
        Squares(Square(side=2), pl.DataFrame({"item": ["a"], "amount": [1.5]})), Squares
    )  # type: ignore[arg-type]

    assert (run.cause.ctx["output"], run.cause.ctx["column"]) == ("lines", "amount")
    assert run.cause.ctx["reason"].startswith("column 'amount': ")


def test_a_series_with_a_skipped_item_is_checked_around_the_gap():
    run = _returning([1, SKIPPED, 2], Series[int])

    assert run.status == "complete" and run.results["g"]["result"] == [1, None, 2]
    assert _returning([1, SKIPPED, "2"], Series[int]).cause.type == "invalid_output"


class Line(TypedDict):
    item: str
    amount: int


@pytest.mark.parametrize("amount", [12.75, 12.0], ids=["a-fraction", "a-whole-float"])
def test_a_float_column_for_an_int_one_fails_the_node_rather_than_being_cut_off_even_when_whole(
    amount: float,
):
    """Outputs are read strictly. ``12.0`` is a float, so an ``int`` column refuses it, as ``12.75`` is never cut off.

    It's the same rule by which ``-> int`` refuses ``"12"``.
    """
    run = _returning(pl.DataFrame({"item": ["a"], "amount": [amount]}), Table[Line])

    assert (run.cause.type, run.cause.loc, run.cause.ctx["output"], run.cause.ctx["column"]) == (
        "invalid_output",
        ("g",),
        "result",
        "amount",
    )


def test_a_column_may_have_none_only_where_its_type_takes_none():
    """``None`` in an ``int`` column is refused when the table is returned, and the problem names the column.

    A column that may have ``None`` is declared ``int | None``.
    """

    class Loose(TypedDict):
        item: str
        amount: int | None

    with_a_none = pl.DataFrame({"item": ["a", "b"], "amount": [12, None]})
    refused = _returning(with_a_none, Table[Line]).cause
    assert (refused.type, refused.ctx["column"]) == ("invalid_output", "amount")
    kept = _returning(with_a_none, Table[Loose]).results["g"]["result"]
    assert kept.to_dicts() == [{"item": "a", "amount": 12}, {"item": "b", "amount": None}]


def test_a_column_of_yes_or_no_is_never_an_int_column_returned_on_an_edge_or_given():
    """A column of yes or no is refused where an ``int`` column is expected, though Python counts ``True`` as 1.

    A column is checked the same way as a single value. That holds for a returned table, a table on an edge and a
    table given as a graph input.
    """
    yes_no = pl.DataFrame({"item": ["a", "b"], "amount": [True, False]})
    assert (
        _returning(yes_no, Table[Line]).cause.type,
        _returning(yes_no, Table[Line]).cause.ctx["column"],
    ) == ("invalid_output", "amount")

    @node("total", title="Total", description="For a test.")
    def total(lines: Table[Line]) -> int:
        return int(lines["amount"].sum())

    on_edge = _feeding(yes_no, Table, total)
    assert (on_edge.cause.type, on_edge.cause.loc, on_edge.cause.ctx["column"]) == (
        "invalid_edge_value",
        ("b",),
        "amount",
    )
    with pytest.raises(InvalidCallError) as given:
        Graph.compile(
            {
                "inputs": {"lines": {}},
                "nodes": {"t": {"node": "total", "inputs": {"lines": {"graph_input": "lines"}}}},
            },
            registry_of(total),
        ).run_sync({"lines": yes_no})
    assert [p.type for p in given.value.problems] == ["invalid_input"]


class Graded(TypedDict):
    level: Literal[1, 2]
    score: float


@pytest.mark.parametrize("column", ["level", "score"])
def test_a_column_refuses_a_yes_or_no_wherever_a_field_of_its_type_does(column):
    """A column refuses ``True`` wherever a single value of its type would.

    That covers a ``Literal`` of numbers, and a number. Python counts ``True`` as 1, but a yes or no is not a number.
    The column and the single value follow the same rule.
    """

    @node("count_rows", title="Count rows", description="For a test.")
    def count_rows(rows: Table[Graded]) -> int:
        return rows.height

    given = pl.DataFrame({"level": [1], "score": [3]}).with_columns(pl.lit(True).alias(column))
    with pytest.raises(InvalidCallError) as refused:
        Graph.compile(
            make_graph(("c", count_rows)),
            registry_of(count_rows),
        ).run_sync({"rows": given})
    assert [(p.type, p.ctx.get("column")) for p in refused.value.problems] == [
        ("invalid_input", column)
    ]


@pytest.mark.parametrize(
    ("returned", "return_type"),
    [("no", bool), ("12", int), ("2026-01-02", datetime.date), (12.0, int)],
    ids=["a-word-for-a-bool", "text-for-an-int", "text-for-a-date", "a-float-for-an-int"],
)
def test_an_output_is_read_strictly_never_from_text_that_spells_it(returned, return_type):
    assert _returning(returned, return_type).cause.type == "invalid_output"


def test_a_node_may_return_a_table_as_records_and_anything_else_fails_it():
    assert _returning([{"item": "a", "amount": 1}], Table[Line]).results["g"][
        "result"
    ].to_dicts() == [{"item": "a", "amount": 1}]
    assert _returning("item,amount", Table[Line]).cause.type == "invalid_output"


# -- a value on an edge ---------------------------------------------------------------------


@host_type("PickyId", title="Picky id", accepts=[object])
class PickyId(str):
    """A type whose own check quotes the value it refuses, as ordinary Python code often does."""

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> Any:
        def check(value: Any) -> Any:
            if isinstance(value, PickyId):
                return value
            raise ValueError(f"not a valid id: {value}")

        return core_schema.no_info_plain_validator_function(check)


def test_a_value_on_an_edge_that_the_input_refuses_fails_the_target_node_quoting_nothing():
    @node("sink", title="Sink", description="For a test.")
    def sink(identifier: PickyId) -> str:
        return identifier

    run = _feeding(SECRET, str, sink)

    assert (run.status, run.cause.type, run.cause.loc, run.cause.ctx["input"]) == (
        "failed",
        "invalid_edge_value",
        ("b",),
        "identifier",
    )
    assert SECRET not in run.cause.model_dump_json() and run.cause.ctx["reason"]
    assert run.results["a"] == {"result": SECRET}


def test_a_value_on_an_edge_outside_its_bounds_fails_the_node_for_that_item():
    @node("numbers", title="Numbers", description="For a test.")
    def numbers() -> Series[int]:
        return [5, 1, 7]

    @node("at_least_five", title="At least five", description="For a test.")
    def at_least_five(n: Annotated[int, Param(ge=5)]) -> int:
        return n

    run = Graph.compile(
        make_graph(("a", numbers), ("b", at_least_five)),
        registry_of(numbers, at_least_five),
    ).run_sync()

    assert (run.cause.type, run.cause.loc) == ("invalid_edge_value", ("b", 1))
    assert [(e["type"], e["msg"]) for e in run.cause.ctx["errors"]] == [
        ("greater_than_equal", "Input should be greater than or equal to 5")
    ]


def test_an_int_arriving_on_a_float_input_arrives_a_float():
    @node("half", title="Half", description="For a test.")
    def half(x: float) -> str:
        return type(x).__name__

    assert _feeding(3, int, half).results["b"] == {"result": "float"}


class Contacts(TypedDict):
    name: str
    email: str


@node("needs_email", title="Needs email", description="For a test.")
def _needs_email(contacts: Table[Contacts]) -> int:
    return contacts.height


class _Amounts(TypedDict):
    result: int


@node("total", title="Total", description="For a test.")
def _total(rows: Table[_Amounts]) -> int:
    return int(rows["result"].sum())


@pytest.mark.parametrize(
    ("frame", "sink", "input_name", "column"),
    [
        (pl.DataFrame({"name": ["Ida"]}), _needs_email, "contacts", "email"),
        (pl.DataFrame({"result": ["1", "two"]}), _total, "rows", "result"),
    ],
    ids=["a-column-it-declares-missing", "a-column-of-a-type-it-wont-take"],
)
def test_a_table_input_given_an_untyped_table_its_columns_dont_fit_fails_the_target_naming_the_column(
    frame: pl.DataFrame, sink: Any, input_name: str, column: str
):
    run = _feeding(frame, Table, sink)

    assert (run.cause.type, run.cause.loc, run.cause.ctx["input"], run.cause.ctx["column"]) == (
        "invalid_edge_value",
        ("b",),
        input_name,
        column,
    )


def test_a_callers_records_are_read_cell_by_cell_as_they_came_not_as_polars_made_them():
    @node(
        "count_contacts", title="Count contacts", description="Counts the rows of a contacts table."
    )
    def count_contacts(contacts: Table[Contacts]) -> int:
        return contacts.height

    graph = Graph.compile(make_graph(count_contacts), registry_of(count_contacts))
    with pytest.raises(InvalidCallError) as refused:
        graph.run_sync(
            {"contacts": [{"name": "Ida", "email": "i@x"}, {"name": 5, "email": "b@x"}]}
        )  # Polars would turn the 5 into text.
    assert refused.value.problems[0].ctx["column"] == "name"


def test_a_table_whose_column_is_of_a_type_its_input_wont_take_is_a_type_mismatch_at_compile():
    """Compiling compares two tables by their columns, so a text column never fits an ``int`` column."""

    class Amounts(TypedDict):
        result: int

    class Texts(TypedDict):
        result: str

    @node("texts", title="Texts", description="For a test.")
    def texts() -> Table[Texts]:
        return pl.DataFrame({"result": ["1", "two"]})

    @node("total", title="Total", description="For a test.")
    def total(rows: Table[Amounts]) -> int:
        return int(rows["result"].sum())

    graph = Graph.compile(
        make_graph(("a", texts), ("b", total)),
        registry_of(texts, total),
    )

    [problem] = graph.problems
    assert (problem.type, problem.loc, problem.ctx["got"], problem.ctx["expected"]) == (
        "type_mismatch",
        ("nodes", "b", "inputs", "rows"),
        "Table[result: str]",
        "Table[result: int]",
    )


# -- a failure says why, and nothing of the value ------------------------------------------


class Cat(BaseModel):
    kind: Literal["cat"]


class Dog(BaseModel):
    kind: Literal["dog"]


@host_type("Pet", title="Pet")
class Pet(BaseModel, frozen=True):
    pet: Annotated[Cat | Dog, Discriminator("kind")]


@host_type("Asserting", title="Asserting")
class Asserting(BaseModel, frozen=True):
    code: str

    @field_validator("code")
    @classmethod
    def refuse(cls, value: str) -> str:
        assert value == "ok", f"bad code {value}"
        return value


@host_type("ByPerson", title="By person")
class ByPerson(BaseModel, frozen=True):
    counts: dict[str, int]


@host_type("Bounded", title="Bounded")
class Bounded(BaseModel, frozen=True):
    number: int = Field(ge=5)


@pytest.mark.parametrize(
    ("returned", "return_type"),
    [
        (SECRET, PickyId),
        ({"pet": {"kind": SECRET}}, Pet),
        ({"code": SECRET}, Asserting),
        ({"counts": {SECRET: "many"}}, ByPerson),
    ],
    ids=["own-validator", "a-tag-pydantic-quotes", "an-assert", "a-key-of-a-dict"],
)
def test_what_a_node_returned_is_not_in_the_failure_of_its_output(returned, return_type):
    run = _returning(returned, return_type)

    assert run.cause.type == "invalid_output"
    assert SECRET not in run.cause.model_dump_json() and SECRET not in run.to_json()


def test_the_failure_of_an_output_says_which_check_refused_and_the_limit_it_broke():
    cause = _returning({"number": 1}, Bounded).cause

    assert [(error["type"], error["msg"]) for error in cause.ctx["errors"]] == [
        ("greater_than_equal", "Input should be greater than or equal to 5")
    ]


def test_a_field_of_a_model_is_named_in_the_failure_of_an_output():
    cause = _returning({"counts": {SECRET: "many"}}, ByPerson).cause

    assert [tuple(error["loc"]) for error in cause.ctx["errors"]] == [("counts",)]


def test_a_key_of_a_dict_given_is_never_in_the_errors_and_a_declared_field_or_an_index_is():
    @node("tally", title="Tally", description="For a test.")
    def tally(scores: dict[str, int], people: list[ByPerson]) -> str:
        return "ok"

    graph = Graph.compile(
        make_graph(("t", tally)),
        registry_of(tally),
    )

    for given, loc in (
        ({"scores": {SECRET: "x"}, "people": []}, ()),
        ({"scores": {}, "people": [{"counts": {}}, {"counts": {SECRET: "x"}}]}, (1, "counts")),
    ):
        with pytest.raises(InvalidCallError) as refused:
            graph.run_sync(given)
        (problem,) = refused.value.problems
        assert SECRET not in problem.model_dump_json() and [
            tuple(e["loc"]) for e in problem.ctx["errors"]
        ] == [loc]


# -- where the check runs ----------------------------------------------------------------------


@host_type("_SlowOutput", title="Slow output")
class _SlowOutput(str):
    """An output type whose check of ``"x"`` waits until the stream has reported that the other node finished."""

    check_began = Event()
    other_reported = Event()

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> Any:
        def check(value: Any) -> Any:
            if value == "x":  # compiling has the type check a None too
                cls.check_began.set()
                assert cls.other_reported.wait(timeout=10)
            return cls(value)

        return core_schema.no_info_plain_validator_function(check)


def test_a_slow_output_check_runs_on_its_nodes_thread_and_delays_no_other_call():
    """A slow check on one node's output doesn't hold up another node.

    The other node finishes only after the check has started. The check passes only once the stream has reported the
    other node done.
    """

    @node("slow", title="Slow", description="For a test.", policy=Policy(concurrency=2))
    def slow() -> _SlowOutput:
        return "x"  # type: ignore[return-value]  # a plain str, so its check runs

    @node("other", title="Other", description="For a test.", policy=Policy(concurrency=2))
    def other() -> int:
        assert _SlowOutput.check_began.wait(timeout=10)
        return 1

    graph = Graph.compile(
        make_graph(
            ("s", slow),
            ("o", other),
            edges=[],
            outputs={"o_result": "o.result", "s_result": "s.result"},
        ),
        registry_of(slow, other),
    )

    async def go() -> str:
        async for event in Run(graph).stream():
            if event.type == "node_complete" and event.loc[0] == "o":
                _SlowOutput.other_reported.set()
            if event.type == "run_end":
                return event.status
        raise AssertionError("no run_end")

    assert asyncio.run(go()) == "complete"


@pytest.mark.parametrize("returned", [math.inf, -math.inf, math.nan], ids=repr)
def test_a_value_already_of_its_type_is_kept_as_returned(returned: float):
    """A value that is already its type is kept as it is, so a ``float`` that is not finite stays as it was."""
    assert repr(_returning(returned, float).results["g"]["result"]) == repr(returned)


@pytest.mark.parametrize("return_type", [Any, int | Any, Any | None])
@pytest.mark.parametrize("returned", [1.5, "s", {"k": [1]}, None, 3])
def test_a_node_typed_any_returns_anything_and_a_node_taking_any_receives_it(
    return_type: Any, returned: Any
) -> None:
    @node("take_any", title="Take any", description="For a test.")
    def take_any(value: Any) -> Any:
        return value

    run = _feeding(returned, return_type, take_any)
    assert run.status == "complete"
    assert run.results["b"]["result"] == returned


@pytest.mark.parametrize("return_type", [int, float, Literal[1, 2]], ids=repr)
def test_a_yes_or_no_returned_for_a_literal_of_numbers_is_refused_as_for_a_number(return_type: Any):
    run = _returning(True, return_type)
    assert (run.status, run.cause.type) == ("failed", "invalid_output")


@node("anything-in", title="Anything in", description="For a test.")
def _anything_in(x: Any) -> Any:
    return x


@node("all-of", title="All of", description="For a test.")
def _all_of(values: Series[Any]) -> int:
    return len(values)


def _giving(returned: Any, return_type: Any) -> Any:
    """Returns a node ``give`` that returns ``returned`` and is declared ``-> return_type``."""

    def give() -> return_type:  # type: ignore[valid-type]
        return returned

    return node("give", title="Give", description="For a test.")(give)


def _fails_with(graph: Any) -> tuple[Any, ...]:
    """Runs ``graph`` and returns how it ended: its status, and its cause's code, place, input and field."""
    run = graph.run_sync()
    cause = run.cause
    return run.status, cause.type, cause.loc, cause.ctx["input"], cause.ctx["field"]


@pytest.mark.parametrize(
    ("declared", "returned", "reader", "input_name", "loc"),
    [
        (dict, {"other": "a"}, _anything_in, "x", ("anything-in",)),
        (Any, 5, _anything_in, "x", ("anything-in",)),
        (Any, {"other": "a"}, _anything_in, "x", ("anything-in",)),
        (Series[dict], [{"name": "a"}, {"other": "b"}], _anything_in, "x", ("anything-in", 1)),
        (Series[dict], [{"name": "a"}, {"other": "b"}], _all_of, "values", ("all-of",)),
        (Series[Any], pl.DataFrame({"other": ["a", "b"]}), _anything_in, "x", ("anything-in", 0)),
        (Series[Any], pl.DataFrame({"other": ["a", "b"]}), _all_of, "values", ("all-of",)),
    ],
    ids=[
        "a-dict",
        "a-number",
        "a-dict-typed-any",
        "an-item",
        "the-items-collected",
        "an-untyped-column-per-item",
        "an-untyped-column-collected",
    ],
)
def test_a_field_named_on_an_edge_that_the_value_at_run_time_lacks_fails_the_reader_naming_the_field(
    declared: Any, returned: Any, reader: Any, input_name: str, loc: tuple[Any, ...]
):
    """An edge may read a field of a record whose type declares no fields. The field is only checked at run time.

    When the field is missing, the node the edge goes into fails with ``invalid_edge_value_no_such_field``: at the
    item that lacks it, or, for a node that collects the items, the call as a whole.
    """
    give = _giving(returned, declared)
    graph = Graph.compile(
        make_graph(give, reader, edges=[("give.result.name", f"{reader.id}.{input_name}")]),
        registry_of(give, reader),
    )
    assert graph.is_runnable
    assert _fails_with(graph) == (
        "failed",
        "invalid_edge_value_no_such_field",
        loc,
        input_name,
        "name",
    )
    assert graph.run_sync().cause.ctx.keys() == {"input", "field"}
    assert (
        SECRET not in graph.run_sync().cause.msg and "no field 'name'" in graph.run_sync().cause.msg
    )


@pytest.mark.parametrize(
    ("returned", "declared", "edge", "into", "loc"),
    [
        (Box(SKIPPED), Box, "give.result.value", "anything-in.x", ("anything-in",)),
        ({"name": SKIPPED}, dict[str, Any], "give.result.name", "anything-in.x", ("anything-in",)),
        (
            [{"name": "a"}, {"name": SKIPPED}],
            Series[dict],
            "give.result.name",
            "anything-in.x",
            ("anything-in", 1),
        ),
        (
            [{"name": "a"}, {"name": SKIPPED}],
            Series[dict],
            "give.result.name",
            "all-of.values",
            ("all-of",),
        ),
    ],
    ids=["a-model-field", "a-dict-key", "a-series-item-field", "a-collected-field"],
)
def test_a_field_an_edge_reads_that_is_skipped_fails_the_reader_instead_of_skipping_it(
    returned: Any, declared: Any, edge: str, into: str, loc: tuple[Any, ...]
) -> None:
    """Only an output's whole value is a skipped branch. A field inside a value that is ``SKIPPED`` has no JSON form,
    so the edge that reads it refuses it, and the node it feeds isn't skipped as if a branch weren't chosen."""
    give = _giving(returned, declared)
    reader = _anything_in if into.startswith("anything-in") else _all_of
    run = Graph.compile(
        make_graph(give, reader, edges=[(edge, into)]), registry_of(give, reader)
    ).run_sync()

    cause = run.cause
    assert (run.status, cause.type, cause.loc, cause.ctx) == (
        "failed",
        "invalid_edge_value_field_skipped",
        loc,
        {"input": into.rsplit(".", 1)[1], "field": edge.rsplit(".", 1)[1]},
    )


@dataclass(frozen=True)
class _YesNo:
    yes: str = SKIPPED
    no: str = SKIPPED


@node("decide", title="Decide", description="For a test.")
def _decide(text: str) -> _YesNo:
    return _YesNo(text, SKIPPED)


@pytest.mark.parametrize("values_first", [True, False])
def test_a_skipped_input_skips_the_call_also_when_an_input_before_it_names_a_field_a_record_lacks(
    values_first: bool,
):
    """A skipped input skips the call, even when another input has a fault.

    ``both`` collects ``give.result.name``, and one of the records has no ``name``. Its other input, ``one``, is on
    a skipped branch. The skip wins over the fault, whichever input comes first in the signature. So the call is
    skipped, and the missing field fails nothing.
    """
    items = _giving([{"name": "a"}, {"other": "b"}], Series[dict])
    if values_first:

        @node("both", title="Both", description="For a test.")
        def both(values: Series[Any], one: str) -> int:
            return len(values)
    else:

        @node("both", title="Both", description="For a test.")
        def both(one: str, values: Series[Any]) -> int:
            return len(values)

    edges = [("give.result.name", "both.values"), ("decide.no", "both.one")]
    graph = Graph.compile(
        make_graph(_decide, items, both, edges=edges), registry_of(_decide, items, both)
    )
    run = graph.run_sync({"text": "ok"})
    assert (run.status, json.loads(run.to_json())["outcomes"]["both"]["states"]) == (
        "complete",
        ["skipped"],
    )


def test_the_first_fault_in_the_signature_fails_a_call_that_no_skip_settles():
    """When two inputs read fields their records lack, the call fails on the first in the signature, ``first``."""
    items = _giving([{"name": "a"}, {"other": "b"}], Series[dict])

    @node("two", title="Two", description="For a test.")
    def two(first: Series[Any], second: Series[Any]) -> int:
        return len(first)

    edges = [("give.result.email", "two.first"), ("give.result.name", "two.second")]
    graph = Graph.compile(make_graph(items, two, edges=edges), registry_of(items, two))
    run = graph.run_sync()
    assert (run.status, run.cause.type, run.cause.ctx["input"], run.cause.ctx["field"]) == (
        "failed",
        "invalid_edge_value_no_such_field",
        "first",
        "email",
    )


@node("words", title="Words", description="For a test.")
def _words(text: str) -> Series[str]:
    return text.split()


@node("with-it", title="With it", description="For a test.")
def _with_it(word: str, x: Any) -> str:
    return word


@node("with-them", title="With them", description="For a test.")
def _with_them(word: str, values: Series[Any]) -> str:
    return word


@pytest.mark.parametrize(
    ("returned", "declared", "reader", "input_name"),
    [
        ({"other": "a"}, dict, _with_it, "x"),
        ([{"name": "a"}, {"other": "b"}], Series[dict], _with_them, "values"),
        (pl.DataFrame({"other": ["a"]}), Series[Any], _with_them, "values"),
    ],
)
def test_a_run_failed_on_a_field_a_record_lacks_shows_none_for_each_item_never_called(
    returned: Any,
    declared: Any,
    reader: Any,
    input_name: str,
):
    """The failure becomes the run's cause.

    Reading the run afterwards shows ``None`` for each call that read the field.
    """
    give = _giving(returned, declared)
    edges = [
        ("words.result", f"{reader.id}.word"),
        ("give.result.name", f"{reader.id}.{input_name}"),
        (f"{reader.id}.result", "all-of.values"),
    ]
    graph = Graph.compile(
        make_graph(_words, give, reader, _all_of, edges=edges),
        registry_of(_words, give, reader, _all_of),
    )
    run = graph.run_sync({"text": "a b"})
    assert (run.status, run.cause.type, run.cause.ctx["field"]) == (
        "failed",
        "invalid_edge_value_no_such_field",
        "name",
    )
    for read in (run, Run.from_json(run.to_json(), graph)):
        assert read.results["words"] == {"result": ["a", "b"]}
        assert read.results[reader.id] == {"result": [None, None]} and read.results["all-of"] == {
            "result": None
        }


T = TypeVar("T")


@node("text-a", title="Text a", description="For a test.")
def _text_a() -> str:
    return "a"


@node("same", title="Same", description="For a test.")
def _same(value: T = 3) -> T:  # type: ignore[assignment]  # the type an edge binds may refuse this default
    return value


@node("first-of", title="First of", description="For a test.")
def _first_of(first: T, second: T = 3) -> T:  # type: ignore[assignment]
    return first


def test_a_declared_default_is_read_by_the_type_the_edges_bind_and_one_it_refuses_is_a_problem_not_an_exception():
    """An edge that binds a type variable checks the default against the bound type.

    A default the bound type refuses is a problem of the graph. It isn't a ``NodeDeclarationError``.
    """
    registry = registry_of(_text_a, _same, _first_of)
    wired = Graph.compile(
        make_graph(_text_a, _same, edges=[("text-a.result", "same.value")]), registry
    )
    assert wired.problems == [] and wired.run_sync().outputs == {
        "result": "a"
    }  # An edge gives the value, so the default is never used.
    unwired = Graph.compile(
        make_graph(_text_a, _first_of, edges=[("text-a.result", "first-of.first")]), registry
    )
    assert [(found.type, found.loc, found.ctx["type"]) for found in unwired.problems] == [
        ("invalid_value_bound_default", ("nodes", "first-of", "inputs", "second"), "str"),
    ]


@node("first-of-whole", title="First of whole", description="For a test.")
def _first_of_whole(first: T, second: T = 5.0) -> T:  # type: ignore[assignment]
    return first


@node("whole-3", title="Whole 3", description="For a test.")
def _whole_3() -> int:
    return 3


def test_a_declared_default_is_read_strictly_by_the_type_the_edges_bind():
    """``5.0`` fits ``T`` alone, but once an edge binds ``T`` to ``int`` it is read as its JSON is, where ``5.0``
    is no ``int``."""
    graph = Graph.compile(
        make_graph(_whole_3, _first_of_whole, edges=[("whole-3.result", "first-of-whole.first")]),
        registry_of(_whole_3, _first_of_whole),
    )
    assert [(found.type, found.loc) for found in graph.problems] == [
        ("invalid_value_bound_default", ("nodes", "first-of-whole", "inputs", "second")),
    ]


@node("same-or-blank", title="Same or blank", description="For a test.")
def _same_or_blank(value: T = None) -> T:  # type: ignore[assignment]  # None fits T until an edge binds T
    return value


@node("first-or-blank", title="First or blank", description="For a test.")
def _first_or_blank(first: T, second: T = None) -> T:  # type: ignore[assignment]
    return first


@dataclass(frozen=True)
class _Kept[V]:
    value: V
    other: V = None  # type: ignore[assignment]


@node("kept", title="Kept", description="For a test.")
def _kept(value: T) -> _Kept[T]:
    return _Kept(value)


def test_a_declared_default_of_none_the_bound_type_does_not_take_is_a_problem_of_the_graph_not_an_exception():
    """A default of ``None`` is checked by the bound type like any other default, and compiling never raises for it."""
    registry = registry_of(_text_a, _same_or_blank, _first_or_blank, _kept)
    wired = Graph.compile(
        make_graph(_text_a, _same_or_blank, edges=[("text-a.result", "same-or-blank.value")]),
        registry,
    )
    assert wired.problems == [] and wired.run_sync().outputs == {"result": "a"}
    unwired = Graph.compile(
        make_graph(_text_a, _first_or_blank, edges=[("text-a.result", "first-or-blank.first")]),
        registry,
    )
    output = Graph.compile(
        make_graph(_text_a, _kept, edges=[("text-a.result", "kept.value")]), registry
    )
    assert [
        (found.type, found.loc, found.ctx["type"])
        for found in [*unwired.problems, *output.problems]
    ] == [
        ("invalid_value_bound_default", ("nodes", "first-or-blank", "inputs", "second"), "str"),
        ("output_default_bound_invalid", ("nodes", "kept"), "str"),
    ]
    (refused,) = output.problems
    assert refused.ctx["output"] == "other" and "input" not in refused.ctx
    assert refused.msg.endswith("Change its default, or declare it with no default.")


@node("lines", title="Lines", description="For a test.")
def _lines(item: str) -> Table[Line]:
    return pl.DataFrame({"item": [item], "amount": [1]})


@node("first-line", title="First line", description="For a test.")
def _first_line(one: T, other: T = [{"item": "x"}]) -> T:  # type: ignore[assignment]
    return one


@dataclass(frozen=True)
class _KeptLines[V]:
    value: V
    other: V = field(default_factory=lambda: [{"item": "x"}])  # type: ignore[assignment]


@node("kept-lines", title="Kept lines", description="For a test.")
def _kept_lines(value: T) -> _KeptLines[T]:
    return _KeptLines(value)


def test_a_bound_default_that_is_a_table_missing_a_column_names_the_column():
    """A default the edges make a ``Table[R]`` is refused for a column it lacks, and the problem names that column."""
    registry = registry_of(_lines, _first_line, _kept_lines)
    found = [
        problem
        for second, into in ((_first_line, "first-line.one"), (_kept_lines, "kept-lines.value"))
        for problem in Graph.compile(
            make_graph(_lines, second, edges=[("lines.result", into)]), registry
        ).problems
    ]
    assert [(p.type, p.loc, p.ctx["column"]) for p in found] == [
        ("invalid_value_bound_default", ("nodes", "first-line", "inputs", "other"), "amount"),
        ("output_default_bound_invalid", ("nodes", "kept-lines"), "amount"),
    ]


# -- what a caller gives --------------------------------------------------------------------------------------


@host_type("Celsius", title="Celsius")
@dataclass(frozen=True)
class Celsius:
    degrees: float


@host_type("Label", title="Label")
class Label:
    """A host's class with its own schema: read from its text, written as its text."""

    def __init__(self, text: str) -> None:
        self.text = text

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> core_schema.CoreSchema:
        def read(value: Any) -> "Label":
            if isinstance(value, Label):
                return value
            if isinstance(value, str):
                return Label(value)
            raise ValueError("not a label")

        return core_schema.no_info_plain_validator_function(
            read,
            serialization=core_schema.plain_serializer_function_ser_schema(lambda held: held.text),
        )


@host_type("Socket", title="Socket")
class Socket:
    """An object held in memory, which pydantic checks with isinstance and can't write as JSON."""

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> core_schema.CoreSchema:
        return core_schema.is_instance_schema(cls)


class Priced(TypedDict):
    name: str
    amount: int


@host_type("Gauge", title="Gauge")
@dataclass(frozen=True)
class Gauge:
    level: float
    label: str


@host_type("Dial", title="Dial")
class Dial(BaseModel, frozen=True):
    level: float
    label: str


@host_type("Meter", title="Meter")
class Meter(BaseModel, frozen=True):
    """A host's model whose own config writes ``inf`` as ``null``, pydantic's default, into an optional field."""

    level: float | None = None


@host_type("Strict", title="Strict")
class Strict:
    """A host's class whose own check raises a ``TypeError`` for what it can't read, as ``float(None)`` does."""

    def __init__(self, level: Any) -> None:
        self.level = float(level)

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> core_schema.CoreSchema:
        return core_schema.no_info_plain_validator_function(
            lambda value: value if isinstance(value, Strict) else Strict(value),
            serialization=core_schema.plain_serializer_function_ser_schema(lambda held: held.level),
        )


#: The doors a value enters a graph by, and the problem each gives a value its type refuses.
_DOORS = {
    "input": "invalid_input",
    "constant": "invalid_value",
    "default": "graph_input_default_invalid",
}

#: The same for a value JSON can't write, which ``make_graph`` refuses at the node's input it is given for.
_DOORS_WRITTEN = _DOORS | {"default": "invalid_value"}


def _given(value: Any, input_type: Any, door: str = "input") -> Any:
    """Gives ``value`` to the one input, ``value``, of a graph of one node, ``take``, that takes ``input_type``,
    and returns what the node received.

    ``door`` says how: as the graph input a caller gives, or as a constant or a graph input's default that
    ``make_graph`` writes into the record. A value refused raises ``InvalidCallError``, a compile problem too.
    """
    received: list[Any] = []

    def take(value: input_type) -> str:  # type: ignore[valid-type]
        received.append(value)
        return "ok"

    definition = node("take", title="Take", description="For a test.")(take)
    if door == "input":
        Graph.compile(make_graph(definition), registry_of(definition)).run_sync({"value": value})
    else:
        graph = Graph.compile(
            make_graph(definition, **{f"{door}s": {"take.value": value}}), registry_of(definition)
        )
        if graph.problems:
            raise InvalidCallError(graph.problems)
        graph.run_sync()
    (taken,) = received
    return taken


@pytest.mark.parametrize("door", _DOORS)
@pytest.mark.parametrize(
    ("given", "input_type"),
    [
        ("5", int),
        (5.0, int),
        ("5.5", float),
        ("yes", bool),
        (1, bool),
        (["1"], list[int]),
        ({"name": "a", "amount": "1"}, Priced),
        ({"degrees": "1"}, Celsius),
        (datetime.datetime(2026, 1, 2), datetime.date),
        (1767312000, datetime.datetime),
        ("Infinity", int),
        ("Infinity", float),
        ("inf", float),
    ],
    ids=[
        "text-for-int",
        "float-for-int",
        "text-for-float",
        "word-for-bool",
        "number-for-bool",
        "text-in-a-list",
        "text-in-a-record",
        "text-in-a-dataclass",
        "datetime-for-date",
        "number-for-datetime",
        "infinity-for-int",
        "infinity-for-float",
        "inf-for-float",
    ],
)
def test_a_value_is_read_strictly_as_its_json_by_every_door_so_a_lax_conversion_is_refused(
    given: Any, input_type: Any, door: str
):
    with pytest.raises(InvalidCallError) as refused:
        _given(given, input_type, door)

    (problem,) = refused.value.problems
    assert (problem.type, problem.loc) == (
        _DOORS[door],
        ("nodes", "take", "inputs", "value") if door == "constant" else ("inputs", "value"),
    )


@pytest.mark.parametrize("door", _DOORS)
@pytest.mark.parametrize(
    ("given", "input_type", "received"),
    [
        (5, float, 5.0),
        ("2026-01-02", datetime.date, datetime.date(2026, 1, 2)),
        ("2026-01-02T03:04:00", datetime.datetime, datetime.datetime(2026, 1, 2, 3, 4)),
        ({"degrees": 1}, Celsius, Celsius(1.0)),
        ((1, 2), list[int], [1, 2]),
        ({"a": datetime.date(2026, 1, 2)}, Any, {"a": "2026-01-02"}),
        (None, str | None, None),
        ([{"name": "a", "amount": 1}], list[Priced], [{"name": "a", "amount": 1}]),
        ("Infinity", float | str, "Infinity"),
        ({"level": 1.5, "label": "NaN"}, Gauge, Gauge(1.5, "NaN")),
    ],
    ids=[
        "int-for-float",
        "iso-date",
        "iso-datetime",
        "dict-for-dataclass",
        "tuple-for-list",
        "any",
        "none",
        "records",
        "a-text-a-float-is-written-as-is-text",
        "a-text-a-float-is-written-as-in-a-dataclass",
    ],
)
def test_a_value_is_read_as_its_json_would_be_by_every_door(
    given: Any, input_type: Any, received: Any, door: str
):
    assert _given(given, input_type, door) == received


@pytest.mark.parametrize("door", _DOORS)
@pytest.mark.parametrize("given", [{"1": "a"}, {1: "a"}], ids=["text-key", "int-key"])
def test_a_dict_with_number_keys_reads_each_key_from_its_text_by_every_door(given: Any, door: str):
    """A JSON object's keys are text, so ``dict[int, str]`` is given ``{"1": "a"}``, and ``{1: "a"}`` is written so."""
    assert _given(given, dict[int, str], door) == {1: "a"}


@pytest.mark.parametrize("door", _DOORS)
@pytest.mark.parametrize(
    "given",
    [{math.inf: "a"}, {"Infinity": "a"}, {"NaN": "a"}, {"inf": "a"}],
    ids=["inf", "infinity-text", "nan-text", "inf-text"],
)
def test_a_number_key_that_is_not_finite_is_refused_by_every_door(given: Any, door: str):
    """A key is text in the JSON, so only the key the type reads shows it isn't finite."""
    with pytest.raises(InvalidCallError) as refused:
        _given(given, dict[float, str], door)

    (problem,) = refused.value.problems
    assert problem.ctx["errors"][0]["type"] == "finite_number"


@pytest.mark.parametrize("door", _DOORS)
def test_a_yes_or_no_is_not_a_number_key(door: str):
    with pytest.raises(InvalidCallError) as refused:
        _given({True: "a"}, dict[int, str], door)

    (problem,) = refused.value.problems
    assert problem.ctx["errors"][0]["type"] == "int_parsing"


class Levels(TypedDict):
    level: float


@pytest.mark.parametrize("door", _DOORS)
@pytest.mark.parametrize(
    ("given", "input_type"),
    [
        (math.inf, float),
        (math.nan, float),
        (-math.inf, Any),
        ({"a": [math.nan]}, Any),
        ([1.0, math.inf], list[float]),
        ([math.nan], Series[float]),
        ({"level": math.inf}, Levels),
        (Gauge(math.inf, "a"), Gauge),
        ({"level": math.nan, "label": "a"}, Dial),
        (Dial(level=math.inf, label="a"), Dial),
        (Meter(level=math.inf), Meter),
        ({"dial": Dial(level=-math.inf, label="a")}, Any),
        ((math.inf, "a"), tuple[float, str]),
        ([{"level": math.nan}], Table[Levels]),
    ],
    ids=[
        "inf",
        "nan",
        "any",
        "deep-in-any",
        "list",
        "series",
        "typed-dict",
        "host-dataclass",
        "host-model",
        "host-model-itself",
        "host-model-optional-field",
        "host-model-in-any",
        "tuple",
        "table-records",
    ],
)
def test_a_number_that_enters_must_be_finite_at_any_depth_by_every_door(
    given: Any, input_type: Any, door: str
):
    with pytest.raises(InvalidCallError) as refused:
        _given(given, input_type, door)

    (problem,) = refused.value.problems
    assert (problem.type, [error["type"] for error in problem.ctx["errors"]]) == (
        _DOORS_WRITTEN[door],
        ["finite_number"],
    )


def _greater_than_seen(value: str) -> str:
    """A host's check that raises pydantic's own ``greater_than`` with the value in a ``ctx`` key its message never
    reads."""
    raise PydanticCustomError(
        "greater_than", "Input should be greater than {gt}", {"gt": 0, "seen": value}
    )


@pytest.mark.parametrize(
    ("given", "input_type", "error"),
    [
        (
            2,
            Annotated[int, Param(ge=3)],
            {
                "type": "greater_than_equal",
                "loc": [],
                "msg": "Input should be greater than or equal to 3",
                "ctx": {"ge": 3},
            },
        ),
        (
            [1, "x"],
            list[Annotated[str, Param(max_length=2)]],
            {"type": "string_type", "loc": [0], "msg": "Input should be a valid string"},
        ),
        (
            {"level": "high"},
            Levels,
            {"type": "float_type", "loc": ["level"], "msg": "Input should be a valid number"},
        ),
        (
            {"cpr-0102031234": "x"},
            dict[str, int],
            {"type": "int_type", "loc": [], "msg": "Input should be a valid integer"},
        ),
        (
            "x",
            Annotated[str, AfterValidator(_greater_than_seen)],
            {
                "type": "greater_than",
                "loc": [],
                "msg": "Input should be greater than 0",
                "ctx": {"gt": 0},
            },
        ),
    ],
    ids=["limit-ctx", "list-index", "record-field", "dict-key-not-kept", "host-ctx-key-not-read"],
)
def test_each_error_of_a_refusal_keeps_its_type_ctx_and_loc_within_the_value(
    given: Any, input_type: Any, error: dict[str, Any]
):
    """The ``ctx`` of a type's own error, like ``{"ge": 3}``, is the type's, so a host can write its own message by
    the code. A list's index and a record's field are steps the type declares; a dict's key is part of the value, so
    the ``loc`` stops there."""
    with pytest.raises(InvalidCallError) as refused:
        _given(given, input_type)

    (problem,) = refused.value.problems
    assert problem.ctx["errors"] == [error]


@pytest.mark.parametrize(
    "frame",
    [pl.DataFrame({"level": [1.0, math.nan]}), pl.DataFrame({"level": [math.inf]})],
    ids=["nan", "inf"],
)
def test_a_frame_given_for_a_table_with_a_float_cell_not_finite_is_refused(frame: pl.DataFrame):
    with pytest.raises(InvalidCallError) as refused:
        _given(frame, Table[Levels])

    (problem,) = refused.value.problems
    assert ([error["type"] for error in problem.ctx["errors"]], problem.ctx["column"]) == (
        ["finite_number"],
        "level",
    )


@pytest.mark.parametrize("door", _DOORS)
@pytest.mark.parametrize("given", [None, {"level": 1}], ids=["none", "mapping"])
def test_a_host_check_that_raises_a_type_error_is_a_refusal_never_an_exception(
    given: Any, door: str
):
    with pytest.raises(InvalidCallError) as refused:
        _given(given, Strict, door)

    (problem,) = refused.value.problems
    assert (problem.type, [error["type"] for error in problem.ctx["errors"]]) == (
        _DOORS[door],
        ["value_error"],
    )


def _refuses_with_conductors_error(value: int) -> int:
    """A host's check that calls conductor and lets its ``InvalidCallError`` out, with a value in its message and
    ``ctx``."""
    raise InvalidCallError(
        [
            Problem(
                type="invalid_input", loc=("inputs", "pin"), msg=f"pin {value}", ctx={"pin": value}
            )
        ]
    )


@pytest.mark.parametrize("door", _DOORS)
def test_a_host_check_that_raises_conductors_own_error_is_refused_as_any_check_is(door: str):
    """An ``InvalidCallError`` is also a ``ValidationError``, which pydantic folds into its own errors when a check
    raises it. So the door still refuses the value with its own problem, at its own place. The host's problem keeps
    only its code, as any error a host's check raises does: its message and ``ctx`` quote the value."""
    with pytest.raises(InvalidCallError) as refused:
        _given(4711, Annotated[int, AfterValidator(_refuses_with_conductors_error)], door)

    (problem,) = refused.value.problems
    assert (problem.type, problem.loc[-1], problem.ctx["errors"]) == (
        _DOORS[door],
        "value",
        [
            {
                "type": "invalid_input",
                "loc": [],
                "msg": "The value did not pass its type's own check",
            }
        ],
    )
    assert "4711" not in str(refused.value)


def test_a_list_given_to_a_host_check_that_raises_a_type_error_is_a_list_for_one_value():
    with pytest.raises(InvalidCallError) as refused:
        _given([1], Strict)

    assert refused.value.problems[0].type == "invalid_input_list_for_one_value"


@pytest.mark.parametrize("door", _DOORS)
def test_a_host_class_given_as_itself_is_written_by_its_own_schema_and_read_back(door: str):
    taken = _given(Label("urgent"), Label, door)

    assert (type(taken), taken.text) == (Label, "urgent")


@pytest.mark.parametrize("door", _DOORS)
@pytest.mark.parametrize("given", [Socket(), object()], ids=["host-object", "any-object"])
def test_a_value_json_cannot_write_is_refused_where_it_is_given(given: Any, door: str):
    with pytest.raises(InvalidCallError) as refused:
        _given(given, Socket if isinstance(given, Socket) else Any, door)

    (problem,) = refused.value.problems
    assert (problem.type, [error["type"] for error in problem.ctx["errors"]]) == (
        _DOORS_WRITTEN[door],
        ["no_json_form"],
    )


@pytest.mark.parametrize("door", _DOORS)
@pytest.mark.parametrize("input_type", [list[str], Series[str], Any], ids=["list", "series", "any"])
def test_a_set_given_is_refused_as_set_has_no_order(input_type: Any, door: str):
    with pytest.raises(InvalidCallError) as refused:
        _given({"a", "b"}, input_type, door)

    (problem,) = refused.value.problems
    assert (problem.type, [error["type"] for error in problem.ctx["errors"]]) == (
        _DOORS_WRITTEN[door],
        ["set_has_no_order"],
    )


@host_type("Tagged", title="Tagged")
@dataclass(frozen=True)
class Tagged:
    tags: list[str]


def test_a_set_inside_a_dataclass_given_is_refused_as_set_has_no_order():
    with pytest.raises(InvalidCallError) as refused:
        _given(Tagged(tags={"pear", "apple"}), Tagged)  # type: ignore[arg-type]

    assert refused.value.problems[0].ctx["errors"][0]["type"] == "set_has_no_order"


def _holding_itself() -> list[Any]:
    looped: list[Any] = []
    looped.append(looped)
    return looped


@pytest.mark.parametrize(
    "given",
    [
        pl.DataFrame({"a": [1]}),
        {"t": pl.DataFrame({"a": [1]})},
        [pl.DataFrame({"a": [1]})],
        _holding_itself(),
    ],
    ids=["frame", "in-a-dict", "in-a-list", "a-value-that-holds-itself"],
)
def test_a_frame_where_the_type_is_no_table_or_a_value_that_holds_itself_is_refused_as_no_json_form(
    given: Any,
):
    with pytest.raises(InvalidCallError) as refused:
        _given(given, Any)

    (problem,) = refused.value.problems
    assert (problem.type, [error["type"] for error in problem.ctx["errors"]]) == (
        "invalid_input",
        ["no_json_form"],
    )


def _lists_inside_one_another(depth: int) -> Any:
    value: Any = 1
    for _ in range(depth):
        value = [value]
    return value


@pytest.mark.parametrize("door", _DOORS)
@pytest.mark.parametrize("input_type", [Any, JsonValue], ids=["any", "json-value"])
@pytest.mark.parametrize(
    "depth", [230, 1_100, 50_000], ids=["not-read-back", "past-pythons-limit", "far-past-it"]
)
def test_a_value_nested_too_deep_for_json_is_refused_as_no_json_form_where_it_is_given(
    depth: int, input_type: Any, door: str
):
    """Pydantic writes 230 lists inside one another as JSON, and reads only 200 of them back."""
    with pytest.raises(InvalidCallError) as refused:
        _given(_lists_inside_one_another(depth), input_type, door)

    (problem,) = refused.value.problems
    assert (problem.type, [error["type"] for error in problem.ctx["errors"]]) == (
        _DOORS_WRITTEN[door],
        ["no_json_form"],
    )


@pytest.mark.parametrize(
    "returned",
    [_lists_inside_one_another(230), _lists_inside_one_another(1_100), _holding_itself()],
    ids=["not-read-back", "not-written", "holds-itself"],
)
@pytest.mark.parametrize("write", [Run.outputs_to_json, Run.results_to_json])
def test_outputs_nested_too_deep_for_json_are_run_unwritable(write: Any, returned: Any):
    run = _returning(returned, Any)

    with pytest.raises(RunError) as refused:
        write(run)

    assert (run.status, [problem.type for problem in refused.value.problems]) == (
        "complete",
        ["run_unwritable"],
    )


def test_a_frame_given_for_a_table_keeps_only_its_columns_so_one_a_saved_run_cant_keep_is_dropped():
    frame = pl.DataFrame(
        {
            "name": ["a"],
            "amount": pl.Series([1], dtype=pl.Int32),
            "when": [datetime.datetime(2026, 1, 1)],
        }
    ).with_columns(pl.col("when").dt.replace_time_zone("Europe/Copenhagen"))

    taken = _given(frame, Table[Priced])

    assert (taken.schema, taken.rows()) == ({"name": pl.String, "amount": pl.Int64}, [("a", 1)])


def test_a_wrong_container_given_names_what_was_wanted_in_pydantics_own_words():
    with pytest.raises(InvalidCallError) as refused:
        _given("a", Series[str])

    assert refused.value.problems[0].ctx["reason"] == "Input should be a valid array"


class PlainName(TypedDict):
    name: str


class LowerName(TypedDict):
    __pydantic_config__ = ConfigDict(str_to_lower=True)  # type: ignore[misc]
    name: str


@node("plain-name", title="Plain name", description="For a test.")
def plain_name(k: int) -> PlainName:
    return {"name": "ANN"}


@node("plain-names", title="Plain names", description="For a test.")
def plain_names(k: int) -> Series[PlainName]:
    return [{"name": "ANN"} for _ in range(k)]


@node("lower-name", title="Lower name", description="For a test.")
def lower_name(row: LowerName) -> list[str]:
    return [row["name"]]


@node("lower-series", title="Lower series", description="For a test.")
def lower_series(rows: Series[LowerName]) -> list[str]:
    return [row["name"] for row in rows]


@node("lower-table", title="Lower table", description="For a test.")
def lower_table(table: Table[LowerName]) -> list[str]:
    return table["name"].to_list()


@pytest.mark.parametrize(
    "nodes",
    [(plain_name, lower_name), (plain_names, lower_series), (plain_names, lower_table)],
    ids=["a row", "a series of rows", "rows collected into a table"],
)
def test_a_row_read_by_a_config_of_its_own_reads_each_value_of_another_row_type_by_it(
    nodes,
) -> None:
    graph = Graph.compile(make_graph(*nodes), registry_of(*nodes))
    run = graph.run_sync({"k": 1})

    assert (run.status, run.outputs["result"]) == ("complete", ["ann"])


@host_type("lower-who", title="Lower who")
class LowerWho(BaseModel):
    model_config = ConfigDict(
        frozen=True, str_to_lower=True, revalidate_instances="subclass-instances"
    )
    name: str


@host_type("cased-who", title="Cased who")
class CasedWho(LowerWho):
    model_config = ConfigDict(frozen=True, str_to_lower=False)


class CasedRow(TypedDict):
    who: CasedWho


class LowerRow(TypedDict):
    who: LowerWho


@node("cased-who-one", title="Cased who one", description="For a test.")
def cased_who_one(k: int) -> CasedWho:
    return CasedWho(name="ANN")


@node("cased-rows", title="Cased rows", description="For a test.")
def cased_rows(k: int) -> Series[CasedRow]:
    return [{"who": CasedWho(name="ANN")} for _ in range(k)]


@node("lower-who-name", title="Lower who name", description="For a test.")
def lower_who_name(who: LowerWho) -> list[str]:
    return [who.name]


@node("lower-row-names", title="Lower row names", description="For a test.")
def lower_row_names(rows: Series[LowerRow]) -> list[str]:
    return [row["who"].name for row in rows]


@node("lower-table-names", title="Lower table names", description="For a test.")
def lower_table_names(table: Table[LowerRow]) -> list[str]:
    return [row["who"]["name"] for row in table.to_dicts()]


@pytest.mark.parametrize(
    "nodes",
    [
        (cased_who_one, lower_who_name),
        (cased_rows, lower_row_names),
        (cased_rows, lower_table_names),
    ],
    ids=["a model", "a series of rows", "rows collected into a table"],
)
def test_a_subclass_of_a_model_that_revalidates_instances_is_read_by_the_models_own_config(
    nodes,
) -> None:
    graph = Graph.compile(make_graph(*nodes), registry_of(*nodes))
    run = graph.run_sync({"k": 1})

    assert (run.status, run.outputs["result"]) == ("complete", ["ann"])


# -- a yes or no is never taken as a number, and a limit stays on its value --------------------------------------


def _one(node: str, graph_input: str, reg: NodeRegistry) -> GraphRecord:
    """Builds a graph of one node, ``x``, the definition ``node`` in ``reg``.

    The caller gives its input ``graph_input``, and the graph returns its output ``result``.
    """
    return make_graph(
        ("x", reg[node]), inputs={graph_input: f"x.{graph_input}"}, outputs={"result": "x.result"}
    )


def _checked_registry() -> NodeRegistry:
    local_registry = NodeRegistry()

    @local_registry.node("level", title="Level", description="For a test.")
    def level(n: Literal[1, 2, 3]) -> int:
        return n

    return local_registry


def _refused_as(call: Any) -> list[tuple[str, str]]:
    with pytest.raises(InvalidCallError) as refused:
        call()
    return [(p.type, p.ctx["errors"][0]["type"]) for p in refused.value.problems]


def test_a_yes_or_no_is_never_taken_as_a_number_of_a_literal():
    checked = _checked_registry()
    graph = Graph.compile(_one("level", "n", checked), checked)

    assert _refused_as(lambda: graph.run_sync({"n": True})) == [
        ("invalid_input", "bool_is_not_a_number")
    ]
    assert graph.run_sync({"n": 2}).outputs == {"result": 2}


def test_a_yes_or_no_is_never_taken_as_a_number_of_a_union_without_a_yes_or_no():
    local_registry = NodeRegistry()

    @local_registry.node("either", title="Either", description="For a test.")
    def either(n: int | float) -> str:
        return repr(n)

    @local_registry.node("or-text", title="Or text", description="For a test.")
    def or_text(n: int | str | None = None) -> str:
        return repr(n)

    @local_registry.node("or-flag", title="Or flag", description="For a test.")
    def or_flag(n: int | bool) -> str:
        return repr(n)

    @local_registry.node("returns-yes", title="Returns yes", description="For a test.")
    def returns_yes(n: int) -> Literal[1, 2] | str:
        return True  # type: ignore[return-value]

    for node_id in ("either", "or-text"):
        graph = Graph.compile(_one(node_id, "n", local_registry), local_registry)
        assert _refused_as(lambda: graph.run_sync({"n": True})) == [
            ("invalid_input", "bool_is_not_a_number")
        ]
        assert graph.run_sync({"n": 2}).outputs == {"result": "2"}
    assert Graph.compile(_one("or-flag", "n", local_registry), local_registry).run_sync(
        {"n": True}
    ).outputs == {"result": "True"}
    assert (
        Graph.compile(_one("returns-yes", "n", local_registry), local_registry)
        .run_sync({"n": 1})
        .status
        == "failed"
    )


class Order(BaseModel):
    count: Annotated[int, Param(title="Count", ge=0)]


def test_a_param_keeps_its_limits_inside_a_hosts_own_model_and_its_schema_says_them():
    with pytest.raises(ValidationError) as refused:
        Order(count=-1)
    assert refused.value.errors()[0]["type"] == "greater_than_equal"
    assert Order.model_json_schema()["properties"]["count"] == {
        "type": "integer",
        "minimum": 0,
        "title": "Count",
    }


Tree = TypeAliasType("Tree", "dict[str, Tree] | list[Tree] | int")


def test_a_list_given_to_a_type_alias_whose_values_may_be_lists_is_one_value():
    local_registry = NodeRegistry()

    @local_registry.node("depth", title="Depth", description="For a test.")
    def depth(tree: Tree) -> str:
        return repr(tree)

    graph = Graph.compile(_one("depth", "tree", local_registry), local_registry)

    assert graph.run_sync({"tree": [1, [2]]}).outputs == {"result": "[1, [2]]"}


def _taking(hint: Any) -> tuple[Graph[None], NodeRegistry]:
    """Compiles a graph of one node that takes a graph input ``value`` of type ``hint`` and returns it.

    Returns:
        The graph, and the registry it was compiled with.
    """

    def take(value: Any) -> Any:
        return value

    take.__annotations__ = {"value": hint, "return": hint}
    definition = node("take", title="Take", description="For a test.")(take)
    local_registry = registry_of(definition)
    return Graph.compile(make_graph(definition), local_registry), local_registry


def _refused_reasons(hint: Any, value: Any) -> list[str]:
    """Runs a graph whose input of type ``hint`` is given ``value``, and returns why it was refused.

    Returns:
        The type of each pydantic error in the ``invalid_input`` problem.
    """
    graph, _ = _taking(hint)
    with pytest.raises(InvalidCallError) as refused:
        graph.run_sync({"value": value})
    (problem,) = refused.value.problems
    assert problem.type == "invalid_input"
    return [error["type"] for error in problem.ctx["errors"]]


def _taken(hint: Any, value: Any) -> Any:
    """Gives ``value`` to a graph input of type ``hint``, and returns the value the node got."""
    graph, _ = _taking(hint)
    return graph.run_sync({"value": value}).outputs["result"]


def test_true_is_refused_for_a_number_alike_in_a_record_a_list_of_records_and_a_table():
    """``True`` is refused for an ``int`` field, wherever the field is.

    The field can be in a ``TypedDict``, a list or dict of them, or a ``Table``. ``True`` is refused the same way when
    it's given to a graph input and when it's a constant in a graph record read from JSON.
    """
    from typing import TypedDict

    from conductor import Table

    class Row(TypedDict):
        n: int
        share: float

    wrong, right = {"n": True, "share": 0.5}, {"n": 1, "share": 0.5}
    for hint, value in (
        (Row, wrong),
        (list[Row], [right, wrong]),
        (dict[str, Row], {"a": wrong}),
        (Table[Row], [right, wrong]),
        (Row, {"n": 1, "share": False}),
    ):
        assert _refused_reasons(hint, value) == ["bool_is_not_a_number"], hint
        _, local_registry = _taking(hint)
        record = {"nodes": {"take": {"node": "take", "inputs": {"value": {"constant": value}}}}}
        (problem,) = Graph.compile(
            GraphRecord.model_validate_json(json.dumps(record)), local_registry
        ).problems
        assert [error["type"] for error in problem.ctx["errors"]] == ["bool_is_not_a_number"], hint
    assert _taken(Row, right) == right and _taken(list[Row], [right]) == [right]


def test_true_returned_or_answered_for_a_number_is_refused_with_one_code_wherever_it_is():
    """A node's return and a person's answer are read strictly, and refuse ``True`` for a number with the same type an
    input gets: in a ``Series``, a list, a field of a host's own model, and as a whole.

    Pydantic's strict check refuses it as ``int_type`` or ``float_type``, which a host is shown as
    ``bool_is_not_a_number``.
    """

    @host_type("tally", title="Tally")
    class Tally(BaseModel, frozen=True):
        count: int

    for hint, value, loc in (
        (int, True, []),
        (float, False, []),
        (Series[int], [1, True], [1]),
        (list[float], [0.5, True], [1]),
        (Tally, {"count": True}, ["count"]),
    ):

        def returns() -> Any:
            return value

        def asks() -> Any:
            raise Ask("How many?")

        returns.__annotations__["return"] = asks.__annotations__["return"] = hint
        give = node("give", title="Give", description="For a test.")(returns)
        ask = node("ask", title="Ask", description="For a test.", asks=True)(asks)
        failed = Graph.compile(make_graph(give), registry_of(give)).run_sync()
        waiting = Graph.compile(make_graph(ask), registry_of(ask)).run_sync()
        with pytest.raises(InvalidCallError) as refused:
            waiting.answer(waiting.waiting[0].id, value)
        expected = [
            {"type": "bool_is_not_a_number", "loc": loc, "msg": "a yes or no is not a number"}
        ]
        assert failed.cause is not None and failed.cause.ctx["errors"] == expected, hint
        assert refused.value.problems[0].ctx["errors"] == expected, hint


def test_an_enum_of_numbers_is_a_type_and_refuses_true_alone_and_in_a_list():
    from enum import Enum, IntEnum

    @host_type("level", title="Level")
    class Level(IntEnum):
        LOW = 1

    @host_type("share", title="Share")
    class Share(float, Enum):
        HALF = 0.5

    assert (
        _taken(Level, 1) is Level.LOW
        and _taken(list[Level], [1]) == [Level.LOW]
        and _taken(Share, 0.5) is Share.HALF
    )
    for hint, value in ((Level, True), (list[Level], [True])):
        assert _refused_reasons(hint, value) == ["bool_is_not_a_number"], hint


class Mixed(Enum):
    """An enum of a number and a text, which has no number class of its own."""

    ONE = 1
    AUTO = "auto"


class Sized(TypedDict):
    size: Literal[1, "auto"]


@pytest.mark.parametrize(
    ("hint", "yes", "taken"),
    [
        (Literal[1, "auto", None], True, [1, "auto"]),
        (Literal[1, False], True, [1, False]),
        (Literal[0, True], False, [0, True]),
        (Mixed, True, [Mixed.ONE, Mixed.AUTO]),
        (Literal[1, "auto"] | None, True, [1]),
        (list[Literal[1, "auto"]], [True], [[1]]),
        (dict[str, Mixed], {"a": True}, [{"a": Mixed.ONE}]),
        (Sized, {"size": True}, [{"size": 1}]),
        (Series[Literal[1, "auto"]], [True], [[1]]),
    ],
    ids=str,
)
def test_a_yes_or_no_is_no_number_of_a_type_that_names_other_values_too(hint, yes, taken):
    """``True`` is refused for a type that names 1 beside a text, ``None`` or ``False``, whoever gives it.

    A yes or no the type names itself is taken, and stays one.
    """
    host_type("mixed", title="Mixed")(Mixed)

    def give() -> Any:
        return yes

    def ask() -> Any:
        raise Ask("Which?")

    give.__annotations__["return"] = ask.__annotations__["return"] = hint
    gives = node("give", title="Give", description="For a test.")(give)
    asks = node("ask", title="Ask", description="For a test.", asks=True)(ask)
    returned = Graph.compile(make_graph(gives), registry_of(gives)).run_sync()
    waiting = Graph.compile(make_graph(asks), registry_of(asks)).run_sync()
    with pytest.raises(InvalidCallError) as answered:
        waiting.answer(waiting.waiting[0].id, yes)

    assert _refused_reasons(hint, yes) == ["bool_is_not_a_number"]
    assert returned.cause is not None
    for problem in (returned.cause, answered.value.problems[0]):
        assert [error["type"] for error in problem.ctx["errors"]] == ["bool_is_not_a_number"]
    for value in taken:
        given = _taken(hint, value)
        # by their repr, since 1 == True
        assert repr(list(given) if isinstance(value, list) else given) == repr(value)


@pytest.mark.parametrize("hint", [dict[int, str], dict[Literal[1, "auto"], str]], ids=str)
def test_a_yes_or_no_is_no_number_key_of_a_dict_on_an_edge(hint):
    """An edge from ``Any`` is read laxly, and pydantic then takes the key ``True`` as the number 1."""
    sent: dict[Any, str] = {}

    def give() -> Any:
        return dict(sent)

    def take(value: Any) -> str:
        return repr(value)

    take.__annotations__["value"] = hint
    gives = node("give", title="Give", description="For a test.")(give)
    takes = node("take", title="Take", description="For a test.")(take)
    record = make_graph(gives, takes, edges=[("give.result", "take.value")])
    graph = Graph.compile(record, registry_of(gives, takes))

    sent[1] = "a"
    assert graph.run_sync().outputs == {"result": "{1: 'a'}"}
    sent.clear()
    sent[True] = "a"
    cause = graph.run_sync().cause
    assert cause is not None and cause.type == "invalid_edge_value"
    assert [error["type"] for error in cause.ctx["errors"]] == ["bool_is_not_a_number"]


# -- a number written as text is never taken as a date -----------------------------------------------------------


class Dated(TypedDict):
    day: datetime.date


Day = TypeAliasType("Day", datetime.date)

#: Texts pydantic takes as a count of seconds or milliseconds since 1970, for a date or a datetime.
NUMBERS_AS_TEXT = [
    *("0", "20260102", "1767312000000", "-86400", "+5", "1.5", ".5", "5.", " 5", "5 ", "    -5"),
    *("5e3", "1E+5", "-1.e3", "1e-3", "12e-5"),
    # a dash after four characters, as a date's year has
    *("1.5e-3", "1.0E-5", "+.9e-9", "-12e-5", "123e-3"),
]


def _through_an_any_output(hint: Any, value: Any) -> Run[None]:
    """Gives ``value`` to an input of the type ``hint`` by an edge from an output that says nothing of it."""

    def take(value: Any) -> str:
        return repr(value)

    take.__annotations__["value"] = hint
    return _feeding(value, Any, node("take", title="Take", description="For a test.")(take))


def _answering(hint: Any, value: Any) -> Run[None]:
    def ask() -> Any:
        raise Ask("When?")

    ask.__annotations__["return"] = hint
    asking = node("ask", title="Ask", description="For a test.", asks=True)(ask)
    run = Graph.compile(make_graph(asking), registry_of(asking)).run_sync()
    return run.answer(run.waiting[0].id, value)


@pytest.mark.parametrize("text", NUMBERS_AS_TEXT)
@pytest.mark.parametrize("hint", [datetime.date, datetime.datetime], ids=["date", "datetime"])
def test_a_number_written_as_text_is_not_a_date_at_any_door(hint: Any, text: str):
    """Pydantic would read ``"20260102"`` for a ``datetime`` as 1970-08-23."""
    _, local_registry = _taking(hint)
    entry = {"take": {"node": "take", "inputs": {"value": {"constant": text}}}}
    declared = {"take": {"node": "take", "inputs": {"value": {"graph_input": "value"}}}}
    problems = [
        *Graph.compile({"nodes": entry}, local_registry).problems,
        *Graph.compile(
            {"inputs": {"value": {"default": text}}, "nodes": declared}, local_registry
        ).problems,
        _through_an_any_output(hint, text).cause,
    ]
    for given_by in (_taken, _answering):
        with pytest.raises(InvalidCallError) as refused:
            given_by(hint, text)
        problems += refused.value.problems

    assert [problem.type for problem in problems if problem is not None] == [
        "invalid_value",
        "graph_input_default_invalid",
        "invalid_edge_value",
        "invalid_input",
        "invalid_answer",
    ]
    for problem in problems:
        assert problem is not None and problem.ctx["errors"] == [
            {
                "type": "number_is_not_a_date",
                "loc": [],
                "msg": "a number written as text is not a date",
            }
        ]


@pytest.mark.parametrize(
    ("hint", "value", "loc"),
    [
        (datetime.date | None, "0", []),
        (Day, "0", []),
        (list[Day], ["2026-01-02", "0"], [1]),
        (Series[datetime.date], ["0"], [0]),
        (tuple[datetime.date, ...], ["0"], [0]),
        (dict[str, datetime.date], {"a": "0"}, []),
        (dict[datetime.date, int], {"0": 1}, []),
        (dict[Day, int], {"0": 1}, []),
        (dict[datetime.datetime, int], {"1.5e-3": 1}, []),
        (Dated, {"day": "0"}, ["day"]),
        (Table[Dated], [{"day": "2026-01-02"}, {"day": "0"}], [1, "day"]),
        (Table[Dated], [{"day": "1.0e-5"}], [0, "day"]),
        (
            Table[Dated],
            {"columns": [{"name": "day", "type": "date", "values": ["0"]}]},
            ["columns", 0, "values", 0],
        ),
        (
            Table,
            {"columns": [{"name": "day", "type": "date", "values": ["0"]}]},
            ["columns", 0, "values", 0],
        ),
    ],
    ids=str,
)
def test_a_number_written_as_text_is_not_a_date_at_any_depth(hint: Any, value: Any, loc: Any):
    graph, _ = _taking(hint)
    with pytest.raises(InvalidCallError) as refused:
        graph.run_sync({"value": value})

    (problem,) = refused.value.problems
    (error,) = problem.ctx["errors"]
    assert error["type"] == "number_is_not_a_date"
    assert error["loc"] == loc


@pytest.mark.parametrize(
    ("hint", "text", "read"),
    [
        (datetime.date, "2026-01-02", datetime.date(2026, 1, 2)),
        (datetime.date, "0001-01-01", datetime.date(1, 1, 1)),
        (datetime.datetime, "2026-01-02T03:04", datetime.datetime(2026, 1, 2, 3, 4)),
        (datetime.datetime, "2026-01-02 03:04:05", datetime.datetime(2026, 1, 2, 3, 4, 5)),
        (
            datetime.datetime,
            "2026-01-02T03:04:05Z",
            datetime.datetime(2026, 1, 2, 3, 4, 5, tzinfo=datetime.UTC),
        ),
        (dict[datetime.date, int], {"2026-01-02": 1}, {datetime.date(2026, 1, 2): 1}),
    ],
    ids=str,
)
def test_a_dates_own_text_is_taken_and_a_saved_run_of_it_reads_back(
    hint: Any, text: Any, read: Any
):
    graph, _ = _taking(hint)
    run = graph.run_sync({"value": text})

    assert run.outputs == {"result": read}
    saved = run.to_json()
    assert Run.from_json(saved, graph).outputs == run.outputs
    assert Run.from_json(saved, graph).to_json() == saved


def test_a_number_written_as_text_is_read_as_the_number_of_a_union_with_one():
    assert _through_an_any_output(datetime.date | int, "0").outputs == {"result": "0"}
    with pytest.raises(InvalidCallError):
        _taken(datetime.date | int, "0")


def test_a_saved_run_with_a_number_as_the_text_of_a_date_is_refused():
    graph, _ = _taking(datetime.date)
    saved = graph.run_sync({"value": "2026-01-02"}).to_json().replace("2026-01-02", "0")

    with pytest.raises(InvalidCallError) as refused:
        Run.from_json(saved, graph)

    (problem,) = refused.value.problems
    assert problem.type == "saved_run_unreadable"
    assert problem.ctx["errors"][0]["type"] == "number_is_not_a_date"


@pytest.mark.parametrize("hint", [datetime.time, datetime.timedelta], ids=["time", "timedelta"])
@pytest.mark.parametrize("text", NUMBERS_AS_TEXT)
def test_a_number_written_as_text_is_no_time_and_no_duration(hint: Any, text: str):
    with pytest.raises(InvalidCallError):
        _taken(hint, text)
    assert _through_an_any_output(hint, text).status == "failed"


def test_a_field_of_a_hosts_own_model_reads_a_number_as_a_date_by_its_own_rule():
    @host_type("stamped", title="Stamped")
    class Stamped(BaseModel, frozen=True):
        at: datetime.date

    assert _taken(Stamped, {"at": "0"}).at == datetime.date(1970, 1, 1)


# -- a frame inside a value whose type has a table there -------------------------------------------------------------


class Dated(TypedDict):
    day: datetime.date
    size: int


def _deep(levels: int) -> Any:
    cell: Any = 1
    for _ in range(levels):
        cell = [cell]
    return cell


_FRAMES = {
    "as-declared": pl.DataFrame({"day": [datetime.date(2026, 1, 2)], "size": [1]}),
    "other-order-and-one-more": pl.DataFrame(
        {"more": [math.nan], "size": [1], "day": [datetime.date(2026, 1, 2)]}
    ),
    "narrower": pl.DataFrame({"day": [datetime.date(2026, 1, 2)], "size": [1]}).cast(
        {"size": pl.Int8}
    ),
    "no-rows": pl.DataFrame({"size": []}),
    "column-missing": pl.DataFrame({"day": [datetime.date(2026, 1, 2)]}),
    "wrong-type": pl.DataFrame({"day": ["2026-01-02"], "size": [1]}),
    "blank": pl.DataFrame({"day": [None], "size": [1]}),
    "not-finite": pl.DataFrame({"size": [math.inf]}),
    "too-deep": pl.DataFrame({"size": [_deep(21)]}),
    "dates-in-a-list": pl.DataFrame({"size": [[datetime.date(2026, 1, 2)]]}),
    "objects": pl.DataFrame({"size": pl.Series([object()], dtype=pl.Object)}),
}


@pytest.mark.parametrize("row", [Any, Dated], ids=["bare", "declared"])
@pytest.mark.parametrize("frame", _FRAMES.values(), ids=_FRAMES)
@pytest.mark.parametrize("many", [list, Series], ids=["list", "series"])
def test_a_frame_in_a_list_of_tables_is_checked_as_one_given_alone(
    frame: pl.DataFrame, row: Any, many: Any
):
    def outcome(value: Any, input_type: Any) -> Any:
        try:
            return _given(value, input_type)
        except InvalidCallError as refused:
            errors = refused.problems[0].ctx["errors"]
            return [(error["type"], error["msg"], error.get("ctx")) for error in errors]

    alone = outcome(frame, Table[row])
    inside = outcome([frame, frame], many[Table[row]])
    if isinstance(alone, pl.DataFrame):
        assert [each.equals(alone) and each.schema == alone.schema for each in inside] == [True] * 2
    else:
        assert inside == alone * 2


def test_a_frame_stands_for_a_table_at_any_depth_and_beside_rows():
    frame = pl.DataFrame({"a": [1]})
    given = {"x": [frame, [{"a": 1}]], "y": []}
    taken = _given(given, dict[str, list[Table]])
    assert [each.equals(frame) for each in taken["x"]] == [True, True]
    assert taken["y"] == []


@pytest.mark.parametrize(
    ("given", "input_type"),
    [
        ([pl.DataFrame({"a": [1]}), 1], tuple[Any, Table]),
        ((pl.DataFrame({"a": [1]}), [{"a": 1}]), tuple[Any, Table]),
        ((pl.DataFrame({"a": [1]}), [{"a": 1}]), tuple[str, Table]),
        ((pl.DataFrame({"a": [1]}), pl.DataFrame({"a": [1]})), tuple[dict[str, Any], Table]),
        ([pl.DataFrame({"a": [1]})], list[Priced]),
    ],
    ids=["any-and-another-fault", "any", "str", "dict", "rows-of-a-list"],
)
def test_a_frame_where_the_type_has_no_table_is_refused_though_it_has_one_elsewhere(
    given: Any, input_type: Any
):
    with pytest.raises(InvalidCallError) as refused:
        _given(given, input_type)

    (problem,) = refused.value.problems
    errors = [(error["type"], error["loc"]) for error in problem.ctx["errors"]]
    assert (problem.type, errors) == ("invalid_input", [("no_json_form", [])])


@host_type("checked_box", title="Checked box")
class CheckedBox(BaseModel, frozen=True):
    model_config = ConfigDict(**JSON_CONFIG)
    table: Table

    @model_validator(mode="before")
    @classmethod
    def _check(cls, value: Any) -> Any:
        _CHECKED.append(value)
        return value


@host_type("built_box", title="Built box")
class BuiltBox(BaseModel, frozen=True):
    model_config = ConfigDict(**JSON_CONFIG)
    table: Table

    def __init__(self, **fields: Any) -> None:
        _CHECKED.append(fields)
        super().__init__(**fields)


@host_type("branch_box", title="Branch box")
class BranchBox(BaseModel, frozen=True):
    model_config = ConfigDict(**JSON_CONFIG)
    table: Table | None = None
    inside: "list[BranchBox]" = []


class TableField(TypedDict):
    table: Table


@host_type("items_box", title="Items box")
class ItemsBox(RootModel[list[Table]], frozen=True):
    model_config = ConfigDict(**JSON_CONFIG)

    def __iter__(self) -> Any:
        return iter(self.root)


@host_type("finished_box", title="Finished box")
@dataclass(frozen=True)
class FinishedBox:
    table: Table
    other: Any = None

    def __post_init__(self) -> None:
        _CHECKED.append(self.other)


@host_type("pydantic_finished_box", title="Finished box")
@pydantic_dataclass(frozen=True, config=ConfigDict(**JSON_CONFIG))
class PydanticFinishedBox:
    table: Table

    def __post_init__(self) -> None:
        _CHECKED.append(self.table)


@host_type("derived_box", title="Derived box")
class DerivedBox(BaseModel, frozen=True):
    model_config = ConfigDict(**JSON_CONFIG)
    other: Any = None
    seen: str = Field(default_factory=lambda fields: _check(fields, str))
    table: Table


@host_type("grade_or_low", title="Grade")
class Grade(Enum):
    LOW = "low"

    @classmethod
    def _missing_(cls, value: object) -> "Grade":
        return _check(value, lambda _: cls.LOW)


@host_type("computed_box", title="Computed box")
class ComputedBox(BaseModel, frozen=True):
    other: Any = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def shown(self) -> str:
        return _check(self.other, str)


@host_type("leaving_out_box", title="Leaving out box")
class LeavingOutBox(BaseModel, frozen=True):
    other: Any = Field(default=None, exclude_if=lambda value: _check(value, lambda _: False))


class PairFields(NamedTuple):
    table: Table
    other: Any


@host_type("own_new", title="Own new")
class OwnNew(PairFields):
    def __new__(cls, table: Any, other: Any) -> "OwnNew":
        _CHECKED.append(other)
        return super().__new__(cls, table, other)


class Sized(TypedDict):
    size: int


#: What the functions below were given.
_CHECKED: list[Any] = []


def _check(value: Any, read: Callable[[Any], Any] = lambda value: value) -> Any:
    _CHECKED.append(value)
    return read(value)


_ROWS = [{"a": 1}]
_FRAME = pl.DataFrame(_ROWS)
_AS_TEXT = lambda value: _check(value, str)  # noqa: E731

#: Types that run a function outside their tables, each with a value that has a frame in it.
_WITH_A_FUNCTION = {
    "before": (list[Annotated[Table, BeforeValidator(_check)]], [_FRAME]),
    "wrap": (
        list[Annotated[Table, WrapValidator(lambda value, read: _check(value, read))]],
        [_FRAME],
    ),
    "after": (Annotated[list[Table], AfterValidator(_check)], [_FRAME]),
    "series": (Series[Annotated[Table, BeforeValidator(_check)]], [_FRAME]),
    "around-a-tree": (
        Annotated[BranchBox, BeforeValidator(_check)],
        {"inside": [{"table": _FRAME}]},
    ),
    "model": (CheckedBox, {"table": _FRAME}),
    "own-init": (BuiltBox, {"table": _FRAME}),
    "post-init": (FinishedBox, {"table": _FRAME, "other": _FRAME}),
    "default-from-fields": (DerivedBox, {"table": _FRAME, "other": _FRAME}),
    "own-new": (OwnNew, (_FRAME, _FRAME)),
    "missing-enum-member": (tuple[Grade, Table], (_FRAME, _FRAME)),
    "picks-a-member": (
        Annotated[
            Annotated[TableField, Tag("table")] | Annotated[int, Tag("int")],
            Discriminator(lambda value: _check(value, lambda _: "table")),
        ],
        {"table": _FRAME},
    ),
    "pipeline": (
        list[Annotated[Table, validate_as(Any).transform(_check).validate_as(Table)]],
        [_FRAME],
    ),
    "other-member": (list[Table[Sized] | Annotated[str, BeforeValidator(_AS_TEXT)]], [_FRAME]),
    "other-member-plain": (list[Table[Sized] | Annotated[str, PlainValidator(_AS_TEXT)]], [_FRAME]),
    "other-member-of-series": (
        Series[Table[Sized] | Annotated[str, BeforeValidator(_AS_TEXT)]],
        [_FRAME],
    ),
    "other-member-of-dict": (
        dict[str, Table[Sized] | Annotated[str, BeforeValidator(_AS_TEXT)]],
        {"x": _FRAME},
    ),
    "beside-the-list": (
        list[Table[Sized]] | Annotated[str, BeforeValidator(_AS_TEXT)],
        [_FRAME],
    ),
    "beside-before": (tuple[Annotated[Any, BeforeValidator(_check)], Table], (_FRAME, _FRAME)),
    "written-for-its-choices": (
        tuple[Annotated[str, PlainSerializer(_check), Param(choices=["a"])], Table],
        ("a", _FRAME),
    ),
    "computed-for-its-choices": (
        tuple[Annotated[ComputedBox, Param(choices=[{"other": "a"}])], Table],
        ({"other": "a"}, _FRAME),
    ),
    "left-out-for-its-choices": (
        tuple[Annotated[LeavingOutBox, Param(choices=[{"other": "a"}])], Table],
        ({"other": "a"}, _FRAME),
    ),
    "beside-after": (tuple[Annotated[Any, AfterValidator(_check)], Table], (_FRAME, _FRAME)),
}


@pytest.mark.parametrize(
    ("input_type", "given"), _WITH_A_FUNCTION.values(), ids=_WITH_A_FUNCTION.keys()
)
def test_a_type_that_runs_a_function_outside_its_tables_takes_no_frame_inside_a_value(
    input_type: Any, given: Any
):
    """The function would be given what stands for the frame in the value's JSON."""
    graph = _asking(input_type)
    waiting = (run := graph.run_sync({"text": "x"})).waiting[0]
    _CHECKED.clear()
    for refuse in (
        lambda: _given(given, input_type),
        lambda: run.answer(waiting, given),
        lambda: graph.answers_as_json({waiting.id: given}),
    ):
        with pytest.raises(InvalidCallError) as refused:
            refuse()
        errors = refused.value.problems[0].ctx["errors"]
        assert [error["type"] for error in errors] == ["no_json_form"]
    # A refusal's advice may be worked out by checking a frame alone, which is given as it is. Compiling asks whether an
    # item takes None.
    assert all(isinstance(value, pl.DataFrame | str | None) for value in _CHECKED)


def _asking(output_type: Any) -> Graph[None]:
    """A graph of one node that asks for its output, of ``output_type``."""

    def ask(text: str) -> output_type:  # type: ignore[valid-type]
        raise Ask("Which?")

    definition = node("ask", title="Ask", description="For a test.", asks=True)(ask)
    return Graph.compile(make_graph(definition), registry_of(definition))


@pytest.mark.parametrize(
    ("input_type", "given"),
    [
        (list[Table[Sized] | Any], [_FRAME]),
        (list[OnErrorOmit[Table[Sized]]], [_FRAME]),
        (list[OnErrorOmit[Table[Sized]]], [pl.DataFrame({"size": [1]}), _FRAME]),
        (TableField, {"table": _FRAME, "left_out": _FRAME}),
    ],
    ids=["any-takes-it", "left-out", "one-left-out", "extra-key"],
)
def test_a_frame_that_is_not_in_the_value_as_a_table_refuses_the_value(input_type: Any, given: Any):
    graph = _asking(input_type)
    waiting = graph.run_sync({"text": "x"}).waiting[0]
    for refuse in (
        lambda: _given(given, input_type),
        lambda: graph.answers_as_json({waiting.id: given}),
    ):
        with pytest.raises(InvalidCallError) as refused:
            refuse()
        errors = refused.value.problems[0].ctx["errors"]
        assert [error["type"] for error in errors] == ["no_json_form"]


class _OrAnyObject:
    """Reads an object with the type it is on and a ``size``, or else any object, with none of its fields."""

    def __get_pydantic_core_schema__(self, source: Any, handler: Any) -> Any:
        exact = core_schema.typed_dict_schema(
            {
                "table": core_schema.typed_dict_field(handler(source)),
                "size": core_schema.typed_dict_field(core_schema.int_schema(), required=True),
            }
        )
        loose = core_schema.typed_dict_schema({}, extra_behavior="ignore")
        return core_schema.union_schema([exact, loose], mode="left_to_right")


def test_a_frame_a_table_read_in_a_member_of_a_union_that_lost_refuses_the_value():
    with pytest.raises(InvalidCallError) as refused:
        _given([{"table": _FRAME}], list[Annotated[Table, _OrAnyObject()]])
    assert refused.value.problems[0].ctx["errors"][0]["type"] == "no_json_form"


@pytest.mark.parametrize(
    ("input_type", "around"),
    [
        (Sequence[Table], lambda t: [t]),
        (Mapping[str, Table], lambda t: {"x": t}),
        (tuple[Annotated[int, Param(choices=[1])], Table | None], lambda t: (1, t)),
        (BranchBox, lambda t: {"inside": [{"table": t}]}),
        (ItemsBox, lambda t: [t]),
        (Annotated[Series[Table], Param(min_length=1)], lambda t: [t]),
        (list[Annotated[Table, Param(min_length=1)]], lambda t: [t]),
    ],
    ids=["sequence", "mapping", "tuple", "tree", "root-model-of-items", "limit", "limit-inside"],
)
def test_a_frame_inside_a_value_is_taken_where_the_type_runs_no_function_outside_its_tables(
    input_type: Any, around: Any
):
    assert "i64" in repr(_given(around(_FRAME), input_type))


@pytest.mark.parametrize("input_type", [CheckedBox, BuiltBox, PydanticFinishedBox])
def test_a_run_given_a_pydantic_model_or_dataclass_with_a_function_of_its_own_runs_again(
    input_type: Any,
):
    """The run holds the object itself, and conductor writes it, its table too, by its own class."""

    @node("height", title="Height", description="For a test.")
    def height(box: input_type) -> int:  # type: ignore[valid-type]
        return box.table.height

    run = Graph.compile(make_graph(height), registry_of(height)).run_sync({"box": {"table": _ROWS}})
    assert run.again_sync(forget=["height"]).outputs == {"result": 1}


def test_a_run_given_rows_under_a_function_outside_their_table_runs_again_only_with_the_rows_given_anew():
    """The run holds the table as a frame, which the type takes no more inside a value."""

    @node("heights", title="Heights", description="For a test.")
    def heights(tables: list[Annotated[Table, BeforeValidator(_check)]]) -> int:
        return sum(each.height for each in tables)

    run = Graph.compile(make_graph(heights), registry_of(heights)).run_sync({"tables": [_ROWS]})

    with pytest.raises(InvalidCallError) as refused:
        run.again_sync()
    assert refused.value.problems[0].ctx["errors"][0]["type"] == "no_json_form"
    assert run.again_sync({"tables": [_ROWS]}).outputs == {"result": 1}


@pytest.mark.parametrize(
    ("input_type", "around", "code"),
    [
        (Annotated[list[Table], Param(max_length=1)], lambda t: [t, t, t], "too_long"),
        (list[Table], lambda t: {"table": t}, "list_type"),
        (tuple[int, Table], lambda t: ("x", t), "int_type"),
        (tuple[int, Table], lambda t: (t, t), "no_json_form"),
    ],
    ids=["too-long", "no-list", "beside-it", "in-place-of-a-number"],
)
def test_a_value_refused_before_its_table_is_read_says_what_was_wrong(
    input_type: Any, around: Any, code: str
):
    with pytest.raises(InvalidCallError) as refused:
        _given(around(_FRAME), input_type)

    assert [error["type"] for error in refused.value.problems[0].ctx["errors"]] == [code]


def test_a_frame_inside_a_constant_or_a_default_of_a_record_is_refused_as_one_alone_is():
    """A record holds JSON, and ``make_graph`` writes it before any type is known."""
    frame = pl.DataFrame({"a": [1]})
    for door in ("constant", "default"):
        for given, input_type in ((frame, Table), ([frame], list[Table])):
            with pytest.raises(InvalidCallError) as refused:
                _given(given, input_type, door)
            assert refused.value.problems[0].ctx["errors"][0]["type"] == "no_json_form"


def test_a_list_of_frames_answers_a_question_at_once_and_queued():
    @node("tables", title="Tables", description="For a test.", asks=True)
    def tables(text: str) -> Series[Table[Dated]]:
        raise Ask("Which tables?")

    @node("sizes", title="Sizes", description="For a test.")
    def sizes(rows: Table[Dated]) -> int:
        return int(rows["size"].sum())

    graph = Graph.compile(make_graph(tables, sizes), registry_of(tables, sizes))
    run = graph.run_sync({"text": "x"})
    (waiting,) = run.waiting
    day = datetime.date(2026, 1, 2)
    answer = [pl.DataFrame({"day": [day, day], "size": [1, 2]}), pl.DataFrame({"size": []})]

    assert run.answer(waiting, answer).resume_sync().outputs == {"result": [3, 0]}
    queued = json.loads(json.dumps(graph.answers_as_json({waiting.id: answer})))
    assert run.answer(queued).resume_sync().results["tables"]["result"][0].equals(answer[0])
    wrong = [answer[0].drop("day")]
    types = []
    for refuse in (
        lambda: run.answer(waiting, wrong),
        lambda: graph.answers_as_json({waiting.id: wrong}),
    ):
        with pytest.raises(InvalidCallError) as refused:
            refuse()
        types.append([error["type"] for error in refused.value.problems[0].ctx["errors"]])
    assert types == [["column_missing"]] * 2


def test_a_list_of_frames_is_a_nodes_own_default():
    frame = pl.DataFrame({"a": [1]})

    def count(tables: list[Table] = [frame]) -> int:  # noqa: B006
        return sum(each.height for each in tables)

    definition = node("count", title="Count", description="For a test.")(count)
    graph = Graph.compile(make_graph(definition), registry_of(definition))
    assert graph.run_sync().outputs == {"result": 1}


def test_a_run_given_tables_under_a_limit_runs_again():
    @node("many", title="Many", description="For a test.")
    def many(tables: Annotated[Series[Table], Param(min_length=1)]) -> int:
        return len(tables)

    run = Graph.compile(make_graph(many), registry_of(many)).run_sync({"tables": [_ROWS]})
    assert run.again_sync().outputs == {"result": 1}


def test_a_run_given_tables_runs_again_and_moves_to_an_edited_graph():
    @node("heights", title="Heights", description="For a test.")
    def heights(tables: Series[Table], mark: str = "!") -> str:
        return f"{[each.height for each in tables]}{mark}"

    def graph(mark: str) -> Graph[None]:
        return Graph.compile(
            make_graph(heights, defaults={"heights.tables": [[{"a": 1}]], "heights.mark": mark}),
            registry_of(heights),
        )

    for given, shown in (({}, "[1]"), ({"tables": [[{"a": 1}], [{"b": 1}, {"b": 2}]]}, "[1, 2]")):
        run = graph("!").run_sync(given)
        for kept in (run, Run.from_json(run.to_json(), run.graph)):
            assert kept.again_sync({"mark": "?"}).outputs == {"result": f"{shown}?"}
            moved = Run(graph("#"), kept.inputs, previous=kept)
            assert moved.resume_sync().outputs == {"result": f"{shown}#"}
