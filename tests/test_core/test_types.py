"""Tests that a type means the same thing wherever conductor reads it.

The same type hint can turn up in many places: on an edge, inside a list, under a limit, in a person's answer. Each
test picks one place where a hint could be read two ways, and checks that it is read only one way.
"""

import datetime
import functools
import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum, IntEnum
from ipaddress import IPv4Address
from pathlib import Path
from typing import Annotated, Any, Dict, Literal, NotRequired, Tuple, TypedDict  # noqa: UP035
from uuid import UUID

import polars as pl
import pytest
from annotated_types import Ge, LowerCase, Predicate, Timezone, Unit
from conductor import (
    Ask,
    Choice,
    Graph,
    InvalidCallError,
    NodeDeclarationError,
    Param,
    Run,
    Series,
    Table,
    host_type,
    make_graph,
    node,
)
from conductor.widgets import Textarea, Widget
from pydantic import (
    AfterValidator,
    AllowInfNan,
    BaseModel,
    ConfigDict,
    Discriminator,
    FailFast,
    Field,
    GetCoreSchemaHandler,
    JsonValue,
    PlainValidator,
    Strict,
    StringConstraints,
    conbytes,
    condate,
    condecimal,
    confloat,
    conint,
    conlist,
    constr,
    model_validator,
    with_config,
)
from pydantic_core import CoreSchema, core_schema
from typing_extensions import ReadOnly

from tests.test_core.nodes import registry_of


@host_type("text", title="Text")
class Text(str):
    """A host's own text, which says itself how pydantic reads it: as a ``str``, then made a ``Text``."""

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        return core_schema.no_info_after_validator_function(cls, handler(str))


@host_type("money", title="Money")
class Money(BaseModel, frozen=True):
    """A host's own record."""

    amount: float = 0


def _run(definition: Any, *more: Any, edges: list[list[str]] | None = None, **values: Any) -> Any:
    """Runs a small graph to its end, and returns the run.

    ``definition`` is the node ``q``, with ``values`` as its constants. Each of ``more`` is a node named by its id.
    The outputs of ``q`` are the graph's outputs.
    """
    nodes: dict[str, Any] = {
        "q": {
            "node": definition.id,
            "inputs": {name: {"constant": value} for name, value in values.items()},
        },
        **{other.id: {"node": other.id} for other in more},
    }
    for source, target in edges or []:
        (source_node, output), (target_node, name) = source.split("."), target.split(".")
        nodes[target_node]["inputs"][name] = {"sources": [{"node": source_node, "output": output}]}
    outputs = {
        port.name: {"node": "q", "output": port.name}
        for port in definition.describe().outputs.values()
    }
    graph = Graph.compile(
        {"nodes": nodes, "outputs": outputs},
        registry_of(definition, *more),
    )
    assert not graph.problems, graph.problems
    return graph.run_sync().resume_sync()


def test_an_answer_to_a_series_of_dates_is_read_from_its_json() -> None:
    @node("days", title="Days", description="For a test.", asks=True)
    def days() -> Series[datetime.date]:
        raise Ask("Which days?")

    run = _run(days)
    assert run.with_answers("q", ["2026-01-01"]).resume_sync().outputs == {
        "result": [datetime.date(2026, 1, 1)]
    }


def test_a_limit_on_a_hosts_text_refuses_a_constant_over_it() -> None:
    @node("short", title="Short", description="For a test.")
    def short(text: Annotated[Text, Param(max_length=3)]) -> str:
        return text

    graph = Graph.compile(
        make_graph(("q", short), constants={"q.text": "too long"}),
        registry_of(short),
    )
    assert [problem.type for problem in graph.problems] == ["invalid_value"]


def test_a_list_of_a_hosts_text_is_a_type_like_any_other() -> None:
    @node("texts", title="Texts", description="For a test.")
    def texts(items: list[Text]) -> int:
        return sum(type(item) is Text for item in items)

    assert _run(texts, items=["a", "b"]).outputs == {"result": 2}


def test_a_model_output_cannot_be_wired_into_a_json_value_input() -> None:
    @node("money", title="Money", description="For a test.")
    def money() -> Money:
        return Money()

    @node("json", title="JSON", description="For a test.")
    def json(value: JsonValue) -> str:
        return str(value)

    graph = Graph.compile(
        make_graph(("m", money), ("j", json)),
        registry_of(money, json),
    )
    assert [problem.type for problem in graph.problems] == ["type_mismatch"]


def test_a_hosts_own_method_named_accepts_is_nothing_to_conductor() -> None:
    @host_type("offer", title="Offer")
    class Offer(BaseModel, frozen=True):
        price: float = 0

        def accepts(self, counter: float) -> bool:
            return counter >= self.price

    @node("money", title="Money", description="For a test.")
    def money() -> Money:
        return Money()

    @node("take", title="Take", description="For a test.")
    def take(offer: Offer) -> Offer:
        return offer

    registry = registry_of(money, take)
    registry.describe()
    graph = Graph.compile(
        make_graph(("m", money), ("t", take)),
        registry,
    )
    assert [problem.type for problem in graph.problems] == ["type_mismatch"]


def test_a_bug_in_a_hosts_schema_hook_is_raised_as_itself() -> None:
    with pytest.raises(AttributeError, match="no_such_helper"):

        @host_type("buggy", title="Buggy")
        class Buggy:
            @classmethod
            def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> Any:
                return cls.no_such_helper()  # type: ignore[attr-defined]


def test_a_widget_with_no_json_form_is_a_declaration_problem_naming_the_field() -> None:
    class Catalogue:
        pass

    class Picker(Widget):
        type: Literal["picker"] = "picker"
        source: Any = None

    def pick(value: Annotated[str, Param(widget=Picker(source=Catalogue()))]) -> str:
        return value

    with pytest.raises(
        NodeDeclarationError,
        match=r"^pick \(version 1\)\.value: the widget Picker has a value that can't be written as JSON",
    ) as raised:
        node("pick", title="Pick", description="For a test.")(pick)
    assert [(p.type, p.loc, p.ctx["widget"]) for p in raised.value.problems] == [
        ("widget_without_json_form", ("pick", "value"), "Picker")
    ]


def test_a_yes_or_no_is_no_number_inside_a_list_either() -> None:
    @node("total", title="Total", description="For a test.")
    def total(numbers: list[int]) -> int:
        return sum(numbers)

    graph = Graph.compile(
        make_graph(("q", total), constants={"q.numbers": [True]}),
        registry_of(total),
    )
    assert [problem.type for problem in graph.problems] == ["invalid_value"]


def test_a_list_of_whole_numbers_can_be_wired_into_a_list_of_numbers_but_never_a_list_of_texts() -> (
    None
):
    @node("ints", title="Ints", description="For a test.")
    def ints() -> list[int]:
        return [1, 2]

    @node("mean", title="Mean", description="For a test.")
    def mean(numbers: list[float]) -> float:
        return sum(numbers) / len(numbers)

    @node("words", title="Words", description="For a test.")
    def words(texts: list[str]) -> int:
        return len(texts)

    assert _run(mean, ints, edges=[["ints.result", "q.numbers"]]).outputs == {"result": 1.5}
    graph = Graph.compile(
        {
            "nodes": {
                "i": {"node": "ints"},
                "w": {
                    "node": "words",
                    "inputs": {"texts": {"sources": [{"node": "i", "output": "result"}]}},
                },
            }
        },
        registry_of(ints, words),
    )
    assert [problem.type for problem in graph.problems] == ["type_mismatch"]


@pytest.mark.parametrize(
    "takes",
    [tuple[str, ...], int | list[str], list[str] | None],
    ids=["tuple", "a union with a list", "an optional list"],
)
def test_a_list_into_an_input_that_takes_a_list_is_the_plain_mismatch_as_a_call_agrees(
    takes: Any,
) -> None:
    """An input takes no list only when every option of its type refuses one as a whole. Compiling and a call read
    that one rule: such an edge is plain ``type_mismatch``, never the advice to split the list, and a list given
    to the input as a graph input is never ``invalid_input_list_for_one_value``."""

    @node("ints", title="Ints", description="For a test.")
    def ints() -> list[int]:
        return [1, 2]

    registry = registry_of(ints)

    def taking(x: Any) -> int:
        return 1

    taking.__annotations__ = {"x": takes, "return": int}
    registry.add(node("takes", title="Takes", description="For a test.")(taking))
    wired = Graph.compile(
        {
            "nodes": {
                "i": {"node": "ints"},
                "t": {
                    "node": "takes",
                    "inputs": {"x": {"sources": [{"node": "i", "output": "result"}]}},
                },
            }
        },
        registry,
    )
    assert [problem.type for problem in wired.problems] == ["type_mismatch"]
    given = Graph.compile(
        {
            "inputs": {"x": {}},
            "nodes": {"t": {"node": "takes", "inputs": {"x": {"graph_input": "x"}}}},
            "outputs": {"result": {"node": "t", "output": "result"}},
        },
        registry,
    )
    with pytest.raises(InvalidCallError) as refused:
        given.run_sync({"x": [1, 2]})  # refused for its items, not as a list
    assert [p.type for p in refused.value.problems] == ["invalid_input"]


def test_a_pydantic_type_keeps_the_limits_it_has() -> None:
    from annotated_types import Gt
    from pydantic import PositiveInt, constr

    @node("count", title="Count", description="For a test.")
    def count(
        times: PositiveInt, least: Annotated[int, Gt(1)] = 2, word: constr(min_length=1) = "a"
    ) -> str:  # type: ignore[valid-type]
        return word * times * least

    for wrong in ({"times": 0}, {"times": 1, "least": 1}, {"times": 1, "word": ""}):
        graph = Graph.compile(
            {
                "nodes": {
                    "q": {
                        "node": "count",
                        "inputs": {name: {"constant": value} for name, value in wrong.items()},
                    }
                }
            },
            registry_of(count),
        )
        assert [problem.type for problem in graph.problems] == ["invalid_value"], wrong
    assert _run(count, times=3).outputs == {"result": "aaaaaa"}


_LIMIT = Field(ge=0)


class _FieldRow(TypedDict):
    times: Annotated[int, _LIMIT]


class _ParamRow(TypedDict):
    times: Annotated[int, Param(ge=0)]


@pytest.mark.parametrize(
    ("field", "param"),
    [
        (Annotated[int, _LIMIT], Annotated[int, Param(ge=0)]),
        (Annotated[int, Field(..., gt=0)], Annotated[int, Param(gt=0)]),
        (Annotated[int, _LIMIT] | None, Annotated[int, Param(ge=0)] | None),
        (Annotated[int, _LIMIT] | str, Annotated[int, Param(ge=0)] | str),
        (Series[Annotated[int, _LIMIT]], Series[Annotated[int, Param(ge=0)]]),
        (Annotated[Series[int], _LIMIT], Annotated[Series[int], Param(ge=0)]),
        (list[Annotated[int, _LIMIT]], list[Annotated[int, Param(ge=0)]]),
        (dict[str, Annotated[int, _LIMIT]], dict[str, Annotated[int, Param(ge=0)]]),
        (Table[_FieldRow], Table[_ParamRow]),
        (
            Annotated[float, Field(title="Share", description="Of the whole.", ge=0, lt=1)],
            Annotated[float, Param(title="Share", description="Of the whole.", ge=0, lt=1)],
        ),
        (
            Annotated[str, Field(min_length=1, max_length=3, pattern="^a")],
            Annotated[str, Param(min_length=1, max_length=3, pattern="^a")],
        ),
        (Annotated[int, Field(multiple_of=5)], Annotated[int, Param(multiple_of=5)]),
        (
            Table[TypedDict("Row", {"a": Annotated[int, Field(title="A", description="B")]})],
            Table[TypedDict("Row", {"a": Annotated[int, Param(title="A", description="B")]})],
        ),
        (
            Table[TypedDict("Row", {"a": Annotated[date, Field(title="A", ge=date(2026, 1, 1))]})],
            Table[TypedDict("Row", {"a": Annotated[date, Param(title="A", ge=date(2026, 1, 1))]})],
        ),
    ],
    ids=[
        "alone",
        "required",
        "optional",
        "on-a-member",
        "in-a-series",
        "on-a-series",
        "in-a-list",
        "in-a-dict",
        "a-column",
        "with-texts",
        "of-a-text",
        "a-step",
        "texts-on-a-column",
        "a-bound-on-a-column",
    ],
)
def test_pydantics_field_in_a_hint_is_read_as_the_param_with_the_same_arguments(
    field: Any, param: Any
) -> None:
    """On an input and on an output, at any depth, so an editor is shown the same for both."""

    def described(hint: Any) -> list[Any]:
        definition = node("count")(_returning_its_input(hint))
        returned = node("count")(_returning(hint))
        return [*definition.describe().inputs.values(), *returned.describe().outputs.values()]

    assert described(field) == described(param)


def test_a_limit_of_a_field_is_checked_on_each_value() -> None:
    @node("repeat")
    def repeat(text: str, times: Annotated[int, Field(gt=0, le=3)] = 1) -> str:
        return text * times

    graph = Graph.compile(make_graph(repeat, inputs={"times": "repeat.times"}), registry_of(repeat))

    assert graph.run_sync({"text": "a", "times": 3}).outputs == {"result": "aaa"}
    with pytest.raises(InvalidCallError) as refused:
        graph.run_sync({"text": "a", "times": 4})
    assert [problem.type for problem in refused.value.problems] == ["invalid_input"]


def test_of_a_field_and_a_param_on_one_hint_the_last_wins_argument_by_argument() -> None:
    def titled(
        count: Annotated[int, Field(title="A", ge=1), Param(title="B", constant_only=True)] = 1,
    ) -> str:
        return ""

    def untitled(count: Annotated[Annotated[int, Param(title="A", ge=1)], Field(ge=0)] = 1) -> str:
        return ""

    (one,), (other,) = (node("x")(each).describe().inputs.values() for each in (titled, untitled))

    assert (one.title, one.constant_only, one.json_schema["minimum"]) == ("B", True, 1)
    assert (other.title, other.json_schema["minimum"]) == ("A", 0)


@pytest.mark.parametrize(
    ("hint", "refused"),
    [
        (Annotated[float, Field(allow_inf_nan=False)], math.inf),
        (Annotated[Decimal, Field(max_digits=3, decimal_places=1)], "1.25"),
        (Annotated[Decimal, Field(max_digits=2, ge=1)], "125"),
    ],
    ids=["finite", "digits", "beside-a-limit"],
)
def test_what_else_a_field_checks_is_pydantics_as_other_metadata_is(
    hint: Any, refused: Any
) -> None:
    @node("give")
    def give(value: Any) -> Any:
        return refused

    take = node("take")(_returning_its_input(hint))
    graph = Graph.compile(
        make_graph(give, take, edges=[("give.result", "take.value")], constants={"give.value": 0}),
        registry_of(give, take),
    )

    assert graph.run_sync().cause.type == "invalid_edge_value"


def test_a_field_that_tells_a_union_apart_is_read_as_the_discriminator() -> None:
    pet = node("pet")(
        _returning_its_input(Annotated[_Tabby | _Siamese, Field(discriminator="kind")])
    )
    assert _run(pet, value={"kind": "siamese"}).outputs == {"result": "kind='siamese'"}


class _NamedRow(TypedDict):
    times: Annotated[int, Field(alias="n")]


@pytest.mark.parametrize(
    ("hint", "arguments"),
    [
        (Annotated[int, Field(alias="n", ge=0)], ["alias"]),
        (Annotated[int, Field(validation_alias="n")], ["validation_alias"]),
        (Annotated[int, Field(exclude=True, frozen=True)], ["exclude", "frozen"]),
        (Annotated[int, Field(default=3)], ["default"]),
        (Annotated[int | None, Field(default=None)], ["default"]),
        (Annotated[list[int], Field(default_factory=list)], ["default_factory"]),
        (
            Annotated[int, Field(examples=[1], json_schema_extra={"a": 1})],
            ["examples", "json_schema_extra"],
        ),
        (list[Annotated[int, Field(repr=False)]], ["repr"]),
        (Table[_NamedRow], ["alias"]),
        (_NamedRow, ["alias"]),
    ],
)
def test_an_argument_of_a_field_that_is_for_a_models_field_is_refused_by_name(
    hint: Any, arguments: list[str]
) -> None:
    for function in (_returning_its_input(hint), _returning(hint)):
        with pytest.raises(NodeDeclarationError) as raised:
            node("count")(function)
        (problem,) = raised.value.problems
        assert (problem.type, problem.ctx) == (
            "field_argument_not_supported",
            {"arguments": arguments},
        )
        assert f"Field is given {', '.join(arguments)}," in problem.msg


@host_type("degrees", title="Degrees")
class _Degrees(float):
    pass


def _in_a_row(hint: Any) -> Any:
    return TypedDict("Row", {"part": hint})  # type: ignore[misc]


@pytest.mark.parametrize("held", [lambda h: h, _in_a_row, lambda h: Table[_in_a_row(h)]])
@pytest.mark.parametrize(
    ("hint", "check"),
    [
        (Annotated[int, Field(max_digits=2)], "max_digits"),
        (Annotated[float, Field(decimal_places=2)], "decimal_places"),
        (Annotated[str, Field(allow_inf_nan=False)], "allow_inf_nan"),
        (Annotated[int, Field(max_digits=2, pattern="^1")], "max_digits"),
        (Annotated[str, AllowInfNan(False)], "allow_inf_nan"),
        (Annotated[str, Ge(0)], "ge"),
    ],
)
def test_a_check_of_pydantics_that_doesnt_fit_its_type_is_refused_where_the_node_is_declared(
    hint: Any, check: str, held: Any
) -> None:
    """Pydantic builds these, and then refuses every value or checks nothing."""
    with pytest.raises(NodeDeclarationError) as raised:
        node("count")(_returning_its_input(held(hint)))
    (problem,) = raised.value.problems
    assert problem.type == "param_limit_not_supported"
    assert check in problem.ctx["unknown_limits"]


@pytest.mark.parametrize(
    "hint",
    [
        Annotated[int | str, Field(union_mode="left_to_right")],
        Annotated[list[int], Field(fail_fast=True)],
        Annotated[Decimal, Field(max_digits=3)],
        Annotated[float, AfterValidator(abs), AllowInfNan(False)],
        Annotated[_Degrees, AllowInfNan(False)],
        Annotated[int, Strict()],
        Annotated[int, Field(strict=True)] | None,
        list[JsonValue],
    ],
)
def test_a_check_of_pydantics_that_fits_its_type_is_taken(hint: Any) -> None:
    node("count")(_returning_its_input(hint))
    node("count")(_returning_its_input(_in_a_row(hint)))


_LIMITS_OF_A_NUMBER = [{"strict": True}, *({k: 1} for k in ("gt", "ge", "lt", "le", "multiple_of"))]


@pytest.mark.parametrize("held", [lambda h: h, _in_a_row, lambda h: list[h], lambda h: h | None])
@pytest.mark.parametrize(
    ("made", "arguments"),
    [
        (made, one)
        for made, arguments in [
            (conint, _LIMITS_OF_A_NUMBER),
            (confloat, [*_LIMITS_OF_A_NUMBER, {"allow_inf_nan": False}]),
            (
                condecimal,
                [
                    *_LIMITS_OF_A_NUMBER,
                    {"max_digits": 5},
                    {"decimal_places": 2},
                    {"max_digits": 5, "decimal_places": 2},
                    {"allow_inf_nan": False},
                ],
            ),
            (
                constr,
                [
                    {"strict": True},
                    {"strip_whitespace": True},
                    {"to_upper": True},
                    {"to_lower": True},
                    {"min_length": 1},
                    {"max_length": 5},
                    {"pattern": "^a"},
                ],
            ),
            (conbytes, [{"strict": True}, {"min_length": 1}, {"max_length": 5}]),
            (functools.partial(conlist, int), [{"min_length": 1}, {"max_length": 5}]),
            (
                condate,
                [{"strict": True}, *({k: date(2026, 1, 1)} for k in ("gt", "ge", "lt", "le"))],
            ),
        ]
        for one in [{}, *arguments]
    ],
)
def test_a_constrained_type_of_pydantics_is_taken_with_any_of_its_arguments(
    made: Any, arguments: dict[str, Any], held: Any
) -> None:
    """``condecimal(gt=0)`` keeps ``max_digits=None`` in its hint, which is no limit."""
    node("count")(_returning_its_input(held(made(**arguments))))


class _Cat(BaseModel, frozen=True):
    kind: Literal["cat"]


class _Kitten(BaseModel, frozen=True):
    kind: Literal["cat"]


class _Dog(BaseModel, frozen=True):
    kind: Literal["dog"]


@pytest.mark.parametrize("held", [lambda h: h, lambda h: list[h], _in_a_row])
@pytest.mark.parametrize(
    ("hint", "reason"),
    [
        (Annotated[_Cat | _Dog, Field(discriminator="kin")], "'kin'"),
        (Annotated[_Cat | _Kitten, Field(discriminator="kind")], "mapped to multiple choices"),
        (Annotated[_Cat | int, Discriminator("kind")], "'int' is not a valid discriminated union"),
        (Annotated[str, Field(discriminator="kind")], "'str' is not a valid discriminated union"),
        (Annotated[int, FailFast()], "'fail_fast'"),
        (Annotated[int, Field(union_mode="smart")], "'union_mode'"),
        (Annotated[int, Field(allow_inf_nan=True)], "'allow_inf_nan'"),
        (Annotated[float, PlainValidator(float), Strict()], "'strict'"),
    ],
)
def test_what_pydantic_refuses_to_build_is_refused_with_its_reason(
    hint: Any, reason: str, held: Any
) -> None:
    with pytest.raises(NodeDeclarationError) as raised:
        node("count")(_returning_its_input(held(hint)))
    (problem,) = raised.value.problems
    assert problem.type == "type_not_supported"
    assert reason in problem.msg
    assert "errors.pydantic.dev" not in problem.msg


@pytest.mark.parametrize("held", [lambda h: h, lambda h: list[h], _in_a_row])
@pytest.mark.parametrize(
    ("hint", "argument"),
    [
        (Annotated[int, Field(strict=False)], "strict=False"),
        (Annotated[int, Strict(False)], "strict=False"),
        (Annotated[str, StringConstraints(strict=False)], "strict=False"),
        (Annotated[str, Field(coerce_numbers_to_str=True)], "coerce_numbers_to_str=True"),
        (Annotated[int, Field(coerce_numbers_to_str=True)], "coerce_numbers_to_str=True"),
    ],
)
def test_a_hint_that_asks_for_a_value_to_be_converted_is_refused(
    hint: Any, argument: str, held: Any
) -> None:
    with pytest.raises(NodeDeclarationError) as raised:
        node("count")(_returning_its_input(held(hint)))
    (problem,) = raised.value.problems
    assert (problem.type, problem.ctx) == ("lax_reading_in_hint", {"argument": argument})


def test_a_wrong_argument_of_a_field_names_the_field() -> None:
    with pytest.raises(NodeDeclarationError) as raised:
        node("count")(_returning_its_input(Annotated[int, Field(title=" ", ge="a")]))
    (problem,) = raised.value.problems
    assert (problem.type, problem.ctx["declared_with"]) == ("invalid_declaration_argument", "Field")


@pytest.mark.parametrize("written", [Field(gt=0), Field(default=3, gt=0), Param(gt=0)], ids=repr)
def test_a_field_or_a_param_written_as_the_default_is_refused_and_says_to_write_it_in_the_hint(
    written: Any,
) -> None:
    """The function is called directly in a test, and would get the ``Field`` itself for the input left out."""

    def on_an_input(n: int = written) -> int:
        return n

    @dataclass
    class Counted:
        n: int = written

    def on_an_output() -> Counted:
        return Counted()

    for function in (on_an_input, on_an_output):
        with pytest.raises(NodeDeclarationError) as raised:
            node("count")(function)
        (problem,) = raised.value.problems
        assert (problem.type, problem.loc) == ("default_not_a_value", ("count", "n"))
        assert "n: Annotated[int, Field(gt=0)] = 3" in problem.msg


@host_type("tabby", title="Tabby")
class _Tabby(BaseModel, frozen=True):
    kind: Literal["tabby"]


@host_type("siamese", title="Siamese")
class _Siamese(BaseModel, frozen=True):
    kind: Literal["siamese"]


@pytest.mark.parametrize("held_in", ["alone", "a-table", "a-list"])
@pytest.mark.parametrize(
    ("kind", "hint"),
    [
        ("field_argument_not_supported", Annotated[int, Field(alias="n")]),
        ("timezone_in_hint", Annotated[datetime.datetime, Timezone(None)]),
        ("unit_in_hint", Annotated[float, Unit("m")]),
        ("predicate_alias_in_hint", Annotated[str, LowerCase]),
        ("type_not_supported_set", set[int]),
    ],
    ids=[
        "a-pydantic-field",
        "a-timezone",
        "a-unit",
        "a-predicate-alias",
        "a-set",
    ],
)
def test_a_field_of_a_bare_typed_dict_is_held_to_the_rules_a_column_of_a_table_row_is(
    kind: str, hint: Any, held_in: str
) -> None:
    """A hint a node may not write is refused at the same depth in a ``TypedDict`` input as in a table's row."""
    record = TypedDict("Record", {"part": hint})  # type: ignore[misc]
    declared = {"alone": record, "a-table": Table[record], "a-list": list[record]}[held_in]  # type: ignore[valid-type]
    with pytest.raises(NodeDeclarationError) as raised:
        node("count", title="Count", description="For a test.")(_returning_its_input(declared))
    assert raised.value.problems[0].type == kind


def test_a_predicate_pydantic_checks_written_as_the_metadata_itself_is_taken_in_a_bare_typed_dict() -> (
    None
):
    taken = TypedDict("Taken", {"part": Annotated[float, Predicate(math.isfinite)]})  # type: ignore[misc]
    node("count", title="Count", description="For a test.")(_returning_its_input(taken))


def test_a_series_limit_is_for_its_items_inside_a_list_too() -> None:
    """``Annotated[Series[int], Param(ge=0)]`` limits each item wherever the Series is read, so a list of them takes
    the limit and checks it on every item."""

    @node("lists", title="Lists", description="For a test.")
    def lists(groups: list[Annotated[Series[int], Param(ge=0)]]) -> int:
        return len(groups)

    assert _run(lists, groups=[[1, 2], [3]]).outputs == {"result": 2}
    record = make_graph(lists, constants={"lists.groups": [[1, -1]]})
    graph = Graph.compile(record, registry_of(lists))
    assert [problem.type for problem in graph.problems] == ["invalid_value"]


def _shouted(value: str) -> str:
    return value + "!"


@pytest.mark.parametrize(
    "hint",
    [
        Annotated[str, AfterValidator(_shouted), Param(choices=["a"])],
        Annotated[str, Param(choices=["a"]), AfterValidator(_shouted)],
        Series[Annotated[str, AfterValidator(_shouted), Param(choices=["a"])]],
        list[Series[Annotated[str, AfterValidator(_shouted), Param(choices=["a"])]]],
    ],
    ids=["check-first", "param-first", "on-a-series", "on-a-series-inside-a-list"],
)
def test_choices_a_converting_check_moves_off_are_refused_when_the_node_is_declared(
    hint: Any,
) -> None:
    """A check that converts a value, like one that adds ``"!"``, would make every choice refuse itself, so the
    choices are read through the type's whole check and refused at ``@node``, not at every call. A Series' items
    are read as one type wherever the Series is, so they are refused in a list of Series as on a Series port."""
    with pytest.raises(NodeDeclarationError) as raised:
        node("count", title="Count", description="For a test.")(_returning_its_input(hint))
    assert raised.value.problems[0].type == "choices_invalid_changed_by_a_check"


@host_type("tern", title="Tern")
class _Tern(BaseModel, frozen=True):
    name: str


@host_type("gull", title="Gull")
class _Gull(BaseModel, frozen=True):
    name: str


@host_type("plover", title="Plover")
class _Plover(BaseModel, frozen=True):
    name: str
    age: int


@host_type("tern-kind", title="Tern kind")
class _KindTern(BaseModel, frozen=True):
    kind: Literal["tern"] = "tern"
    name: str


@host_type("gull-kind", title="Gull kind")
class _KindGull(BaseModel, frozen=True):
    kind: Literal["gull"] = "gull"
    name: str


@host_type("flock", title="Flock")
class _Flock(BaseModel, frozen=True):
    birds: list[_Tern | _Gull]


class _TernRecord(TypedDict):
    name: str


class _GullRecord(TypedDict):
    name: str


class _BirdRow(TypedDict):
    bird: _Tern | _Plover


@host_type("shore-bird", title="Shore bird")
class _ShoreBird(Enum):
    TERN = "tern"
    PLOVER = "plover"


@host_type("sea-bird", title="Sea bird")
class _SeaBird(Enum):
    TERN = "tern"
    GULL = "gull"


@host_type("wader", title="Wader")
class _Wader(Enum):
    HERON = "heron"


@host_type("half", title="Half")
class _Half(float, Enum):
    HALF = 0.5


@host_type("clutch", title="Clutch")
class _Clutch(IntEnum):
    ONE = 1
    TWO = 2


@pytest.mark.parametrize(
    ("hint", "where"),
    [
        (_Tern | _Gull, "_Tern | _Gull"),
        (_Tern | _Plover, "_Tern | _Plover"),
        (_KindTern | _KindGull, "_KindTern | _KindGull"),
        (_Tern | _TernRecord, "_Tern | _TernRecord"),
        (_TernRecord | _GullRecord, "_TernRecord | _GullRecord"),
        (_Tern | dict[str, str], "_Tern | dict[str, str]"),
        (_ShoreBird | _SeaBird, "_ShoreBird | _SeaBird"),
        (_ShoreBird | Literal["tern", "gull"], "_ShoreBird | Literal['tern', 'gull']"),
        (_ShoreBird | str, "_ShoreBird | str"),
        (list[_Tern | _Gull | None], "_Tern | _Gull"),
        (Series[_BirdRow], "_BirdRow.bird"),
        (_Flock, "_Flock.birds"),
        (int | _Clutch, "int | _Clutch"),
        (_Clutch | Literal[2, 3], "_Clutch | Literal[2, 3]"),
        (Literal[1] | float, "Literal[1] | float"),
        (list[_Tern] | list[_Gull], "list[_Tern] | list[_Gull]"),
        (tuple[_Tern, int] | tuple[_Gull, int], "tuple[_Tern, int] | tuple[_Gull, int]"),
        (list[int] | tuple[int, ...], "list[int] | tuple[int]"),
        (str | datetime.date, "str | date"),
        (datetime.date | str, "date | str"),
        (datetime.date | datetime.datetime, "date | datetime"),
        (str | Decimal, "str | Decimal"),
        (str | bytes, "str | bytes"),
        (_Half | float, "_Half | float"),
        (str | Path, "str | Path"),
        (Path | str, "Path | str"),
        (str | IPv4Address, "str | IPv4Address"),
        (Table[_TernRecord] | list[_TernRecord], "Table[_TernRecord] | list[_TernRecord]"),
        (Literal[True] | int, "Literal[True] | int"),
        (dict[str, _Tern] | dict[str, _Gull], "dict[str, _Tern] | dict[str, _Gull]"),
    ],
    ids=[
        "two models of the same fields",
        "two models of different fields",
        "two models told apart by a Literal field but no discriminator",
        "a model and a TypedDict",
        "two TypedDicts",
        "a model and a dict",
        "two enums sharing a value",
        "an enum and a Literal sharing a value",
        "an enum of texts and str",
        "in a list",
        "in a Series of rows",
        "in a field of a host's model",
        "a number and an IntEnum",
        "an IntEnum and a Literal sharing a value",
        "a Literal of a number and float",
        "two lists of alike items",
        "two tuples of alike items",
        "a list and a tuple",
        "a text and a date",
        "a date and a text",
        "a date and a datetime",
        "a text and a Decimal",
        "a text and bytes",
        "a float enum and float",
        "a text and a path",
        "a path and a text",
        "a text and an IP address",
        "a table, read from a list of rows, and a list",
        "a Literal of True and int, which reads 1 as True",
        "two dicts of alike values",
    ],
)
def test_a_union_whose_members_json_writes_alike_is_refused_when_the_node_is_declared(
    hint: Any, where: str
) -> None:
    """JSON doesn't keep a value's class, so of two members written alike, both as an object, or an enum and a
    member sharing one of its values, a saved value could read back as the other. Such a union is refused even
    where pydantic might tell its members apart."""
    with pytest.raises(NodeDeclarationError) as raised:
        node("bird", title="Bird", description="For a test.")(_returning_its_input(hint))

    (problem,) = raised.value.problems
    assert problem.type == "union_members_alike" and f" in {where} are written alike" in problem.msg


@pytest.mark.parametrize(
    ("hint", "value"),
    [
        (Annotated[_KindTern | _KindGull, Discriminator("kind")], _KindGull(name="g")),
        (_Tern | None, _Tern(name="t")),
        (_Tern | str, _Tern(name="t")),
        (_ShoreBird | _Wader, _Wader.HERON),
        (int | str, "1"),
        (int | float, 1),
        (int | float, 1.0),
        (float | int, 1),
        (_Clutch | Literal[3], _Clutch.TWO),
        (_ShoreBird | Literal["heron"], _ShoreBird.TERN),
        (Literal["auto"] | float, "auto"),
        (Literal["auto"] | float, float("inf")),
        (Literal["auto"] | str, "x"),
        (int | Decimal, Decimal("1.5")),
        (bool | int, 1),
        (list[int] | list[str], ["a"]),
        (tuple[_Tern, int] | tuple[_Tern, str], (_Tern(name="t"), "a")),
        (float | str, 1.5),
        (float | str, "1.5"),
        (float | Decimal, Decimal("1.5")),
        (Literal["Infinity"] | float, 1.5),
        (Literal["auto"] | datetime.date, datetime.date(2026, 1, 2)),
        (Literal["auto"] | datetime.datetime, "auto"),
        (Literal["auto"] | Decimal, Decimal("1.5")),
        (Literal["none"] | UUID, UUID(int=5)),
        (tuple[str, int] | tuple[str, Decimal], ("a", Decimal("1"))),
        (Literal[1, 1.5] | int, 1),
        (Literal["1"] | int, 1),
        (dict[str, int] | dict[str, str], {"a": "x"}),
    ],
    ids=[
        "told apart by a discriminator",
        "a model or None",
        "a model or a text",
        "two enums of no value in common",
        "a number or a text",
        "a whole number of int or float",
        "a float of int or float",
        "a whole number of float or int",
        "an IntEnum and a Literal of no value in common",
        "an enum and a Literal of no value in common",
        "a Literal's text of a Literal or float",
        "a float that isn't finite of a Literal or float",
        "a Literal and the type of its values",
        "a Decimal, written as text, or int",
        "a number or a yes or no",
        "lists of items of different kinds",
        "tuples of alike items only where the class is the same",
        "a float of a float or text",
        "a text of a float or text",
        "a Decimal, written as text, or float",
        "a float of a Literal of a float's text or float",
        "a date beside a Literal its type doesn't read",
        "a Literal's text beside a datetime",
        "a Decimal beside a Literal its type doesn't read",
        "a UUID beside a Literal its type doesn't read",
        "tuples compared position by position",
        "a Literal of values of int's class beside int",
        "a Literal of a number's text beside int",
        "dicts of values of different kinds",
    ],
)
def test_a_union_whose_members_json_tells_apart_reads_back_as_each_values_own_class(
    hint: Any, value: Any
) -> None:
    @node("bird", title="Bird", description="For a test.")
    def bird() -> hint:  # type: ignore[valid-type]
        return value

    graph = Graph.compile(make_graph(bird), registry_of(bird))
    run = graph.run_sync({})

    read_back = Run.from_json(run.to_json(), graph).outputs["result"]
    assert type(read_back) is type(value) and read_back == value


def test_a_pydantic_field_inside_a_hosts_own_model_is_the_models() -> None:
    from pydantic import Field

    @host_type("stock", title="Stock")
    class Stock(BaseModel, frozen=True):
        count: int = Field(ge=0)
        name: Annotated[str, Field(min_length=1)] = "a"

    @node("restock", title="Restock", description="For a test.")
    def restock(stock: Stock) -> int:
        return stock.count

    graph = Graph.compile(
        make_graph(("q", restock), constants={"q.stock": {"count": -1}}),
        registry_of(restock),
    )
    assert [problem.type for problem in graph.problems] == ["invalid_value"]
    assert _run(restock, stock={"count": 2}).outputs == {"result": 2}


def test_a_subclass_of_a_builtin_with_no_schema_of_its_own_is_validated_as_the_builtin_and_made_the_subclass() -> (
    None
):
    @host_type("bare", title="Bare")
    class Bare(str):
        pass

    @node("kinds", title="Kinds", description="For a test.")
    def kinds(one: Bare, many: list[Bare]) -> str:
        return " ".join(type(value).__name__ for value in [one, *many])

    assert _run(kinds, one="x", many=["x"]).outputs == {"result": "Bare Bare"}


# -- a table is a type like any other -------------------------------------------------------------


class Named(TypedDict):
    name: str


class Dated(TypedDict):
    name: str
    born: datetime.date


def test_a_table_read_as_its_row_type_has_exactly_its_columns_also_on_a_nodes_own_return() -> None:
    @node("people", title="People", description="For a test.")
    def people() -> Table[Named]:
        return pl.DataFrame({"name": ["Ann"], "email": ["ann@x.dk"]})

    @node("all", title="All", description="For a test.")
    def everything() -> Table:
        return pl.DataFrame({"name": ["Ann"], "email": ["ann@x.dk"]})

    assert _run(people).results["q"]["result"].columns == ["name"]
    assert _run(everything).results["q"]["result"].columns == ["name", "email"]


def test_a_table_of_no_rows_has_every_declared_column_of_its_declared_type() -> None:
    @node("nobody", title="Nobody", description="For a test.")
    def nobody() -> Table[Dated]:
        return pl.DataFrame()

    @node("count-people", title="Count people", description="For a test.")
    def count_people(people: Table[Dated]) -> int:
        assert people.schema == pl.Schema({"name": pl.String, "born": pl.Date})
        return people.height

    assert _run(nobody).results["q"]["result"].schema == pl.Schema(
        {"name": pl.String, "born": pl.Date}
    )
    assert _run(count_people, people=[]).outputs == {"result": 0}


def test_rows_collected_into_a_table_are_read_once_each_cell_by_its_columns_type() -> None:
    @node("person", title="Person", description="For a test.")
    def person() -> Series[Dated]:
        return [
            {"name": "Ann", "born": datetime.date(1990, 1, 2)},
            {"name": "Bo", "born": datetime.date(1991, 3, 4)},
        ]

    @node("oldest", title="Oldest", description="For a test.")
    def oldest(people: Table[Dated]) -> datetime.date:
        return people["born"].min()

    run = _run(oldest, person, edges=[["person.result", "q.people"]])
    assert run.outputs == {"result": datetime.date(1990, 1, 2)}


def test_a_table_type_works_inside_a_union_and_inside_a_series() -> None:
    @node("size", title="Size", description="For a test.")
    def size(value: Table[Named] | list[str]) -> int:
        return len(value)

    @node("each", title="Each", description="For a test.")
    def each() -> Series[Table[Named]]:
        return [pl.DataFrame({"name": ["Ann"]}), pl.DataFrame({"name": ["Bo", "Cy"]})]

    assert _run(size, value=[{"name": "Ann"}]).outputs == {"result": 1}
    assert _run(size, value=["a", "b"]).outputs == {"result": 2}
    run = _run(size, each, edges=[["each.result", "q.value"]])
    assert run.outputs == {"result": [1, 2]}
    back = Run.from_json(run.to_json(), Graph.compile(run.graph.record, registry_of(size, each)))
    assert [frame.to_dicts() for frame in back.results["each"]["result"]] == [
        [{"name": "Ann"}],
        [{"name": "Bo"}, {"name": "Cy"}],
    ]


def test_a_record_with_a_date_is_no_json_value() -> None:
    @node("dated", title="Dated", description="For a test.")
    def dated() -> Dated:
        return {"name": "Ann", "born": datetime.date(1990, 1, 2)}

    @node("named", title="Named", description="For a test.")
    def named() -> Named:
        return {"name": "Ann"}

    @node("json", title="JSON", description="For a test.")
    def json(value: JsonValue) -> str:
        return str(value)

    def problems(source: Any) -> list[str]:
        graph = Graph.compile(
            {
                "nodes": {
                    "s": {"node": source.id},
                    "j": {
                        "node": "json",
                        "inputs": {"value": {"sources": [{"node": "s", "output": "result"}]}},
                    },
                }
            },
            registry_of(source, json),
        )
        return [problem.type for problem in graph.problems]

    assert problems(dated) == ["type_mismatch"] and problems(named) == []


def test_a_models_class_variables_are_not_its_fields() -> None:
    @host_type("address", title="Address")
    class Address(BaseModel, frozen=True):
        city: str = "Aarhus"

    @node("address", title="Address", description="For a test.")
    def address() -> Address:
        return Address()

    @node("shout", title="Shout", description="For a test.")
    def shout(text: str) -> str:
        return text.upper()

    def compiled(field: str) -> Any:
        return Graph.compile(
            {
                "nodes": {
                    "a": {"node": "address"},
                    "s": {
                        "node": "shout",
                        "inputs": {
                            "text": {"sources": [{"node": "a", "output": "result", "field": field}]}
                        },
                    },
                },
                "outputs": {"result": {"node": "s", "output": "result"}},
            },
            registry_of(address, shout),
        )

    assert compiled("city").run_sync().outputs == {"result": "AARHUS"}
    for wrong in ("town", "type_id"):
        graph = compiled(wrong)
        assert [problem.type for problem in graph.problems] == ["unknown_output_field"]
        (described,) = graph.describe().nodes["a"].outputs.values()
        assert list(described.json_schema["properties"]) == ["city"]


def test_a_host_type_names_the_other_classes_it_takes() -> None:
    @host_type("celsius", title="Celsius")
    class Celsius(BaseModel, frozen=True):
        degrees: float

    @host_type("kelvin", title="Kelvin", accepts=[Celsius])
    class Kelvin(BaseModel, frozen=True):
        degrees: float

        @model_validator(mode="before")
        @classmethod
        def _from_celsius(cls, value: Any) -> Any:
            return {"degrees": value.degrees + 273.15} if isinstance(value, Celsius) else value

    @node("outside", title="Outside", description="For a test.")
    def outside() -> Celsius:
        return Celsius(degrees=20)

    @node("absolute", title="Absolute", description="For a test.")
    def absolute(temperature: Kelvin) -> float:
        return temperature.degrees

    @node("warm", title="Warm", description="For a test.")
    def warm(temperature: Celsius) -> bool:
        return temperature.degrees > 15

    assert _run(absolute, outside, edges=[["outside.result", "q.temperature"]]).outputs == {
        "result": 293.15
    }
    registry = registry_of(outside, absolute, warm)
    assert {
        described.id: described.accepted_as for described in registry.describe().types.values()
    }["celsius"] == ["celsius", "kelvin"]


@pytest.mark.parametrize(
    "hint",
    [
        Annotated[str, Textarea()],
        Series[Annotated[str, Textarea()]],
        Annotated[str, Textarea()] | None,
    ],
    ids=["alone", "in-a-series", "optional"],
)
def test_a_widget_in_annotated_outside_param_is_refused_saying_where_it_goes(hint: Any) -> None:
    with pytest.raises(NodeDeclarationError, match=r"Param\(widget=") as raised:
        node("note", title="Note", description="For a test.")(_returning_its_input(hint))
    assert raised.value.problems[0].type == "widget_outside_param"


def test_a_widget_written_in_param_is_shown_to_a_host() -> None:
    @node("note", title="Note", description="For a test.")
    def note(text: Annotated[str, Param(widget=Textarea())]) -> str:
        return text

    assert note.describe().inputs["text"].widget["type"] == "textarea"


def _returning(hint: Any) -> Any:
    def passes(value: int):  # type: ignore[no-untyped-def]
        return value

    passes.__annotations__["return"] = hint
    return passes


def _returning_its_input(hint: Any) -> Any:
    def passes(value: Any) -> str:
        return str(value)

    passes.__annotations__ = {"value": hint, "return": str}
    return passes


def _shout_checked_by(check: Any, calls: list[str]) -> Graph[None]:
    """Returns a graph of one node, ``shout``, whose input is checked by ``check``.

    Each call of ``shout`` appends its text to ``calls``.
    """

    @node("shout", title="Shout", description="For a test.")
    def shout(text: Annotated[str, AfterValidator(check)]) -> str:
        calls.append(text)
        return text.upper()

    return Graph.compile(make_graph(shout), registry_of(shout))


def test_a_function_in_a_hint_is_told_apart_by_where_it_is_written() -> None:
    """Two functions of the same name in a hint are told apart by where they are written.

    With the same function in its hint, a node reuses its previous call. Declared again with another function of the
    same name, it is another node, so its call is made again.
    """

    def local(text: str) -> str:
        return text

    def another_of_the_same_name() -> Any:
        def local(text: str) -> str:
            return text

        return local

    calls: list[str] = []
    first = _shout_checked_by(local, calls).run_sync({"text": "a"})
    _shout_checked_by(local, calls).with_inputs({"text": "a"}, previous=first).resume_sync()
    assert calls == ["a"]
    _shout_checked_by(another_of_the_same_name(), calls).with_inputs(
        {"text": "a"}, previous=first
    ).resume_sync()
    assert calls == ["a", "a"]


_A_NODE_WITH_A_FUNCTION_IN_ITS_HINT = """
import sys
from typing import Annotated

from conductor import Graph, NodeRegistry, Run, make_graph
from pydantic import AfterValidator

calls = []
padding = [object() for _ in range(int(sys.argv[2]))]  # so the function below is at another address in each process


def stripped(text: str) -> str:
    return text.strip()


class Marked:  # no repr of its own: Python writes it with its memory address
    pass


registry = NodeRegistry()


@registry.node("shout", title="Shout", description="For a test.")
def shout(
    text: Annotated[str, AfterValidator(stripped), AfterValidator(lambda text: text), Marked()],
) -> str:
    calls.append(text)
    return text.upper()


graph = Graph.compile(make_graph(shout), registry)
if sys.argv[2] == "0":
    open(sys.argv[1], "w").write(graph.run_sync({"text": " a "}).to_json())
else:
    again = Run.from_json(open(sys.argv[1]).read(), graph).again_sync({"text": " a "})
    print(again.outputs, "calls:", len(calls))
"""


def test_a_run_saved_in_one_process_is_reused_in_another_when_a_hint_has_a_function(
    tmp_path: Any,
) -> None:
    import subprocess
    import sys

    program, saved = tmp_path / "shout.py", tmp_path / "run.json"
    program.write_text(_A_NODE_WITH_A_FUNCTION_IN_ITS_HINT)
    for padding, printed in (("0", ""), ("100000", "{'result': 'A'} calls: 0\n")):
        child = subprocess.run(
            [sys.executable, str(program), str(saved), padding],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert child.returncode == 0, child.stderr
        assert child.stdout == printed


def test_a_series_is_written_by_its_public_name() -> None:
    assert repr(Series[int]) == "conductor.Series[int]"


class _Pair[T](TypedDict):
    name: str
    value: T


class _PlainPair(TypedDict):
    name: str
    value: int


class _FixedPair(TypedDict):
    name: ReadOnly[str]
    value: int


@with_config(ConfigDict(title="Configured pair"))
class _ConfiguredPair(TypedDict):
    name: str
    value: int


class _PartialPair(TypedDict, total=False):
    name: str
    value: int


class _SomePair(TypedDict):
    name: str
    value: NotRequired[int]


def _declared(name: str, function: Any) -> Any:
    return node(name, title=name.title(), description="For a test.")(function)


class _Tree(TypedDict):
    name: str
    children: list["_Tree"]


class _Left(TypedDict):
    right: "_Right | None"


class _Right(TypedDict):
    left: _Left


class _Noted(TypedDict):
    name: str
    note: NotRequired[str]


@pytest.mark.parametrize(
    ("row", "named"),
    [
        (_Noted, "{name: str, note?: str}"),
        (_Tree, "{name: str, children: list[{...}]}"),
        (_Left, "{right: {left: {...}} | None}"),
        (list[_Right], "list[{left: {right: {...} | None}}]"),
    ],
    ids=["left-out", "itself", "through-another", "in-a-list"],
)
def test_a_row_is_named_by_its_fields_and_a_row_inside_itself_is_marked_there(
    row: Any, named: str
) -> None:
    def takes(value: row) -> str:  # type: ignore[valid-type]
        return ""

    assert _declared("takes", takes).describe().inputs["value"].type == named


def test_a_generic_typed_dict_is_a_row_on_an_input_an_output_a_series_and_a_table() -> None:
    """``Row[int]`` is taken wherever a ``TypedDict`` is, with ``value: T`` read as ``int``.

    It was taken in a ``Table`` but refused on a port with ``type_not_named``, whose fix a ``TypedDict`` can't take.
    """

    def on_input(pair: _Pair[int]) -> int:
        return pair["value"]

    def on_output() -> _Pair[int]:
        return {"name": "ida", "value": 1}

    def in_a_series() -> Series[_Pair[int]]:
        return [{"name": "ida", "value": 1}]

    def in_a_table() -> Table[_Pair[int]]:
        return pl.DataFrame({"name": ["ida"], "value": [1]})

    described = {
        name: _declared(name, function).describe()
        for name, function in [
            ("on-input", on_input),
            ("on-output", on_output),
            ("in-a-series", in_a_series),
            ("in-a-table", in_a_table),
        ]
    }
    assert described["on-input"].inputs["pair"].type == "{name: str, value: int}"
    assert described["on-input"].inputs["pair"].json_schema["properties"]["value"] == {
        "title": "Value",
        "type": "integer",
    }
    assert described["on-output"].outputs["result"].type == "{name: str, value: int}"
    assert described["in-a-series"].outputs["result"].type == "{name: str, value: int}"
    assert described["in-a-series"].outputs["result"].is_series
    assert described["in-a-table"].outputs["result"].type == "Table[name: str, value: int]"


def test_an_edge_reads_a_field_of_a_generic_typed_dict_by_its_filled_in_type() -> None:
    """An edge from ``make.result.value`` of a ``Row[int]`` carries an ``int``, and one to a field it lacks is refused."""

    @node("make", title="Make", description="For a test.")
    def make() -> _Pair[int]:
        return {"name": "ida", "value": 2}

    @node("double", title="Double", description="For a test.")
    def double(n: int) -> int:
        return n * 2

    registry = registry_of(make, double)
    graph = Graph.compile(
        make_graph(make, double, edges=[("make.result.value", "double.n")]), registry
    )
    assert graph.problems == []
    assert graph.run_sync({}).results["double"]["result"] == 4
    unknown = Graph.compile(
        make_graph(make, double, edges=[("make.result.size", "double.n")]), registry
    )
    assert [problem.type for problem in unknown.problems] == ["unknown_output_field"]


def test_a_generic_typed_dict_left_unfilled_reads_its_open_field_as_any() -> None:
    """A bare ``Row``, its ``T`` given no argument, is a row whose ``value`` is ``Any`` in a table and on an edge."""

    @node("make", title="Make", description="For a test.")
    def make() -> _Pair:  # type: ignore[type-arg]
        return {"name": "ida", "value": "x"}

    @node("shout", title="Shout", description="For a test.")
    def shout(text: str) -> str:
        return text.upper()

    def in_a_table() -> Table[_Pair]:  # type: ignore[type-arg]
        return pl.DataFrame({"name": ["ida"], "value": [1]})

    assert _declared("unfilled-table", in_a_table).describe().outputs["result"].type == (
        "Table[name: str, value: Any]"
    )
    graph = Graph.compile(
        make_graph(make, shout, edges=[("make.result.value", "shout.text")]),
        registry_of(make, shout),
    )
    assert graph.problems == []
    assert graph.run_sync({}).results["shout"]["result"] == "X"


@pytest.mark.parametrize(
    "row",
    [_PlainPair, _Pair[int], _FixedPair, _ConfiguredPair],
    ids=["plain", "generic", "read-only", "with-config"],
)
def test_every_reader_of_a_rows_fields_finds_the_same_fields(row: Any) -> None:
    """A row's fields are the same to its JSON schema, a table's columns, an edge's field and a frame for a ``Series``.

    Each of these once read the fields its own way, and a generic ``TypedDict`` or a ``ReadOnly`` field fell between
    them.
    """

    def take(pair: row) -> int:  # type: ignore[valid-type]
        return 0

    def as_a_table() -> Table[row]:  # type: ignore[valid-type]
        return pl.DataFrame({"name": ["ida"], "value": [1]})

    @node("make", title="Make", description="For a test.")
    def make() -> Series[row]:  # type: ignore[valid-type]
        return pl.DataFrame({"name": ["ida", "bo"], "value": [1, 2]})

    @node("double", title="Double", description="For a test.")
    def double(n: int) -> int:
        return n * 2

    assert set(_declared("take", take).describe().inputs["pair"].json_schema["properties"]) == {
        "name",
        "value",
    }
    assert _declared("as-a-table", as_a_table).describe().outputs["result"].type == (
        "Table[name: str, value: int]"
    )
    graph = Graph.compile(
        make_graph(make, double, edges=[("make.result.value", "double.n")]),
        registry_of(make, double),
    )
    assert graph.problems == []
    assert graph.run_sync({}).results["double"]["result"] == [2, 4]


@pytest.mark.parametrize("row", [_PartialPair, _SomePair], ids=["total-false", "not-required"])
def test_a_row_that_may_leave_a_field_out_is_read_alike_by_an_edge_and_refused_as_a_table(
    row: Any,
) -> None:
    """A ``total=False`` or ``NotRequired`` field is a field to an edge, and no column of a table.

    A row with every field fits such an input, and an edge may read the field. A table refuses the row, since every
    row of a table has every column.
    """

    @node("make", title="Make", description="For a test.")
    def make() -> _PlainPair:
        return {"name": "ida", "value": 3}

    @node("take", title="Take", description="For a test.")
    def take(pair: row) -> int:  # type: ignore[valid-type]
        return pair.get("value", 0)

    @node("give", title="Give", description="For a test.")
    def give() -> row:  # type: ignore[valid-type]
        return {"name": "ida", "value": 3}

    @node("double", title="Double", description="For a test.")
    def double(n: int) -> int:
        return n * 2

    whole = Graph.compile(
        make_graph(make, take, edges=[("make.result", "take.pair")]), registry_of(make, take)
    )
    assert whole.problems == []
    assert whole.run_sync({}).results["take"]["result"] == 3
    picked = Graph.compile(
        make_graph(give, double, edges=[("give.result.value", "double.n")]),
        registry_of(give, double),
    )
    assert picked.problems == []

    def as_a_table() -> Table[row]:  # type: ignore[valid-type]
        return pl.DataFrame()

    with pytest.raises(NodeDeclarationError) as refused:
        _declared("as-a-table", as_a_table)
    assert refused.value.problems[0].type == "row_field_optional"


class _Named(TypedDict):
    name: str


@pytest.mark.parametrize("row", [_PartialPair, _SomePair], ids=["total-false", "not-required"])
def test_a_row_without_a_field_its_input_may_do_without_fits_it(row: Any) -> None:
    """A row with only ``name`` fits an input whose ``value`` may be left out, since the input's check takes it."""

    @node("make", title="Make", description="For a test.")
    def make() -> _Named:
        return {"name": "ida"}

    @node("take", title="Take", description="For a test.")
    def take(pair: row) -> int:  # type: ignore[valid-type]
        return pair.get("value", 0)

    graph = Graph.compile(
        make_graph(make, take, edges=[("make.result", "take.pair")]), registry_of(make, take)
    )
    assert graph.problems == []
    assert graph.run_sync({}).results["take"]["result"] == 0
    # the other way round, a row that may leave out a field the input requires doesn't fit it

    @node("give", title="Give", description="For a test.")
    def give() -> row:  # type: ignore[valid-type]
        return {"name": "ida"}

    @node("need", title="Need", description="For a test.")
    def need(pair: _PlainPair) -> int:
        return pair["value"]

    backwards = Graph.compile(
        make_graph(give, need, edges=[("give.result", "need.pair")]), registry_of(give, need)
    )
    assert [problem.type for problem in backwards.problems] == ["type_mismatch"]


@pytest.mark.parametrize("subclassed", [False, True], ids=["Box[int]", "a subclass of Box[int]"])
def test_an_edge_reads_a_field_of_a_generic_pydantic_model_by_its_filled_in_type(
    subclassed: bool,
) -> None:
    """``Box[int]``'s field ``value: T`` is an ``int`` to an edge, as pydantic checks it.

    So is the field a subclass of ``Box[int]`` inherits, which pydantic checks as an ``int`` too.
    """

    @host_type("box-nfr", title="Box")
    class Box[T](BaseModel, frozen=True):
        value: Annotated[T, Param(title="Value")]

    @host_type("box-of-numbers-ngs", title="Box of numbers")
    class NumberBox(Box[int], frozen=True):
        pass

    made = NumberBox if subclassed else Box[int]

    @node("make", title="Make", description="For a test.")
    def make() -> made:  # type: ignore[valid-type]
        return made(value=2)

    @node("double", title="Double", description="For a test.")
    def double(n: int) -> int:
        return n * 2

    @node("shout", title="Shout", description="For a test.")
    def shout(text: str) -> str:
        return text.upper()

    registry = registry_of(make, double, shout)
    taken = Graph.compile(
        make_graph(make, double, edges=[("make.result.value", "double.n")]), registry
    )
    assert taken.problems == []
    assert taken.run_sync({}).results["double"]["result"] == 4
    refused = Graph.compile(
        make_graph(make, shout, edges=[("make.result.value", "shout.text")]), registry
    )
    assert [problem.type for problem in refused.problems] == ["type_mismatch"]
    unknown = Graph.compile(
        make_graph(make, double, edges=[("make.result.size", "double.n")]), registry
    )
    assert unknown.problems[0].type == "unknown_output_field"
    (described,) = unknown.describe().nodes["make"].outputs.values()
    assert list(described.json_schema["properties"]) == ["value"]


@pytest.mark.parametrize(
    ("given", "takes", "value", "seen"),
    [
        (tuple[str, str, str], tuple[int, ...], ("a", "b", "c"), ["type_mismatch"]),
        (tuple[str], tuple[int, int], ("a",), ["type_mismatch"]),
        (tuple[int, int, int], tuple[int, int], (1, 2, 3), ["type_mismatch"]),
        (tuple[int, int], tuple[int, ...], (1, 2), 2),
        (tuple[int, ...], tuple[float, ...], (1, 2, 3), 3),
        (tuple[int, str], tuple[int | str, ...], (1, "a"), 2),
        (tuple[int, ...], tuple[int, int], (1, 2), 2),
        (tuple[int, ...], tuple[int, int], (1, 2, 3), "invalid_edge_value"),
        (tuple[int, ...], tuple[str, str], (1, 2), ["type_mismatch"]),
        (tuple[int, int], tuple[()], (1, 2), ["type_mismatch"]),
        (tuple[()], tuple[()], (), 0),
        (tuple[int, int], Tuple, (1, 2), 2),
        (Tuple, tuple[int, int], (1, 2), 2),
    ],
    ids=[
        "texts into any number of numbers",
        "one item into two",
        "three items into two",
        "two items into any number",
        "any number into any number",
        "each item fits the one repeated",
        "any number into two, given two",
        "any number into two, given three",
        "any number of numbers into two texts",
        "two items into none",
        "none into none",
        "two items into a bare typing.Tuple",
        "a bare typing.Tuple into two items",
    ],
)
def test_a_tuple_fits_another_item_by_item_and_only_with_as_many_items(
    given: Any, takes: Any, value: tuple[Any, ...], seen: Any
) -> None:
    """A fixed tuple holds exactly its items; ``tuple[X, ...]`` holds any number of ``X``.

    Tuples of different lengths were always taken, so ``tuple[str, str, str]`` into ``tuple[int, ...]`` compiled and
    the node was given texts, while ``tuple[int, int]`` was refused by ``tuple[int, ...]``. A tuple of any length
    may go to a fixed one, and its length is checked on each call.
    """

    def make() -> Any:
        return value

    make.__annotations__ = {"return": given}

    def use(xs: Any) -> int:
        return len(xs)

    use.__annotations__ = {"xs": takes, "return": int}
    mk, user = _declared("mk", make), _declared("use", use)
    graph = Graph.compile(
        make_graph(mk, user, edges=[("mk.result", "use.xs")]), registry_of(mk, user)
    )
    if isinstance(seen, list):
        assert [problem.type for problem in graph.problems] == seen
        return
    assert graph.problems == []
    run = graph.run_sync({}).resume_sync()
    if isinstance(seen, int):
        assert run.results["use"]["result"] == seen
    else:
        assert (run.status, run.cause.type) == ("failed", seen)


def test_a_node_declared_to_return_a_bare_typing_tuple_returns_any_tuple() -> None:
    """A node declared ``-> typing.Tuple`` returns any tuple, as one declared ``-> tuple`` does.

    ``typing.Tuple``'s origin is ``tuple`` and its arguments are ``()``, as ``tuple[()]``'s are, so it was read as
    the empty tuple, and its node failed its own output check on ``(1, 2)``.
    """

    def pair() -> Tuple:
        return (1, 2)

    made = _declared("pair", pair)
    run = Graph.compile(make_graph(made), registry_of(made)).run_sync({})
    assert run.status == "complete"
    assert run.results["pair"]["result"] == (1, 2)


def test_a_field_of_a_bare_typing_dict_wires_as_one_of_a_dict() -> None:
    """An edge from a key of an output declared ``-> typing.Dict`` compiles and runs, as from ``-> dict``.

    ``typing.Dict``'s arguments are ``()``, so it was read as a ``dict`` whose value type is its second argument,
    and compiling failed with an ``IndexError``.
    """

    def lookup() -> Dict:
        return {"name": "Ida"}

    def greet(name: str) -> str:
        return f"Hi {name}"

    made, user = _declared("lookup", lookup), _declared("greet", greet)
    graph = Graph.compile(
        make_graph(made, user, edges=[("lookup.result.name", "greet.name")]),
        registry_of(made, user),
    )
    assert graph.problems == []
    assert graph.run_sync({}).results["greet"]["result"] == "Hi Ida"


_A_NODE_WITH_A_SERIES_OF_A_LITERAL = """
import sys
from typing import Literal

from conductor import Graph, NodeRegistry, Run, Series, make_graph

calls = []
registry = NodeRegistry()

if sys.argv[2] == "earlier":
    # Python's typing cache counts Literal["s", "m"] equal to Literal["m", "s"], so the Series below is this one
    @registry.node("other", title="Other", description="For a test.")
    def other(sizes: Series[Literal["s", "m"]]) -> int:
        return 0


@registry.node("count", title="Count", description="For a test.")
def count(sizes: Series[Literal["m", "s"]]) -> int:
    calls.append(sizes)
    return len(sizes)


graph = Graph.compile(make_graph(count), registry)
if sys.argv[2] == "alone":
    open(sys.argv[1], "w").write(graph.run_sync({"sizes": ["m", "s"]}).to_json())
else:
    again = Run.from_json(open(sys.argv[1]).read(), graph).again_sync({"sizes": ["m", "s"]})
    print(again.outputs, "calls:", len(calls))
"""


def test_a_run_saved_in_one_process_is_reused_in_another_whatever_order_a_literal_was_first_written_in(
    tmp_path: Any,
) -> None:
    """A ``Literal``'s values are in a call's hash in one order, whichever order Python's typing cache gives them in.

    ``Series[Literal["m", "s"]]`` is the ``Series[Literal["s", "m"]]`` made earlier in the process, values in that
    order, so a run saved where it came first was called again where the other did.
    """
    import subprocess
    import sys

    program, saved = tmp_path / "count.py", tmp_path / "run.json"
    program.write_text(_A_NODE_WITH_A_SERIES_OF_A_LITERAL)
    for order, printed in (("alone", ""), ("earlier", "{'result': 2} calls: 0\n")):
        child = subprocess.run(
            [sys.executable, str(program), str(saved), order],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert child.returncode == 0, child.stderr
        assert child.stdout == printed


def _no_m(value: str) -> str:
    if value == "m":
        raise ValueError("no m")
    return value


class _Size(Enum):
    SMALL = "s"
    MEDIUM = "m"


_Letters = Annotated[
    str,
    Param(title="Size", choices=[Choice("s", "Small"), "m"], widget=Textarea(), constant_only=True),
]
type _NamedLetters = _Letters
type _MaybeLetters = _Letters | None
type _NamedLetter = Literal["s", "m"]
type _Nested = _Nested | Annotated[int, Param(title="Depth")]


@pytest.mark.parametrize(
    "hint",
    [_NamedLetters, _NamedLetters | None, _MaybeLetters, Annotated[_NamedLetters, Param()]],
)
def test_a_param_in_a_type_alias_is_the_ports_as_one_written_in_the_hint_is(hint: Any) -> None:
    (named,) = node("pick")(_returning_its_input(hint)).describe().inputs.values()
    (written,) = node("pick")(_returning_its_input(_Letters)).describe().inputs.values()

    for part in ("title", "choices", "widget", "constant_only"):
        assert getattr(named, part) == getattr(written, part)
    assert named.choices is not None
    assert named.type in ("_NamedLetters", "_MaybeLetters")  # the alias is still the type's name


def test_a_type_alias_of_a_literal_has_its_values_as_choices() -> None:
    (described,) = node("pick")(_returning_its_input(_NamedLetter)).describe().inputs.values()
    assert described.choices == (Choice("s", "s"), Choice("m", "m"))


type _OneOrText = Annotated[int, Param(choices=[1, 2])] | str
type _TitledOneOrText = Annotated[_OneOrText, Param(title="Pick")]
type _NotM = Annotated[_NamedLetter, AfterValidator(_no_m)]
type _Lowered = Annotated[_NamedLetters, AfterValidator(str.lower)]
type _SizeEnum = _Size


@pytest.mark.parametrize("hint", [_OneOrText, _TitledOneOrText, _NamedLetter | int])
def test_choices_on_one_member_of_an_alias_are_no_choices_of_the_port(hint: Any) -> None:
    """A port shows as its choices every value it takes, and the other member takes more."""
    definition = node("pick")(_returning_its_input(hint))

    assert definition.describe().inputs["value"].choices is None
    for value in (1, "s"):
        assert (
            Graph.compile(make_graph(definition), registry_of(definition))
            .run_sync({"value": value})
            .status
            == "complete"
        )


@pytest.mark.parametrize("hint", [_SizeEnum, _SizeEnum | None])
def test_a_type_alias_of_an_enum_has_its_members_as_choices(hint: Any) -> None:
    (described,) = node("pick")(_returning_its_input(hint)).describe().inputs.values()
    assert described.choices == (Choice("s", "s"), Choice("m", "m"))


def test_choices_inside_an_alias_under_a_check_are_the_ports() -> None:
    (described,) = node("pick")(_returning_its_input(_Lowered)).describe().inputs.values()
    assert described.choices == (Choice("s", "Small"), Choice("m", "m"))


@pytest.mark.parametrize(
    "hint",
    [
        Annotated[_NamedLetters, Param(min_length=2)],
        Annotated[_NamedLetter, AfterValidator(_no_m)],
        _NotM,
        # as written out
        Annotated[Literal["s", "m"], AfterValidator(_no_m)],
    ],
)
def test_choices_of_an_alias_that_the_port_refuses_are_refused_where_it_is_declared(
    hint: Any,
) -> None:
    with pytest.raises(NodeDeclarationError) as raised:
        node("pick")(_returning_its_input(hint))
    assert raised.value.problems[0].type == "choices_invalid"


def test_a_type_alias_that_is_a_member_of_itself_ends() -> None:
    (described,) = node("dig")(_returning_its_input(_Nested)).describe().inputs.values()
    assert (described.title, described.type) == ("Depth", "_Nested")
