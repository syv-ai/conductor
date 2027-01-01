"""Pydantic still behaves as conductor relies on where pydantic doesn't document it.

Conductor relies on a few of pydantic's undocumented behaviours, all in ``base/pydantic_private.py``. A minor release
of pydantic may change either without notice. These tests call each helper there against the installed pydantic, so
the one that fails names what changed. The weekly "Newest pydantic" job (``.github/workflows/newest-pydantic.yml``)
runs them first against the newest pydantic, before the cap moves.
"""

from __future__ import annotations

from functools import partial
from typing import Annotated, Any

import pytest
from annotated_types import Ge, MaxLen

# a test that reaches inside: it calls the helpers it guards, so a change in pydantic fails here first
from conductor._internal.base import (  # noqa: TID251, PLC2701
    checks_named_by,
    checks_only_a_limit,
    class_without_a_schema,
    field_checks,
    fields_of_model,
    guessed_limit,
    limit_pydantic_compares,
    pydantic_error_keys,
    refused_by_pydantic,
    schema_as_read,
    validated_field_by_field,
    with_described_classes,
    without_guessed_key,
)
from pydantic import (
    AfterValidator,
    AllowInfNan,
    BaseModel,
    FailFast,
    Field,
    PlainSerializer,
    Strict,
    StringConstraints,
    TypeAdapter,
    ValidationError,
)
from pydantic.errors import PydanticSchemaGenerationError
from pydantic.json_schema import GenerateJsonSchema
from pydantic_core import core_schema
from pydantic_core.core_schema import TupleSchema


def test_a_model_whose_init_is_validated_field_by_field_is_checked_from_data_without_it() -> None:
    """A model whose own ``__init__`` is marked ``validated_field_by_field`` is checked from data field by field.

    ``Choice`` takes its id and title by position, so pydantic must not call its ``__init__`` when it checks a saved
    choice: a missing title is pydantic's ``missing`` at ``title``, not a ``TypeError``.
    """

    class Pair(BaseModel):
        first: object
        second: str

        @validated_field_by_field
        def __init__(self, first: object, second: str) -> None:
            super().__init__(first=first, second=second)

    with pytest.raises(ValidationError) as caught:
        Pair.model_validate({"first": 1})

    assert [(fault["type"], fault["loc"]) for fault in caught.value.errors()] == [
        ("missing", ("second",))
    ]


def test_pydantics_comparison_for_a_limit_a_schema_has_no_key_for_is_recognised() -> None:
    """``limit_pydantic_compares`` finds pydantic's own comparison for ``ge`` on a ``str``, which has no key for it.

    ``Param`` reads that comparison to refuse such a limit on one of pydantic's own kinds
    (``param_limit_not_supported``). On an ``int``, which has a key for ``ge``, pydantic sets the key instead, and
    there is no comparison to find.
    """
    on_an_int = TypeAdapter(Annotated[int, Ge(0)]).core_schema

    assert limit_pydantic_compares(TypeAdapter(Annotated[str, Ge(0)]).core_schema) == "ge"
    assert limit_pydantic_compares(on_an_int) is None
    assert on_an_int.get("ge") == 0


def test_a_schema_whose_function_is_a_plain_function_is_no_comparison() -> None:
    """A call schema has the function itself as its ``"function"``, where a validator's has a mapping."""
    called = core_schema.call_schema(core_schema.arguments_schema([]), dict)

    assert limit_pydantic_compares(called) is None


def test_pydantics_check_of_a_limit_is_told_from_a_hosts_function() -> None:
    """A type with nothing but pydantic's own checks of its limits takes a frame inside its value."""

    def longer(value: Any, min_length: int) -> Any:
        return value

    hosts = Annotated[str, AfterValidator(partial(longer, min_length=1)), Field(description="A.")]

    for limit in (Ge("a"), MaxLen(4)):
        assert checks_only_a_limit(after_a_validator(str, limit))
    assert checks_only_a_limit(after_a_validator(float, AllowInfNan(False)))
    assert not checks_only_a_limit(TypeAdapter(hosts).core_schema)
    called = core_schema.call_schema(core_schema.arguments_schema([]), dict)
    assert not checks_only_a_limit(called)


def after_a_validator(hint: Any, limit: object) -> Any:
    """Returns the core schema of ``hint`` with ``limit`` after a validator, where pydantic compares it."""
    return TypeAdapter(Annotated[hint, AfterValidator(lambda value: value), limit]).core_schema


def test_the_limit_whose_key_pydantic_guesses_wrong_is_given_by_name() -> None:
    """Pydantic writes ``"ge"`` for a bound it compares, and ``"minLength"`` for a dict's length. Both are wrong."""
    assert guessed_limit(after_a_validator(int, Ge(1))) == {"ge": 1}
    assert guessed_limit(after_a_validator(dict[str, int], MaxLen(4))) == {"max_length": 4}
    # a text's maxLength and a list's maxItems are right
    assert guessed_limit(after_a_validator(str, MaxLen(4))) == {}
    assert guessed_limit(after_a_validator(list[int], MaxLen(4))) == {}


def test_a_key_pydantic_guesses_wrong_is_left_out_of_the_json_schema() -> None:
    """The key comes from pydantic's ``pydantic_js_updates``. Pydantic writes it, and conductor takes only that out."""
    bound, length = after_a_validator(int, Ge(1)), after_a_validator(str, MaxLen(4))

    assert GenerateJsonSchema().generate(bound) == {"type": "integer", "ge": 1}
    assert GenerateJsonSchema().generate(without_guessed_key(bound)) == {"type": "integer"}
    assert without_guessed_key(length) is length


def test_the_schema_a_class_writes_of_itself_can_be_changed_before_pydantic_reads_it() -> None:
    """Pydantic keeps a class's ``__get_pydantic_json_schema__`` in the schema's metadata, and calls it from there."""

    class Drawn:
        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> Any:
            return core_schema.any_schema()

        @classmethod
        def __get_pydantic_json_schema__(cls, schema: Any, handler: Any) -> dict[str, Any]:
            return {"type": "object"}

    changed = with_described_classes(
        TypeAdapter(Drawn).core_schema, lambda written: {**written, "title": "Drawn"}
    )

    assert GenerateJsonSchema().generate(changed) == {"type": "object", "title": "Drawn"}


def test_one_part_of_a_written_type_can_be_described_as_it_is_read() -> None:
    """``schema_as_read`` leaves the generator in its own mode, so what comes after is described as it is written."""
    as_text = TypeAdapter(Annotated[int, PlainSerializer(str, return_type=str)]).core_schema

    class Described(GenerateJsonSchema):
        def tuple_schema(self, schema: TupleSchema) -> dict[str, Any]:
            return {"read": schema_as_read(self, as_text), "written": self.generate_inner(as_text)}

    written = Described().generate(core_schema.tuple_schema([]), mode="serialization")
    assert written == {"read": {"type": "integer"}, "written": {"type": "string"}}


def test_each_of_pydantics_errors_has_the_keys_its_ctx_is_listed_with() -> None:
    """``pydantic_error_keys`` says which ``{key}`` a host's words for an error may have, so an error must have them."""
    with pytest.raises(ValidationError) as raised:
        TypeAdapter(tuple[Annotated[int, Ge(3)], Annotated[str, MaxLen(1)], int]).validate_python(
            (1, "ab", "x")
        )

    for error in raised.value.errors():
        assert tuple(error.get("ctx", {})) == pydantic_error_keys()[error["type"]]


def test_a_fields_checks_are_given_as_a_person_would_write_them_beside_it() -> None:
    """A ``Field`` keeps a pattern and its other rarer checks in one object of a private class."""
    field = Field(ge=1, pattern="^a", max_digits=3, strict=True)
    alone = Field(max_digits=3).metadata

    assert {*map(repr, field_checks(field))} == {
        *map(repr, [Ge(1), Strict(), StringConstraints(pattern="^a"), *alone])
    }


def test_the_checks_a_piece_of_pydantics_metadata_sets_are_given_by_name() -> None:
    """Pydantic's markers share a private class that keeps what they set in their ``__dict__``."""
    assert checks_named_by(Strict()) == {"strict": True}
    assert checks_named_by(AllowInfNan(False)) == {"allow_inf_nan": False}
    assert checks_named_by(Field(max_digits=3).metadata[0]) == {"max_digits": 3}
    assert checks_named_by(StringConstraints(to_lower=True)) == {"to_lower": True}
    assert checks_named_by(AfterValidator(abs)) == {}


def test_a_refusal_of_pydantics_own_is_told_from_an_error_a_hosts_class_raises() -> None:
    """Pydantic's is a bare ``TypeError`` or ``RuntimeError``, or a ``PydanticUserError`` with a link in its text."""

    class Broken:
        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> Any:
            raise TypeError("a mistake of the host's")

    def reason(hint: Any) -> str | None:
        with pytest.raises((TypeError, RuntimeError)) as raised:
            TypeAdapter(hint)
        return refused_by_pydantic(raised.value)

    class Cat(BaseModel):
        name: str

    assert reason(Annotated[int, FailFast()]) == (
        "Unable to apply constraint 'fail_fast' to schema of type 'int'"
    )
    assert "'str'" in (reason(Annotated[str, Field(discriminator="kind")]) or "")
    assert reason(Annotated[Cat | int, Field(discriminator="kind")]) == (
        "Model 'Cat' needs a discriminator field for key 'kind'"
    )
    assert reason(Broken) is None


def test_the_class_pydantic_has_no_schema_for_is_found_wherever_it_is() -> None:
    class Plain[T]: ...

    def found(hint: Any) -> type | None:
        with pytest.raises(PydanticSchemaGenerationError) as raised:
            TypeAdapter(hint)
        return class_without_a_schema(raised.value)

    assert found(Plain) is found(dict[str, list[Plain]]) is found(Plain[int]) is Plain
    assert found(5) is None


class _Order(BaseModel):
    line: Annotated["_Line", "kept"]
    count: int = 1


class _Lot[T](BaseModel):
    held: T
    line: "_Line | None" = None


class _Line(BaseModel):
    text: str


def test_the_fields_of_a_model_are_read_and_the_class_is_left_as_it_is() -> None:
    """A field written as text is read, and the model stays incomplete, as it is until pydantic completes it itself."""

    class Lost(BaseModel):
        of: "Nowhere"  # type: ignore[name-defined]  # noqa: F821

    fields = fields_of_model(_Order)
    assert (fields["line"].annotation, fields["line"].metadata) == (_Line, ["kept"])
    assert (fields["count"].annotation, fields["count"].default) == (int, 1)
    assert not _Order.__pydantic_complete__
    assert {name: each.annotation for name, each in fields_of_model(_Lot[int]).items()} == {
        "held": int,
        "line": _Line | None,
    }
    with pytest.raises(NameError, match="Nowhere"):
        fields_of_model(Lost)
    assert fields_of_model(_Line) is _Line.model_fields
