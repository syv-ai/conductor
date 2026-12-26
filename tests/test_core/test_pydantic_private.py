"""Pydantic still behaves as conductor relies on where pydantic doesn't document it.

Conductor relies on a few of pydantic's undocumented behaviours, all in ``base/pydantic_private.py``. A minor release
of pydantic may change either without notice. These tests call each helper there against the installed pydantic, so
the one that fails names what changed. The weekly "Newest pydantic" job (``.github/workflows/newest-pydantic.yml``)
runs them first against the newest pydantic, before the cap moves.
"""

from __future__ import annotations

from typing import Annotated, Any

import pytest
from annotated_types import Ge, MaxLen

# a test that reaches inside: it calls the helpers it guards, so a change in pydantic fails here first
from conductor._internal.base import (  # noqa: TID251, PLC2701
    guessed_limit,
    limit_pydantic_compares,
    pydantic_error_keys,
    serializer_of_a_copy,
    validated_field_by_field,
    validator_of_a_copy,
    with_described_classes,
    without_guessed_key,
)
from pydantic import AfterValidator, BaseModel, TypeAdapter, ValidationError
from pydantic.json_schema import GenerateJsonSchema
from pydantic_core import core_schema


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


def test_each_of_pydantics_errors_has_the_keys_its_ctx_is_listed_with() -> None:
    """``pydantic_error_keys`` says which ``{key}`` a host's words for an error may have, so an error must have them."""
    with pytest.raises(ValidationError) as raised:
        TypeAdapter(tuple[Annotated[int, Ge(3)], Annotated[str, MaxLen(1)], int]).validate_python(
            (1, "ab", "x")
        )

    for error in raised.value.errors():
        assert tuple(error.get("ctx", {})) == pydantic_error_keys()[error["type"]]


def test_a_changed_copy_of_a_classs_schema_is_what_checks_and_writes() -> None:
    """``validator_of_a_copy`` and ``serializer_of_a_copy`` go by the schema they are given, not by the class's own.

    The codec of a graph's saved runs changes copies of the schemas of ``SavedRun``. Left to itself, pydantic-core
    takes what the class has built already, and a saved run would be read with no check of its values.
    """

    class Held(BaseModel):
        value: object

    schema = TypeAdapter(Held).core_schema
    assert schema["type"] == "model" and schema["schema"]["type"] == "model-fields"
    a_number = core_schema.int_schema(
        serialization=core_schema.plain_serializer_function_ser_schema(lambda value: -value)
    )
    fields = {"value": core_schema.model_field(a_number)}
    copied: Any = {**schema, "schema": core_schema.model_fields_schema(fields)}

    with pytest.raises(ValidationError):
        validator_of_a_copy(copied, {}).validate_python({"value": "one"})
    assert serializer_of_a_copy(copied, {}).to_json(Held(value=1)) == b'{"value":-1}'
