"""Pydantic still behaves as conductor relies on where pydantic doesn't document it.

Conductor relies on two of pydantic's undocumented behaviours, both in ``base/pydantic_private.py``. A minor release
of pydantic may change either without notice. These tests call each helper there against the installed pydantic, so
the one that fails names what changed. The weekly "Newest pydantic" job (``.github/workflows/newest-pydantic.yml``)
runs them first against the newest pydantic, before the cap moves.
"""

from __future__ import annotations

from typing import Annotated

import pytest
from annotated_types import Ge

# a test that reaches inside: it calls the helpers it guards, so a change in pydantic fails here first
from conductor._internal.base import (  # noqa: TID251, PLC2701
    limit_pydantic_compares,
    validated_field_by_field,
)
from pydantic import BaseModel, TypeAdapter, ValidationError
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
