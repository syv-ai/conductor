"""Pydantic still behaves as conductor relies on where pydantic doesn't document it.

Conductor relies on two of pydantic's undocumented behaviours, both in ``base/pydantic_private.py``. A minor release
of pydantic may change either without notice. These tests check each against the installed pydantic, with nothing
of conductor's in between, so the one that fails names what changed. The weekly "Newest pydantic" job
(``.github/workflows/newest-pydantic.yml``) runs them first against the newest pydantic, before the cap moves.
"""

from __future__ import annotations

import functools
from typing import Annotated

import pytest
from annotated_types import Ge
from pydantic import BaseModel, TypeAdapter, ValidationError


def test_a_model_whose_init_is_marked_as_pydantics_own_is_checked_from_data_without_it() -> None:
    """A model whose own ``__init__`` carries ``__pydantic_base_init__`` is checked from data field by field.

    ``Choice`` takes its id and title by position, so pydantic must not call its ``__init__`` when it checks a saved
    choice: a missing title is pydantic's ``missing`` at ``title``, not a ``TypeError``.
    """

    class Pair(BaseModel):
        first: object
        second: str

        def __init__(self, first: object, second: str) -> None:
            super().__init__(first=first, second=second)

        __init__.__pydantic_base_init__ = True  # type: ignore[attr-defined]

    with pytest.raises(ValidationError) as caught:
        Pair.model_validate({"first": 1})

    assert [(fault["type"], fault["loc"]) for fault in caught.value.errors()] == [
        ("missing", ("second",))
    ]


def test_a_limit_a_schema_has_no_key_for_is_pydantics_partial_after_it() -> None:
    """A limit a schema has no key for, like ``ge`` on a ``str``, is pydantic's own comparison after the schema.

    The comparison is a function after the schema: a ``functools.partial`` of pydantic's validator, given the limit
    by name, with the limit in its metadata's ``pydantic_js_updates``.

    ``Param`` reads that function to refuse such a limit on one of pydantic's own kinds (``param_limit_not_supported``).
    A limit the schema has a key for is set on it instead, as ``ge`` on an ``int``.
    """
    schema = TypeAdapter(Annotated[str, Ge(0)]).core_schema
    function = schema.get("function", {}).get("function")

    assert schema["type"] == "function-after"
    assert isinstance(function, functools.partial)
    assert function.keywords == {"ge": 0}
    assert "pydantic_js_updates" in schema.get("metadata", {})
    assert TypeAdapter(Annotated[int, Ge(0)]).core_schema == {"type": "int", "ge": 0}
