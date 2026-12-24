"""What conductor relies on in pydantic that pydantic doesn't document.

Everything else conductor takes from pydantic is public: ``pydantic_core.core_schema``, ``GetCoreSchemaHandler``,
``TypeAdapter``, ``GenerateJsonSchema`` and a model's documented attributes. These two are not, so a minor release of
pydantic may change them without notice. ``tests/test_core/test_pydantic_private.py`` checks each against the
installed pydantic, and fails naming the one that changed.

- ``validated_field_by_field`` marks a model's own ``__init__`` with pydantic's private ``__pydantic_base_init__``.
- ``limit_pydantic_compares`` recognises the check pydantic's private ``_known_annotated_metadata`` adds for a limit,
  like ``ge=0``, that a schema has no key of its own for.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

_Init = TypeVar("_Init", bound=Callable[..., None])


def validated_field_by_field(init: _Init) -> _Init:
    """Marks a pydantic model's own ``__init__`` so that pydantic checks the model from data without calling it.

    Pydantic calls a model's own ``__init__`` with the fields as keywords when it checks the model from data, such as
    a saved run's. An ``__init__`` that takes its fields by position then raises a ``TypeError`` for a missing one,
    where pydantic would say ``missing`` at the field. Pydantic marks its own ``BaseModel.__init__`` this way, so a
    model marked so is checked field by field, as one with no ``__init__`` of its own is.
    """
    init.__pydantic_base_init__ = True  # type: ignore[attr-defined]  # pydantic's marker, read when it builds the class
    return init


def limit_pydantic_compares(schema: Mapping[str, Any]) -> str | None:
    """Returns the limit ``schema`` compares each value with, when it is pydantic's own comparison for a limit.

    Where a schema has no key for a limit, as ``str`` has none for ``ge``, pydantic wraps it in a function after it:
    a ``functools.partial`` of pydantic's own comparison, given the limit by name (``ge=0``), with the limit kept for
    the JSON schema in its metadata (``pydantic_js_updates``). ``None`` for any other schema.
    """
    # a call schema, which a host's class may build, has the function itself as its "function"
    if schema["type"] != "function-after":
        return None
    function = schema["function"].get("function")
    if (
        isinstance(function, functools.partial)
        and len(function.keywords) == 1
        and "pydantic_js_updates" in schema.get("metadata", {})
    ):
        return str(next(iter(function.keywords)))
    return None
