"""What conductor relies on in pydantic that pydantic doesn't document.

Everything else conductor takes from pydantic is public: ``pydantic_core.core_schema``, ``GetCoreSchemaHandler``,
``TypeAdapter``, ``GenerateJsonSchema`` and a model's documented attributes. These are not, so a minor release of
pydantic may change them without notice. ``tests/test_core/test_pydantic_private.py`` checks each against the
installed pydantic, and fails naming the one that changed.

- ``validated_field_by_field`` marks a model's own ``__init__`` with pydantic's private ``__pydantic_base_init__``.
- ``limit_pydantic_compares`` recognises the check pydantic's private ``_known_annotated_metadata`` adds for a limit,
  like ``ge=0``, that a schema has no key of its own for.
- ``guessed_limit`` and ``without_guessed_key`` read the key pydantic guesses for such a limit in a JSON schema, from
  its private ``pydantic_js_updates``.
- ``with_described_classes`` changes what a class's own ``__get_pydantic_json_schema__`` returns, which pydantic keeps
  in a schema's private ``pydantic_js_functions``.
- ``validator_of_a_copy`` and ``serializer_of_a_copy`` turn off the reuse of what a class has built already, with the
  private ``_use_prebuilt`` of pydantic-core's classes.
- ``pydantic_error_keys`` reads pydantic's own list of its errors from its private ``_pydantic_core``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator, Mapping
from typing import Any, TypeVar

from pydantic_core import CoreConfig, CoreSchema, SchemaSerializer, SchemaValidator, _pydantic_core

#: The kinds of core schema whose length JSON Schema's ``minLength`` and ``maxLength`` count: a text's characters.
_TEXTS = ("str", "url", "multi-host-url")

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


def validator_of_a_copy(schema: CoreSchema, config: CoreConfig) -> SchemaValidator:
    """Returns the validator of a core schema with a changed copy of a pydantic class's schema in it.

    Pydantic-core checks a class that is built already by the validator the class keeps, and doesn't look at the
    schema it is given for it. So a change made in a copy of the class's schema would be ignored without a word.
    """
    return SchemaValidator(schema, config, _use_prebuilt=False)


def serializer_of_a_copy(schema: CoreSchema, config: CoreConfig) -> SchemaSerializer:
    """Returns the serializer of a core schema with a changed copy of a pydantic class's schema in it
    (``validator_of_a_copy``)."""
    return SchemaSerializer(schema, config, _use_prebuilt=False)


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


def guessed_limit(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Returns the limit of ``schema`` whose key in its JSON schema pydantic guesses wrong, as ``{"ge": 1}``, or ``{}``.

    Pydantic guesses a key for a limit it compares (``limit_pydantic_compares``). For a bound it is ``"ge"``, which
    JSON Schema doesn't have. For a length of anything but a list it is ``"minLength"``, which is right only for a
    text. It is ``{}`` too where a validator inside names another type for its JSON schema, since the limit is not one
    of that type.
    """
    if _wrong_guess(schema) is None or _input_type(schema) is not None:
        return {}
    return dict(schema["function"]["function"].keywords)


def without_guessed_key(schema: Any) -> Any:
    """Returns ``schema`` so that its JSON schema doesn't have the key pydantic guesses wrong (``guessed_limit``)."""
    guessed = _wrong_guess(schema)
    if guessed is None:
        return schema
    metadata = schema["metadata"]
    updates = {k: v for k, v in metadata["pydantic_js_updates"].items() if k != guessed}
    return {**schema, "metadata": {**metadata, "pydantic_js_updates": updates}}


def with_described_classes(schema: Any, change: Callable[[Any], Any]) -> Any:
    """Returns ``schema`` so that ``change`` is called with each JSON schema a class in it writes of itself.

    That is what a class's ``__get_pydantic_json_schema__`` returns. Pydantic looks a ``$ref`` in it up at once, so it
    can only be changed there, not once pydantic has written the whole.
    """
    metadata = schema.get("metadata", {})
    if not (functions := metadata.get("pydantic_js_functions")):
        return schema

    def changed(function: Callable[..., Any]) -> Callable[..., Any]:
        return lambda described, handler: change(function(described, handler))

    return {
        **schema,
        "metadata": {**metadata, "pydantic_js_functions": [changed(one) for one in functions]},
    }


@functools.cache
def pydantic_error_keys() -> Mapping[str, tuple[str, ...]]:
    """Returns the keys of the ``ctx`` of each of pydantic's own errors, by the error's code.

    ``greater_than_equal`` has ``ge``, and ``missing`` has none.
    """
    return {
        error["type"]: tuple(error["example_context"] or ())
        for error in _pydantic_core.list_all_errors()
    }


def _wrong_guess(schema: Mapping[str, Any]) -> str | None:
    """Returns the key pydantic guesses for the limit ``schema`` compares, or ``None`` when the guess is right."""
    limit = limit_pydantic_compares(schema)
    if limit is None:
        return None
    guessed = {"min_length": "minLength", "max_length": "maxLength"}.get(limit, limit)
    if guessed not in schema["metadata"]["pydantic_js_updates"]:
        return None
    checked = list(_wrapped(schema))[-1]
    written = _input_type(schema) or checked
    is_text = checked["type"] in _TEXTS and written["type"] in _TEXTS
    return None if guessed != limit and is_text else guessed


def _wrapped(schema: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    """Yields ``schema`` and, while it is a validator around another schema, that schema."""
    yield schema
    while schema["type"].startswith("function-") and "schema" in schema:
        schema = schema["schema"]
        yield schema


def _input_type(schema: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Returns the type a validator in ``schema`` names for its JSON schema (``json_schema_input_type``), if any.

    ``Any`` counts as none: it is what pydantic gives a ``PlainValidator`` that names no type.
    """
    named = (part.get("json_schema_input_schema") for part in _wrapped(schema))
    return next((one for one in named if one is not None and one["type"] != "any"), None)
