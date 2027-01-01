"""What conductor relies on in pydantic that pydantic doesn't document.

Everything else conductor takes from pydantic is public: ``pydantic_core.core_schema``, ``GetCoreSchemaHandler``,
``TypeAdapter``, ``GenerateJsonSchema`` and a model's documented attributes. These are not, so a minor release of
pydantic may change them without notice. ``tests/test_core/test_pydantic_private.py`` checks each against the
installed pydantic, and fails naming the one that changed.

- ``validated_field_by_field`` marks a model's own ``__init__`` with pydantic's private ``__pydantic_base_init__``.
- ``limit_pydantic_compares`` recognises the check pydantic's private ``_known_annotated_metadata`` adds for a limit,
  like ``ge=0``, that a schema has no key of its own for.
- ``checks_only_a_limit`` recognises the functions pydantic's private ``_validators`` checks a limit with.
- ``guessed_limit`` and ``without_guessed_key`` read the key pydantic guesses for such a limit in a JSON schema, from
  its private ``pydantic_js_updates``.
- ``with_described_classes`` changes what a class's own ``__get_pydantic_json_schema__`` returns, which pydantic keeps
  in a schema's private ``pydantic_js_functions``.
- ``schema_as_read`` changes the private ``_mode`` of pydantic's JSON schema generator for one part of a type.
- ``field_checks`` and ``checks_named_by`` read the metadata of pydantic's private ``PydanticMetadata``, such as the object a
  ``Field`` keeps its pattern and its rarer checks in.
- ``refused_by_pydantic`` tells the bare errors pydantic's private modules raise for a type from a host's own.
- ``class_without_a_schema`` finds the class such an error is about, which only the frame that raised it holds.
- ``fields_of_model`` reads a model's fields written as text with the function pydantic reads them by, from its private
  ``_fields``, since the public ``model_rebuild`` changes the class.
- ``pydantic_error_keys`` reads pydantic's own list of its errors from its private ``_pydantic_core``.
"""

from __future__ import annotations

import functools
import traceback
from collections.abc import Callable, Iterator, Mapping
from typing import Any, TypeVar, get_origin

from pydantic import BaseModel, Field, StringConstraints
from pydantic._internal import _validators
from pydantic._internal._config import ConfigWrapper
from pydantic._internal._fields import PydanticMetadata, rebuild_model_fields
from pydantic._internal._generics import get_model_typevars_map
from pydantic._internal._model_construction import unpack_lenient_weakvaluedict
from pydantic._internal._namespace_utils import NsResolver
from pydantic.errors import PydanticSchemaGenerationError, PydanticUserError
from pydantic.fields import FieldInfo
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaValue
from pydantic_core import _pydantic_core

#: The kinds of core schema whose length JSON Schema's ``minLength`` and ``maxLength`` count: a text's characters.
_TEXTS = ("str", "url", "multi-host-url")

#: Pydantic's own functions for a limit. The module's others make a value, and one of them calls a host's class.
_LIMIT_CHECKS = frozenset(
    {*_validators.NUMERIC_VALIDATOR_LOOKUP.values(), _validators.forbid_inf_nan_check}
)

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


def checks_only_a_limit(schema: Mapping[str, Any]) -> bool:
    """Says whether the function of ``schema`` is pydantic's own check of a limit, which measures or compares a value and
    hands it on as it is.

    It goes by the function itself, so a ``functools.partial`` of a host's is never taken for one.
    """
    if schema["type"] != "function-after":
        return False
    function = schema["function"]["function"]
    checked_by = function.func if isinstance(function, functools.partial) else function
    return any(checked_by is check for check in _LIMIT_CHECKS)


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


def schema_as_read(generator: GenerateJsonSchema, schema: Any) -> JsonSchemaValue:
    """Returns the JSON schema ``generator`` writes of ``schema`` for a value that is read, in whichever mode it is.

    A part of a value may be written as its type reads it, by none of the type's serializers, as a table's cell is.

    Args:
        generator: The generator writing the JSON schema of the whole type.
        schema: The core schema of the part.
    """
    mode = generator._mode
    generator._mode = "validation"
    try:
        return generator.generate_inner(schema)
    finally:
        generator._mode = mode


def field_checks(field: FieldInfo) -> Iterator[Any]:
    """Yields what a ``Field`` checks a value with, each check as it is written in ``Annotated`` by itself.

    A ``Field(ge=0, strict=True)`` keeps ``Ge(0)`` and ``Strict()`` in its ``metadata``. It keeps a pattern together with
    ``max_digits`` and the like, in one object of a private class, so the pattern is given as pydantic's own
    ``StringConstraints``.
    """
    for check in field.metadata:
        pattern = getattr(check, "pattern", None)
        if pattern is None:
            yield check
            continue
        yield StringConstraints(pattern=pattern)
        others: dict[str, Any] = {k: v for k, v in vars(check).items() if k != "pattern"}
        yield from Field(**others).metadata


def fields_of_model(model: type[BaseModel]) -> Mapping[str, FieldInfo]:
    """Returns the fields of ``model`` by name, each with its type, and leaves the class as it is.

    A model with a field written as text, such as ``"Filter"``, is incomplete until pydantic can read the text. Pydantic
    checks a type with such a model inside without completing it. ``model_rebuild`` would complete it, and then
    pydantic puts the schema kept on the class into the next type it builds, where a union told apart by a field may
    have lost that field. So the text is read here as pydantic reads it for a schema: in the model's own module, and
    where the class was written.

    Raises:
        NameError: The text names something that isn't defined.
    """
    if model.__pydantic_complete__:
        return model.model_fields
    written_in = unpack_lenient_weakvaluedict(model.__pydantic_parent_namespace__)
    fields, _ = rebuild_model_fields(
        model,
        config_wrapper=ConfigWrapper(model.model_config, check=False),
        ns_resolver=NsResolver(parent_namespace=written_in),
        typevars_map=get_model_typevars_map(model),
    )
    return fields


def checks_named_by(metadata: object) -> dict[str, Any]:
    """Returns the checks a piece of pydantic's own ``Annotated`` metadata sets, each by its name in ``Field``.

    ``Strict()`` gives ``{"strict": True}``, ``AllowInfNan(False)`` gives ``{"allow_inf_nan": False}``, and a
    ``StringConstraints`` those it sets. ``None`` is a check that isn't set, as ``condecimal(gt=0)`` keeps
    ``max_digits=None``. It is empty for any other metadata, such as a validator.
    """
    if not isinstance(metadata, (StringConstraints, PydanticMetadata)):
        return {}
    return {name: value for name, value in vars(metadata).items() if value is not None}


def refused_by_pydantic(error: Exception) -> str | None:
    """Returns why pydantic refused to build a type, or ``None`` when ``error`` isn't its own refusal.

    Pydantic raises a documented ``PydanticUserError`` for some mistakes and a bare ``TypeError`` or ``RuntimeError``
    for others, such as a discriminator two models share a value of. It has no mark that tells such an error from one
    a host's own ``__get_pydantic_core_schema__`` raises, so this looks at whose code raised it.
    """
    if isinstance(error, PydanticUserError):
        return error.message  # its text ends with a link beside it
    if not isinstance(error, (TypeError, RuntimeError)):
        return None
    *_, (frame, _) = traceback.walk_tb(error.__traceback__)
    raised_in = str(frame.f_globals.get("__name__"))
    return str(error) if raised_in.startswith("pydantic._internal.") else None


def class_without_a_schema(error: PydanticSchemaGenerationError) -> type | None:
    """Returns the class pydantic can't check, at any depth in the type it was given, such as a dataclass's field.

    The error names the class only inside a sentence, so it is taken from the function that raised the error. It is
    ``None`` when that was about something else, such as a ``5`` where a type should be.
    """
    *_, (frame, _) = traceback.walk_tb(error.__traceback__)
    if frame.f_code.co_name != "_unknown_type_schema":
        return None
    unknown = frame.f_locals.get("obj")
    cls = get_origin(unknown) or unknown
    return cls if isinstance(cls, type) else None


@functools.cache
def pydantic_error_keys() -> Mapping[str, tuple[str, ...]]:
    """Returns the keys of the ``ctx`` of each of pydantic's own errors, by the error's type.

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
