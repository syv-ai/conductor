"""How a type's JSON schema is written, so that every limit a developer sets shows in it.

Pydantic writes the JSON schema of a type, and says a limit with the keyword JSON Schema has for it: ``ge=0`` on an
``int`` is ``"minimum": 0``. JSON Schema has no keyword for some limits, such as the first date allowed. Pydantic
leaves such a limit out. ``DescribedJsonSchema`` writes it beside the rest, under the key ``x-limits``::

    {"type": "string", "format": "date", "x-limits": {"ge": "2026-01-01"}}

A program that doesn't know the key ignores it, as JSON Schema asks of every key a reader doesn't know.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from re import ASCII, DOTALL, IGNORECASE, MULTILINE, VERBOSE, Pattern
from typing import Any

from pydantic.json_schema import GenerateJsonSchema, JsonRef, JsonSchemaValue
from pydantic_core.core_schema import (
    BytesSchema,
    StringSchema,
)

from conductor._internal.base import limit_pydantic_compares, plain_json

#: The key of a JSON schema that has the limits JSON Schema has no keyword for, by the name each is set with.
_LIMITS_KEY = "x-limits"

#: The limits of a date, a time or a duration that say how early or how late it may be.
_BOUNDS = {"ge": "ge", "gt": "gt", "le": "le", "lt": "lt"}

_URL_LIMITS = {"allowed_schemes": "allowed_schemes", "host_required": "host_required"}

#: The limits JSON Schema has no keyword for, by the kind of core schema they are on: the core schema's key for each,
#: with the name ``x-limits`` gives it.
_WITHOUT_KEYWORD: Mapping[str, Mapping[str, str]] = {
    "date": {**_BOUNDS, "now_op": "now"},
    "datetime": {**_BOUNDS, "now_op": "now", "tz_constraint": "timezone"},
    "time": _BOUNDS,
    "timedelta": {**_BOUNDS, "multiple_of": "multiple_of"},
    # JSON Schema counts the characters of the base64 text, and the limit counts bytes
    "bytes": {"min_length": "min_length", "max_length": "max_length"},
    "str": {"ascii_only": "ascii_only"},
    "float": {"allow_inf_nan": "allow_inf_nan"},
    "decimal": {
        "max_digits": "max_digits",
        "decimal_places": "decimal_places",
        "allow_inf_nan": "allow_inf_nan",
    },
    "url": _URL_LIMITS,
    "multi-host-url": _URL_LIMITS,
}

#: The kinds of core schema whose length ``minLength`` and ``maxLength`` count: the characters of a text.
_TEXTS = ("str", "url", "multi-host-url")

#: The letter Python writes each flag of a pattern with that changes what the pattern matches, as in ``(?i)``.
_FLAG_LETTERS = {
    ASCII: "a",
    IGNORECASE: "i",
    MULTILINE: "m",
    DOTALL: "s",
    VERBOSE: "x",
}


def with_keys(written: JsonSchemaValue, added: Mapping[str, Any]) -> JsonSchemaValue:
    """Returns the JSON schema ``written`` with the keys ``added``.

    A schema that is a ``$ref``, like an enum's, is put in an ``allOf`` before anything is added beside it. JSON
    Schema draft-07 ignores every key beside a ``$ref``, so a form reading ``{"$ref": ..., "enum": ["red"]}`` that
    way would offer every member; ``{"allOf": [{"$ref": ...}], "enum": ["red"]}`` means the same in every draft.
    """
    if added and "$ref" in written:
        rest = {key: value for key, value in written.items() if key != "$ref"}
        written = {"allOf": [{"$ref": written["$ref"]}], **rest}
    return {**written, **added}


class DescribedJsonSchema(GenerateJsonSchema):
    """Pydantic's JSON schema generator, changed to write the limits JSON Schema has no keyword for.

    It reaches every part of a type, such as a list's item, a table's column and a field of a host's own model, since
    pydantic calls it for each. A host's own check, such as a ``pydantic.AfterValidator``, is a function, and no
    schema can say what it refuses.
    """

    def generate_inner(self, schema: Any) -> JsonSchemaValue:
        """Returns the schema of one part of a type, with the limits of that part JSON Schema has no keyword for.

        They are added once pydantic has written the part, a host's own ``json_schema_extra`` for it included, so
        they show whatever the host wrote. A part pydantic writes as a definition of its own has them there.
        """
        written = super().generate_inner(_without_guessed_key(schema))
        limits = _limits(schema)
        if not limits:
            return written
        if "ref" not in schema:
            return _with_limits(written, limits)
        name = self.json_to_defs_refs[JsonRef(written["$ref"])]
        self.definitions[name] = _with_limits(self.definitions[name], limits)
        return written

    def bytes_schema(self, schema: BytesSchema) -> JsonSchemaValue:
        # conductor writes bytes as base64 text wherever they are (JSON_CONFIG)
        return {"type": "string", "contentEncoding": "base64url"}

    def str_schema(self, schema: StringSchema) -> JsonSchemaValue:
        """Returns the schema of a text, without a pattern that has flags, which goes under ``x-limits``.

        JSON Schema's ``pattern`` has no flags, so ``re.compile("^a", re.IGNORECASE)`` written there would refuse
        ``"Ab"``, which the type takes. Python's ``(?i)^a`` isn't a pattern JavaScript can read.
        """
        written = super().str_schema(schema)
        if _flags(schema.get("pattern")):
            del written["pattern"]
        return written


def _flags(pattern: str | Pattern[str] | None) -> str:
    """Returns the flags ``pattern`` is compiled with as Python's letters for them, such as ``"im"``."""
    if not isinstance(pattern, Pattern):
        return ""
    return "".join(letter for flag, letter in _FLAG_LETTERS.items() if pattern.flags & flag)


def _limits(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Returns the limits of ``schema`` that JSON Schema has no keyword for, each as JSON, by its name.

    A field and a validator have those of the schema they wrap, unless it is a definition, which has its own.
    """
    kind, limits = schema["type"], dict[str, Any]()
    if kind == "default" or kind.endswith("-field") or kind.startswith("function-"):
        inner = schema.get("schema")
        if inner is not None and "ref" not in inner:
            limits = _limits(inner)
    for key, name in _WITHOUT_KEYWORD.get(kind, {}).items():
        if schema.get(key) is not None:
            limits[name] = plain_json(_in_utc(schema[key]))
    if kind == "str" and (flags := _flags(schema.get("pattern"))):
        limits |= {"pattern": schema["pattern"].pattern, "pattern_flags": flags}
    if _guessed_key(schema) is not None:
        for name, value in schema["function"]["function"].keywords.items():
            limits[name] = plain_json(_in_utc(value))
    return limits


def _guessed_key(schema: Mapping[str, Any]) -> str | None:
    """Returns the key pydantic guesses for a limit it checks with a function that compares, when the guess is wrong.

    It guesses ``"ge"`` for a bound on a host's own class, which JSON Schema doesn't have, and ``"minLength"`` for
    the length of anything but a list, which is right only for a text.
    """
    limit = limit_pydantic_compares(schema)
    if limit is None:
        return None
    guessed = {"min_length": "minLength", "max_length": "maxLength"}.get(limit, limit)
    if guessed not in schema["metadata"]["pydantic_js_updates"]:
        return None
    while schema["type"].startswith("function-") and "schema" in schema:
        schema = schema["schema"]
    return None if guessed != limit and schema["type"] in _TEXTS else guessed


def _without_guessed_key(schema: Any) -> Any:
    """Returns ``schema`` without the key pydantic guessed for its limit (``_guessed_key``)."""
    guessed = _guessed_key(schema)
    if guessed is None:
        return schema
    metadata = schema["metadata"]
    updates = {k: v for k, v in metadata["pydantic_js_updates"].items() if k != guessed}
    return {**schema, "metadata": {**metadata, "pydantic_js_updates": updates}}


def _with_limits(written: JsonSchemaValue, limits: Mapping[str, Any]) -> JsonSchemaValue:
    """Returns the JSON schema ``written`` with ``limits`` under ``x-limits``.

    They go over a host's own ``x-limits`` there, which keeps its other keys, or is replaced when it isn't an object.
    """
    hosts = written.get(_LIMITS_KEY)
    return with_keys(
        written, {_LIMITS_KEY: {**(hosts if isinstance(hosts, dict) else {}), **limits}}
    )


def _in_utc(value: Any) -> Any:
    """Returns ``value``, in UTC when it is a date and time with a zone.

    Python counts two such values of one moment equal, and may keep either hint for both, so each is written alike.
    """
    if not isinstance(value, datetime) or value.utcoffset() is None:
        return value
    try:
        return value.astimezone(UTC)
    except OverflowError:  # in UTC it is before year 1 or after year 9999
        return value
