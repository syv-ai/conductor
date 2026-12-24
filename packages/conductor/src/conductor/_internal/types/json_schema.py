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

from pydantic.json_schema import GenerateJsonSchema, JsonSchemaMode, JsonSchemaValue
from pydantic_core import CoreSchema
from pydantic_core.core_schema import (
    BytesSchema,
    DateSchema,
    DatetimeSchema,
    DecimalSchema,
    FloatSchema,
    MultiHostUrlSchema,
    StringSchema,
    TimedeltaSchema,
    TimeSchema,
    UrlSchema,
)

from conductor._internal.base import limit_pydantic_compares, plain_json

#: The key of a JSON schema that has the limits JSON Schema has no keyword for, by the name each is set with.
_LIMITS_KEY = "x-limits"

#: What a limit's key starts with until the whole JSON schema is written. A host may write an ``x-limits`` of its own,
#: which pydantic puts over any other, so conductor's limits are kept beside it and added at the end (``_gathered``).
_LIMIT = "conductor-limit:"

#: The key of a core schema's metadata that says its values are sized, so they take ``min_length`` and
#: ``max_length``, which count them with ``len()``: a table's schema sets it, and a table's length is its rows.
SIZED = "conductor_sized"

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

    def generate(self, schema: CoreSchema, mode: JsonSchemaMode = "validation") -> JsonSchemaValue:
        written: JsonSchemaValue = _gathered(super().generate(schema, mode))
        return written

    def generate_inner(self, schema: Any) -> JsonSchemaValue:
        """Returns the schema of one part of a type.

        Pydantic checks some limits with a function that compares, and guesses a key for each: ``"ge"`` for a bound on
        a host's own class, and ``"minLength"`` for a table's rows. JSON Schema has no such key, or gives it another
        meaning, so the limit goes with the others under ``x-limits``.
        """
        limit = limit_pydantic_compares(schema)
        guessed = {"min_length": "minLength", "max_length": "maxLength"}.get(limit or "", limit)
        if limit is None or (guessed != limit and not _is_sized(schema)):
            return super().generate_inner(schema)
        metadata = schema["metadata"]
        updates = {
            _LIMIT + limit if key == guessed else key: value
            for key, value in metadata["pydantic_js_updates"].items()
        }
        return super().generate_inner(
            {**schema, "metadata": {**metadata, "pydantic_js_updates": updates}}
        )

    def date_schema(self, schema: DateSchema) -> JsonSchemaValue:
        return _with_limits(super().date_schema(schema), schema)

    def datetime_schema(self, schema: DatetimeSchema) -> JsonSchemaValue:
        return _with_limits(super().datetime_schema(schema), schema)

    def time_schema(self, schema: TimeSchema) -> JsonSchemaValue:
        return _with_limits(super().time_schema(schema), schema)

    def timedelta_schema(self, schema: TimedeltaSchema) -> JsonSchemaValue:
        return _with_limits(super().timedelta_schema(schema), schema)

    def float_schema(self, schema: FloatSchema) -> JsonSchemaValue:
        return _with_limits(super().float_schema(schema), schema)

    def decimal_schema(self, schema: DecimalSchema) -> JsonSchemaValue:
        # pydantic writes a Decimal's number by float_schema, which would repeat allow_inf_nan inside it
        number = {key: value for key, value in schema.items() if key != "allow_inf_nan"}
        return _with_limits(super().decimal_schema(number), schema)  # type: ignore[arg-type]

    def url_schema(self, schema: UrlSchema) -> JsonSchemaValue:
        return _with_limits(super().url_schema(schema), schema)

    def multi_host_url_schema(self, schema: MultiHostUrlSchema) -> JsonSchemaValue:
        return _with_limits(super().multi_host_url_schema(schema), schema)

    def bytes_schema(self, schema: BytesSchema) -> JsonSchemaValue:
        # conductor writes bytes as base64 text wherever they are (JSON_CONFIG)
        return _with_limits({"type": "string", "contentEncoding": "base64url"}, schema)

    def str_schema(self, schema: StringSchema) -> JsonSchemaValue:
        """Returns the schema of a text, with a pattern that has flags under ``x-limits``.

        JSON Schema's ``pattern`` has no flags, so ``re.compile("^a", re.IGNORECASE)`` written there would refuse
        ``"Ab"``, which the type takes. Python's ``(?i)^a`` isn't a pattern JavaScript can read.
        """
        written, pattern = super().str_schema(schema), schema.get("pattern")
        flags = _flags(pattern) if isinstance(pattern, Pattern) else ""
        if not flags:
            return _with_limits(written, schema)
        flagged = {"pattern": written.pop("pattern"), "pattern_flags": flags}
        return _with_limits(written, schema, flagged)


def _flags(pattern: Pattern[str]) -> str:
    """Returns the flags of ``pattern`` as Python's letters for them, such as ``"im"``, or ``""`` for none."""
    return "".join(letter for flag, letter in _FLAG_LETTERS.items() if pattern.flags & flag)


def _with_limits(
    written: JsonSchemaValue, schema: Mapping[str, Any], more: Mapping[str, Any] | None = None
) -> JsonSchemaValue:
    """Returns the JSON schema ``written`` with the limits of ``schema`` that JSON Schema has no keyword for.

    Args:
        written: The JSON schema pydantic wrote for ``schema``.
        schema: The core schema, whose limits are keys of it.
        more: Other limits to write with them.
    """
    limits = {
        **(more or {}),
        **{
            name: plain_json(_in_utc(schema[key]))
            for key, name in _WITHOUT_KEYWORD[schema["type"]].items()
            if schema.get(key) is not None
        },
    }
    return {**written, **{_LIMIT + name: value for name, value in limits.items()}}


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


def _is_sized(schema: Mapping[str, Any]) -> bool:
    """Whether the limits in ``schema`` are around a schema whose values are sized (``SIZED``), such as a table's."""
    while schema["type"].startswith("function-") and "schema" in schema:
        schema = schema["schema"]
    return SIZED in schema.get("metadata", {})


def _gathered(written: Any) -> Any:
    """Returns the JSON schema ``written`` with the limits of each part gathered under its ``x-limits``.

    They go over a host's own ``x-limits`` there, which keeps its other keys, or is replaced when it isn't an object.
    """
    if isinstance(written, list):
        return [_gathered(part) for part in written]
    if not isinstance(written, dict):
        return written
    limits = {
        key.removeprefix(_LIMIT): value for key, value in written.items() if key.startswith(_LIMIT)
    }
    rest = {key: _gathered(value) for key, value in written.items() if not key.startswith(_LIMIT)}
    if not limits:
        return rest
    hosts = rest.get(_LIMITS_KEY)
    return with_keys(rest, {_LIMITS_KEY: {**(hosts if isinstance(hosts, dict) else {}), **limits}})
