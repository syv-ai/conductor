"""How a type's JSON schema is written, so that every limit a developer sets shows in it.

Pydantic writes the JSON schema of a type, and says a limit with the keyword JSON Schema has for it: ``ge=0`` on an
``int`` is ``"minimum": 0``. JSON Schema has no keyword for some limits, such as the first date allowed. Pydantic
leaves such a limit out. ``DescribedJsonSchema`` writes it beside the rest, under the key ``x-limits``::

    {"type": "string", "format": "date", "x-limits": {"ge": "2026-01-01"}}

A program that doesn't know the key ignores it, as JSON Schema asks of every key a reader doesn't know.
"""

from __future__ import annotations

from collections.abc import Mapping
from re import ASCII, DOTALL, IGNORECASE, MULTILINE, VERBOSE, Pattern
from typing import Any

from pydantic.json_schema import GenerateJsonSchema, JsonSchemaValue
from pydantic_core.core_schema import (
    BytesSchema,
    DateSchema,
    DatetimeSchema,
    DecimalSchema,
    FloatSchema,
    StringSchema,
    TimedeltaSchema,
    TimeSchema,
    UrlSchema,
)

from conductor._internal.base import limit_pydantic_compares, plain_json

#: The key of a JSON schema that has the limits JSON Schema has no keyword for, by the name each is set with.
_LIMITS_KEY = "x-limits"

#: The limits of a date, a time or a duration that say how early or how late it may be.
_BOUNDS = {"ge": "ge", "gt": "gt", "le": "le", "lt": "lt"}

#: The limits JSON Schema has no keyword for, by the kind of core schema they are on: the core schema's key for each,
#: with the name ``x-limits`` gives it.
_WITHOUT_KEYWORD: Mapping[str, Mapping[str, str]] = {
    "date": {**_BOUNDS, "now_op": "now"},
    "datetime": {**_BOUNDS, "now_op": "now", "tz_constraint": "timezone"},
    "time": {**_BOUNDS, "tz_constraint": "timezone"},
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
    "url": {"allowed_schemes": "allowed_schemes", "host_required": "host_required"},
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

    def generate_inner(self, schema: Any) -> JsonSchemaValue:
        """Returns the schema of one part of a type.

        Pydantic compares a host's own class with a bound by a function, and writes the bound as a key of its own,
        ``"ge"``, that JSON Schema doesn't have. It goes under ``x-limits`` with the others.
        """
        written = super().generate_inner(schema)
        bound = limit_pydantic_compares(schema)
        if bound is None or bound not in written:
            return written
        rest = {key: value for key, value in written.items() if key not in (bound, _LIMITS_KEY)}
        limits = {**written.get(_LIMITS_KEY, {}), bound: written[bound]}
        return with_keys(rest, {_LIMITS_KEY: limits})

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

    def bytes_schema(self, schema: BytesSchema) -> JsonSchemaValue:
        written = super().bytes_schema(schema)
        counted_in_text = self.ValidationsMapping.bytes.values()
        return _with_limits(
            {key: value for key, value in written.items() if key not in counted_in_text}, schema
        )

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
            name: plain_json(schema[key])
            for key, name in _WITHOUT_KEYWORD[schema["type"]].items()
            if schema.get(key) is not None
        },
    }
    return with_keys(written, {_LIMITS_KEY: limits}) if limits else written
