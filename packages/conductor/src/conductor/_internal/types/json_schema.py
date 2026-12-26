"""How a type's JSON schema is written, so that every limit a developer sets shows in it.

Pydantic writes the JSON schema of a type, and says a limit with the keyword JSON Schema has for it: ``ge=0`` on an
``int`` is ``"minimum": 0``. JSON Schema has no keyword for some limits, such as the first date allowed. Pydantic
leaves such a limit out. ``DescribedJsonSchema`` writes it beside the rest, under the key ``x-limits``::

    {"type": "string", "format": "date", "x-limits": {"ge": "2026-01-01"}}

A program that doesn't know the key ignores it, as JSON Schema asks of every key a reader doesn't know.

A host may write the JSON schema of a type itself. ``JsonSchemaOfParts`` takes one that has definitions of its own.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from re import ASCII, DOTALL, IGNORECASE, MULTILINE, VERBOSE, Pattern
from typing import Any

from pydantic.json_schema import CoreRef, GenerateJsonSchema, JsonRef, JsonSchemaValue
from pydantic_core import to_jsonable_python
from pydantic_core.core_schema import (
    BytesSchema,
    EnumSchema,
    StringSchema,
)

from conductor._internal.base import (
    enum_members,
    guessed_limit,
    json_hash,
    plain_json,
    with_described_classes,
    without_guessed_key,
)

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


def takes_null(written: JsonSchemaValue) -> bool:
    """Returns whether the JSON schema ``written`` takes ``null``.

    ``{}`` takes any value, ``null`` among them. ``{"anyOf": [{"type": "integer"}, {"type": "null"}]}`` takes it, and
    ``{"type": "integer"}`` doesn't. For a schema with ``not`` or ``if``, which only a host writes, the answer is no
    without looking further: saying ``| None`` once more than needed does no harm.
    """
    definitions = written.get("$defs", {})

    def taken(part: Any, inside: frozenset[str]) -> bool:
        """Whether ``part`` takes ``null``, read inside the definitions ``inside``. One that leads back to itself, or
        that isn't there, doesn't say so."""
        if isinstance(part, bool):
            return part
        if "not" in part or "if" in part:
            return False
        if "$ref" in part:
            name = part["$ref"].rpartition("/")[2]
            if name in inside or name not in definitions:
                return False
            if not taken(definitions[name], inside | {name}):
                return False
        kinds = part.get("type", "null")
        return (
            "null" in ([kinds] if isinstance(kinds, str) else kinds)
            and None in part.get("enum", [None])
            and part.get("const") is None
            and all(taken(each, inside) for each in part.get("allOf", []))
            and ("anyOf" not in part or any(taken(each, inside) for each in part["anyOf"]))
            and ("oneOf" not in part or sum(taken(each, inside) for each in part["oneOf"]) == 1)
        )

    return taken(written, frozenset())


class JsonSchemaOfParts(GenerateJsonSchema):
    """Pydantic's JSON schema generator, changed to take a schema a host wrote with definitions of its own.

    A host describes a type of its own with a whole JSON schema, such as another model's ``model_json_schema()``::

        {"properties": {"start": {"$ref": "#/$defs/Point"}}, "$defs": {"Point": {"type": "object"}}}

    Pydantic knows only the definitions it wrote, and raises a ``KeyError`` for the ``$ref``. So the host's become
    definitions of the whole schema, where a ``$ref`` is looked up. Two that share a name and differ get longer names,
    as two models of one name do.
    """

    def generate_inner(self, schema: Any) -> JsonSchemaValue:
        """Returns the schema of one part of a type, with the definitions a host wrote in it made the whole's."""
        written = super().generate_inner(with_described_classes(schema, self._shared))
        if "ref" in schema:
            name = self.json_to_defs_refs[JsonRef(written["$ref"])]
            if name in self.definitions:
                self.definitions[name] = self._shared(self.definitions[name])
        return self._shared(written)

    def _shared(self, written: JsonSchemaValue) -> JsonSchemaValue:
        """Returns ``written`` without its ``$defs``, which are added to the whole schema's definitions."""
        own = written.get("$defs")
        if own is None:
            return written
        told_apart = json_hash(own, 8)
        names, refs = {}, {}
        for name in own:
            names[name], ref = self.get_cache_defs_ref_schema(CoreRef(f"{name}:{told_apart}"))
            refs[f"#/$defs/{name}"] = ref["$ref"]

        def renamed(part: Any) -> Any:
            # a discriminator's mapping names a definition by the same text as a $ref does
            if isinstance(part, str):
                return refs.get(part, part)
            if isinstance(part, dict):
                return {key: renamed(value) for key, value in part.items()}
            if isinstance(part, list | tuple):
                return [renamed(item) for item in part]
            return part

        for name, definition in own.items():
            self.definitions[names[name]] = renamed(definition)
        rest = renamed({key: value for key, value in written.items() if key != "$defs"})
        return with_keys({"$ref": rest.pop("$ref")}, rest) if "$ref" in rest else rest


class DescribedJsonSchema(JsonSchemaOfParts):
    """The JSON schema generator of a port's type, which also writes the limits JSON Schema has no keyword for.

    It reaches every part of a type, such as a list's item, a table's column and a field of a host's own model, since
    pydantic calls it for each. A host's own check, such as a ``pydantic.AfterValidator``, is a function, and no
    schema can say what it refuses.
    """

    def build_schema_type_to_method(self) -> dict[Any, Callable[[Any], JsonSchemaValue]]:
        """Returns pydantic's method for each kind of core schema, each changed to add the limits of its schema.

        A host's own ``__get_pydantic_json_schema__`` may hand any core schema to its handler, which calls these
        methods and not ``generate_inner``.
        """

        def with_limits(
            write: Callable[[Any], JsonSchemaValue],
        ) -> Callable[[Any], JsonSchemaValue]:
            return lambda schema: _with_limits(write(schema), _limits(schema))

        methods = super().build_schema_type_to_method()
        return {
            kind: with_limits(write) if kind in _WITHOUT_KEYWORD else write
            for kind, write in methods.items()
        }

    def generate_inner(self, schema: Any) -> JsonSchemaValue:
        """Returns the schema of one part of a type, with the limits of that part JSON Schema has no keyword for.

        They are put there again once pydantic has written the part, a host's own ``json_schema_extra`` for it
        included, so they show whatever the host wrote. A part pydantic writes as a definition of its own has them
        there.
        """
        written = super().generate_inner(without_guessed_key(schema))
        limits = _limits(schema)
        if "ref" not in schema:
            return _with_limits(written, limits)
        if limits:
            name = self.json_to_defs_refs[JsonRef(written["$ref"])]
            self.definitions[name] = _with_limits(self.definitions[name], limits)
        return written

    def bytes_schema(self, schema: BytesSchema) -> JsonSchemaValue:
        # conductor writes bytes as base64 text wherever they are (JSON_CONFIG)
        return {"type": "string", "contentEncoding": "base64url"}

    def enum_schema(self, schema: EnumSchema) -> JsonSchemaValue:
        # a reader may refuse an "enum" that lists a value twice
        return super().enum_schema({**schema, "members": enum_members(schema)})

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

    A field, a validator and the like have those of the schema they are described by (``_described_by``), unless it is
    a definition, which has its own.
    """
    kind, inner = schema["type"], _described_by(schema)
    limits = {} if inner is None or "ref" in inner else _limits(inner)
    for key, name in _WITHOUT_KEYWORD.get(kind, {}).items():
        if schema.get(key) is not None:
            limits[name] = plain_json(_in_utc(schema[key]))
    if kind == "str" and (flags := _flags(schema.get("pattern"))):
        limits |= {"pattern": schema["pattern"].pattern, "pattern_flags": flags}
    for name, value in guessed_limit(schema).items():
        limits[name] = plain_json(_in_utc(value))
    return limits


def _described_by(schema: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Returns the schema inside ``schema`` whose JSON schema pydantic writes for the whole, or ``None``.

    That is what a field, a default or a validator wraps, but the input type a validator names for its JSON schema
    where it names one. Of a schema with two sides it is the one pydantic's generator picks, and of a chain the
    first step.
    """
    kind = schema["type"]
    if kind == "json-or-python":
        side: Mapping[str, Any] = schema["json_schema"]
        return side
    if kind == "lax-or-strict":
        side = schema["strict_schema" if schema.get("strict") else "lax_schema"]
        return side
    if kind == "chain":
        side = schema["steps"][0]
        return side
    if kind == "default" or kind.endswith("-field") or kind.startswith("function-"):
        return schema.get("json_schema_input_schema") or schema.get("schema")
    return None


def _with_limits(written: JsonSchemaValue, limits: Mapping[str, Any]) -> JsonSchemaValue:
    """Returns the JSON schema ``written`` with ``limits``, if there are any, under ``x-limits``.

    They go over a host's own ``x-limits`` there, which keeps its other keys, or is replaced when it isn't an object.
    A host's key that isn't text is made the text JSON has for it, since pydantic sorts the keys.
    """
    if not limits:
        return written
    hosts = written.get(_LIMITS_KEY)
    kept = hosts if isinstance(hosts, dict) else {}
    as_text = {next(iter(to_jsonable_python({key: None}))): value for key, value in kept.items()}
    return with_keys(written, {_LIMITS_KEY: {**as_text, **limits}})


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
