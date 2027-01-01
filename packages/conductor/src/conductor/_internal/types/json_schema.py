"""How a type's JSON schema is written, so that every limit a developer sets shows in it.

Pydantic writes the JSON schema of a type, and says a limit with the keyword JSON Schema has for it: ``ge=0`` on an
``int`` is ``"minimum": 0``. JSON Schema has no keyword for some limits, such as the first date allowed. Pydantic
leaves such a limit out. ``DescribedJsonSchema`` writes it beside the rest, under the key ``x-limits``::

    {"type": "string", "format": "date", "x-limits": {"ge": "2026-01-01"}}

A program that doesn't know the key ignores it, as JSON Schema asks of every key a reader doesn't know.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from re import ASCII, DOTALL, IGNORECASE, MULTILINE, VERBOSE, Pattern
from typing import Any

from pydantic.json_schema import JsonRef, JsonSchemaMode, JsonSchemaValue
from pydantic_core import to_jsonable_python
from pydantic_core.core_schema import (
    BytesSchema,
    EnumSchema,
    StringSchema,
    TaggedUnionSchema,
)

from conductor._internal.base import (
    JsonSchemaOfParts,
    enum_members,
    guessed_limit,
    plain_json,
    with_keys,
    without_guessed_key,
)

from .choice import Choice
from .param import CHOICES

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

#: The limits that have a keyword where a value is given and none where it is written: a decimal may be given as a
#: number, and is written as text, which has no keyword for a bound.
_WITHOUT_KEYWORD_WRITTEN: Mapping[str, Mapping[str, str]] = {
    "decimal": {**_BOUNDS, "multiple_of": "multiple_of"}
}

#: The letter Python writes each flag of a pattern with that changes what the pattern matches, as in ``(?i)``.
_FLAG_LETTERS = {
    ASCII: "a",
    IGNORECASE: "i",
    MULTILINE: "m",
    DOTALL: "s",
    VERBOSE: "x",
}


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


class MadeTitle(str):
    """A title pydantic made from a field's name, as ``"Due date"`` from ``due_date``, which nobody wrote."""

    __slots__ = ()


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
            return lambda schema: _with_limits(write(schema), _limits(schema, self.mode))

        methods = super().build_schema_type_to_method()
        return {
            kind: with_limits(write) if kind in _WITHOUT_KEYWORD else write
            for kind, write in methods.items()
        }

    def get_title_from_name(self, name: str) -> str:
        """Returns the title pydantic gives a field whose author gave it none, told apart from one that is written."""
        return MadeTitle(super().get_title_from_name(name))

    def generate_inner(self, schema: Any) -> JsonSchemaValue:
        """Returns the schema of one part of a type, with the limits of that part JSON Schema has no keyword for.

        They are put there again once pydantic has written the part, a host's own ``json_schema_extra`` for it
        included, so they show whatever the host wrote. A part pydantic writes as a definition of its own has them
        there.
        """
        written = super().generate_inner(without_guessed_key(schema))
        if "ref" not in schema:
            return self.with_what_is_left_out(written, schema)
        name = self.json_to_defs_refs[JsonRef(written["$ref"])]
        self.definitions[name] = self.with_what_is_left_out(self.definitions[name], schema)
        return written

    def with_what_is_left_out(
        self, written: JsonSchemaValue, schema: Mapping[str, Any]
    ) -> JsonSchemaValue:
        """Returns ``written``, pydantic's JSON schema of the part ``schema``, with what pydantic left out of it."""
        return _with_limits(written, _limits(schema, self.mode))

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

    def tagged_union_schema(self, schema: TaggedUnionSchema) -> JsonSchemaValue:
        """Returns the schema of a union told apart by a field, which says that a value has that field.

        Without it pydantic can't pick a member, so it refuses the value, also when the field has a default. A model's
        own schema is the same alone, where the default counts, so the union says it.
        """
        written = super().tagged_union_schema(schema)
        told_apart_by = written.get("discriminator", {}).get("propertyName")
        return with_keys(written, {"required": [told_apart_by]} if told_apart_by else {})


class WordedJsonSchema(DescribedJsonSchema):
    """The JSON schema generator of a whole graph's inputs or outputs, which also says what each choice means.

    JSON Schema's ``enum`` has the ids alone. An editor reads the rest in the ``choices`` of a ``PortDescription``, of a
    port and of each field. A model is given the JSON schema and nothing else, so here the ``description`` of the part
    with the choices has a line for each (``words_of_choices``). A class is one definition, so its fields' choices are
    written once, however many places it is used in.
    """

    def with_what_is_left_out(
        self, written: JsonSchemaValue, schema: Mapping[str, Any]
    ) -> JsonSchemaValue:
        """Returns what ``DescribedJsonSchema`` does, with the words of the part's choices.

        A field's own ``description`` replaces that of the part it wraps, so the words are put there again.
        """
        written = super().with_what_is_left_out(written, schema)
        words = words_of_choices(_choices(schema, self.mode))
        said = written.get("description", "")
        if said.endswith(words):  # also when there are none
            return written
        return with_keys(written, {"description": f"{said}\n{words}" if said else words})


def words_of_choices(choices: Iterable[Choice]) -> str:
    """Returns a line for each choice that has a title other than its id, or a description.

    It is as ``pg: Postgres - One server, SQL``, without the title or the description where there is none to say.
    """
    lines = []
    for choice in choices:
        known = str(choice.id)
        said = [text for text in (choice.title, choice.description) if text and text != known]
        if said:
            lines.append(f"{known}: {' - '.join(said)}")
    return "\n".join(lines)


def _choices(schema: Mapping[str, Any], mode: JsonSchemaMode) -> tuple[Choice, ...]:
    """Returns the choices a ``Param`` gave ``schema``, or the schema it is described by (``_described_by``)."""
    if (kept := schema.get("metadata", {}).get(CHOICES)) is not None:
        read: tuple[Choice, ...] = kept[1]
        return read
    inner = _described_by(schema, mode)
    return () if inner is None or "ref" in inner else _choices(inner, mode)


def _flags(pattern: str | Pattern[str] | None) -> str:
    """Returns the flags ``pattern`` is compiled with as Python's letters for them, such as ``"im"``."""
    if not isinstance(pattern, Pattern):
        return ""
    return "".join(letter for flag, letter in _FLAG_LETTERS.items() if pattern.flags & flag)


def _limits(schema: Mapping[str, Any], mode: JsonSchemaMode) -> dict[str, Any]:
    """Returns the limits of ``schema`` that JSON Schema has no keyword for, each as JSON, by its name.

    A field, a validator and the like have those of the schema they are described by (``_described_by``), unless it is
    a definition, which has its own. A type that is written as another has none of its own where it is written: a date
    with a ``pydantic.PlainSerializer`` that gives a number is described as a number, which no date bounds.
    """
    if mode == "serialization" and _written_as_another(schema):
        return {}
    kind, inner = schema["type"], _described_by(schema, mode)
    limits = {} if inner is None or "ref" in inner else _limits(inner, mode)
    without_keyword = dict(_WITHOUT_KEYWORD.get(kind, {}))
    if mode == "serialization":
        without_keyword |= _WITHOUT_KEYWORD_WRITTEN.get(kind, {})
    for key, name in without_keyword.items():
        if schema.get(key) is not None:
            limits[name] = plain_json(_in_utc(schema[key]))
    if kind == "str" and (flags := _flags(schema.get("pattern"))):
        limits |= {"pattern": schema["pattern"].pattern, "pattern_flags": flags}
    for name, value in guessed_limit(schema).items():
        limits[name] = plain_json(_in_utc(value))
    return limits


def _written_as_another(schema: Mapping[str, Any]) -> bool:
    """Whether a value of ``schema`` is written by a serializer that names the type it writes."""
    serializer = schema.get("serialization", {})
    return serializer.get("type") in ("format", "to-string", "model") or (
        serializer.get("return_schema") is not None
    )


def _described_by(schema: Mapping[str, Any], mode: JsonSchemaMode) -> Mapping[str, Any] | None:
    """Returns the schema inside ``schema`` whose JSON schema pydantic writes for the whole, or ``None``.

    That is what a field, a default or a validator wraps, but for a value someone gives the input type a validator
    names for its JSON schema, where it names one. Of a schema with two sides it is the one pydantic's generator picks.
    Of a chain it is the first step for a value someone gives, and the last for one that is written.
    """
    kind = schema["type"]
    if kind == "json-or-python":
        side: Mapping[str, Any] = schema["json_schema"]
        return side
    if kind == "lax-or-strict":
        side = schema["strict_schema" if schema.get("strict") else "lax_schema"]
        return side
    if kind == "chain":
        side = schema["steps"][0 if mode == "validation" else -1]
        return side
    if kind == "default" or kind.endswith("-field") or kind.startswith("function-"):
        given = schema.get("json_schema_input_schema") if mode == "validation" else None
        return given or schema.get("schema")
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
