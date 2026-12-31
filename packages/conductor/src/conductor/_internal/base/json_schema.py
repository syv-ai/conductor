"""How pydantic's JSON schema generator is made to take a schema a host wrote with ``$ref``s of its own.

A host may describe a type with a whole JSON schema, such as another model's ``model_json_schema()``. Pydantic knows
only the definitions it wrote itself, and raises a ``KeyError`` for any other ``$ref``. Every JSON schema conductor
writes of a type is written by ``JsonSchemaOfParts`` or a subclass of it, which takes them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from pydantic.json_schema import (
    CoreRef,
    GenerateJsonSchema,
    JsonRef,
    JsonSchemaMode,
    JsonSchemaValue,
)
from pydantic_core import CoreSchema

from .hashing import json_hash
from .pydantic_private import with_described_classes

#: Where a definition of a schema is, before its name.
_DEFINITIONS = "#/$defs/"

#: Put before a ``$ref`` pydantic can't follow while it generates, and taken off after. Pydantic leaves a ``$ref`` to
#: another document alone, and this makes one of any.
_KEPT = "https://kept.invalid/"

#: The key put on a definition pydantic writes for a type alias, and taken off after. A definition a host wrote may
#: read the same, and doesn't get it.
_ALIAS = "conductor_alias"

#: The keywords of a JSON schema whose value is data, not a schema, so a ``$ref`` in it names nothing.
_DATA = frozenset({"const", "default", "enum", "examples"})

#: The keywords of a JSON schema whose value has schemas by names of the host's own, which may read like a keyword.
_BY_NAME = frozenset(
    {"$defs", "definitions", "dependentSchemas", "patternProperties", "properties"}
)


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


def _with_refs(part: Any, change: Callable[[str], str], *, by_name: bool = False) -> Any:
    """Returns a copy of ``part``, a JSON schema or a part of one, with ``change`` called on each ``$ref`` in it.

    A discriminator's ``mapping`` names schemas as a ``$ref`` does, so ``change`` is called on each text in it too.
    Anything else is left as it is, whatever it says, a ``mapping`` that isn't one included.

    Args:
        part: The schema, or a value inside one.
        change: Returns what to write for a ``$ref``.
        by_name: Whether the keys of ``part`` are names of the host's own, as those of ``properties`` are.
    """
    if isinstance(part, list | tuple):
        return type(part)(_with_refs(item, change) for item in part)
    if not isinstance(part, dict):
        return part
    changed: dict[Any, Any] = {}
    for key, value in part.items():
        if by_name:
            changed[key] = _with_refs(value, change)
        elif key == "$ref" and isinstance(value, str):
            changed[key] = change(value)
        elif (
            key == "discriminator"
            and isinstance(value, dict)
            and isinstance(mapping := value.get("mapping"), dict)
        ):
            refs = {
                tag: change(ref) if isinstance(ref, str) else ref for tag, ref in mapping.items()
            }
            changed[key] = {**value, "mapping": refs}
        elif key in _DATA:
            changed[key] = value
        else:
            changed[key] = _with_refs(value, change, by_name=key in _BY_NAME)
    return changed


def _without_aliases(written: JsonSchemaValue) -> JsonSchemaValue:
    """Returns the JSON schema ``written`` without the definitions pydantic wrote for type aliases (``_ALIAS``).

    ``{"Boss": {"$ref": "#/$defs/Person"}}`` says nothing that ``Person`` doesn't, so each ``$ref`` to ``Boss``
    becomes one to ``Person``.
    """
    # the root is an alias too, for a type that is one
    root = {key: value for key, value in written.items() if key != _ALIAS}
    definitions = root.get("$defs", {})
    stands_for = {
        f"{_DEFINITIONS}{name}": definition["$ref"]
        for name, definition in definitions.items()
        if isinstance(definition, dict) and _ALIAS in definition
    }
    if not stands_for:
        return root

    def followed(ref: str) -> str:
        while ref in stands_for:
            ref = stands_for[ref]
        return ref

    root["$defs"] = {
        name: definition
        for name, definition in definitions.items()
        if f"{_DEFINITIONS}{name}" not in stands_for
    }
    changed: JsonSchemaValue = _with_refs(root, followed)
    return changed


class JsonSchemaOfParts(GenerateJsonSchema):
    """Pydantic's JSON schema generator, changed to take a schema a host wrote with ``$ref``s of its own.

    Say a host describes a type with::

        {"properties": {"start": {"$ref": "#/$defs/Point"}}, "$defs": {"Point": {"type": "object"}}}

    Its definitions become definitions of the whole schema, where a ``$ref`` is looked up. Two that share a name and
    differ get longer names, as two models of one name do.

    A schema with a ``$ref`` that isn't simply one of its own definitions, such as ``"#"``, ``"#/definitions/Point"``
    or an anchor, is kept as the host wrote it, ``$defs`` included. Such a ``$ref`` may count from the root of the
    host's schema, so it is right where that is the whole, and a reader can't follow it deeper inside another type.

    A type alias of a class that refers to itself is written as the class, not as a definition of its own. Pydantic
    keeps such an alias on the class, conductor's own ``Fields`` (``Type``) among them, so the schema of
    ``list[Person]`` would have the definition or not by which types were built before it.
    """

    def generate(self, schema: CoreSchema, mode: JsonSchemaMode = "validation") -> JsonSchemaValue:
        """Returns the JSON schema of ``schema``, with each ``$ref`` pydantic can't follow as the host wrote it."""
        written: JsonSchemaValue = _with_refs(
            super().generate(schema, mode), lambda ref: ref.removeprefix(_KEPT)
        )
        return _without_aliases(written)

    def generate_inner(self, schema: Any) -> JsonSchemaValue:
        """Returns the schema of one part of a type, with what a host wrote in it made fit for the whole."""
        written = super().generate_inner(with_described_classes(schema, self._from_a_class))
        if "ref" in schema:
            name = self.json_to_defs_refs[JsonRef(written["$ref"])]
            if name in self.definitions:
                self.definitions[name] = self._fit(self.definitions[name])
                # a reference with a ref of its own is how pydantic builds a type alias
                if schema["type"] == "definition-ref":
                    self.definitions[name] = {**self.definitions[name], _ALIAS: True}
        return self._fit(written)

    def _from_a_class(self, written: JsonSchemaValue) -> JsonSchemaValue:
        """Returns what a class writes of itself, made fit for the whole, without a ``$ref`` pydantic would look up."""
        fit = self._fit(written)
        if str(fit.get("$ref", "")).startswith(_KEPT):
            rest = {key: value for key, value in fit.items() if key != "$ref"}
            return {"allOf": [{"$ref": fit["$ref"]}], **rest}
        return fit

    def _fit(self, written: JsonSchemaValue) -> JsonSchemaValue:
        """Returns ``written`` with its own ``$defs`` made the whole schema's, or as it is when it uses none of them.

        With a ``$ref`` in it that pydantic can't follow, it is kept whole, each such ``$ref`` marked with ``_KEPT``.
        """
        definitions = written.get("$defs")
        own = definitions if isinstance(definitions, dict) else {}
        told_apart = json_hash(own, 8) if own else ""
        names, refs = {}, {}
        for name in own:
            names[name], ref = self.get_cache_defs_ref_schema(CoreRef(f"{name}:{told_apart}"))
            refs[f"{_DEFINITIONS}{name}"] = ref["$ref"]
        met: set[str] = set()

        def shared(ref: str) -> str:
            met.add(ref)
            return refs.get(ref, ref)

        fit: JsonSchemaValue = _with_refs(written, shared)
        if any(ref not in refs and not self._follows(ref) for ref in met):
            kept: JsonSchemaValue = _with_refs(
                written, lambda ref: ref if self._follows(ref) else f"{_KEPT}{ref}"
            )
            return kept
        if met.isdisjoint(refs):
            return written
        for name, definition in fit.pop("$defs").items():
            self.definitions[names[name]] = definition
        return with_keys({"$ref": fit.pop("$ref")}, fit) if "$ref" in fit else fit

    def _follows(self, ref: str) -> bool:
        """Whether pydantic can follow ``ref``: one it wrote itself, or one to another document, which it leaves."""
        return ref in self.json_to_defs_refs or ref.startswith(("http://", "https://"))
