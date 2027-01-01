"""What a port's value is made of: the fields of a model, and the members of a union of models.

A person fills in a model field by field, and picks one of a union first. So a description has a description of each
field (``fields``) and of each member (``one_of``), each a ``PortDescription`` of its own.

Two things are read side by side. The port's JSON schema says what a field takes. Its own schema, whether it is
required, its default, its title and its description are read there, so nothing here says more than the type does. The
field's hint says the rest, as a port's hint does: its type, its widget, and the titles of its choices.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, NamedTuple
from weakref import WeakKeyDictionary

from pydantic import MISSING
from pydantic.json_schema import JsonSchemaMode, JsonSchemaValue

from conductor._internal.base import part_of, with_keys
from conductor._internal.problem import NodeDeclarationError
from conductor._internal.types import (
    MadeTitle,
    Type,
    aliased,
    is_alias,
    split_hint,
    type_fields,
    union_members,
)

from .describe import PortDescription
from .type import Port

#: What a description says beside ``json_schema``, so the schema of a field is without them.
_SAID_BESIDE = ("title", "description", "default")

#: The parts of each type described so far, by mode. Many ports are of one type, and a run asks one question many times.
_DESCRIBED: WeakKeyDictionary[Type, dict[JsonSchemaMode, dict[str, Any]]] = WeakKeyDictionary()


class _Written(NamedTuple):
    """The JSON schema of one member of a value's type, or of the value itself when its type is no union.

    Attributes:
        schema: The schema, with what the schemas around it require too.
        name: The name of the definition it is, which no other member has. ``None`` for one written in place.
        inside: The names of the definitions that were followed to it.
    """

    schema: JsonSchemaValue
    name: str | None
    inside: tuple[str, ...]


def parts_of(value_type: Type, mode: JsonSchemaMode) -> dict[str, Any]:
    """Returns the ``fields`` or the ``one_of`` of a value of ``value_type``, by that name, or nothing for a type that
    has neither.

    Args:
        value_type: The type of one value of a port.
        mode: Whether to describe a value someone gives, or one conductor writes, as for ``Type.json_schema``.
    """
    by_mode = _DESCRIBED.setdefault(value_type, {})
    if mode not in by_mode:
        by_mode[mode] = _parts(value_type.hint, value_type.json_schema(mode))
    return by_mode[mode]


def _parts(hint: Any, schema: JsonSchemaValue) -> dict[str, Any]:
    """Returns what ``parts_of`` does, for a value at any depth of a port's.

    Args:
        hint: The type of the value.
        schema: The JSON schema of the value, with the definitions it uses.
    """
    members = list(_members(hint))
    written = [one for one in _written_members(schema, schema) if one.schema.get("type") != "null"]
    if len(written) != len(members) or not all(map(type_fields, members)):
        return {}
    if len(members) == 1:
        return {"fields": _fields(members[0], written[0], schema)}
    names = [one.name for one in written if one.name is not None]
    if len(names) < len(members):
        return {}
    return {
        "one_of": [
            PortDescription(
                name=name,
                title=Type(member).title,
                description=one.schema.get("description"),
                is_series=False,
                type=Type(member).id,
                json_schema=part_of(schema, one.schema),
                required=True,
                takes_any=Type(member).takes_any,
                fields=_fields(member, one, schema),
            )
            for name, member, one in zip(names, members, written, strict=True)
        ]
    }


def _fields(
    declaring: Any, written: _Written, schema: JsonSchemaValue
) -> list[PortDescription] | None:
    """Returns a description of each field of ``declaring``, or ``None`` when they can't all be described.

    They can where the JSON schema is an object of just those fields, and each is of a type an input could have. A
    ``RootModel``'s schema is no such object, and a model may hold a class its config lets through unchecked.

    Args:
        declaring: The model, dataclass or ``TypedDict``.
        written: Its JSON schema.
        schema: The schema ``written`` is in, with the definitions it uses.
    """
    hints, properties = type_fields(declaring), written.schema.get("properties", {})
    if hints.keys() != properties.keys():
        return None
    try:
        return [
            _field(
                Port(name, hint, is_output=False),
                part_of(schema, properties[name]),
                required=name in written.schema.get("required", []),
                inside=written.inside,
            )
            for name, hint in hints.items()
        ]
    except NodeDeclarationError:  # a field no input could be
        return None


def _field(
    port: Port, written: JsonSchemaValue, *, required: bool, inside: tuple[str, ...]
) -> PortDescription:
    """Returns the description of one field.

    One whose type leads back to the type it is in has no parts of its own. Every type that holds itself comes back
    to a definition it is inside of, so a description always ends.

    Args:
        port: The field as an input of its type, for what its hint says.
        written: Its JSON schema, with the definitions it uses.
        required: Whether the JSON schema of the value it is in requires it.
        inside: The names of the definitions that lead to the value it is in.
    """
    title, choices, widget = written.get("title"), port.type.choices, port.param.widget
    parts: dict[str, Any] = {}
    leads_back = not written.get("$defs", {}).keys().isdisjoint(inside)
    if choices is None and not leads_back:
        parts = _parts(port.type.hint, _one_item(written) if port.is_series else written)
    return PortDescription(
        name=port.name,
        title=None if isinstance(title, MadeTitle) else title,
        description=written.get("description"),
        is_series=port.is_series,
        type=port.type.id,
        json_schema={key: value for key, value in written.items() if key not in _SAID_BESIDE},
        required=required,
        default=written.get("default", MISSING),
        choices=choices,
        suggestions=port.suggestions,
        widget=None if widget is None else widget.model_dump(mode="json"),
        takes_any=port.whole.takes_any,
        **parts,
    )


def _one_item(written: JsonSchemaValue) -> JsonSchemaValue:
    """Returns the JSON schema of one item of a ``Series``, whose own is ``written``.

    It is ``{}``, which says nothing of an item, when a host described the ``Series`` as something else than a list.
    """
    for one in _written_members(written, written):
        if "items" in one.schema:
            return part_of(written, one.schema["items"])
    return {}


def _members(hint: Any, within: tuple[Any, ...] = ()) -> Iterator[Any]:
    """Yields each type a value of ``hint`` may be of, but ``None``, with what a ``type`` alias stands for.

    ``within`` are the aliases ``hint`` is a member of, so one that is a member of itself ends.
    """
    for member in union_members(split_hint(hint)[0]):
        bare = split_hint(member)[0]
        if is_alias(bare) and bare not in within:
            yield from _members(aliased(bare), (*within, bare))
        elif len(union_members(bare)) > 1:  # a union written inside another
            yield from _members(bare, within)
        elif bare is not type(None):
            yield bare


def _written_members(
    part: JsonSchemaValue,
    whole: JsonSchemaValue,
    name: str | None = None,
    inside: tuple[str, ...] = (),
) -> Iterator[_Written]:
    """Yields each schema a value of ``part`` passes one of, with each ``$ref`` followed into ``whole``.

    What ``part`` requires beside a ``$ref`` or a union, each of them requires too.

    Args:
        part: A schema inside ``whole``.
        whole: The schema with the definitions.
        name: The name of the definition that led to ``part``, if one did: the first, where one leads to another.
        inside: The names of the definitions followed so far, so one that leads back to itself ends.
    """
    definitions = whole.get("$defs", {})
    ref = str(part.get("$ref", "")).removeprefix("#/$defs/")
    one_of_several, all_of = part.get("anyOf") or part.get("oneOf"), part.get("allOf", [])
    if ref in definitions and ref not in inside:
        around = _written_members(definitions[ref], whole, name or ref, (*inside, ref))
    elif one_of_several:
        around = (
            one
            for member in one_of_several
            for one in _written_members(member, whole, None, inside)
        )
    elif len(all_of) == 1:
        around = _written_members(all_of[0], whole, name, inside)
    else:
        yield _Written(part, name, inside)
        return
    required = part.get("required", [])
    for one in around:
        both = dict.fromkeys([*required, *one.schema.get("required", [])])
        yield one._replace(schema=with_keys(one.schema, {"required": list(both)} if both else {}))
