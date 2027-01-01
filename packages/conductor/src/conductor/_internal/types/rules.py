"""The rules conductor adds to every type's own check, beyond pydantic's.

``with_rules`` and ``with_strict_rules`` return a type's core schema with them, wherever a value sits in it: on the
value itself, an item of a list or a ``Series``, a field of a ``TypedDict``, a key or a value of a dict and a cell of
a table. The fields of a host's own model or dataclass are left to the host's rules.

- A yes or no is not a number. Pydantic takes ``True`` as the number 1 when it reads laxly, so the schema of
  ``list[int]`` turns ``[1, True]`` into ``[1, 1]``; with the rule it is refused with ``bool_is_not_a_number`` at
  ``loc`` ``(1,)``. Read strictly, pydantic refuses a ``bool`` for an ``int`` or a ``float`` itself. So a schema
  that is never read laxly (``with_strict_rules``) leaves its ``int`` and ``float`` to pydantic, with no call into
  Python per number, and guards only a ``Literal`` and an enum that name a number. Pydantic's strict refusal,
  ``int_type`` or ``float_type``, is named ``bool_is_not_a_number`` in a problem (``value_free_errors``), so both
  schemas report the same type.
- A number written as text is not a date. Pydantic takes ``"20260102"`` for a ``datetime`` as a count of seconds since
  1970, so it gives 1970-08-23, and ``"0"`` for a ``date`` as 1970-01-01. With the rule each is refused with
  ``number_is_not_a_date``. Pydantic reads no such text as a ``time`` or a ``timedelta``, so they need no rule.
- A named value, a ``Literal``'s value or an enum's member, reads back from its own JSON as itself, so a run of it
  can be saved, described and asked. ``Literal[Color.RED]`` of a plain enum, ``Literal[b"a"]`` and an enum of
  tuples don't, so the walk refuses them, and ``@node`` does (``named_value_invalid``).

``Type.argument_validator`` is built with ``with_rules``, since it is read laxly as well as strictly: an edge's value
is read laxly, a graph input, a constant and a saved run's graph input strictly, and ``Type.takes_value`` asks it.
``Type.output_validator`` is built with ``with_strict_rules``, since every caller of it reads strictly: what a node
returns, a person's answer, and an ``Ask``'s choices and default. Each door's test pins that a ``bool`` is refused
there.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping
from enum import Enum
from typing import Any

from pydantic import ValidationError
from pydantic_core import (
    CoreSchema,
    PydanticCustomError,
    PydanticSerializationError,
    SchemaValidator,
    core_schema,
)

from conductor._internal.base import (
    HOSTS_OWN_CLASSES,
    JSON_CORE_CONFIG,
    canonical_json,
    enum_members,
    looked_up,
    plain_json,
    under_definitions,
    validate_as_json,
    with_schemas_in,
)
from conductor._internal.problem import (
    NodeDeclarationError,
    Problem,
    bool_is_not_a_number,
    declaration_problems,
    number_is_not_a_date,
)

from .hint import a_number

#: The core schema types that check a date.
_DATES = frozenset({"date", "datetime"})

#: The one tag of the union ``_only`` makes.
_TAKEN = "conductor_taken"


def _not_a_bool(value: Any, named: tuple[bool, ...] = ()) -> Any:
    """Raises for a ``bool``, and returns any other value unchanged for pydantic to check as a number.

    ``bool`` can't be subclassed, so ``True`` and ``False`` are its only values.

    Args:
        value: The value to check.
        named: Each ``bool`` the type itself names beside a number, like the ``False`` of ``Literal[1, False]``. It is
            returned unchanged too.
    """
    if (value is True or value is False) and value not in named:
        raise bool_is_not_a_number()
    return value


def with_rules(schema: CoreSchema) -> CoreSchema:
    """Returns a copy of a pydantic core schema with conductor's rules added, at any depth, for a schema read laxly
    as well as strictly.

    Each number in it is wrapped in a guard that refuses a ``bool``. For the schema of ``list[int]``, the result
    takes ``[1, 2]`` and refuses ``[1, True]``, where pydantic alone, read laxly, returns ``[1, 1]``. A ``Literal`` and
    an enum that name a number refuse each ``bool`` they don't name. The rule holds for JSON text too: a ``true`` in a
    saved run is refused for an ``int``, just like ``True`` from a caller, and with the same message. Each date in it
    refuses a number written as text. ``schema`` itself is left unchanged.

    Raises:
        NodeDeclarationError: ``named_value_invalid``, for a ``Literal`` or an enum anywhere in ``schema`` whose named
            values don't read back from their own JSON.
    """
    walked: CoreSchema = _walked(schema, {}, strict=False)
    return walked


def with_strict_rules(schema: CoreSchema) -> CoreSchema:
    """Returns a copy of a pydantic core schema with conductor's rules added, at any depth, for a schema that is
    never read laxly.

    Each ``int`` and ``float`` in it is left as it is, since every caller reads it strictly, and pydantic's strict
    check refuses a ``bool`` for it itself, as ``int_type`` or ``float_type``, with no call into Python per number.
    Read laxly, it would take ``True`` as 1, so it must never be. A ``Literal`` and an enum that name a number
    are wrapped in the guard, as ``with_rules`` wraps them, and so is each date, which JSON gives as text.
    ``schema`` itself is left unchanged.

    Raises:
        NodeDeclarationError: As ``with_rules`` raises it.
    """
    walked: CoreSchema = _walked(schema, {}, strict=True)
    return walked


def _walked(schema: Mapping[str, Any], definitions: Mapping[str, Any], *, strict: bool) -> Any:
    """Returns a core schema with every number and date in it held to its rule.

    It walks down through the schema, gives each number and date schema it finds its rule (``_with_its_rule``), and
    checks each ``literal`` and ``enum`` schema's named values (``_check_named_values``).

    Args:
        schema: A core schema.
        definitions: The schemas pydantic declared beside the schema, such as a ``TypedDict``'s or an enum's, by
            their ``ref``. The walk looks a reference up here to see what it points to.
        strict: Whether the schema is never read laxly, as ``with_strict_rules`` builds it. Then an ``int`` and a
            ``float`` are left to pydantic, and only a ``Literal`` and an enum that name a number are guarded.

    Raises:
        NodeDeclarationError: ``named_value_invalid``, from ``_check_named_values``.
    """
    kind = schema["type"]
    if kind in HOSTS_OWN_CLASSES or _walked_already(schema):
        return schema
    # Walk each declared schema once, here. A declared number or date is kept as it is: each reference to it gets the
    # rule. A declared host's class is kept as it is too, as anywhere else.
    if kind == "definitions":
        inner, declared_here = under_definitions(schema)
        declared = {**definitions, **declared_here}
        # a declared enum is checked here, since a number isn't walked into
        for definition in declared_here.values():
            _check_named_values(definition)
        # the wrapper is copied rather than built again with with_definitions, which would drop its other keys,
        # like its metadata
        return {
            **schema,
            "schema": _walked(inner, declared, strict=strict),
            "definitions": [
                definition
                if _has_a_rule(definition) or definition["type"] in HOSTS_OWN_CLASSES
                else _walked_inside(definition, declared, strict=strict)
                for definition in declared_here.values()
            ],
        }
    if kind == "definition-ref":
        return _with_its_rule(schema, looked_up(schema, definitions), strict=strict)
    _check_named_values(schema)
    if _has_a_rule(schema):
        return _with_its_rule(schema, schema, strict=strict)
    return _walked_inside(schema, definitions, strict=strict)


def _has_a_rule(schema: Mapping[str, Any]) -> bool:
    """Whether the core schema checks one value that a rule is about: a number, or a date."""
    return _a_number_schema(schema) or schema["type"] in _DATES


def _with_its_rule(
    schema: Any, checks: Mapping[str, Any], *, strict: bool, key: bool = False
) -> Any:
    """Returns ``schema`` with the rule for the one value it checks, or as it is when no rule is about it.

    Args:
        schema: The schema to put the rule on, or a reference to it.
        checks: The schema itself, looked up where ``schema`` is a reference.
        strict: As ``_walked`` takes it.
        key: Whether the value is a dict's key.
    """
    if checks["type"] in _DATES:
        return _dated(schema)
    if not _a_number_schema(checks) or (strict and _strict_refuses_a_bool(checks)):
        return schema
    # a type that names a bool as well, like Literal[1, False], takes that one
    named = tuple(value for value in _named_values(checks) if isinstance(value, bool))
    not_a_bool = functools.partial(_not_a_bool, named=named) if named else _not_a_bool
    return _guarded_key(schema, not_a_bool) if key else _guarded(schema, not_a_bool)


def _check_named_values(schema: Mapping[str, Any]) -> None:
    """Refuses a ``literal`` or ``enum`` schema whose named values don't each read back from their own JSON.

    Raises:
        NodeDeclarationError: The problem ``_named_value_fault`` finds.
    """
    if (fault := _named_value_fault(schema)) is not None:
        raise NodeDeclarationError(fault)


def _named_value_fault(schema: Mapping[str, Any]) -> Problem | None:
    """Returns the problem with a ``literal`` or ``enum`` schema whose named values don't each read back from their
    own JSON, or ``None`` when they do.

    Each value is written as JSON and read back by the schema, as a saved run or an answer reads it
    (``validate_as_json``), and must come back as itself, of the same class. ``Literal["a", 1]``,
    ``Literal[IntEnum.ONE]`` and an enum of text do. ``Literal[Color.RED]`` of a plain enum, ``Literal[b"a"]``,
    ``Literal[float("nan")]`` and an enum of tuples don't. Any other schema has no named values, so it is ``None``.

    Returns:
        ``named_value_invalid`` for a ``Literal``'s value, ``named_value_invalid_enum`` for an enum's member, also one
        a ``Literal`` names, and ``named_value_invalid_alike`` for two of a ``Literal``'s values or an enum's members written as the same JSON,
        like ``inf`` and ``"Infinity"``.
    """
    kind = schema.get("type")
    if kind not in ("literal", "enum"):
        return None
    values = schema["expected"] if kind == "literal" else enum_members(schema)
    reader = SchemaValidator(schema, config=JSON_CORE_CONFIG)
    for value in values:
        try:
            read = validate_as_json(reader, value)
        except (
            ValidationError,
            PydanticSerializationError,
        ):  # it has no JSON form, or that form reads as nothing
            read_back = False
        else:
            read_back = type(read) is type(value) and (read is value or read == value)
        if read_back:
            continue
        if kind == "enum":
            return declaration_problems.named_value_invalid_enum(
                enum=schema["cls"].__name__, member=repr(value)
            )
        if isinstance(value, Enum):
            from .type import Type  # Type is built on these rules, so it is imported here

            # the fix is to take the enum as the type, so an enum that couldn't be one is the fault to name
            if (enum_fault := _named_value_fault(Type(type(value)).schema)) is not None:
                return enum_fault
        return declaration_problems.named_value_invalid(
            value=repr(value), type=type(value).__name__
        )
    # two values written as one JSON can't be told apart, in a Literal or an enum, like inf and "Infinity"
    if len({canonical_json(plain_json(value)) for value in values}) != len(values):
        return declaration_problems.named_value_invalid_alike(values=list(values))
    return None


def _walked_inside(
    schema: Mapping[str, Any], definitions: Mapping[str, Any], *, strict: bool
) -> dict[str, Any]:
    """Returns ``schema`` with every schema inside it walked, and ``schema``'s own type kept.

    A dict's ``keys_schema`` is walked by ``_key_walked``.
    """
    return with_schemas_in(
        schema,
        lambda part, key: (
            _key_walked(part, definitions, strict=strict)
            if key == "keys_schema"
            else _walked(part, definitions, strict=strict)
        ),
    )


def _key_walked(schema: Any, definitions: Mapping[str, Any], *, strict: bool) -> Any:
    """Returns the schema of a dict's key with every number and date in it held to its rule.

    A key is text in JSON, so only a ``dict`` given or returned in Python has a ``bool`` for a key.
    """
    if schema["type"] in HOSTS_OWN_CLASSES or _walked_already(schema):
        return schema
    checks = looked_up(schema, definitions)
    if _has_a_rule(checks):
        return _with_its_rule(schema, checks, strict=strict, key=True)
    return with_schemas_in(schema, lambda part, _: _key_walked(part, definitions, strict=strict))


def _walked_already(schema: Mapping[str, Any]) -> bool:
    """Whether ``_guarded``, ``_guarded_key`` or ``_dated`` already made ``schema``, so that a schema walked twice is
    only wrapped once."""
    if schema["type"] == "tagged-union":
        return _TAKEN in schema["choices"]
    if schema["type"] != "function-before":
        return False
    function = schema["function"]["function"]
    return getattr(function, "func", function) is _not_a_bool


def _named_values(schema: Mapping[str, Any]) -> list[Any]:
    """Returns the values a ``Literal`` names, or those of an enum's members, and ``[]`` for any other core schema."""
    if schema["type"] == "literal":
        return list(schema["expected"])
    if schema["type"] == "enum":
        return [member.value for member in enum_members(schema)]
    return []


def _a_number_schema(schema: Mapping[str, Any]) -> bool:
    """Whether pydantic may read a ``bool`` as a number by the core schema: an ``int``, a ``float``, or a ``Literal``
    or an enum with a number among its values.

    One number is enough. Pydantic takes ``True`` for the 1 of ``Literal[1, "a", None]``, since ``True == 1``.
    """
    return schema["type"] in ("int", "float") or any(
        a_number(type(value)) for value in _named_values(schema)
    )


def _strict_refuses_a_bool(number: Any) -> bool:
    """Whether pydantic's strict check of a number schema refuses a ``bool`` the same way from Python and from JSON:
    an ``int`` or a ``float``.

    A ``Literal`` with a number doesn't: strict ``Literal[1]`` takes ``True``, since ``True == 1``. Nor does an enum
    with one: a strict ``IntEnum`` refuses ``True`` from Python as ``is_instance_of`` but takes ``true`` from JSON. So
    both keep the guard, which refuses either with ``bool_is_not_a_number``.
    """
    return number["type"] in ("int", "float")


def _guarded(number: Any, not_a_bool: Callable[[Any], Any]) -> CoreSchema:
    """Returns a schema that refuses a ``bool`` and checks any other value with ``number``.

    Args:
        number: The schema of one number, or a reference to one.
        not_a_bool: ``_not_a_bool``, given the ``bool`` the type itself names, if it names one.
    """
    return core_schema.no_info_before_validator_function(not_a_bool, number)


def _guarded_key(number: Any, not_a_bool: Callable[[Any], Any]) -> CoreSchema:
    """Returns the schema of a dict's key that refuses a ``bool`` and checks any other key with ``number``.

    Pydantic reads a key like ``"1"`` from its text only when the key's schema is its own, so ``_guarded`` would
    refuse every key of ``dict[int, str]`` given as JSON.

    Args:
        number: As ``_guarded`` takes it.
        not_a_bool: As ``_guarded`` takes it.
    """

    def taken(key: Any) -> bool:
        try:
            not_a_bool(key)
        except PydanticCustomError:
            return False
        return True

    return _only(taken, number, bool_is_not_a_number())


def _not_a_number_as_text(value: Any) -> bool:
    """Says whether ``value`` is anything but a number written as text.

    ``float`` reads every text pydantic takes as a number, and no date's own text.
    """
    if not isinstance(value, str | bytes):
        return True
    try:
        float(value)
    except ValueError:
        return True
    return False


def _dated(date: Any) -> CoreSchema:
    """Returns a schema that refuses a number written as text and checks any other value with ``date``.

    A function around ``date``, as ``_guarded`` has one, would hand pydantic a JSON text as Python's ``str``, which a
    strict ``date`` refuses.

    Args:
        date: The schema of a ``date`` or a ``datetime``, or a reference to one.
    """
    return _only(_not_a_number_as_text, date, number_is_not_a_date())


def _only(taken: Callable[[Any], bool], schema: Any, refused: PydanticCustomError) -> CoreSchema:
    """Returns a schema that refuses a value ``taken`` says no to, and checks any other value with ``schema``.

    It is a union of one choice, whose tag ``taken`` decides. A tagged union checks the value as it was given, where a
    function around ``schema`` would hand it on as a Python value.

    Args:
        taken: Says whether ``schema`` is to check the value.
        schema: The schema of the values taken, or a reference to it.
        refused: The error for any other value.
    """
    return core_schema.tagged_union_schema(
        {_TAKEN: schema},
        discriminator=lambda value: _TAKEN if taken(value) else None,
        custom_error_type=refused.type,
        custom_error_message=refused.message_template,
        custom_error_context=refused.context,
    )
