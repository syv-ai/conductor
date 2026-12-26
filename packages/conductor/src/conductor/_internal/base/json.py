"""How conductor writes values as JSON, whatever their type.

Every value conductor saves or sends follows the same few rules, and they are written once, here. JSON has no
number for ``inf`` or ``nan`` and no bytes, so conductor writes them as text (``JSON_CONFIG``). Two values are
compared and hashed by one fixed JSON text. And a value given from Python is checked exactly as if it had come in
as JSON, so it gives the same result as the same value sent over HTTP.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Iterator, Mapping
from json import JSONEncoder
from types import NoneType
from typing import Any, Final, Literal, NoReturn, TypedDict

from pydantic import BaseModel, ConfigDict, JsonValue, RootModel, TypeAdapter, ValidationError
from pydantic_core import (
    CoreConfig,
    PydanticCustomError,
    PydanticSerializationError,
    SchemaValidator,
    core_schema,
    from_json,
    to_json,
    to_jsonable_python,
)
from pydantic_core.core_schema import TypedDictField, TypedDictSchema

from .core_schema import looked_up, under_definitions


class _ReadOnlyConfig(dict[str, Any]):
    """A ``dict`` that refuses every change, so ``JSON_CONFIG`` can't be changed by a host.

    It is a ``dict`` and not a ``MappingProxyType``, because pydantic reads a config only from a ``dict``: a
    pydantic dataclass's ``config=`` and ``TypeAdapter(config=)`` ignore any other mapping.
    """

    def _refuse(self, *_: object, **__: object) -> NoReturn:
        raise TypeError(
            "JSON_CONFIG can't be changed; build your own config from it: ConfigDict(**JSON_CONFIG, ...)"
        )

    __setitem__ = __delitem__ = __ior__ = update = pop = popitem = clear = setdefault = _refuse  # type: ignore[assignment]


#: The pydantic config conductor writes and reads JSON by, and the one a host's own model, dataclass or ``TypedDict``
#: that holds ``bytes`` is built from to follow the same rule: ``ConfigDict(**JSON_CONFIG, ...)``, or
#: ``with_config(JSON_CONFIG)``. Every pydantic config in conductor that writes or reads JSON is built from it, and a
#: call that takes one of its settings, like pydantic's ``to_json``, reads that setting from it. So a value is
#: written one way wherever it goes. It can't be changed: a changed setting would split conductor's own writing in two.
#:
#: - ``inf``, ``-inf`` and ``nan`` are written as the texts ``"Infinity"``, ``"-Infinity"`` and ``"NaN"``. A
#:   ``float`` reads each one back as the float, and a ``str`` keeps the text.
#: - ``bytes`` are written as URL-safe base64 text with its padding: ``b"\xff\xfe"`` is ``"__4="``. ``bytes`` reads
#:   base64 text back, standard or URL-safe, with or without its padding, and refuses any other text.
JSON_CONFIG: Final[ConfigDict] = _ReadOnlyConfig(  # type: ignore[assignment]
    ser_json_inf_nan="strings", ser_json_bytes="base64", val_json_bytes="base64"
)

#: ``JSON_CONFIG`` as pydantic-core takes it, for a check or a schema built from a core schema:
#: ``SchemaValidator(schema, config=JSON_CORE_CONFIG)``, and the ``config`` of a ``typed_dict_schema``, which reads
#: its fields by its own config and not by the one it sits in.
JSON_CORE_CONFIG: Final = CoreConfig(
    ser_json_inf_nan=JSON_CONFIG["ser_json_inf_nan"],
    ser_json_bytes=JSON_CONFIG["ser_json_bytes"],
    val_json_bytes=JSON_CONFIG["val_json_bytes"],
)


class _WrittenByName(TypedDict):
    """The argument of a pydantic call that writes a value which says whether a field is written under its alias."""

    by_alias: bool


class _ReadByName(TypedDict):
    """The arguments of a pydantic call that reads a value which say whether a field is read by its alias or its
    name."""

    by_alias: bool
    by_name: bool


#: How conductor writes the fields of a host's own model or dataclass as JSON: each under its name, never an alias,
#: whatever the class's config says. Every pydantic call that writes a value conductor reads back, hashes or shows a
#: host takes it: ``serializer.to_python(value, mode="json", **WRITE_BY_NAME)``. Pydantic's own defaults differ by
#: call, and an alias need not read back: a ``serialization_alias`` beside a different ``validation_alias``, or an
#: alias on a class that reads only names, would be written under a key its check never reads.
WRITE_BY_NAME: Final[_WrittenByName] = {"by_alias": False}

#: How conductor reads the fields of a host's own model or dataclass from JSON it wrote (``WRITE_BY_NAME``): each by
#: its name, never its alias, whatever the class's config says. Every pydantic call that checks a value from its JSON
#: takes it: ``validator.validate_json(text, **READ_BY_NAME)``.
READ_BY_NAME: Final[_ReadByName] = {"by_alias": False, "by_name": True}


def json_typed_dict_schema(
    fields: dict[str, TypedDictField],
    *,
    cls: type | None = None,
    extra_behavior: core_schema.ExtraBehavior | None = None,
) -> TypedDictSchema:
    """Builds a ``typed_dict_schema`` that reads and writes its fields by conductor's JSON rules (``JSON_CORE_CONFIG``).

    A typed dict reads its fields by its own config, not by the one it sits in. So a typed dict built from a core
    schema with no config reads ``bytes`` as UTF-8 text, not base64. A ``cls`` that pydantic's ``with_config`` gave a
    config of its own, such as a table's row type, is read by that config instead, as the same ``TypedDict`` is
    anywhere else.

    Args:
        fields: The typed dict's fields, by name.
        cls: The ``TypedDict`` the schema checks, which pydantic names in an error.
        extra_behavior: What to do with a key that isn't a field, as ``typed_dict_schema`` takes it.
    """
    own = getattr(cls, "__pydantic_config__", None)
    config = JSON_CORE_CONFIG if cls is None or own is None else _own_core_config(cls)
    return core_schema.typed_dict_schema(
        fields, cls=cls, extra_behavior=extra_behavior, config=config
    )


@functools.cache  # a row type's schema is built once, however many tables name it
def _own_core_config(cls: type) -> CoreConfig:
    """Returns the core config pydantic reads ``cls``'s fields by, from the schema pydantic builds for ``cls``.

    Pydantic turns the class's ``with_config`` mapping into the ``config`` of its typed dict schema itself, so nothing
    is copied here. A class that refers to itself is built as ``definitions`` around a reference to its schema.
    """
    schema, definitions = under_definitions(TypeAdapter(cls).core_schema)
    config: CoreConfig = looked_up(schema, definitions)["config"]
    return config


def plain_json(value: Any, fallback: Callable[[Any], Any] | None = None) -> JsonValue:
    """Returns ``value`` as plain JSON data: what you get by writing it as JSON text and reading that back.

    The result has only dicts, lists, strings, numbers, booleans and ``None``. For example,
    ``plain_json({"day": date(2026, 1, 2), "sizes": (1, float("inf"))})`` returns
    ``{"day": "2026-01-02", "sizes": [1, "Infinity"]}``.

    Pydantic's ``to_jsonable_python`` would leave ``inf`` as a float, which JSON has no number for. So this writes
    the JSON text and reads it back, and ``inf`` comes out as the text ``"Infinity"`` (``JSON_CONFIG``), in a field
    of a host's own model too (``json_text``). ``bytes`` come out as their base64 text.

    Args:
        value: The value to convert.
        fallback: Called with any value pydantic can't write as JSON. It returns what to write instead.

    Raises:
        PydanticSerializationError: A value can't be written as JSON and there is no ``fallback``, or ``fallback``
            raised. Or the value is nested too deep to be read back.
    """
    return _read_back(_written(value, JSON_CONFIG["ser_json_inf_nan"], fallback))


def writable_text(text: str) -> str:
    """Returns ``text`` with each lone surrogate in it, half of an emoji's pair, written as its escape, ``\\ud83d``.

    JSON can't write a lone surrogate, and neither can UTF-8. Any other text is returned as it is, so a text has a
    JSON form when it is its own ``writable_text``.
    """
    try:
        text.encode()
    except UnicodeEncodeError:
        return text.encode(errors="backslashreplace").decode()
    return text


# json.dumps builds a new encoder on each call when it is given any setting, which is most of a small value's cost
_CANONICAL = JSONEncoder(sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def canonical_json(value: Any) -> str:
    """Returns one fixed JSON text for ``value``, so that two values can be compared and hashed by their text.

    The keys of every dict are sorted, and there are no spaces. So ``{"b": 1, "a": [2]}`` and
    ``{"a": [2], "b": 1}`` both give ``'{"a":[2],"b":1}'``. Two values are the same JSON when their texts are equal.

    ``value`` should already be plain data, as ``plain_json`` or pydantic's ``to_python(mode="json")`` returns it.
    The second leaves ``inf`` as a float, so a float that isn't finite is written as its text here too
    (``JSON_CONFIG``). That way ``float("inf")`` and ``"Infinity"`` give the same text.
    """
    try:
        return _CANONICAL.encode(value)
    except ValueError:  # inf or nan, which JSON has no number for
        return canonical_json(plain_json(value))


def validate_as_json(
    validator: SchemaValidator | TypeAdapter[Any],
    value: Any,
    fallback: Callable[[Any], Any] | None = None,
) -> Any:
    """Checks a Python value strictly, the way ``validator`` checks the same value sent as JSON text.

    This is what makes a value given from Python and the same value sent over HTTP come out the same. A ``bool``
    takes ``True`` but refuses ``"yes"``. A ``date`` takes both ``date(2026, 1, 2)`` and ``"2026-01-02"``. A
    ``tuple`` takes a list.

    Pydantic has no call that checks a Python value by the rules for JSON input. ``validate_python(strict=True)``
    refuses a date given as text, and ``validate_strings`` takes ``"yes"`` as ``True``. So the value is written as
    JSON text first (``json_text``), and then the text is checked.

    It is only that step. A value that enters a graph, such as a caller's input, an answer or a choice, is read by
    the readers in ``types/``, which add the rules for such a value: a number that isn't finite, a set and a value
    with no JSON form are refused, and a host's object is written by its own class's schema. This step is for a
    value that must read back as itself whatever those rules say, such as a ``Literal``'s value, and for an answer a
    host keeps, which is read again when it is given to the run.

    Args:
        validator: Pydantic's validator for the type.
        value: The value to check.
        fallback: As ``json_text`` takes it.

    Returns:
        The value as ``validator`` returns it.

    Raises:
        PydanticSerializationError: As ``json_text`` raises it.
        PydanticCustomError: ``fallback`` refused the value.
        ValidationError: The type refuses the value.
    """
    return validator.validate_json(json_text(value, fallback), strict=True, **READ_BY_NAME)


def json_text(value: Any, fallback: Callable[[Any], Any] | None = None) -> str:
    """Writes a Python value as the JSON text it is checked from (``validate_as_json``).

    ``inf`` and ``nan`` are written as the bare words ``Infinity`` and ``NaN``, which pydantic reads back as floats.
    ``bytes`` are written as their base64 text (``JSON_CONFIG``).

    Args:
        value: The value to write.
        fallback: Called with any value pydantic can't write as JSON. It returns what to write instead, or raises
            ``PydanticCustomError`` to refuse the value. That error is raised from here unchanged.

    Raises:
        PydanticSerializationError: The value can't be written as JSON, and ``fallback`` gave nothing to write
            instead.
        PydanticCustomError: ``fallback`` refused the value.
    """
    return _written(value, "constants", fallback).decode()


def finite_json_text(value: Any, title: str, fallback: Callable[[Any], Any] | None = None) -> str:
    """Writes a Python value as its JSON text (``json_text``), refusing a number in it that isn't finite.

    This is the one rule that a number entering a graph is finite: a caller's input, an answer, a record's constant
    or default, a node's own default and a choice. ``json_text`` writes ``inf`` and ``nan`` as the bare words
    ``Infinity`` and ``NaN``, and pydantic's own parser refuses them with ``allow_inf_nan=False``, at any depth, so a
    value of any type, ``Any`` and a host's model included, is held to it. Their texts, ``"Infinity"`` and
    ``"NaN"``, are text, which it takes. What a node computes may hold them.

    Args:
        value: The value to write.
        title: The title of the refusal, such as the type's id.
        fallback: As ``json_text`` takes it.

    Raises:
        ValidationError: Pydantic's own ``finite_number``, as its float check raises it. The parser says only where
            in the text, so its ``loc`` is the value's own.
        PydanticSerializationError: As ``json_text`` raises it, or the text is nested too deep to be read back.
        PydanticCustomError: ``fallback`` refused the value.
    """
    text = json_text(value, fallback)
    try:
        from_json(text, allow_inf_nan=False)
    except ValueError:
        _read_back(text)  # raises if a number isn't what the parser refused
        raise ValidationError.from_exception_data(
            title, [{"type": "finite_number", "loc": (), "input": value}]
        ) from None
    return text


def holds_a_set(value: Any) -> bool:
    """Whether ``value`` is a set, or has one somewhere inside (``value_parts``).

    Pydantic writes a set as an array by itself and never hands it to a ``fallback``, so the set is looked for
    before the value is written.
    """
    return any(isinstance(part, (set, frozenset)) for part in value_parts(value))


def is_json_data(value: Any) -> bool:
    """Whether ``value`` is made of JSON's own kinds: texts, numbers, booleans and ``None``, in lists, plain tuples and
    dicts with text keys.

    Writing such a value as JSON and reading it back changes nothing in it but a tuple, which becomes a list. A
    ``date`` isn't JSON data, since it comes back as a text. A value that holds itself is counted as JSON data: it is
    refused where it is written.
    """
    try:
        return _is_json_data(value)
    except RecursionError:
        return True


#: The classes of a value that is JSON data and holds no other value.
JSON_LEAVES = frozenset({str, int, float, bool, NoneType})


def _is_json_data(value: Any) -> bool:
    """``is_json_data``, for a value that ends."""
    if isinstance(value, dict):
        if set(map(type, value)) != {str} and not all(isinstance(key, str) for key in value):
            return False
        parts: Any = value.values()
    elif type(value) is tuple or isinstance(value, list):
        parts = value
    else:
        return value is None or isinstance(value, (str, int, float))
    # most rows hold only leaves, which are looked at once
    return set(map(type, parts)) <= JSON_LEAVES or all(map(_is_json_data, parts))


def value_parts(value: Any) -> Iterator[Any]:
    """Yields ``value`` and every value inside it: in a list, tuple or dict, or in a field of a dataclass or a
    pydantic model.

    Each value comes before what is inside it, in order. It goes as deep as the value does, so what is too deep for
    JSON is refused where it is written. A container found inside itself is a cycle, which isn't walked again:
    pydantic refuses it when it writes the value.
    """
    yield value
    if (parts := _parts_in(value)) is None:
        return
    # the containers around the part at hand, outermost first, each with the parts still to come
    around = [(value, parts)]
    walked = {id(value)}
    while around:
        container, parts = around[-1]
        for part in parts:
            yield part
            if id(part) not in walked and (inside := _parts_in(part)) is not None:
                around.append((part, inside))
                walked.add(id(part))
                break
        else:
            around.pop()
            walked.discard(id(container))


def _parts_in(value: Any) -> Iterator[Any] | None:
    """Returns the values directly inside ``value``, as ``value_parts`` names them, or ``None`` if it holds none."""
    if isinstance(value, dict):
        return iter(value.values())
    if isinstance(value, (list, tuple)):
        return iter(value)
    if isinstance(value, BaseModel):
        # pydantic's own way through the fields: a host's RootModel may go through its items instead
        return (field for _, field in BaseModel.__iter__(value))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return (getattr(value, field.name) for field in dataclasses.fields(value))
    return None


def without_root(value: Any) -> Any:
    """Returns ``value``, or the value a pydantic ``RootModel`` holds, which is what pydantic writes one as."""
    while isinstance(value, RootModel):
        value = value.root
    return value


def fields_of(value: Any) -> dict[Any, Any] | None:
    """Returns the fields of a model, a dataclass, a named tuple or a mapping by name, as they are, or ``None`` for any
    other value."""
    value = without_root(value)
    if isinstance(value, BaseModel):
        fields = {name: getattr(value, name) for name in type(value).model_fields}
        return {**fields, **(value.model_extra or {})}
    if isinstance(value, Mapping):
        return dict(value.items())
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return dict(zip(value._fields, value, strict=True))
    # a list that is a dataclass too is its items
    if dataclasses.is_dataclass(value) and not isinstance(value, type | list | tuple):
        return {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
    return None


def _written(
    value: Any,
    non_finite: Literal["null", "constants", "strings"],
    fallback: Callable[[Any], Any] | None,
) -> bytes:
    """Writes ``value`` as JSON text, with ``inf`` and ``nan`` written as ``non_finite`` says, wherever they are, and
    ``bytes`` as base64 (``JSON_CONFIG``).

    A pydantic model writes its own floats by its own config, whatever ``to_json`` is told, and its config writes
    ``inf`` as ``null`` by default. So a host's model with ``x=inf`` would be written as
    ``{"x": null}``, and a ``float | None`` field would read back as ``None``. The value is turned into Python's
    JSON values first (``to_jsonable_python``), which keep a float as it is, each model by its own serializer, and
    then written as text by one rule. A model writes its ``bytes`` by its own config too, so a host's model with a
    ``bytes`` field sets ``ser_json_bytes`` and ``val_json_bytes`` itself.

    What can't be written is refused as ``to_json`` refuses it, with ``PydanticSerializationError``: a cycle, a
    ``str`` with a lone surrogate, or a value ``fallback`` raises ``TypeError`` for. A ``PydanticCustomError`` that
    ``fallback`` raises to refuse a value is raised unchanged.
    """
    try:
        data = to_jsonable_python(
            value, fallback=fallback, bytes_mode=JSON_CONFIG["ser_json_bytes"], **WRITE_BY_NAME
        )
    except (PydanticCustomError, PydanticSerializationError):
        raise
    # what to_json raises as PydanticSerializationError, to_jsonable_python raises as it is
    except (TypeError, ValueError) as error:
        raise PydanticSerializationError(str(error)) from None
    return to_json(data, inf_nan_mode=non_finite)


def _read_back(text: str | bytes) -> JsonValue:
    """Reads JSON text conductor has just written.

    Pydantic writes a value nested a little deeper than its parser reads. Such a value has no JSON form that anyone
    could give back, so it is refused as one that can't be written.

    Raises:
        PydanticSerializationError: The text is nested deeper than pydantic's parser reads.
    """
    try:
        data: JsonValue = from_json(text)
    except ValueError as error:
        raise PydanticSerializationError(str(error)) from None
    return data
