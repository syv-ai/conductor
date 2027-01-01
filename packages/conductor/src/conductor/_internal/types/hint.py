"""Small helpers for taking a type hint apart or building one.

They answer questions like: what are the members of this union? What does this ``type X = ...`` alias stand
for? Which fields does this class declare? What is this hint with its type variables filled in?
"""

from __future__ import annotations

import dataclasses
import functools
import typing
from collections.abc import Callable, Iterable, Iterator, Mapping
from datetime import date, datetime
from enum import Enum
from ipaddress import (
    IPv4Address,
    IPv4Interface,
    IPv4Network,
    IPv6Address,
    IPv6Interface,
    IPv6Network,
)
from types import UnionType
from typing import (  # noqa: UP035  typing.List is read only to find the class of typing's bare aliases
    Annotated,
    Any,
    List,
    Literal,
    NotRequired,
    Required,
    TypeAliasType,
    TypeGuard,
    TypeVar,
    Union,
    get_args,
    get_origin,
)

import typing_extensions
from pydantic import (
    AwareDatetime,
    BaseModel,
    Discriminator,
    EmailStr,
    FutureDate,
    FutureDatetime,
    IPvAnyAddress,
    IPvAnyInterface,
    IPvAnyNetwork,
    JsonValue,
    NaiveDatetime,
    PastDate,
    PastDatetime,
)
from pydantic.errors import PydanticSchemaGenerationError
from typing_extensions import Format, ReadOnly

from conductor._internal.base import annotated, forget_built_hints, union_of, with_arguments
from conductor._internal.problem import NodeDeclarationError, declaration_problems

#: The qualifiers a ``TypedDict``'s field may be written in. They say whether a value may leave the field out, or
#: change it, and not what type the field is.
_QUALIFIERS = frozenset({Required, NotRequired, ReadOnly})

#: The class of ``typing``'s bare aliases, like ``typing.Tuple``, ``typing.List`` and ``typing.Callable``.
#:
#: Such an alias means the class it names. But its origin is that class and its arguments are ``()``, so read by
#: them, ``typing.Tuple`` looks like ``tuple[()]``, the empty tuple. So each is read as its class (``READ_AS``).
BARE_ALIAS = type(List)

#: Classes that mean another hint when written as a hint, such as ``polars.DataFrame``, which means ``Table``, and
#: ``typing``'s bare aliases (``BARE_ALIAS``), each of which means its class.
#:
#: Pydantic's marker classes are here. A value of one is never of the marker's own class: ``EmailStr`` checks a
#: ``str`` and gives a ``str``. So each is read as the class of its values with the marker's check on it, the way
#: pydantic's ``PositiveInt`` is an ``int`` with a check: ``EmailStr`` has the id ``str``, and an edge from it lands
#: on a ``str`` input.
READ_AS: dict[Any, Any] = {
    EmailStr: Annotated[str, EmailStr],
    PastDate: Annotated[date, PastDate],
    FutureDate: Annotated[date, FutureDate],
    PastDatetime: Annotated[datetime, PastDatetime],
    FutureDatetime: Annotated[datetime, FutureDatetime],
    AwareDatetime: Annotated[datetime, AwareDatetime],
    NaiveDatetime: Annotated[datetime, NaiveDatetime],
    IPvAnyAddress: Annotated[IPv4Address | IPv6Address, IPvAnyAddress],
    IPvAnyInterface: Annotated[IPv4Interface | IPv6Interface, IPvAnyInterface],
    IPvAnyNetwork: Annotated[IPv4Network | IPv6Network, IPvAnyNetwork],
    **{
        alias: get_origin(alias) for alias in vars(typing).values() if isinstance(alias, BARE_ALIAS)
    },
}


def union_members(hint: Any) -> tuple[Any, ...]:
    """Returns the members of a union. Any other hint is returned as a union of one member."""
    return get_args(hint) if get_origin(hint) in (Union, UnionType) else (hint,)


def literal_classes(hint: Any) -> Any:
    """Returns ``hint`` with each ``Literal`` in its union read as its values' classes: one class, or several.

    A ``Literal`` is a value of its values' classes. ``Literal["a", "b"]`` gives ``str``,
    ``Literal["a", 1, None]`` gives ``str | int | None``, and ``Literal["a"] | bytes`` gives ``str | bytes``.
    """
    return union_of(
        dict.fromkeys(
            value_class
            for member in union_members(hint)
            for value_class in (
                [type(value) for value in get_args(member)]
                if get_origin(member) is Literal
                else [member]
            )
        )
    )


def is_alias(hint: Any) -> TypeGuard[TypeAliasType]:
    """Says whether ``hint`` is a named type alias, like ``type X = ...`` or pydantic's ``JsonValue``."""
    return isinstance(hint, (TypeAliasType, type(JsonValue)))


def declares_fields(cls: Any) -> bool:
    """Says whether ``cls`` declares its fields: a pydantic model, a dataclass or a ``TypedDict``."""
    return isinstance(cls, type) and (
        issubclass(cls, BaseModel) or dataclasses.is_dataclass(cls) or is_typed_dict(cls)
    )


def says_its_values(cls: type) -> bool:
    """Whether ``cls`` says itself what its values are: a pydantic model or a dataclass with a field, or an enum.

    A model with no fields, such as ``pydantic.BaseModel`` itself, says nothing: any subclass is one of its values, and
    is written as ``{}``.
    """
    if issubclass(cls, BaseModel):
        return bool(cls.model_fields)
    return issubclass(cls, Enum) or (
        dataclasses.is_dataclass(cls) and bool(dataclasses.fields(cls))
    )


def is_typed_dict(hint: Any) -> bool:
    """Says whether ``hint`` is a ``TypedDict``, a generic one with its arguments given too, like ``Row[int]``."""
    return typing_extensions.is_typeddict(get_origin(hint) or hint)


def has_own_config(cls: Any) -> bool:
    """Whether ``cls`` reads its fields by a pydantic config of its own: a model, a pydantic dataclass, or a class
    pydantic's ``with_config`` gave one, such as a ``TypedDict`` with ``__pydantic_config__``. ``False`` for
    anything that is no class, such as ``None``."""
    return isinstance(cls, type) and (
        issubclass(cls, BaseModel) or getattr(cls, "__pydantic_config__", None) is not None
    )


def allows_extra(cls: Any) -> bool:
    """Whether ``cls`` takes keys it doesn't declare, by a pydantic config of its own (``has_own_config``) whose
    ``extra`` is ``"allow"``: a model, a pydantic dataclass, or a ``TypedDict`` ``with_config`` gave one. ``False``
    for any other class, and for anything that is no class."""
    return has_own_config(cls) and _own_config(cls).get("extra") == "allow"


def _own_config(cls: type) -> Any:
    """The pydantic config a class with one of its own reads its fields by (``has_own_config``)."""
    return cls.model_config if issubclass(cls, BaseModel) else getattr(cls, "__pydantic_config__")


def revalidates_instances(cls: Any) -> bool:
    """Whether pydantic checks again a value that is already an instance of ``cls``, a model or a pydantic dataclass
    whose config's ``revalidate_instances`` isn't ``"never"``. It then reads a subclass's instance by ``cls``'s own
    config, so the value may change. ``False`` for any other class, and for anything that is no class."""
    if not has_own_config(cls):
        return False
    return _own_config(cls).get("revalidate_instances", "never") != "never"


def unchecked_type(type_name: str, error: PydanticSchemaGenerationError) -> NodeDeclarationError:
    """Returns the refusal of a type with a class inside it that pydantic can't check, such as a dataclass's field.

    Args:
        type_name: The type, as the refusal names it.
        error: What pydantic raised. Its first sentence names the class, and the rest is about pydantic's own config.
    """
    return NodeDeclarationError(
        declaration_problems.type_not_supported(
            type=type_name, reason=error.message.partition(". ")[0]
        )
    )


def unreadable_type(type_name: str, error: Exception) -> NodeDeclarationError:
    """Returns the refusal of a type with a part written as text that can't be read.

    Python reads such a text as code, so it may raise anything: a ``NameError`` for a name that isn't defined, or a
    ``TypeError`` for ``"a_node | None"``, where ``a_node`` is no type. The first is
    ``type_not_supported_name_not_defined``, and any other ``type_not_supported``.

    Args:
        type_name: The type, as the refusal names it.
        error: What reading the text raised. Its own text may quote anything, so only its class is said.
    """
    if isinstance(error, NameError) and error.name:
        return NodeDeclarationError(
            declaration_problems.type_not_supported_name_not_defined(
                type=type_name, name=error.name
            )
        )
    return NodeDeclarationError(
        declaration_problems.type_not_supported(
            type=type_name,
            reason=f"a part of it is written as text, and reading that raised {type(error).__name__}",
        )
    )


def field_names(hint: Any) -> tuple[str, ...]:
    """Returns the name of each field ``hint`` declares, in order, without reading any field's type.

    So a field may be typed by a class that isn't defined yet, or by the names of its own class. It is empty for a
    hint that declares no fields.

    Only what the class declares as a field is one: a model's ``model_fields``, a dataclass's ``dataclasses.fields``
    and every key of a ``TypedDict``. So a model's private attribute, a dataclass's ``InitVar`` and a ``ClassVar``
    are left out, and a dataclass's ``field(init=False)``, which every value has, is kept.

    Raises:
        NodeDeclarationError: ``type_not_supported`` for a pydantic model that is still being built, as when one of
            its own fields is a ``Column`` of it.
    """
    origin = get_origin(hint) or hint
    if not declares_fields(origin):
        return ()
    if issubclass(origin, BaseModel):
        # until pydantic has built the model, model_fields is its parent's, or empty
        if "__pydantic_fields__" not in vars(origin):
            raise NodeDeclarationError(
                declaration_problems.type_not_supported(
                    type=origin.__qualname__,
                    reason="one of its own fields needs their names, before pydantic has given it its fields",
                )
            )
        return tuple(origin.model_fields)
    if getattr(
        origin, "__no_type_check__", False
    ):  # typing.get_type_hints gives none for such a class
        return ()
    # a class's annotations in the order typing.get_type_hints gives them. FORWARDREF lets a name that isn't defined yet
    # stand; STRING would run each annotation with stand-ins for its values, which Param(**limits) refuses
    written = dict.fromkeys(
        name
        for cls in reversed(origin.__mro__)
        for name in typing_extensions.get_annotations(cls, format=Format.FORWARDREF)
    )
    if not dataclasses.is_dataclass(origin):
        return tuple(written)
    # a dataclass's annotations hold its InitVars and ClassVars too; its fields say which names are fields
    declared = {field.name for field in dataclasses.fields(origin)}
    return tuple(name for name in written if name in declared)


def field_hints(hint: Any) -> dict[str, Any]:
    """Returns the type hint of each field ``hint`` declares, by name. It is empty for a hint that declares none.

    A pydantic model, a dataclass and a ``TypedDict`` declare their fields. ``field_names`` says which they are, and
    this is the one place their types are read.

    A model's field is what its ``model_fields`` holds: the type pydantic checks it as, with the ``Annotated``
    metadata pydantic keeps. So a generic model has its type arguments filled in: for ``class Box[T](BaseModel)``,
    the field ``value: T`` is ``int`` in ``Box[int]``, and in ``class IntBox(Box[int])`` too. A ``Field(ge=0)`` is
    its check, ``Ge(ge=0)``, a ``Field(discriminator="kind")`` is ``Discriminator("kind")``, and the ``Field``'s
    title and description, which check nothing, are left out.

    A dataclass's or a ``TypedDict``'s field is the hint its author wrote, with its ``Annotated`` metadata, so a
    ``Field`` written there stays as it is. A generic one has its type arguments filled in when they are given:
    ``Row[int]``'s ``value: T`` is ``int``. A subclass of one, like ``class IntRow(Row[int])``, leaves them open,
    as pydantic does. A ``TypedDict``'s ``Required`` and ``ReadOnly`` are taken off. A field a value may leave
    out, written ``NotRequired`` or in a ``TypedDict`` declared ``total=False``, is always given as
    ``NotRequired[...]``, so one test finds it (``types_and_left_out``). A type variable left open becomes its
    bound, or ``Any``.

    Raises:
        NodeDeclarationError: ``type_not_supported_name_not_defined`` for a field written as text that names
            nothing, and ``type_not_supported`` for one Python can't read otherwise.
    """
    origin, arguments = get_origin(hint) or hint, get_args(hint)
    if not declares_fields(origin):
        return {}
    # a field written as text is built here, in the order it is written
    forget_built_hints()
    if issubclass(origin, BaseModel):
        # pydantic finds a field written as text when the model is first used, so it is asked to do that now, in
        # the namespaces of the model's own module and of where it was defined, never this function's
        try:
            origin.model_rebuild(_parent_namespace_depth=0)
        except (NameError, TypeError, AttributeError) as error:
            raise unreadable_type(origin.__qualname__, error) from None
        # pydantic keeps a field's Annotated metadata apart from its type, and its discriminator apart from both,
        # so they are put back together
        fields = {}
        for name in field_names(origin):
            field = origin.model_fields[name]
            metadata = list(field.metadata)
            if isinstance(field.discriminator, str):
                metadata.append(Discriminator(field.discriminator))
            elif field.discriminator is not None:
                metadata.append(field.discriminator)
            fields[name] = substituted(annotated(field.annotation, *metadata), {})
        return fields
    try:
        written = typing.get_type_hints(origin, include_extras=True)
    except Exception as error:  # noqa: BLE001  a text is read as code, which may raise anything
        raise unreadable_type(origin.__qualname__, error) from None
    bound = dict(zip(getattr(origin, "__parameters__", ()), arguments, strict=False))
    # a TypedDict says which of its keys must be there, but not for a qualifier written as text, which only the
    # resolved hint shows
    required_keys = getattr(origin, "__required_keys__", written.keys())
    fields = {}
    for name in field_names(origin):
        field = written[name]
        qualifiers = set()
        while get_origin(field) in _QUALIFIERS:
            qualifiers.add(get_origin(field))
            field = get_args(field)[0]
        field = substituted(field, bound)
        left_out = NotRequired in qualifiers or (
            Required not in qualifiers and name not in required_keys
        )
        fields[name] = with_arguments(NotRequired[field], (field,)) if left_out else field
    return fields


def types_and_left_out(fields: Mapping[str, Any]) -> dict[str, tuple[Any, bool]]:
    """Returns each of ``field_hints``' fields as its type, with whether a value may leave it out.

    ``NotRequired[int]`` gives ``(int, True)``, and ``int`` gives ``(int, False)``.
    """
    return {
        name: (get_args(hint)[0], True) if get_origin(hint) is NotRequired else (hint, False)
        for name, hint in fields.items()
    }


def type_fields(hint: object) -> dict[str, object]:
    """Returns the type of each field a pydantic model, a dataclass or a ``TypedDict`` declares, by name.

    It is empty for any other type, such as ``str`` or ``dict[str, int]``. A ``compute_outputs`` hook calls it on a
    type arriving on an input: ``type_fields(Contact)`` is ``{"name": str, "email": str | None}``. Conductor reads a
    type's fields the same way.

    A model's field is what its ``model_fields`` holds, the type pydantic checks it as: a generic model has its
    type arguments filled in, in ``Box[int]`` and in a subclass such as ``class IntBox(Box[int])``, and a
    ``Field(ge=0)`` is given as its check, ``Annotated[int, Ge(ge=0)]``. A dataclass's or a ``TypedDict``'s field
    is the hint as its author wrote it, with its ``Annotated`` limits, and a generic one has its arguments filled
    in when they are given: for ``class Row[T](TypedDict)``, ``Row[int]``'s field ``value: T`` is ``int``. A type
    variable left open, as in a bare ``Row``, becomes its bound, or ``Any``. A field a value may leave out is given
    as its type, without ``NotRequired``.

    Only what the class declares as a field is given. A model's private attribute, like ``_secret``, a
    dataclass's ``InitVar`` and a ``ClassVar`` are left out. A dataclass's ``field(init=False)`` is given, since
    every value has it.

    Raises:
        NodeDeclarationError: ``type_not_supported_name_not_defined`` for a field written as text that names
            nothing, and ``type_not_supported`` for one Python can't read otherwise.
    """
    return {name: field for name, (field, _) in types_and_left_out(field_hints(hint)).items()}


def a_number(cls: type) -> bool:
    """Says whether ``cls`` is a number class: ``int``, ``float`` or a subclass of one, but not ``bool``.

    Python counts ``True`` as ``1``, but conductor never takes a yes or no as a number. This is the one place that
    rule says what a number is. ``fit`` uses it for types when a graph is compiled, and ``types/rules.py`` for
    values.
    """
    return issubclass(cls, (int, float)) and not issubclass(cls, bool)


def alias_value(alias: TypeAliasType) -> Any:
    """Returns the hint a named type alias was written as, with a name written as text left as it is.

    Python builds it the first time it is asked for, so ``typing``'s caches are emptied first.
    """
    forget_built_hints()
    try:
        return alias.__value__
    except Exception as error:  # noqa: BLE001  the alias's own code, first run here
        raise unreadable_type(alias.__name__, error) from None


@functools.cache
def aliased(alias: Any) -> Any:
    """Returns what a named type alias stands for.

    Names written as strings inside the alias are resolved in the module where the alias was written.
    """
    holder = type(
        "_", (), {"__annotations__": {"value": alias_value(alias)}, "__module__": alias.__module__}
    )
    forget_built_hints()
    try:
        return typing.get_type_hints(holder, include_extras=True)["value"]
    except Exception as error:  # noqa: BLE001  a text is read as code, which may raise anything
        raise unreadable_type(alias.__name__, error) from None


def substituted(hint: Any, bound: Mapping[TypeVar, Any]) -> Any:
    """Returns ``hint`` with each type variable filled in.

    A variable is replaced by what ``bound`` binds it to. If ``bound`` doesn't have it, it is replaced by the
    variable's own bound, or by ``Any`` if it has none.
    """
    if isinstance(hint, TypeVar):
        if hint in bound:
            return bound[hint]
        if hint.__bound__ is not None:
            return hint.__bound__
        return Any
    # typing sets __parameters__ on every generic hint
    if isinstance(hint, type) or not getattr(hint, "__parameters__", ()):
        return hint
    return _with_each_part(hint, lambda part: substituted(part, bound))


def union_of_types(members: Iterable[Any]) -> Any:
    """Returns the union of ``members``, as ``union_of`` does, where one of them may be no type.

    ``typing.Optional`` takes any value, such as a node, and Python joins only types.

    Raises:
        NodeDeclarationError: ``type_not_supported`` for such a member.
    """
    members = tuple(members)
    try:
        return union_of(members)
    except TypeError:
        raise NodeDeclarationError(
            declaration_problems.type_not_supported(
                type=" | ".join(map(repr, members)), reason="a member of it is no type"
            )
        ) from None


def _with_each_part(hint: Any, changed: Callable[[Any], Any]) -> Any:
    """Returns ``hint`` with ``changed`` called on each member of a union, or on each argument of a generic."""
    members = union_members(hint)
    if len(members) > 1:
        return union_of_types(changed(member) for member in members)
    arguments = () if get_origin(hint) is Literal else getattr(hint, "__args__", ())
    return with_arguments(hint, tuple(map(changed, arguments))) if arguments else hint


def hint_parts(hint: Any, walked: frozenset[int] = frozenset()) -> Iterator[Any]:
    """Yields ``hint`` and every hint inside it, as its author wrote them.

    It walks a union's members, a generic's arguments, ``Annotated``'s type, what a ``type X = ...`` alias stands
    for, a type variable's bound, which a variable nothing fills in becomes, and a ``TypedDict``'s fields, a generic
    one's too. A host's own model or dataclass is its own, so its fields
    are not walked. ``list[Table[Row]] | None`` yields itself, ``list[Table[Row]]``, ``Table[Row]``, ``Row``, each of
    ``Row``'s field hints and ``None``.

    Args:
        hint: The hint.
        walked: The ``TypedDict``s and aliases already walked on the way down (by ``id``), so one that holds
            itself ends.

    Raises:
        NodeDeclarationError: As ``field_hints`` does, for a ``TypedDict`` field written as text that Python can't
            read.
    """
    yield hint
    parts: list[Any] = list(get_args(hint))
    if isinstance(hint, TypeVar) and hint.__bound__ is not None:
        parts.append(hint.__bound__)
    origin = get_origin(hint) or hint
    if (is_alias(hint) or is_typed_dict(hint)) and id(origin) not in walked:
        walked |= {id(origin)}
        if is_alias(hint):
            parts.append(alias_value(hint))
        else:
            parts += field_hints(hint).values()
    for part in parts:
        yield from hint_parts(part, walked)
