"""Names for types: conductor's own, and those of a host's classes.

Every type on an input or output needs an id, which an editor and a graph record know it by, and a title, which a
person sees. Conductor names Python's common types, the standard library's classes pydantic checks and pydantic's own
classes itself (``NAMES``): an ``int`` is ``"int"``, titled "Whole number", and a ``pathlib.Path`` is ``"Path"``.

A host's own pydantic model, dataclass or enum is a type by its name, since it says itself what its values are. Its id
is the name, and its title the name written out::

    class DeliveryAddress(BaseModel):   # "DeliveryAddress", titled "Delivery address"
        city: str

``@host_type`` gives a class another id or title, and declares any other class, such as a subclass of ``str``::

    @host_type("address", title="Address")
    class DeliveryAddress(BaseModel):
        city: str

The decorator checks the declaration right away and stores it on the class. ``declaration_of`` gives the id and title
of a class either way.
"""

from __future__ import annotations

import datetime
import re
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from fractions import Fraction
from ipaddress import (
    IPv4Address,
    IPv4Interface,
    IPv4Network,
    IPv6Address,
    IPv6Interface,
    IPv6Network,
)
from pathlib import Path
from re import Pattern
from typing import Annotated, Any
from uuid import UUID
from weakref import WeakKeyDictionary
from zoneinfo import ZoneInfo

from pydantic import (
    AfterValidator,
    AmqpDsn,
    AnyHttpUrl,
    AnyUrl,
    AnyWebsocketUrl,
    ByteSize,
    ClickHouseDsn,
    CockroachDsn,
    FileUrl,
    FtpUrl,
    HttpUrl,
    KafkaDsn,
    MariaDBDsn,
    MongoDsn,
    MySQLDsn,
    NameEmail,
    NatsDsn,
    PostgresDsn,
    RedisDsn,
    SnowflakeDsn,
    TypeAdapter,
    ValidationError,
    WebsocketUrl,
)
from pydantic.dataclasses import dataclass
from pydantic.errors import PydanticSchemaGenerationError
from pydantic_core import MultiHostUrl, Url, core_schema

from conductor._internal.base import class_without_a_schema, forget_built_hints
from conductor._internal.problem import (
    ConstantMessage,
    NodeDeclarationError,
    arguments_reason,
    conductor_error,
    declaration_problems,
    shape_error,
)
from conductor._internal.utils import qualified_name, written_out

from .hint import READ_AS, declares_fields, is_typed_dict, says_its_values

#: The id and title of each of Python's own classes that conductor names: the builtins, and the standard library's
#: classes pydantic checks. Each id is the class's name as a host imports it. Every value of one of these is a value of
#: its type, however it was made, so a validator keeps a value of exactly one of them as it is
#: (``Type.exact_classes``).
PYTHON_NAMES: Mapping[Any, tuple[str, str]] = {
    Any: ("Any", "Any value"),
    object: ("object", "Any value"),
    type(None): ("None", "Nothing"),
    bool: ("bool", "Yes or no"),
    int: ("int", "Whole number"),
    float: ("float", "Number"),
    Decimal: ("Decimal", "Decimal number"),
    str: ("str", "Text"),
    bytes: ("bytes", "Bytes"),
    datetime.date: ("date", "Date"),
    datetime.datetime: ("datetime", "Date and time"),
    datetime.time: ("time", "Time of day"),
    datetime.timedelta: ("timedelta", "Duration"),
    UUID: ("UUID", "UUID"),
    dict: ("dict", "Mapping"),
    list: ("list", "List"),
    tuple: ("tuple", "Tuple"),
    set: ("set", "Set"),
    frozenset: ("frozenset", "Set"),
    complex: ("complex", "Complex number"),
    Fraction: ("Fraction", "Fraction"),
    Path: ("Path", "File path"),
    Pattern: ("Pattern", "Regular expression"),
    deque: ("deque", "Queue"),
    Sequence: ("Sequence", "Sequence"),
    Mapping: ("Mapping", "Mapping"),
    ZoneInfo: ("ZoneInfo", "Time zone"),
    IPv4Address: ("IPv4Address", "IPv4 address"),
    IPv6Address: ("IPv6Address", "IPv6 address"),
    IPv4Interface: ("IPv4Interface", "IPv4 interface"),
    IPv6Interface: ("IPv6Interface", "IPv6 interface"),
    IPv4Network: ("IPv4Network", "IPv4 network"),
    IPv6Network: ("IPv6Network", "IPv6 network"),
}

#: The id and title of each class conductor names itself: Python's own (``PYTHON_NAMES``) and pydantic's. A value of
#: one of pydantic's may be made that its own check refuses, like ``ByteSize(-5)``, so it is always checked.
#: ``Series`` and ``Table`` are named in their own packages, and a class whose values are of another class, such as
#: pydantic's ``EmailStr``, is read as that class (``READ_AS``). Any other class is a host's own.
NAMES: Mapping[Any, tuple[str, str]] = {
    **PYTHON_NAMES,
    Url: ("Url", "URL"),
    MultiHostUrl: ("MultiHostUrl", "URL with several hosts"),
    AnyUrl: ("AnyUrl", "URL"),
    AnyHttpUrl: ("AnyHttpUrl", "HTTP URL"),
    HttpUrl: ("HttpUrl", "Web address"),
    FileUrl: ("FileUrl", "File URL"),
    FtpUrl: ("FtpUrl", "FTP URL"),
    WebsocketUrl: ("WebsocketUrl", "WebSocket URL"),
    AnyWebsocketUrl: ("AnyWebsocketUrl", "WebSocket URL"),
    PostgresDsn: ("PostgresDsn", "PostgreSQL URL"),
    CockroachDsn: ("CockroachDsn", "CockroachDB URL"),
    AmqpDsn: ("AmqpDsn", "AMQP URL"),
    RedisDsn: ("RedisDsn", "Redis URL"),
    MongoDsn: ("MongoDsn", "MongoDB URL"),
    KafkaDsn: ("KafkaDsn", "Kafka URL"),
    NatsDsn: ("NatsDsn", "NATS URL"),
    MySQLDsn: ("MySQLDsn", "MySQL URL"),
    MariaDBDsn: ("MariaDBDsn", "MariaDB URL"),
    ClickHouseDsn: ("ClickHouseDsn", "ClickHouse URL"),
    SnowflakeDsn: ("SnowflakeDsn", "Snowflake URL"),
    NameEmail: ("NameEmail", "Name and email address"),
    ByteSize: ("ByteSize", "Size in bytes"),
}

#: The hints conductor names that are no class a value is checked by: ``Any`` and ``None``. A type names no class for
#: them (``Type.classes``), so a registry never lists them among its types.
NO_CLASS: tuple[Any, ...] = (Any, type(None))

#: Each class conductor names itself, by its id. A host can't declare one of these ids. ``Type`` adds ``Series`` and
#: ``Table`` here when their packages are imported.
OWN_TYPES: dict[str, Any] = {own_id: named for named, (own_id, _) in NAMES.items()}

#: What conductor itself writes in the ids of types that aren't classes, so no class can have it as its id either.
_WRITTEN_IN_IDS = frozenset({"row", "Literal"})

#: What each class a node or a type was built with was taken for: the declaration it had, its class's name included, or
#: ``None`` for a dataclass that listed a node's outputs. Another declaration would hold for the nodes after it alone.
_TAKEN: WeakKeyDictionary[type, TypeDeclaration | None] = WeakKeyDictionary()

#: The attribute ``@host_type`` stores a class's ``TypeDeclaration`` in, read only by ``_own_declaration``.
_DECLARATION = "__conductor_type__"

#: The pattern of a type's id: one word of letters, digits, ``_``, ``.`` and ``-``, starting with a letter or ``_``. A
#: letter may be of any language, as in the name of a Python class.
TYPE_ID = re.compile(r"[^\W\d][\w.-]*")


def _not_blank(text: str) -> str:
    """Returns ``text`` if it has a character other than whitespace, so that pydantic can use it as a check.

    Raises:
        PydanticCustomError: ``blank_text``, for text that is empty or only spaces, tabs, newlines or other
            whitespace.
    """
    if not text.strip():
        raise conductor_error("blank_text", ConstantMessage.BLANK_TEXT)
    return text


#: A title or description a person reads about a node or a type in a palette, so it isn't empty or only whitespace.
#: ``@node``, ``subgraph`` and ``@host_type`` declare their title with it, and a node its description.
NotBlank = Annotated[str, AfterValidator(_not_blank)]


def _a_type_id(text: str) -> str:
    """Returns ``text`` if a host can declare it as a type's id, so that pydantic can use it as a check.

    Raises:
        PydanticCustomError: ``type_id_not_one_word`` if it isn't one word, since a type's id is written inside other
            ids, as in ``list[money]``. ``conductors_own_type_id`` if it is the id of one of conductor's own types,
            such as ``str``.
    """
    if not TYPE_ID.fullmatch(text):
        raise conductor_error(
            "type_id_not_one_word",
            "'{text}' isn't one word of letters, digits, '_', '.' or '-' that starts with a letter or '_', as a "
            "type's id is, since it is written inside other ids",
            {"text": text},
        )
    if text in OWN_TYPES or text in _WRITTEN_IN_IDS:
        raise conductor_error(
            "conductors_own_type_id",
            "'{text}' is the id of one of conductor's own types",
            {"text": text},
        )
    return text


@dataclass(frozen=True, config={"arbitrary_types_allowed": True, "strict": True})
class TypeDeclaration:
    """The id and title of a host's class. ``@host_type`` stores one on the class, as ``__conductor_type__``.

    It is only these three values. A type that needs behaviour of its own is a subclass of ``Type`` instead, like
    the ones for ``Series`` and ``Table``.

    Attributes:
        id: The name an editor and a graph record know the type by, such as ``"money"``. It is one word, with no
            ``[ ] | , :`` or space, since it is written inside other ids: ``list[Money]`` is ``list[money]``.
        title: What a person sees for the type, such as ``"Money"``.
        accepts: Other classes whose values an edge may pass to an input of this type.
    """

    id: Annotated[str, AfterValidator(_a_type_id)]
    title: NotBlank
    accepts: tuple[type, ...] = ()


def host_type[C: type](
    id: str, *, title: str, accepts: list[type] | tuple[type, ...] = ()
) -> Callable[[C], C]:  # noqa: A002  "id" is what describe() calls it
    """Gives a class of your own the id and title conductor shows it by.

    A pydantic model, a dataclass and an enum need none: each is a type by its class's name. Declare one
    to give it another id or title, to say what else it ``accepts``, or to return a dataclass as one value. Any other
    class, such as a subclass of ``str``, is always declared.

    Write it above the class, and above ``@dataclass`` if there is one. For a class from a library, call it
    directly::

        @host_type("text", title="Text")
        class Text(str): ...

        host_type("http-status", title="HTTP status")(http.HTTPStatus)   # a library's class

    A class conductor names itself, such as ``HttpUrl`` or ``EmailStr``, can't be declared, since the declaration is
    stored on the class and would rename it for every registry. Declare a subclass of it instead, which is a type of
    your own.

    A subclass of ``str``, ``int`` or another class conductor names needs nothing more. A value is checked as the
    parent class, then made into the subclass. A subclass doesn't inherit its parent's declaration, so declare it
    too.

    A declared class is one value. A node that returns a declared dataclass has one output, ``result``, where a
    dataclass with no declaration would give one output per field.

    Args:
        id: The name an editor and a graph record know the type by.
        title: What a person sees for the type.
        accepts: Other classes whose values an edge may pass to an input of this type.

    Returns:
        A decorator that stores the declaration on the class and returns the class.

    Raises:
        NodeDeclarationError: Right away, when the class is defined. ``invalid_declaration_argument``, with every
            fault in ``ctx.errors``, if the id isn't one word (``type_id_not_one_word``) or is one of conductor's own
            (``conductors_own_type_id``), the title is blank (``blank_text``), either isn't text, or ``accepts`` has something that isn't a
            class. Then, once the class is given, ``invalid_declaration_argument`` if it is one conductor names
            itself (``conductors_own_type``),
            ``type_declared_too_late`` if a node or a type was built with it under another declaration, or none,
            ``type_declaration_not_on_a_class`` if it isn't a class it can name,
            ``type_declaration_not_writable`` if it can't take a new attribute, ``type_not_supported_by_pydantic``
            if pydantic can't check its values, or those of a class in a field, ``type_not_named`` if a class in a field
            needs an ``@host_type`` of its own, and ``type_not_supported`` if a field's type is no type.
    """
    try:
        stored = TypeDeclaration(
            id=id, title=title, accepts=tuple(accepts) if isinstance(accepts, list) else accepts
        )
    except ValidationError as error:
        faults = [shape_error(fault, fault["loc"]) for fault in error.errors()]
        raise NodeDeclarationError(
            declaration_problems.invalid_declaration_argument(
                declared_with="@host_type",
                reason=arguments_reason(faults),
                errors=faults,
            )
        ) from None

    def declare(cls: C) -> C:
        if not isinstance(cls, type) or is_typed_dict(cls):
            raise NodeDeclarationError(
                declaration_problems.type_declaration_not_on_a_class(id=id, given=repr(cls))
            )
        # the declaration is stored on the class, so it would rename a class of conductor's own for every registry
        if cls in NAMES or cls in READ_AS:
            refused = shape_error(
                conductor_error(
                    "conductors_own_type",
                    "{cls} is one of conductor's own types; declare a subclass of it to give it an id of your own",
                    {"cls": cls.__qualname__},
                ),
                ["cls"],
            )
            raise NodeDeclarationError(
                declaration_problems.invalid_declaration_argument(
                    declared_with="@host_type", reason=arguments_reason([refused]), errors=[refused]
                )
            )
        if _TAKEN.get(cls, stored) != stored:
            raise NodeDeclarationError(
                declaration_problems.type_declared_too_late(id=id, cls=cls.__qualname__)
            )
        forget_built_hints()  # pydantic builds a field of the class written as text
        try:
            parent = _checked_as(cls)
        except NodeDeclarationError:  # a Table's own, raised as pydantic builds it
            raise
        except Exception:
            from .type import (
                refuse_what_is_no_type,  # Type is built on this module, so it is imported here
            )

            refuse_what_is_no_type(cls)
            raise
        try:
            setattr(cls, _DECLARATION, stored)  # _own_declaration reads it
        except TypeError:  # a class written in C, such as int
            raise NodeDeclarationError(
                declaration_problems.type_declaration_not_writable(id=id, cls=cls.__qualname__)
            ) from None
        if parent is not None:
            validated_as_parent = classmethod(
                lambda made, source, handler: core_schema.no_info_after_validator_function(
                    made, handler(parent)
                )
            )
            cls.__get_pydantic_core_schema__ = validated_as_parent  # type: ignore[attr-defined]  # pydantic's hook for a class's schema
        return cls

    return declare


def _checked_as(cls: type) -> type | None:
    """Returns the class a host's class is checked as: the one of conductor's own it is a subclass of, as ``str`` for
    ``class Text(str)``, or ``None`` for a class pydantic can check itself.

    Raises:
        NodeDeclarationError: ``type_not_supported_by_pydantic`` for a class that is neither, and the refusal of the
            class in its field for a dataclass (``unchecked_type``).
    """
    try:
        TypeAdapter(cls)
    except PydanticSchemaGenerationError as unchecked:
        parent = next((base for base in cls.__mro__[1:-1] if base in NAMES), None)
        if parent is not None:
            return parent
        if declares_fields(cls):
            raise unchecked_type(qualified_name(cls), unchecked) from None
        raise NodeDeclarationError(
            declaration_problems.type_not_supported_by_pydantic(cls=qualified_name(cls))
        ) from None
    return None


def unchecked_type(type_name: str, error: PydanticSchemaGenerationError) -> NodeDeclarationError:
    """Returns the refusal of a type that holds something pydantic can't check, such as a dataclass's field.

    A class is refused as it is on a port of its own, so its developer is told the same wherever it sits.

    Args:
        type_name: The type, as the refusal names it when what is inside it is no class.
        error: What pydantic raised. Its first sentence says what it can't check, and the rest is about pydantic's own
            config.
    """
    if (cls := class_without_a_schema(error)) is not None:
        try:
            declaration_of(cls)
        except NodeDeclarationError as refused:
            return refused
    return NodeDeclarationError(
        declaration_problems.type_not_supported(
            type=type_name, reason=error.message.partition(". ")[0]
        )
    )


def declaration_of(cls: type) -> TypeDeclaration:
    """Returns the id and title of a host's class: those ``@host_type`` gave it, or else those of its name.

    A class goes by its name when it says itself what its values are, a model or a dataclass by its fields and an enum
    by its members. Conductor can't see that of any other class, so its developer says it is a type with
    ``@host_type``. A declaration counts for the class it is written on, not for a subclass of it.

    Raises:
        NodeDeclarationError: ``type_not_supported_by_pydantic`` for a class pydantic can't check, ``type_not_named`` for
            any other that needs an ``@host_type``, and ``type_name_not_an_id`` if the class's name can't be an id.
    """
    declared = _own_declaration(cls) or _by_its_name(cls)
    _TAKEN.setdefault(cls, declared)
    return declared


def _by_its_name(cls: type) -> TypeDeclaration:
    """Returns the declaration of a class that has none of its own, as ``declaration_of`` says, or refuses the class."""
    if not says_its_values(cls):
        # an @host_type is asked for only where it would be taken. A bug in a class's own schema code is raised there
        if not hasattr(cls, "__get_pydantic_core_schema__"):
            _checked_as(cls)
        suggested_id, suggested_title = _suggested_declaration(cls)
        raise NodeDeclarationError(
            declaration_problems.type_not_named(
                cls=qualified_name(cls),
                suggested_id=suggested_id,
                suggested_title=suggested_title,
            )
        )
    try:
        return TypeDeclaration(id=cls.__name__, title=written_out(cls.__name__))
    except ValidationError as error:
        faults = [shape_error(fault, fault["loc"]) for fault in error.errors()]
        suggested_id, suggested_title = _suggested_declaration(cls)
        raise NodeDeclarationError(
            declaration_problems.type_name_not_an_id(
                cls=qualified_name(cls),
                reason=faults[0]["msg"],
                errors=faults,
                suggested_id=suggested_id,
                suggested_title=suggested_title,
            )
        ) from None


def is_declared(cls: type) -> bool:
    """Whether ``@host_type`` declared ``cls`` itself.

    ``@node`` asks it of a dataclass written as the return type: one with no declaration lists the node's outputs, and
    a declared one is one value.
    """
    if _own_declaration(cls) is not None:
        return True
    _TAKEN[cls] = None
    return False


def _own_declaration(cls: type) -> TypeDeclaration | None:
    """Returns what ``@host_type`` stored on ``cls`` itself, or ``None``: a parent's declaration doesn't count."""
    declared: TypeDeclaration | None = vars(cls).get(_DECLARATION)
    return declared


def _suggested_declaration(cls: type) -> tuple[str, str]:
    """Returns the id and title a refusal suggests for a class, so the developer can paste a declaration that works.

    They are the class's name and the name written out: ``InvoiceNumber`` gets ``"InvoiceNumber"`` and "Invoice number".
    A name that is one of conductor's own ids gets ``-type`` after it, so a class ``Path`` gets ``"Path-type"``. Of a
    name that is no word, as a class made at run time may have, the words in it are joined by ``-``.
    """
    suggested_id = "-".join(TYPE_ID.findall(cls.__name__))
    if suggested_id in OWN_TYPES or suggested_id in _WRITTEN_IN_IDS or not suggested_id:
        suggested_id = f"{suggested_id}-type".lstrip("-")
    return suggested_id, written_out(cls.__name__)


def accepted_classes(cls: type) -> tuple[type, ...]:
    """Returns the other classes whose values an edge may pass to an input of type ``cls``.

    These are the classes ``@host_type(accepts=...)`` lists. For a ``Temperature`` declared with
    ``accepts=[Celsius]`` it is ``(Celsius,)``. For a class with no declaration, like ``int``, it is ``()``.
    """
    declared = _own_declaration(cls)
    return () if declared is None else declared.accepts
