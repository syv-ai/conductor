"""``Type``: one type hint, wrapped with everything conductor needs to know about it.

A node's hint, like ``int`` or ``Annotated[list[str], Param(max_length=3)]``, is just a Python object. ``Type``
wraps it and answers conductor's questions about it. What is its id, and what title does a person see? What is its
pydantic schema? How is a value written as JSON? Which other types fit it, so an edge may join them?

``Type`` owns the check an argument of it gets, ``argument_validator``: its schema with conductor's rules added
(``rules.py``). Compiling asks it of a ``Literal``'s values, the run checks an edge's value with it, and a saved run is
read by it. When it refuses a value, ``Type.refusal`` explains why without quoting the value.

``Type(int)`` returns the same object every time, so the work of reading a hint is done once. ``Series`` and
``Table`` each have a subclass of ``Type``, in their own packages.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from enum import Enum
from types import FunctionType, MethodType, UnionType
from typing import (
    Annotated,
    Any,
    ClassVar,
    Literal,
    NamedTuple,
    NotRequired,
    TypeAliasType,
    TypedDict,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
)
from weakref import WeakValueDictionary

from annotated_types import Predicate, Timezone, Unit
from pydantic import (
    ImportString,
    Json,
    JsonValue,
    Secret,
    SecretBytes,
    SecretStr,
    StringConstraints,
    TypeAdapter,
    ValidationError,
)
from pydantic.errors import PydanticInvalidForJsonSchema, PydanticSchemaGenerationError
from pydantic.fields import FieldInfo
from pydantic.json_schema import JsonSchemaMode
from pydantic.types import EncodedBytes, EncodedStr
from pydantic_core import (
    CoreSchema,
    ErrorDetails,
    PydanticSerializationError,
    SchemaError,
    SchemaSerializer,
    SchemaValidator,
)

from conductor._internal.base import (
    HOSTS_OWN_CLASSES,
    JSON_CONFIG,
    JSON_CORE_CONFIG,
    WRITE_BY_NAME,
    JsonSchemaOfParts,
    Loc,
    annotated,
    checks_named_by,
    checks_only_a_limit,
    enum_members,
    field_checks,
    forget_built_hints,
    looked_up,
    parts_of,
    plain_json,
    refused_by_pydantic,
    schemas_in,
    under_definitions,
    union_of,
    with_arguments,
    with_definitions,
)
from conductor._internal.problem import (
    NodeDeclarationError,
    Problem,
    conductor_error,
    declaration_problems,
    is_conductor_error,
    shape_error,
    value_free_errors,
)
from conductor._internal.utils import qualified_name, written_out

from .choice import Choice, canonical_json, declared_choices
from .fit import fit
from .hint import (
    READ_AS,
    declares_fields,
    field_hints,
    has_own_config,
    hint_parts,
    is_alias,
    is_typed_dict,
    literal_classes,
    substituted,
    type_fields,
    types_and_left_out,
    union_members,
    unreadable_type,
)
from .host_type import NAMES, NO_CLASS, OWN_TYPES, PYTHON_NAMES, declaration_of, unchecked_type
from .json_schema import DescribedJsonSchema, WordedJsonSchema, takes_null
from .param import (
    CHOICES,
    LIMITS,
    SIZED,
    SUGGESTIONS,
    Param,
    as_written,
    model_only_arguments,
    not_taken,
    split_hint,
)
from .rules import with_rules, with_strict_rules

#: Generic classes whose arguments are each read as a ``Type`` too, so conductor's rules reach their items.
_CONTAINERS = (list, dict, tuple, set, frozenset)

#: What pydantic refuses a value with when a recursive type can't follow it to the end: one nested too deep, or one
#: that holds itself.
_NOT_FOLLOWED = frozenset({"recursion_depth_exceeded", "recursion_loop"})

#: The ``Type`` subclass for each generic class that has one: ``Series`` to ``SeriesType``, ``Table`` to
#: ``TableType``.
_KINDS: dict[Any, type[Type]] = {}

#: The key of a table's core schema metadata that keeps its row type: the ``TypedDict`` ``R`` of ``Table[R]``, or
#: ``Any`` for a bare ``Table``. ``Type.takes_any`` reads a table by its row, since the schema that reads a table's
#: JSON form takes any value in places of its own.
TABLE_ROW = "conductor_table_row"


def made_key(hint: Any) -> tuple[Any, ...]:
    """Returns the key ``Type`` keeps the ``Type`` of ``hint`` by: its class, itself, and its arguments in order.

    Python counts some hints equal that differ: ``int | str == str | int``, ``Literal["a", "b"] ==
    Literal["b", "a"]``, and, since ``1 == True``, ``Literal[1] == Literal[True]``. Keyed by the hint alone,
    ``Type(int | str)`` would return the ``Type`` made for ``str | int`` while that one lives. Its ``hint`` would
    read ``str | int``, and a ``Literal``'s choices would come in the other order.

    This keeps apart only hints that come here apart. ``typing`` caches a subscripted form itself, so a node author's
    ``Annotated[int | str, m]`` may already be the ``Annotated[str | int, m]`` made earlier in the process. The hints
    conductor builds are made past that cache (``base/typing_private.py``).
    """
    return type(hint), hint, tuple(made_key(arg) for arg in get_args(hint))


def _written(hint: Any) -> str:
    """Writes one bare hint as text, for ``Type.reads_as``.

    An ``Annotated`` nested inside it is written in full, with its metadata. A ``Literal``'s values are written
    sorted, since Python's typing cache may hand back ``Literal["s", "m"]`` where ``Literal["m", "s"]`` is written
    (see ``made_key``), and the order changes nothing about which values are taken.
    """
    origin, args = get_origin(hint), get_args(hint)
    if origin is Annotated:
        return Type(hint).reads_as
    if origin is Literal:
        return f"Literal{sorted(repr(value) for value in args)}"
    if is_alias(hint):
        return f"{hint.__module__}.{hint.__name__}"
    if args:
        name = "Union" if origin in (Union, UnionType) else _written(origin)
        return f"{name}[{', '.join(map(_written, args))}]"
    return qualified_name(hint) if isinstance(hint, type) else repr(hint)


def _written_metadata(metadata: Any) -> str:
    """Writes one piece of ``Annotated`` metadata as text, for ``Type.reads_as``::

        _written_metadata(AfterValidator(strip))  # "AfterValidator(func=my_module.strip)"

    The text must be the same in every process. Python's ``repr`` of a function, or of an object with no ``repr``
    of its own, has a memory address in it, which changes every time. So:

    - a function is written as its module and qualified name.
    - a dataclass, such as pydantic's ``AfterValidator`` or ``annotated_types``' ``Ge``, is written as its class
      name with each field written the same way.
    - an object with no ``repr`` of its own is written as its class.
    - anything else is its ``repr``.

    Two lambdas in the same function have the same name, so they are written the same.
    """
    if isinstance(metadata, (FunctionType, MethodType)):
        return qualified_name(metadata)
    # written as the pieces pydantic takes it apart into, so constr(to_lower=True) reads as it always has
    if isinstance(metadata, StringConstraints):
        return ", ".join(repr(piece) for piece in metadata)
    if dataclasses.is_dataclass(metadata):
        written = ", ".join(
            f"{f.name}={_written_metadata(getattr(metadata, f.name))}"
            for f in dataclasses.fields(metadata)
            if f.repr
        )
        return f"{type(metadata).__qualname__}({written})"
    if type(metadata).__repr__ is object.__repr__:
        return qualified_name(type(metadata))
    return repr(metadata)


class TypeRefusal(TypedDict):
    """Why a type refused a value, without quoting the value.

    ``Type.refusal`` returns one. Every kind of problem about a value a type refused takes these keys as its own, so a
    validator passes the refusal whole: ``invalid_input("inputs", name, graph_input=name, **refusal)``.

    Attributes:
        reason: The first error's message.
        errors: Pydantic's errors with the value taken out (``value_free_errors``), each with its ``type``,
            ``loc``, ``msg`` and maybe ``ctx``. Each ``loc`` keeps only steps the type declares, like list indexes
            and field names.
        column: The table column the first error is in, when it is in one.
    """

    reason: str
    errors: list[dict[str, Any]]
    column: NotRequired[str]


class Walked(NamedTuple):
    """Where the first steps of a pydantic error's ``loc`` lead inside a type (``Type._walked``).

    Attributes:
        type: The type they lead to.
        places: The steps a host is shown for them. A step that only names a form pydantic read a value in gives none.
        column: The table column they lead to, if they name one.
        left: The steps that are left.
    """

    type: Type
    places: Loc
    column: str | None
    left: Loc


class Type:
    """One type hint, with everything conductor needs to know about it.

    ``Type(hint)`` returns the same object for the same hint (``made_key``), so the work of reading a hint is done
    once. Nothing is worked out until it is asked for. The object lives as long as something uses it, such as a
    port or a loaded graph. A hint made while a graph loads goes away with the graph.

    ``Series`` and ``Table`` each have a subclass, registered with the class it is for::

        class SeriesType(Type, of=Series): ...

    After that, ``Type(Series[int])`` and ``Type(Series[int] | None)`` return a ``SeriesType``. Every subclass has
    the same attributes and methods. A subclass overrides only the ones whose answer differs for its values. So
    code that has a ``Type`` never checks whether it is a ``Series`` or a ``Table``.

    Attributes:
        hint: The hint, with its ``Annotated`` metadata and its type variables as written.
    """

    hint: Any
    _made: ClassVar[WeakValueDictionary[Any, Type]] = WeakValueDictionary()

    def __init_subclass__(cls, *, of: Any, value_class: type | None = None) -> None:
        """Registers the subclass as the ``Type`` of every hint written with the generic class ``of``.

        Args:
            of: The generic class a node author writes in a hint, such as ``Series`` or ``Table``.
            value_class: The class of the values at run time, if an author may write that class as the hint too,
                such as ``polars.DataFrame`` for ``Table``. A hint written with it is read as one written with
                ``of``.
        """
        _KINDS[of] = cls
        # the generic class's id is its name as a host imports it, so a host can't declare that id
        OWN_TYPES[of.__qualname__] = of
        if value_class is not None:
            READ_AS[value_class] = of

    def __new__(cls, hint: Any) -> Type:
        """Returns the ``Type`` of ``hint``.

        If the same hint already has one, that object is returned. Otherwise a new one is made, of the subclass
        registered for the hint.
        """
        key = made_key(hint)
        try:
            return Type._made[key]
        except KeyError:
            made = Type._made[key] = super().__new__(_kind_of(hint))
        # a hint that can't be hashed, like a Param whose Choice has a dict, gets a new object each time
        except TypeError:
            made = super().__new__(_kind_of(hint))
        made.hint = hint
        return made

    def __repr__(self) -> str:
        return f"Type({self.hint!r})"

    @functools.cached_property
    def closed(self) -> Any:
        """The hint with each type variable replaced by its bound, or by ``Any`` if it has none."""
        return substituted(self.hint, {})

    @functools.cached_property
    def _parts(self) -> tuple[Any, Param, tuple[Any, ...]]:
        """The closed hint, taken apart by ``split_hint`` into its bare type, ``Param`` and other metadata."""
        return split_hint(self.closed)

    @property
    def bare(self) -> Any:
        """The closed hint with ``Annotated`` taken off its members.

        This is the type a hook gets, in a parameter annotated ``type``, for the type arriving on an edge.
        """
        return self._parts[0]

    @functools.cached_property
    def options(self) -> tuple[Any, ...]:
        """The members of the bare hint, without ``None``."""
        return tuple(option for option in union_members(self.bare) if option is not type(None))

    @functools.cached_property
    def optional(self) -> bool:
        """Whether the type takes ``None``, as its own check says.

        It asks pydantic, which checks every value of the type, so no second rule says it. ``str | None``, ``Any``,
        ``object`` and ``Literal["a", None]`` take ``None``. ``str``, and ``Annotated[str | None, AfterValidator(f)]``
        where ``f`` refuses ``None``, don't.

        A host's own check may raise something else for ``None``, such as ``float(None)``'s ``TypeError``. That is a
        refusal too: a node returning ``None`` there fails the same way.
        """
        return self.takes_value(None)

    @functools.cached_property
    def gives_none(self) -> bool:
        """Whether a value of the type may be ``None``: its own check takes ``None`` and gives it back.

        ``int | None`` and ``Any`` may be ``None``. A type whose check makes 0 of a ``None`` takes one too, and so is
        ``optional``, but its values are always numbers.
        """
        return self.takes_value(None, as_it_is=True)

    @functools.cached_property
    def or_none(self) -> Type:
        """This type or ``None``, as its JSON schema says it: ``int | None`` for ``int``.

        It is the type itself when the ``json_schema`` of its written values takes ``null`` already. That isn't what
        ``optional`` asks: a host's check may take ``None`` and make a number of it, and its schema is then still a
        number's.
        """
        if takes_null(self.json_schema("serialization")):
            return self
        return Type(union_of((self.hint, type(None))))

    def takes_value(self, value: Any, *, as_it_is: bool = False) -> bool:
        """Says whether the type's argument check (``argument_validator``) takes ``value``, as the run checks it.

        This is the very check a value an edge gives gets on its call, laxly, so a question asked at compile of a
        type's values is answered by the run's own rule. ``fit`` asks it of a ``Literal`` source's values: ``1`` is
        taken by ``Annotated[float, Param(choices=[1.0])]``, ``None`` by any type that takes ``None`` beside its
        choices, and ``True`` is not taken by ``Literal[1]``.

        Args:
            value: The value to check.
            as_it_is: Also ask that the check gives ``value`` back as it is, of the same class, so it needs no
                converting: ``float`` takes ``1``, but gives back ``1.0``.
        """
        validate = self.argument_validator.validate_python  # a fault in the type itself raises here
        try:
            read = validate(value, strict=False)
        # a host's own check may raise something else where pydantic would refuse, like float(None)'s TypeError;
        # that is a refusal too, as ``optional`` says
        except Exception:  # noqa: BLE001
            return False
        return not as_it_is or (type(read) is type(value) and read == value)

    def refuses_as_a_list(self, value: list[Any]) -> bool:
        """Says whether every option of the type refuses the list ``value`` as a whole, not because of an item in it.

        It is the one rule for "this input takes no list", so a list wired or given to it should have been a loop
        over its items: compiling asks it with ``[]`` of an edge's input, and a call with the list it was given.
        ``str`` and a ``TypedDict`` refuse ``["a"]`` as a whole. ``list[str]``, ``tuple[int, ...]``, ``set[int]`` and a
        table take ``[]``, and ``Annotated[list[str], Param(min_length=1)]`` refuses it only by its limit. For
        ``int | list[int]`` given ``["x"]``, ``list[int]`` refuses it because of its item, so a loop isn't the fix.
        A recursive type, such as ``JsonValue``, takes a list, so one it can't follow to the end is refused for what
        is in it too. Each option is checked without its limits and choices.
        """
        for option in self.options:
            one = Type(option)
            try:
                one.argument_validator.validate_python(value)
            except ValidationError as error:
                faults = one.refusal(error)["errors"]
                if not any(fault["loc"] or fault["type"] in _NOT_FOLLOWED for fault in faults):
                    continue
            # a host's own check may raise something else where pydantic would refuse, as ``takes_value`` says
            except Exception:  # noqa: BLE001
                continue
            return False
        return True

    def check_declared(self) -> None:
        """Refuses the type if a node may not declare it on an input or an output.

        It is asked of each input and output a node declares, so ``@node`` and a hook's ports are held to one set
        of rules. A ``Type`` conductor makes for itself, like ``UNTYPED``, a saved run's, or one whose type variable
        a graph filled in, is never asked.

        A rule about the hint as its author wrote it, such as an alias in a ``Field(...)``, walks every hint inside it (``hint_parts``): a list's item, a ``TypedDict``'s field and a table's row, but not
        a field of a host's own model. The rules for a set, for bytes and for choices inside the type read the schema
        pydantic built (``_check_built``), which is what really checks and writes a value, so they reach inside a
        host's model too. The rules a type's own schema holds, its ``Param`` among them, reach as far as conductor
        builds that schema: a list's item is built as a ``Type`` of its own, but a ``TypedDict``'s field is read by
        pydantic itself. So
        ``Annotated[Series[int], Param(ge=0)]`` limits each item on a port and in a list, and is refused as a
        ``TypedDict``'s field (``param_limit_not_supported``).

        Raises:
            NodeDeclarationError: A ``Field(...)`` in the hint with an argument for a model's field
                (``field_argument_not_supported``), a ``Timezone`` (``timezone_in_hint``), a
                ``Unit`` (``unit_in_hint``), a check that asks for a value to be converted (``lax_reading_in_hint``), a named predicate written as metadata (``predicate_alias_in_hint``),
                a set anywhere (``type_not_supported_set``), a secret (``type_not_supported_secret``), an
                ``ImportString`` (``type_not_supported_import_string``), a type that decodes its value
                (``type_not_supported_decoding``), a ``Table`` whose row names no columns
                (``table_row_not_a_typed_dict``), a type pydantic has no schema for (``type_not_supported``), a class it has none for
                (``type_not_supported_by_pydantic``), a class that needs an ``@host_type`` (``type_not_named``), a class whose name can't be an id (``type_name_not_an_id``), named values that don't read back
                (``named_value_invalid``), choices that can't be read, at any depth (``choices_invalid``), a
                ``Param`` that doesn't fit, a class with a config of its own that reads a ``bytes`` field as text
                (``type_not_supported_bytes_as_text``), or a union that holds a ``Series`` beside another type than
                ``None`` (``series_beside_another_type``).
        """
        _check_series_alone(self.hint)
        parts = list(hint_parts(self.hint))
        for part in parts:
            _check_written(part)
        # Each is kept until all are checked, since a Type is built out of those inside it, and made anew once dropped.
        inside = [Type(part) for part in parts if get_origin(part) in (*_KINDS, Annotated)]
        # a Series' or Table's own rule comes after what's written in the hint, which names the fault more closely
        for one in inside:
            if get_origin(one.hint) in _KINDS:
                one._check_own_arguments()
            # pydantic itself reads a TypedDict's field, so a check there that doesn't fit is found here
            elif one._sets_a_check:
                one.schema  # noqa: B018
        # each of these raises for a fault in what it builds: the schema, a Series of rows stored as a table, a
        # part of the schema a node may not declare, the id of a class that is no type as it is, named values that don't
        # read back, and choices that can't be read
        self.returned_schema  # noqa: B018
        _check_built(self.schema)
        self.id  # noqa: B018
        self.argument_schema  # noqa: B018
        self.choices  # noqa: B018

    def check_members_apart(self) -> None:
        """Refuses the type if it is or holds a union with two members JSON writes alike (``_check_union``).

        Compiling asks it of the union a graph binds a type variable to, such as ``str | date`` when a ``str``
        and a ``date`` arrive at ``T``. Each member was declared, and checked, on its own, so only their union is
        new.

        Raises:
            NodeDeclarationError: ``union_members_alike``. The other declaration types ``_check_built`` raises only
                for a member that wasn't checked when it was declared.
        """
        _check_built(self.schema)

    def _check_own_arguments(self) -> None:
        """Refuses the arguments of a ``Series`` or ``Table`` hint that a node may not declare.

        ``check_declared`` calls it for each such hint inside a port's hint, the port's own included. ``Type``'s own
        takes every argument. A subclass with a rule overrides it: ``TableType`` refuses a row that names no columns,
        and ``SeriesType`` items whose choices can't be read.
        """

    @functools.cached_property
    def argument_schema(self) -> CoreSchema:
        """The schema an argument of the type is checked by: the type's ``schema`` with conductor's rules added
        (``with_rules``), so a number refuses a ``bool``.

        A saved run's graph inputs are read by it too, strictly, so the rules reach every door.
        """
        return with_rules(self.schema)

    @functools.cached_property
    def argument_validator(self) -> SchemaValidator:
        """Pydantic's validator built from ``argument_schema``, once per type.

        It checks a constant, a default, a graph input and a value from an edge, laxly or strictly, and reads the
        type's own choices. When it refuses a value, ``Type.refusal`` explains why without quoting the value.
        """
        return SchemaValidator(self.argument_schema, config=JSON_CORE_CONFIG)

    @functools.cached_property
    def output_schema(self) -> CoreSchema:
        """The schema an output of the type is checked by, strictly: what a node returns, or a person's answer.

        It is ``returned_schema`` with conductor's rules for a schema never read laxly (``with_strict_rules``), so an
        ``int`` or a ``float`` is left to pydantic's strict check to refuse a ``bool``. A value is what the
        type's own check gives, whatever its class: pydantic's ``EmailStr`` gives a ``str``, and ``AwareDatetime`` a
        ``datetime``.
        """
        return with_strict_rules(self.returned_schema)

    @functools.cached_property
    def output_validator(self) -> SchemaValidator:
        """Pydantic's validator built from ``output_schema``, once per type.

        Every caller reads with ``strict=True``, which ``output_schema`` relies on, so ``"12"`` is never an ``int``,
        ``"no"`` is never a ``bool`` and ``True`` is never a number. Each door's test pins that a ``bool`` is refused
        there. A ``Series`` comes out as the type a run stores it as (``SeriesItems`` or ``SeriesRows``).
        """
        return SchemaValidator(self.output_schema, config=JSON_CORE_CONFIG)

    @functools.cached_property
    def exact_classes(self) -> tuple[type, ...]:
        """The classes whose values a validator can keep as they are, without calling pydantic.

        A value whose class is exactly one of these needs no checking. ``Type(str)`` gives ``(str,)``, and
        ``Type(int | None)`` gives ``(int, type(None))``.

        Only Python's own classes (``PYTHON_NAMES``) are trusted this way, since every value of one is a value of its
        type. Any other class may make a value its own check refuses, like pydantic's ``ByteSize(-5)`` or a host's
        ``str`` subclass whose constructor checks nothing, so pydantic checks every value of it. It is ``()`` when any
        option of the type is not one of Python's own classes, or when the type has a limit, choices or other
        metadata.
        """
        options = union_members(self.bare)
        own = all(isinstance(option, type) and option in PYTHON_NAMES for option in options)
        return options if own and not self.limited else ()

    @property
    def _sets_a_check(self) -> bool:
        """Whether the hint sets a limit or one of pydantic's own checks, which may not fit the type it is on."""
        _, param, others = self._parts
        return bool(param.limits) or any(map(checks_named_by, others))

    @functools.cached_property
    def limited(self) -> bool:
        """Whether a value of the right class may still be refused, because the hint has limits, choices or other
        metadata."""
        _, param, others = self._parts
        return bool(others or param.limits) or param.choices is not None

    @functools.cached_property
    def reads_as(self) -> str:
        """A text for the type that is the same in every process, and differs for any two types that check a value
        differently.

        A class is written as its module and name, a generic with its arguments, a ``Literal`` with its values
        sorted, and a type alias by its name. A limit or a choice is written with its value. Anything else in
        ``Annotated`` is written by ``_written_metadata``. A title, a description and a widget are left out, since
        they change nothing about how a value is checked.

        This is the text that goes into the hash that decides whether a call can be reused.
        """
        bare, param, others = self._parts
        held = [
            f"{limit}={value!r}"
            for limit in sorted(LIMITS)
            if (value := getattr(param, limit)) is not None
        ]
        if param.choices is not None and self.choices is not None:
            held.append(f"choices={[choice.id for choice in self.choices]!r}")
        held += [_written_metadata(other) for other in others]
        return f"{_written(bare)}{held}" if held else _written(bare)

    @functools.cached_property
    def variables(self) -> tuple[TypeVar, ...]:
        """The type variables in the hint, which an edge or a graph input fills in."""
        if isinstance(self.hint, TypeVar):
            return (self.hint,)
        return (
            () if isinstance(self.hint, type) else getattr(self.hint, "__parameters__", ())
        )  # typing sets __parameters__ on every generic hint

    @functools.cached_property
    def id(self) -> str:
        """The name an editor and a graph record know the type by, without ``| None``.

        For example:

        - a host's class has the id its ``@host_type`` declares, like ``money``, or else its name, like ``Person``.
        - a union joins its members' ids: ``money | int``.
        - a generic has its class and arguments: ``list[int]``, or a bare ``list`` for ``list[Any]``.
        - a ``Literal`` has the types of its values, and a ``TypedDict`` its fields, like ``{name: str}``.
        - ``Series`` and ``Table`` get their id from their own subclass, like ``Series[int]``.
        - a type alias has its own name, and a type variable the id of its bound, or ``Any``.
        """
        return self._named[0]

    @property
    def text(self) -> str:
        """The id with ``| None`` added if the type allows ``None``, like ``str | None``.

        This is the name used for a type inside another type, and for the type an edge brings.
        """
        members = union_members(self.bare)
        # Literal[None] alone is named None already, so only a Literal with other values adds it
        may_be_none = type(None) in members or any(
            get_origin(member) is Literal and None in get_args(member) and len(get_args(member)) > 1
            for member in members
        )
        return f"{self.id} | None" if may_be_none and self.options else self.id

    @functools.cached_property
    def title(self) -> str:
        """What a person sees for the type, made from the titles of its classes."""
        return self._named[1]

    @functools.cached_property
    def classes(self) -> tuple[type, ...]:
        """The classes the id names, each once. A registry lists them by id in ``registry.types``."""
        return self._named[2]

    @functools.cached_property
    def _named(self) -> tuple[str, str, tuple[type, ...]]:
        """The type's id, its title and the classes they name, worked out together."""
        members = list(self.options) or [type(None)]
        if len(members) > 1:
            named = [Type(member)._named for member in members]
            return (
                " | ".join(n[0] for n in named),
                " | ".join(n[1] for n in named),
                tuple(dict.fromkeys(c for n in named for c in n[2])),
            )
        (one,) = members
        origin, args = get_origin(one) or one, get_args(one)
        if is_alias(one):
            return one.__name__, one.__name__, ()
        if origin is Literal:
            return Type(literal_classes(one))._named
        if (
            origin is Annotated
        ):  # a union's member keeps what checks it, which doesn't change its name
            return Type(one)._named
        # a TypedDict is known by its fields, and titled as any other class of a host's is
        if is_typed_dict(one):
            return _row_name(one, ()), written_out(origin.__name__), ()
        # checked before NAMES is looked up, since a value that is no type, like [int], may not be hashable
        _check_is_type(one)
        own_id, title = NAMES[origin] if origin in NAMES else _host_name(origin)
        own = () if origin in NO_CLASS else (origin,)
        if all(
            arg is Any for arg in args
        ):  # a generic that says nothing about its items is named bare
            return own_id, title, own
        inner = [Type(arg) for arg in args if arg is not Ellipsis]
        arguments_text = ", ".join("..." if arg is Ellipsis else Type(arg).text for arg in args)
        return (
            f"{own_id}[{arguments_text}]",
            title,
            tuple(dict.fromkeys((*own, *(c for of in inner for c in of.classes)))),
        )

    @functools.cached_property
    def _built(self) -> tuple[Any, TypeAdapter[Any]]:
        """The hint pydantic is given for the type, and pydantic's adapter for it.

        The type's schema and serializer come from the adapter. The arguments of a container, like the ``int`` of
        ``list[int]``, are each built as a ``Type`` of their own first, so conductor's rules reach them too.

        Raises:
            NodeDeclarationError: A ``Param`` that doesn't fit, a misplaced ``Context``, or something in the type
                pydantic has no schema for (``unchecked_type``).
        """
        bare, param, others = self._parts
        if isinstance(bare, Mapping):
            # pydantic reads a dict as a core schema, so a dict given as a type, like {"a": int}, is refused before
            # its schema is built
            _check_is_type(bare)
        options = []
        for option in union_members(bare):
            if get_origin(option) in _CONTAINERS or get_origin(option) in _KINDS:
                option = with_arguments(
                    get_origin(option),
                    tuple(
                        arg if arg is Ellipsis else Type(arg).carried for arg in get_args(option)
                    ),
                )
            elif get_origin(option) is Annotated:  # a union's member, built as a type of its own
                option = Type(option).carried
            options.append(option)
        read: Any = union_of(options)
        if metadata := (*others, *([param] if _in_the_schema(param) else [])):
            read = annotated(read, *metadata)
        # Every type writes and reads by JSON_CONFIG: a float that isn't finite as text, and bytes as base64. Pydantic
        # refuses a config beside a class that declares its fields, so such a class is handed to it under a type alias.
        # A model and a pydantic dataclass still write their fields by their own config, wherever they sit. A TypedDict
        # or a plain dataclass takes the config it sits in, as inside a list.
        forget_built_hints()  # pydantic builds a field of a host's class written as text

        def built(hint: Any) -> TypeAdapter[Any]:
            given: Any = (
                TypeAliasType("Fields", hint)
                if len(options) == 1 and declares_fields(options[0])
                else hint
            )
            adapter: TypeAdapter[Any] = TypeAdapter(given, config=JSON_CONFIG)
            adapter.rebuild()  # raises for a name written as text that isn't defined, which pydantic waits for
            return adapter

        try:
            # pydantic builds some checks and then refuses every value, as max_digits on an int. They are held to the
            # type by the rule a Param's limits are, each by itself
            for other in others:
                checks = checks_named_by(other)
                if checks and (
                    unknown := not_taken(
                        built(annotated(union_of(options), other)).core_schema, checks
                    )
                ):
                    raise NodeDeclarationError(
                        declaration_problems.param_limit_not_supported(
                            unknown_limits=unknown, type=as_written(bare)
                        )
                    )
            adapter = built(read)
        # a limit that does not fit the type, like ge=1.5 on an int
        except SchemaError as error:
            refused = shape_error(conductor_error("limit_value_invalid", str(error)))
            raise NodeDeclarationError(
                declaration_problems.param_limit_value_invalid(
                    limits=repr(param.limits), type=self.id, reason=refused["msg"], errors=[refused]
                )
            ) from None
        except PydanticSchemaGenerationError as unchecked:
            raise unchecked_type(self.id, unchecked) from None
        except NameError as undefined:
            raise unreadable_type(self.id, undefined) from None
        except NodeDeclarationError:  # a Table's or a Context's own, raised as pydantic builds it
            raise
        # a class may need a package that isn't installed, as NameEmail needs email-validator
        except ImportError as missing:
            raise NodeDeclarationError(
                declaration_problems.type_not_supported(type=self.id, reason=str(missing))
            ) from None
        # a part that is no type, or a text that can't be read, may make pydantic raise anything
        except Exception as error:
            _ = self.id  # a type that can't be named is refused for that first
            refuse_what_is_no_type(self.hint)
            if (reason := refused_by_pydantic(error)) is None:
                raise
            raise NodeDeclarationError(
                declaration_problems.type_not_supported(type=self.id, reason=reason)
            ) from error
        return read, adapter

    @property
    def carried(self) -> Any:
        """The hint pydantic is given for the type, for use inside another hint, like a list's item or a table's
        column."""
        return self._built[0]

    @property
    def schema(self) -> CoreSchema:
        """Pydantic's core schema of the type, which pydantic checks and writes a value of it by.

        Raises ``NodeDeclarationError`` (``type_not_supported``) for a type pydantic can't handle.
        """
        return self._built[1].core_schema

    @property
    def serializer(self) -> SchemaSerializer:
        """Pydantic's serializer for a value of the type."""
        return self._built[1].serializer

    def json_schema(self, mode: JsonSchemaMode) -> dict[str, Any]:
        """Returns the JSON schema of a value of the type, with every limit it has (``DescribedJsonSchema``).

        A type may be read from more forms than the one it is written in, as a table is from a list of rows. So it has
        a schema in each of pydantic's two modes. It is ``{}`` for a type pydantic can't write a JSON schema for. An
        editor then offers no control for it.

        Args:
            mode: ``"validation"`` for a value someone gives, and ``"serialization"`` for one conductor writes.
        """
        if mode not in self._json_schemas:
            try:
                self._json_schemas[mode] = self._built[1].json_schema(
                    **WRITE_BY_NAME, schema_generator=DescribedJsonSchema, mode=mode
                )
            except PydanticInvalidForJsonSchema:
                self._json_schemas[mode] = {}
        return self._json_schemas[mode]

    def worded_json_schema(self, mode: JsonSchemaMode) -> dict[str, Any]:
        """Returns ``json_schema(mode)`` with what each choice in it means in a ``description`` (``WordedJsonSchema``)."""
        return self._built[1].json_schema(
            **WRITE_BY_NAME, schema_generator=WordedJsonSchema, mode=mode
        )

    @functools.cached_property
    def _json_schemas(self) -> dict[JsonSchemaMode, dict[str, Any]]:
        """The JSON schemas written so far, by mode (``json_schema``)."""
        return {}

    @functools.cached_property
    def takes_any(self) -> bool:
        """Whether some part of the type takes any value, so a value given there is kept, at least partly, as its
        JSON.

        A constant ``{"id": "a"}`` on an input of ``Any`` stays that ``dict``, where on an input of a host's model
        ``Doc`` it becomes a ``Doc``. ``Any``, ``object`` and ``JsonValue`` take any value, and so does a type
        variable nothing filled in, which reads as ``Any`` (``closed``). So does any of them inside the type: a
        list's item, a dict's value, a tuple's or a union's member, a field of a ``TypedDict``, a model or a
        dataclass, a ``Series``' item and a table's column. ``dict[str, Any]`` and a bare ``list`` take any value,
        and so does a bare ``Table``, whose columns may be anything. A model, dataclass or ``TypedDict`` that allows
        extra fields (``extra="allow"``) takes any value in them, unless it types them. A type variable with a bound,
        ``T: Doc | int``, reads as its bound and takes no value of any kind.

        It reads the schema pydantic built (``_holds_any``), which is what really checks a value, so it reaches a
        host's own model and a class that builds its own schema.
        """
        return _holds_any(self.schema)

    @functools.cached_property
    def holds_a_table(self) -> bool:
        """Whether the type is a table, or has one inside it: a union's member, a list's item or a model's field."""
        return any(_is_table(part) for part in parts_of(self.schema))

    @functools.cached_property
    def runs_code_outside_its_tables(self) -> bool:
        """Whether reading a value of the type from JSON gives some part of it to a Python function, but for a table's.

        A validator does, whether it runs before, after or beside a table, a host's or one of pydantic's, and so does
        any other hook ``_reads_by_a_function`` names. With a ``Param(choices=...)`` inside, a function that writes a
        value does too, since a value is written to find its choice.
        """
        parts = [part for part in parts_of(self.schema, _read_from_json) if not _is_table(part)]
        has_choices = any(CHOICES in part.get("metadata", {}) for part in parts)
        return any(
            _reads_by_a_function(part) or (has_choices and _writes_by_a_function(part))
            for part in parts
        )

    @functools.cached_property
    def choices(self) -> tuple[Choice, ...] | None:
        """The choices the type takes, if it names any, or ``None``.

        They come from ``Param(choices=...)``, as the ``Param`` read them into the type's schema (``CHOICES``), so
        ``Param(choices=[1])`` on a ``float`` has the id ``1.0``. ``Type.check_declared`` reads them again by every
        other check on the hint, at any depth. Without a ``Param``, they are a ``Literal``'s values, an enum's members or
        the choices a ``type`` alias checks its values by (``_choices_checked_by``), each checked and
        converted by the type's argument check (``declared_choices``), so the enum ``Color``'s are its values, like
        ``"red"``.

        Raises:
            NodeDeclarationError: ``choices_invalid`` when ``Param``'s or a ``Literal``'s can't be read, as with a
                limit no value meets. ``Field`` reads them, so ``@node`` refuses such a type. An enum's members and a
                ``Literal``'s values read back by the time they are read here (``with_rules``).
        """
        _, param, _ = self._parts
        if param.choices is not None:
            # the Param is the hint's last metadata, so its schema is the type's own, maybe under its definitions
            read: tuple[Choice, ...] = under_definitions(self.schema)[0]["metadata"][CHOICES][1]
            return read
        given = None
        if len(self.options) == 1:
            (option,) = self.options
            if is_alias(option):
                given = _choices_checked_by(self.schema)
            elif get_origin(option) is Literal:
                given = get_args(option)
            elif isinstance(option, type) and issubclass(option, Enum):
                given = tuple(option)
        if given is None:
            return None
        return declared_choices(given, self.argument_validator, self.to_json, where=self.text)

    def narrowed(self, choices: tuple[Choice, ...]) -> Type:
        """Returns this type with its values limited to ``choices``, as an ``Ask`` limits a question's.

        The choices are a ``Param(choices=)`` on the type's classes, with its limits kept. A ``Literal`` is read as its
        values' classes, since a ``Literal``'s own choices are always all its values. So narrowing
        ``Literal["ida", "bo"] | None`` to ``"ida"`` gives ``Annotated[str | None, Param(choices=["ida"])]``, and its
        JSON schema's ``enum`` is ``["ida", None]``, written as for any other type with choices.

        Any other metadata, like a validator, is left out. The choices were read through it once already, and a check
        that converts a value, like one that adds ``"!"``, would convert them again, so its own choice would be
        refused. It changes nothing in the schema, which is what a narrowed type is for.

        The ``Param`` reads each id from its JSON form, as an answer is read, so a table's choice is a table again.

        Args:
            choices: Some of the type's values, each id in its JSON form, as ``read_choices`` gives them.
        """
        bare, param, _ = self._parts
        return Type(annotated(literal_classes(bare), *param.limits, Param(choices=choices)))

    @property
    def item(self) -> Type | None:
        """The type of one item, for a ``Series``. ``None`` for every other type."""
        return None

    @property
    def row(self) -> Type | None:
        """The type of one row, for a table: its ``TypedDict``, or ``dict``. ``None`` for every other type.

        A table input wired to a ``Series`` of rows gets all the rows as one table. Each row must be a valid
        value of this type.
        """
        return None

    def given_as_json(self, value: Any) -> Any:
        """Returns ``value``, which the type takes, as what to write as JSON for the type to read it back the same.

        For every type but a table it is ``value``.
        """
        return value

    @property
    def stored_hint(self) -> Any:
        """The type hint a saved run uses to write and read back a stored value of the type.

        For ``Type(int)`` it is ``int``. A ``Series`` gives the hint of the classes a run stores a Series as.
        """
        return self.hint

    @functools.cached_property
    def fields(self) -> Mapping[str, Any]:
        """The type hint of each field, by name, for a type that declares its fields: a model, a dataclass or a
        ``TypedDict``, a generic one's with its arguments filled in. Empty for any other type.

        ``type_fields`` reads them, so a field a value may leave out is given as its type, without ``NotRequired``.
        """
        return type_fields(self.options[0]) if len(self.options) == 1 else {}

    @property
    def returned_schema(self) -> CoreSchema:
        """The schema that checks what a node returned for an output of the type, or what a person answered.

        For most types it is ``schema``. A ``Series`` differs, since a run stores it as a ``SeriesItems`` or
        ``SeriesRows``.
        """
        return self.schema

    def to_json(self, value: Any) -> JsonValue:
        """Converts ``value``, a value of the type, to JSON data.

        A float that isn't finite, like ``inf``, becomes its text.

        Raises:
            PydanticSerializationError: The value can't be written as JSON, one nested too deep among them.
        """
        try:
            data = self.serializer.to_python(value, mode="json", **WRITE_BY_NAME)
        # pydantic's to_python raises a plain ValueError for a value nested too deep, or one that holds itself
        except ValueError as error:
            raise PydanticSerializationError(str(error)) from None
        return plain_json(data)

    def fits(self, source: Type) -> dict[TypeVar, Any] | None:
        """Says whether an edge may pass a value of ``source`` to this type, and what that binds its type variables
        to.

        A ``None`` reaches an input only if its hint says ``| None``. Anywhere else, the node isn't called for it.
        So a type variable binds to ``source`` without the ``None`` its whole value may be. Fed ``str | None``,
        both ``value: T`` and ``value: T | None`` bind ``T`` to ``str``. Fed ``list[str | None]``, ``values: list[T]``
        binds ``T`` to ``str | None``, since a ``None`` inside the list does reach the node.

        Returns:
            What each type variable binds to, or ``{}`` for a type without any. ``None`` if the value may not be
            passed. When a variable appears in two places, it binds to the union of both. A source outside a
            variable's bound doesn't fit.
        """
        bound: dict[TypeVar, Any] = {}
        return bound if fit(self.hint, source.closed, bound, "may") else None

    def always_takes(self, source: Type) -> bool:
        """Says whether this type takes every value of ``source``, converting it where it has to.

        ``float`` takes every ``int``, and makes a ``float`` of it. ``Annotated[int, Param(ge=0)]`` doesn't, though
        ``fits`` lets an edge try. A ``None`` that is the whole value doesn't count, as for ``fits``.
        """
        return fit(self.closed, source.closed, {}, "always")

    def holds(self, source: Type) -> bool:
        """Says whether every value of ``source`` is already a value of this type, so it needs no check per call.

        A ``None`` that is the whole value doesn't count, as for ``fits``.
        """
        return fit(self.closed, source.closed, {}, "as_it_is")

    def bind(self, bound: Mapping[TypeVar, Any]) -> Type:
        """Returns this type with its type variables replaced by what ``bound`` binds them to."""
        return Type(substituted(self.hint, bound))

    def refusal(
        self, error: ValidationError, under: tuple[str | int, ...] = (), *, exactly: bool = False
    ) -> TypeRefusal:
        """Explains why the type refused a value, without quoting the value.

        Say ``Type(list[int])`` refuses ``[1, "x"]``. The ``TypeRefusal`` has the ``reason``
        ``"Input should be a valid integer, unable to parse string as an integer"``, and one error with the
        ``loc`` ``[1]``.

        A class's own check that refuses a value of exactly that class says so in the ``reason``, since that is a fault
        in the class's schema, not in the value: a schema must take its own instance.

        A ``loc`` keeps list indexes, declared fields and table columns. It stops at the first other step, such as a
        dict key, since a key is part of the value. An error in a table's column names the column, in its message and
        its ``ctx``.

        Args:
            error: What pydantic raised when it checked a value of this type, or a value with one of this type
                inside it (see ``under``).
            under: The ``loc`` steps from what pydantic checked down to the value of this type. Say pydantic
                checked a mapping of outputs, and this is the type of the output ``count``: then ``under`` is
                ``("count",)``. Only the errors inside that value are used, and their ``loc`` starts there.
            exactly: Use only the errors at ``under`` itself, none inside it. A fault of a whole that holds values
                of other types, such as an answer of several questions that isn't a mapping, is explained this way,
                by ``UNTYPED``.
        """
        start = len(under)
        return self.refusal_of(
            [
                fault
                for fault in error.errors()
                if (fault["loc"] if exactly else fault["loc"][:start]) == under
            ],
            start,
        )

    def refusal_of(self, faults: Sequence[ErrorDetails], start: int) -> TypeRefusal:
        """Explains the faults of one value of the type, as ``refusal`` does, once they are picked out.

        A caller that explains the faults of many values from one ``ValidationError`` groups them itself and calls
        this for each, since ``refusal`` reads every fault of the error.

        Args:
            faults: The faults of the value, at least one, as ``ValidationError.errors()`` gives them.
            start: How many steps of each ``loc`` lead down to the value.
        """
        value_free = value_free_errors(faults)
        pairs = list(zip(value_free, faults, strict=True))
        columns: list[str] = []
        for value_free_error, raw in pairs:
            at, kept, column, owner = self, list[int | str](), None, self
            in_cell: tuple[int | str, ...] = ()
            steps = raw["loc"][start:]
            while steps and (walked := at._walked(steps)) is not None:
                inside, places, part, steps = walked
                if part is not None:
                    column, owner, in_cell = part, at, steps
                at = inside
                kept += places
            value_free_error["loc"] = kept
            if column is not None:
                columns.append(column)
                value_free_error["type"], value_free_error["msg"] = owner._fault_in(
                    column, value_free_error["type"], value_free_error["msg"], in_cell
                )
                value_free_error["ctx"] = {**value_free_error.get("ctx", {}), "column": column}
            # an error conductor raised about a whole column of a frame; a host's error may put anything in its ctx
            elif (
                is_conductor_error(raw)
                and (whole := value_free_error.get("ctx", {}).get("column")) is not None
            ):
                columns.append(whole)
                # the place of a table's JSON says where the column is, and a frame's column is known by its name
                if at.row is not None:
                    kept.append(whole)
        refusal = TypeRefusal(
            reason=self._own_class_refused(pairs[0][1], value_free[0]["msg"], start)
            or value_free[0]["msg"],
            errors=value_free,
        )
        if columns:
            refusal["column"] = columns[0]
        return refusal

    def _own_class_refused(self, first: Any, message: str, start: int) -> str | None:
        """Returns the reason for a refusal of a value of exactly the type's own class, or ``None`` for any other.

        Say a host's ``Colour`` reads only text, and a node returns ``Colour("red")``. Pydantic's message,
        "Input should be a valid string", says nothing of the cause: the class's schema doesn't take a ``Colour``. A
        type with a limit, choices or other metadata may refuse a value of its class, so it is left out, and so is one
        of Python's own classes, whose check refuses its own value only by conductor's rules, like an ``inf``. So is a
        refusal conductor raised itself, such as ``no_json_form``: the class's own check never ran.

        Args:
            first: The first of pydantic's raw errors, with the value it refused in ``input``.
            message: The same error's message without the value (``value_free_errors``), which the reason quotes,
                since a host's own check may write the value into its message.
            start: How many steps of its ``loc`` lead down to the value of this type, as ``refusal``'s ``under``.
        """
        refused = type(first.get("input"))
        if (
            first["loc"][start:]
            or is_conductor_error(first)
            or self.limited
            or refused in PYTHON_NAMES
            or refused not in self.options
        ):
            return None
        return f"the type's own check refuses a {refused.__name__}, a value of its own class ({message})"

    def _walked(self, steps: Loc) -> Walked | None:
        """Follows the first step of what is left of a pydantic error's ``loc``, a list index or a field name.

        For ``Type(list[Money])`` and the steps ``(0, "amount")``, it leads to ``Type(Money)``, with ``("amount",)`` left.

        Args:
            steps: The steps that are left, at least one.

        Returns:
            Where the step leads, or ``None`` if it isn't an index or a field of this type, such as a dict's key.
        """
        step, *left = steps
        origin = (
            (get_origin(self.options[0]) or self.options[0]) if len(self.options) == 1 else None
        )
        if (
            isinstance(step, int)
            and isinstance(origin, type)
            and (issubclass(origin, (list, tuple, set, frozenset)) or origin in _KINDS)
        ):
            args = [arg for arg in get_args(self.options[0]) if arg is not Ellipsis]
            return Walked(
                Type(args[min(step, len(args) - 1)] if args else Any), (step,), None, tuple(left)
            )
        if isinstance(step, str) and step in self.fields:
            return Walked(Type(self.fields[step]), (step,), None, tuple(left))
        return None

    def _fault_in(
        self, part: str, kind: str, msg: str, in_cell: tuple[int | str, ...]
    ) -> tuple[str, str]:
        """Returns the error's type and message, reworded to name the column ``part`` that ``_walked`` returned.

        ``kind`` is the error's type and ``msg`` its message, as ``value_free_errors`` wrote them. ``in_cell`` is the
        rest of the error's ``loc`` after the column, such as ``("money", "cents")`` for a field missing from a value
        inside a cell. It is ``()`` when the error is about the column itself. Only a table rewords the error. Any
        other type returns ``kind`` and ``msg`` as they are.
        """
        return kind, msg


def json_by_its_class(value: Any) -> JsonValue:
    """Writes an object as JSON by its own class's schema, where pydantic can't write it by itself.

    Pydantic writes a value it is handed without knowing its type. An object whose class gives its own schema, such
    as pydantic-extra-types' ``Color``, can only be written by that schema. Every place that writes or hashes a value
    no type is known for passes this, or a function that calls it, as pydantic's ``fallback``, so such an object is
    written one way everywhere: a value read from its JSON, a call's arguments hashed to reuse it, and the inputs a
    waiting call shows.

    Raises:
        TypeError: The object's class has no schema that writes it. Pydantic expects a ``fallback`` to raise it.
    """
    try:
        return Type(type(value)).to_json(value)
    # a class pydantic has no schema for, or whose schema can't write it
    except (NodeDeclarationError, PydanticSerializationError):
        raise TypeError(type(value).__name__) from None


def _check_series_alone(hint: Any) -> None:
    """Refuses a union that holds a ``Series`` beside a member other than ``None``.

    A ``Series`` says how many values a port deals with, so a union holds it only beside ``None``. Beside another
    type it would mean nothing: ``Series[int] | int`` fed a series would be called once per item instead of
    collecting it.

    Raises:
        NodeDeclarationError: ``series_beside_another_type``.
    """
    members = [member for member in union_members(split_hint(hint)[0]) if member is not type(None)]
    if len(members) > 1 and any(
        (isinstance(member, type) or get_origin(member) is not None)
        and Type(member).item is not None
        for member in members
    ):
        raise NodeDeclarationError(declaration_problems.series_beside_another_type())


#: The kinds of core schema that check a value by one schema inside them, beside a check of their own.
_AROUND_ONE = ("nullable", "function-before", "function-after", "function-wrap")


def _choices_checked_by(schema: CoreSchema) -> Sequence[Any] | None:
    """Returns the choices ``schema`` checks each value by, other than ``None``, or ``None`` if it has none.

    They are a ``Param``'s, a ``Literal``'s values or an enum's members. Those of one member of a union are no choices
    of the union, whose other members take more: ``Annotated[int, Param(choices=[1, 2])] | str`` has none.
    """
    part, definitions = under_definitions(schema)
    while part is not None:
        if (choices := part.get("metadata", {}).get(CHOICES)) is not None:
            read: tuple[Choice, ...] = choices[1]
            return read
        kind = part["type"]
        if kind == "definition-ref":
            part = looked_up(part, definitions)
        elif kind in _AROUND_ONE:
            part = part["schema"]
        else:
            return part.get({"literal": "expected", "enum": "members"}.get(kind, ""))
    return None


def _check_written(part: Any) -> None:
    """Refuses one hint inside a port's hint, as its author wrote it, if a node may not declare it.

    ``check_declared`` calls it for every hint ``hint_parts`` finds, and an ``Annotated``'s metadata is found as a
    part of its own. Pydantic would build ``Timezone`` and ``Unit``, and a named predicate such as ``LowerCase``
    written as metadata, and check nothing. An alias or a default in a ``Field(...)`` means something only on a field of
    a model. A secret writes a mask as its JSON, an ``ImportString`` runs the code its value names, and a type
    that decodes its value, such as ``Json[int]`` or ``Base64Bytes``, refuses the decoded value the next time it is
    checked.

    Raises:
        NodeDeclarationError: The kinds ``check_declared`` lists for each of these.
    """
    if isinstance(part, FieldInfo) and (arguments := model_only_arguments(part)):
        raise NodeDeclarationError(
            declaration_problems.field_argument_not_supported(arguments=arguments)
        )
    for check in field_checks(part) if isinstance(part, FieldInfo) else [part]:
        for named in checks_named_by(check).items():
            if named in _LAX:
                raise NodeDeclarationError(
                    declaration_problems.lax_reading_in_hint(argument=f"{named[0]}={named[1]}")
                )
    if isinstance(part, Timezone):
        raise NodeDeclarationError(declaration_problems.timezone_in_hint())
    if isinstance(part, Unit):
        raise NodeDeclarationError(declaration_problems.unit_in_hint())
    if get_origin(part) is Annotated:
        for metadata in get_args(part)[1:]:
            predicates = (
                [m for m in get_args(metadata)[1:] if isinstance(m, Predicate)]
                if get_origin(metadata) is Annotated
                else []
            )
            if predicates:
                raise NodeDeclarationError(
                    declaration_problems.predicate_alias_in_hint(predicate=repr(predicates[0]))
                )
    if _marked(part, (Secret, SecretStr, SecretBytes)):
        raise NodeDeclarationError(
            declaration_problems.type_not_supported_secret(type=as_written(part))
        )
    if _marked(part, (ImportString,)):
        raise NodeDeclarationError(
            declaration_problems.type_not_supported_import_string(type=as_written(part))
        )
    if _marked(part, (Json, EncodedBytes, EncodedStr)):
        raise NodeDeclarationError(
            declaration_problems.type_not_supported_decoding(type=as_written(part))
        )


#: The checks of pydantic's that ask for a value to be converted.
_LAX = (("strict", False), ("coerce_numbers_to_str", True))


def _marked(hint: Any, classes: tuple[type, ...]) -> bool:
    """Whether ``hint`` is one of ``classes``, bare or with its arguments, or an ``Annotated`` with one of them in its
    metadata.

    Pydantic writes some of its types either way: ``SecretStr`` and ``Secret[int]`` are classes, while
    ``Json[int]`` is ``Annotated[int, Json()]`` and ``Base64Bytes`` is ``Annotated[bytes, EncodedBytes(...)]``.
    """
    origin = get_origin(hint) or hint
    if isinstance(origin, type) and issubclass(origin, classes):
        return True
    return get_origin(hint) is Annotated and any(
        isinstance(metadata, classes) for metadata in get_args(hint)[1:]
    )


#: The core schema types of a class that declares its fields: a model, a pydantic or plain dataclass, and a
#: ``TypedDict``. Pydantic writes on each its class, and the config it really reads that class's fields by.
_DECLARES_FIELDS = HOSTS_OWN_CLASSES | {"typed-dict"}


def _check_built(schema: CoreSchema) -> None:
    """Refuses a type, by the schema pydantic built for it, if a node may not declare something inside it.

    The schema is what pydantic really checks and writes a value by, so this walk reaches every part of the type, the
    fields of a host's own model or dataclass included. It walks the schema once and refuses four things:

    - A set or a frozenset. A set has no order, so its JSON form is a list whose order may differ from one process to
      the next. Its value would then hash differently each time, and a call of it would never be reused.
    - A ``bytes`` field that its class reads and writes as text. Conductor writes and reads bytes as base64 text
      (``JSON_CONFIG``). A class with a config of its own, such as a pydantic model, or a ``TypedDict`` or plain
      dataclass given one with pydantic's ``with_config``, reads its fields by that config. A config that doesn't set
      the bytes to base64 takes them as text, which a saved run can't read back. A ``TypedDict`` or plain dataclass
      with no config of its own takes the config it sits in, so the class at fault is the one around it that has the
      config, and the field named is that class's.
    - A ``Param``'s choices that another check on the same hint moves off them, like an ``AfterValidator`` that adds
      ``"!"`` before the choices are compared. Every value would fail at run time. ``Param`` reads its choices by
      the type it is on; this reads them again by the part of the schema it built, on the port, a list's item, a
      dict's value or a model's field.
    - A union with two members JSON can't tell apart by their class (``_check_union``).

    Say ``class Tags(BaseModel)`` has the field ``tags: set[str]``. Then the schema of ``list[Tags]`` is refused,
    naming ``Tags.tags``.

    Args:
        schema: The type's core schema.

    Raises:
        NodeDeclarationError: ``type_not_supported_set``, ``type_not_supported_bytes_as_text``,
            ``choices_invalid`` or ``union_members_alike``.
    """
    # the schemas pydantic declared beside the type, by their ref, and the ids of those walked already, so each is
    # walked once
    definitions: dict[str, Any] = {}
    walked: set[int] = set()

    def walk(part: Any, held: tuple[str, str] | None, as_text: tuple[str, str] | None) -> None:
        """Walks one schema and every schema inside it.

        Args:
            part: A core schema.
            held: The nearest class around ``part`` that declares fields, by name, and its field ``part`` is in, or
                ``""`` until the walk reaches one of its fields.
            as_text: The nearest class around ``part`` with a config of its own, when that config reads bytes as
                text, and its field, as for ``held``.
        """
        kind = part["type"]
        if kind in ("set", "frozenset"):
            raise NodeDeclarationError(
                declaration_problems.type_not_supported_set(
                    type=_field_or(held, _set_written(part))
                )
            )
        if kind == "bytes" and as_text is not None:
            raise NodeDeclarationError(
                declaration_problems.type_not_supported_bytes_as_text(
                    cls=as_text[0], field=as_text[1]
                )
            )
        if kind == "definition-ref":
            if (referred := looked_up(part, definitions)) is not None and id(
                referred
            ) not in walked:
                walked.add(id(referred))
                walk(referred, held, as_text)
            return
        if kind == "definitions":
            definitions.update(under_definitions(part)[1])
        metadata = part.get("metadata", {})
        if (choices := metadata.get(CHOICES)) is not None:
            _check_choices(part, choices, definitions)
        if (suggestions := metadata.get(SUGGESTIONS)) is not None:
            _check_choices(
                part,
                suggestions,
                definitions,
                at_least=0,
                refused=declaration_problems.suggestions_invalid,
            )
        if kind == "union":
            _check_union(part, held, definitions)
        if kind in _DECLARES_FIELDS and isinstance(cls := part.get("cls"), type):
            held = (cls.__name__, "")
            # a class with no config of its own, and a schema with no config written on it, read by the config they
            # sit in; a table's row is read by its class's own config when it has one (json_typed_dict_schema)
            if has_own_config(cls) and "config" in part:
                config = part["config"]
                reads_text = (
                    config.get("ser_json_bytes") != "base64"
                    or config.get("val_json_bytes") != "base64"
                )
                as_text = (cls.__name__, "") if reads_text else None
        for one, field in schemas_in(part):
            walk(one, _in_field(held, field), _in_field(as_text, field))

    walk(schema, None, None)


def _holds_any(schema: CoreSchema) -> bool:
    """Says whether a type's core schema takes any value somewhere inside it, for ``Type.takes_any``.

    Pydantic builds ``Any``, ``object``, a type variable read as ``Any`` and the values inside ``JsonValue`` as an
    ``any`` schema, which keeps a value as it is given. So the walk looks for one at any depth, the way ``_member``
    reads ``Any``. A validator around an ``any`` schema counts too, since it may give the value back as it is, and so
    does a host's plain validator (``function-plain``), which takes the value with no schema checking it first. Of a
    schema that reads a value one way laxly and another strictly (``lax-or-strict``), only the strict way is walked,
    since a constant, a default and a caller's input are read strictly (``read_as_argument``). So pydantic's lax
    reading of an ``IPv4Address``, a plain validator, doesn't count.

    A model, dataclass or ``TypedDict`` that allows extra fields (``extra="allow"``) keeps an extra field's value as
    it is given, unless it types its extra fields (``__pydantic_extra__: dict[str, Doc]``), so it counts as well.

    A table is read by its row (``TABLE_ROW``) and not walked, since conductor reads a table's JSON form with ``any``
    schemas of its own, whatever its columns are.
    """
    return any(_takes_any_itself(part) for part in parts_of(schema, _walked_by_takes_any))


def _takes_any_itself(part: Mapping[str, Any]) -> bool:
    """Says whether one part of a type's core schema takes any value, by itself and not by a schema inside it, for
    ``_holds_any``. A table says it by its row."""
    if part["type"] in ("any", "function-plain") or _keeps_extra_fields(part):
        return True
    if _is_table(part):
        return Type(part["metadata"][TABLE_ROW]).takes_any
    return False


def _is_table(part: Mapping[str, Any]) -> bool:
    """Says whether a part of a core schema is a table's, which keeps its row in its metadata (``TABLE_ROW``)."""
    return TABLE_ROW in part.get("metadata", {})


def _read_from_json(part: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    """Returns the schemas inside one part of a core schema that read a value given as JSON, strictly.

    It leaves out the schemas for a value given in Python and for a lax reading, and those inside a table, whose
    functions are conductor's.
    """
    if _is_table(part):
        return ()
    if part["type"] == "lax-or-strict":
        return (part["strict_schema"],)
    if part["type"] == "json-or-python":
        return (part["json_schema"],)
    return (one for one, _ in schemas_in(part))


def _reads_by_a_function(part: Mapping[str, Any]) -> bool:
    """Says whether one part of a core schema gives the value it reads, or a value inside it, to a Python function.

    It is a validator of any kind, a class's own ``__init__``, ``__new__``, ``__post_init__`` or ``_missing_``, a
    function that picks a union's member, or one that makes a default from the fields before it. The check of a
    ``Param``'s choices, which is conductor's, and of a limit, which is pydantic's, hand the value on as it is and don't
    count.
    """
    match part:
        case (
            {"custom_init": True}
            | {"post_init": str() | True}
            | {"default_factory_takes_data": True}
        ):
            return True
        case {"function": _}:
            return CHOICES not in part.get("metadata", {}) and not checks_only_a_limit(part)
        case {"type": "tagged-union", "discriminator": discriminator}:
            return callable(discriminator)
        case {"type": "enum", "cls": cls}:
            # pydantic calls it for a value that is no member's
            return any("_missing_" in vars(base) for base in cls.__mro__ if base is not Enum)
        case {"type": "named-tuple", "cls": cls}:
            # a NamedTuple can't have a __new__ of its own, and a class made from one can
            return tuple not in cls.__bases__
        case _:
            return False


def _writes_by_a_function(part: Mapping[str, Any]) -> bool:
    """Says whether one part of a core schema gives the value it writes to a Python function."""
    return (
        "function" in part.get("serialization", {})
        or "serialization_exclude_if" in part
        or bool(part.get("computed_fields"))
    )


def _walked_by_takes_any(part: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    """Returns the schemas inside one part of a core schema that ``_holds_any`` walks into.

    Of a ``lax-or-strict`` schema it is only the strict one. Of a table it is none, since its row says whether it
    takes any value (``_takes_any_itself``). Of any other schema it is every schema inside it (``schemas_in``).
    """
    if part["type"] == "lax-or-strict":
        return (part["strict_schema"],)
    if _is_table(part):
        return ()
    return (one for one, _ in schemas_in(part))


def _keeps_extra_fields(schema: Mapping[str, Any]) -> bool:
    """Says whether a core schema is a class that declares fields and keeps an extra field's value as it is given.

    A model or a dataclass says ``extra="allow"`` in its config, and a ``TypedDict`` on itself. A model that types its
    extra fields has an ``extras_schema`` in its fields' schema, which checks them, so it keeps no value as it is.
    """
    if schema["type"] not in _DECLARES_FIELDS:
        return False
    fields = schema.get("schema", {})
    allowed = "allow" in (
        schema.get("extra_behavior"),
        fields.get("extra_behavior"),
        schema.get("config", {}).get("extra_fields_behavior"),
    )
    return allowed and "extras_schema" not in schema and "extras_schema" not in fields


def _field_or(held: tuple[str, str] | None, otherwise: str) -> str:
    """Names a place in a type: the field of the class that holds it, as Python names one (``Tags.tags``), or
    ``otherwise`` when no class holds it."""
    return otherwise if held is None else ".".join(name for name in held if name)


#: The core schema types whose name is the name of the Python class they check, so a set of them is named the way
#: its developer wrote it: ``set[str]``.
_NAMED_AS_PYTHON = frozenset(
    {"str", "int", "float", "bool", "bytes", "date", "datetime", "time", "timedelta"}
)


def _set_written(schema: dict[str, Any]) -> str:
    """Writes a ``set`` or ``frozenset`` schema as its developer wrote the set: ``set[str]``, ``frozenset[Money]``.

    The schema keeps no hint, so its items are named by their schema: one of Python's own classes by its name, a
    class that declares its fields by the class's name. Items of any other kind, like a list, are left out, and the
    set is named bare: ``set``.
    """
    items = schema.get("items_schema", {})
    if items.get("type") in _NAMED_AS_PYTHON:
        return f"{schema['type']}[{items['type']}]"
    if isinstance(cls := items.get("cls"), type):
        return f"{schema['type']}[{cls.__name__}]"
    return str(schema["type"])


def _check_union(
    union: CoreSchema, held: tuple[str, str] | None, definitions: dict[str, Any]
) -> None:
    """Refuses a union with two members whose values JSON can't tell apart by their class.

    A run keeps a value as JSON, which says nothing of its class, and pydantic reads a union back as the member that
    takes it best, the first where two take it as well. So a union is refused when two of its members are written
    alike (``_alike``). ``Heron | Egret``, ``str | date``, ``int | IntEnum``, ``Literal[1] | float`` and
    ``list[Heron] | list[Egret]`` are refused.

    That refuses some unions pydantic could tell apart, such as two models with different required fields, since
    which it can is not one rule a reader can see. ``X | None`` and members of different JSON kinds, like
    ``int | str``, are kept. A union pydantic tells apart by a ``Discriminator`` is a schema of another kind, and
    isn't walked here.

    Args:
        union: The union's schema.
        held: The class around the union, by name, and its field the union is in, as ``_check_built`` keeps it.
        definitions: The schemas pydantic declared beside the type, which a member may refer to.

    Raises:
        NodeDeclarationError: ``union_members_alike``.
    """
    # a union pydantic builds inside one type, saying an error of its own, like a Path's, gives that type whichever
    # member reads a value
    if union.get("custom_error_type") is not None:
        return
    members = [_member(choice, definitions, frozenset()) for choice in _choices(union)]
    for at, member in enumerate(members):
        for other in members[at + 1 :]:
            if _alike(member, other):
                raise NodeDeclarationError(
                    declaration_problems.union_members_alike(
                        type=_field_or(held, " | ".join(one.name for one in members)),
                        member=member.name,
                        alike=other.name,
                    )
                )


def _choices(union: Mapping[str, Any]) -> list[Any]:
    """Returns the member schemas of a union's schema."""
    return [choice[0] if isinstance(choice, tuple) else choice for choice in union["choices"]]


@dataclasses.dataclass(frozen=True)
class _Member:
    """One member of a union, as ``_alike`` compares two.

    Attributes:
        name: The member as a problem names it, such as ``Heron`` or ``list[Heron]``.
        schema: Its core schema, with the definitions it refers to, which ``_reads_as_another`` asks.
        kinds: The JSON kinds pydantic's JSON schema of it says its values are written as: ``"string"``,
            ``"number"``, ``"boolean"``, ``"array"`` or ``"object"``. None for a member pydantic writes no JSON
            schema for.
        cls: What reads a value back: the class a model, dataclass, ``TypedDict`` or enum names, or else the core
            schema's type and the JSON schema's format, such as ``("lax-or-strict", "path")``.
        named: The values of an enum or a ``Literal``, which name each value a member takes, or ``None``.
        parts: What a list, a tuple or a dict holds, compared part by part with another of its class: a list's
            items, each of a tuple's positions, a dict's keys and its values. Each part is its members.
        rows: Whether it is a table, which reads a list of objects as its rows.
    """

    name: str
    schema: Any
    kinds: frozenset[str]
    cls: Any
    named: tuple[Any, ...] | None = None
    parts: tuple[tuple[_Member, ...], ...] = ()
    rows: bool = False


#: The schemas a member is looked through to the schema they wrap: a validator around it, a default, ``None``.
_WRAPPERS = ("function-before", "function-after", "function-wrap", "nullable", "default")


def _member(schema: Any, definitions: dict[str, Any], walked: frozenset[str]) -> _Member:
    """Returns a union member as ``_alike`` compares it (``_Member``).

    A reference, and a validator, a default or ``None`` around the member are looked through to the member itself.
    ``Any`` is of no kind, and alike with nothing.

    Args:
        schema: The member's schema.
        definitions: The schemas pydantic declared beside the type.
        walked: The references already followed to here, so a type that holds itself ends.
    """
    while schema is not None and (
        schema["type"] == "definition-ref" or schema["type"] in _WRAPPERS
    ):
        if schema["type"] == "definition-ref":
            if schema["schema_ref"] in walked:
                return _Member(str(schema["schema_ref"]), None, frozenset(), None)
            walked |= {schema["schema_ref"]}
            schema = looked_up(schema, definitions)
        else:
            schema = schema["schema"]
    if schema is None or schema["type"] == "any":
        return _Member("Any", None, frozenset(), None)
    whole = with_definitions(schema, definitions)
    kind = schema["type"]
    if kind == "literal":
        expected = tuple(schema["expected"])
        return _Member(f"Literal{list(expected)}", whole, frozenset(), kind, named=expected)
    if kind == "enum":
        return _Member(
            schema["cls"].__name__,
            whole,
            frozenset(),
            schema["cls"],
            named=tuple(enum_members(schema)),
        )
    try:
        written = JsonSchemaOfParts().generate(whole, mode="serialization")
    except PydanticInvalidForJsonSchema:
        written = {}
    written = written.get("$defs", {}).get(written.get("$ref", "").rpartition("/")[2], written)
    kinds = {"number" if one == "integer" else one for one in _json_types(written)}
    if schema.get("metadata", {}).get(SIZED):
        # a table, which is sized by its rows
        row = schema["metadata"][TABLE_ROW]
        row = (get_origin(row) or row) if is_typed_dict(row) else None
        name = f"Table[{row.__name__}]" if row is not None else "Table"
        return _Member(name, whole, frozenset(kinds), ("Table", row), rows=True)
    if kind in ("list", "tuple", "dict"):
        return _Member(
            _container_name(kind, (parts := _parts(schema, definitions, walked))),
            whole,
            frozenset(kinds),
            kind,
            parts=parts,
        )
    if (cls := _class_of(schema)) is not None:
        return _Member(cls.__name__, whole, frozenset(kinds), cls)
    return _Member(
        _PYTHON_NAME.get(kind, kind), whole, frozenset(kinds), (kind, written.get("format"))
    )


#: The Python names of the core schema types whose name is not the class's own.
_PYTHON_NAME = {"decimal": "Decimal", "uuid": "UUID"}


def _class_of(schema: Mapping[str, Any]) -> type | None:
    """Returns the class a member's schema names: a model's, dataclass's, ``TypedDict``'s or enum's own, or else the
    first class inside it, such as the class a ``Path``'s check asks a Python value to be an instance of, or
    ``None``.

    The walk (``parts_of``) follows a reference into the definitions written inside ``schema``. A member's schema has
    none: ``_member`` looks a reference up before it asks, and pydantic writes a type's definitions around the whole
    type, not inside a member. So for a member it finds the same class as a walk that never follows a reference.
    """
    return next(
        (part["cls"] for part in parts_of(schema) if isinstance(part.get("cls"), type)), None
    )


def _json_types(written: Mapping[str, Any]) -> list[str]:
    """Returns the JSON types a JSON schema says its values are: its ``type``, one or several."""
    found = written.get("type", [])
    return [found] if isinstance(found, str) else list(found)


def _parts(
    schema: Mapping[str, Any], definitions: dict[str, Any], walked: frozenset[str]
) -> tuple[tuple[_Member, ...], ...]:
    """Returns what a list, a tuple or a dict holds, part by part (``_Member.parts``). A tuple of any length, like
    ``tuple[int, ...]``, has one part, as a list has."""

    def members(part: Any) -> tuple[_Member, ...]:
        if part is None:
            return (_member(None, definitions, walked),)
        return tuple(
            _member(one, definitions, walked)
            for one in (_choices(part) if part["type"] == "union" else [part])
        )

    if schema["type"] == "dict":
        return members(schema.get("keys_schema")), members(schema.get("values_schema"))
    inside = schema.get("items_schema")
    if schema["type"] == "tuple" and schema.get("variadic_item_index") is None:
        return tuple(members(one) for one in inside or [])
    if isinstance(inside, list):
        inside = inside[schema.get("variadic_item_index") or 0] if inside else None
    return (members(inside),)


def _container_name(kind: str, parts: tuple[tuple[_Member, ...], ...]) -> str:
    """Names a list, a tuple or a dict by what it holds: ``list[Heron]``, ``tuple[str, int]``."""
    return f"{kind}[{', '.join(' | '.join(one.name for one in part) for part in parts)}]"


def _alike(one: _Member, other: _Member) -> bool:
    """Says whether JSON writes two union members alike, so a value of one may read back as the other.

    - A member of named values, an enum's or a ``Literal``'s, is alike with another member that reads one of its
      values as a value of another class (``_reads_as_another``): ``int`` reads ``IntEnum.ONE`` as ``1``, and
      ``float`` reads ``Literal[1]``'s ``1`` as ``1.0``, but ``date`` reads no ``"auto"``.
    - A table is alike with a list or a tuple of objects, which it reads as its rows: ``Table[Row] | list[Row]``.
      ``Table[Row] | list[str]`` and ``Table[T] | list[T]``, whose items may be anything, are not.
    - Two lists, two tuples or two dicts are alike when a part of one is alike with the same part of the other: a
      list's items, a tuple's position, a dict's keys or its values. Tuples of different lengths are never alike.
    - Any other two are alike when pydantic's JSON schema says both are written as one JSON kind and they are of
      different classes: ``str | date``, ``list[int] | tuple[int, ...]``. ``int`` and ``float`` are the one pair
      JSON tells apart, by a float's point, which an ``int`` never reads.
    """
    if one.named is not None or other.named is not None:
        return _reads_as_another(one, other) or _reads_as_another(other, one)
    if one.rows != other.rows:
        array = one if other.rows else other
        if "array" in array.kinds:
            return any("object" in member.kinds for part in array.parts for member in part)
    if one.cls == other.cls and one.parts:
        return len(one.parts) == len(other.parts) and any(
            _alike(member, other_member)
            for part, other_part in zip(one.parts, other.parts, strict=True)
            for member in part
            for other_member in other_part
        )
    if one.cls == other.cls or {one.cls, other.cls} == {("int", None), ("float", None)}:
        return False
    return bool(one.kinds & other.kinds)


def _reads_as_another(named: _Member, other: _Member) -> bool:
    """Says whether ``other`` reads one of the named values of ``named`` as a value of another class.

    It is asked twice for each value: as a saved run reads it, strictly from its JSON, and as Python reads it
    laxly, where ``1`` is ``True`` and ``1.0`` is ``1``, so a value comes back as an equal value of another class.
    A member with no schema of its own (``Any``) reads nothing here.
    """
    if named.named is None or other.schema is None:
        return False
    reader = SchemaValidator(other.schema)
    for value in named.named:
        plain = value.value if isinstance(value, Enum) else value
        try:
            if type(reader.validate_json(json.dumps(plain), strict=True)) is not type(value):
                return True
        except (ValidationError, ValueError, TypeError):
            pass
        try:
            read = reader.validate_python(plain, strict=False)
        except (ValidationError, ValueError, TypeError):
            continue
        if type(read) is not type(value) and read == value:
            return True
    return False


def _check_choices(
    checked: CoreSchema,
    choices: tuple[Type, Any],
    definitions: dict[str, Any],
    *,
    at_least: int = 1,
    refused: Callable[..., Problem] = declaration_problems.choices_invalid,
) -> None:
    """Refuses a ``Param``'s choices, or its suggestions, that the part of a schema it built refuses.

    ``checked`` checks one value: the type under the ``Param``, with every other check on the same hint, and then
    whether the value is one of the choices. Conductor hands a ``Param`` to pydantic after the hint's other
    metadata, wherever it is written. Each choice is read by it with ``declared_choices``, the reader ``Param``
    reads them with, so the fault is the same ``choices_invalid`` or ``suggestions_invalid`` at any depth.

    Args:
        checked: The schema ``Param`` built, with its choices in its metadata (``CHOICES``).
        choices: What the metadata keeps: the type the ``Param`` is on, with its limits, which the problem names,
            and the choices as it read them, or the suggestions as given.
        definitions: The schemas pydantic declared beside the type, which ``checked`` may refer to.
    """
    # reading a value is built on Type, so the reader is imported here
    from .read import read_entering_value

    on, read = choices
    whole = with_definitions(checked, definitions)
    serializer = SchemaSerializer(whole, config=JSON_CORE_CONFIG)

    def write(value: Any) -> JsonValue:
        return plain_json(serializer.to_python(value, mode="json", **WRITE_BY_NAME))

    def changed(choice: Choice) -> bool:
        """Whether the hint's other checks, without the look at the choices, read ``choice`` as another value."""
        others = with_definitions(cast("Any", checked)["schema"], definitions)
        try:
            value = read_entering_value(
                SchemaValidator(others, config=JSON_CORE_CONFIG), choice.id, title="choice"
            )
        except ValidationError:  # one of them refuses it, such as choices written inside the type
            return False
        return canonical_json(write(value)) != canonical_json(choice.id)

    declared_choices(
        read,
        SchemaValidator(whole, config=JSON_CORE_CONFIG),
        write,
        where=as_written(on.bare),
        changed=changed,
        at_least=at_least,
        refused=refused,
    )


def _in_the_schema(param: Param) -> bool:
    """Whether ``param`` says something the schema of its type has: a limit, choices or suggestions."""
    return bool(param.limits) or param.choices is not None or param.suggestions is not None


def _in_field(owner: tuple[str, str] | None, name: str | None) -> tuple[str, str] | None:
    """Returns ``owner`` inside its field ``name``, when the walk has not yet reached one of its fields.

    ``owner`` is kept as it is for a ``name`` of ``None``, a schema that is no field. A field further down, of a
    class with no config of its own, keeps the owner's field, which is the one to fix.
    """
    if name is None or owner is None or owner[1]:
        return owner
    return owner[0], name


def _check_is_type(hint: Any) -> None:
    """Checks that a hint is a type, or a generic of one, and not some other value like ``5``, ``[int]`` or ``{}``.

    Raises:
        NodeDeclarationError: ``type_not_supported`` if the hint is no type.
    """
    if not isinstance(get_origin(hint) or hint, type):
        raise NodeDeclarationError(
            declaration_problems.type_not_supported(type=repr(hint), reason="it is no type")
        )
    # pydantic calls the hook of a type on the class, and that of metadata, such as a Param, on an instance of it
    if inspect.isfunction(inspect.getattr_static(hint, "__get_pydantic_core_schema__", None)):
        raise NodeDeclarationError(
            declaration_problems.type_not_supported(
                type=as_written(hint),
                reason="it is metadata, which goes beside a type in Annotated, and no type",
            )
        )


#: The problems' types for a part that is no type, and for one written as text that can't be read.
_NO_TYPE = frozenset(
    {
        declaration_problems.type_not_supported.type,
        declaration_problems.type_not_supported_name_not_defined.type,
    }
)


def refuse_what_is_no_type(hint: Any, walked: frozenset[int] = frozenset()) -> None:
    """Refuses a hint with a part that is no type, or with one written as text that can't be read.

    Pydantic looks at such a part only as it builds the hint, and may raise anything for it. It takes a dataclass's
    instance for a class, for one, and raises an ``AttributeError`` for the name it doesn't have. So this is asked
    once pydantic has raised, and returns when the parts are all types and the error is another's.

    Args:
        hint: The hint. The fields of a host's class in it are looked at too.
        walked: The classes already looked at on the way down (by ``id``), so one that holds itself ends.

    Raises:
        NodeDeclarationError: One of ``_NO_TYPE``.
    """
    try:
        _ = Type(hint).id  # naming a type checks each part of it
    except NodeDeclarationError as refused:
        if refused.problems[0].type in _NO_TYPE:
            raise
    for part in hint_parts(hint):
        if declares_fields(part) and id(part) not in walked:
            for field in field_hints(part).values():
                refuse_what_is_no_type(field, walked | {id(part)})


def _row_name(row: Any, enclosing: tuple[Any, ...]) -> str:
    """Names a ``TypedDict`` by its fields, a generic one's with its arguments filled in.

    ``{name: str, email: str | None}``, and ``{name: str, note?: str}`` for a field a value may leave out
    (``NotRequired``). So two rows of different fields never read alike. A row inside itself, at any depth, is
    ``{...}``: ``class Tree(TypedDict)`` with ``name: str`` and ``children: list[Tree]`` is
    ``{name: str, children: list[{...}]}``.

    Args:
        row: The ``TypedDict``.
        enclosing: The rows being named around this one, outermost first, each by its class.
    """
    inside = (*enclosing, get_origin(row) or row)

    def written(hint: Any) -> str:
        if (get_origin(hint) or hint) in inside:
            return "{...}"
        if is_alias(hint) or not any(
            (get_origin(part) or part) in inside for part in hint_parts(hint)
        ):
            return Type(hint).text
        if is_typed_dict(hint):
            return _row_name(hint, inside)
        if get_origin(hint) is Annotated:
            return written(get_args(hint)[0])
        if len(members := union_members(hint)) > 1:
            return " | ".join(written(member) for member in members)
        arguments = ", ".join("..." if arg is Ellipsis else written(arg) for arg in get_args(hint))
        return f"{Type(get_origin(hint)).id}[{arguments}]"

    fields = types_and_left_out(field_hints(row))
    return (
        "{"
        + ", ".join(
            f"{name}{'?' if left_out else ''}: {written(hint)}"
            for name, (hint, left_out) in fields.items()
        )
        + "}"
    )


def _host_name(cls: type) -> tuple[str, str]:
    """Returns the id and title of a host's class (``declaration_of``).

    For a generic pydantic model ``Box``, pydantic makes a class ``Box[int]``. Its id is ``Box[int]``, and its
    title is ``Box``'s.

    Raises:
        NodeDeclarationError: The class is no type as it is, for a reason ``declaration_of`` lists.
    """
    generic = vars(cls).get("__pydantic_generic_metadata__")
    if generic is not None and generic["origin"] is not None:
        declared = declaration_of(generic["origin"])
        return (
            f"{declared.id}[{', '.join(Type(arg).text for arg in generic['args'])}]",
            declared.title,
        )
    declared = declaration_of(cls)
    return declared.id, declared.title


def _kind_of(hint: Any) -> type[Type]:
    """Returns the class to make the ``Type`` of ``hint`` from.

    That is the subclass registered for ``Series`` or ``Table`` when the hint is one of them, with or without
    ``| None``. For any other hint it is ``Type``.
    """
    if type(hint) is type and hint not in READ_AS and hint not in _KINDS:
        return Type
    options = [
        option
        for option in union_members(split_hint(substituted(hint, {}))[0])
        if option is not type(None)
    ]
    if len(options) != 1:
        return Type
    origin = get_origin(options[0]) or options[0]
    return _KINDS.get(origin, Type) if isinstance(origin, type) else Type


#: The type of a value no declared type covers: it reads a value as its JSON reads back, and explains a fault no
#: declared type explains, such as an answer of several questions that isn't a mapping, or a run's limit.
UNTYPED = Type(Any)
