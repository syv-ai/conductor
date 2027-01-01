"""``Param``: what a node author adds to a type hint, inside ``Annotated``.

A plain hint like ``int`` says what kind of value a port takes. ``Param`` says the rest: the title and
description a person sees, the widget they edit it with, limits like ``ge=0``, choices to pick from, and suggestions
that limit nothing::

    times: Annotated[int, Param(title="Times", ge=0)] = 1

``split_hint`` takes a hint apart into its plain type and its ``Param``. The full rules are in the reference:
``python -m conductor.about types``.
"""

from __future__ import annotations

import dataclasses
import datetime
import functools
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from decimal import Decimal
from re import Pattern
from typing import Annotated, Any, Literal, cast, get_args, get_origin, get_type_hints

from annotated_types import (
    BaseMetadata,
    Ge,
    GroupedMetadata,
    Gt,
    Le,
    Lt,
    MaxLen,
    MinLen,
    MultipleOf,
)
from pydantic import (
    ConfigDict,
    Discriminator,
    Field,
    GetCoreSchemaHandler,
    GetJsonSchemaHandler,
    JsonValue,
    StringConstraints,
    ValidationError,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    create_model,
)
from pydantic.fields import FieldInfo
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import (
    CoreSchema,
    PydanticSerializationError,
    core_schema,
)

from conductor._internal.base import (
    WRITE_BY_NAME,
    annotated,
    canonical_json,
    checks_named_by,
    checks_only_a_limit,
    field_checks,
    limit_pydantic_compares,
    plain_json,
    union_of,
    value_parts,
    with_keys,
)
from conductor._internal.problem import (
    NodeDeclarationError,
    arguments_reason,
    conductor_error,
    declaration_problems,
    shape_error,
)
from conductor._internal.widget import Widget

from .choice import check_one_of, declared_choices, pick_texts
from .hint import (
    BARE_ALIAS,
    READ_AS,
    aliased,
    is_alias,
    literal_classes,
    union_members,
    union_of_types,
)
from .host_type import NotBlank

#: The limits ``Param`` takes: by the keyword that writes each, the class pydantic is handed it as, whose attribute
#: of that name is its value. ``Param(ge=0)`` is handed over as ``Ge(ge=0)``, and ``Param(pattern="x")`` as
#: pydantic's own ``StringConstraints(pattern="x")``, since annotated-types has no pattern.
LIMITS: dict[str, type[BaseMetadata | StringConstraints]] = {
    "ge": Ge,
    "gt": Gt,
    "le": Le,
    "lt": Lt,
    "multiple_of": MultipleOf,
    "min_length": MinLen,
    "max_length": MaxLen,
    "pattern": StringConstraints,
}

#: The keyword of each class in ``LIMITS``.
_KEYWORDS = {kind: keyword for keyword, kind in LIMITS.items()}

#: The key of a core schema's metadata that says its values are sized, so they take ``min_length`` and
#: ``max_length``, which count them with ``len()``: a table's schema sets it, and a table's length is its rows.
SIZED = "conductor_sized"

#: The key of a core schema's metadata where a ``Param`` keeps its choices: the ``Type`` they are values of (the
#: type the ``Param`` is on, with its limits) and the choices as that type read them, into their JSON form.
#: ``Type.choices`` returns them, ``Type.check_declared`` reads them back at every depth of a type's schema, by every
#: check on the same hint, and the JSON schema's ``enum`` is written from them.
CHOICES = "conductor_choices"

#: The key where a ``Param`` keeps its suggestions, as ``CHOICES`` keeps its choices. ``Type.check_declared`` reads them
#: back too, and they are the JSON schema's ``examples``.
SUGGESTIONS = "conductor_suggestions"


def _limit(kinds: str) -> WrapValidator:
    """Checks a limit whose type is a union of several kinds, with one fault for a value of none of them.

    Pydantic gives one fault per kind it tried, each at a ``loc`` that names the kind. A developer needs one: which
    kinds the limit takes.

    Args:
        kinds: The kinds the limit takes, as the fault's message says them, such as ``"a number or a duration"``.
    """

    def one_fault(value: Any, read: ValidatorFunctionWrapHandler) -> Any:
        try:
            return read(value)
        except ValidationError:
            raise conductor_error("not_a_limit", f"the limit is {kinds}") from None

    return WrapValidator(one_fault)


#: What a bound like ``ge`` may be: a number, a date and time, a date, a time or a duration.
_Bound = Annotated[
    float | Decimal | datetime.datetime | datetime.date | datetime.time | datetime.timedelta,
    _limit("a number, a date, a time or a duration"),
]


@dataclass(frozen=True, kw_only=True, eq=False)
class Param:
    """A port's title, description, widget, limits and choices, written inside ``Annotated``.

    For example::

        times: Annotated[int, Param(title="Times", ge=0)] = 1

    The limits and choices apply wherever pydantic checks the type, whether on a node's port or in a host's own
    model. Pydantic's ``Field(title="Times", ge=0)`` in the hint of an input or output is read as the same ``Param``,
    and so is an annotated-types limit, like ``Ge(0)``, ``Interval(ge=0, le=8)`` or ``Len(1, 3)``. ``widget``,
    ``constant_only``, ``choices`` and ``suggestions`` are ``Param``'s alone.

    Attributes:
        title: What a person sees for the port. ``None`` if not given, and nothing is guessed from the name.
        description: A longer text about the port, shown as help.
        widget: The ``conductor.widgets`` control a person edits the port with, or answers it with on an output.
            A host's own control is a subclass of ``Widget``. Conductor passes it on to the host and never uses it.
        constant_only: Whether an input takes only a constant, from the graph record or its default, and never an
            edge or a graph input. ``None`` means no. An editor offers no edge for it.
        choices: The values the port takes, a list or a tuple, each a plain value or a ``Choice`` with a title.
            They are kept as given, and ``Type.choices`` checks them, so text or a set is refused there. They go on a plain type, like ``str``: a ``Literal``'s values
            are its choices already, so ``Param(choices=)`` on one is refused (``choices_on_a_literal``). A
            ``Dropdown`` shows them.
        suggestions: Values to propose, written as ``choices`` are, beside any other value the type takes:
            ``Annotated[str, Param(suggestions=["pg", "lite"])]`` takes ``"duckdb"`` too. Each is a value the type
            takes, or it is refused (``suggestions_invalid``), so beside ``choices`` each is one of them.
        ge: The smallest value allowed. ``gt``, ``le`` and ``lt`` are the other bounds. Each works on a number, a
            date, a time or a duration. ``multiple_of`` is a step, on a number or a duration.
        min_length: The fewest characters, items or keys allowed, and ``max_length`` the most. Each works on text,
            bytes or a collection, and on a table counts its rows.
        pattern: A regular expression the text must match, as text or compiled with ``re.compile``.
    """

    title: NotBlank | None = None
    description: NotBlank | None = None
    widget: Widget | None = None
    constant_only: bool | None = None
    choices: Sequence[object] | None = None
    suggestions: Sequence[object] | None = None
    ge: _Bound | None = None
    gt: _Bound | None = None
    le: _Bound | None = None
    lt: _Bound | None = None
    multiple_of: Annotated[float | datetime.timedelta, _limit("a number or a duration")] | None = (
        None
    )
    min_length: int | None = None
    max_length: int | None = None
    pattern: Annotated[str | Pattern[str], _limit("text or a compiled re.Pattern")] | None = None

    def __post_init__(self) -> None:
        """Checks every field but the choices and the suggestions by its annotation, strictly, and stores a list of
        either as a tuple, in the order given.

        They are kept as given, to be read by the type the ``Param`` is on: text or a set isn't a list of choices
        (``choices_invalid``).

        Raises:
            NodeDeclarationError: ``invalid_declaration_argument``, with every fault in ``ctx.errors``: pydantic's
                type, such as ``model_type`` for a ``widget`` that isn't a ``Widget``, and ``blank_text`` for a
                title or description that is empty or only whitespace, as a node's is.
        """
        try:
            _FIELDS.model_validate({name: getattr(self, name) for name in _FIELDS.model_fields})
        except ValidationError as error:
            faults = [shape_error(fault, fault["loc"]) for fault in error.errors()]
            raise NodeDeclarationError(
                declaration_problems.invalid_declaration_argument(
                    declared_with="Param", reason=arguments_reason(faults), errors=faults
                )
            ) from None
        for name in _READ_BY_THE_TYPE:
            if isinstance(given := getattr(self, name), list):
                object.__setattr__(self, name, tuple(given))

    def __repr__(self) -> str:
        """Shows the ``Param`` as it is written, with only the fields it sets, like ``Param(ge=0)``."""
        given = ((field.name, getattr(self, field.name)) for field in dataclasses.fields(self))
        return (
            f"Param({', '.join(f'{name}={value!r}' for name, value in given if value is not None)})"
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Param) and self._compared == other._compared

    def __hash__(self) -> int:
        return hash(self._compared)

    @functools.cached_property
    def _compared(self) -> tuple[Any, ...]:
        """The values two ``Param``s are compared by.

        The choices, and the suggestions, are compared by their JSON text (``canonical_json``) and by the class of every part of them
        (``value_parts``): the container, each choice and each value inside one. The class counts, so two ``Param``s
        that differ only in a ``Choice`` subclass aren't taken for one, and a host is shown the right class. It counts
        for a set too, whose JSON text is a list's: ``typing`` keeps one ``Annotated[...]`` for arguments that
        compare equal, so a set equal to a tuple would take the tuple's place, or the tuple the set's, and the set's
        refusal would be missed or given to the tuple.
        """

        def compared(name: str) -> Any:
            given = getattr(self, name)
            if name not in _READ_BY_THE_TYPE or given is None:
                return given
            try:
                return (
                    canonical_json(plain_json(given)),
                    tuple(type(part) for part in value_parts(given)),
                )
            # no JSON form: compare as given; they are refused later, by the type
            except PydanticSerializationError:
                return given

        return tuple(compared(field.name) for field in dataclasses.fields(self))

    @functools.cached_property
    def limits(self) -> tuple[BaseMetadata | StringConstraints, ...]:
        """The limits that are set, as the objects pydantic is handed: ``(Ge(ge=0), MaxLen(max_length=8))``.

        Each is an annotated-types limit, and a pattern pydantic's ``StringConstraints``.
        """
        return tuple(
            kind(**{keyword: value})
            for keyword, kind in LIMITS.items()
            if (value := getattr(self, keyword)) is not None
        )

    def __get_pydantic_core_schema__(
        self, source: Any, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        """Returns the schema of ``source``, with these limits and choices checked, and the suggestions kept.

        Args:
            source: The type the ``Param`` is on.
            handler: Pydantic's handler, which builds the schema of a type.

        Returns:
            The schema pydantic checks a value with, on a node's port or in a host's own model.

        Raises:
            NodeDeclarationError: ``param_limit_not_supported`` if pydantic has no rule for a limit on ``source``, like
                ``ge`` on a ``str``. ``param_limit_value_invalid`` if a limit's value doesn't fit ``source``.
                ``choices_on_a_literal`` if ``source`` is a ``Literal``, and
                ``choices_on_a_literal_beside_another_type`` if it is a union of one with another type.
                ``choices_invalid`` if the choices aren't each a value of ``source``, given once, and
                ``suggestions_invalid`` for suggestions that aren't.
        """
        limited = handler(annotated(source, *self.limits))
        names = [_KEYWORDS[type(limit)] for limit in self.limits]
        if unknown := not_taken(limited, names):
            raise NodeDeclarationError(
                declaration_problems.param_limit_not_supported(
                    unknown_limits=unknown, type=as_written(source)
                )
            )
        held = limited if self.choices is None else self._held_to_choices(source, limited)
        return held if self.suggestions is None else self._with_suggestions(source, held)

    def _with_suggestions(self, source: Any, held: CoreSchema) -> CoreSchema:
        """Returns ``held``, the schema of ``source`` with the limits and choices, with the suggestions kept in it.

        Each is read as a value of that type, limits and choices included, as a choice is read.

        Raises:
            NodeDeclarationError: ``suggestions_invalid`` if one of them isn't, or they aren't given once each.
        """
        # Type is built on Param, so it is imported here
        from .type import Type

        choices = [] if self.choices is None else [Param(choices=self.choices)]
        value_type = Type(annotated(source, *self.limits, *choices))
        read = declared_choices(
            self.suggestions,
            value_type.argument_validator,
            value_type.to_json,
            where=as_written(source),
            at_least=0,
            refused=declaration_problems.suggestions_invalid,
        )
        # kept for Type.check_declared and __get_pydantic_json_schema__, as the choices are
        metadata = {**held.get("metadata", {}), SUGGESTIONS: (value_type, read)}
        return cast(CoreSchema, {**held, "metadata": metadata})

    def _held_to_choices(self, source: Any, limited: CoreSchema) -> CoreSchema:
        """Returns ``limited``, the schema of ``source`` with the limits, with each value held to the choices.

        Raises:
            NodeDeclarationError: What ``__get_pydantic_core_schema__`` raises for the choices.
        """
        # a Literal's values are its choices already, so choices on it would write each value twice
        members = union_members(source)
        literals = [option for option in members if get_origin(option) is Literal]
        if literals and len(literals) + (type(None) in members) == len(members):
            raise NodeDeclarationError(
                declaration_problems.choices_on_a_literal(
                    type=as_written(literal_classes(union_of(literals)))
                )
            )
        if literals:
            raise NodeDeclarationError(
                declaration_problems.choices_on_a_literal_beside_another_type()
            )

        # Type is built on Param, so it is imported here
        from .type import Type

        # the choices are read by the type's own argument check, limits included, as an answer is; the hint's other
        # checks are not in it, and Type.check_declared reads the choices by them, at any depth
        value_type = Type(annotated(source, *self.limits))

        def as_json(value: Any) -> JsonValue:
            """Returns ``value`` as plain JSON data.

            A float that is not finite stays a float, and ``canonical_json`` writes it as text.
            """
            written: JsonValue = value_type.serializer.to_python(
                value, mode="json", **WRITE_BY_NAME
            )
            return written

        read = declared_choices(
            self.choices, value_type.argument_validator, as_json, where=as_written(source)
        )

        def one_of_the_choices(value: Any) -> Any:
            check_one_of(read, pick_texts(as_json(value), several=False))
            return value

        checked = core_schema.no_info_after_validator_function(one_of_the_choices, limited)
        # kept for Type.choices, for Type.check_declared, which reads them back by every check on the hint, and for
        # __get_pydantic_json_schema__, which pydantic calls with this schema
        metadata = {**checked.get("metadata", {}), CHOICES: (value_type, read)}
        return cast(CoreSchema, {**checked, "metadata": metadata})

    def __get_pydantic_json_schema__(
        self, schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        """Returns the JSON schema of the limited type, with this ``title``, ``description``, choices and suggestions
        added.

        The choices are the schema's ``enum``: their ids, with ``None`` when the type the ``Param`` is on takes it,
        since ``None`` is taken beside them. A choice is finite (``declared_choices``), so JSON Schema reads each as
        the run does. This matters at any depth: on a list's item, on a field of a ``TypedDict`` or of a host's own
        model, and on a table's column, the JSON schema is where they show up. The suggestions are its ``examples``,
        which limit nothing.
        """
        written = handler(schema)
        metadata = schema.get("metadata", {})
        enum = None
        if (choices := metadata.get(CHOICES)) is not None:
            value_type, read = choices
            enum = [choice.id for choice in read]
            if value_type.optional and None not in enum:
                enum.append(None)
        _, suggestions = metadata.get(SUGGESTIONS, (None, ()))
        added = {
            **({} if enum is None else {"enum": enum}),
            **({"examples": [each.id for each in suggestions]} if suggestions else {}),
            **{
                key: getattr(self, key)
                for key in ("title", "description")
                if getattr(self, key) is not None
            },
        }
        return with_keys(written, added)


#: The fields of a ``Param`` that are values of the type it is on, so only that type can read them.
_READ_BY_THE_TYPE = ("choices", "suggestions")

#: Checks the other fields of a ``Param``, each by the annotation ``Param`` declares it with, strictly.
_FIELDS = create_model(
    "Param",
    __config__=ConfigDict(strict=True),
    **{  # hints of several kinds: pydantic's create_model takes any hint
        name: cast(Any, (hint, ...))
        for name, hint in get_type_hints(Param, include_extras=True).items()
        if name not in _READ_BY_THE_TYPE
    },
)

_NO_PARAM = Param()


def as_written(hint: Any) -> str:
    """Returns ``hint`` as its developer wrote it: ``str`` for a class, ``str | None`` for a union."""
    return hint.__name__ if isinstance(hint, type) else str(hint)


def split_hint(hint: Any, inside: tuple[Any, ...] = ()) -> tuple[Any, Param, tuple[Any, ...]]:
    """Takes a hint apart into its bare type, its ``Param`` and its other metadata.

    For example, ``Annotated[X, Param(title="X")] | None`` gives ``X | None`` and that ``Param``. Several
    ``Param``s are merged into one (``merged_param``). A class that means another hint (``READ_AS``) is read as
    that hint: a ``polars.DataFrame`` as ``Table``, pydantic's ``EmailStr`` as a ``str`` with its check, and
    ``typing.Tuple`` as ``tuple``.

    An annotated-types limit, like ``Ge(0)`` or ``Len(1, 3)``, is read as the ``Param`` limit of the same name, and
    pydantic's ``Field(ge=0)`` as the limits, title and description it has. So ``Annotated[int, Ge(0)]``,
    ``Annotated[int, Field(ge=0)]`` and ``Annotated[int, Param(ge=0)]`` are one type, and a limit that doesn't fit its
    type is refused the same way (``param_limit_not_supported``).

    A ``Param`` is lifted from a union's member onto the whole, since the port has one title and one set of
    choices, but for its limits, which stay on the member they are written on, as pydantic reads them:
    ``Annotated[int, Ge(0)] | str`` limits only the ``int``. Any other metadata stays on its member, where it checks only that member's values: in
    ``Annotated[str, AfterValidator(f)] | None`` the validator never sees ``None``, and in JsonValue's union each
    member keeps the ``Tag`` its ``Discriminator`` picks it by.

    A ``Param`` is lifted from what a ``type`` alias stands for too, but for its limits and choices, which stay in the
    type the alias names: ``type Age = Annotated[int, Param(title="Age", ge=0)]`` gives ``Age`` and its title.

    Args:
        hint: The hint.
        inside: The aliases ``hint`` is inside of, so one that is a member of itself ends.

    Returns:
        The hint with every ``Param`` taken off, all of them merged into one (an empty one if there are none), and
        the hint's own other ``Annotated`` metadata, which is left for pydantic.
    """
    # a plain class has nothing to take off, and most hints are a plain class
    if type(hint) is type and hint not in READ_AS:
        return hint, _NO_PARAM, ()
    # a class that means another hint is taken apart as that hint: EmailStr as Annotated[str, EmailStr], and
    # typing.Tuple as tuple
    if isinstance(hint, type | BARE_ALIAS) and hint in READ_AS:
        return split_hint(READ_AS[hint], inside)
    if is_alias(hint):
        if hint in inside:
            return hint, _NO_PARAM, ()
        return hint, _param_in(hint, inside), ()
    members = union_members(hint)
    if len(members) == 1:
        if get_origin(hint) is not Annotated:
            return hint, _NO_PARAM, ()
        inner, *given = get_args(hint)
        metadata = list(_as_params(given))
        bare, inner_param, inner_others = split_hint(inner, inside)
        params = [m for m in metadata if isinstance(m, Param)]
        own = [m for m in metadata if not isinstance(m, Param)]
        return bare, merged_param(inner_param, *params), (*inner_others, *own)
    options, params = [], list[Param]()
    for member in members:
        option, param, kept = split_hint(member, inside)
        # a limit belongs to the member it is written on: Annotated[int, Ge(0)] | str limits only the int
        params.append(dataclasses.replace(param, **dict.fromkeys(LIMITS)))
        on_member = (*kept, *param.limits)
        options.append(annotated(option, *on_member))
    return union_of_types(options), merged_param(*params), ()


@functools.cache
def _param_in(alias: Any, inside: tuple[Any, ...]) -> Param:
    """Returns the ``Param`` in what a ``type`` alias stands for, without its limits and choices (``split_hint``)."""
    _, param, _ = split_hint(aliased(alias), (*inside, alias))
    return dataclasses.replace(param, choices=None, **dict.fromkeys(LIMITS))


def _as_params(metadata: Iterable[Any]) -> Iterator[Any]:
    """Yields ``metadata`` with each part of it that a ``Param`` can say as a ``Param``, in its place.

    An annotated-types limit, like ``Ge(0)``, is a ``Param`` of that one limit, and a group of them, like
    ``Len(1, 3)`` or ``Interval(ge=0, lt=5)``, is taken apart into its limits first. A ``StringConstraints``, which
    ``constr(...)`` writes, gives a ``Param`` of its lengths and pattern, and a ``StringConstraints`` of the rest,
    such as ``to_lower``, which is pydantic's. So ``constr(min_length=1)`` is ``Param(min_length=1)``, and of two
    lengths the last one written wins wherever each is written.

    Pydantic's ``Field(...)`` is read as what it holds: a ``Param`` of its title and description, then each of its
    checks as if it were written here itself, a discriminator among them. One with more in it, such as an alias
    (``model_only_arguments``), is yielded after them, for ``Type.check_declared`` to refuse. Any other metadata is
    yielded as it is.
    """
    for one in metadata:
        if isinstance(one, FieldInfo):
            try:
                read = [
                    Param(title=one.title, description=one.description),
                    *_as_params(field_checks(one)),
                ]
            except (
                NodeDeclarationError
            ) as error:  # an argument a Param can't take, which a Field was given
                (refused,) = error.problems
                given_to_field: dict[str, Any] = {**refused.ctx, "declared_with": "Field"}
                raise NodeDeclarationError(
                    declaration_problems.invalid_declaration_argument(**given_to_field)
                ) from None
            yield from read
            if one.discriminator is not None:
                told_by = one.discriminator
                yield Discriminator(told_by) if isinstance(told_by, str) else told_by
            if model_only_arguments(one):
                yield one
        elif isinstance(one, StringConstraints):
            given = checks_named_by(one)
            limits = {
                name: given.pop(name)
                for name in ("min_length", "max_length", "pattern")
                if name in given
            }
            yield from ([Param(**limits)] if limits else [])
            yield from ([StringConstraints(**given)] if given else [])
        elif (keyword := _KEYWORDS.get(type(one))) is not None:
            yield Param(**{keyword: getattr(one, keyword)})
        elif isinstance(one, GroupedMetadata):
            yield from _as_params(one)
        else:
            yield one


#: What a ``Field`` keeps beside its checks that isn't about a field of a model alone: what a ``Param`` can say, the
#: discriminator, and the priority pydantic itself gives any alias, which is named.
_NOT_MODEL_ONLY = frozenset({"title", "description", "discriminator", "alias_priority"})


def model_only_arguments(field: FieldInfo) -> list[str]:
    """Returns the arguments given to a ``Field(...)`` that mean something only on a field of a model.

    ``Field(alias="n", exclude=True, ge=0)`` gives ``["alias", "exclude"]``.
    """
    # an alias sets the other kinds of alias too, so they are compared with those of a Field with that alias alone
    unset = Field(alias=field.alias).asdict()["attributes"]
    given = [
        name
        for name, value in field.asdict()["attributes"].items()
        if value is not unset[name] and name not in _NOT_MODEL_ONLY
    ]
    return given if field.alias is None else ["alias", *given]


def not_taken(limited: CoreSchema, names: Iterable[str]) -> list[str]:
    """Returns the limits, of ``names``, that the type pydantic built in ``limited`` doesn't take.

    The schema pydantic built says which limits it took. Where it has a rule for a limit on a kind of value, it sets
    the limit on that value's schema as a key: ``{"type": "int", "ge": 0}``. Where it has none, it wraps the schema
    in a function that compares each value with the limit. That comparison is taken over a host's own function,
    since only the host knows whether its values compare, and over a schema that says its values are sized, as a
    table's does, for a length. Over one of pydantic's own kinds, such as ``str`` or ``bool``, it would fail on every
    value or take ``True`` as a number, so the limit is not taken. A union keeps its ``union_mode`` as
    ``mode``. A limit that is nowhere in the schema, as when a ``PlainValidator`` replaced the schema it was put on, is
    not taken either.

    Args:
        limited: The schema pydantic built for a type with these limits.
        names: The limits, by the keyword of each on ``Param`` or ``Field``.

    Returns:
        The limits not taken, sorted.
    """
    limits, taken, layer = set(names), set[str](), limited
    while True:
        taken |= limits & layer.keys()
        if "mode" in layer and layer["type"] == "union":
            taken.add("union_mode")
        compared = limit_pydantic_compares(layer)
        if compared is None and checks_only_a_limit(layer):
            compared = "allow_inf_nan"  # the one check of a limit that isn't given it by name
        if compared is not None:
            inner = layer["schema"]  # type: ignore[typeddict-item]  # a function after keeps the one it wraps here
            while limit_pydantic_compares(inner) is not None:
                inner = inner["schema"]
            metadata = inner.get("metadata", {})
            sized = compared in ("min_length", "max_length") and metadata.get(SIZED)
            if inner["type"].startswith("function") or sized:
                taken.add(compared)
        if "schema" not in layer:
            return sorted(limits - taken)
        layer = layer["schema"]  # type: ignore[typeddict-item]  # a wrapping schema keeps the inner one here


def merged_param(*params: Param) -> Param:
    """Merges several ``Param``s on one hint into one.

    For each argument, the last ``Param`` that sets it wins, and ``None`` counts as not set. So
    ``Annotated[Annotated[int, Param(constant_only=True)], Param(title="Times")]`` gives
    ``Param(title="Times", constant_only=True)``. A later ``Param(constant_only=False)`` turns it off again, but a
    later ``title=None`` leaves the title alone.
    """
    arguments = {
        f.name: value
        for param in params
        for f in dataclasses.fields(param)
        if (value := getattr(param, f.name)) is not None
    }
    return Param(**arguments) if arguments else _NO_PARAM
