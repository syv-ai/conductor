"""Choices: a fixed list of values a person picks from.

A type can say which values it takes, with ``Param(choices=...)`` or a ``Literal``. A node that raises ``Ask``
can offer choices too. Each one is a ``Choice``, an id with a title, and a description if it needs one::

    Annotated[str, Param(choices=[Choice("ida", "Ida B."), Choice("bo", "Bo K.", "Away until Monday")])]

``Param(suggestions=...)`` and an ``Ask``'s ``suggestions`` are lists of ``Choice`` too, read by the same rules. They
limit nothing: a person may give any other value the type takes.

Two steps use choices. First, the choices are checked against the type and converted to JSON (``choices_schema``,
which ``read_choices`` checks by). A list of choices offers at least one and none twice (``choice_list``), and a
question a saved run keeps declares its choices as ``Choices``, held to that rule too.
Later, each value is checked against the choices. That second step compares JSON texts: ``choice_texts`` gives
the text of each choice, ``pick_texts`` the text of each value picked, and the check
``one_of`` gives refuses a pick that isn't one of the choices. A message names the choices with ``choices_in_message``.

A registry may give choices titles and descriptions of its own (``registry.with_titles``), a ``ChoiceTitles`` for each,
keyed by ``choice_key``. ``retitled_choices`` puts them on, for what a host is shown only: the type keeps the choices it
declares, and an ``Ask``'s own words for a choice win over the registry's.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence, Set
from enum import Enum
from typing import Annotated, Any, TypedDict, cast

from pydantic import ConfigDict, GetPydanticSchema, JsonValue, ValidationError, with_config
from pydantic_core import (
    CoreSchema,
    PydanticKnownError,
    PydanticSerializationError,
    SchemaValidator,
    core_schema,
)

from conductor._internal.base import (
    WRITE_BY_NAME,
    ConductorModel,
    canonical_json,
    holds_a_set,
    plain_json,
    validated_field_by_field,
)
from conductor._internal.problem import (
    ConstantMessage,
    NodeDeclarationError,
    Problem,
    conductor_error,
    declaration_problems,
    no_json_form,
    set_has_no_order,
    value_free_errors,
)

from .host_type import NotBlank


class Choice(ConductorModel):
    """One option a person can pick, with an id and a title: ``Choice("ida", "Ida B.")``.

    A description says more about it: ``Choice("pg", "Postgres", "One server, SQL")``.

    A host can add more fields to say more about an option, such as an icon. Pass them as keywords, or declare
    them on a subclass. A choice is kept as its JSON form, as a saved run keeps it: once a type or an ``Ask`` has
    read it, it is a plain ``Choice`` with each other field a keyword, its value written as JSON, so a ``date`` is
    its ISO text. So a question, a description and a run read back show the same choice. A keyword the class doesn't
    declare is kept, not refused, so a misspelt one is kept too.

    Attributes:
        id: The value an answer has when this choice is picked.
        title: What a person sees for it.
        description: A longer text about it, for an editor to show under the title. ``None`` when there is none.
    """

    model_config = ConfigDict(extra="allow")

    id: object
    title: str
    description: str | None = None

    # Pydantic checks a choice from data, such as a saved run's, field by field, and doesn't call __init__ for it.
    # Called with the fields as keywords, __init__ would raise a TypeError for a missing title, where pydantic says
    # "missing" at the field.
    @validated_field_by_field
    def __init__(
        self,
        id: object,  # noqa: A002  "id" is what a host calls it
        title: str,
        description: str | None = None,
        **more: object,
    ) -> None:
        """Makes a choice from its id, title and description, given in that order.

        Args:
            id: The value an answer has when this choice is picked.
            title: What a person sees for it.
            description: A longer text about it.
            **more: Any other fields a host gives it.
        """
        fields: dict[str, object] = {
            "id": id,
            "title": title,
            "description": description,
            **more,
        }  # passed as keywords, since the base class's own signature names no fields
        super().__init__(**fields)


@with_config(ConfigDict(strict=True, extra="forbid"))
class ChoiceTitles(TypedDict, total=False):
    """A host's own title and description for one choice of an input or output.

    ``registry.with_titles`` gives them to a choice by its id, as in another language. What they leave out keeps the
    node's words::

        {"title": "Store bogstaver", "description": "Hele teksten med store bogstaver."}

    Attributes:
        title: The choice's title.
        description: The choice's longer text.
    """

    title: NotBlank
    description: NotBlank


def choices_schema(
    read: Callable[[Any], Any],
    write: Callable[[Any], JsonValue],
    known: Iterable[Choice] = (),
    *,
    at_least: int = 1,
) -> CoreSchema:
    """Builds the pydantic schema that checks a list of choices of one type, and gives them back with each id in its
    JSON form.

    The choices are a list or a tuple, with at least one choice, but for suggestions, which may be none. Each id is checked by ``read``, strictly, the way its
    JSON text would be. Then ``write`` turns it back into JSON. A bare value that is the id of a ``known`` choice
    becomes that choice, title and all. Any other bare value becomes a ``Choice`` titled by its text, and an enum
    member by its id's text (``"red"`` for ``Color.RED``, ``"1"`` for a member whose value is 1). A ``Choice`` keeps
    all its fields, written as JSON, on a plain ``Choice``, so a subclass's own fields are its keywords, as a saved
    run reads them back.

    For a ``float``, the schema reads ``[1, Choice(2, "Two")]`` as ``(Choice(1.0, "1"), Choice(2.0, "Two"))``.

    Two ids are the same choice when their JSON texts match (``choice_texts``). So ``{"a": 1, "b": 2}`` and
    ``{"b": 2, "a": 1}`` are one choice given twice, which is refused.

    The caller's ``read`` checks one id. A ``Param``'s choices are read by ``declared_choices`` and an ``Ask``'s by
    the output's type (``read_as_output``). Both read an id as an answer is read, by one reader
    (``read_entering_value``), so a choice a person couldn't give, such as ``inf``, is refused either way.

    Args:
        read: Checks one id by the type the choices are values of, raising pydantic's ``ValidationError`` for one
            the type refuses.
        write: Converts a value ``read`` gave back to JSON.
        known: Choices already read, which a bare value given by its id stands for. An ``Ask`` passes its
            output's own choices, so a bare ``"ida"`` is the ``Choice("ida", "Ida B.")`` the output's type gives.
        at_least: How many there are at least: 1 for choices, since nothing is one of none, and 0 for suggestions.

    Returns:
        A schema whose errors are pydantic's. An error of one choice has the choice's index first in its ``loc``,
        then the steps of ``read``'s own error: the type's refusal, or ``no_json_form`` if the id can't be written as
        JSON. A ``Choice`` with a set in any of its fields is ``set_has_no_order`` at its index. An error of the whole list has the ``loc`` ``()``: ``set_has_no_order`` for a set, ``list_type`` for
        anything else that isn't a list or a tuple, text included, ``too_short`` for no choices, and
        ``choice_twice`` for an id given twice.
    """
    known_by_text = {canonical_json(choice.id): choice for choice in known}

    def a_list(given: Any) -> Any:
        if isinstance(given, Set):
            raise set_has_no_order()
        if isinstance(given, str | bytes) or not isinstance(given, Sequence):
            raise PydanticKnownError("list_type")
        return given

    def one(choice: Any) -> Choice:
        try:
            if isinstance(choice, Choice):
                # JSON writes a set as a list in no fixed order, so the choice would differ between processes
                if holds_a_set(choice):
                    raise set_has_no_order()
                # a model's fields are a JSON object
                fields = cast(
                    "dict[str, Any]",
                    plain_json(choice.model_dump(exclude={"id"}, **WRITE_BY_NAME)),
                )
                return Choice(write(read(choice.id)), **fields)
            written = write(read(choice))
        except PydanticSerializationError:
            raise no_json_form() from None
        return known_by_text.get(
            canonical_json(written),
            Choice(written, str(written) if isinstance(choice, Enum) else str(choice)),
        )

    return core_schema.no_info_before_validator_function(
        a_list, choice_list(core_schema.no_info_plain_validator_function(one), at_least=at_least)
    )


def choice_list(choice: CoreSchema, *, at_least: int) -> CoreSchema:
    """Builds the schema of a list of choices, each read by ``choice``: the one rule that a list offers at least
    ``at_least`` of them and none twice.

    It gives the choices back as a tuple, and writes them as a list. Two choices are the same when their ids' JSON
    texts match (``choice_texts``).

    Returns:
        A schema whose error of the whole list is pydantic's ``too_short`` for no choices, or ``choice_twice`` for an
        id given twice, at the list's own place.
    """

    def each_once(chosen: list[Choice]) -> tuple[Choice, ...]:
        if len(choice_texts(chosen)) != len(chosen):
            raise conductor_error("choice_twice", ConstantMessage.CHOICE_TWICE)
        return tuple(chosen)

    return core_schema.no_info_after_validator_function(
        each_once,
        core_schema.list_schema(choice, min_length=at_least),
        # what the list schema writes, given the tuple each_once returns
        serialization=core_schema.plain_serializer_function_ser_schema(
            list, return_schema=core_schema.list_schema(choice)
        ),
    )


#: The choices a question offers for one output, as a run keeps them: at least one, none twice (``choice_list``).
#: ``Unanswered`` declares its choices with it, so a question a saved run reads back is held to the rule an ``Ask``'s
#: choices are. A question the run makes in memory is a plain dataclass, and isn't checked again.
Choices = Annotated[
    tuple[Choice, ...],
    GetPydanticSchema(
        lambda _source, handler: choice_list(handler.generate_schema(Choice), at_least=1)
    ),
]

#: The values a question suggests for one output, as a run keeps them: as ``Choices``, but there may be none.
Suggestions = Annotated[
    tuple[Choice, ...],
    GetPydanticSchema(
        lambda _source, handler: choice_list(handler.generate_schema(Choice), at_least=0)
    ),
]


def read_choices(
    given: Any,
    read: Callable[[Any], Any],
    write: Callable[[Any], JsonValue],
    known: Iterable[Choice] = (),
    *,
    at_least: int = 1,
) -> tuple[Choice, ...]:
    """Checks the choices of a type by ``choices_schema``, and returns them with each id in its JSON form.

    Args:
        given: The choices as a developer or a node gave them, each a value or a ``Choice``.
        read: As ``choices_schema`` takes it.
        write: As ``choices_schema`` takes it.
        known: As ``choices_schema`` takes it.
        at_least: As ``choices_schema`` takes it.

    Raises:
        ValidationError: ``choices_schema``'s errors.
    """
    chosen: tuple[Choice, ...] = SchemaValidator(
        choices_schema(read, write, known, at_least=at_least)
    ).validate_python(given)
    return chosen


def declared_choices(
    given: Any,
    reader: SchemaValidator,
    write: Callable[[Any], JsonValue],
    *,
    where: str,
    known: Iterable[Choice] = (),
    changed: Callable[[Choice], bool] = lambda _choice: False,
    at_least: int = 1,
    refused: Callable[..., Problem] = declaration_problems.choices_invalid,
) -> tuple[Choice, ...]:
    """Reads the choices a type declares, as ``read_choices`` does, and refuses them as a fault in the declaration.

    ``Param`` reads its choices with it, ``Type.choices`` a ``Literal``'s values or an enum's members, and
    ``Type.check_declared`` a ``Param``'s choices again by every check on the hint, so a type whose choices can't be
    read is refused by ``@node``, and nothing that reads them later meets a bare pydantic error.

    Args:
        given: The choices, as ``Param``, the ``Literal`` or the enum gives them. ``Param``'s are as a developer
            wrote them, so text or a set is refused here.
        reader: The validator of the type the choices are values of.
        write: Converts a value ``reader`` gave back to JSON.
        where: Where the choices are, which the problem names: a field of a class, as ``Order.size``, or a type.
        known: As ``choices_schema`` takes it.
        changed: Whether a check on the hint reads a choice as another value. ``Param`` reads its choices by no such
            check, so there none does.
        at_least: As ``choices_schema`` takes it.
        refused: The problem for choices that can't be read, ``suggestions_invalid`` for a ``Param``'s suggestions.

    A choice is read from its JSON form, as an answer is (``read_entering_value``). So ``inf`` and ``nan`` are
    refused, a dict's key included: no one could pick them. A choice with a set in it is refused too
    (``set_has_no_order``), since its JSON form would be a list. A host's object is written by its own class's
    schema, as its default is.

    Raises:
        NodeDeclarationError: ``refused``, with the fault of each choice that doesn't read in
            ``ctx.errors``, or the fault of the whole list once every choice reads. When the first choice refused is
            one a check on the hint changes, it is ``choices_invalid_changed_by_a_check``.
    """
    try:
        return read_choices(given, _entering(reader), write, known, at_least=at_least)
    except ValidationError as error:
        # an error of one choice has its index first in its loc; one of the whole list has none
        errors = [
            {**free, "loc": list(raw["loc"][:1])}
            for raw, free in zip(error.errors(), value_free_errors(error.errors()), strict=True)
        ]
    # a check on the hint that changes a value moves a choice off itself, so the fix is the check, not the choice
    kind = (
        declaration_problems.choices_invalid_changed_by_a_check
        if errors[0]["type"] == "not_a_choice" and changed(given[errors[0]["loc"][0]])
        else refused
    )
    raise NodeDeclarationError(kind(type=where, reason=errors[0]["msg"], errors=errors)) from None


def fitting_suggestions(
    given: Any,
    reader: SchemaValidator,
    write: Callable[[Any], JsonValue],
    *,
    known: Iterable[Choice] = (),
) -> tuple[Choice, ...]:
    """Reads a ``Param``'s suggestions, without those ``reader`` refuses, for what a person is shown.

    ``declared_choices`` has checked them by the type as it was declared, where they all fit. A graph may have given a
    type variable a type since, which refuses some, or reads two of them as one.

    Args:
        given: As ``declared_choices`` takes it.
        reader: As ``declared_choices`` takes it.
        write: As ``declared_choices`` takes it.
        known: As ``choices_schema`` takes it.
    """
    known = tuple(known)
    fitting: dict[str, Choice] = {}
    for one in given:
        try:
            (read,) = read_choices([one], _entering(reader), write, known)
        except ValidationError:
            continue
        fitting.setdefault(canonical_json(read.id), read)
    return tuple(fitting.values())


def _entering(reader: SchemaValidator) -> Callable[[Any], Any]:
    """Returns how a choice is read by ``reader``: from its JSON form, as an answer is."""
    # Type is built on choices, so the reader is imported here
    from .read import read_entering_value

    return lambda value: read_entering_value(reader, value, title="choice")


def choice_texts(choices: Iterable[Choice]) -> frozenset[str]:
    """Returns the ids of ``choices`` as the JSON texts a pick is compared with (``canonical_json``).

    Two ids are one choice when their texts match. On a ``float``, ``1`` and ``1.0`` are both checked as ``1.0``.
    And ``{"a": 1, "b": 2}`` and ``{"b": 2, "a": 1}`` have the same text, since the keys are sorted.
    """
    return frozenset(canonical_json(choice.id) for choice in choices)


def choice_key(choice_id: object) -> str:
    """Returns the key a registry's titles name a choice by: a text id as it is, and any other id as its JSON text.

    That is how a JSON object writes a key, so a host's titles can be kept in a JSON file. The choice ``"upper"`` is
    keyed ``"upper"``, ``1`` is ``"1"`` and ``True`` is ``"true"``.
    """
    return choice_id if isinstance(choice_id, str) else canonical_json(choice_id)


def titles_by_key(choices: Iterable[Choice]) -> dict[str, ChoiceTitles]:
    """Returns the title and the description of each of ``choices``, by its key (``choice_key``).

    A choice with no description has only its title.
    """
    titles: dict[str, ChoiceTitles] = {}
    for choice in choices:
        titles[choice_key(choice.id)] = own = ChoiceTitles(title=choice.title)
        if choice.description is not None:
            own["description"] = choice.description
    return titles


def retitled_choices(
    choices: Iterable[Choice], titles: Mapping[str, ChoiceTitles], own: Iterable[Choice]
) -> tuple[Choice, ...]:
    """Returns ``choices``, each with the title and the description ``titles`` gives its key (``choice_key``), where
    the choice has the words its type gives it.

    ``own`` is the type's own choices. A choice an ``Ask`` gives other words keeps them as they are, and gets none
    from ``titles``, since the ``Ask`` is the more specific of the two.
    """
    own_titles = titles_by_key(own)
    return tuple(
        choice.model_copy(update=dict(titles[key]))
        if (key := choice_key(choice.id)) in titles
        and titles_by_key([choice])[key] == own_titles.get(key)
        else choice
        for choice in choices
    )


def pick_texts(written: Any, *, several: bool) -> list[str]:
    """Returns the values picked in ``written``, as JSON texts to compare with the choices (``canonical_json``).

    ``written`` is one value in its JSON form, or a list of them when ``several`` is set. ``None`` is not a pick: a
    type that allows ``None`` takes it besides its choices. For example,
    ``pick_texts(["a", None, {"b": 1}], several=True)`` is ``['"a"', '{"b":1}']``, and
    ``pick_texts(None, several=False)`` is ``[]``.
    """
    if written is None:
        return []
    return [
        canonical_json(item) for item in (written if several else [written]) if item is not None
    ]


def one_of(choices: Sequence[Choice]) -> Callable[[list[str]], None]:
    """Returns the check that every pick is one of ``choices``.

    It is called with the picks ``pick_texts`` gives. For example, an input ``Annotated[str | None,
    Param(choices=["a"])]`` takes ``"a"``, and ``None`` too, since ``None`` is not a pick.

    Raises (when called):
        PydanticCustomError: ``not_a_choice`` if a pick is not one of the choices. The message names the choices,
            as ``choices_in_message`` does, and quotes nothing of the value: ``the value is not "ida" or "bo"``.
    """
    texts = choice_texts(choices)

    def check(picks: list[str]) -> None:
        if not texts.issuperset(picks):
            raise conductor_error(
                "not_a_choice",
                "the value is not {expected}",
                {"expected": choices_in_message(choices)},
            )

    return check


def choices_in_message(choices: Sequence[Choice]) -> str:
    """Names ``choices`` in a message, by their ids as JSON text, joined with "or".

    ``"ida" or "bo"``. Past five choices the rest are counted, so the message stays one line:
    ``"a", "b", "c", "d", "e" or 295 more``.
    """
    named = [canonical_json(choice.id) for choice in choices]
    if len(named) > 5:
        return f"{', '.join(named[:5])} or {len(named) - 5} more"
    *others, last = named
    return f"{', '.join(others)} or {last}" if others else last
