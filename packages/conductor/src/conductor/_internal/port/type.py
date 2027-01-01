"""``Port``, one input or output of a node.

A port is a name, a type hint and maybe a default. ``Port`` works out everything else conductor needs from the
hint once, when the port is made: the type of its value, its ``Param`` and whether it is a ``Series``.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Annotated, Any, get_args, get_origin

from pydantic import MISSING, JsonValue, ValidationError
from pydantic.json_schema import JsonSchemaMode
from pydantic_core import PydanticSerializationError

from conductor._internal.base import REQUIRED, SKIPPED, annotated, union_of, with_arguments
from conductor._internal.problem import NodeDeclarationError, declaration_problems
from conductor._internal.types import (
    Choice,
    Param,
    Type,
    as_written,
    choice_texts,
    declared_choices,
    read_as_output,
    retitled_choices,
    split_hint,
    union_members,
)
from conductor._internal.widget import Widget

from .describe import PortDescription, PortTitles, merged_titles


@dataclass(frozen=True, eq=False)
class Port:
    """One input or output of a node.

    Here are an input with a limit and a default, and an output that may be ``None``::

        Port("times", Annotated[int, Param(ge=0)], 1, is_output=False)
        Port("result", str | None, is_output=True)

    A port never changes once it is made. To rename one, give it another default or fill in a type variable, you
    make a new ``Port``. That way nothing worked out from the hint can go out of date.

    Two ports are equal only when they are the same object. So a port can be a key in a weak dictionary, even
    when its default is a list and can't be hashed. A saved run uses this to keep the types it stores each port's
    values by.

    Attributes:
        name: The parameter's name, or the output's.
        hint: The type hint as written.
        default: The default, already checked by the port's type and converted to it. ``REQUIRED`` when there is
            none, and ``SKIPPED`` for an output on a branch that may not be taken. ``validator.py`` checks the
            defaults a node declares.
        is_output: Whether it is an output. An input and an output whose type takes ``None`` differ when they are
            left out, so every port says which it is.
        param: The hint's ``Param``, all of them merged into one. An empty ``Param`` when the hint has none.
        type: The type of one value. For a ``Series``, that is the type of one item.
        whole: The type of the port's whole value. For a ``Series``, that is the list. Values are checked and
            written as JSON by this type.
        display: The host's own data on the port, which conductor passes on and never reads. Only a graph's own
            input or output has any, from its graph record. Empty for a node's port.
        titles: A registry's own words for the port, which its description shows in place of the node's
            (``registry.with_titles``). They are only what a person reads, so they are kept apart from the hint and
            change nothing a value is checked or a call is reused by. Empty for a port no registry titled.
    """

    name: str
    hint: Any = field(repr=False)
    default: Any = REQUIRED
    is_output: bool = field(kw_only=True)
    display: Mapping[str, Any] = field(default=MappingProxyType({}), kw_only=True, repr=False)
    titles: PortTitles = field(default_factory=PortTitles, kw_only=True, repr=False)
    param: Param = field(init=False, compare=False, repr=False)
    type: Type = field(init=False, compare=False)
    whole: Type = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        """Works out the port's types from its hint.

        Which types a node may declare is checked where a node declares a port (``validator.py``), by the type's own
        rule (``Type.check_declared``). A port conductor makes for itself, such as one whose type variable a graph
        filled in, is not checked again. Compiling checks only the union such a variable may get
        (``Type.check_members_apart``).

        Raises:
            NodeDeclarationError: Naming the port. A ``Series`` of ``Series``, or a widget that is misplaced or has
                no JSON form.
        """
        keep = functools.partial(object.__setattr__, self)
        try:
            param, whole, one = _port_parts(self.hint)
            keep("param", param)
            keep("whole", whole)
            keep("type", one)
        except NodeDeclarationError as error:
            raise NodeDeclarationError(error.problems[0], self.name) from None

    @property
    def is_branch(self) -> bool:
        """Whether it is a branch: an output whose default is ``SKIPPED``.

        The rule branches follow is in the reference, under "Branches".
        """
        return self.default is SKIPPED

    @property
    def is_series(self) -> bool:
        """Whether it is declared ``Series[T]``.

        A ``Series`` output returns a list that the graph can loop over. A ``Series`` input collects every item of a
        loop into one list.
        """
        return self.type is not self.whole

    @property
    def needs_a_constant(self) -> bool:
        """Whether a graph record must give it a constant: an input that takes only a constant and has no default.

        Such an input never takes an edge or a graph input, so nothing else can give it a value.
        """
        return self.default is REQUIRED and self.param.constant_only is True

    @functools.cached_property
    def default_json(self) -> JsonValue | MISSING:
        """The default as JSON.

        ``mark: str = "!"`` gives ``"!"``, and ``note: str | None = None`` gives ``None``. A port with no default, or
        with the default ``SKIPPED``, gives ``MISSING``, since neither can be written as JSON.
        """
        return (
            MISSING
            if self.default is REQUIRED or self.default is SKIPPED
            else self.whole.to_json(self.default)
        )

    @functools.cached_property
    def keeps_none_items(self) -> bool:
        """Whether a ``Series`` input that collects a loop keeps the items that are ``None``.

        Say a loop runs over ``["a", "b", "c"]``, and the node in it returns ``None`` for ``"b"``. An input
        ``Series[str | None]`` collects ``["a", None, "c"]``. An input ``Series[str]`` drops the ``None`` and collects
        ``["a", "c"]``. A table never keeps one, since a row is never ``None``.
        """
        return self.is_series and self.type.optional

    def retitled(self, titles: PortTitles) -> Port:
        """Returns the port with ``titles`` over its own ``titles``.

        Each title ``titles`` gives wins, a choice's included, and the port keeps every other one. So a registry's
        titles go over those of the subregistry its node came from.
        """
        return dataclasses.replace(self, titles=merged_titles(self.titles, titles))

    @functools.cached_property
    def suggestions(self) -> tuple[Choice, ...] | None:
        """The values the port proposes (``Param(suggestions=)``), each id in its JSON form, or ``None`` for none.

        They are no part of the port's type, as its title is none: they limit no value. Each is a value of the type, as
        ``check_suggestions`` holds a node's port to. A type a graph gave a type variable may refuse some, and
        those are left out. A bare one that is one of the type's choices is that choice, title and all.
        """
        fitting = [
            each
            for each in self.param.suggestions or ()
            if self.takes(each.id if isinstance(each, Choice) else each, item=True)
        ]
        return self._read_suggestions(fitting) if fitting else None

    def check_suggestions(self) -> None:
        """Refuses a ``Param``'s suggestions that aren't each a value of the port's type, given once.

        Raises:
            NodeDeclarationError: ``suggestions_invalid``, with the fault of each by its index.
        """
        if self.param.suggestions is not None:
            self._read_suggestions(self.param.suggestions)

    def _read_suggestions(self, given: Sequence[object]) -> tuple[Choice, ...]:
        return declared_choices(
            given,
            self.type.argument_validator,
            self.type.to_json,
            where=as_written(self.type.bare),
            known=self.type.choices or (),
            at_least=0,
            refused=declaration_problems.suggestions_invalid,
        )

    @property
    def named_values(self) -> tuple[Choice, ...]:
        """Every value the port has words for: its suggestions, then the choices its type names.

        A value in both is there twice, and the choice's words, which come last, are the ones it goes by.
        """
        return (*(self.suggestions or ()), *(self.type.choices or ()))

    @functools.cached_property
    def description(self) -> PortDescription:
        """The port as JSON for an editor, with the choices its own type names.

        A palette shows a node's ports this way. An input's JSON schema says what someone may give, and an output's
        what conductor writes.
        """
        return self._described(None, "serialization" if self.is_output else "validation")

    def as_question(
        self,
        asked: tuple[Choice, ...] | None,
        suggested: tuple[Choice, ...] | None,
        *,
        as_asked: bool = False,
    ) -> PortDescription:
        """The output as the question a person answers, with its values limited to ``asked`` when an ``Ask`` limits them.

        It is the output's description, but that a person gives the value. So its JSON schema says what may be given, as
        an input's does.

        A question saved before a deploy keeps the choices it offered, and the port's type may refuse some of them
        now, as when ``-> str`` became ``-> Annotated[str, Param(max_length=3)]``. Only the choices the type takes
        now limit it, so the form a person answers offers only those, or the type's own choices when it takes none.
        The suggestions are held to the same: only those the type takes now, among the choices, are proposed.
        With ``as_asked``, for a record of what was asked, ``choices`` are all of ``asked`` and ``suggestions`` all of
        ``suggested``, the ones the type refuses now included.

        Args:
            asked: The choices an ``Ask`` offers for the port, or ``None`` for the type's own.
            suggested: The values an ``Ask`` suggests for the port, or ``None`` for the port's own.
            as_asked: Show both as they are, though the type refuses some of them now.
        """
        question = self._described(self.taken(asked), "validation", suggested)
        if not as_asked:
            return question
        given = {"choices": asked, "suggestions": suggested}
        return question.model_copy(
            update={
                name: self._retitled(each) or None
                for name, each in given.items()
                if each is not None
            }
        )

    def _retitled(self, choices: tuple[Choice, ...]) -> tuple[Choice, ...]:
        """Returns ``choices`` with the registry's words in place of those the port gives them."""
        return retitled_choices(choices, self.titles.get("choices", {}), self.named_values)

    def _described(
        self,
        limited_to: tuple[Choice, ...] | None,
        mode: JsonSchemaMode,
        suggested: tuple[Choice, ...] | None = None,
    ) -> PortDescription:
        """The port as JSON for an editor, with its values limited to ``limited_to`` when it is given.

        ``required`` and ``default`` say what happens when the port is left out. There are four cases:

        - A port with a default gets it. ``mark: str = "!"`` gets ``"!"``.
        - An output like ``-> str | None`` gets ``None``. That holds for an output with no default whose type takes
          ``None``, unless it has choices, is a ``Series`` or is a branch.
        - A branch, an output whose default is ``SKIPPED``, is skipped. It has no default, and isn't required.
        - Anything else can't be left out. ``text: str`` and ``-> str`` are required.

        An input whose type takes ``None`` but has no default is still required. An edge or a constant gives it its
        value.

        The JSON schema is that of the whole value, narrowed to ``limited_to`` (``Type.narrowed``) when it is given. So the
        ``enum`` in it lists the same choices as ``choices``, which a ``Series`` has on its items.

        The title, the description and those of each choice are the registry's own where ``titles`` gives one
        (``registry.with_titles``), and the node's everywhere else. A choice the ``Ask`` words itself keeps the
        ``Ask``'s words: the registry's replace only those the port's type gives a choice.

        Args:
            limited_to: Some of the values the type takes, as an ``Ask`` offers them, or ``None`` for all of them.
            suggested: The values to suggest in place of the port's own, or ``None`` for those.
            mode: Whether the JSON schema is of a value someone gives, or of one conductor writes (``Type.json_schema``).
        """
        value_type, whole = self.type, self.whole
        if limited_to is not None:
            value_type, whole = value_type.narrowed(limited_to), whole.narrowed(limited_to)
        choices = None if value_type.choices is None else self._retitled(value_type.choices)
        suggestions = self.taken(self.suggestions if suggested is None else suggested)
        if suggestions is not None and limited_to is not None:
            offered = choice_texts(limited_to)
            suggestions = tuple(each for each in suggestions if choice_texts([each]) <= offered)
        branch = self.is_branch
        default: JsonValue | MISSING
        if self.default is not REQUIRED:
            default = self.default_json  # MISSING when the default is SKIPPED
        elif (
            self.is_output
            and not branch
            and not self.is_series
            and self.whole.optional
            and choices is None
        ):
            default = None
        else:
            default = MISSING
        widget = self.param.widget
        # built on Port, so it is imported here
        from .parts import parts_of

        # a value with choices is picked whole, and isn't filled in part by part
        parts = {} if choices is not None else parts_of(self.type, mode)
        return PortDescription(
            name=self.name,
            title=self.titles.get("title", self.param.title),
            description=self.titles.get("description", self.param.description),
            is_series=self.is_series,
            type=self.type.id,
            type_variables=[variable.__name__ for variable in self.whole.variables],
            json_schema=whole.json_schema(mode),
            required=default is MISSING and not branch,
            default=default,
            choices=choices,
            suggestions=self._retitled(suggestions) if suggestions else None,
            widget=None if widget is None else widget.model_dump(mode="json"),
            constant_only=self.param.constant_only is True,
            takes_any=self.whole.takes_any,
            **parts,
            display=dict(self.display),
        )

    def taken(self, asked: tuple[Choice, ...] | None) -> tuple[Choice, ...] | None:
        """Returns the choices of ``asked``, or the suggestions, the port's type takes now, or ``None`` when it takes
        none of them.

        An ``Ask``'s choices fit the type when it asked. A question saved before a deploy that changed the type may
        offer some the type refuses now, and a person is offered, and may answer, only the others.
        """
        if asked is None:
            return None
        taken = tuple(choice for choice in asked if self.takes(choice.id, item=True))
        return taken or None

    def takes(self, value: object, *, item: bool = False) -> bool:
        """Says whether the port's type takes ``value``, in its JSON form, as a person's answer is read.

        A question saved before a deploy may hold a choice or a default the type refuses now; a form offers only
        what it takes.

        Args:
            value: The value, in its JSON form.
            item: Read it as one item of a ``Series``, as a choice is, rather than as the whole value.
        """
        try:
            read_as_output(self.type if item else self.whole, value)
        except ValidationError:
            return False
        return True


def _port_parts(hint: Any) -> tuple[Param, Type, Type]:
    """Splits a port's hint into its ``Param``, the type of its whole value and the type of one value.

    The types keep only what limits a value: its limits, its choices and any other metadata. A title, a widget or a
    suggestion is left out of them, so two ports that differ only in what a person reads get the same type.

    A ``Series``' type reads its own ``Annotated`` as its items' (``SeriesType``), so the port's ``Param`` is its
    item's, with what the Series sets winning.

    Raises:
        NodeDeclarationError: ``nested_series`` for a ``Series`` of ``Series``. ``widget_outside_param`` for a
            widget put in ``Annotated`` on its own, not on a ``Param``. ``widget_without_json_form`` for a widget
            that can't be written as JSON.
    """
    written = Type(hint)
    items = written.item
    bare, param, others = split_hint(hint if items is None else items.hint)
    if items is not None and Type(bare).item is not None:
        raise NodeDeclarationError(declaration_problems.nested_series())
    on_members = [  # what stays on a union's member, like the Textarea of Annotated[str, Textarea()] | None
        metadata
        for option in union_members(bare)
        if get_origin(option) is Annotated
        for metadata in get_args(option)[1:]
    ]
    if any(
        isinstance(metadata, Widget) for metadata in (*others, *on_members)
    ):  # pydantic would ignore it, and describe() would show no widget for the port
        raise NodeDeclarationError(declaration_problems.widget_outside_param())
    if param.widget is not None:
        try:
            param.widget.model_dump(mode="json")
        except PydanticSerializationError:
            raise NodeDeclarationError(
                declaration_problems.widget_without_json_form(widget=type(param.widget).__name__)
            ) from None
    choices = [] if param.choices is None else [Param(choices=param.choices)]
    metadata = (*others, *param.limits, *choices)
    one = Type(annotated(bare, *metadata))
    if items is None:
        return param, one, one
    whole = union_of(
        with_arguments(get_origin(option) or option, (one.hint,))
        if option is not type(None)
        else option
        for option in union_members(written.bare)
    )
    return param, Type(whole), one
