"""Nodes for text: ``text-uppercase``, ``text-split``, ``text-join``, ``text-template`` and the rest."""

import re
from abc import ABC
from enum import Enum, Flag
from re import Match
from typing import Annotated, Any

from conductor import (
    Choice,
    Name,
    NodeError,
    NodeRegistry,
    Param,
    Policy,
    ProblemCatalogue,
    Series,
    host_type,
)
from conductor.widgets import Dropdown, Textarea
from pydantic import (
    BaseModel,
    GetCoreSchemaHandler,
    GetJsonSchemaHandler,
    TypeAdapter,
    ValidationError,
    WithJsonSchema,
)
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema, core_schema


@host_type("has-own-__str__", title="Has its own __str__")
class _HasStr(ABC):
    """Any class that says how it reads in a text, with a ``__str__`` of its own or from a class above it.

    ``date`` and ``Decimal`` are such classes. The ``__str__`` that every pydantic model, enum or ``bytes`` comes with
    doesn't count, since it shows the Python object: a model's fields, ``Status.OPEN`` or ``b'ab'``.
    """

    @classmethod
    def __subclasshook__(cls, subclass: type) -> bool:
        says = next(base for base in subclass.__mro__ if "__str__" in vars(base))
        return says not in (object, BaseModel, Enum, Flag, bytes)

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        return core_schema.is_instance_schema(cls)

    @classmethod
    def __get_pydantic_json_schema__(
        cls, schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        # no JSON is one: only a node gives it
        return {"not": {}}


registry = NodeRegistry(category="text", types=[_HasStr])

#: The kinds of problem the text nodes fail with. Only ``text-template`` can fail, when its template has a mistake.
PROBLEMS = ProblemCatalogue()


@PROBLEMS.problem
def template_name_invalid(*, place: str, separators: str) -> str:
    """The template of a ``text-template`` has a name in double braces that no input can have.

    Each name becomes an input of the node, so it isn't empty and has no ``.``, ``/``, ``@`` or ``~``. It can
    have spaces, and letters of any language.

    It is found when the graph is compiled, as a ``compute_hook_failed`` with this type as its ``ctx.error`` and its
    ``ctx`` as ``ctx.error_ctx``.

    To fix it, write another name between the braces, such as ``customer``.

    Args:
        place: The name with its braces, as the template has it, cut when it is long.
        separators: The characters no name can have, as a text for a message.
    """
    return (
        f"'{place}' can't be filled in. A name can't be empty, and can't contain any of {separators}. Write a name "
        "such as 'customer' between the braces."
    )


@PROBLEMS.problem
def template_name_taken(*, place: str) -> str:
    """The template of a ``text-template`` has the name ``template``, which is the node's own input.

    It is found when the graph is compiled, as a ``compute_hook_failed`` with this type as its ``ctx.error`` and its
    ``ctx`` as ``ctx.error_ctx``.

    To fix it, write another name between the braces.

    Args:
        place: The name with its braces, as the template has it, cut when it is long.
    """
    return (
        f"'{place}' can't be filled in, since the node uses that name itself. Write another name between the "
        "braces."
    )


@PROBLEMS.problem
def template_braces_without_name(*, start: str) -> str:
    """The template of a ``text-template`` has two opening braces that don't start a name in double braces.

    Either the two closing braces are missing, or there is a brace in the name, as in ``{{a{b}}}``.

    It is found when the graph is compiled, as a ``compute_hook_failed`` with this type as its ``ctx.error`` and its
    ``ctx`` as ``ctx.error_ctx``.

    To fix it, write a name with no braces in it, and two closing braces after it.

    Args:
        start: The opening braces and the text after them, cut when it is long.
    """
    return (
        f"'{start}' has two opening braces that don't start a name. Write a name with no braces in it, then two "
        "closing braces."
    )


@registry.node(
    "text-uppercase",
    title="Uppercase",
    description="Makes every letter in the text a capital letter.",
    policy=Policy(costs_nothing=True),
)
def uppercase(
    text: Annotated[str, Param(widget=Textarea())],
) -> Annotated[str, Param(title="Uppercased")]:
    """Returns the text in uppercase."""
    return text.upper()


@registry.node(
    "text-lowercase",
    title="Lowercase",
    description="Makes every letter in the text a small letter.",
    policy=Policy(costs_nothing=True),
)
def lowercase(
    text: Annotated[str, Param(widget=Textarea())],
) -> Annotated[str, Param(title="Lowercased")]:
    """Returns the text in lowercase."""
    return text.lower()


@registry.node(
    "text-trim",
    title="Trim",
    description="Removes spaces and blank lines from the start and end of the text.",
    policy=Policy(costs_nothing=True),
)
def trim(text: Annotated[str, Param(widget=Textarea())]) -> Annotated[str, Param(title="Trimmed")]:
    """Removes spaces, tabs and blank lines from both ends of the text."""
    return text.strip()


@registry.node(
    "text-length",
    title="Length",
    description="Counts how many characters the text has.",
    policy=Policy(costs_nothing=True),
)
def length(
    text: Annotated[
        str,
        Param(widget=Textarea(), description="The text to count. Spaces and new lines count too."),
    ],
) -> Annotated[int, Param(title="Length")]:
    """Counts the characters of the text."""
    return len(text)


@registry.node(
    "text-concat",
    title="Join two texts",
    description="Puts two texts together, with a separator between them if you want one.",
    policy=Policy(costs_nothing=True),
)
def concat(
    a: Annotated[str, Param(description="The text that comes first.")],
    b: Annotated[str, Param(description="The text that comes last.")],
    separator: Annotated[
        str,
        Param(
            description="What to put between the two texts, such as a comma and a space. Left blank, nothing is put between them."
        ),
    ] = "",
) -> str:
    """Puts ``a`` and ``b`` together, with ``separator`` between them."""
    return f"{a}{separator}{b}"


@registry.node(
    "text-replace",
    title="Replace",
    description="Replaces every place a piece of text appears with another text.",
    policy=Policy(costs_nothing=True),
)
def replace(
    text: Annotated[str, Param(widget=Textarea(), description="The text to search in.")],
    needle: Annotated[
        str,
        Param(
            title="Find",
            min_length=1,
            description="The text to look for, exactly as written. Capital and small letters are not the same.",
        ),
    ],
    replacement: Annotated[
        str,
        Param(
            title="Replace with",
            description="What to put in its place. Left blank, the text that is found is removed.",
        ),
    ] = "",
) -> str:
    """Replaces every place ``needle`` appears in the text with ``replacement``."""
    return text.replace(needle, replacement)


@registry.node(
    "text-split",
    title="Split text",
    description="Splits the text wherever the separator appears, so what follows runs once for each part.",
    policy=Policy(costs_nothing=True),
)
def split(
    text: Annotated[
        str,
        Param(widget=Textarea(), description="The text to split. An empty text gives no parts."),
    ],
    separator: Annotated[
        str,
        Param(
            min_length=1,
            description="Where to split, such as at each comma. It is not kept in the parts. Left out, the text is split at each new line.",
        ),
    ] = "\n",
) -> Annotated[Series[str], Param(title="Parts")]:
    """Splits the text wherever ``separator`` appears, into a ``Series`` of parts.

    The separator is a new line unless you give another. ``"a\\nb"`` gives ``["a", "b"]``, and an empty text gives
    ``[]``.
    """
    return text.split(separator) if text else []


#: What a name in a template takes. As JSON it is a text, a number, or yes or no.
_Value = Annotated[
    str | int | float | bool | _HasStr,
    WithJsonSchema({"anyOf": [{"type": "string"}, {"type": "number"}, {"type": "boolean"}]}),
]

#: A name in double braces. Neither the name nor the spaces around it have a brace.
_PLACE = re.compile(r"\{\{([^{}]*)\}\}")

#: Checks a name as conductor checks every name in a graph record.
_NAME: TypeAdapter[str] = TypeAdapter(Name)

#: How many characters of the template a message shows.
_MOST_SHOWN = 30


def _name_in(place: Match[str]) -> str:
    """Returns the name in a match of ``_PLACE``, without the spaces around it."""
    return place[1].strip()


def _shown(part: str) -> str:
    """Returns a part of a template as a message shows it: its first line, cut when it is long."""
    return part.splitlines()[0][:_MOST_SHOWN].rstrip()


def _values_in(template: str) -> dict[str, Any]:
    """Works out the inputs ``text-template`` gets beside ``template``: one for each name in double braces.

    Raises:
        NodeError: ``template_braces_without_name`` if two opening braces don't start a name in double braces.
            ``template_name_invalid`` if a name is none an input can have. ``template_name_taken`` if it is
            ``template``.
    """
    for between in _PLACE.split(template)[::2]:
        _, opening, after = between.partition("{{")
        if opening:
            raise NodeError.from_problem(
                template_braces_without_name(start=_shown(opening + after))
            )
    values: dict[str, Any] = {}
    for place in _PLACE.finditer(template):
        name = _name_in(place)
        try:
            _NAME.validate_python(name)
        except ValidationError as invalid:
            separators = invalid.errors()[0]["ctx"]["separators"]
            raise NodeError.from_problem(
                template_name_invalid(place=_shown(place[0]), separators=separators)
            ) from None
        if name == "template":
            raise NodeError.from_problem(template_name_taken(place=_shown(place[0])))
        description = f"The value to put where the template has {place[0]}."
        values[name] = Annotated[_Value, Param(widget=Textarea(), description=description)]
    return values


@registry.node(
    "text-template",
    title="Fill in a template",
    description="Puts values into a text, such as 'Dear {{name}}'. Each name in double braces becomes an input.",
    compute_added_inputs=_values_in,
    policy=Policy(costs_nothing=True),
)
def template(
    template: Annotated[
        str,
        Param(
            widget=Textarea(),
            description="The text, with a name in double braces where a value goes, such as {{name}}.",
        ),
    ],
    **values: object,
) -> Annotated[str, Param(title="Text")]:
    """Returns ``template`` with each name in double braces replaced by its value.

    ``template`` decides which inputs the node has, so it must be a constant written in the graph. A name that is
    there twice is one input.

    A value is a text, a number, yes or no, or of any class with a ``__str__`` of its own. A text is written as it is,
    and any other value as ``str(value)`` gives it. So a class says itself how it reads in a text.

    There are no conditions and no loops in a template. Use a branch or a ``Series`` in the graph for those. Braces
    in a value are left as they are.
    """

    def written(place: Match[str]) -> str:
        value = values[_name_in(place)]
        # a member of a (str, Enum) is its text, and str() would give its name
        return value if isinstance(value, str) else str(value)

    return _PLACE.sub(written, template)


@registry.node(
    "text-list",
    title="Text list",
    description="A list of texts that you enter. Wire a list of items to 'for each' to get the whole list once for each item.",
    policy=Policy(costs_nothing=True),
)
def text_list(
    items: Annotated[list[str], Param(description="The texts, in the order to give them.")],
    for_each: Annotated[
        Any,
        Param(
            description="Wire a list here to get all the texts once for each of its items. What the items are doesn't matter. Left out, the texts are given once."
        ),
    ] = None,
) -> Annotated[Series[str], Param(title="Texts")]:
    """Returns ``items``, the texts written in the graph, as a ``Series``.

    The node never looks at ``for_each``. It is there so you can put the node inside a loop. Wire a ``Series`` into
    it, and the node runs once for each item, returning the whole list each time. Say ``items`` is ``["q1", "q2"]``
    and two documents are wired to ``for_each``. Then each document gets both questions, ``["q1", "q2"]``.
    """
    return items


@registry.node(
    "text-join",
    title="Join",
    description="Joins all the parts into one text, with a separator between them.",
    policy=Policy(costs_nothing=True),
)
def join(
    parts: Annotated[Series[str], Param(description="The texts to join, in order.")],
    separator: Annotated[
        str,
        Param(
            widget=Dropdown(),
            choices=[
                Choice("\n\n", "Blank line"),
                Choice("\n", "New line"),
                Choice(" ", "Space"),
                Choice(", ", "Comma"),
                Choice("", "Nothing"),
            ],
            description="What to put between the parts. Left out, it is a blank line.",
        ),
    ] = "\n\n",
) -> Annotated[str, Param(title="Joined")]:
    """Joins every part into one text, with ``separator`` between them.

    The separator is picked from a list, since a person can't see a blank line or a space they typed. The parts are
    paragraphs, with a blank line between them, unless you pick another.
    """
    return separator.join(parts)


@registry.node(
    "text-reverse",
    title="Reverse",
    description="Writes the text backwards.",
    policy=Policy(costs_nothing=True),
)
def reverse(
    text: Annotated[str, Param(widget=Textarea())],
) -> Annotated[str, Param(title="Reversed")]:
    """Returns the text backwards."""
    return text[::-1]
