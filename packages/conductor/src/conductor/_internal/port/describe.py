"""``PortDescription``, one input or output of a node as JSON, for an editor to show, and ``PortTitles``, a
host's own words for it."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Self, TypedDict

from pydantic import MISSING, ConfigDict, Field, JsonValue, model_validator, with_config

from conductor._internal.base import ConductorModel, SeriesPlace
from conductor._internal.problem import ConstantMessage, conductor_error
from conductor._internal.types import Choice, ChoiceTitles, NotBlank


@with_config(ConfigDict(strict=True, extra="forbid"))
class PortTitles(TypedDict, total=False):
    """A host's own title and description for one input or output of a node, and for its choices.

    ``registry.with_titles`` gives them to a port, as in another language. The port's description shows each one in
    place of the node's own, and what it leaves out keeps the node's words::

        {"title": "Tekst", "choices": {"upper": {"title": "Store bogstaver"}}}

    Attributes:
        title: The port's title.
        description: The port's help text.
        choices: The title and description of each choice and each suggestion, by its id. A text id is its own key. Any other id
            is keyed by its JSON text, as a JSON object writes a key: ``"1"`` for the choice ``1``, and ``"true"`` for
            ``True``.
    """

    title: NotBlank
    description: NotBlank
    choices: Mapping[str, ChoiceTitles]


def merged_titles(under: PortTitles, over: PortTitles) -> PortTitles:
    """Returns the titles of ``under`` with those of ``over`` on top, each text of a choice on its own."""
    merged: PortTitles = {**under, **over}
    if "choices" in under and "choices" in over:
        merged["choices"] = {
            key: {**under["choices"].get(key, {}), **over["choices"].get(key, {})}
            for key in {**under["choices"], **over["choices"]}
        }
    return merged


class PortDescription(ConductorModel):
    """One input or output of a node, as JSON for an editor to show.

    An editor shows a node's inputs and outputs this way. A node that raises ``Ask`` asks its questions this way
    too, one per output. The JSON it writes can be read back into the same description.

    ``required`` says whether the port can be left out, and ``default`` is the value an editor starts it with.
    There are four cases:

    - It has a ``default``, such as ``"default": "a"`` or ``"default": null``, and ``"required": false``. Left out,
      it gets that value, and ``null`` means ``None``.
    - It has a ``default`` and ``"required": true``. It can't be left out, and the default is only the value it
      starts with. That is the one question of a node with one output, whose ``Ask`` proposed a default.
    - It has no ``default`` key and ``"required": true``. It can't be left out, like ``text: str``.
    - It has no ``default`` key and ``"required": false``. It is a branch, an output whose default is ``SKIPPED``.
      Left out, it is skipped.

    A graph's output says the same of what a run gives (``graph.outputs``): one that may be ``None`` has the
    ``default`` ``null``, and one that may be skipped has no ``default`` and isn't ``required``.

    In Python, a ``default`` that isn't there is pydantic's ``MISSING``. A description whose parts contradict each
    other is refused: ``loops`` on a port that isn't ``is_series``.

    Attributes:
        name: The parameter's name, or the output's.
        title: The name a person reads, from ``Param(title=)``, or for a graph's input or output from its graph
            record. A registry's own title for the port (``registry.with_titles``) comes first. ``None`` when there is
            none.
        description: A longer help text, from the same places as ``title``.
        is_series: Whether the value is a list the graph can loop over. That is an output declared ``Series[T]``, an
            input that collects every item of a loop, or an output of a subgraph that comes from inside a loop.
        type: The id of the type of one value. For a ``Series``, that is one item's type. For an output of a
            subgraph from inside loops, it is what the node inside returns for one item. A table's type id names its
            columns.
        type_variables: The names of the type variables the hint leaves open, for a graph to fill in. Two ports
            that share a name have the same type once it is filled in.
        json_schema: The JSON schema of the port's whole value, so the port's ``default`` passes it, unless a
            serializer of a host's own writes it as another type than the port takes. A list's is an array, with the schema of one value under ``items``, and an output with ``loops`` has one array inside
            another for each of them. A table's says what each of its columns holds. A port with ``choices`` has their
            ids as an ``enum``. A limit JSON Schema has no keyword for, such as the first date allowed, is in
            ``x-limits``.
        required: Whether the port can't be left out. An input with no default is required. So is an output an
            answer must give: ``-> str`` is required, while ``-> str | None`` may be left out and is then ``None``.
        default: The value an editor starts the port with, as JSON, which the port also gets when it is left out
            and isn't ``required``. Pydantic's ``MISSING``, with no key in the JSON, when there is none. A host
            copies it into a graph input only when the port isn't ``required``.
        choices: The values the port takes, when it names them. They come from a ``Literal``, from
            ``Param(choices=)`` or, on a question, from the ``Ask``. Each is a ``Choice`` with every keyword a host
            gave it, and the registry's own title and description for it, where ``registry.with_titles`` gives them.
        suggestions: Values to propose, from ``Param(suggestions=)`` or, on a question, from the ``Ask``, each a
            ``Choice`` as in ``choices``. They limit nothing: an editor shows them beside a box for any other value
            the type takes. Where ``choices`` is set too, only a choice is taken, and the suggestions are some of them. ``None`` when there are none.
        fields: What a value of the port is made of, when its type is a model, a dataclass or a ``TypedDict``: a
            description of each field, as a port is described, so a form is drawn by the code that draws a port. For a
            ``Series``, they are one item's. A field's ``json_schema``, ``required`` and ``default`` are those the
            port's own ``json_schema`` gives it. A field with no ``default`` that isn't ``required`` may be left out,
            and its type says what it is then. ``None`` for any other type, for one with ``choices``, whose values are
            picked whole, for a field whose type leads back to the type it is in, and for a type with a field that
            couldn't be an input. ``json_schema`` says what a value is in every case.
        one_of: The members of the port's type, when it is a union of such types: a description of each, with the title
            of its type. Its ``name`` is the one ``json_schema`` has it by in its ``$defs``, so no two are alike. It may
            change when another class of the same name joins the type, so it isn't one to store. A value
            is one of them, or ``null`` where ``json_schema`` takes that. A member's own ``fields`` may be ``None``, as
            a port's may. ``None`` for any other type, as for ``fields``.
        widget: The control a person edits the port with, as JSON.
        constant_only: Whether an input takes only a constant. An editor then offers it no edge and no graph input.
        takes_any: Whether some part of the port's type takes any value, so a value given there is kept, at least
            partly, as its JSON, and isn't made a host's class. That is ``Any``, ``object``, ``JsonValue`` or a type
            variable nothing fills in, at any depth of the type: ``dict[str, Any]``'s values, a model's field of
            ``Any``, or the extra fields of a model that allows them. In a compiled graph's ``describe()`` it says what
            the graph made of the type, so ``value: T`` is ``false`` where something binds ``T``. ``graph.values_of`` may
            not find a host's class in such a constant.
        loops: For an output of a subgraph that comes from inside loops: the lists it loops over, outermost first,
            each named as the subgraph's own graph names it (``GraphNodeDescription.per_item_of``). If the node inside returns a ``Series``, that list comes
            last. Empty for every other port.

            Say a subgraph loops over ``documents``, then over the ``lines`` of each one, and ``shout`` returns one
            ``str`` per line. Its output has the ``loops`` ``{"node": "documents", "output": "result"}`` and
            ``{"node": "lines", "output": "result"}``, and its value is a list of lists of ``str``. The value has one level of list per entry in ``loops``. With no loops, it is
            one list if ``is_series``, else a single value.

            Two outputs whose loops start the same come from the same loops. A node outside that reads both is called
            once per item, with the two values for that item.
        display: The host's own data on a graph's input or output, from its graph record. Conductor passes it on
            and never reads it. Empty for every other port, and then left out of the JSON.
    """

    name: str
    title: str | None = None
    description: str | None = None
    is_series: bool
    type: str
    type_variables: list[str] = []
    json_schema: dict[str, object]
    required: bool
    default: JsonValue | MISSING = MISSING
    choices: tuple[Choice, ...] | None = None
    suggestions: tuple[Choice, ...] | None = None
    fields: list[PortDescription] | None = None
    one_of: list[PortDescription] | None = None
    widget: dict[str, object] | None = None
    constant_only: bool = False
    takes_any: bool = False
    loops: list[SeriesPlace] = []
    display: dict[str, JsonValue] = Field(
        default_factory=dict, exclude_if=lambda display: not display
    )

    @model_validator(mode="after")
    def _check_invariants(self) -> Self:
        """Refuses a description whose parts contradict each other, each case with its own error type."""
        if self.loops and not self.is_series:
            raise conductor_error(
                "loops_without_series",
                ConstantMessage.LOOPS_WITHOUT_SERIES,
            )
        return self
