"""``graph.schemas``: one JSON schema of a graph's inputs, and one of its outputs.

``graph.inputs`` describes each input on its own, with a ``json_schema`` that is a whole document. A ``$ref`` in it
counts from that document's root, so it leads nowhere once the schema is put inside another. A host that offers a
graph as a model's tool, or over HTTP, needs one document for all the inputs, and ``GraphSchemas`` writes it.

Both are written from one type for each port, that of its whole value: a graph input's own (``Port.whole``), and for a
graph output the one ``type_written`` gives.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import MISSING
from pydantic.json_schema import JsonSchemaMode

from conductor._internal.base import with_arguments, with_keys
from conductor._internal.port import Port, PortDescription
from conductor._internal.types import Type, words_of_choices

if TYPE_CHECKING:
    from .type import Graph


@dataclass(frozen=True, eq=False)
class GraphSchemas:
    """One JSON schema of a graph's inputs, and one of its outputs (``graph.schemas``).

    Each is the schema of a JSON object with a property per port of ``graph.inputs`` or ``graph.outputs``, in the
    same order. A property says what the port's ``json_schema`` says. Its ``title``, ``description`` and ``default`` are the port's, where it has them.
    A ``description`` also says what each choice means that has a title or a description, at any depth:
    ``pg: Postgres - One server, SQL``. The
    ``$defs`` are at the root, and a class that several ports use is one definition.

    Each call returns a new ``dict``, which the caller may change. No node is called, and the graph may have problems:
    the schema is then that of the ports it has.
    """

    _graph: Graph[Any]

    def inputs_schema(self) -> dict[str, Any]:
        """Returns the JSON schema of the object a caller gives as the graph's inputs (``Run(graph, inputs)``).

        For a graph with the one input ``text: str``::

            {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            }
        """
        graph = self._graph
        return _object_schema(
            graph.inputs, [graph._inputs[name].whole for name in graph.inputs], "validation"
        )

    def outputs_schema(self) -> dict[str, Any]:
        """Returns the JSON schema of the object a complete run gives (``run.outputs_to_json``).

        An output that a run may leave out takes ``null``, since that is how it is written then.
        """
        graph = self._graph
        return _object_schema(
            graph.outputs, [graph._output_types[name] for name in graph.outputs], "serialization"
        )


def _object_schema(
    ports: Mapping[str, PortDescription], types: Sequence[Type], mode: JsonSchemaMode
) -> dict[str, Any]:
    """Returns the JSON schema of an object with a property for each of ``ports``.

    Args:
        ports: The ports, by name.
        types: The type of each port's whole value, in the same order.
        mode: Whether the schema is of values someone gives, or of those a run writes (``Type.json_schema``).
    """
    # The types become the items of one tuple, so pydantic writes them all in one document: a class that several of
    # them use is one definition, and two classes that share a name get longer ones. The names of the ports stay out
    # of it, since pydantic would take one like "$ref" for a keyword.
    hints = tuple(_hint(value_type, mode) for value_type in types)
    together = Type(with_arguments(tuple, hints)).worded_json_schema(mode)
    properties = {}
    for (name, port), written in zip(ports.items(), together.get("prefixItems", []), strict=True):
        written = _in_the_ports_words(written, port)
        words = written.get("description") if "enum" in written else None
        said = "\n".join(text for text in (port.description, words) if text)
        texts = {"title": port.title, "description": said or None}
        beside: dict[str, Any] = {key: text for key, text in texts.items() if text is not None}
        if port.default is not MISSING:
            beside["default"] = port.default
        properties[name] = with_keys(written, beside)
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required := [name for name, port in ports.items() if port.required]:
        schema["required"] = required
    schema["additionalProperties"] = False
    if "$defs" in together:
        schema["$defs"] = together["$defs"]
    # the types and the descriptions keep parts of it, and the caller may change what it gets
    return deepcopy(schema)


def _in_the_ports_words(written: dict[str, Any], port: PortDescription) -> dict[str, Any]:
    """Returns ``written`` with what the port's own choices mean as the port says it, which a registry may translate.

    The choices of a ``Series`` are those of its items.
    """
    words = words_of_choices(port.choices or ())
    if words and "enum" in written:
        return {**written, "description": words}
    if words and isinstance(items := written.get("items"), dict):
        return {**written, "items": _in_the_ports_words(items, port)}
    return written


def type_written(port: Port, may_be_none: Sequence[bool]) -> Type:
    """Returns the type of a graph output's whole value, as a complete run writes it.

    A node inside loops gives a list with one level per loop, and what a run left out is written as ``None``. Say
    ``shout`` returns a ``str`` per line, and a line may be skipped. Its output is a ``list[str | None]``.

    Args:
        port: The output of the node behind the graph output.
        may_be_none: Whether a run may write ``None`` in place of the whole value, then of an item of the outermost
            loop's list, and so on in to what one call of the node returns. It has one entry more than there are loops.
    """
    written = port.type
    if port.is_series:
        written = Type(with_arguments(list, (_hint(written, "serialization"),)))
    *outer, innermost = may_be_none
    if innermost:
        written = written.or_none
    for none in reversed(outer):
        written = Type(with_arguments(list, (_hint(written, "serialization"),)))
        if none:
            written = written.or_none
    return written


def _hint(value_type: Type, mode: JsonSchemaMode) -> Any:
    """Returns the hint of ``value_type``, or ``Any`` for a type pydantic can't write a JSON schema for."""
    return value_type.hint if value_type.json_schema(mode) else Any
