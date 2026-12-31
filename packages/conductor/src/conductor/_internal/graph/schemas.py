"""``graph.schemas``: one JSON schema of a graph's inputs, and one of its outputs.

``graph.inputs`` describes each input on its own, with a ``json_schema`` that is a whole document. A ``$ref`` in it
counts from that document's root, so it leads nowhere once the schema is put inside another. A host that offers a
graph as a model's tool, or over HTTP, needs one document for all the inputs, and ``GraphSchemas`` writes it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from types import NoneType
from typing import TYPE_CHECKING, Any

from pydantic import MISSING

from conductor._internal.base import union_of, with_arguments, with_keys, without_aliases
from conductor._internal.port import Port, PortDescription
from conductor._internal.types import Type, takes_null

if TYPE_CHECKING:
    from .type import Graph


@dataclass(frozen=True, eq=False)
class GraphSchemas:
    """One JSON schema of a graph's inputs, and one of its outputs (``graph.schemas``).

    Each is the schema of a JSON object with a property per port of ``graph.inputs`` or ``graph.outputs``, in the
    same order. A property is the schema of the port's whole value, so a list's is an array of what the port's
    ``json_schema`` describes. Its ``title``, ``description`` and ``default`` are the port's, where it has them. The
    ``$defs`` are at the root, and a class that several ports use is one definition.

    Each call returns a new ``dict``, which the caller may change. No node is called, and the graph may have problems:
    the schema is then that of the ports it has.
    """

    _graph: Graph[Any]

    def inputs_schema(self) -> dict[str, Any]:
        """Returns the JSON schema of the object a caller gives as the graph's inputs (``graph.with_inputs``).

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
            graph.inputs, (_hint(graph._inputs[name].whole) for name in graph.inputs)
        )

    def outputs_schema(self) -> dict[str, Any]:
        """Returns the JSON schema of the object a complete run gives (``run.outputs_to_json``).

        An output that a run may leave out takes ``null``, since that is how it is written then.
        """
        graph = self._graph
        return _object_schema(
            graph.outputs,
            (_written_as(graph._outputs[name], port) for name, port in graph.outputs.items()),
        )


def _object_schema(ports: Mapping[str, PortDescription], hints: Iterable[Any]) -> dict[str, Any]:
    """Returns the JSON schema of an object with a property for each of ``ports``.

    Args:
        ports: The ports, by name.
        hints: The type hint of each port's whole value, in the same order.
    """
    # The hints become the items of one tuple, so pydantic writes them all in one document: a class that several of
    # them use is one definition, and two classes that share a name get longer ones. The names of the ports stay out
    # of it, since pydantic would take one like "$ref" for a keyword.
    together = without_aliases(Type(with_arguments(tuple, tuple(hints))).json_schema)
    properties = {}
    for (name, port), written in zip(ports.items(), together.get("prefixItems", []), strict=True):
        texts = {"title": port.title, "description": port.description}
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


def _written_as(port: Port, described: PortDescription) -> Any:
    """Returns the type hint of a graph output as a complete run writes it.

    A node inside loops gives a list with one level per loop, and what a run left out is ``None``.

    Args:
        port: The output of the node behind the graph output.
        described: The graph output's description. It says how many levels there are, and where ``None`` may be.
    """
    levels = len(described.loops) or int(described.is_series)
    if not levels:
        return _hint(port.type if described.required else port.type.or_none)
    none_inside = takes_null(described.json_schema)
    hint = _hint(port.type.or_none if none_inside else port.type)
    for _ in range(levels - 1):
        hint = with_arguments(list, (hint,))
        if none_inside:
            hint = union_of((hint, NoneType))
    whole = with_arguments(list, (hint,))
    return whole if described.required else union_of((whole, NoneType))


def _hint(value_type: Type) -> Any:
    """Returns the hint of ``value_type``, or ``Any`` for a type pydantic can't write a JSON schema for."""
    return value_type.hint if value_type.json_schema else Any
