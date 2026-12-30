"""``GraphRecord``, a whole graph as a host saves it: its graph inputs, its nodes by id, and its graph outputs.

``GraphInputRecord`` and ``GraphOutputRecord`` are one graph input and one graph output.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Annotated, Any, Self

from pydantic import MISSING, Field, JsonValue, model_validator

from conductor._internal.base import ConductorModel, Name, Source
from conductor._internal.problem import conductor_error
from conductor._internal.types import NotBlank

from .node import (
    CARRIED,
    JSON_ONLY,
    WRITABLE,
    GraphInputEntry,
    NodeRecord,
    SourcesEntry,
    empty,
)


class _GraphPortRecord(ConductorModel):
    """What a graph record says about one of the graph's own inputs or outputs for a person to read.

    Each field is optional, and left out of the saved record when it is empty. A graph's ``inputs`` and ``outputs``
    show the title and description, and so do the ports of a subgraph node that uses the graph. A port with no title
    or description of its own shows those of the node port behind it.

    Attributes:
        title: The port's name, as a person reads it. Not blank.
        description: A longer help text about the port. Not blank.
        display: The host's own data on the port. Conductor saves it and never looks at it.
    """

    model_config = ConductorModel.model_config | JSON_ONLY

    title: Annotated[NotBlank, WRITABLE] | None = Field(
        default=None, exclude_if=lambda title: title is None
    )
    description: Annotated[NotBlank, WRITABLE] | None = Field(
        default=None, exclude_if=lambda description: description is None
    )
    display: Annotated[Mapping[str, JsonValue], CARRIED, WRITABLE] = Field(
        default_factory=dict, exclude_if=empty
    )

    def _without_labels(self) -> Self:
        """Returns the graph input or output with each label as it is when left out."""
        return self.model_copy(update=dict(_GraphPortRecord()))


#: The names of a graph input's or output's labels, the fields only a person or the host reads: ``title``,
#: ``description`` and ``display``. They never decide whether two inputs agree on one graph input.
PORT_LABELS = frozenset(_GraphPortRecord.model_fields)


class GraphInputRecord(_GraphPortRecord):
    """One graph input a graph record declares: ``{}``, or ``{"default": "a"}`` for one with a default.

    A caller gives a graph input its value when a run starts. With a ``default``, the caller may leave it out.
    Without one, the caller must give it, whatever the defaults of the inputs it feeds. It may also carry a
    ``title``, a ``description`` and the host's ``display``, as in ``{"default": "a", "title": "Mark"}``.

    Attributes:
        default: The value the graph input has when the caller gives none.
    """

    default: Annotated[JsonValue, CARRIED] | MISSING = MISSING


class GraphOutputRecord(_GraphPortRecord):
    """One graph output a graph record declares: the node output it is, as in ``{"node": "join", "output": "result"}``.

    A graph output is a whole output of one node. Unlike an edge's source, it can't name one field of the value. It
    may also carry a ``title``, a ``description`` and the host's ``display``, as in
    ``{"node": "join", "output": "result", "title": "Joined text"}``.

    Attributes:
        node: The node's id.
        output: The output's name.
    """

    node: Name
    output: Name

    @model_validator(mode="before")
    @classmethod
    def _whole_output(cls, data: Any) -> Any:
        """Refuses a graph output that names one field of the output's value.

        A ``"field"`` of ``null`` names no field, so it is dropped.

        Raises:
            PydanticCustomError: ``output_has_field`` if ``data`` names a field.
        """
        if not isinstance(data, Mapping) or "field" not in data:
            return data
        if data["field"] is not None:
            raise conductor_error(
                "output_has_field",
                "a graph output names a field, and a graph output can only be a whole output",
            )
        return {key: value for key, value in data.items() if key != "field"}


class GraphRecord(ConductorModel):
    """A graph as a host saves it: the graph's inputs, its nodes by id, and the graph's outputs.

    A graph has inputs and outputs, much like a function has parameters and a return value. A graph input is
    declared under ``inputs``, and a node's input takes its value by naming it, as in
    ``GraphInputEntry(graph_input="text")``. A graph output is one node's output, listed under ``outputs``. When the
    graph is used as a subgraph, these become the subgraph node's inputs and outputs.

    Things a host keeps about the whole graph, like its name or a viewport, are saved beside the record, not in it.
    The nodes have no order. Where order matters, they are taken by id.

    Attributes:
        inputs: Each graph input, by name, as in ``{"text": {}}``, or ``{"mark": {"default": "!"}}`` for one with a
            default. Empty for a graph that takes nothing.
        nodes: Each node, by id.
        outputs: Each graph output, by name, with the node output it is, as in ``{"result": {"node": "join",
            "output": "result"}}``. Empty for a graph that returns nothing.

    A graph input or output may also carry a ``title``, a ``description`` and the host's ``display``, and a node a
    ``display``. These are labels: none of them changes what the graph does (``without_labels``).
    """

    model_config = ConductorModel.model_config | JSON_ONLY

    inputs: Mapping[Name, GraphInputRecord] = {}
    nodes: Mapping[Name, NodeRecord] = {}
    outputs: Mapping[Name, GraphOutputRecord] = {}

    @property
    def inputs_offered(self) -> dict[str, GraphInputRecord]:
        """The graph inputs a caller gives values for: each one the record declares that a node switched on takes.

        A graph input that only nodes switched off take isn't offered, since no call reads it. Used as a subgraph,
        these are the subgraph node's inputs.
        """
        taken = graph_inputs_taken(
            node_record for node_record in self.nodes.values() if not node_record.off
        )
        return {name: declared for name, declared in self.inputs.items() if name in taken}

    @property
    def outputs_offered(self) -> dict[str, GraphOutputRecord]:
        """The graph outputs a run gives: each one the record declares whose node isn't switched off.

        One that names a node the record doesn't have is offered, so compiling says what's wrong with it. Used as a
        subgraph, these are the subgraph node's outputs.
        """
        return {
            name: declared
            for name, declared in self.outputs.items()
            if declared.node not in self.nodes or not self.nodes[declared.node].off
        }

    def without_labels(self) -> Self:
        """Returns the record without what only a person or the host reads, to tell whether two records do the same.

        It has no ``title``, ``description`` or ``display`` on its graph inputs and outputs, and no ``display`` on its
        nodes. Everything else is as it was, and the record it is called on isn't changed. It compiles to a graph with
        the same ``fingerprint``.

        Compare or hash its JSON, with sorted keys, and not the records with ``==``. In Python ``1 == True == 1.0``,
        so two records with these constants are equal and do different things::

            written = json.dumps(record.without_labels().model_dump(mode="json"), sort_keys=True)
            hashlib.sha256(written.encode()).hexdigest()

        A node names its subgraph by id and version, so the subgraph's own record isn't covered. Nor is the nodes' code.
        """
        return self.model_copy(
            update={
                "inputs": {name: port._without_labels() for name, port in self.inputs.items()},
                "nodes": {
                    node_id: node_record.model_copy(update={"display": {}})
                    for node_id, node_record in self.nodes.items()
                },
                "outputs": {name: port._without_labels() for name, port in self.outputs.items()},
            }
        )


def graph_inputs_taken(node_records: Iterable[NodeRecord]) -> frozenset[str]:
    """Returns the names of the graph inputs that an input of one of these nodes takes.

    An input takes one by naming it, as in ``GraphInputEntry(graph_input="text")``. A node switched off counts too.
    """
    return frozenset(
        entry.graph_input
        for node_record in node_records
        for entry in node_record.inputs.values()
        if isinstance(entry, GraphInputEntry)
    )


def sources_read(node_records: Iterable[NodeRecord]) -> frozenset[Source]:
    """Returns the outputs that an edge into one of these nodes comes from.

    One may name a node or an output the graph doesn't have, since a record isn't checked for that.
    """
    return frozenset(
        source
        for node_record in node_records
        for entry in node_record.inputs.values()
        if isinstance(entry, SourcesEntry)
        for source in entry.sources
    )
