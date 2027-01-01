"""``Graph``, a graph record that has been compiled and is ready to run.

The example graph used in this file::

    lines(text: str) -> Series[str]            # called once; returns ["a", "b"]
    shout(line: str, mark: str = "!") -> str   # wired to lines.result: called once per line
    join(texts: Series[str]) -> str            # wired to shout.result: called once, with ["A!", "B!"]

``lines`` splits a text into lines. ``shout`` is called once for each line, and ``join`` gets all their results
back as one list. The record makes ``lines.text`` the graph input ``text``, which the caller gives, and ``join``'s
output the graph output ``result``. Compiled, it shows as ``<Graph of 3 nodes, runnable>``.

A subgraph used as a node counts as one node of the graph. Its inputs and outputs are the graph inputs and outputs
its own record declares. Its record is compiled once, on its own, and none of its nodes is copied into this graph.
An edge reads one of its outputs, like ``loud.result``, and never a node inside it.

This module and ``run/`` need each other. ``run/`` sits above this package and imports it when it loads. So this
module imports from ``run/`` only inside the methods that need it (such as ``with_inputs``, ``_blueprint`` and
``_codec``), and under ``TYPE_CHECKING`` for its annotations. The layer contract in ``pyproject.toml`` allows
that. ``subgraphs.py``, which compiles a record, imports this module, so ``Graph.compile`` imports it inside its body.

Names with an underscore, like ``_nodes`` and ``_inputs``, are for the engine: the compiler, subgraph nodes and
runs. A host never uses them.
"""

from __future__ import annotations

import functools
from collections.abc import AsyncGenerator, Collection, Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Generic, Protocol, runtime_checkable

from pydantic import MISSING, JsonValue
from pydantic_core import PydanticSerializationError

from conductor._internal.ask import AnswerAsJsonValidator
from conductor._internal.base import (
    REQUIRED,
    Loc,
    canonical_json,
    json_hash,
    value_parts,
)
from conductor._internal.context import C, ContextValidator
from conductor._internal.node import EventValidator, NodeDefinition, context_parameter
from conductor._internal.port import Port, PortDescription
from conductor._internal.problem import InvalidCallError, Problem
from conductor._internal.record import (
    LABELS,
    ConstantEntry,
    GivenRecord,
    GraphRecord,
    RecordValidator,
)
from conductor._internal.table import own_copy
from conductor._internal.types import Type
from conductor._internal.utils import plural

from .describe import (
    GraphDescription,
    GraphNodeDescription,
    NodeInputDescription,
    innermost_series,
    input_source_of,
    series_place,
)
from .input import ConstantInput, Edge
from .no_value import NoValues, WhyNoValue
from .node import (
    CompiledNode,
    CompiledSubgraphNode,
)
from .schemas import GraphSchemas, type_written
from .unfinished import Unfinished
from .validator import InputsValidator, InstanceValidator, LimitsValidator

if TYPE_CHECKING:
    from asyncio import Event as AsyncioEvent
    from threading import Event as ThreadEvent

    from conductor._internal.run import Event, Run, RunBlueprint, RunCodec


@runtime_checkable
class Definitions[C](Protocol):
    """The node definitions a graph is compiled against.

    In practice this is a ``NodeRegistry``. The registry lives in a package above this one, so this protocol names
    just what the compiler uses. ``definitions["shout"]`` gives the newest version of ``shout``, and raises
    ``KeyError`` for an id it doesn't know. ``types`` is every type the registry has,
    by id, which a graph input's declared type names. ``context_type`` is the class of the
    run's context that the registry names, or ``None``. ``_event_validator`` checks what its nodes emit, or is
    ``None`` when the registry names no ``event_type``.
    """

    def __getitem__(self, node_id: str, /) -> NodeDefinition: ...

    @property
    def types(self) -> Mapping[str, type]: ...

    @property
    def context_type(self) -> type[C] | None: ...

    @property
    def _event_validator(self) -> EventValidator | None: ...


@dataclass(frozen=True, eq=False)
class Graph(Generic[C]):
    """A graph record that has been checked against a registry's nodes and can start runs.

    Make one with ``Graph.compile(record, registry)``. Compiling never fails on a wrong graph. Whatever is wrong
    ends up in ``problems``, and only a graph with no problems runs whole: ``graph.run(inputs)``. One with problems runs
    up to the nodes that have none: ``graph.run(inputs, up_to=["shout"])``.

    ``C`` is the type of the run's context. A registry made with ``NodeRegistry(context_type=HostContext)``
    compiles a ``Graph[HostContext]``. With no ``context_type``, ``C`` is ``None``.

    A subgraph's own record is compiled into a ``Graph`` too (``CompiledSubgraphNode.inner``). That graph is never
    run on its own.

    Attributes:
        record: The graph record it was compiled from.
        problems: Everything wrong with the graph. Empty when all of it can run.
        inputs: The graph inputs the record offers (``GraphRecord.inputs_offered``), by name. These are what a
            caller gives.
        outputs: The graph outputs the record offers (``GraphRecord.outputs_offered``) whose node compiled, by name.
            These are what a complete run gives. One whose node didn't compile isn't here, as with ``inputs``.
        asks: Whether a node of the graph, or of a subgraph in it at any depth, may stop to ask a person.
        node_count: How many function nodes the graph comes to, those inside its subgraphs too.
    """

    record: GraphRecord
    problems: list[Problem]
    #: Every node that compiled, by id. Each comes after the nodes it reads from. A node with a problem on one of
    #: its inputs is here too, with a ``MissingInput`` for that input. A run never calls it (``_unfinished``).
    _nodes: dict[str, CompiledNode]
    #: Each graph input, by name, as a port: its type, and the value used when the caller gives none
    #: (``REQUIRED`` when the caller must give one).
    _inputs: dict[str, Port]
    #: Each graph output whose node compiled, by name, in the order ``outputs`` gives: the port of the node output
    #: behind it, under the graph output's name, with no default.
    _outputs: dict[str, Port]
    #: The ``context_type`` the registry names, or ``None``. Every node's ``Context[X]`` was checked against it,
    #: and a run's ``context=`` is an instance of it.
    _context_type: type[C] | None
    #: Checks what a node emits in a stream against the registry's ``event_type``. ``None`` when it names none.
    _event_validator: EventValidator | None
    #: The definition each node of the record names, at the version it names, by node id. ``None`` when it isn't
    #: found. Every node of the record is here, in the order the nodes run in, those that didn't compile too, so
    #: ``describe()`` can show each in its place, with its version's ``deprecated``.
    _definitions: dict[str, NodeDefinition | None]

    @staticmethod
    def compile[R](
        record: GivenRecord,
        registry: Definitions[R],
    ) -> Graph[R]:
        """Compiles a graph record against the node definitions in ``registry``, a ``NodeRegistry``.

        The record can be a ``GraphRecord``, its JSON text, or the plain data ``read_json`` returns.

        A graph that is wrong or half finished doesn't raise. What's wrong goes in ``graph.problems``, and a graph
        with problems runs only with ``up_to=``, up to nodes that have none. The graph keeps its own copy of
        the record and of the definitions it used, as they are now, and the registry's ``context_type`` and
        ``event_type``.

        Raises:
            InvalidCallError: ``record`` doesn't have the shape of a graph record (``invalid_record``), or ``registry``
                isn't a ``NodeRegistry`` (``invalid_argument``).
        """
        # subgraphs.py imports this module when it loads, so this module imports it here, not at the top
        from .subgraphs import compile_record

        read = RecordValidator()(record)
        InstanceValidator(
            Definitions, named="NodeRegistry", function="Graph.compile", argument="registry"
        )(registry)
        return compile_record(read, registry)

    def __repr__(self) -> str:
        state = "runnable" if self.is_runnable else plural(len(self.problems), "problem")
        return f"<{type(self).__name__} of {plural(len(self.record.nodes), 'node')}, {state}>"

    # -- what a host uses -------------------------------------------------------

    @property
    def is_runnable(self) -> bool:
        """Whether the graph has no problems, so all of it can run."""
        return not self.problems

    @functools.cached_property
    def inputs(self) -> Mapping[str, PortDescription]:
        """The graph inputs, by name: what a caller gives values for. In the example, that's ``text``.

        They come in the order the nodes run in: a node's after those of the nodes it reads from, by node id where
        that leaves a choice, and a node's own in the order it declares them. The record doesn't decide it, since it
        keeps no order.

        A graph input that only nodes switched off take isn't here, and a caller who gives it is refused.

        The mapping is read-only, since every caller shares it: copy it with ``dict(graph.inputs)`` to change it.
        """
        return MappingProxyType({name: port.description for name, port in self._inputs.items()})

    def inputs_up_to(self, up_to: Collection[str] | None) -> Mapping[str, PortDescription]:
        """Returns the graph inputs that a run up to the nodes ``up_to`` takes, by name, described as in ``inputs``.

        An editor shows these fields for the node a person is about to run, and gives no other::

            fields = graph.inputs_up_to(["answer"])
            graph.run_sync({name: typed[name] for name in fields if name in typed}, up_to=["answer"])

        They are the graph inputs that the named nodes and every node they read take, one with a default too. A value
        for each that is ``required`` is enough for ``with_inputs(..., up_to=)``. What only a node switched off takes
        isn't here, except for the series it runs per item of. Nor is what only a part of a subgraph takes that no
        named node reads.

        It calls no node, and the graph may have problems. A node that can't be called takes the graph inputs its
        record names, and those that the nodes it reads take. For a subgraph node that is all of its inputs, whichever
        of its outputs are read. If such a node is switched off, it takes none. A graph input that ``inputs`` doesn't have, since no node that takes it compiled, isn't here either.

        Args:
            up_to: The ids of the nodes, as ``run.resume`` takes them. ``None`` means all of the graph, which gives
                what ``inputs`` does.

        Returns:
            The graph inputs, in the order ``inputs`` has them. The mapping is read-only, as ``inputs`` is.

        Raises:
            InvalidCallError: ``up_to`` isn't a list of ids (``invalid_argument``), or names a node this graph
                doesn't have (``node_not_in_graph``).
        """
        from conductor._internal.run import HowFar

        how_far = HowFar(self, up_to, function="graph.inputs_up_to")
        return MappingProxyType(
            {name: port for name, port in self.inputs.items() if how_far.needs(name)}
        )

    @functools.cached_property
    def outputs(self) -> Mapping[str, PortDescription]:
        """The graph outputs, by name: what a complete run gives (``run.outputs``).

        They come in the order ``inputs`` do: by the node behind each, in the order the nodes run in, and a node's own
        in the order it declares them. Two that read the same output go by name. ``run.outputs`` and its JSON have
        the same order.

        Each is described as the output of the node behind it, under the graph output's name. In the example,
        ``result`` is ``join``'s ``result``, a ``str``.

        An output may have no value on a run, which shows as ``None`` (``no_value.py`` has the rules). It may be
        ``None``: its type takes it, or its node is left out because an input that doesn't take ``None`` may get it. Or
        it may be skipped, when a run takes a branch that leaves it out.

        One that may be ``None`` is described as an output of type ``X | None`` is: it is ``"required": false`` with the
        ``default`` ``null``. One that may be skipped is ``"required": false`` with no ``default``, also when it may be
        ``None`` too, since a skip wins. The ``json_schema`` of both takes ``null``, which is how a run writes either.

        ``required`` and ``default`` are about the whole value. Where only an item of a list may be ``None`` or skipped,
        the list is required, and ``null`` is in the ``json_schema`` of its items.

        An output whose node is inside loops is described as a list (``is_series``), with one level per entry of
        ``loops``. If ``join`` were called once per document, ``result`` would have ``is_series`` true and the
        ``loops`` ``[{"node": "documents", "output": "result"}]``, a ``str`` per document. An output that's a ``Series`` itself adds one
        more, innermost level: the list it returns.

        A graph output whose node didn't compile isn't here. The graph's problems say why. Nor is one whose node is
        switched off. One read from a node downstream of it is here, and a run skips it.

        The mapping is read-only, since every caller shares it, ``describe()`` and a subgraph node that uses this
        graph included: copy it with ``dict(graph.outputs)`` to change it.
        """
        described: dict[str, PortDescription] = {}
        for name, port in self._outputs.items():
            node, output = self._node_returning(name)
            edge = node.edge_reading(output)
            loops = [series_place(loop, self._nodes) for loop in edge.loops]
            if loops and port.is_series:
                loops.append(series_place((edge.node, edge.output), self._nodes))
            whole = self._why_no_value[name][0]
            changed: dict[str, object] = {
                "is_series": bool(loops) or port.is_series,
                "loops": loops,
                "json_schema": dict(self._output_types[name].json_schema("serialization")),
                "required": not whole.skipped and not whole.none,
                "default": None if whole.none and not whole.skipped else MISSING,
            }
            described[name] = port.description.model_copy(update=changed)
        return MappingProxyType(described)

    @functools.cached_property
    def _why_no_value(self) -> dict[str, list[WhyNoValue]]:
        """Why each graph output may have no value on a run, by name.

        The first entry is about the whole value. When the node behind the output is inside loops, what is written is a
        list per loop, and the next entries are about an item of each, outermost first. The last is what one call of the
        node returns.
        """
        no_values = self._no_values(in_subgraph=False)
        found: dict[str, list[WhyNoValue]] = {}
        for name in self._outputs:
            node, output = self._node_returning(name)
            edge = node.edge_reading(output)
            whole, *inside = [
                no_values.output(*place, depth)
                for depth, place in enumerate((*edge.loops, (edge.node, edge.output)))
            ]
            # a list is skipped as a whole when every item is, whichever item it is
            skipped = whole.skipped or no_values.output(edge.node, edge.output, 0).skipped
            found[name] = [whole._replace(skipped=skipped), *inside]
        return found

    @functools.cached_property
    def _output_types(self) -> dict[str, Type]:
        """The type of each graph output's whole value, as a complete run writes it, by name (``type_written``)."""
        return {
            name: type_written(
                port, [bool(why.none or why.skipped) for why in self._why_no_value[name]]
            )
            for name, port in self._outputs.items()
        }

    @property
    def schemas(self) -> GraphSchemas:
        """One JSON schema of all the graph's inputs, and one of all its outputs.

        A host that offers the graph as a model's tool, or over HTTP, gives them as they are::

            {"name": "count_words", "parameters": graph.schemas.inputs_schema()}
        """
        return GraphSchemas(self)

    @functools.cached_property
    def asks(self) -> bool:
        """Whether any function node may stop to ask a person, in this graph or in a subgraph at any depth.

        A node says it may with ``asks=True``. A node switched off never asks, since it is never called. Only the
        nodes that compiled are read, so it is certain only for a graph with no problems.
        """
        return any(node.asks for node in self._nodes.values() if not node.off)

    @functools.cached_property
    def node_count(self) -> int:
        """How many function nodes the graph comes to, those inside its subgraphs at any depth too.

        A small record can be a huge graph: 17 graphs inside one another, each using the next one twice,
        come to 131,072 nodes. The first run lays every one of them out, and so does ``inputs_up_to``. So a host that
        takes graphs from people reads the count first, and sets a limit of its own::

            if graph.node_count > 10_000:
                ...  # tell the person the graph is too big

        Reading it lays nothing out, so it is quick however big the graph is.

        A subgraph node counts as the nodes inside it, each time the subgraph is used, and not itself. A node switched
        off counts. A node that didn't compile, which ``describe()`` shows with ``found`` false, counts as one. A node
        whose subgraph has problems is such a node, since no run lays out what is inside it.

        It doesn't say how many calls a run makes: a node called once per item is one node.
        """
        return sum(
            node.inner.node_count if isinstance(node, CompiledSubgraphNode) else 1
            for node in map(self._nodes.get, self.record.nodes)
        )

    def describe(self) -> GraphDescription:
        """Returns the graph as an editor draws it.

        Every node of the record is in it, with its inputs and outputs, and whether it's called once or once per
        item. The nodes come in the order they run in, as in ``run.progress.nodes``: each after the nodes it reads
        from, by id where that leaves a choice. Each node lists its own problems, and the description's ``problems``
        lists all of them.

        A node with a problem is still described with its inputs and outputs. An input that gets no value because
        of a problem has the source ``missing``.

        Only a node that couldn't be compiled at all has ``found`` false, and no inputs or outputs. Its problems say
        why. The reasons are listed in ``python -m conductor.about compiling``.

        Each node's ``deprecated`` is that of the version its record names, which need not be the newest. A node
        that didn't compile has it too, when its definition was found at that version, as an old release of a
        subgraph whose graph no longer compiles.

        A subgraph node is one node, with its subgraph's inputs and outputs. A problem inside the subgraph is in
        the subgraph's own graph. The subgraph node has one ``subgraph_has_problems``, whose message has the line that
        lists them.
        """
        problems_of: dict[
            Loc, list[Problem]
        ] = {}  # keyed by the first part of each problem's loc, its node's id
        for graph_problem in self.problems:
            problems_of.setdefault(graph_problem.loc[:1], []).append(graph_problem)
        nodes: dict[str, GraphNodeDescription] = {}
        for node_id, definition in self._definitions.items():
            node_record = self.record.nodes[node_id]
            own = problems_of.get((node_id,), [])
            compiled_node = self._nodes.get(node_id)
            deprecated = None if definition is None else definition.deprecated
            if compiled_node is None:
                nodes[node_id] = GraphNodeDescription(
                    node=node_record.node,
                    version=node_record.version,
                    deprecated=deprecated,
                    found=False,
                    problems=own,
                )
                continue
            nodes[node_id] = GraphNodeDescription(
                node=node_record.node,
                version=node_record.version,
                deprecated=deprecated,
                found=True,
                problems=own,
                per_item_of=innermost_series(compiled_node.loops, self._nodes),
                inputs={
                    name: NodeInputDescription(
                        port=node_input.port.description,
                        source=input_source_of(compiled_node.loops, node_input, self._nodes),
                    )
                    for name, node_input in compiled_node.inputs.items()
                },
                outputs=compiled_node.described_outputs(),
            )
        return GraphDescription(
            nodes=nodes,
            inputs=dict(self.inputs),
            outputs=dict(self.outputs),
            problems=list(self.problems),
        )

    def values_of[V](
        self, cls: type[V], *, inputs: Mapping[str, object] | None = None
    ) -> Iterator[tuple[tuple[str, ...], V]]:
        """Yields every value of the class ``cls`` that the graph sets, with the place it is set.

        A host finds its own types in a stored graph with it, such as every ``DocumentReference`` a graph reads::

            for loc, document in graph.values_of(DocumentReference):
                ...  # loc is ("read", "document"), or ("inputs", "picked") for a graph input's default

        That can tell the person who edits the graph early that they may not read one. It isn't an access check: that
        is in the node that opens the document, with the run's context saying who asks, since a walk over a graph
        can't find every way a value reaches a node.

        A value is found if ``isinstance(value, cls)``, wherever it is inside what the graph sets: in a list, a
        tuple, a dict's values (not its keys), or a field of a pydantic model or a dataclass. The graph sets:

        - each constant the record gives a node's input, at ``(node_id, input)``. An input a
          ``compute_added_inputs`` hook adds counts too.
        - each graph input's default, at ``("inputs", name)``. With ``inputs``, a graph input the caller gives has
          the caller's value there instead.
        - the same inside each subgraph node, at any depth, with the subgraph node's id in front:
          ``("embed", "read", "document")``, or ``("embed", "inputs", "picked")`` for a default of the subgraph's
          graph input that the node's own input doesn't set.

        A place of length 2 is the graph's own, ``(node_id, input)`` or ``("inputs", name)``. A place inside a
        subgraph is longer, since the subgraph node's id comes first.

        A constant's place is the one a problem with it names: a constant a node's input refuses is
        ``invalid_value`` at ``(node_id, input)``, in the subgraph's own graph for one inside a subgraph, and a caller's value is refused at ``("inputs", name)``. A graph
        input's default has no such problem place of its own: a default its type refuses is named at the first input
        that takes it.

        Every value found is yielded, so two equal values at one place are yielded twice; collect them into a set
        to have each once. They come in the record's order: the graph inputs, then each node, with its constants
        and then what its subgraph sets. Each value is a copy, so changing it changes nothing in the graph.

        Values are found as compiling typed them, and compiling doesn't guess a type. So a constant given to an
        input whose compiled type takes any value stays, at least in part, the JSON the record holds: a ``dict``,
        not the model a later node reads it as. That is an input of ``Any`` or ``dict[str, Any]``, a model that
        allows extra fields, or ``value: T`` where nothing binds ``T``. Such an input's port in
        ``graph.describe()`` has ``takes_any`` true, but a node inside a subgraph isn't in that description.
        ``values_of(object)`` yields those plain values too, and a host may try to read each as its class. A default
        the node's function declares is the node's, not the graph's, so it isn't yielded. Nor is a value inside a
        table, since a table's columns can't be a host's class, though a node may take it out and an edge read it as
        one. Nor is a value a node makes as it runs. Only nodes that compiled are read.

        It reads what the graph compiled, and never compiles again. It is a generator, so a host that stops at the
        first value found walks no further.

        Args:
            cls: The class to find. A subclass counts, as with ``isinstance``.
            inputs: The graph inputs a caller gives a run, checked as ``graph.with_inputs`` checks them. Leave it
                out to read the graph's defaults alone.

        Returns:
            Each place, as a tuple of names, and a value found there.

        Raises:
            InvalidCallError: Only with ``inputs``, as ``graph.with_inputs`` raises it: the graph's problems, or
                every fault in the inputs.
        """
        if inputs is None:
            graph_inputs = {
                name: port.default
                for name, port in self._inputs.items()
                if port.default is not REQUIRED
            }
        elif self.problems:
            raise InvalidCallError(self.problems)
        else:
            graph_inputs = self._inputs_validator(inputs)
        return self._values_set(cls, (), graph_inputs)

    def _values_set[V](
        self, cls: type[V], path: tuple[str, ...], graph_inputs: Mapping[str, Any]
    ) -> Iterator[tuple[tuple[str, ...], V]]:
        """Yields every value of ``cls`` this graph sets, as ``values_of`` says, with ``path`` in front of each place.

        Args:
            cls: The class to find.
            path: The ids of the subgraph nodes this graph is inside, outermost first.
            graph_inputs: The value of each graph input that gets one from this graph, by name: a default, or a
                caller's value. A subgraph's graph input that its node's input sets isn't here.
        """
        for name in self.record.inputs:
            if name in graph_inputs:
                yield from _found_in(cls, (*path, "inputs", name), graph_inputs[name])
        for node_id, node_record in self.record.nodes.items():
            # a node that didn't compile sets nothing
            if (node := self._nodes.get(node_id)) is None:
                continue
            for name, entry in node_record.inputs.items():
                compiled = node.inputs.get(name)
                if isinstance(entry, ConstantEntry) and isinstance(compiled, ConstantInput):
                    yield from _found_in(cls, (*path, node_id, name), compiled.value)
            if isinstance(node, CompiledSubgraphNode):
                # an input the record leaves unset is a ConstantInput of the subgraph's own default
                defaults = {
                    name: compiled.value
                    for name, compiled in node.inputs.items()
                    if name not in node_record.inputs and isinstance(compiled, ConstantInput)
                }
                yield from node.inner._values_set(cls, (*path, node_id), defaults)

    # -- what a subgraph node that uses this graph needs ------------------------

    @functools.cached_property
    def _nesting(self) -> int:
        """How many subgraphs are inside one another in this graph, at the deepest: 0 for a graph with none."""
        return max(
            (
                node.inner._nesting + 1
                for node in self._nodes.values()
                if isinstance(node, CompiledSubgraphNode)
            ),
            default=0,
        )

    @functools.cached_property
    def _no_values_as_subgraph(self) -> NoValues:
        """Where this graph may have no value when it is used as a subgraph, whose inputs may get none.

        It is worked out once, for every subgraph node that uses this graph, and only when a graph around it is asked
        for its ``outputs``.
        """
        return self._no_values(in_subgraph=True)

    def _no_values(self, *, in_subgraph: bool) -> NoValues:
        """Works out where this graph may have no value, when it is run, or when it is used as a subgraph."""
        return NoValues(
            self._nodes,
            {
                name: WhyNoValue.of_graph_input(port, in_subgraph=in_subgraph)
                for name, port in self._inputs.items()
            },
        )

    def _node_returning(self, output: str) -> tuple[CompiledNode, str]:
        """Returns the node that returns the graph output ``output``, and that output's name on the node.

        If the record declares the graph output ``loud`` as ``shout.result``, this returns the node ``shout`` and
        ``"result"``. The node may be a subgraph node. Then its own graph knows which node inside returns it.
        """
        source = self.record.outputs[output]
        return self._nodes[source.node], source.output

    def _edge_reading(self, output: str) -> Edge:
        """Returns the edge that reads the whole of the graph output ``output``.

        It's the ``edge_reading`` of the node behind the graph output, so its ``node`` names the function node that
        returns the value, from this graph.
        """
        node, name = self._node_returning(output)
        return node.edge_reading(name)

    # -- what a run uses --------------------------------------------------------

    @functools.cached_property
    def fingerprint(self) -> str:
        """A short hash of the graph's shape.

        It covers the graph record without its labels (``GraphRecord.without_labels``), and the fingerprint of every
        subgraph used in it. Keys are sorted first. So a record that comes back from a JSON store with its keys in
        another order has the same fingerprint.

        A saved run stores the fingerprint. Loading a saved run into a graph with a different one is refused.

        The code of the nodes' functions isn't part of it. A run checks that per call instead, and reuses an
        earlier call's outcome only when the node's code is the same.

        It stays the same across the releases of one major version: a release that changes it is a major one.
        """
        own = self.record.model_dump(mode="json", exclude=LABELS)
        subgraph_fingerprints = {
            p.id: p.inner.fingerprint
            for p in self._nodes.values()
            if isinstance(p, CompiledSubgraphNode)
        }
        return json_hash([own, subgraph_fingerprints], 8)

    @functools.cached_property
    def _unfinished(self) -> Unfinished:
        """What the graph's problems stop: the nodes that can't be called, and the graph inputs with no type."""
        return Unfinished(self.record, self._definitions, self.problems, self._inputs)

    @functools.cached_property
    def _context_validator(self) -> ContextValidator:
        """The validator for the ``context=`` passed when a run starts or resumes.

        It's built once, from the registry's ``context_type`` and every function node that takes a context,
        including those inside subgraphs.
        """
        contexts = {
            path: context_parameter(node.compiled_node.definition)
            for path, node in self._blueprint.function_nodes.items()
        }
        return ContextValidator(
            self._context_type,
            [(path, context) for path, context in contexts.items() if context is not None],
        )

    @functools.cached_property
    def _inputs_validator(self) -> InputsValidator:
        """The validator for the graph inputs a caller gives. Built when the first run is made."""
        return InputsValidator(self._typed_inputs(), untyped=self._unfinished.untyped_inputs)

    def _typed_inputs(self) -> dict[str, Port]:
        """Returns the graph inputs that have a type, by name: all of ``_inputs``, unless the graph has a problem with
        one."""
        untyped = frozenset(self._unfinished.untyped_inputs)
        return {name: port for name, port in self._inputs.items() if name not in untyped}

    def _without_defaults(self, graph_inputs: Mapping[str, Any]) -> dict[str, Any]:
        """Returns the graph inputs whose value isn't the graph's own default, by name, for ``run.inputs``.

        A saved run writes the value of every graph input and not where it came from. So a default the caller left out
        and the same value given by the caller can't be told apart once a run is stored, and they aren't before either.

        Two values are the same when their JSON is, the keys of an object in any order: ``1``, ``1.0`` and ``True``
        are three values, and two tables are compared by their columns' names, types and cells. A value that can't be
        written as JSON, as one a node changed in place may be, is no default. Nor is the value of an input that has no
        type now, since its default isn't read then.

        Args:
            graph_inputs: The value of every graph input, by name, as a run holds them.
        """

        def is_default(name: str, value: Any) -> bool:
            port = self._inputs.get(name)
            if port is None or port.default is REQUIRED:
                return False
            try:
                given, default = port.whole.to_json(value), port.whole.to_json(port.default)
            except PydanticSerializationError:
                return False
            return canonical_json(given) == canonical_json(default)

        return {name: value for name, value in graph_inputs.items() if not is_default(name, value)}

    @functools.cached_property
    def _blueprint(self) -> RunBlueprint:
        """The run blueprint every run of this graph works from. Built when it is first needed, and kept.

        The first run made or read needs it, and so does ``inputs_up_to``. If two threads need it at once, each may
        build a blueprint. They're equal, and one is kept.
        """
        from conductor._internal.run import RunBlueprint

        return RunBlueprint.of(self)

    @functools.cached_property
    def _codec(self) -> RunCodec:
        """What converts this graph's runs to and from JSON.

        Built the first time a run is saved or loaded, and kept.
        """
        from conductor._internal.run import codec_of

        return codec_of(self)

    # -- what a host calls to run it ---------------------------------------------

    def answers_as_json(self, answers: Mapping[str, object]) -> dict[str, JsonValue]:
        """Turns the answers a host queues for a run of this graph into the JSON data the run will be given.

        A server can't give a running run an answer, so it queues it as JSON until the run stops. Each answer
        becomes the JSON data ``run.with_answers`` reads it from: a ``date`` its ISO text, a dataclass or a model a
        mapping of its fields, and a table its columns, each with the type of its cells. The node a waiting id names is looked up in
        the graph, whether its call waits yet or not, and ``SKIPPED`` is read as the run reads it: a branch not
        chosen is left out, and ``SKIPPED`` on an output that isn't a branch is refused at its question. So a
        queued answer reads back as the answer itself. What JSON can't write is refused as a whole, since the
        call's question isn't read here (``run.with_answers`` refuses the same value at its question). What depends
        on the question, such as an answer of the wrong type, is checked when the run is given the data.

        Args:
            answers: Answers by waiting id, as ``run.with_answers`` takes them.

        Returns:
            The answers by waiting id, as the run is to be given them. For example ``{"approve~3fa2c0d1":
            "2026-11-15"}`` for an answer of ``date(2026, 11, 15)``.

        Raises:
            InvalidCallError: The graph's own problems, if it has any, before any answer is read. Then
                ``invalid_argument`` if a waiting id isn't text, with every such key in ``ctx.errors``. Else every
                refusal at once, each at the call its waiting id names: ``SKIPPED`` on an output that isn't a branch,
                refused as ``run.with_answers`` refuses it, and ``invalid_answer`` for an answer JSON can't write,
                such as a ``str`` with a lone surrogate, or a table its question's type refuses. An id that names no node of the graph has its
                answer written as JSON as it is, and the run refuses it as ``not_waiting``.
        """
        if self.problems:
            raise InvalidCallError(self.problems)
        # run/ imports graph/, so it is imported here
        from conductor._internal.run import WaitingIdValidator

        parts = WaitingIdValidator(
            function="graph.answers_as_json", argument="answers", keyed=True
        )(answers)
        problems: list[Problem] = []
        queued: dict[str, JsonValue] = {}
        for waiting_id, answer in answers.items():
            loc, node_path, _, _ = parts[waiting_id]
            # None when the id names a subgraph, a node the graph doesn't have, or no node at all
            node = self._blueprint.function_nodes.get(node_path)
            try:
                queued[waiting_id] = AnswerAsJsonValidator(
                    node.compiled_node.outputs if node is not None else None,
                    loc=loc,
                    waiting_id=waiting_id,
                )(answer)
            except InvalidCallError as refused:
                problems.extend(refused.problems)
        if problems:
            raise InvalidCallError(problems)
        return queued

    def with_inputs(
        self,
        inputs: Mapping[str, object] = MappingProxyType({}),
        *,
        max_items: int | None = None,
        previous: Run[Any] | None = None,
        forget: Collection[str] = (),
        up_to: Collection[str] | None = None,
    ) -> Run[C]:
        """Returns a run with the caller's inputs checked, but not started. ``run.resume()`` starts it.

        ``up_to=["answer"]`` says how far the run is to go now, so only what the node ``answer`` needs is asked for. The
        graph may have problems elsewhere, and an input that only other nodes take may be missing. The run doesn't keep
        ``up_to``: say it again where the run goes on, as in ``run.resume(up_to=["answer"])``.

        Args:
            inputs: The graph's inputs by name, as one mapping (see ``graph.inputs``).
            max_items: The most items any one ``Series`` that a node loops over may have. Past that, the run stops.
            previous: An earlier run of this graph, or of an older version of it, to reuse work from, as
                ``run.again`` does. Its inputs aren't taken over: give them too, as ``previous.inputs``. A node isn't
                called again where it gets the same arguments it got there, as long as its id, version, code, ports
                and loops are the same. So after an edit, only the nodes the edit changed, and what they feed, run
                again.
            forget: The ids of the nodes whose outcomes in ``previous`` aren't reused, as a list, a tuple or a set.
                They are called again though nothing changed, such as to check access again. A subgraph node's id means
                every node inside it, and ``"round/notes"``, a path as in ``run.progress.nodes``, only the node
                ``notes`` inside ``round``. A node downstream that then gets the same arguments as before is still
                reused. Without ``previous`` there is nothing to forget, and only the ids are checked.
            up_to: The ids of the nodes the run is to go up to, as ``run.resume`` takes them. ``None`` means all of the
                graph, which must then have no problems and a value for every required input.

        Returns:
            The run, with the status ``ready``.

        Raises:
            InvalidCallError: The graph has problems, or with ``up_to``, those nodes or the ones they read do. Or
                ``max_items`` isn't a whole number of at least 1 (``invalid_limit``). Or ``inputs`` isn't a
                mapping, or ``forget`` or ``up_to`` a list of ids (``invalid_argument``), or names a node this graph doesn't have
                (``node_not_in_graph``). Or an input is missing, unknown or not of its type. Every fault in the inputs
                is listed.
        """
        from conductor._internal.run import HowFar, NodeIdsValidator, make_run

        how_far = HowFar(self, up_to, function="graph.with_inputs")
        how_far.check_problems()
        limits = LimitsValidator()({"max_items": max_items})
        forgotten = NodeIdsValidator(
            self._blueprint.nodes, function="graph.with_inputs", argument="forget"
        )(forget)
        given = self._inputs_validator(inputs, needs=how_far.needs)
        return make_run(self, given, limits["max_items"], previous, forgotten)

    async def run(
        self,
        inputs: Mapping[str, object] = MappingProxyType({}),
        *,
        max_items: int | None = None,
        previous: Run[Any] | None = None,
        forget: Collection[str] = (),
        context: C | None = None,
        timeout: float | None = None,
        cancel: AsyncioEvent | ThreadEvent | None = None,
        up_to: Collection[str] | None = None,
    ) -> Run[C]:
        """Runs the graph with these inputs until it's done, waits for a person, fails or stops.

        It is awaited: ``run = await graph.run(inputs, context=...)``. In plain code, such as a script or a test,
        ``graph.run_sync(...)`` does the same.

        It is ``graph.with_inputs(...)`` and then ``await run.resume(...)``, and takes every argument of both.
        """
        from conductor._internal.run import HowFar

        # both calls below take the ids, and an iterator can be read only once
        up_to = HowFar(self, up_to, function="graph.with_inputs").up_to
        run = self.with_inputs(
            inputs, max_items=max_items, previous=previous, forget=forget, up_to=up_to
        )
        return await run.resume(
            context=context,
            timeout=timeout,
            cancel=cancel,
            up_to=up_to,
        )

    def run_sync(
        self,
        inputs: Mapping[str, object] = MappingProxyType({}),
        *,
        max_items: int | None = None,
        previous: Run[Any] | None = None,
        forget: Collection[str] = (),
        context: C | None = None,
        timeout: float | None = None,
        cancel: AsyncioEvent | ThreadEvent | None = None,
        up_to: Collection[str] | None = None,
    ) -> Run[C]:
        """Does what ``run`` does, called plainly: ``run = graph.run_sync(inputs, context=...)``.

        It is for a script, a test or a notebook: ``graph.with_inputs(...)`` and then ``run.resume_sync(...)``, which says
        which event loop an ``async def`` node is called on then.
        """
        from conductor._internal.run import HowFar

        # both calls below take the ids, and an iterator can be read only once
        up_to = HowFar(self, up_to, function="graph.with_inputs").up_to
        return self.with_inputs(
            inputs, max_items=max_items, previous=previous, forget=forget, up_to=up_to
        ).resume_sync(
            context=context,
            timeout=timeout,
            cancel=cancel,
            up_to=up_to,
        )

    def stream(
        self,
        inputs: Mapping[str, object] = MappingProxyType({}),
        *,
        max_items: int | None = None,
        previous: Run[Any] | None = None,
        forget: Collection[str] = (),
        context: C | None = None,
        timeout: float | None = None,
        cancel: AsyncioEvent | ThreadEvent | None = None,
        up_to: Collection[str] | None = None,
        hand_back: AsyncioEvent | ThreadEvent | None = None,
        checkpoint_every: float | None = None,
    ) -> AsyncGenerator[Event]:
        """Runs the graph with these inputs, and yields an event for each thing that happens.

        Use it as ``async for event in graph.stream({"text": "a"}): ...``. It is ``graph.with_inputs(...)`` and then
        ``run.stream(...)``, and takes every argument of both. What either refuses is raised at this call, before any
        event.
        """
        from conductor._internal.run import HowFar

        # both calls below take the ids, and an iterator can be read only once
        up_to = HowFar(self, up_to, function="graph.with_inputs").up_to
        return self.with_inputs(
            inputs, max_items=max_items, previous=previous, forget=forget, up_to=up_to
        ).stream(
            context=context,
            timeout=timeout,
            cancel=cancel,
            up_to=up_to,
            hand_back=hand_back,
            checkpoint_every=checkpoint_every,
        )


def _found_in[V](
    cls: type[V], loc: tuple[str, ...], value: Any
) -> Iterator[tuple[tuple[str, ...], V]]:
    """Yields ``loc`` and a copy of each value of ``cls`` in ``value`` or inside it (``value_parts``), in order."""
    for part in value_parts(value):
        if isinstance(part, cls):
            yield loc, own_copy(part)
