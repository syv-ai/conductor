"""Compiling a graph record into a ``Graph``.

Compiling does two jobs. It checks every node and edge against the node definitions. And it works out, once for
every run, how the graph runs: the order of the nodes, where each input gets its value, and which loops each node is
in. A loop here means a node called once for each item of a list.

The example graph used in this file::

    lines(text: str) -> Series[str]            # called once; returns ["a", "b"]
    shout(line: str, mark: str = "!") -> str   # wired to lines.result: called once per line
    join(texts: Series[str]) -> str            # wired to shout.result: called once, with ["A!", "B!"]

``Graph.compile`` puts the nodes in the order ``lines``, ``shout``, ``join``, and gives every input a compiled
input (see ``input.py``). ``lines.text`` is a graph input, ``shout.mark`` is the constant ``"!"``, and
``shout.line`` and ``join.texts`` get their values through edges.

Compiling never raises for a wrong graph. Each fault becomes a ``Problem`` in the graph's ``problems``, naming the
node and input it's on, and the nodes it stops can't be called (``unfinished.py``).

The ``Compiler`` here walks one record and keeps what it has found so far: the nodes compiled, the graph inputs they
take and the problems. ``compile_record`` in ``subgraphs.py`` makes one for the record and one for each subgraph in it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Literal, TypeVar, assert_never

from pydantic import MISSING, JsonValue

from conductor._internal.base import REQUIRED, NodePath, Source, annotated, place_text, union_of
from conductor._internal.node import (
    FunctionDefinition,
    Hook,
    NodeDefinition,
    SubgraphDefinition,
    context_parameter,
    graph_as_code,
    input_ports,
)
from conductor._internal.port import Port, PortTitles
from conductor._internal.problem import InvalidCallError, Problem, compile_problems
from conductor._internal.record import (
    PORT_LABELS,
    ConstantEntry,
    GraphInputEntry,
    GraphInputRecord,
    GraphOutputRecord,
    GraphRecord,
    NodeRecord,
    SourcesEntry,
    graph_inputs_taken,
)
from conductor._internal.types import Param, choice_key

from .branches import conflicting_edges, required_by_input, required_for
from .edge_types import (
    alike_unions,
    bind_ports,
    bound_by_edges,
    collects_and_expected_type,
    field_type,
    first_mismatch,
    taken_apart,
)
from .input import (
    CollectingInput,
    ConstantInput,
    Edge,
    EdgeInput,
    GraphInput,
    Input,
    MissingInput,
)
from .loops import node_loops
from .node import (
    CompiledFunctionNode,
    CompiledNode,
    CompiledSubgraphNode,
    RequiredBranch,
    RequiredGraphInput,
)
from .order import node_order
from .type import Definitions, Graph
from .validator import ConstantValidator

#: The most subgraphs that may be inside one another in a graph. What reads a graph calls itself once per subgraph it
#: goes into, up to four Python calls for each. So 50 take 200 of the 1,000 calls Python allows inside one another, and
#: leave the rest to the host, such as a web server and its middleware.
MOST_NESTED = 50


@dataclass(frozen=True, slots=True)
class _InputPlans:
    """The compiled inputs of one node, and what follows from them.

    Attributes:
        inputs: The compiled input of each input, by name.
        loops: The loops the node is in, outermost first. In the example, ``shout`` is in the loop over
            ``lines.result``.
        required: What each input needs to have a value, by name: branches taken upstream, and graph inputs.
        bound: The type each type variable (like ``T``) of the node's inputs gets from the edges into the node.
            ``None`` for a node with no type variables, which is nearly every node.
    """

    inputs: dict[str, Input]
    loops: tuple[tuple[NodePath, str], ...]
    required: Mapping[str, frozenset[RequiredBranch | RequiredGraphInput]]
    bound: Mapping[TypeVar, Any] | None


class Compiler:
    """Compiles one graph record, which ``RecordValidator`` has read.

    It compiles the nodes one at a time, each after the nodes it reads from, and keeps what it has found so far. A
    subgraph used as a node is compiled by a ``Compiler`` of its own, before this one (``compile_record``).

    Attributes:
        definitions: The registry. It gives the newest version of each node definition by id, and the class of the
            run's context (``context_type``) that each node's ``Context[X]`` is checked against.
        compiled_subgraphs: The graph of each subgraph compiled so far, by its id and version, one with problems too.
            Every compiler in one ``Graph.compile`` call shares it.
        circles: Each subgraph that contains itself, by its id and version, with the id of the node in it that leads
            back. Every compiler shares it too, and none of these is in ``compiled_subgraphs``.
        in_subgraph: Whether the record is a subgraph's, whose graph inputs may get no value from the node that uses it.
        problems: The problems found so far.
        resolved: The definition each node of the record names, at its version, by node id. A node whose definition
            is found is here even if it then fails to compile.
        subgraphs: The subgraph each node of the record that uses one names, by node id.
        not_resolved: The problem of each node whose definition isn't found, by node id.
        order: The id of every node of the record, in the order they are compiled and run in, once it is compiled.
        nodes: Each node compiled so far, by id.
        taken_by: Each graph input found so far, by name, in the order found, with each input that takes it and
            agrees with the first: its node's id and its port. The first port gives the graph input its type.
        used_two_ways: The graph inputs that two inputs take with a type or widget that disagree.
        record: The graph record being compiled.
        position: Each node's index among the record's node ids, sorted. It breaks ties in the order of the nodes.
        inputs: The graph inputs the record offers, by name, once it is compiled.
        outputs: The graph outputs the record offers, by name, once it is compiled.
    """

    def __init__(
        self,
        record: GraphRecord,
        definitions: Definitions[Any],
        compiled_subgraphs: Mapping[tuple[str, int], Graph[Any]],
        circles: Mapping[tuple[str, int], str],
        *,
        in_subgraph: bool,
    ) -> None:
        self.record, self.definitions = record, definitions
        self.compiled_subgraphs, self.circles = compiled_subgraphs, circles
        self.in_subgraph = in_subgraph
        self.problems: list[Problem] = []
        self.resolved: dict[str, NodeDefinition] = {}
        self.not_resolved: dict[str, Problem] = {}
        for node_id, node_record in record.nodes.items():
            match self._resolve(node_id, node_record):
                case Problem() as problem:
                    self.not_resolved[node_id] = problem
                case definition:
                    self.resolved[node_id] = definition
        self.subgraphs = {
            node_id: definition
            for node_id, definition in self.resolved.items()
            if isinstance(definition, SubgraphDefinition)
        }
        self.order: list[str] = []
        self.nodes: dict[str, CompiledNode] = {}
        self.taken_by: dict[str, list[tuple[str, Port]]] = {}
        self.used_two_ways: set[str] = set()
        self.inputs: dict[str, Port] = {}
        self.outputs: dict[str, Port] = {}
        # the record doesn't order its nodes, so ties go by id
        self.position = {node_id: i for i, node_id in enumerate(sorted(record.nodes))}

    def compile(self) -> Graph[Any]:
        """Compiles the record, once each subgraph it names is compiled, and returns the graph.

        A wrong record doesn't raise. What is wrong goes in ``problems``, and every node whose inputs and outputs could
        be worked out goes in ``nodes``. A node whose definition isn't found, or whose hook failed, is left out.
        """
        edges_into = {node_id: _edges_into(self.record.nodes[node_id]) for node_id in self.position}
        self.order, cycles = node_order(self.position, edges_into)
        self.problems += cycles
        self.known = self._known_types()
        for node_id in self.order:
            node_record = self.record.nodes[node_id]
            match self.resolved.get(node_id):
                case FunctionDefinition() as function:
                    self._compile_function_node(node_id, node_record, function, edges_into[node_id])
                case SubgraphDefinition() as subgraph:
                    self._compile_subgraph_node(node_id, node_record, subgraph, edges_into[node_id])
                case None:
                    self.problems.append(self.not_resolved[node_id])
        self.inputs = self._graph_inputs()
        self._graph_inputs_not_used()
        self.outputs = self._graph_outputs()
        return Graph(
            self.record,
            self.problems,
            self.nodes,
            self.inputs,
            self.outputs,
            self.definitions.context_type,
            self.definitions._event_validator,
            {node_id: self.resolved.get(node_id) for node_id in self.order},
        )

    def _known_types(self) -> dict[str, Type]:
        """Prototype: the type of each graph input that the types its takers declare say, before any edge binds."""
        asked: dict[str, list[Type]] = {}
        for node_id in self.order:
            node_record = self.record.nodes[node_id]
            match self.resolved.get(node_id):
                case FunctionDefinition() as function:
                    ports = dict(input_ports(function))
                    if function.compute_added_inputs is not None:
                        kept = len(self.problems)
                        constants = self._constant_inputs(node_id, node_record, ports)
                        ports |= self._hook(node_id, function.compute_added_inputs, ports, constants) or {}
                        del self.problems[kept:]
                case SubgraphDefinition() as subgraph if (subgraph.id, subgraph.version) in self.compiled_subgraphs:
                    ports = dict(self.compiled_subgraphs[subgraph.id, subgraph.version]._inputs)
                case _:
                    continue
            for name, entry in node_record.inputs.items():
                if isinstance(entry, GraphInputEntry) and name in ports and not ports[name].param.constant_only:
                    asked.setdefault(entry.graph_input, []).append(ports[name].whole)
        known = {}
        for name, types in asked.items():
            found = narrowest(types)
            if found is not None and not any(t.variables and t.closed == found.closed for t in types):
                known[name] = found
        return known

    def _graph_inputs(self) -> dict[str, Port]:
        """Returns each graph input the nodes take, by name, in the order found, as the port a caller gives.

        Its type is that of the first input that takes it, and its default is the record's, converted by that type,
        once every input that takes it is known. So a type two inputs disagree on is always
        ``graph_input_used_two_ways``, whichever order the nodes are compiled in, and its default is then not read.
        A default the type refuses is ``invalid_value`` at the first input, and the graph input is required.

        A graph input that only nodes switched off take is checked the same way, but isn't returned, since the
        record doesn't offer it (``GraphRecord.inputs_offered``).
        """
        ports: dict[str, Port] = {}
        offered = self.record.inputs_offered
        for name, takers in self.taken_by.items():
            found = narrowest([port.whole for _, port in takers])
            if found is None:
                self.used_two_ways.add(name)
                refused_at = next((t for t in takers[1:] if narrowest([takers[0][1].whole, t[1].whole]) is None), takers[-1])
                self.problems.append(compile_problems.graph_input_used_two_ways(refused_at[0], refused_at[1].name, graph_input=name))
            else:
                takers = sorted(takers, key=lambda t: t[1].whole.hint != found.hint)
            node_id, port = takers[0]
            default, declared = REQUIRED, self.record.inputs[name].default
            if declared is not MISSING and name not in self.used_two_ways:
                try:
                    default = ConstantValidator(node_id, port)(declared)
                except InvalidCallError as refused:
                    self.problems += refused.problems
            if name in offered:
                ports[name] = _graph_port(
                    name, [taker for _, taker in takers], default, offered[name]
                )
        return ports

    def _graph_inputs_not_used(self) -> None:
        """Adds ``graph_input_not_used`` for each graph input the record declares and no entry names.

        Its type is that of the inputs it feeds, so a graph input that feeds none has no type a caller could give a
        value of. An entry of a node that didn't compile still names its graph input.
        """
        for name in sorted(
            self.record.inputs.keys() - graph_inputs_taken(self.record.nodes.values())
        ):
            self.problems.append(compile_problems.graph_input_not_used(graph_input=name))

    def _graph_outputs(self) -> dict[str, Port]:
        """Returns each graph output whose node compiled, by name, as the port of the node output behind it.

        They come in the order the graph inputs do: by node, in the order the nodes run in, and then as the node
        declares its outputs. Two that read the same output go by name.

        The port is the node output's, under the graph output's name, with no default. So a graph output read from
        a branch is never a branch of a subgraph node that uses this graph: a branch is a function node's output.

        A graph output that names a node the record doesn't have gets the problem ``graph_output_names_missing_node``,
        and one that names an output its node doesn't have gets ``graph_output_not_found``. Neither is on any node.
        One whose node didn't compile is left out with no problem of its own, since that node already has a problem
        saying why. One whose node is switched off is checked the same way, but isn't returned, since the record
        doesn't offer it (``GraphRecord.outputs_offered``).
        """
        ports: dict[str, Port] = {}
        offered = self.record.outputs_offered
        in_order = [
            (node_id, output) for node_id, node in self.nodes.items() for output in node.outputs
        ]
        places = {place: index for index, place in enumerate(in_order)}

        def place_of(name: str) -> tuple[int, str]:
            source = self.record.outputs[name]
            # one that names no output of a compiled node comes last
            return places.get((source.node, source.output), len(places)), name

        for name in sorted(self.record.outputs, key=place_of):
            source = self.record.outputs[name]
            node = self.nodes.get(source.node)
            if node is not None and source.output in node.outputs:
                if name in offered:
                    ports[name] = _graph_port(name, [node.outputs[source.output]], REQUIRED, source)
                continue
            if node is None and source.node in self.record.nodes:
                continue  # the node didn't compile, and has a problem saying why
            named = place_text((source.node,), source.output)
            if node is None:
                self.problems.append(
                    compile_problems.graph_output_names_missing_node(
                        output=name, source=named, missing=source.node
                    )
                )
                continue
            self.problems.append(
                compile_problems.graph_output_not_found(
                    output=name,
                    source=named,
                )
            )
        return ports

    def _resolve(self, node_id: str, node_record: NodeRecord) -> NodeDefinition | Problem:
        """Returns the node definition that a node of the record names, at the record's version.

        Returns the problem when there's no such definition (``unknown_node``) or no such version
        (``unknown_version``).
        """
        try:
            newest = self.definitions[node_record.node]
        except KeyError:
            return compile_problems.unknown_node(
                node_id,
                node=node_record.node,
            )
        if node_record.version not in newest.versions:
            return compile_problems.unknown_version(
                node_id,
                node=node_record.node,
                version=node_record.version,
                newest=newest.version,
            )
        return newest.versions[node_record.version]

    # -- compiling a node -------------------------------------------------------

    def _compile_function_node(
        self,
        node_id: str,
        node_record: NodeRecord,
        definition: FunctionDefinition[..., Any],
        edges: Mapping[str, tuple[Source, ...]],
    ) -> None:
        """Compiles a node whose definition is a function, and adds it to ``nodes``.

        Its inputs are those its definition declares, plus any its ``compute_added_inputs`` hook adds. Each gets a
        compiled input. Its outputs are those its definition declares, or what its ``compute_outputs`` hook
        returns, given the types its edges carry.

        If a hook fails, the node is left out and the graph gets the problem. Every other node is added, even when
        some of its inputs have problems.
        """
        if (context := context_parameter(definition)) is not None and (
            unfit := context.fit(node_id, self.definitions.context_type)
        ) is not None:
            self.problems.append(unfit)
        ports = dict(input_ports(definition))
        constants = self._constant_inputs(node_id, node_record, ports)
        added: dict[str, Port] = {}
        if definition.compute_added_inputs is not None:
            made = self._hook(node_id, definition.compute_added_inputs, ports, constants)
            if made is None:
                return
            added = made
            ports.update(added)
            constants.update(self._constant_inputs(node_id, node_record, added))
        planned = self._plan_inputs(node_id, node_record, ports, constants, edges)
        bound = planned.bound
        outputs: dict[str, Port] | None = dict(definition.outputs)
        if bound is not None:
            outputs, refused = bind_ports(node_id, definition.outputs, bound)
            self.problems += [found for problems in refused.values() for found in problems]
        if definition.compute_outputs is not None:
            # an input with edges from several branches gets any one of their types
            arriving = {
                name: union_of(source.type.bare for source in node_input.sources)
                for name, node_input in planned.inputs.items()
                if node_input.sources
            } | {name: given.bare for name, given in self._given(node_record).items()}
            # compute_outputs runs once the edges have bound the type variables, so it reads what the node gets
            outputs = self._hook(
                node_id, definition.compute_outputs, ports, planned.inputs, arriving, tuple(added)
            )
        if outputs is not None:
            self.nodes[node_id] = CompiledFunctionNode(
                id=node_id,
                loops=planned.loops,
                inputs=planned.inputs,
                outputs=outputs,
                required=frozenset[RequiredBranch | RequiredGraphInput]().union(
                    *planned.required.values()
                ),
                off=node_record.off,
                definition=definition,
            )

    def _compile_subgraph_node(
        self,
        node_id: str,
        node_record: NodeRecord,
        definition: SubgraphDefinition,
        edges: Mapping[str, tuple[Source, ...]],
    ) -> None:
        """Compiles a node whose definition is a subgraph, and adds it to ``nodes``.

        Say the subgraph ``strip -> shout`` is used as the node ``loud``. The subgraph's record is compiled already,
        on its own. The node's inputs and outputs are the graph inputs and outputs that record declares, by name
        (``line`` and ``result``), so an edge reads ``loud.result``. Each output keeps the port the node inside
        declares.

        The compiled node works out the loops each output depends on itself (``edge_reading``), as it would if the
        subgraph's nodes were drawn in this graph. Its outputs are never branches, and each needs only
        what the inputs it reads inside need (``required_for``).

        A node whose subgraph can't be used is left out, with one problem saying why. There are three reasons:

        - The subgraph contains itself.
        - The subgraph's own graph has problems. Its inputs and outputs aren't known then.
        - The node would put more than ``MOST_NESTED`` subgraphs inside one another.
        """
        key = (definition.id, definition.version)
        if key in self.circles:
            self.problems.append(
                compile_problems.subgraph_contains_itself(
                    node_id,
                    node=definition.id,
                    version=definition.version,
                    through=self.circles[key],
                )
            )
            return
        inner = self.compiled_subgraphs[key]
        if inner.problems:
            self.problems.append(
                compile_problems.subgraph_has_problems(
                    node_id,
                    node=definition.id,
                    version=definition.version,
                    count=len(inner.problems),
                    graph=graph_as_code(definition),
                )
            )
            return
        if inner._nesting == MOST_NESTED:
            self.problems.append(
                compile_problems.subgraphs_nested_too_deep(
                    node_id, node=definition.id, limit=MOST_NESTED
                )
            )
            return
        ports = inner._inputs
        planned = self._plan_inputs(
            node_id, node_record, ports, self._constant_inputs(node_id, node_record, ports), edges
        )
        self.nodes[node_id] = CompiledSubgraphNode(
            id=node_id,
            loops=planned.loops,
            inputs=planned.inputs,
            outputs=inner._outputs,
            required_by_input=planned.required,
            required_by_loops=frozenset[RequiredBranch | RequiredGraphInput]().union(
                *(required_for(node, output, self.nodes) for node, output in planned.loops)
            ),
            off=node_record.off,
            definition=definition,
            inner=inner,
        )

    def _plan_inputs(
        self,
        node_id: str,
        node_record: NodeRecord,
        ports: Mapping[str, Port],
        constants: Mapping[str, ConstantInput | MissingInput],
        edges: Mapping[str, tuple[Source, ...]],
    ) -> _InputPlans:
        """Makes the compiled input of every input of a node, and works out which loops the node is in.

        In the example, ``shout.line`` gets one item of ``lines.result``, so ``shout`` is in the loop over
        ``lines.result``. A node is in the loops of the input that has the most. Every other input's loops must be
        the outermost of those, or the input gets ``series_not_nested``.

        It goes in four steps:

        1. Each input gets its compiled input. That's the one ``_constant_inputs`` made, with a constant typed by a
           type variable read again by the type the edges bound (``_bound_constant``), or else its default, its
           graph input (``_graph_input``) or its edges (``_edge_input``).
        2. Inputs whose edges can't be used together are refused (``conflicting_edges``).
        3. The node's loops are worked out from the inputs, and inputs the loops can't give a value are refused
           (``node_loops``).
        4. What each input left needs is worked out (``required_by_input``).

        A refused input gets ``MissingInput``, and the graph gets a problem saying why. The node is still kept, so
        an editor can draw it, but it can't be called.

        Step 3 needs the node's loops, which are known only once step 2 has left out the refused inputs.

        Args:
            node_id: The node's id.
            node_record: The node in the graph record.
            ports: The node's inputs, by name.
            constants: The compiled input that ``_constant_inputs`` made for each input it decides, by name.
            edges: For each input that edges lead to, by name, the outputs they come from (``_edges_into``).
        """
        for name in sorted(node_record.inputs.keys() - ports.keys()):
            self.problems.append(
                compile_problems.unknown_input(node_id, name, version=node_record.version)
            )
        # an input that takes only a constant is in constants, refused where edges lead to it, so it binds no type
        sources = {
            name: self._sources(node_id, name, edges[name])
            for name in ports
            if name in edges and name not in constants
        }
        bound = None
        refused_defaults: Mapping[str, list[Problem]] = {}
        if any(
            port.whole.variables for port in ports.values()
        ):  # bind the type variables, so the compiled node's ports have none left
            bound = bound_by_edges(ports, sources, self._given(node_record))
            self.problems += alike_unions(node_id, bound)
            ports, refused = bind_ports(node_id, ports, bound)
            refused_defaults = {
                name: problems
                for name, problems in refused.items()
                if name not in node_record.inputs
            }  # a declared default is used only where the record gives the input nothing
            self.problems += [
                problem for problems in refused_defaults.values() for problem in problems
            ]
            constants = {
                name: self._bound_constant(node_id, node_record, made, ports[name])
                for name, made in constants.items()
            }
        inputs: dict[str, Input] = {}
        for name, port in ports.items():
            match node_record.inputs.get(name):
                case ConstantEntry():
                    # _constant_inputs converted or refused every constant the record gives, by the bound type
                    inputs[name] = constants[name]
                case _ if name in constants:
                    # an input that takes only a constant, which _constant_inputs refused or found no value for
                    inputs[name] = constants[name]
                case None if name in refused_defaults:
                    inputs[name] = MissingInput(port)
                case None if port.default is REQUIRED:
                    # a node switched off reads no input, so it needs no value
                    if not node_record.off:
                        self.problems.append(compile_problems.input_has_no_value(node_id, name))
                    inputs[name] = MissingInput(port)
                case None:
                    inputs[name] = ConstantInput(port, port.default)
                case GraphInputEntry(graph_input=graph_input):
                    inputs[name] = self._graph_input(node_id, port, graph_input)
                case SourcesEntry():
                    inputs[name] = self._edge_input(node_id, port, sources[name])
                case unexpected:
                    assert_never(unexpected)
        conflicting, problems = conflicting_edges(node_id, inputs, self.nodes)
        self.problems += problems
        for name in conflicting:
            inputs[name] = MissingInput(inputs[name].port)
        loops, inputs, problems = node_loops(node_id, inputs)
        self.problems += problems
        needs = {
            name: required_by_input(each, self.nodes, in_subgraph=self.in_subgraph)
            for name, each in inputs.items()
        }
        return _InputPlans(inputs, loops, needs, bound)

    def _edge_input(self, node_id: str, port: Port, sources: list[Edge] | None) -> Input:
        """Returns the compiled input of ``port``, which the record wires edges to.

        This runs before the node's loops are known. A ``Series`` or ``Table`` input that turns out to get one value
        per call is refused later, by ``node_loops``.

        Args:
            node_id: The node.
            port: The input.
            sources: What the edges into the input carry. ``None`` when one of them can't be used, and the graph has
                the problem.
        """
        if sources is None:
            return MissingInput(port)
        collects, expected = collects_and_expected_type(port, sources)
        if (mismatch := first_mismatch(node_id, port, expected, sources)) is not None:
            self.problems.append(mismatch)
            return MissingInput(port)
        # a kept input's edges are all in the same loops
        loops = sources[0].loops_of_value
        if collects and loops:
            return CollectingInput(port, loops[-1], loops[:-1], tuple(sources))
        # one that collects gets one value per call, and is refused (node_loops)
        return EdgeInput(port, tuple(sources), loops)

    def _graph_input(self, node_id: str, port: Port, name: str) -> GraphInput | MissingInput:
        """Returns the compiled input of ``port`` on ``node_id``, whose value the caller gives as the graph input
        ``name``, and keeps each input that takes a graph input in ``taken_by``.

        The record declares the graph input, with its default if it has one. The first input that names it gives it
        its type. Its default is read once every input that takes it is known (``_graph_inputs``). A graph input the
        record doesn't declare is ``graph_input_not_declared``. The input's own declared default plays no part: a
        graph input the record declares with no default is required.

        Several inputs may name one graph input. Say ``strip.line`` and ``shout.line`` both name ``line``. Then a
        caller's ``line="a"`` is the value of both. For that to work, the inputs must agree:

        - They read the same type from their hints, limits, choices and validators included (one ``Type``).
        - A host edits them the same way (one widget, and both take only a constant or neither).

        If they don't agree, the graph gets ``graph_input_used_two_ways``, and the later input gets no value.
        ``int`` and ``Annotated[int, Param()]`` agree, and so do ``Annotated[int, Ge(0)]`` and
        ``Annotated[int, Param(ge=0)]``. So do ``int`` and ``Annotated[int, Param(title="Count")]``: a title or a
        description never stops a graph from compiling. The graph input shows the one they agree on, if any
        (``_graph_port``).
        """
        declared = self.record.inputs.get(name)
        if declared is None:
            self.problems.append(
                compile_problems.graph_input_not_declared(node_id, port.name, graph_input=name)
            )
            return MissingInput(port)
        takers = self.taken_by.setdefault(name, [])
        takers.append((node_id, port))
        return GraphInput(port, name)

    def _given(self, node_record: NodeRecord) -> dict[str, Type]:
        return {
            name: self.known[entry.graph_input]
            for name, entry in node_record.inputs.items()
            if isinstance(entry, GraphInputEntry) and entry.graph_input in self.known
        }

    def _constant_inputs(
        self, node_id: str, node_record: NodeRecord, ports: Mapping[str, Port]
    ) -> dict[str, ConstantInput | MissingInput]:
        """Returns the compiled input of each of ``ports`` that the record gives a constant, or that can't get one.

        A constant is converted by the input's type. Where the type refuses it, the graph gets ``invalid_value`` and
        the input gets a ``MissingInput``.

        This is also the one place that checks ``constant_only``, on an input that takes only a constant. If the
        record gives such an input an edge or a graph input, it gets ``input_takes_only_a_constant``. If it has no
        constant and no default, it gets ``input_has_no_value_constant_only``. Both get a ``MissingInput``, so a hook
        that reads the input isn't called.

        Every other input is left out. ``_plan_inputs`` gives it its default, its graph input or its edges, once the
        edges have bound its type variables.
        """
        constants: dict[str, ConstantInput | MissingInput] = {}
        for name, port in ports.items():
            match node_record.inputs.get(name):
                case None if port.needs_a_constant:
                    self.problems.append(
                        compile_problems.input_has_no_value_constant_only(node_id, name)
                    )
                    constants[name] = MissingInput(port)
                case SourcesEntry() | GraphInputEntry() as entry if port.param.constant_only:
                    given: Literal["sources", "graph_input"] = (
                        "sources" if isinstance(entry, SourcesEntry) else "graph_input"
                    )
                    self.problems.append(
                        compile_problems.input_takes_only_a_constant(node_id, name, given=given)
                    )
                    constants[name] = MissingInput(port)
                case ConstantEntry(constant=value):
                    constants[name] = self._constant_input(node_id, port, value)
                case _:
                    pass
        return constants

    def _bound_constant(
        self,
        node_id: str,
        node_record: NodeRecord,
        made: ConstantInput | MissingInput,
        port: Port,
    ) -> ConstantInput | MissingInput:
        """Returns ``made``, the compiled input ``_constant_inputs`` made, with its type variables bound in ``port``.

        A constant the record gives an input typed by a type variable is read again by the type the edges bound,
        as a graph input's default is. Where binding left the type as it was, the first read stands. In ``first(one: T, other: T)``, with ``one`` wired from a ``str`` output, the
        constant ``5`` for ``other`` is ``invalid_value``. Wired from a ``float``, the constant ``2`` becomes ``2.0``.
        """
        match made, node_record.inputs.get(port.name):
            case ConstantInput(port=unbound), ConstantEntry(constant=value) if (
                port.hint != unbound.hint
            ):
                return self._constant_input(node_id, port, value)
            case _:
                return replace(made, port=port)

    def _constant_input(
        self, node_id: str, port: Port, value: JsonValue
    ) -> ConstantInput | MissingInput:
        """Returns the compiled input of ``port`` for the constant ``value`` the record gives it.

        The constant is converted by the input's type. Where the type refuses it, the graph gets ``invalid_value``
        and the input gets a ``MissingInput``.
        """
        try:
            return ConstantInput(port, ConstantValidator(node_id, port)(value))
        except InvalidCallError as refused:
            self.problems += refused.problems
            return MissingInput(port)

    def _hook(
        self,
        node_id: str,
        hook: Hook,
        ports: Mapping[str, Port],
        inputs: Mapping[str, Input],
        arriving: Mapping[str, Any] = MappingProxyType({}),
        added: tuple[str, ...] = (),
    ) -> dict[str, Port] | None:
        """Calls one of a node's hooks, and returns the ports it gives, by name.

        Each input the hook reads gets the value of its compiled input, else its declared default. Returns ``None``,
        and adds a problem, when the hook fails or returns something that isn't a port per name. Returns ``None`` without
        calling it when an input it reads has no value, since a problem already says why.

        ``compute_added_inputs`` runs before the edges bind the node's type variables, so it gets what
        ``_constant_inputs`` made, read by the unbound types. ``compute_outputs`` runs after, so it gets every
        compiled input, read by the bound types, as the node will.

        Args:
            node_id: The node's id.
            hook: The hook.
            ports: The node's inputs, by name.
            inputs: The compiled inputs known so far, by name.
            arriving: The type the edges into each input carry, by input name.
            added: The inputs ``compute_added_inputs`` added.
        """
        values: dict[str, Any] = {}
        for name in hook.value_inputs:
            match inputs.get(name):
                case MissingInput():
                    return None
                case ConstantInput(value=value):
                    values[name] = value
                case None:
                    values[name] = ports[name].default
                case GraphInput() | EdgeInput() | CollectingInput():
                    # an input a hook reads takes only a constant, so _constant_inputs refused any other entry
                    raise AssertionError(f"the input {name!r} a hook reads got no constant")
        try:
            return hook.call(node_id, values, arriving, added)
        except InvalidCallError as failed:
            self.problems += failed.problems
            return None

    # -- edges ------------------------------------------------------------------

    def _sources(self, node_id: str, name: str, sources: tuple[Source, ...]) -> list[Edge] | None:
        """Returns what the edges from ``sources`` into one input carry.

        The edges are sorted by their nodes' order among the node ids, then by the order of each node's outputs, then
        by the field they read, with the whole output first.

        Returns:
            The edges, or ``None`` when one of them can't be used. That's when its node isn't in the graph record,
            or it names an output its node doesn't have (the graph gets the problem), or its node wasn't compiled
            (a problem of its own says why, or it's on a cycle and comes later).
        """
        edges: list[Edge] = []
        for source in sources:
            if source.node not in self.record.nodes:
                written = place_text((source.node,), source.output, source.field)
                self.problems.append(
                    compile_problems.edge_names_missing_node(
                        node_id,
                        name,
                        missing=source.node,
                        source=written,
                        target=place_text((node_id,), name),
                    )
                )
                return None
            edge = self._edge(source, node_id, name)
            if edge is None:
                return None
            edges.append(edge)
        if len(edges) > 1:
            # each output's place among all the outputs of its node
            places = {
                (wired_id, output): place
                for wired_id in {source.node for source in sources}
                for place, output in enumerate(self.nodes[wired_id].outputs)
            }

            def order(edge: Edge) -> tuple[int, int, str]:
                node, output, field = edge.wired_to.node, edge.wired_to.output, edge.wired_to.field
                return self.position[node], places[node, output], field or ""

            edges.sort(key=order)
        return edges

    def _edge(self, source: Source, node_id: str, name: str) -> Edge | None:
        """Returns the edge from ``source``, which is an output, or one field of the value an output returns.

        Returns:
            The edge. It gives one item per call when the output is a ``Series``. ``None``, with a problem, when the
            source names an output or a field its node doesn't give. ``None`` with no problem when its node wasn't
            compiled.
        """
        node = self.nodes.get(source.node)
        if node is None:  # not compiled, or on a cycle; a problem of its own says why
            return None
        written = place_text((source.node,), source.output, source.field)
        if source.output not in node.outputs:
            self.problems.append(compile_problems.unknown_output(node_id, name, source=written))
            return None
        port = node.outputs[source.output]
        if source.field is not None and (
            kind := taken_apart(port.type)
        ):  # only a value with fields has fields to wire; a table or list must be taken apart first
            self.problems.append(
                compile_problems.unknown_output_field_of_whole_table_or_list(
                    node_id,
                    name,
                    source=written,
                    field=source.field,
                    kind=kind,
                )
            )
            return None
        read_type = port.type if source.field is None else field_type(port.type, source.field)
        if read_type is None:
            assert source.field is not None, "only a field an edge names can be one the type lacks"
            self.problems.append(
                compile_problems.unknown_output_field(
                    node_id,
                    name,
                    source=written,
                    field=source.field,
                )
            )
            return None
        return replace(node.edge_reading(source.output), wired_to=source, type=read_type)


def _edges_into(node_record: NodeRecord) -> dict[str, tuple[Source, ...]]:
    """Returns the outputs that the edges into each input of a node come from, by input name.

    In the example, ``shout``'s are ``{"line": (Source("lines", "result"),)}``. An input with a constant or a
    graph input isn't in it.
    """
    return {
        name: entry.sources
        for name, entry in node_record.inputs.items()
        if isinstance(entry, SourcesEntry)
    }


def _graph_port(
    name: str, behind: Sequence[Port], default: Any, declared: GraphInputRecord | GraphOutputRecord
) -> Port:
    """Returns the port a graph offers as its input or output ``name``, made from the node ports ``behind`` it.

    It has the first port's type and widget, so it reads and writes the same values. Its title is the record's,
    when the record gives one. Otherwise it is the title the ports behind it agree on, and none when they don't, so
    an editor shows the name. Its description follows the same rule. So does each choice's title, which a registry
    may give (``registry.with_titles``): the one every port behind it shows, or else the type's own. Say ``shout`` and ``whisper`` take the graph
    input ``line``, titled "Line" and "Text". The graph input has no title, unless the record gives it one, as in
    ``{"title": "Text"}``. Had both been titled "Line", it would be "Line". The record's ``display`` is passed on as
    it is.

    Args:
        name: The graph input's or output's name.
        behind: Each node input that takes the graph input, or the one node output the graph output is.
        default: The graph input's default, ``REQUIRED`` for one with none and for every graph output.
        declared: What the record declares for the graph input or output.
    """
    first = behind[0]
    shown_choices = [
        {choice_key(choice.id): choice.title for choice in port.description.choices or ()}
        for port in behind
    ]
    choice_titles = {
        key: title
        for key, title in shown_choices[0].items()
        if all(shown.get(key) == title for shown in shown_choices)
    }
    titles = {port.description.title for port in behind}
    descriptions = {port.description.description for port in behind}
    shown = Param(
        title=declared.title or (titles.pop() if len(titles) == 1 else None),
        description=declared.description
        or (descriptions.pop() if len(descriptions) == 1 else None),
        widget=first.param.widget,
    )
    return Port(
        name,
        annotated(first.whole.hint, shown),
        default,
        is_output=first.is_output,
        display=declared.display,
        titles=PortTitles(choices=choice_titles),
    )


def narrowest(types: Sequence[Type]) -> Type | None:
    """Prototype: the one of ``types`` whose every value each of the others takes as it is."""
    distinct = [t for i, t in enumerate(types) if all(t.hint != u.hint for u in types[:i])]
    for one in distinct:
        if all(o is one or (o.holds(one) and (o.optional or not one.optional)) for o in distinct):
            return one
    return None


def _same_graph_input(first: Port, other: Port) -> bool:
    """Whether two inputs that name one graph input agree, so they can share the caller's one value.

    ``Compiler._graph_input`` says what agreeing means. The inputs' own names and defaults play no part, nor do their
    labels (``PORT_LABELS``): a title, a description and a subgraph record's ``display``. Nor do the titles of the
    choices, which a registry may give anew (``registry.with_titles``): the choices themselves are in the hint.

    Args:
        first: The first input that takes the graph input.
        other: One more input that takes it.
    """
    shown, shown_again = (
        port.description.model_dump(
            exclude={"name", "default", "required", "choices", *PORT_LABELS}
        )
        for port in (first, other)
    )
    return first.whole.hint == other.whole.hint and shown == shown_again
