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

The ``Compiler`` here walks one record twice. First it reads which inputs each node has. That gives the type of each
graph input. Then it compiles each node, with the types that arrive at its inputs. An input that takes a graph input has
an edge into it, as one wired to an output has, so both follow the same rules. It keeps what it has found so far: the
nodes compiled, the inputs that take a graph input and the problems. ``compile_record`` in ``subgraphs.py``
makes one for the record and one for each subgraph in it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from types import MappingProxyType
from typing import Any, Literal, NamedTuple, TypeVar, assert_never, cast

from pydantic import MISSING, JsonValue

from conductor._internal.base import (
    REQUIRED,
    GraphInputEntry,
    NodePath,
    Source,
    annotated,
    place_text,
    union_of,
)
from conductor._internal.node import (
    FunctionDefinition,
    Hook,
    NodeDefinition,
    SubgraphDefinition,
    context_parameter,
    graph_as_code,
    hooks_of,
    input_ports,
    output_ports,
    with_added_inputs,
)
from conductor._internal.port import Port, PortTitles
from conductor._internal.problem import InvalidCallError, Problem, compile_problems
from conductor._internal.record import (
    ConstantEntry,
    GraphInputRecord,
    GraphOutputRecord,
    GraphRecord,
    NodeRecord,
    SourcesEntry,
    graph_inputs_taken,
)
from conductor._internal.types import ChoiceTitles, Param, Type, titles_by_key

from .agreed_type import agreed_port, agrees
from .branches import conflicting_edges, required_by_input, required_for
from .declared_type import declared_port
from .edge_types import (
    alike_unions,
    bind_ports,
    bound_types,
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
class _DeclaredInputs:
    """The inputs a node has, before anything arrives at them.

    Attributes:
        ports: Each input, by name: those its definition declares, then those its ``compute_added_inputs`` hook adds.
            Their type variables are open.
        constants: The compiled input of each input the record gives a constant, or that can't get one
            (``Compiler._constant_inputs``).
        added: The names of the inputs the hook added.
    """

    ports: Mapping[str, Port]
    constants: Mapping[str, ConstantInput | MissingInput]
    added: tuple[str, ...] = ()


class _GraphInputType(NamedTuple):
    """The type of one graph input, before the nodes are compiled.

    Attributes:
        edge: The edge that each input reads the graph input by. It is one object for all of them.
        port: A port of the type: the input whose type it is, or one of the type the record declares.
        declared: Whether the record declares it. Then an input it doesn't fit has the problem an edge gives.
        known: Whether the type is known already. If not, it is only what the type variables of the inputs it feeds allow.
            What edges bind them to says the rest, so the type binds no variable, and is settled once every node is
            compiled (``Compiler._graph_inputs``).
        not_agreeing: Each input that can't read the type (``agrees``), by its node and its name. Where the type isn't
            known yet, more may follow.
    """

    edge: Edge
    port: Port
    declared: bool
    known: bool
    not_agreeing: frozenset[tuple[str, str]] = frozenset()


class _Taker(NamedTuple):
    """One input of a node that takes a graph input.

    Attributes:
        graph_input: The graph input's name.
        node_id: The node.
        port: The input, with its type variables bound.
        place: How many problems its node had when the input was compiled. A problem with the graph input's type is
            known only later, and goes in there, so a node's problems come in the order of its inputs.
    """

    graph_input: str
    node_id: str
    port: Port
    place: int


@dataclass(frozen=True, slots=True)
class _InputPlans:
    """The compiled inputs of one node, and what follows from them.

    Attributes:
        inputs: The compiled input of each input, by name.
        loops: The loops the node is in, outermost first. In the example, ``shout`` is in the loop over
            ``lines.result``.
        required: What each input needs to have a value, by name: branches taken upstream, and graph inputs.
        bound: The type each type variable (like ``T``) of the node's inputs gets from what arrives at them.
            ``None`` for a node with no type variables, which is nearly every node.
    """

    inputs: dict[str, Input]
    loops: tuple[tuple[NodePath, str], ...]
    required: Mapping[str, frozenset[RequiredBranch | RequiredGraphInput]]
    bound: Mapping[TypeVar, Any] | None


class Compiler:
    """Compiles one graph record, which ``RecordValidator`` has read.

    It reads what every node declares, then compiles the nodes one at a time, each after the nodes it reads from. A
    subgraph used as a node is compiled by a ``Compiler`` of its own, before this one (``compile_record``).

    Attributes:
        definitions: The registry. It gives the newest version of each node definition by id, and the class of the
            run's context (``context_type``) that each node's ``Context[X]`` is checked against.
        compiled_subgraphs: The graph of each subgraph compiled so far, by its id and version, one with problems too.
            Every compiler in one ``Graph.compile`` call shares it.
        circles: Each subgraph that contains itself, by its id and version, with the id of the node in it that leads
            back. Every compiler shares it too, and none of these is in ``compiled_subgraphs``.
        problems: The problems found so far at each node, by the node's id.
        graph_problems: The problems found so far of the graph's own inputs and outputs.
        resolved: The definition each node of the record names, at its version, by node id. A node whose definition
            is found is here even if it then fails to compile.
        subgraphs: The subgraph each node of the record that uses one names, by node id.
        order: The id of every node of the record, in the order they are compiled and run in, once it is compiled.
        nodes: Each node compiled so far, by id.
        graph_input_types: The type of each graph input that a node takes, by name, as far as the declared inputs say it.
            One whose declared type can't be used isn't here, and the graph has the problem.
        takers: Each input found so far that takes a graph input the record declares, in the order found.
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
    ) -> None:
        self.record, self.definitions = record, definitions
        self.compiled_subgraphs, self.circles = compiled_subgraphs, circles
        self.problems: dict[str, list[Problem]] = {node_id: [] for node_id in record.nodes}
        self.graph_problems: list[Problem] = []
        self.resolved: dict[str, NodeDefinition] = {}
        for node_id, node_record in record.nodes.items():
            match self._resolve(node_id, node_record):
                case Problem() as problem:
                    self.problems[node_id].append(problem)
                case definition:
                    self.resolved[node_id] = definition
        self.subgraphs = {
            node_id: definition
            for node_id, definition in self.resolved.items()
            if isinstance(definition, SubgraphDefinition)
        }
        self.order: list[str] = []
        self.nodes: dict[str, CompiledNode] = {}
        self.graph_input_types: Mapping[str, _GraphInputType] = {}
        self.takers: list[_Taker] = []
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
        self.order, cycles = node_order(self.record.nodes)
        declared = {
            node_id: inputs
            for node_id in self.order
            if (inputs := self._declared_inputs(node_id)) is not None
        }
        self.graph_input_types = self._graph_input_types(declared)
        for node_id, inputs in declared.items():
            match self.resolved[node_id]:
                case FunctionDefinition() as function:
                    self._compile_function_node(node_id, function, inputs, edges_into[node_id])
                case SubgraphDefinition() as subgraph:
                    self._compile_subgraph_node(node_id, subgraph, inputs, edges_into[node_id])
        self.inputs = self._graph_inputs()
        self._graph_inputs_not_used()
        self.outputs = self._graph_outputs()
        at_nodes = [problem for node_id in self.order for problem in self.problems[node_id]]
        return Graph(
            self.record,
            [*cycles, *at_nodes, *self.graph_problems],
            self.nodes,
            self.inputs,
            self.outputs,
            self.definitions.context_type,
            self.definitions._event_validator,
            {node_id: self.resolved.get(node_id) for node_id in self.order},
        )

    # -- the graph's inputs and outputs -----------------------------------------

    def _graph_input_types(
        self, declared: Mapping[str, _DeclaredInputs]
    ) -> dict[str, _GraphInputType]:
        """Returns the type of each graph input that the record gives a type or a node takes, by name.

        One the record gives stands, whatever takes it. One that can't be used (``declared_port``) is a problem of the
        graph, and the graph input has no type then. Else it is the type that the inputs that take it agree on, as
        they are declared (``agreed_port``). It binds the type variables of those inputs, as the type of an output does.
        Say ``n`` goes to an input of ``int`` and to one of ``T``. Then ``n`` is ``int``, and so is ``T``.

        It isn't known yet where an input with a type variable could give the type as well. What an edge binds the
        variable to may then have fewer values still.
        """
        taking: dict[str, list[tuple[str, Port]]] = {}
        for node_id, inputs in declared.items():
            entries = self.record.nodes[node_id].inputs
            for name, port in inputs.ports.items():
                match entries.get(name):
                    case GraphInputEntry(graph_input=graph_input) if (
                        graph_input in self.record.inputs and name not in inputs.constants
                    ):
                        taking.setdefault(graph_input, []).append((node_id, port))
                    case _:
                        pass
        types: dict[str, _GraphInputType] = {}
        for graph_input, record in self.record.inputs.items():
            if record.type is not None:
                try:
                    port = declared_port(graph_input, record, self.definitions.types)
                except InvalidCallError as refused:
                    self.graph_problems += refused.problems
                    continue
                types[graph_input] = _GraphInputType(
                    Edge.from_graph_input(graph_input, port), port, declared=True, known=True
                )
                continue
            if (takers := taking.get(graph_input)) is None:
                continue
            found = agreed_port(port for _, port in takers)
            still_open = any(port.whole.variables and agrees(found, port) for _, port in takers)
            types[graph_input] = _GraphInputType(
                Edge.from_graph_input(graph_input, found),
                found,
                declared=False,
                known=not still_open,
                not_agreeing=_not_agreeing(takers, found),
            )
        return types

    def _graph_inputs(self) -> dict[str, Port]:
        """Returns each graph input that has a type, by name, as the port a caller gives. They come in the order the
        nodes take them, and then those no node takes, by name.

        Its type is the one the record declares, or the one the inputs that take it agree on, now that their type
        variables are bound. Without a declared type, an input that doesn't agree gets
        ``graph_input_used_two_ways`` and no value.

        The default is the record's, converted by the type. One the type refuses is
        ``graph_input_default_invalid``, and the graph input is required. The default isn't read where the inputs don't
        agree.

        A graph input the record doesn't offer (``GraphRecord.inputs_offered``) is checked the same way, but isn't
        returned.
        """
        taken_by: dict[str, list[_Taker]] = {}
        for taker in self.takers:
            taken_by.setdefault(taker.graph_input, []).append(taker)
        for name in sorted(self.graph_input_types.keys() - taken_by.keys()):
            if self.graph_input_types[name].declared:
                taken_by[name] = []
        ports: dict[str, Port] = {}
        refused: set[_Taker] = set()
        offered = self.record.inputs_offered
        for name, takers in taken_by.items():
            given = self.graph_input_types[name]
            if not given.known:
                agreed = agreed_port(taker.port for taker in takers)
                given = given._replace(
                    edge=Edge.from_graph_input(name, agreed),
                    port=agreed,
                    not_agreeing=given.not_agreeing
                    | _not_agreeing(((taker.node_id, taker.port) for taker in takers), agreed),
                )
                self._settle(given.edge, takers)
            not_agreeing = {
                taker for taker in takers if (taker.node_id, taker.port.name) in given.not_agreeing
            }
            refused |= not_agreeing
            typed = [taker for taker in takers if taker.port.whole.hint == given.port.whole.hint]
            default, declared = REQUIRED, self.record.inputs[name].default
            if declared is not MISSING and not not_agreeing:
                as_problem = partial(compile_problems.graph_input_default_invalid, name)
                try:
                    default = ConstantValidator(given.port.whole, as_problem)(declared)
                except InvalidCallError as invalid:
                    self.graph_problems += invalid.problems
            if name in offered:
                ports[name] = _graph_port(
                    name,
                    given.port,
                    default,
                    offered[name],
                    typed=[taker.port for taker in typed],
                    shown_by=[taker.port for taker in takers if taker not in not_agreeing],
                )
        # last first, so each problem goes in before the places after it move
        for taker in reversed(self.takers):
            if taker in refused:
                self._refuse_graph_input(taker)
        return ports

    def _settle(self, edge: Edge, takers: Sequence[_Taker]) -> None:
        """Puts ``edge`` in each input of ``takers``, for a graph input whose type was known only once every node was
        compiled."""
        for taker in takers:
            node = self.nodes.get(taker.node_id)
            # its node may have been left out since, by a hook that failed
            if node is None:
                continue
            match node.inputs[taker.port.name]:
                case EdgeInput() | CollectingInput() as node_input:
                    settled = replace(node_input, sources=(edge,))
                    self.nodes[node.id] = replace(
                        node, inputs={**node.inputs, taker.port.name: settled}
                    )
                case _:
                    pass

    def _refuse_graph_input(self, taker: _Taker) -> None:
        """Adds ``graph_input_used_two_ways`` at an input that doesn't agree with the others on their graph input.

        The input gets no value. Its node may have been left out since, by a hook that failed.
        """
        node_id, port = taker.node_id, taker.port
        self.problems[node_id].insert(
            taker.place,
            compile_problems.graph_input_used_two_ways(
                node_id, port.name, graph_input=taker.graph_input
            ),
        )
        if (node := self.nodes.get(node_id)) is not None:
            inputs = {**node.inputs, port.name: MissingInput(port)}
            self.nodes[node_id] = replace(node, inputs=inputs)

    def _graph_inputs_not_used(self) -> None:
        """Adds ``graph_input_not_used`` for each graph input that no entry names and that has no type of its own.

        Its type would be that of the inputs it feeds, so there is none a caller could give a value of. An entry of a
        node that didn't compile still names its graph input.
        """
        for name in sorted(
            self.record.inputs.keys() - graph_inputs_taken(self.record.nodes.values())
        ):
            if self.record.inputs[name].type is None:
                self.graph_problems.append(compile_problems.graph_input_not_used(name))

    def _graph_outputs(self) -> dict[str, Port]:
        """Returns each graph output whose node compiled, by name, as the port of the node output behind it.

        They come in the order the graph inputs do: by node, in the order the nodes run in, and then as the node
        declares its outputs. Two that read the same output go by name.

        The port is the node output's, under the graph output's name, with no default. So a graph output read from
        a branch is never a branch of a subgraph node that uses this graph: a branch is a function node's output.

        A graph output that names a node the record doesn't have gets the problem ``unknown_source_node``, and one that
        names an output its node doesn't have gets ``unknown_output``. One whose node didn't compile is left out with no
        problem of its own, since that node already has a problem saying why. One whose node is switched off is checked the same way, but isn't returned, since the record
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
                    port = node.outputs[source.output]
                    ports[name] = _graph_port(
                        name, port, REQUIRED, source, typed=[port], shown_by=[port]
                    )
                continue
            if node is None and source.node in self.record.nodes:
                continue  # the node didn't compile, and has a problem saying why
            named = place_text((source.node,), source.output)
            if node is None:
                self.graph_problems.append(
                    compile_problems.unknown_source_node(
                        "outputs", name, source=named, missing=source.node
                    )
                )
                continue
            self.graph_problems.append(
                compile_problems.unknown_output("outputs", name, source=named)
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

    def _declared_inputs(self, node_id: str) -> _DeclaredInputs | None:
        """Returns the inputs a node of the record has, or ``None`` for a node that can't be compiled.

        That is a node whose definition isn't found, whose ``compute_added_inputs`` hook failed, or whose subgraph
        can't be used. A problem at the node says why.
        """
        match self.resolved.get(node_id):
            case FunctionDefinition() as function:
                return self._function_inputs(node_id, function)
            case SubgraphDefinition() as subgraph:
                return self._subgraph_inputs(node_id, subgraph)
            case None:
                return None

    def _function_inputs(
        self, node_id: str, definition: FunctionDefinition[..., Any]
    ) -> _DeclaredInputs | None:
        """Returns the inputs of a node whose definition is a function, or ``None`` when its hook fails.

        They are those its definition declares, plus any its ``compute_added_inputs`` hook adds. The node's
        ``Context`` parameter is checked here too.
        """
        node_record = self.record.nodes[node_id]
        if (context := context_parameter(definition)) is not None and (
            unfit := context.fit(node_id, self.definitions.context_type)
        ) is not None:
            self.problems[node_id].append(unfit)
        ports = input_ports(definition)
        constants = self._constant_inputs(node_id, node_record, ports)
        if (hook := hooks_of(definition).get("compute_added_inputs")) is None:
            return _DeclaredInputs(ports, constants)
        added = self._hook(node_id, hook, ports, constants)
        if added is None:
            return None
        added_constants = self._constant_inputs(node_id, node_record, added)
        return _DeclaredInputs({**ports, **added}, {**constants, **added_constants}, tuple(added))

    def _subgraph_inputs(
        self, node_id: str, definition: SubgraphDefinition
    ) -> _DeclaredInputs | None:
        """Returns the inputs of a node whose definition is a subgraph: the graph inputs the subgraph offers.

        Returns ``None`` for a node whose subgraph can't be used, with one problem saying why. There are three
        reasons:

        - The subgraph contains itself.
        - The subgraph's own graph has problems. Its inputs and outputs aren't known then.
        - The node would put more than ``MOST_NESTED`` subgraphs inside one another.
        """
        key = (definition.id, definition.version)
        if key in self.circles:
            self.problems[node_id].append(
                compile_problems.subgraph_contains_itself(
                    node_id,
                    node=definition.id,
                    version=definition.version,
                    through=self.circles[key],
                )
            )
            return None
        inner = self.compiled_subgraphs[key]
        if inner.problems:
            self.problems[node_id].append(
                compile_problems.subgraph_has_problems(
                    node_id,
                    node=definition.id,
                    version=definition.version,
                    count=len(inner.problems),
                    graph=graph_as_code(definition),
                )
            )
            return None
        if inner._nesting == MOST_NESTED:
            self.problems[node_id].append(
                compile_problems.subgraphs_nested_too_deep(
                    node_id, node=definition.id, limit=MOST_NESTED
                )
            )
            return None
        ports = inner._inputs
        return _DeclaredInputs(
            ports, self._constant_inputs(node_id, self.record.nodes[node_id], ports)
        )

    def _compile_function_node(
        self,
        node_id: str,
        definition: FunctionDefinition[..., Any],
        declared: _DeclaredInputs,
        edges: Mapping[str, tuple[Source, ...]],
    ) -> None:
        """Compiles a node whose definition is a function, and adds it to ``nodes``.

        Each of its inputs gets a compiled input. Its outputs are those its definition declares, or what its
        ``compute_outputs`` hook returns, given the types that arrive at its inputs.

        If the hook fails, the node is left out and the graph gets the problem. Every other node is added, even when
        some of its inputs have problems.
        """
        node_record, ports = self.record.nodes[node_id], declared.ports
        planned = self._plan_inputs(node_id, declared, edges)
        bound = planned.bound
        outputs: dict[str, Port] | None = dict(output_ports(definition))
        if bound is not None:
            outputs, refused = bind_ports(node_id, output_ports(definition), bound)
            self.problems[node_id] += [found for problems in refused.values() for found in problems]
        if (hook := hooks_of(definition).get("compute_outputs")) is not None:
            # an input with edges from several branches gets any one of their types, and a Series one item of its list
            arriving = {
                name: union_of(source.type.bare for source in node_input.sources)
                for name, node_input in planned.inputs.items()
                if node_input.sources
            }
            # compute_outputs runs once the type variables are bound, so it reads what the node gets
            outputs = self._hook(node_id, hook, ports, planned.inputs, arriving, declared.added)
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
        definition: SubgraphDefinition,
        declared: _DeclaredInputs,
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
        """
        inner = self.compiled_subgraphs[definition.id, definition.version]
        planned = self._plan_inputs(node_id, declared, edges)
        self.nodes[node_id] = CompiledSubgraphNode(
            id=node_id,
            loops=planned.loops,
            inputs=planned.inputs,
            outputs=inner._outputs,
            required_by_input=planned.required,
            required_by_loops=frozenset[RequiredBranch | RequiredGraphInput]().union(
                *(required_for(node, output, self.nodes) for node, output in planned.loops)
            ),
            off=self.record.nodes[node_id].off,
            definition=definition,
            inner=inner,
        )

    def _plan_inputs(
        self,
        node_id: str,
        declared: _DeclaredInputs,
        edges: Mapping[str, tuple[Source, ...]],
    ) -> _InputPlans:
        """Makes the compiled input of every input of a node, and works out which loops the node is in.

        In the example, ``shout.line`` gets one item of ``lines.result``, so ``shout`` is in the loop over
        ``lines.result``. A node is in the loops of the input that has the most. Every other input's loops must be
        the outermost of those, or the input gets ``series_not_nested``.

        It goes in four steps:

        1. Each input gets its compiled input. That's the one ``_constant_inputs`` made, with a constant typed by a
           type variable read again by the type it is bound to (``_bound_constant``), or else its default, the edge from
           its graph input (``_graph_input``) or its edges (``_edge_input``).
        2. Inputs whose edges can't be used together are refused (``conflicting_edges``).
        3. The node's loops are worked out from the inputs, and inputs the loops can't give a value are refused
           (``node_loops``).
        4. What each input left needs is worked out (``required_by_input``).

        A refused input gets ``MissingInput``, and the graph gets a problem saying why. The node is still kept, so
        an editor can draw it, but it can't be called.

        Step 3 needs the node's loops, which are known only once step 2 has left out the refused inputs.

        Args:
            node_id: The node's id.
            declared: The inputs the node has (``_declared_inputs``).
            edges: For each input that edges lead to, by name, the outputs they come from (``_edges_into``).
        """
        node_record = self.record.nodes[node_id]
        ports, constants = declared.ports, declared.constants
        for name in sorted(node_record.inputs.keys() - ports.keys()):
            self.problems[node_id].append(
                compile_problems.unknown_input(node_id, name, version=node_record.version)
            )
        # an input that takes only a constant is in constants, refused where edges lead to it, so it binds no type
        sources = {
            name: self._sources(node_id, name, edges[name])
            for name in ports
            if name in edges and name not in constants
        }
        for name in ports.keys() - constants.keys():
            match node_record.inputs.get(name):
                case GraphInputEntry(graph_input=graph_input) if (
                    given := self.graph_input_types.get(graph_input)
                ) is not None and given.known:
                    sources[name] = [given.edge]
                case _:
                    pass
        bound = None
        refused_defaults: Mapping[str, list[Problem]] = {}
        if any(
            port.whole.variables for port in ports.values()
        ):  # bind the type variables, so the compiled node's ports have none left
            bound = bound_types(ports, sources)
            self.problems[node_id] += alike_unions(node_id, bound)
            ports, refused = bind_ports(node_id, ports, bound)
            refused_defaults = {
                name: problems
                for name, problems in refused.items()
                if name not in node_record.inputs
            }  # a declared default is used only where the record gives the input nothing
            self.problems[node_id] += [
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
                        self.problems[node_id].append(
                            compile_problems.input_has_no_value(node_id, name)
                        )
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
        self.problems[node_id] += problems
        for name in conflicting:
            inputs[name] = MissingInput(inputs[name].port)
        loops, inputs, problems = node_loops(node_id, inputs)
        self.problems[node_id] += problems
        needs = {name: required_by_input(each, self.nodes) for name, each in inputs.items()}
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
            self.problems[node_id].append(mismatch)
            return MissingInput(port)
        # a kept input's edges are all in the same loops
        loops = sources[0].loops_of_value
        if collects and loops:
            return CollectingInput(port, loops[-1], loops[:-1], tuple(sources))
        # one that collects gets one value per call, and is refused (node_loops)
        return EdgeInput(port, tuple(sources), loops)

    def _graph_input(self, node_id: str, port: Port, name: str) -> Input:
        """Returns the compiled input of ``port`` on ``node_id``, which takes the graph input ``name``, and keeps it in
        ``takers``.

        It has an edge from the graph input, as an edge from an output of the graph input's type. The input's own
        declared default plays no part: a graph input the record declares with no default is required. One the record
        doesn't declare is ``unknown_graph_input``.

        Where the record declares no type, an input that doesn't agree with the others gets no value. Its problem is
        added once every input that takes the graph input is known (``_graph_inputs``). Where the declared type can't be
        used, no input gets a value, and the graph has the problem.
        """
        if name not in self.record.inputs:
            self.problems[node_id].append(
                compile_problems.unknown_graph_input(
                    "nodes", node_id, "inputs", port.name, graph_input=name
                )
            )
            return MissingInput(port)
        if (given := self.graph_input_types.get(name)) is None:
            return MissingInput(port)
        self.takers.append(_Taker(name, node_id, port, place=len(self.problems[node_id])))
        edge = given.edge
        if not given.known:
            # it will have the input's own type, or one the input takes every value of
            edge = replace(edge, type=collects_and_expected_type(port, [edge])[1])
        if (node_id, port.name) in given.not_agreeing:
            return MissingInput(port)
        return self._edge_input(node_id, port, [edge])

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

        Every other input is left out. ``_plan_inputs`` gives it its default, its graph input or its edges, once its
        type variables are bound.
        """
        constants: dict[str, ConstantInput | MissingInput] = {}
        for name, port in ports.items():
            match node_record.inputs.get(name):
                case None if port.needs_a_constant:
                    self.problems[node_id].append(
                        compile_problems.input_has_no_value_constant_only(node_id, name)
                    )
                    constants[name] = MissingInput(port)
                case SourcesEntry() | GraphInputEntry() as entry if port.param.constant_only:
                    given: Literal["sources", "graph_input"] = (
                        "sources" if isinstance(entry, SourcesEntry) else "graph_input"
                    )
                    self.problems[node_id].append(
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

        A constant the record gives an input typed by a type variable is read again by the type the variable is bound to,
        as a graph input's default is. Where binding left the type as it was, the first read stands. In
        ``first(one: T, other: T)``, with ``one`` wired from a ``str`` output, the constant ``5`` for ``other`` is
        ``invalid_value``. Wired from a ``float``, the constant ``2`` becomes ``2.0``.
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
        check = ConstantValidator(
            port.whole, partial(compile_problems.invalid_value, node_id, port.name)
        )
        try:
            return ConstantInput(port, check(value))
        except InvalidCallError as refused:
            self.problems[node_id] += refused.problems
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

        ``compute_added_inputs`` runs before the node's type variables are bound, so it gets what
        ``_constant_inputs`` made, read by the unbound types. ``compute_outputs`` runs after, so it gets every
        compiled input, read by the bound types, as the node will.

        Args:
            node_id: The node's id.
            hook: The hook.
            ports: The node's inputs, by name.
            inputs: The compiled inputs known so far, by name.
            arriving: The type that arrives at each input, by an edge or as a graph input, by input name.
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
                case EdgeInput() | CollectingInput():
                    # an input a hook reads takes only a constant, so _constant_inputs refused any other entry
                    raise AssertionError(f"the input {name!r} a hook reads got no constant")
        try:
            return hook.call(node_id, values, arriving, added)
        except InvalidCallError as failed:
            self.problems[node_id] += failed.problems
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
                self.problems[node_id].append(
                    compile_problems.unknown_source_node(
                        "nodes", node_id, "inputs", name, source=written, missing=source.node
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
                assert edge.wired_to is not None, "an input that edges lead to takes no graph input"
                node, output = edge.wired_to.node, edge.wired_to.output
                return self.position[node], places[node, output], edge.field or ""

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
            self.problems[node_id].append(
                compile_problems.unknown_output("nodes", node_id, "inputs", name, source=written)
            )
            return None
        port = node.outputs[source.output]
        if source.field is not None and (
            kind := taken_apart(port.type)
        ):  # only a value with fields has fields to wire; a table or list must be taken apart first
            self.problems[node_id].append(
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
            self.problems[node_id].append(
                compile_problems.unknown_output_field(
                    node_id,
                    name,
                    source=written,
                    field=source.field,
                )
            )
            return None
        return replace(node.edge_reading(source.output), wired_to=source, type=read_type)


def inputs_added_by_hooks(
    record: GraphRecord, definitions: Definitions[Any]
) -> dict[str, NodeDefinition | list[Problem]]:
    """Works out the inputs that ``compute_added_inputs`` hooks add to the nodes of ``record``, and compiles nothing.

    A hook gets only constants, so its inputs are known before any edge is drawn. ``make_graph`` reads them here, to
    write the edges and graph inputs that give them values.

    Returns:
        For each node with such a hook, by id, its definition with the inputs added (``with_added_inputs``). Where they
        can't be worked out, it is the problems ``Graph.compile`` reports of the node for it instead.
    """
    compiler = Compiler(record, definitions, {}, {})
    found: dict[str, NodeDefinition | list[Problem]] = {}
    for node_id, definition in compiler.resolved.items():
        if isinstance(definition, SubgraphDefinition) or "compute_added_inputs" not in hooks_of(
            definition
        ):
            continue
        declared = compiler._function_inputs(node_id, definition)
        found[node_id] = (
            compiler.problems[node_id]
            if declared is None
            else with_added_inputs(
                definition, {name: declared.ports[name] for name in declared.added}
            )
        )
    return found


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


def _not_agreeing(takers: Iterable[tuple[str, Port]], given: Port) -> frozenset[tuple[str, str]]:
    """Returns the inputs among ``takers`` that can't read a graph input of ``given``'s type, by node and name."""
    by_type: dict[Type, bool] = {}
    refused: set[tuple[str, str]] = set()
    for node_id, port in takers:
        if (fits := by_type.get(port.whole)) is None:
            fits = by_type[port.whole] = agrees(port, given)
        if not fits:
            refused.add((node_id, port.name))
    return frozenset(refused)


def _graph_port(
    name: str,
    of_type: Port,
    default: Any,
    declared: GraphInputRecord | GraphOutputRecord,
    *,
    typed: Sequence[Port],
    shown_by: Sequence[Port],
) -> Port:
    """Returns the port a graph offers as its input or output ``name``, made from the node ports behind it.

    It has the type of ``of_type``, so it reads and writes the same values, and the widget the ports ``typed`` agree on,
    if any. Its title is the record's, when the record gives one. Otherwise it is the title that every port in
    ``shown_by`` has, and none when they differ, so an editor shows the name. Its description follows the same rule.
    So do each choice's title and description, which a registry may give (``registry.with_titles``): the one that every
    port with that choice shows, or else the type's own. The suggestions are those the ports ``typed`` agree on, as
    the widget is.

    Say ``shout`` and ``whisper`` take the graph input ``line``, titled "Line" and "Text". The graph input has no
    title, unless the record gives it one, as in ``{"title": "Text"}``. Had both been titled "Line", it would be
    "Line". The record's ``display`` is passed on as it is.

    Args:
        name: The graph input's or output's name.
        of_type: A port of its type.
        default: The graph input's default, ``REQUIRED`` for one with none and for every graph output.
        declared: What the record declares for the graph input or output.
        typed: Each node input that has the graph input's type, or the one node output the graph output is.
        shown_by: Each node input that takes the graph input, or the one node output.
    """
    first = next(iter(typed), of_type)
    same_widget = all(port.description.widget == first.description.widget for port in typed)
    same_suggestions = all(port.suggestions == first.suggestions for port in typed)
    shown_choices = [_shown_titles(port) for port in shown_by]
    choice_titles = {
        key: cast(
            ChoiceTitles,
            {
                name: text
                for name, text in titles.items()
                if all(shown[key].get(name) == text for shown in shown_choices if key in shown)
            },
        )
        for key, titles in _shown_titles(first).items()
    }
    titles = {port.description.title for port in shown_by}
    descriptions = {port.description.description for port in shown_by}
    shown = Param(
        title=declared.title or (titles.pop() if len(titles) == 1 else None),
        description=declared.description
        or (descriptions.pop() if len(descriptions) == 1 else None),
        widget=first.param.widget if same_widget else None,
        suggestions=first.suggestions if same_suggestions else None,
    )
    return Port(
        name,
        annotated(of_type.whole.hint, shown),
        default,
        is_output=of_type.is_output,
        display=declared.display,
        titles=PortTitles(choices=choice_titles),
    )


def _shown_titles(port: Port) -> dict[str, ChoiceTitles]:
    """Returns the title and description ``port`` shows each of its suggestions and choices with, by key."""
    shown = port.description
    return titles_by_key((*(shown.suggestions or ()), *(shown.choices or ())))
