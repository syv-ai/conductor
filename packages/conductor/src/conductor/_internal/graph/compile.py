"""Compiling a graph record into a ``Graph``.

Compiling does two jobs. It checks every node and edge against the node definitions. And it works out, once for
every run, how the graph runs: the order of the nodes, where each input gets its value, and which loops each node is
in. A loop here means a node called once for each item of a list.

The example graph used in this file::

    lines(text: str) -> Series[str]            # called once; returns ["a", "b"]
    shout(line: str, mark: str = "!") -> str   # wired to lines.result: called once per line
    join(texts: Series[str]) -> str            # wired to shout.result: called once, with ["A!", "B!"]

``Graph.compile`` puts the nodes in the order ``lines``, ``shout``, ``join``, and gives every input a compiled
input (see ``input.py``). ``lines.text`` is a graph input, and ``shout.mark`` is the constant ``"!"``.
``shout.line`` gets one item of ``lines.result`` per call, and ``join.texts`` collects what ``shout`` returned for
every line. So ``shout`` is inside the loop over ``lines.result``, and ``lines`` and ``join`` are in no loop.

Compiling never raises for a wrong graph. Each fault becomes a ``Problem`` in the graph's ``problems``, naming the
node and input it's on, and a graph with problems doesn't run.

Only the declared types decide the loops, never the values:

- An input that takes one ``T``, wired to an output declared ``Series[T]``, gets one item per call. Its node is
  inside the loop over that output. A ``Table`` input wired to a ``Series`` of tables gets one table per call.
- An input wired to an output of a node outside the loop gets the same value on every call inside it. That's an
  outer value.
- An input declared ``Series[T]``, or a ``Table[R]`` wired to rows, collects. What it's wired to must be inside
  a loop. It gets one value per item of the innermost of those loops, as a list, and its node is outside that loop.
  Wired to one value per call, because what it's wired to is in no loop or its node is inside that loop too, it gets
  the problem ``type_mismatch_series_given_one_value``. A ``Series`` output wired to it is passed whole.
- A node is inside the loops of the input that has the most. Every other input's loops must be the outermost of
  those, since the items of two different lists are never paired. An input whose loops aren't gets the problem
  ``series_not_nested``.
- A loop is named by the output it loops over. So every node that gets items of ``lines.result`` is in the same
  loop.

The full rules are in ``python -m conductor.about one-or-many``.
"""

from __future__ import annotations

import functools
import heapq
import operator
import typing
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import Enum
from types import MappingProxyType
from typing import Any, Literal, TypeVar, assert_never

from pydantic import MISSING, JsonValue

from conductor._internal.base import REQUIRED, NodePath, Source, place_text
from conductor._internal.node import (
    FunctionDefinition,
    Hook,
    NodeDefinition,
    SubgraphDefinition,
)
from conductor._internal.port import (
    BoundDefaultValidator,
    Port,
)
from conductor._internal.problem import (
    InvalidCallError,
    NodeDeclarationError,
    Problem,
    compile_problems,
)
from conductor._internal.record import (
    ConstantEntry,
    GraphInputEntry,
    GraphRecord,
    NodeRecord,
    SourcesEntry,
)
from conductor._internal.types import Type, choices_in_message

from .input import (
    CollectingInput,
    ConstantInput,
    Edge,
    EdgeInput,
    GraphInput,
    Input,
    MissingInput,
    inside_a_subgraph_node,
)
from .node import (
    CompiledFunctionNode,
    CompiledNode,
    CompiledSubgraphNode,
    RequiredBranch,
    Switch,
)
from .type import Definitions, Graph
from .validator import ConstantValidator


@dataclass(frozen=True, slots=True)
class _InputPlans:
    """The compiled inputs of one node, and what follows from them.

    Attributes:
        inputs: The compiled input of each input, by name.
        loops: The loops the node is in, outermost first. In the example, ``shout`` is in the loop over
            ``lines.result``.
        required_branches: What the node needs to be called: the branches that must be taken upstream, and a
            ``Switch`` for each node switched off it reads only from. ``_with_switch`` adds its own.
        bound: The type each type variable (like ``T``) of the node's inputs gets from the edges into the node.
            ``None`` for a node with no type variables, which is nearly every node.
    """

    inputs: dict[str, Input]
    loops: tuple[tuple[NodePath, str], ...]
    required_branches: frozenset[RequiredBranch | Switch]
    bound: Mapping[TypeVar, Any] | None


class Compiler:
    """Compiles one graph record, which ``RecordValidator`` has read.

    It compiles the nodes one at a time, each after the nodes it reads from, and keeps what it has found so far. A
    subgraph used as a node is compiled by a ``Compiler`` of its own.

    Attributes:
        definitions: The registry. It gives the newest version of each node definition by id, and the class of the
            run's context (``context_type``) that each node's ``Context[X]`` is checked against.
        inside_subgraphs: The id and version of each subgraph definition whose record contains this one, outermost
            first. If a subgraph turns up among them, it contains itself. Another version of it doesn't, so a new
            version may use the one it replaces.
        compiled_subgraphs: Each subgraph compiled so far, keyed by its id, its version and the subgraphs it's
            inside. Every compiler in one ``Graph.compile`` call shares it, so a subgraph used twice is compiled
            once.
        problems: The problems found so far.
        nodes: Each node compiled so far, by id.
        taken_first: Each graph input found so far, by name, in the order found, with the first input that takes
            it: its node's id and its port. That port gives the graph input its type.
        used_two_ways: The graph inputs that two inputs take with types or descriptions that disagree.
        record: The graph record being compiled.
        position: Each node's index among the record's node ids, sorted. It breaks ties in the order of the nodes.
    """

    def __init__(
        self,
        record: GraphRecord,
        definitions: Definitions[Any],
        inside_subgraphs: tuple[tuple[str, int], ...],
        compiled_subgraphs: dict[tuple[str, int, tuple[tuple[str, int], ...]], Graph[Any]],
    ) -> None:
        self.record, self.definitions = record, definitions
        self.inside_subgraphs, self.compiled_subgraphs = inside_subgraphs, compiled_subgraphs
        self.problems: list[Problem] = []
        self.nodes: dict[str, CompiledNode] = {}
        self.taken_first: dict[str, tuple[str, Port]] = {}
        self.used_two_ways: set[str] = set()
        # the record doesn't order its nodes, so ties go by id
        self.position = {node_id: i for i, node_id in enumerate(sorted(record.nodes))}

    def compile(self) -> Graph[Any]:
        """Compiles the record and returns the graph.

        A wrong record doesn't raise. The graph gets the problems, and every node whose inputs and outputs could be
        worked out. A node whose definition isn't found, or whose hook failed, is left out.
        """
        ids = list(self.position)  # the node ids, sorted
        edges_into = {node_id: _edges_into(self.record.nodes[node_id]) for node_id in ids}
        for node_id in self._order(ids, edges_into):
            node_record = self.record.nodes[node_id]
            match self._resolve(node_id, node_record):
                case FunctionDefinition() as function:
                    self._compile_function_node(node_id, node_record, function, edges_into[node_id])
                case SubgraphDefinition() as subgraph:
                    self._compile_subgraph_node(node_id, node_record, subgraph, edges_into[node_id])
                case None:
                    pass
        graph_inputs = self._graph_inputs()
        self._graph_inputs_not_used()
        return Graph(
            self.record,
            self.problems,
            self.nodes,
            graph_inputs,
            self._graph_outputs(),
            self.definitions.context_type,
        )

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
        for name, (node_id, port) in self.taken_first.items():
            default, declared = REQUIRED, self.record.inputs[name].default
            if declared is not MISSING and name not in self.used_two_ways:
                try:
                    default = ConstantValidator(node_id, port)(declared)
                except InvalidCallError as refused:
                    self.problems += refused.problems
            if name in offered:
                ports[name] = Port(name, port.hint, default, is_output=False)
        return ports

    def _graph_inputs_not_used(self) -> None:
        """Adds ``graph_input_not_used`` for each graph input the record declares and no entry names.

        Its type is that of the inputs it feeds, so a graph input that feeds none has no type a caller could give a
        value of. An entry of a node that didn't compile still names its graph input.
        """
        for name in sorted(self.record.inputs.keys() - self.record.graph_inputs_taken):
            self.problems.append(compile_problems.graph_input_not_used(graph_input=name))

    def _graph_outputs(self) -> dict[str, Port]:
        """Returns each graph output whose node compiled, by name, sorted, as the port of the node output behind it.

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
        for name, source in sorted(self.record.outputs.items()):
            node = self.nodes.get(source.node)
            if node is not None and source.output in node.outputs:
                if name in offered:
                    ports[name] = Port(
                        name, node.outputs[source.output].hint, REQUIRED, is_output=True
                    )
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
                    outputs=[place_text((source.node,), output) for output in node.outputs],
                )
            )
        return ports

    def _resolve(self, node_id: str, node_record: NodeRecord) -> NodeDefinition | None:
        """Returns the node definition that a node of the record names, at the record's version.

        Returns ``None``, and adds a problem, when there's no such definition (``unknown_node``) or no such version
        (``unknown_version``).
        """
        try:
            newest = self.definitions[node_record.node]
        except KeyError:
            self.problems.append(
                compile_problems.unknown_node(
                    node_id,
                    node=node_record.node,
                    choices=sorted(definition.id for definition in self.definitions),
                )
            )
            return None
        if node_record.version not in newest.versions:
            self.problems.append(
                compile_problems.unknown_version(
                    node_id,
                    node=node_record.node,
                    version=node_record.version,
                    newest=newest.version,
                )
            )
            return None
        return newest.versions[node_record.version]

    def _order(
        self, order: list[str], edges_into: Mapping[str, Mapping[str, tuple[Source, ...]]]
    ) -> list[str]:
        """Returns the node ids in the order they're compiled.

        Each node comes after the nodes its edges come from. Where that leaves a choice, they go by id.

        Every node on a cycle gets the problem ``cycle``. To go on anyway, the cycle's first node by id is put
        first. The edge into it from inside the cycle then comes from a node not compiled yet, so the input it
        leads to gets no value. The rest of the cycle follows in order.
        """
        position = self.position
        reads = {
            n: frozenset(
                {source.node for sources in edges_into[n].values() for source in sources}
                & position.keys()
            )
            for n in order
        }
        downstream: dict[str, list[str]] = {n: [] for n in order}
        for n, sources in reads.items():
            for source in sources:
                downstream[source].append(n)
        waiting = {n: len(sources) for n, sources in reads.items()}
        ready = [position[n] for n in order if not waiting[n]]
        heapq.heapify(ready)
        done: list[str] = []
        on_cycles: list[str] | None = None
        while len(done) < len(order):
            if not ready:  # every node not yet ordered is on a cycle or downstream of one
                if on_cycles is None:
                    stuck = {n for n in order if waiting[n]}
                    on_cycles = [
                        n for n in order if n in stuck and _reaches(n, n, downstream, stuck)
                    ]  # on a cycle, not only downstream of one
                    self.problems += [compile_problems.cycle(n) for n in on_cycles]
                first = next(n for n in on_cycles if waiting[n] > 0)
                waiting[first] = 0
                ready.append(position[first])
            n = order[heapq.heappop(ready)]
            done.append(n)
            for reader in downstream[n]:
                waiting[reader] -= 1
                if not waiting[reader]:
                    heapq.heappush(ready, position[reader])
        return done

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
        if (
            definition.context is not None
            and (unfit := definition.context.fit(node_id, self.definitions.context_type))
            is not None
        ):
            self.problems.append(unfit)
        ports = dict(definition.inputs)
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
            outputs, refused = _bind(node_id, definition.outputs, bound)
            self.problems += [found for problems in refused.values() for found in problems]
        if definition.compute_outputs is not None:
            # an input with edges from several branches gets any one of their types
            arriving = {
                name: _union(source.type.bare for source in node_input.sources)
                for name, node_input in planned.inputs.items()
                if node_input.sources
            }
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
                required_branches=_with_switch(node_id, node_record, planned.required_branches),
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

        Say the subgraph ``strip -> shout`` is used as the node ``loud``. The subgraph's record is compiled first,
        on its own. The node's inputs and outputs are the graph inputs and outputs that record declares, by name
        (``line`` and ``result``), so an edge reads ``loud.result``. Each output keeps the port the node inside
        declares.

        The compiled node works out the loops each output depends on itself (``edge_reading``), as it would if the
        subgraph's nodes were drawn in this graph. Its outputs are never branches, so ``branches_required_for`` gives
        only the branches the node itself needs.

        A subgraph that contains itself is a problem. So is every problem of the subgraph's own graph, with this
        node's id put in front of its ``loc``. Either way, the node is left out, since the inputs and outputs of a
        graph with problems aren't known.
        """
        this = (definition.id, definition.version)
        if this in self.inside_subgraphs:
            self.problems.append(
                compile_problems.subgraph_contains_itself(node_id, node=definition.id)
            )
            return
        stack = (*self.inside_subgraphs, this)
        key = (definition.id, definition.version, stack)
        if key not in self.compiled_subgraphs:
            self.compiled_subgraphs[key] = Compiler(
                definition.graph,
                self.definitions,
                inside_subgraphs=stack,
                compiled_subgraphs=self.compiled_subgraphs,
            ).compile()
        inner = self.compiled_subgraphs[key]
        if inner.problems:
            self.problems += [
                inner_problem.model_copy(update={"loc": (node_id, *inner_problem.loc)})
                for inner_problem in inner.problems
            ]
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
            required_branches=_with_switch(node_id, node_record, planned.required_branches),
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
        2. Inputs whose edges can't be used together are refused (``_inputs_with_conflicting_edges``).
        3. The node's loops are worked out from the inputs. A ``Series`` or ``Table`` input that an edge gives one
           value per call is refused (``_inputs_given_one_value``).
        4. Inputs whose loops don't fit inside the node's are refused (``_inputs_not_nested``).

        A refused input gets ``MissingInput``, and the graph gets a problem saying why. The node is still kept, so
        an editor can draw it, but the graph won't run.

        Step 3 needs the node's loops, which are known only once step 2 has left out the refused inputs.

        Args:
            node_id: The node's id.
            node_record: The node in the graph record.
            ports: The node's inputs, by name.
            constants: The compiled input that ``_constant_inputs`` made for each input it decides, by name.
            edges: For each input that edges lead to, by name, the outputs they come from (``_edges_into``).
        """
        for name in sorted(node_record.inputs.keys() - ports.keys()):
            self.problems.append(compile_problems.unknown_input(node_id, name, inputs=list(ports)))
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
            bound = _bound(ports, sources)
            self.problems += _alike_unions(node_id, bound)
            ports, refused = _bind(node_id, ports, bound)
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
        for name in self._inputs_with_conflicting_edges(node_id, inputs):
            inputs[name] = MissingInput(inputs[name].port)
        loops = max(
            (node_input.loops for node_input in inputs.values()), key=len, default=()
        )  # only an edge puts a node inside a loop
        inputs |= self._inputs_given_one_value(node_id, inputs, loops)
        for name in self._inputs_not_nested(node_id, inputs, loops):
            inputs[name] = MissingInput(inputs[name].port)
        return _InputPlans(inputs, loops, self._required_branches(inputs), bound)

    def _edge_input(self, node_id: str, port: Port, sources: list[Edge] | None) -> Input:
        """Returns the compiled input of ``port``, which the record wires edges to.

        This runs before the node's loops are known. A ``Series`` or ``Table`` input that turns out to get one value
        per call is refused later, by ``_inputs_given_one_value``.

        Args:
            node_id: The node.
            port: The input.
            sources: What the edges into the input carry. ``None`` when one of them can't be used, and the graph has
                the problem.
        """
        if sources is None:
            return MissingInput(port)
        collects, expected = _collects_and_expected_type(port, sources)
        if not self._edges_fit(node_id, port, expected, sources):
            return MissingInput(port)
        loops = sources[0].loops_of_value  # a kept input's edges are all in the same loops
        if collects and loops:
            return CollectingInput(port, loops[-1], loops[:-1], tuple(sources))
        # one that collects gets one value per call, and is refused (_inputs_given_one_value)
        return EdgeInput(port, tuple(sources), loops)

    def _inputs_given_one_value(
        self, node_id: str, inputs: Mapping[str, Input], loops: tuple[tuple[NodePath, str], ...]
    ) -> dict[str, Input]:
        """Finds the ``Series`` and ``Table`` inputs that an edge gives one value per call, and returns what each becomes.

        An edge gives each call one value when its value is made in no loop, or in no loop the node is outside.
        Say ``rank(line: str, everyone: Series[str])`` has ``line`` wired to ``lines.result`` and ``everyone`` to
        ``shout.result``, where ``shout`` is called once per line. ``line`` puts ``rank`` inside the loop over
        ``lines.result``, so a call of ``rank`` is for one line, and ``shout`` has one value for it. Wired to
        ``title.result``, made once, ``everyone`` would get one value too. Either way it gets
        ``type_mismatch_series_given_one_value`` and becomes ``MissingInput``.

        An edge from a ``Series`` output gives the whole list, and never one value. A ``Table`` input whose edges
        are all declared ``Any`` (``_only_any``) takes their one value as a whole table.

        Returns:
            Each such input's new compiled input, by name.
        """
        changed: dict[str, Input] = {}
        for name, node_input in inputs.items():
            sources = list(node_input.sources)
            if not sources:
                continue
            collects, item = _collects_and_expected_type(node_input.port, sources)
            if not collects:
                continue
            one_value = [
                edge
                for edge in sources
                if not edge.per_item and loops[: len(edge.loops_of_value)] == edge.loops_of_value
            ]
            if not one_value:
                continue
            port = node_input.port
            if port.whole.row is not None and _only_any(sources):
                changed[name] = EdgeInput(port, tuple(sources), sources[0].loops_of_value)
                continue
            self.problems.append(
                compile_problems.type_mismatch_series_given_one_value(
                    node_id,
                    name,
                    source=str(one_value[0].wired_to),
                    got=_type_in_message(one_value[0].type, one_value[0].type.text),
                    expected=_type_in_message(port.whole, port.whole.text),
                    item=_type_in_message(item, item.text),
                )
            )
            changed[name] = MissingInput(port)
        return changed

    def _inputs_not_nested(
        self, node_id: str, inputs: Mapping[str, Input], loops: tuple[tuple[NodePath, str], ...]
    ) -> set[str]:
        """Finds the inputs whose loops aren't the outermost of the node's ``loops``, and adds a problem for each.

        The items of two different lists are never paired, so such an input can't be used (``series_not_nested``).
        When one of the lists is returned inside a subgraph, no edge of this graph can fix it, and the problem says
        so.

        Returns:
            The names of the inputs with a problem.
        """
        refused: set[str] = set()
        for name, node_input in inputs.items():
            if loops[: len(node_input.loops)] == node_input.loops:
                continue
            series = [loops[-1], node_input.loops[-1]]
            reading = next(n for n, other in inputs.items() if other.loops == loops)
            subgraphs = list(
                dict.fromkeys(node[0] for node, _ in series if inside_a_subgraph_node(node))
            )
            if subgraphs:
                self.problems.append(
                    compile_problems.series_not_nested_inside_subgraph(
                        node_id,
                        series=[place_text(*s) for s in series],
                        inputs=[reading, name],
                        subgraphs=subgraphs,
                    )
                )
            else:
                self.problems.append(
                    compile_problems.series_not_nested(
                        node_id, series=[place_text(*s) for s in series], inputs=[reading, name]
                    )
                )
            refused.add(name)
        return refused

    def _graph_input(self, node_id: str, port: Port, name: str) -> GraphInput | MissingInput:
        """Returns the compiled input of ``port`` on ``node_id``, whose value the caller gives as the graph input
        ``name``, and keeps the first input that takes each graph input in ``taken_first``.

        The record declares the graph input, with its default if it has one. The first input that names it gives it
        its type. Its default is read once every input that takes it is known (``_graph_inputs``). A graph input the
        record doesn't declare is ``graph_input_not_declared``. The input's own declared default plays no part: a
        graph input the record declares with no default is required.

        Several inputs may name one graph input. Say ``strip.line`` and ``shout.line`` both name ``line``. Then a
        caller's ``line="a"`` is the value of both. For that to work, the inputs must agree:

        - They read the same type from their hints, limits, choices and validators included (one ``Type``).
        - A host is shown them the same way (one ``description``, apart from the default).

        If they don't agree, the graph gets ``graph_input_used_two_ways``, and the later input gets no value.
        ``int`` and ``Annotated[int, Param()]`` agree, and so do ``Annotated[int, Ge(0)]`` and
        ``Annotated[int, Param(ge=0)]``. ``int`` and ``Annotated[int, Param(title="Count")]`` don't.
        """
        declared = self.record.inputs.get(name)
        if declared is None:
            self.problems.append(
                compile_problems.graph_input_not_declared(
                    node_id, port.name, graph_input=name, declared=sorted(self.record.inputs)
                )
            )
            return MissingInput(port)
        first = self.taken_first.setdefault(name, (node_id, port))[1]
        if not _same_graph_input(first, port):
            self.problems.append(
                compile_problems.graph_input_used_two_ways(node_id, port.name, graph_input=name)
            )
            self.used_two_ways.add(name)
            return MissingInput(port)
        return GraphInput(port, name)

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
        for name in hook.values_of:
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

        The edges are sorted by their nodes' order among the node ids, then by the order of each node's outputs.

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
            edges.sort(key=self._edge_order)
        return edges

    def _edges_fit(self, node_id: str, port: Port, expected: Type, sources: list[Edge]) -> bool:
        """Whether every edge into ``port`` carries a value of the type ``expected``.

        For the first edge that doesn't, the graph gets the problem.

        ``expected`` is the input's type when it takes one value. When the input collects, it's the type of one item
        of the ``Series``, or the row type of the ``Table`` (see ``_collects_and_expected_type``).
        """
        for source in sources:
            if (
                expected is not source.type and expected.fits(source.type) is None
            ):  # the identity check first, since most edges carry exactly the input's type
                self.problems.append(_mismatch(node_id, port, source))
                return False
        return True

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
        path, written = (source.node,), place_text((source.node,), source.output, source.field)
        if source.output not in node.outputs:
            outputs = [place_text(path, output) for output in node.outputs]
            self.problems.append(
                compile_problems.unknown_output(node_id, name, source=written, outputs=outputs)
            )
            return None
        port = node.outputs[source.output]
        if source.field is not None and (
            parts := _taken_apart(port.type)
        ):  # only a value with fields has fields to wire; a table or list must be taken apart first
            self.problems.append(
                compile_problems.unknown_output_field_of_whole_table_or_list(
                    node_id,
                    name,
                    source=written,
                    outputs=[place_text(path, output) for output in node.outputs],
                    field=source.field,
                    kind=parts[0],
                    fields=parts[1],
                )
            )
            return None
        read_type = port.type if source.field is None else _field_type(port.type, source.field)
        if read_type is None:
            fields = [place_text(path, source.output, f) for f in port.type.fields]
            self.problems.append(
                compile_problems.unknown_output(
                    node_id, name, source=written, outputs=fields, field=source.field
                )
            )
            return None
        return replace(node.edge_reading(source.output), wired_to=source, type=read_type)

    def _edge_order(self, edge: Edge) -> tuple[int, int, str]:
        """Returns where an edge goes among several into one input.

        Edges are sorted by their node's place among the node ids, then by their output's place on that node, then
        by the field they read, with the whole output first.
        """
        wired_to = edge.wired_to
        return (
            self.position[wired_to.node],
            list(self.nodes[wired_to.node].outputs).index(wired_to.output),
            wired_to.field or "",
        )

    # -- branches ---------------------------------------------------------------

    def _branches_required_for(self, edge: Edge) -> frozenset[RequiredBranch | Switch]:
        """Returns the branches that must be taken for the output ``edge`` reads to have a value."""
        return self.nodes[edge.wired_to.node].branches_required_for(edge.wired_to.output)

    def _inputs_with_conflicting_edges(self, node_id: str, inputs: Mapping[str, Input]) -> set[str]:
        """Finds the inputs whose edges can't be used together, and adds a problem for each.

        Several edges into one input must never both have a value. Each pair has to need different branches of one
        node drawn in this graph, so they never both have a value. Otherwise it's ``several_edges_into_one_input``.
        A branch inside a subgraph node doesn't count here, since a subgraph node's outputs are never branches.
        They must also be in the same loops, so the one with the value is found at the same item indexes. Otherwise
        it's ``branches_from_different_loops``.

        Two collecting inputs are a problem too, when neither takes ``None`` items and all their edges are on
        different branches of one node (``series_from_different_branches``), a node inside a subgraph node included. An
        item that one list has no value for is left out of both lists, so both would always be empty.

        Args:
            node_id: The node.
            inputs: The compiled input of each input of the node, by name.

        Returns:
            The names of the inputs with a problem.
        """
        refused: set[str] = set()
        for name, node_input in inputs.items():
            sources = node_input.sources
            branches = [_drawn_here(self._branches_required_for(s)) for s in sources]
            loops_of_inputs = list(dict.fromkeys(s.loops_of_value for s in sources))
            if not all(
                _never_together(a, b) for i, a in enumerate(branches) for b in branches[i + 1 :]
            ):
                self.problems.append(
                    compile_problems.several_edges_into_one_input(
                        node_id, name, sources=[str(s.wired_to) for s in sources]
                    )
                )
                refused.add(name)
            elif len(loops_of_inputs) > 1:
                series = [
                    place_text(*loops[-1]) if loops else None for loops in loops_of_inputs[:2]
                ]
                self.problems.append(
                    compile_problems.branches_from_different_loops(node_id, name, series=series)
                )
                refused.add(name)
        aligned = [  # the collecting inputs whose edges come from inside a loop
            (name, [self._branches_required_for(s) for s in node_input.sources])
            for name, node_input in inputs.items()
            if isinstance(node_input, CollectingInput)
            and not node_input.port.keeps_none_items
            and name not in refused
        ]
        for i, (a, branches_a) in enumerate(aligned):
            for b, branches_b in aligned[i + 1 :]:
                if all(_never_together(x, y) for x in branches_a for y in branches_b):
                    self.problems.append(
                        compile_problems.series_from_different_branches(node_id, inputs=[a, b])
                    )
                    refused.update((a, b))
        return refused

    def _required_branches(self, inputs: Mapping[str, Input]) -> frozenset[RequiredBranch | Switch]:
        """Returns the branches that must be taken for a node with these ``inputs`` to be called.

        For each input, those are the branches that every edge into it needs.

        A collecting input needs only the branches taken outside the loop it collects. A branch taken per item
        inside the loop just leaves items out of the list. The node is still called.
        """
        required_branches: set[RequiredBranch | Switch] = set()
        for node_input in inputs.values():
            if not node_input.sources:
                continue
            branches = [self._branches_required_for(s) for s in node_input.sources]
            shared = branches[0].intersection(*branches[1:])
            if isinstance(node_input, CollectingInput):
                shared = frozenset(
                    branch for branch in shared if branch.depth <= len(node_input.loops)
                )
            required_branches |= shared
        return frozenset(required_branches)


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


def _same_graph_input(first: Port, other: Port) -> bool:
    """Whether two inputs that name one graph input agree, so they can share the caller's one value.

    ``Compiler._graph_input`` says what agreeing means. The inputs' own names and defaults play no part.

    Args:
        first: The first input that takes the graph input.
        other: One more input that takes it.
    """
    shown, shown_again = (
        port.description.model_dump(exclude={"name", "default", "required"})
        for port in (first, other)
    )
    return first.whole.hint == other.whole.hint and shown == shown_again


def _collects_and_expected_type(port: Port, sources: list[Edge]) -> tuple[bool, Type]:
    """Returns whether ``port`` collects what ``sources`` carry, and the type each source must fit.

    The type is the input's whole type when it takes one value. When it collects, it's the type of one item of the
    ``Series``, or of one row of the table.

    A ``Table`` input takes a whole table when every edge carries one, either as one value or as each item of a
    ``Series`` of tables. An edge declared ``Any`` could carry a table or a row, so it doesn't decide. A ``Table``
    input whose edges are all ``Any`` (``_only_any``) collects rows from a loop it is outside, and takes a whole
    table where they give each call one value (``Compiler._inputs_given_one_value``).
    """
    row = port.whole.row
    typed = [s for s in sources if s.type.bare is not Any]
    collects = port.is_series or (
        row is not None
        and (_only_any(sources) or not all(port.whole.fits(s.type) is not None for s in typed))
    )
    if not collects:
        return False, port.whole
    if row is None:
        return True, port.type
    return True, row


def _only_any(sources: list[Edge]) -> bool:
    """Returns whether every edge into an input is declared ``Any``, so none says whether it carries a table or a row.

    Into a ``Table`` input, such edges are rows where the input collects a loop, and a whole table where they
    give each call one value.
    """
    return all(source.type.bare is Any for source in sources)


def _bound(
    ports: Mapping[str, Port], sources: Mapping[str, list[Edge] | None]
) -> dict[TypeVar, Any]:
    """Returns the type each type variable of a node's inputs gets from the edges into them.

    If the edges into two inputs that share a variable carry ``int`` and ``str``, the variable gets ``int | str``.

    Only an edge binds a variable. A constant, a default or a graph input binds nothing. A variable that no edge
    binds becomes its bound, or else ``Any``, when the ports are bound.
    """
    arriving: dict[TypeVar, list[Any]] = {}
    for name, port in ports.items():
        edge_sources = sources.get(name)
        if not port.whole.variables or not edge_sources:
            continue
        expected = _collects_and_expected_type(port, edge_sources)[1]
        for source in edge_sources:
            for variable, hint in (expected.fits(source.type) or {}).items():
                arriving.setdefault(variable, []).append(hint)
    return {variable: _union(hints) for variable, hints in arriving.items()}


def _union(hints: Iterable[Any]) -> Any:
    """Returns the union of ``hints``, in order, such as ``int | str`` for ``int`` and ``str``, or the one hint when
    there is one. It's the type a value has when it may come from any of several edges."""
    return functools.reduce(operator.or_, hints)


def _alike_unions(node_id: str, bound: Mapping[TypeVar, Any]) -> list[Problem]:
    """Returns a ``union_members_alike_bound`` for each type variable of ``node_id`` that its edges bind to a union
    whose members JSON writes alike, such as ``str | date``.

    ``@node`` refuses such a union where it is declared (``union_members_alike``). Its members were each declared on
    their own, so only the union the edges make is checked here.
    """
    found: list[Problem] = []
    for variable, hint in bound.items():
        joined = Type(hint)
        if len(joined.options) < 2:
            continue
        try:
            joined.check_members_apart()
        except NodeDeclarationError as error:
            ctx = error.problems[0].ctx or {}
            found.append(
                compile_problems.union_members_alike_bound(
                    node_id,
                    variable=variable.__name__,
                    type=str(ctx["type"]),
                    member=str(ctx["member"]),
                    alike=str(ctx["alike"]),
                )
            )
    return found


def _bind(
    node_id: str, ports: Mapping[str, Port], bound: Mapping[TypeVar, Any]
) -> tuple[dict[str, Port], dict[str, list[Problem]]]:
    """Returns ``ports``, the inputs or outputs of ``node_id``, with their type variables bound as ``bound`` says.

    ``BoundDefaultValidator`` does the binding. It also checks each port's declared default against the bound
    type. A port whose default is refused keeps no default, and its problems are returned too, by name.
    """
    bind = BoundDefaultValidator(node_id, bound)
    bound_ports: dict[str, Port] = {}
    refused: dict[str, list[Problem]] = {}
    for name, port in ports.items():
        try:
            bound_ports[name] = bind(port)
        except InvalidCallError as error:
            bound_ports[name] = Port(
                name, Type(port.hint).bind(bound).hint, is_output=port.is_output
            )
            refused[name] = error.problems
    return bound_ports, refused


def _taken_apart(whole: Type) -> tuple[Literal["table", "list"], list[str]] | None:
    """Returns what a value of ``whole`` gives when a node takes it apart into a ``Series`` of its rows or items.

    A problem uses this to suggest such a node.

    Returns:
        ``"table"`` or ``"list"``, and the fields of each row or item it gives. There are none for a table whose
        columns aren't known, or for a list whose items declare no fields. ``None`` for a type that's neither a table
        nor a list.
    """
    if whole.row is not None:
        return "table", list(whole.fields)
    item = _list_item(whole)
    return None if item is None else ("list", list(item.fields))


def _list_item(whole: Type) -> Type | None:
    """Returns the item type of ``whole`` when it is a list and nothing else, such as ``str`` for ``list[str]``.

    A bare ``list`` gives ``Any``. ``None`` for any other type, a union with a list in it too.
    """
    one = whole.options[0] if len(whole.options) == 1 else None
    if one is list or typing.get_origin(one) is list:
        return Type(next(iter(typing.get_args(one)), Any))
    return None


def _mismatch(node_id: str, port: Port, edge: Edge) -> Problem:
    """Returns the ``type_mismatch`` problem for ``edge`` into ``port``.

    Where one mistake explains it, the problem says the fix. A whole table or list wired to an input that takes one
    value needs a node first that takes it apart into a ``Series``. A table input wired to rows that lack one of
    its columns needs that column added. A ``Series`` wired to an input that takes a list of its items needs the
    input declared a ``Series``.
    """
    written, expected = str(edge.wired_to), _type_in_message(port.whole, port.whole.id)
    got_one = _type_in_message(edge.type, edge.type.text)
    got = f"Series[{got_one}]" if edge.per_item else got_one
    if got == expected:
        # two types that read alike differ below the top, like tables whose columns differ only in their choices
        expected = f"{expected} with other choices or limits"
    parts = _taken_apart(edge.type)
    if port.whole.row is not None:
        has = (edge.type.row or edge.type).fields
        missing = [column for column in port.whole.fields if column not in has]
        if has and missing:
            column_type = Type(port.whole.fields[missing[0]]).id
            return compile_problems.type_mismatch_missing_column(
                node_id,
                port.name,
                source=written,
                got=got,
                expected=expected,
                column=missing[0],
                column_type=column_type,
                has=list(has),
            )
    elif parts and not port.is_series and port.whole.refuses_as_a_list([]):
        return compile_problems.type_mismatch_whole_table_or_list(
            node_id,
            port.name,
            source=written,
            got=got,
            expected=expected,
            kind=parts[0],
            fields=parts[1],
        )
    item = _list_item(port.whole) if edge.per_item else None
    if item is not None and item.fits(edge.type) is not None:
        return compile_problems.type_mismatch_series_into_list(
            node_id, port.name, source=written, got=got, expected=expected, item=item.text
        )
    return compile_problems.type_mismatch(
        node_id, port.name, source=written, got=got, expected=expected
    )


def _type_in_message(value_type: Type, text: str) -> str:
    """Names a type in a ``type_mismatch`` message, or a ``type_mismatch_...`` one: by its values when it names them, else as ``text``.

    A ``Literal``, or a plain class with ``Param(choices=)``, is named by its values: ``Literal["ida", "bo"]`` is
    ``"ida" or "bo"``, where its id, ``str``, would say nothing of which values it takes. An enum, and a ``Literal``
    of an enum's members, keep their id, since the class is what an edge must give. Past five values the rest are
    counted: ``"a", "b", "c", "d", "e" or 295 more``.

    A type ``@node`` never read the choices of, like a host model's field, which is the host's own to check, is named
    as ``text`` when its choices can't be read, since a message never raises.
    """
    if any(issubclass(named, Enum) for named in value_type.classes):
        return text
    try:
        choices = value_type.choices
    except NodeDeclarationError:
        return text
    return text if choices is None else choices_in_message(choices)


def _field_type(value_type: Type, name: str) -> Type | None:
    """Returns the type of the field ``name`` of a value of type ``value_type``.

    Returns:
        For a ``TypedDict``, dataclass or pydantic model, the field's declared type. For a mapping, its value type.
        ``Any`` for a bare ``dict``, and for a value of any type. ``None`` when the type declares no such field,
        or declares no fields.
    """
    one = value_type.options[0] if len(value_type.options) == 1 else None
    if one is Any or one is dict:
        return Type(Any)
    if typing.get_origin(one) in (dict, Mapping):
        return Type(typing.get_args(one)[1])
    return Type(value_type.fields[name]) if name in value_type.fields else None


def _with_switch(
    node_id: str, node_record: NodeRecord, required_branches: frozenset[RequiredBranch | Switch]
) -> frozenset[RequiredBranch | Switch]:
    """Returns what a node needs to be called: what its inputs need, and its own ``Switch`` if the record switches
    it off."""
    if node_record.off:
        return required_branches | {Switch((node_id,))}
    return required_branches


def _drawn_here(branches: frozenset[RequiredBranch | Switch]) -> frozenset[RequiredBranch | Switch]:
    """Returns the branches of nodes drawn in the graph being compiled, leaving out those inside subgraph nodes."""
    return frozenset(branch for branch in branches if not inside_a_subgraph_node(branch.node))


def _never_together(
    a: frozenset[RequiredBranch | Switch], b: frozenset[RequiredBranch | Switch]
) -> bool:
    """Whether two sets of required branches can never both be taken.

    That's so when ``a`` needs one branch of a node and ``b`` a different branch of the same node. A ``Switch`` is
    no branch, so only the branches are compared.
    """
    return any(
        x.node == y.node and x.output != y.output
        for x in a
        if isinstance(x, RequiredBranch)
        for y in b
        if isinstance(y, RequiredBranch)
    )


def _reaches(start: str, goal: str, downstream: Mapping[str, list[str]], within: set[str]) -> bool:
    """Whether ``goal`` is downstream of ``start``, following only edges through the nodes in ``within``."""
    seen: set[str] = set()
    stack = list(downstream[start])
    while stack:
        n = stack.pop()
        if n == goal:
            return True
        if n in within and n not in seen:
            seen.add(n)
            stack.extend(downstream[n])
    return False
