"""``make_graph``, which writes a graph record from Python.

Writing a record by hand means spelling out every node, input entry and source. With ``make_graph`` you list the
nodes, and the edges if they aren't a simple chain. It fills in the rest: the edges of a chain, and the graph's
inputs and outputs.

This is the one place in conductor that reads a place in a graph from dotted text. ``"lines.result"`` is the output
``result`` of the node ``lines``. ``"shout.mark"`` is the input ``mark`` of ``shout``. ``"read.result.email"`` is
the field ``email`` of the value that ``read`` returns. No name may have a dot in it, so the text is cut at its
first two dots, and nothing has to be guessed.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, replace
from functools import partial
from itertools import pairwise
from types import MappingProxyType
from typing import Any

from pydantic import MISSING, JsonValue

from conductor._internal.base import (
    FIELD_SEPARATOR,
    Source,
    canonical_json,
    is_field,
    is_name,
    place_text,
)
from conductor._internal.graph import Graph, inputs_added_by_hooks
from conductor._internal.node import (
    Hook,
    NodeDefinition,
    SubgraphDefinition,
    hooks_of,
    input_default,
    input_names,
    output_names,
    required_constants,
    required_inputs,
)
from conductor._internal.problem import (
    InvalidCallError,
    Problem,
    call_problems,
    conductor_error,
)
from conductor._internal.record import (
    GraphRecord,
    RecordValidator,
    WrittenValuesValidator,
    refused_record,
)
from conductor._internal.registry import NodeRegistry

from .validator import ArgumentsValidator

#: The problem for a fault in the record the arguments write.
_refused = partial(refused_record, kind=call_problems.invalid_record_from_make_graph)


def make_graph(
    *nodes: NodeDefinition | tuple[str, NodeDefinition],
    edges: Sequence[tuple[str, str]] | None = None,
    constants: Mapping[str, object] = MappingProxyType({}),
    defaults: Mapping[str, object] = MappingProxyType({}),
    inputs: Mapping[str, str | Sequence[str]] = MappingProxyType({}),
    outputs: Mapping[str, str] = MappingProxyType({}),
) -> GraphRecord:
    """Writes a graph record from Python, so you don't have to write its JSON by hand.

    You pass the nodes, and it uses each one at its own version. Here are a few ways to call it::

        make_graph(lines, shout, join)                                # a chain
        make_graph(lines, shout, edges=[("lines.result", "shout.line")])
        make_graph(lines, shout, join, constants={"shout.mark": "?"})
        make_graph(read, send, edges=[("read.result.email", "send.to")])     # the field email of read's result
        make_graph(("a", shout), ("b", shout), edges=[("a.result", "b.line")])

    Node ids. A node's id in the graph is the one given with it, as in ``("a", shout)``, or else its definition's
    id. A definition used more than once with no id given becomes ``shout-1``, ``shout-2`` and so on, skipping any
    id another node already has.

    Edges. An edge is ``(output, input)``, each written ``"node.name"``. The output may be followed by one field of
    the value it returns. With no ``edges``, the nodes form a chain. Each node's one required input that an edge
    can feed, and that ``constants``, ``defaults`` and ``inputs`` don't name, gets an edge from the one output of the
    node before it. With ``edges``, those are all the edges. Nothing is ever matched by name.

    Constants and defaults. Both are keyed by ``"node.input"``. A constant is the input's value on every call. A
    default makes the input a graph input, with that value when the caller gives none. Each value is written into
    the record as JSON. A graph input's default is declared once, under the record's ``inputs``.

    Graph inputs and outputs. The record declares them for you. Each required input that gets nothing (no edge, no
    constant) becomes a graph input with the input's name, unless it's ``constant_only``. So does each key of
    ``defaults``. Each output of a node that no edge leaves becomes a graph output with the output's name. A node
    that any edge leaves gives none, not even an output no edge reads, such as a branch left unwired.
    ``inputs`` and ``outputs`` let you name some yourself, on top of those: ``inputs={"who": "greet.name"}``,
    ``inputs={"line": ["strip.line", "shout.line"]}`` for one graph input that feeds two inputs, or
    ``outputs={"long": "a.result"}``. An optional input named in ``inputs`` stays optional: its graph input takes
    the input's own default, or, for one graph input that feeds several, their default when they all declare the
    same one. Two graph inputs or outputs that would end up with one name are refused,
    unless ``inputs`` joins them.

    Hooks. The inputs and outputs a node's hooks give are ports like any other, in all of the above. ``make_graph``
    calls the hooks to learn them, as compiling does, with the node's constants and the types that arrive at it. A
    hook that fails, or isn't given a constant it reads, gives none, and compiling the record says why.
    ``make_graph`` raises it itself where a chain needs the ports, and beside ``hook_outputs_not_named``. The types a
    subgraph gives need the registry, so a hook gets ``Any`` for them here. Outputs a hook names by such a type must
    be named in ``outputs``.

    ``make_graph`` never wires a ``constant_only`` input or makes it a graph input by itself. If ``edges``,
    ``defaults`` or ``inputs`` do, they're written as given, and compiling the record reports
    ``input_takes_only_a_constant``.

    What is wrong with the graph itself shows up when you compile the record, in
    ``Graph.compile(record, registry).problems``: an input or output a node doesn't have, a value its type refuses, an
    edge between types that don't fit, or an unfinished graph.

    Raises:
        InvalidCallError: ``invalid_argument``, one for each argument that isn't of the type its annotation says,
            such as ``outputs=None``, before anything else is checked. Otherwise it lists every fault in writing the
            record:
            ``node_not_in_graph``: a place names a node that wasn't given.
            ``invalid_place``: a place isn't written ``"node.name"``.
            ``invalid_value``: a value has no JSON form, or has a set in it.
            ``graph_inputs_share_a_name`` or ``graph_outputs_share_a_name``: two graph inputs or outputs have one
            name.
            ``graph_input_given_two_defaults``: ``defaults=`` gives two inputs of one graph input different
            defaults, and a graph input has one.
            ``input_given_two_ways``: one input is given two of a constant, a graph input and edges, such as an
            edge in ``edges`` and a graph input in ``inputs``, or is named under two graph inputs in ``inputs``.
            ``invalid_record_from_make_graph``: the record itself is refused. For example, an edge is written twice,
            one id is given to two nodes, or a name isn't a valid name.
            ``not_a_chain``: there are no ``edges``, and the nodes can't be chained. The automatic graph
            inputs, and the outputs of every node but the last, aren't made then, since they would follow from the
            gap, so a clash among them isn't listed; ``inputs``, ``outputs`` and ``defaults`` are still checked.
            Where the gap is there because a hook gave no ports, the problems compiling reports for the hook's node
            are listed instead.
            An edge that can't be written, such as one that names a node that wasn't given, leaves out every
            automatic graph input and output the same way.
            ``hook_outputs_not_named``: a node's ``compute_outputs`` hook reads types and gives no outputs, and the
            graph has a subgraph, whose types aren't known here. ``edges`` has no edge out of the node, and
            ``outputs`` names none of its outputs. If the hook failed, its own problem is listed too, since it may have
            failed for another reason than the type.
        NodeDeclarationError: A node has a hook, and no registry could hold these nodes together, such as when two of
            them use two classes of one type id (``duplicate_type_id``).
    """
    arguments = ArgumentsValidator()(
        {
            "nodes": nodes,
            "edges": edges,
            "constants": constants,
            "defaults": defaults,
            "inputs": inputs,
            "outputs": outputs,
        }
    )
    problems: list[Problem] = []
    definitions = _by_id(arguments["nodes"], problems)
    parts = _Parts(
        definitions,
        {},
        _values_by_place("constants", arguments["constants"], definitions, problems),
        _values_by_place("defaults", arguments["defaults"], definitions, problems),
        _named_inputs(arguments["inputs"], definitions, problems),
    )
    drawn = arguments["edges"]
    sources_of, all_drawn = _sources_by_input(drawn or (), definitions, problems)
    parts, no_inputs = _with_added_inputs(parts, sources_of)
    if drawn is None:
        sources_of, all_drawn = _chain(parts, no_inputs, problems)
    # A chain with a gap, or an edge that can't be written, leaves inputs unwired and outputs unread. The automatic
    # graph inputs and outputs made from those would clash for that alone. So no automatic inputs are made then,
    # and automatic outputs only for the last node of a chain; inputs=, outputs= and defaults= are still checked.
    settled = definitions if all_drawn else ()
    written = parts.written(sources_of, settled, problems)
    led_out = {source.node for found in sources_of.values() for source in found}
    # A chain leads out of every node but its last, so only the last one's outputs are the graph's. An edge that
    # can't be written may have led out of any node, so then no node's are.
    if not all_drawn:
        led_out |= set(list(definitions)[:-1] if drawn is None else definitions)
    named = _named_outputs(arguments["outputs"], definitions, problems)
    unread = [node_id for node_id in definitions if node_id not in led_out]
    outputs_of, unknown = _outputs_of(parts, sources_of, settled, unread)
    # where no type is missing, a hook that gives no outputs is the graph's own fault, and compiling reports it
    named_nodes = {source.node for source in named.values()}
    problems += [
        problem
        for node_id, reasons in unknown.items()
        if node_id not in named_nodes
        if any(reason.type == call_problems.hook_outputs_not_named.type for reason in reasons)
        for problem in reasons
        if problem not in problems
    ]
    written["outputs"] = {
        name: {"node": source.node, "output": source.output, "field": source.field}
        for name, source in _graph_outputs(named, outputs_of, problems).items()
    }
    try:
        record = RecordValidator(_refused)(written)
    # such as an edge given twice, or a name that isn't valid
    except InvalidCallError as refused:
        # a chain through a node with a hook may have found them already
        problems += [problem for problem in refused.problems if problem not in problems]
    if problems:
        raise InvalidCallError(problems)
    return record


@dataclass(frozen=True, slots=True)
class _Parts:
    """What ``make_graph``'s arguments give the nodes, but for the edges and the graph outputs.

    Attributes:
        given: Each node's definition as ``make_graph`` is given it, by its id in the graph.
        extended: The definition with the inputs a node's hook adds, for each node whose hook has been asked, by id.
        constant_of: The value of each constant, by place.
        default_of: The value of each of ``defaults``, by place.
        names_of: The graph inputs that ``inputs`` names each input under, by place.
    """

    given: Mapping[str, NodeDefinition]
    extended: Mapping[str, NodeDefinition]
    constant_of: Mapping[tuple[str, str], Any]
    default_of: Mapping[tuple[str, str], Any]
    names_of: Mapping[tuple[str, str], list[str]]

    @property
    def definitions(self) -> dict[str, NodeDefinition]:
        """Each node's definition, by id, with every input known so far."""
        return {**self.given, **self.extended}

    @property
    def registry(self) -> NodeRegistry[None]:
        """The nodes as given, for the compiler to look up. Of two versions of one node it has the newest."""
        newest = {
            definition.id: definition
            for definition in sorted(self.given.values(), key=lambda each: each.version)
        }
        registry = NodeRegistry()
        registry.add(*newest.values())
        return registry

    def draft(
        self, sources_of: Mapping[tuple[str, str], list[Source]], settled: Collection[str]
    ) -> GraphRecord:
        """Returns the record as far as it is known, for the compiler to read. See ``written`` for the arguments.

        Raises:
            InvalidCallError: The record is refused, as the whole one will be.
        """
        return RecordValidator(_refused)(self.written(sources_of, settled, []))

    def written(
        self,
        sources_of: Mapping[tuple[str, str], list[Source]],
        settled: Collection[str],
        problems: list[Problem],
    ) -> dict[str, Any]:
        """Returns the record as plain data, with no graph outputs.

        Args:
            sources_of: The sources of the edges into each input, by place.
            settled: The nodes whose edges are all drawn. A required input of theirs that gets nothing becomes a graph
                input.
            problems: Where the faults go.
        """
        definitions, constant_of, default_of = self.definitions, self.constant_of, self.default_of
        graph_input_of = _graph_inputs(
            definitions,
            {place: names[0] for place, names in self.names_of.items()},
            constant_of.keys() | sources_of.keys(),
            default_of.keys(),
            settled,
            problems,
        )
        given = dict.fromkeys([*constant_of, *default_of, *sources_of, *graph_input_of])
        node_inputs = [
            (node_id, name)
            for node_id, definition in definitions.items()
            for name in input_names(definition)
        ]
        declared_at = {place: position for position, place in enumerate(node_inputs)}
        entries: dict[str, dict[str, dict[str, Any]]] = {node_id: {} for node_id in definitions}
        # each node's inputs in the order the node has them, then any it doesn't have, in the order they are gathered
        # here: constants, defaults, edges, then graph inputs
        for place in sorted(given, key=lambda place: declared_at.get(place, len(declared_at))):
            node_id, name = place
            # an input gets one thing: a constant, a graph input or the edges into it
            kinds = [kind for kind in (constant_of, graph_input_of, sources_of) if place in kind]
            names = self.names_of.get(place, [])
            if len(kinds) > 1 or len(names) > 1:
                ways = [
                    *(["constants"] if place in constant_of else []),
                    *(["defaults"] if place in default_of else []),
                    *(["inputs"] if len(names) == 1 else [f'inputs["{name}"]' for name in names]),
                    *(["edges"] if place in sources_of else []),
                ]
                problems.append(call_problems.input_given_two_ways(node_id, name, ways=ways))
            elif place in constant_of:
                entries[node_id][name] = {"constant": constant_of[place]}
            elif place in graph_input_of:
                entries[node_id][name] = {"graph_input": graph_input_of[place]}
            else:
                entries[node_id][name] = {"sources": sources_of[place]}
        return {
            "inputs": _declared_inputs(definitions, graph_input_of, default_of, problems),
            "nodes": {
                node_id: {
                    "node": definition.id,
                    "version": definition.version,
                    "inputs": entries[node_id],
                }
                for node_id, definition in definitions.items()
            },
        }


# -- what the hooks give ----------------------------------------------------


def _with_added_inputs(
    parts: _Parts, sources_of: Mapping[tuple[str, str], list[Source]]
) -> tuple[_Parts, dict[str, list[Problem]]]:
    """Asks the ``compute_added_inputs`` hooks for their inputs.

    Returns:
        ``parts`` with those inputs, and for each node whose hook gives none, by id, the problems that say why.
    """
    hooked = [id for id, given in parts.given.items() if "compute_added_inputs" in hooks_of(given)]
    if not hooked:
        return parts, {}
    try:
        record = parts.draft(sources_of, ())
    except InvalidCallError as refused:
        return parts, dict.fromkeys(hooked, refused.problems)
    extended: dict[str, NodeDefinition] = {}
    unknown: dict[str, list[Problem]] = {}
    for node_id, found in inputs_added_by_hooks(record, parts.registry).items():
        if isinstance(found, list):
            unknown[node_id] = _why_no_ports(parts.given[node_id], found)
        else:
            extended[node_id] = found
    return replace(parts, extended=extended), unknown


def _outputs_of(
    parts: _Parts,
    sources_of: Mapping[tuple[str, str], list[Source]],
    settled: Collection[str],
    node_ids: Collection[str],
) -> tuple[dict[str, tuple[str, ...]], dict[str, list[Problem]]]:
    """Returns the names of the outputs of each of ``node_ids``.

    A definition says its own outputs. A ``compute_outputs`` hook goes by the node's constants and by the types that
    arrive at it. So the record is compiled as far as it is known, and the compiled graph says what the hook gives.

    A subgraph's definition doesn't have the nodes inside it, so the types it gives are ``Any`` here, as any type the
    compiler doesn't know. A hook that gives no output for that is ``hook_outputs_not_named``.

    Args:
        parts: What the arguments give the nodes.
        sources_of: The sources of the edges into each input, by place.
        settled: The nodes whose edges are all in ``sources_of``. Every node that leads to one of ``node_ids`` is.
        node_ids: The nodes asked about.

    Returns:
        The names, by node id, and for each node whose hook gives none, the problems that say why.
    """
    names = {node_id: output_names(parts.given[node_id]) for node_id in node_ids}
    hooks = {
        id: hook for id in node_ids if (hook := hooks_of(parts.given[id]).get("compute_outputs"))
    }
    if not hooks:
        return names, {}
    try:
        record = parts.draft(sources_of, settled)
    except InvalidCallError as refused:
        return names, dict.fromkeys(hooks, refused.problems)
    graph = Graph.compile(record, parts.registry)
    nodes = graph.describe().nodes
    type_unknown = any(
        isinstance(given, SubgraphDefinition) and not nodes[node_id].found
        for node_id, given in parts.given.items()
    )
    unknown: dict[str, list[Problem]] = {}
    for node_id, hook in hooks.items():
        names[node_id] = tuple(nodes[node_id].outputs)
        if not nodes[node_id].found:
            own = [problem for problem in graph.problems if problem.loc[:2] == ("nodes", node_id)]
            unknown[node_id] = _why_no_ports(parts.given[node_id], own)
        if not names[node_id] and hook.reads_types and type_unknown:
            # a hook that failed may have failed for the type or for another reason, so both are told
            unknown.setdefault(node_id, []).append(call_problems.hook_outputs_not_named(node_id))
    return names, unknown


def _why_no_ports(definition: NodeDefinition, problems: Iterable[Problem]) -> list[Problem]:
    """Returns those of a node's ``problems`` that kept its hooks from giving ports.

    They are a hook's own failure, and a fault at an input whose constant a hook reads.
    """
    read = {name for hook in hooks_of(definition).values() for name in hook.value_inputs}
    return [
        problem
        for problem in problems
        if problem.type in Hook.failure_types or not read.isdisjoint(problem.loc[3:4])
    ]


# -- the places the arguments name ------------------------------------------


def _place(
    text: str,
    where: tuple[str | int, ...],
    definitions: Mapping[str, NodeDefinition],
    problems: list[Problem],
    *,
    field: bool = False,
) -> tuple[str, ...] | None:
    """Splits ``text``, a place in the graph, into its parts.

    ``"shout.mark"`` gives ``("shout", "mark")``. With ``field``, ``"read.result.email"`` gives
    ``("read", "result", "email")``. The node id and the name must each be a name (``is_name``), and a field must
    be one (``is_field``), so ``"greet.result~"`` isn't a place, since a name can't contain ``~``.

    This is where ``make_graph`` reads its dotted text, so it checks the parts here rather than in a validator: the
    record validator would see only the parts, and could not say which argument was written wrong.

    Returns:
        The parts, or ``None`` when the text isn't a valid place. Then a problem is added to ``problems``. It's
        ``invalid_place`` at ``where`` when the text isn't ``"node.name"`` (with ``field``, it may also be
        ``"node.name.field"``). It's ``node_not_in_graph`` there when the text names a node that wasn't given.
    """
    parts = tuple(text.split(FIELD_SEPARATOR, 2 if field else 1))
    if len(parts) < 2 or not all(map(is_name, parts[:2])) or not all(map(is_field, parts[2:])):
        problems.append(call_problems.invalid_place(*where, text=text))
        return None
    if parts[0] not in definitions:
        problems.append(call_problems.node_not_in_graph(*where, node_id=parts[0]))
        return None
    return parts


def _source(
    text: str,
    where: tuple[str | int, ...],
    definitions: Mapping[str, NodeDefinition],
    problems: list[Problem],
) -> Source | None:
    """Reads ``text`` as where an edge or a graph output gets its value, as ``_place`` reads it with a field.

    ``"read.result.email"`` gives ``Source("read", "result", "email")``. Returns ``None`` when ``_place`` refuses
    the text, with the problem added to ``problems``.
    """
    parts = _place(text, where, definitions, problems, field=True)
    return None if parts is None else Source(*parts)


def _sources_by_input(
    edges: Iterable[Sequence[str]],
    definitions: Mapping[str, NodeDefinition],
    problems: list[Problem],
) -> tuple[dict[tuple[str, str], list[Source]], bool]:
    """Returns the sources that ``edges`` lead into each input, by place, and whether every edge could be written.

    The faults of one that can't go to ``problems``.
    """
    sources_of: dict[tuple[str, str], list[Source]] = {}
    all_written = True
    for i, (source_text, target_text) in enumerate(edges):
        source = _source(source_text, ("edges", i, 0), definitions, problems)
        target = _place(target_text, ("edges", i, 1), definitions, problems)
        if source is None or target is None:
            all_written = False
        else:
            sources_of.setdefault((target[0], target[1]), []).append(source)
    return sources_of, all_written


def _values_by_place(
    kind: str,
    given: Mapping[str, Any],
    definitions: Mapping[str, NodeDefinition],
    problems: list[Problem],
) -> dict[tuple[str, str], Any]:
    """Returns the ``constants`` or ``defaults`` given to ``make_graph``, keyed by place.

    ``kind`` says which of the two ``given`` is. ``WrittenValuesValidator`` converts each value to the JSON the
    record stores. Faults go to ``problems``.
    """
    by_node: dict[str, dict[str, Any]] = {}
    for key, value in given.items():
        place = _place(key, (kind, key), definitions, problems)
        if place is not None:
            by_node.setdefault(place[0], {})[place[1]] = value
    written: dict[tuple[str, str], Any] = {}
    for node_id, named in by_node.items():
        try:
            written |= {
                (node_id, name): value
                for name, value in WrittenValuesValidator(node_id)(named).items()
            }
        except InvalidCallError as refused:
            problems += refused.problems
    return written


def _named_inputs(
    named: Mapping[str, Sequence[str]],
    definitions: Mapping[str, NodeDefinition],
    problems: list[Problem],
) -> dict[tuple[str, str], list[str]]:
    """Returns the graph inputs that ``make_graph``'s ``inputs`` names each input under, keyed by place.

    ``inputs={"line": ["strip.line", "shout.line"]}`` gives ``{("strip", "line"): ["line"], ("shout", "line"):
    ["line"]}``. A place that ``_place`` refuses is left out, and its problem goes to ``problems``. A place named
    under two graph inputs keeps both, in the order ``inputs`` gives them, so ``input_given_two_ways`` names each.
    """
    names_of: dict[tuple[str, str], list[str]] = {}
    for name, texts in named.items():
        for text in texts:
            place = _place(text, ("inputs", name), definitions, problems)
            if place is not None and name not in (
                names := names_of.setdefault((place[0], place[1]), [])
            ):
                names.append(name)
    return names_of


def _graph_inputs(
    definitions: Mapping[str, NodeDefinition],
    named_of: Mapping[tuple[str, str], str],
    filled: Set[tuple[str, str]],
    defaulted: Set[tuple[str, str]],
    settled: Collection[str],
    problems: list[Problem],
) -> dict[tuple[str, str], str]:
    """Returns the graph input each input becomes, keyed by place.

    First come the ones ``inputs`` gives (``named_of``). Then, under the input's own name, every key of
    ``defaults`` (``defaulted``), and every required input of the nodes in ``settled`` that gets nothing else (isn't in
    ``filled``). An input of any other node may only look unwired, since an edge into it is still missing.

    If two of those automatic graph inputs share a name, or one shares a name with a graph input that ``inputs``
    gives, ``graph_inputs_share_a_name`` goes to ``problems``.
    """
    graph_input_of = dict(named_of)
    named = set(named_of.values())
    open_inputs = [
        (node_id, name)
        for node_id, definition in definitions.items()
        if node_id in settled
        for name in required_inputs(definition)
        if (node_id, name) not in filled
    ]
    automatic = [
        place for place in dict.fromkeys([*defaulted, *open_inputs]) if place not in graph_input_of
    ]
    counts = Counter([name for _, name in automatic])
    for name, count in counts.items():
        if count > 1 or name in named:
            places = [
                place_text((node_id,), input_name)
                for node_id, input_name in automatic
                if input_name == name
            ]
            places += [
                place_text((node_id,), input_name)
                for (node_id, input_name), given in graph_input_of.items()
                if given == name
            ]
            problems.append(
                call_problems.graph_inputs_share_a_name(
                    "inputs", name, graph_input=name, inputs=places
                )
            )
    return {**graph_input_of, **{(node_id, name): name for node_id, name in automatic}}


def _declared_inputs(
    definitions: Mapping[str, NodeDefinition],
    graph_input_of: Mapping[tuple[str, str], str],
    default_of: Mapping[tuple[str, str], JsonValue],
    problems: list[Problem],
) -> dict[str, dict[str, JsonValue]]:
    """Returns the graph inputs the record declares, by name, each with its default if it has one.

    A graph input takes the default that ``defaults=`` gives on any of its inputs. When ``defaults=`` gives two of
    them different ones, ``graph_input_given_two_defaults`` goes to ``problems``. Else it takes the default its
    inputs declare themselves, when each of them declares the same one, so it stays as optional as they are:
    ``shout(text, mark: str = "!")`` with ``inputs={"m": "shout.mark"}`` has the graph input ``m``, with the default
    ``"!"``. Else it is required.
    """
    inputs_of: dict[str, list[tuple[str, str]]] = {}
    for place, name in graph_input_of.items():
        inputs_of.setdefault(name, []).append(place)
    declared: dict[str, dict[str, JsonValue]] = {}
    for name, inputs in inputs_of.items():
        defaulted = [place for place in inputs if place in default_of]
        given = {canonical_json(default_of[place]): default_of[place] for place in defaulted}
        own = [
            default
            for node_id, input_name in inputs
            if (default := input_default(definitions[node_id], input_name)) is not MISSING
        ]
        declared[name] = {}
        if len(given) > 1:
            problems.append(
                call_problems.graph_input_given_two_defaults(
                    "inputs",
                    name,
                    graph_input=name,
                    inputs=[
                        place_text((node_id,), input_name) for node_id, input_name in defaulted
                    ],
                )
            )
        elif given:
            [declared[name]["default"]] = given.values()
        elif len(own) == len(inputs) and len(set(map(canonical_json, own))) == 1:
            declared[name]["default"] = own[0]
    return declared


def _named_outputs(
    named: Mapping[str, str],
    definitions: Mapping[str, NodeDefinition],
    problems: list[Problem],
) -> dict[str, Source]:
    """Returns the graph outputs that ``make_graph``'s ``outputs`` names, by name.

    One whose place ``_source`` refuses is left out, and its problem goes to ``problems``.
    """
    sources = {
        name: _source(text, ("outputs", name), definitions, problems)
        for name, text in named.items()
    }
    return {name: source for name, source in sources.items() if source is not None}


def _graph_outputs(
    declared: Mapping[str, Source],
    outputs_of: Mapping[str, tuple[str, ...]],
    problems: list[Problem],
) -> dict[str, Source]:
    """Returns the graph outputs, by name.

    First come the ones ``outputs`` gives (``declared``). Then every output of a node that no edge leaves
    (``outputs_of``), under the output's own name.

    If two of those automatic graph outputs share a name, or one shares a name with an output in ``declared``,
    ``graph_outputs_share_a_name`` goes to ``problems``.
    """
    taken = {(source.node, source.output) for source in declared.values()}
    leaves = [
        (node_id, output)
        for node_id, outputs in outputs_of.items()
        for output in outputs
        if (node_id, output) not in taken
    ]
    counts = Counter(output for _, output in leaves)
    for name, count in counts.items():
        if count > 1 or name in declared:
            places = [
                place_text((node_id,), output) for node_id, output in leaves if output == name
            ] + ([str(declared[name])] if name in declared else [])
            problems.append(
                call_problems.graph_outputs_share_a_name(
                    "outputs", name, graph_output=name, outputs=places
                )
            )
    return {
        **declared,
        **{
            output: Source(node_id, output)
            for node_id, output in leaves
            if counts[output] == 1 and output not in declared
        },
    }


def _by_id(
    nodes: Sequence[NodeDefinition | tuple[str, NodeDefinition]], problems: list[Problem]
) -> dict[str, NodeDefinition]:
    """Returns each node's definition, keyed by its id in the graph.

    The id is the one given with the node, or else its definition's id. A definition used more than once with no id
    given is numbered ``-1``, ``-2`` and so on. One id given to two nodes goes to ``problems``.
    """
    given = [node[0] for node in nodes if isinstance(node, tuple)]
    bare = Counter(node.id for node in nodes if not isinstance(node, tuple))
    taken = {*given, *(definition_id for definition_id, count in bare.items() if count == 1)}
    numbered: Counter[str] = Counter()
    by_id: dict[str, NodeDefinition] = {}
    for node in nodes:
        node_id, definition = node if isinstance(node, tuple) else (node.id, node)
        while (
            not isinstance(node, tuple)
            and bare[definition.id] > 1
            and (node_id == definition.id or node_id in taken)
        ):
            numbered[definition.id] += 1
            node_id = f"{definition.id}-{numbered[definition.id]}"
        if node_id in by_id:
            problems.append(
                _refused(
                    conductor_error(
                        "repeated_key", "the id '{id}' is given to two nodes", {"id": node_id}
                    ),
                    "nodes",
                    node_id,
                )
            )
        taken.add(node_id)
        by_id[node_id] = definition
    return by_id


def _chain(
    parts: _Parts, no_inputs: Mapping[str, list[Problem]], problems: list[Problem]
) -> tuple[dict[tuple[str, str], list[Source]], bool]:
    """Chains the nodes, with one edge from each node into the next.

    Between two nodes, the edge goes from the first node's one output into the second node's one required input that
    ``constants``, ``defaults`` and ``inputs`` don't give. A subgraph is chained the same way, by the graph inputs and
    outputs its record declares.

    If two nodes can't be joined that way, ``not_a_chain`` goes to ``problems``, or ``not_a_chain_constant_only`` when
    the only required inputs left take only a constant. If that is because a hook of one of them gave no ports, the
    problems that say why go there instead.

    Args:
        parts: What the arguments give the nodes.
        no_inputs: The nodes whose added inputs aren't known, each with the problems that say why.
        problems: Where the faults go.

    Returns:
        The source of the edge into each input, by place, and whether every two nodes were joined.
    """
    filled = parts.constant_of.keys() | parts.default_of.keys() | parts.names_of.keys()
    sources_of: dict[tuple[str, str], list[Source]] = {}
    definitions = parts.definitions
    chain = list(definitions)
    all_joined = True
    for i, (before, after) in enumerate(pairwise(chain), start=1):
        # the nodes up to this one are wired, so what arrives at it is known
        outputs_of, no_outputs = _outputs_of(parts, sources_of, chain[:i], [before])
        outputs, definition = list(outputs_of[before]), definitions[after]
        open_inputs = [name for name in required_inputs(definition) if (after, name) not in filled]
        needs_constant = [
            name for name in required_constants(definition) if (after, name) not in filled
        ]
        if len(outputs) == 1 and len(open_inputs) == 1:
            sources_of[after, open_inputs[0]] = [Source(before, outputs[0])]
            continue
        all_joined = False
        unknown = [*no_outputs.get(before, ()), *no_inputs.get(after, ())]
        if not open_inputs and needs_constant:
            problems.append(
                call_problems.not_a_chain_constant_only(after, before=before, inputs=needs_constant)
            )
        elif unknown:
            # a node between two others may be refused on both sides
            problems += [problem for problem in unknown if problem not in problems]
        else:
            problems.append(
                call_problems.not_a_chain(after, before=before, inputs=open_inputs, outputs=outputs)
            )
    return sources_of, all_joined
