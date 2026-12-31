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
from conductor._internal.graph import Graph, GraphNodeDescription, inputs_added_by_hooks
from conductor._internal.node import (
    NodeDefinition,
    SubgraphDefinition,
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
    GraphInputEntry,
    GraphRecord,
    RecordValidator,
    SourcesEntry,
    WrittenValuesValidator,
    graph_inputs_taken,
    refused_record,
)
from conductor._internal.registry import NodeRegistry

from .validator import ArgumentsValidator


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
    hook that fails, or isn't given a constant it reads, gives none, and compiling the record says why. One thing it
    can't know is the types a subgraph gives, since those need the registry. So a hook that reads types, on a node
    that a subgraph leads to, needs its outputs named in ``outputs``, or an edge out of the node in ``edges``.

    ``make_graph`` never wires a ``constant_only`` input or makes it a graph input by itself. If ``edges``,
    ``defaults`` or ``inputs`` do, they're written as given, and compiling the record reports
    ``input_takes_only_a_constant``.

    The record is returned as written, with whatever compiling has to say of it left to you. An input or output a node doesn't have, a value its type refuses, an edge
    between types that don't fit, or an unfinished graph shows up later, in
    ``Graph.compile(record, registry).problems``.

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
            ``hook_outputs_not_named``: a node's ``compute_outputs`` hook reads types that a subgraph gives, so its
            outputs aren't known. ``edges`` has no edge out of the node, and ``outputs`` names none of its outputs.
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
        _values_by_place("constants", arguments["constants"], definitions, problems),
        _values_by_place("defaults", arguments["defaults"], definitions, problems),
        _named_inputs(arguments["inputs"], definitions, problems),
    )
    drawn = arguments["edges"]
    sources_of, all_drawn = _sources_by_input(drawn or (), definitions, problems)
    parts, why_not = _with_added_inputs(parts, sources_of)
    if drawn is None:
        sources_of, all_drawn = _chain(parts, why_not, problems)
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
    outputs_of = _outputs_of(parts, sources_of, settled, unread)
    written["outputs"] = {
        name: {"node": source.node, "output": source.output, "field": source.field}
        for name, source in _graph_outputs(named, outputs_of, problems).items()
    }
    try:
        record = RecordValidator(call_problems.invalid_record_from_make_graph)(written)
    # such as an edge given twice, or a name that isn't valid
    except InvalidCallError as refused:
        problems += refused.problems
    if problems:
        raise InvalidCallError(problems)
    return record


@dataclass(frozen=True, slots=True)
class _Parts:
    """What ``make_graph``'s arguments give the nodes, but for the edges and the graph outputs.

    Attributes:
        definitions: Each node's definition, by its id in the graph. Once ``_with_added_inputs`` has been called, it has
            the inputs the node's hook adds too.
        constant_of: The value of each constant, by place.
        default_of: The value of each of ``defaults``, by place.
        names_of: The graph inputs that ``inputs`` names each input under, by place.
    """

    definitions: Mapping[str, NodeDefinition]
    constant_of: Mapping[tuple[str, str], Any]
    default_of: Mapping[tuple[str, str], Any]
    names_of: Mapping[tuple[str, str], list[str]]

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


def _registry_of(definitions: Mapping[str, NodeDefinition]) -> NodeRegistry[None]:
    """Returns a registry of the nodes ``make_graph`` is given, for the compiler to look them up in.

    Of two versions of one node it has the newest, which has the older one in its ``versions``.
    """
    newest: dict[str, NodeDefinition] = {}
    for definition in definitions.values():
        held = newest.setdefault(definition.id, definition)
        if definition.version > held.version:
            newest[definition.id] = definition
    registry = NodeRegistry()
    registry.add(*newest.values())
    return registry


def _with_added_inputs(
    parts: _Parts, sources_of: Mapping[tuple[str, str], list[Source]]
) -> tuple[_Parts, dict[str, list[Problem]]]:
    """Returns ``parts`` with the inputs that ``compute_added_inputs`` hooks add in the definitions.

    It returns the nodes whose inputs can't be worked out too, each with the problems that say why. Those problems
    are about the graph, not the call, so compiling the record reports them.
    """
    if all(definition.compute_added_inputs is None for definition in parts.definitions.values()):
        return parts, {}
    try:
        record = RecordValidator()(parts.written(sources_of, (), []))
    except InvalidCallError:  # the whole record is refused for the same, and make_graph raises that
        return parts, {}
    definitions, why_not = dict(parts.definitions), dict[str, list[Problem]]()
    for node_id, found in inputs_added_by_hooks(record, _registry_of(definitions)).items():
        if isinstance(found, list):
            why_not[node_id] = found
        else:
            definitions[node_id] = found
    return replace(parts, definitions=definitions), why_not


def _outputs_of(
    parts: _Parts,
    sources_of: Mapping[tuple[str, str], list[Source]],
    settled: Collection[str],
    node_ids: Collection[str],
) -> dict[str, tuple[str, ...] | list[Problem]]:
    """Returns the names of the outputs of each of ``node_ids``, or the problems that say why they aren't known.

    A definition says its own outputs. A ``compute_outputs`` hook goes by the node's constants and by the types that
    arrive at it. So the record is written as far as it is known and compiled, and the compiled graph says what the
    hook gives.

    A subgraph's definition doesn't have the definitions of the nodes inside it. The types it gives are known only
    where ``make_graph`` is given those nodes too. So a hook that reads types can't be called for a node that a
    subgraph leads to, and the problem is ``hook_outputs_not_named``.

    Args:
        parts: What the arguments give the nodes.
        sources_of: The sources of the edges into each input, by place.
        settled: The nodes whose edges are all in ``sources_of``. Every node that leads to one of ``node_ids`` is.
        node_ids: The nodes asked about.
    """
    outputs: dict[str, tuple[str, ...] | list[Problem]] = {
        node_id: output_names(parts.definitions[node_id]) for node_id in node_ids
    }
    hooks = {
        node_id: hook
        for node_id in node_ids
        if (hook := parts.definitions[node_id].compute_outputs) is not None
    }
    if not hooks:
        return outputs
    try:
        record = RecordValidator(call_problems.invalid_record_from_make_graph)(
            parts.written(sources_of, settled, [])
        )
    except InvalidCallError as refused:
        return {**outputs, **dict.fromkeys(hooks, refused.problems)}
    nodes = Graph.compile(record, _registry_of(parts.definitions)).describe().nodes
    types_not_known = _after_unknown_subgraphs(parts.definitions, record, nodes)
    for node_id, hook in hooks.items():
        # first, since the hook may have failed for that alone
        if hook.reads_types and node_id in types_not_known:
            outputs[node_id] = [call_problems.hook_outputs_not_named(node_id)]
        elif not nodes[node_id].found:
            outputs[node_id] = nodes[node_id].problems
        else:
            outputs[node_id] = tuple(output.name for output in nodes[node_id].outputs)
    return outputs


def _after_unknown_subgraphs(
    definitions: Mapping[str, NodeDefinition],
    record: GraphRecord,
    nodes: Mapping[str, GraphNodeDescription],
) -> set[str]:
    """Returns the subgraph nodes that didn't compile, and every node a type may reach from one of them.

    A type reaches a node by an edge, or by a graph input that the subgraph takes too, since a graph input has the
    narrowest type of the inputs it feeds.

    Args:
        definitions: Each node's definition, by id.
        record: The record so far.
        nodes: Its nodes as compiled, each after the nodes it reads from.
    """
    reached = {
        node_id
        for node_id, node in nodes.items()
        if not node.found and isinstance(definitions[node_id], SubgraphDefinition)
    }
    shared = graph_inputs_taken(record.nodes[node_id] for node_id in reached)
    for node_id in nodes:
        for entry in record.nodes[node_id].inputs.values():
            match entry:
                case GraphInputEntry(graph_input=name) if name in shared:
                    reached.add(node_id)
                case SourcesEntry(sources=sources) if any(s.node in reached for s in sources):
                    reached.add(node_id)
                case _:
                    pass
    return reached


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
        ``"node.name.field"``). It's ``node_not_in_graph`` when the text names a node that wasn't given.
    """
    parts = tuple(text.split(FIELD_SEPARATOR, 2 if field else 1))
    if len(parts) < 2 or not all(map(is_name, parts[:2])) or not all(map(is_field, parts[2:])):
        problems.append(call_problems.invalid_place(*where, text=text))
        return None
    if parts[0] not in definitions:
        problems.append(call_problems.node_not_in_graph(parts[0], node_id=parts[0]))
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
                call_problems.graph_inputs_share_a_name("inputs", name, name=name, inputs=places)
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
                    name=name,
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
    outputs_of: Mapping[str, tuple[str, ...] | list[Problem]],
    problems: list[Problem],
) -> dict[str, Source]:
    """Returns the graph outputs, by name.

    First come the ones ``outputs`` gives (``declared``). Then every output of a node that no edge leaves
    (``outputs_of``), under the output's own name.

    A node whose outputs aren't known has no automatic ones. Where compiling the record reports why, nothing is said
    here. ``hook_outputs_not_named`` is what compiling can't report, so it goes to ``problems``, unless ``declared``
    names an output of the node.

    If two of those automatic graph outputs share a name, or one shares a name with an output in ``declared``,
    ``graph_outputs_share_a_name`` goes to ``problems``.
    """
    named_nodes = {source.node for source in declared.values()}
    taken = {(source.node, source.output) for source in declared.values()}
    leaves: list[tuple[str, str]] = []
    for node_id, outputs in outputs_of.items():
        if isinstance(outputs, tuple):
            leaves += [(node_id, output) for output in outputs if (node_id, output) not in taken]
        elif node_id not in named_nodes:
            problems += [p for p in outputs if p.type == call_problems.hook_outputs_not_named.code]
    counts = Counter(output for _, output in leaves)
    for name, count in counts.items():
        if count > 1 or name in declared:
            places = [
                place_text((node_id,), output) for node_id, output in leaves if output == name
            ] + ([str(declared[name])] if name in declared else [])
            problems.append(
                call_problems.graph_outputs_share_a_name("outputs", name, name=name, outputs=places)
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
                refused_record(
                    conductor_error(
                        "repeated_key", "the id '{id}' is given to two nodes", {"id": node_id}
                    ),
                    "nodes",
                    node_id,
                    kind=call_problems.invalid_record_from_make_graph,
                )
            )
        taken.add(node_id)
        by_id[node_id] = definition
    return by_id


def _chain(
    parts: _Parts, why_not: Mapping[str, list[Problem]], problems: list[Problem]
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
        why_not: The nodes whose added inputs aren't known, each with the problems that say why.
        problems: Where the faults go.

    Returns:
        The source of the edge into each input, by place, and whether every two nodes were joined.
    """
    filled = parts.constant_of.keys() | parts.default_of.keys() | parts.names_of.keys()
    sources_of: dict[tuple[str, str], list[Source]] = {}
    chain = list(parts.definitions)
    all_joined = True
    for i, (before, after) in enumerate(pairwise(chain), start=1):
        # the nodes up to this one are wired, so what arrives at it is known
        found = _outputs_of(parts, sources_of, chain[:i], [before])[before]
        outputs = list(found) if isinstance(found, tuple) else []
        definition = parts.definitions[after]
        open_inputs = [name for name in required_inputs(definition) if (after, name) not in filled]
        needs_constant = [
            name for name in required_constants(definition) if (after, name) not in filled
        ]
        if len(outputs) == 1 and len(open_inputs) == 1:
            sources_of[after, open_inputs[0]] = [Source(before, outputs[0])]
            continue
        all_joined = False
        unknown = [*(found if isinstance(found, list) else ()), *why_not.get(after, ())]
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
