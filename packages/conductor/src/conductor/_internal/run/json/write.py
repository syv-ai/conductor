"""Writes a run as JSON (``run_to_json``), a complete run's graph outputs as JSON (``outputs_to_json``), every
node's outputs so far as JSON (``results_to_json``), and the outputs a person's answer gave one call
(``answer_to_json``).

``saved_run`` turns the run into a ``SavedRun``, which the graph's codec then writes as text. This package is the
run's own JSON form, so it reads every field of the ``Run``, the private ones too, as ``read.py`` builds a ``Run`` from
them.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, assert_never

import pydantic_core
from pydantic import JsonValue
from pydantic_core import PydanticSerializationError

from conductor._internal.base import SKIPPED, ItemIndexes, NodePath, place_text
from conductor._internal.graph import Edge, Graph
from conductor._internal.port import Port
from conductor._internal.problem import Problem, RunError, reading_problems
from conductor._internal.types import Type

from ..blueprint import BlueprintFunctionNode, outcome_loc
from ..outcome import Done, Failed, NoneInput, Outcome, Skipped, Unanswered
from ..outcomes import RunOutcomes
from ..results import result_edges
from ..reuse import Entries
from .codec import RunCodec, saved_type
from .type import (
    SAVED_DONE,
    SAVED_RUN_FORMAT,
    SAVED_SKIPPED,
    SavedOutcomes,
    SavedOutcomeState,
    SavedReusable,
    SavedRun,
)

if TYPE_CHECKING:
    from ..type import Run


def run_to_json(run: Run) -> str:
    r"""Returns the whole run as JSON text.

    For the finished README run on ``"a\nb\nc"``, the text starts
    ``{"format":1,"graph":"<16 hex characters>","ended_early":null,"max_items":null,"inputs":{"text":"a\nb\nc"},`` and goes on
    with every node's outcomes. ``SavedRun`` shows all of it.

    Raises:
        RunError: ``run_unwritable``, naming the input or output, if a value can't be written as JSON.
            ``run_unwritable_message`` if they all can, so what a node said in an ``Ask`` can't.
    """
    saved, codec = saved_run(run), run.graph._codec
    try:
        return codec.write(saved)
    except PydanticSerializationError:
        where = first_unwritable_value(codec, saved, run.graph._blueprint.function_nodes)
        problem = (
            reading_problems.run_unwritable_message("saved_run")
            if where is None
            else reading_problems.run_unwritable("saved_run", where, where=where)
        )
        raise RunError(problem) from None


def outputs_to_json(run: Run) -> str:
    """Returns the graph outputs of a complete run (``run.outputs``) as JSON text, by name.

    For the README run, it returns ``{"result":"A!+B!+C!"}``. Each value is written by its output's type, the same
    way a saved run writes it. A table is written as its columns, ``inf`` and ``nan`` as text, and a host's own type
    by its own schema.

    Raises:
        RunError: The run isn't complete. Or ``run_unwritable``, naming the output, if a value can't be written as JSON.
    """
    graph = run.graph
    written = {
        name: _shown_as_json(run, graph._edge_reading(name), value, ("outputs", name), name)
        for name, value in run.outputs.items()
    }
    return pydantic_core.to_json(written).decode()


def results_to_json(run: Run) -> str:
    """Returns every node's outputs so far (``run.results``) as JSON text, by the node's path and output name.

    For the README run, it starts ``{"lines":{"result":["a","b","c"]},"shout":{"result":["A!","B!","C!"]},``. Each
    value is written by its output's type, as ``outputs_to_json`` writes a graph output. A value ``run.results``
    shows as ``None`` is ``null``.

    Raises:
        RunError: ``run_unwritable``, naming the node and output, if a value can't be written as JSON.
    """
    results = run.results
    written = {
        node: {
            output: None
            if edge is None
            else _shown_as_json(
                run,
                edge,
                results[node][output],
                ("results", node, output),
                place_text((node,), output),
            )
            for output, edge in edges.items()
        }
        for node, edges in result_edges(run.graph._blueprint)
    }
    return pydantic_core.to_json(written).decode()


def _shown_as_json(run: Run, edge: Edge, value: Any, loc: tuple[str, ...], where: str) -> JsonValue:
    """Returns one output, as ``run.results`` shows it, as JSON data written by the output's type.

    The type is the one a saved run writes a call's value by (``saved_type``), in one list, or ``None`` in its
    place, for each loop the function node behind the output is inside. So ``shout.result``, a ``str`` called once
    per line, is written as a ``list[str | None] | None``.

    Args:
        run: The run.
        edge: The edge that reads the whole output (``edge_reading``).
        value: The output as ``run.results`` or ``run.outputs`` shows it.
        loc: Where a ``run_unwritable`` problem says the value is.
        where: The same place as one text.

    Raises:
        RunError: ``run_unwritable`` if the value can't be written as JSON.
    """
    function = run.graph._blueprint.function_nodes[edge.node]
    hint: Any = saved_type(function.compiled_node.outputs[edge.output]).hint
    for _ in function.loops:
        hint = list[hint] | None
    try:
        return Type(hint).to_json(value)
    except PydanticSerializationError:
        raise RunError(reading_problems.run_unwritable(*loc, where=where)) from None


def saved_run(run: Run) -> SavedRun:
    """Returns ``run`` as a ``SavedRun``, ready for its graph's codec to write as JSON.

    For the README run, ``saved_run(run).outcomes["shout"]`` has ``states=["done", "done", "done"]`` and
    ``outputs={"result": ["A!", "B!", "C!"]}``. It is equal to what the codec would read back from the JSON.

    Only function nodes are saved, since only they are called. A node inside a subgraph is saved like any other,
    under its node path as text (``"loud/shout"``). A node with no outcome and nothing to reuse has no key at all.
    """
    outcomes, reusable = run._outcomes, run._reusable
    kept = {place_text(path): written for path, written in reusable.kept.items()}
    function_nodes = outcomes.blueprint.function_nodes
    names = {path: place_text(path) for path in function_nodes}
    saved = {
        names[path]: saved_outcomes(
            SavedOutcomes,
            node.compiled_node.outputs,
            _outcomes_by_call_number(outcomes, node),
        )
        for path, node in function_nodes.items()
        if outcomes.of(path)
    }
    saved_reusables = {}
    for path, node in function_nodes.items():
        if entries := reusable.entries(path):
            saved_reusables[names[path]] = saved_reusable(node.compiled_node.outputs, entries)
    return SavedRun.model_construct(
        format=SAVED_RUN_FORMAT,
        graph=run.graph.fingerprint,
        # a resume still going is never saved
        ended_early=None if run._last_resume == "running" else run._last_resume,
        max_items=run.max_items,
        unfinished=kept if outcomes.is_unfinished else None,
        # every graph input that has a value, those with their default too, so that a run reads back with the values it
        # was called with
        inputs=dict(outcomes.graph_inputs),
        outcomes=saved,
        reusable=saved_reusables,
        complete=[names[path] for path in function_nodes if path in run._complete_nodes],
    )


def answer_to_json(
    codec: RunCodec, node: BlueprintFunctionNode, item_indexes: ItemIndexes, answered: Done
) -> dict[str, Any]:
    """Returns the outputs a person's answer gave one call, by output name, as JSON data.

    Each value is written as a saved run writes the call's outputs, by the graph's codec. A branch the answer
    left out, ``SKIPPED``, is left out here too. ``Done({"result": True})`` gives ``{"result": True}``.

    Args:
        codec: The graph's codec.
        node: The node that asked.
        item_indexes: Which call of the node it was.
        answered: The call's outcome.

    Raises:
        RunError: ``run_unwritable``, naming the call and the output, if a value can't be written as JSON.
    """
    answer: dict[str, Any] = {}
    # each on its own, so the one that can't be written is named
    for name, output in node.compiled_node.outputs.items():
        saved = saved_outcomes(SavedOutcomes, {name: output}, [answered])
        if name in saved.skipped:
            continue
        try:
            written = codec.outputs_as_json(place_text(node.node_path), saved)
        except PydanticSerializationError:
            loc = outcome_loc(node, item_indexes)
            raise RunError(
                reading_problems.run_unwritable("asked", *loc, name, where=place_text(loc, name))
            ) from None
        answer[name] = written[name][0]
    return answer


def _outcomes_by_call_number(
    outcomes: RunOutcomes, node: BlueprintFunctionNode
) -> list[Outcome | None]:
    """Returns the outcomes of ``node`` as a list with one entry per call, in the order of the calls' item indexes.

    An entry's place is its call's call number, and ``None`` is a call that has no outcome yet. For ``shout`` after
    two of its three calls, it is ``[Done(...), Done(...), None]``.
    """
    of_node = outcomes.of(node.node_path)
    return [of_node.get(item_indexes) for item_indexes in outcomes.item_indexes(node.loops)[0]]


def saved_outcomes[S: SavedOutcomes](
    saved_class: type[S], outputs: Mapping[str, Port], outcomes: list[Outcome | None]
) -> S:
    """Returns the outcomes of one node the way a saved run writes them: a list per output, with an entry per call.

    ``[Done({"result": "A!"}), NoneInput({"result": None}, "line"), Done({"result": "C!"})]`` becomes
    ``saved_class(states=["done", None, "done"], outputs={"result": ["A!", None, "C!"]}, fingerprints=[fp_a, None,
    fp_c], none_inputs={1: "line"})``.

    Args:
        saved_class: ``SavedOutcomes``, or ``SavedReusable`` for the outcomes a run may reuse.
        outputs: The node's outputs, by name.
        outcomes: The outcomes in call-number order, with ``None`` for a call with no outcome.
    """
    states: list[SavedOutcomeState | None] = []
    fingerprints: list[str | None] = []
    values_by_output: dict[str, list[Any]] = {name: [] for name in outputs}
    questions: dict[int, Unanswered] = {}
    none_inputs: dict[int, str] = {}
    failed: dict[int, Problem] = {}
    for call_number, outcome in enumerate(outcomes):
        match outcome:
            case Done():
                states.append(SAVED_DONE)
                fingerprints.append(outcome.fingerprint)
                if outcome.asked is not None:  # an answer keeps what the person was shown
                    questions[call_number] = outcome.asked
                for name, values in values_by_output.items():
                    values.append(outcome.outputs[name])
                continue
            case Skipped():
                states.append(SAVED_SKIPPED)
                fingerprints.append(None)
            case Unanswered():
                states.append(None)
                fingerprints.append(outcome.fingerprint)
                questions[call_number] = outcome
            case NoneInput():
                states.append(None)
                fingerprints.append(None)
                none_inputs[call_number] = outcome.input
            case Failed():
                states.append(None)
                fingerprints.append(None)
                failed[call_number] = outcome.cause
            case None:
                states.append(None)
                fingerprints.append(None)
            case _:
                assert_never(outcome)
        for values in values_by_output.values():  # only a done call has its outputs saved
            values.append(None)
    skipped: dict[str, list[int]] = {}
    skipped_items: dict[str, dict[int, list[int]]] = {}
    for name, output in outputs.items():
        values = values_by_output[name]
        skipped_calls = [
            call_number for call_number, value in enumerate(values) if value is SKIPPED
        ]
        if skipped_calls:
            skipped[name] = skipped_calls
            for call_number in skipped_calls:
                values[call_number] = None
        if output.is_series:
            for call_number, series in enumerate(values):
                if series is not None:
                    values[call_number], skipped_indexes = series.for_saving()
                    if skipped_indexes:
                        skipped_items.setdefault(name, {})[call_number] = skipped_indexes
    return saved_class.model_construct(
        states=states,
        outputs=values_by_output,
        fingerprints=fingerprints,
        questions=questions,
        none_inputs=none_inputs,
        failed=failed,
        skipped=skipped,
        skipped_items=skipped_items,
    )


def saved_reusable(
    outputs: Mapping[str, Port],
    entries: Entries,
) -> SavedReusable:
    """Returns the outcomes one node may reuse from the previous run, the way a saved run writes them.

    ``SavedReusable`` shows the JSON. The outcomes are written in the order ``ReusableOutcomes.entries`` gives
    them, each with the item indexes its call had.

    Args:
        outputs: The node's outputs, by name.
        entries: The outcomes, each with its call's item indexes.
    """
    outcomes: list[Outcome | None] = [outcome for _, outcome in entries]
    return saved_outcomes(SavedReusable, outputs, outcomes).model_copy(
        update={"item_indexes": [item_indexes for item_indexes, _ in entries]}
    )


def outcomes_as_json(graph: Graph[Any], node: BlueprintFunctionNode, entries: Entries) -> JsonValue:
    """Returns outcomes that ``node``, a node of ``graph``, may reuse as the JSON data a saved run writes.

    A run keeps them this way while the node can't be called. It is ``None`` if a value among them has no JSON form.
    """
    saved = saved_reusable(node.compiled_node.outputs, entries)
    return graph._codec.reusable_as_json(place_text(node.node_path), saved)


def first_unwritable_value(
    codec: RunCodec, saved: SavedRun, function_nodes: Iterable[NodePath]
) -> str | None:
    """Returns where a run that couldn't be written has a value that can't be written as JSON.

    The result looks like ``"text"`` for a graph input, or ``"loud/shout.result"`` for an output. It writes each
    graph input and each output's list on its own (``include`` picks the one value), and
    returns the first that fails. It is only called after pydantic refused the whole run, so a run that can be
    written pays nothing for it.

    Args:
        codec: The codec of the run's graph.
        saved: The run as ``saved_run`` returned it.
        function_nodes: The path of every function node of the run's graph, in the order they are saved.

    Returns:
        The name of the graph input, or the output as ``place_text`` writes it. ``None`` when each value writes fine
        on its own, so the fault is in what a node said: a ``NodeError`` the run keeps, or an ``Ask``.
    """
    alone: list[tuple[str, Any]] = [(name, {"inputs": {name}}) for name in saved.inputs]
    for path in function_nodes:
        if (outcomes := saved.outcomes.get(name := place_text(path))) is not None:
            alone.extend(
                (place_text(path, output), {"outcomes": {name: {"outputs": {output}}}})
                for output in outcomes.outputs
            )
    for path in function_nodes:
        if (reusable := saved.reusable.get(name := place_text(path))) is not None:
            alone.extend(
                (
                    place_text(path, output),
                    {"reusable": {name: {"outputs": {output}}}},
                )
                for output in reusable.outputs
            )
    for where, include in alone:
        try:
            codec.write(saved, include)
        except PydanticSerializationError:
            return where
    return None
