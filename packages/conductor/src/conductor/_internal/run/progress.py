"""How far a run is: for each node, how many calls are finished and how many there will be.

Take this graph::

    lines(text: str) -> Series[str]          # called once; returns ["a", "b", "c"]
    shout(line: str, mark: str = "!") -> str # wired to lines.result: called once per line
    join(texts: Series[str]) -> str          # wired to shout.result: called once, with ["A!", "B!", "C!"]

Before any call, ``Run(graph, {"text": "a\\nb\\nc"}).progress`` is::

    RunProgress(finished=0, waiting=0, skipped=0, left_out=0, known=2, total=None, nodes={
        "lines": CallCount(finished=0, waiting=0, skipped=0, left_out=0, known=1, total=1),
        "shout": CallCount(finished=0, waiting=0, skipped=0, left_out=0, known=0, total=None),
        "join":  CallCount(finished=0, waiting=0, skipped=0, left_out=0, known=1, total=1)})

How many calls ``shout`` has depends on how many lines ``lines`` returns, so its ``total`` is ``None`` for now.
Once ``lines`` has returned three lines, ``shout`` has ``known=3, total=3``, and the run has
``known=5, total=5``. If ``lines`` costs nothing, ``graph.estimate(inputs)`` calls it and no other, so a
host learns the totals before any call that costs something.

Nothing here is saved or counted as the run goes. Every number is worked out from the run's outcomes when
``run.progress`` is read, so a run read back with ``Run.from_json`` has the same progress.

``call_count`` is the one count of a node. ``run.progress``, the ``NodeProgress`` and ``NodeComplete`` events, and
a run's status all read it, so they never disagree. ``is_complete`` is the one rule for whether a node is complete,
read from its count.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import assert_never

from pydantic import AliasChoices, Field

from conductor._internal.base import SKIPPED, ConductorModel, place_text

from .blueprint import BlueprintFunctionNode, BlueprintNode, BlueprintSubgraphNode, UncallableNode
from .outcome import Done, Failed, NoneInput, Skipped, Unanswered
from .outcomes import RunOutcomes


class CallCount(ConductorModel):
    """How many calls of one node have an outcome, and how many it will have.

    ``CallCount(finished=1, waiting=0, skipped=0, left_out=0, known=3, total=3)`` is ``shout`` after its first
    line. A subgraph node is never called itself, so its count is the sum of the counts of the nodes inside it.

    Attributes:
        finished: How many calls have an outcome other than waiting: done, answered, skipped or left out.
        waiting: How many calls wait for a person.
        skipped: How many of the finished calls were skipped: the node is downstream of a branch that wasn't
            chosen, its function returned ``SKIPPED`` for every output, or the call failed and the node's
            ``Policy`` says ``on_failure="skip"`` (``run.failed_calls`` lists those). A node was skipped when ``finished`` is
            more than 0 and ``skipped`` equals it.
        left_out: How many of the finished calls were left out: an argument was ``None``, and its input doesn't take
            ``None``. ``run.left_out`` lists them.
        known: How many calls the node has so far: one per item of every series it loops over that exists. It only
            grows as the run goes.
        total: How many calls the node will have. ``None`` while that depends on a series that doesn't exist yet, and
            for a node that can't be called, since the graph has a problem there or before it. Until then, ``known`` is
            the fewest it can be.
    """

    finished: int
    waiting: int
    skipped: int
    #: Read from ``none_input`` too, the key in what 4.x wrote: a worker's row, and a host's stored events.
    left_out: int = Field(validation_alias=AliasChoices("left_out", "none_input"))
    known: int
    total: int | None


class RunProgress(CallCount):
    """How far a run is, as ``run.progress`` gives it.

    Its own numbers add up the counts of every function node, in the graph and in its subgraphs. ``nodes`` has the
    count of each node.

    ``total`` is ``None`` while any node's total is. It counts calls, so it is the most calls the run can make. A
    call that is skipped, left out, or reused from a previous run is counted too, though it costs nothing.

    Attributes:
        nodes: The count of each node, by its path as text. ``"shout"`` is a node of the graph, and
            ``"loud/shout"`` is ``shout`` inside the subgraph node ``loud``. ``"loud"`` itself has the sum of the
            nodes inside it.
    """

    nodes: dict[str, CallCount]


def call_count(outcomes: RunOutcomes, node: BlueprintNode | UncallableNode) -> CallCount:
    """Returns the count of one node, from a run's outcomes.

    Before ``lines`` has returned, ``shout``'s count is
    ``CallCount(finished=0, waiting=0, skipped=0, left_out=0, known=0, total=None)``. A subgraph node's count is
    the sum of the counts of the nodes inside it. How many calls a node will have isn't known while it can't be called.

    Args:
        outcomes: The run's outcomes.
        node: The node.
    """
    match node:
        case BlueprintSubgraphNode():
            return _sum(call_count(outcomes, inner) for inner in node.inner_nodes.values())
        case UncallableNode():
            return CallCount(finished=0, waiting=0, skipped=0, left_out=0, known=0, total=None)
        case BlueprintFunctionNode():
            pass
        case _:
            assert_never(node)
    of_node = outcomes.of(node.node_path)
    waiting = skipped = left_out = 0
    for outcome in of_node.values():
        match outcome:
            case Unanswered():
                waiting += 1
            case NoneInput():
                left_out += 1
            case Skipped() | Failed():
                skipped += 1
            case Done():
                skipped += bool(outcome.outputs) and all(
                    value is SKIPPED for value in outcome.outputs.values()
                )
            case _:
                assert_never(outcome)
    calls, final = outcomes.item_indexes(node.loops)
    known = len(calls)
    return CallCount.model_construct(
        finished=len(of_node) - waiting,
        waiting=waiting,
        skipped=skipped,
        left_out=left_out,
        known=known,
        total=known if final else None,
    )


def is_complete(count: CallCount) -> bool:
    """Returns whether a node with this count is complete: every call it will have is finished.

    ``shout`` is complete once ``lines`` has returned and ``shout`` has three finished calls. A node with a call
    waiting for a person isn't complete until the person answers.
    """
    return count.total is not None and count.finished == count.total


def progress_of(outcomes: RunOutcomes) -> RunProgress:
    """Returns the progress of a run with these outcomes, which is what ``run.progress`` gives.

    The nodes are in blueprint order, and each subgraph node comes right after the nodes inside it.
    """
    blueprint = outcomes.blueprint
    nodes = {place_text(path): call_count(outcomes, node) for path, node in blueprint.nodes.items()}
    # the graph's own nodes, since a subgraph node's count has those of the nodes inside it
    whole = _sum(nodes[place_text(path)] for path in blueprint.nodes if len(path) == 1)
    return RunProgress.model_construct(**dict(whole), nodes=nodes)


def _sum(counts: Iterable[CallCount]) -> CallCount:
    """Returns the sum of several counts. The ``total`` is ``None`` if any of theirs is."""
    finished = waiting = skipped = left_out = known = 0
    total: int | None = 0
    for count in counts:
        finished += count.finished
        waiting += count.waiting
        skipped += count.skipped
        left_out += count.left_out
        known += count.known
        total = None if total is None or count.total is None else total + count.total
    return CallCount.model_construct(
        finished=finished,
        waiting=waiting,
        skipped=skipped,
        left_out=left_out,
        known=known,
        total=total,
    )
