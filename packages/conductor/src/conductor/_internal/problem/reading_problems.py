"""The problems of a run that can't give what is read of it, in a ``RunError``.

This is the "Reading a run" section of the problems page. Nothing a caller gave is wrong here: the run isn't complete, or
a node left a value in it that JSON can't write.

Code that reports one imports this module and calls the kind, like
``reading_problems.run_not_complete("outputs", status="waiting")``.
"""

from __future__ import annotations

from typing import Any

from .type import ProblemCatalogue

#: This module's section of the problems page, with its kinds.
READING_PROBLEMS = ProblemCatalogue(
    "Reading a run",
    "A run raises these as `RunError` when it can't give what is asked of it, and `error.problems` has the one problem. "
    "`run.outputs` and `run.outputs_to_json` do when the run isn't complete. For one that ended early, the problem is the "
    "run's own `cause`, one of those above. `run.to_json`, `run.outputs_to_json`, `run.results_to_json`, `run.asked`, "
    "`run.again` and `run.with_inputs` do when a node spoiled a value in the run. So does `run.waiting`, with "
    '`question_unwritable`, which is among those above too. `loc` starts with what was asked for (`"outputs"`, '
    '`"results"`, `"saved_run"`, `"asked"` or `"inputs"`), and may go on to the value. For a `cause` and for '
    "`question_unwritable` it is the call's, or `()` for the run as a whole.",
)


@READING_PROBLEMS.problem
def run_not_complete(*loc: str | int, status: str) -> str:
    """``run.outputs`` is read on a run that hasn't ended, such as one that waits for a person.

    For a run that ended without completing, such as one that failed, the ``RunError`` has the run's ``cause`` in place
    of this problem.

    To fix it, answer what is waiting and call ``resume()``. Or read ``run.results``, which has every node's outputs so
    far.

    Args:
        loc: ``"outputs"``.
        status: The run's status: ``ready``, ``waiting`` or ``running``.

    Example:
        waiting = Graph.compile(make_graph(approve), registry).run({"amount": 5000})
        unreadable(lambda: waiting.outputs)
    """
    return f"The run is {status}, so it has no outputs yet. run.results has the outputs so far."


@READING_PROBLEMS.problem
def run_unwritable(*loc: str | int, where: str) -> str:
    """A run has a value that can't be written as JSON.

    ``ctx.where`` names the output, or the graph input. A graph input is read from its JSON, so it has none only once
    a node has put something in it, or when its type fails to write it. In the example, ``cut_emoji`` returns a text with half of an emoji's pair, a lone
    surrogate, which JSON can't write. A value may also hold an object pydantic can't write, lists inside one another
    hundreds deep, or ``SKIPPED``, such as an item of a list typed ``Any``. Conductor doesn't say which: the value isn't
    searched, and what pydantic says of it may quote it.

    A node's return isn't searched for ``SKIPPED`` either, so such a run finishes in memory and is refused here, when it
    is saved. Until then, a node typed ``Any`` that passes on that ``SKIPPED``, whole or as an item of a ``Series``,
    skips what it feeds, and the run reads ``complete`` with its results shown. A host that reads the results without
    saving never sees the fault; the providers' worker saves at every checkpoint, so it fails the run there.

    When every input and output can be written, the fault is in a node's own words: ``run_unwritable_message``.

    To fix it, make each node return a value JSON can write, and change no value it is given: a node that needs another
    value makes a copy. Give each value a type pydantic can write. Return ``SKIPPED`` only as a branch's whole value or an
    item of a ``Series``.

    Args:
        loc: ``"saved_run"`` and the steps to the value, ``"outputs"`` and the graph output's name, ``"results"``, the
            node's id and the output's name, or for ``run.asked``, ``"asked"``, the call and the output's name.
        where: The same steps as one text.

    Example:
        @registry.node("cut-emoji", title="Cut emoji", description="Ends a text with half of an emoji's pair.")
        def cut_emoji(text: str) -> str:
            return text + "\\ud83d"


        unwritable = Graph.compile(make_graph(cut_emoji), registry).run({"text": "a"})
        unreadable(lambda: unwritable.to_json())
    """
    return (
        f"The run can't be written as JSON: the value at '{where}' has no JSON form. JSON can't write half of an "
        "emoji's pair in a text, an object or a type pydantic can't write, lists hundreds deep, or SKIPPED inside "
        "a value. Let no node return one, or put one into a value it is given, and use types pydantic can write."
    )


@READING_PROBLEMS.problem
def run_unwritable_message(*loc: str | int) -> str:
    """A run's inputs and outputs can all be written as JSON, but what a node said in an ``Ask`` can't.

    A saved run keeps the prompt and the choices of each ``Ask``. A text with half of an emoji's pair, a lone surrogate, has no JSON form. A node often makes one by
    cutting a text at a number of UTF-16 units.

    To fix it, fix the text the node gives its ``Ask``.

    Args:
        loc: ``"saved_run"``.

    Example:
        @registry.node("half-asked", title="Half asked", description="Asks, with half of an emoji's pair in its prompt.", asks=True)
        def half_asked(text: str) -> bool:
            raise Ask(f"Keep {text}\\ud83d?")


        half = Graph.compile(make_graph(half_asked), registry).run({"text": "a"})
        unreadable(lambda: half.to_json())
    """
    return (
        "The run can't be written as JSON, though each of its inputs and outputs can. An Ask in it has a text JSON "
        "can't write, such as half of an emoji's pair. Fix the text the node gives it."
    )


@READING_PROBLEMS.problem
def run_input_refused(
    *loc: str | int, name: str, reason: str, errors: list[dict[str, Any]], column: str | None = None
) -> str:
    """``run.again`` or ``run.with_inputs`` keeps a graph input of the run, and the input's type no longer takes its value.

    The type took the value when it was given. Most often a node changed it since: one that adds to a list it is given
    changes the run's own list. In the example, ``collect`` adds a fourth number to a list that takes three. A type whose
    own function doesn't take a table as the run holds it is refused here too, though nothing changed.

    To fix it, give the input a value: ``run.again({name: value})``. And let no node change a value it is given: one that
    needs another value makes a copy.

    Args:
        loc: ``"inputs"`` and the input's name.
        name: The input's name.
        reason: Why the value is refused, without quoting it.
        errors: pydantic's list of what it refused, without the value.
        column: For a table, the column of the first value refused.

    Example:
        @registry.node("collect", title="Collect", description="Adds a number to the list it is given.")
        def collect(numbers: Annotated[list[int], Param(max_length=3)]) -> int:
            numbers.append(4)
            return len(numbers)


        collected = Graph.compile(make_graph(collect), registry).run({"numbers": [1, 2, 3]})
        unreadable(lambda: collected.again())
    """
    return (
        f"The value this run has for '{name}' isn't one its type takes now: {reason.rstrip('.')}. Give the "
        "input a value, and let no node change one it is given."
    )
