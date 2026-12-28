"""The kinds of problem the worker reports itself, in ``SERVING_PROBLEMS``, and the HTTP status of each.

Everything else a run or a call can go wrong with is conductor's own, in ``conductor.PROBLEMS``. The exceptions are
a request body of the wrong shape and a ``Last-Event-ID`` that isn't a whole number, which FastAPI refuses with its
own errors. A kind is a function that writes the message, declared the way conductor declares its own. Calling it
makes the ``Problem``::

    run_not_resumable(status="cancelled")
    # Problem(type="run_not_resumable", loc=(), msg="The run is cancelled, ...", ctx={"status": "cancelled"})

Each one is about a run as a whole, so its ``loc`` is ``()``, but for ``no_such_run`` about the ``previous`` a new
run names, whose ``loc`` is ``("previous",)``. ``STATUS`` sits beside the codes, so a new code gets
its status in the same place.
"""

from __future__ import annotations

from conductor import ProblemCatalogue, RunStatus

#: The kinds of problem the worker reports itself.
SERVING_PROBLEMS = ProblemCatalogue()


@SERVING_PROBLEMS.problem
def no_such_run(*loc: str | int) -> str:
    """No run has the id, or the run filter doesn't let this request see the run.

    Args:
        loc: ``("previous",)`` when the id is the ``previous`` a new run was asked to reuse, so a client can tell it
            from a route's own run; else empty, for the run in the route's path.
    """
    return "There is no run by that id that you may see; check the id."


@SERVING_PROBLEMS.problem
def run_not_resumable(*, status: RunStatus) -> str:
    """A resume was asked of a run that was cancelled or declined, which has ended for good.

    A run that ended early goes on, and one that is running, waits or is complete is given as it is, so no other
    status is refused. A new item limit has a refusal of its own, ``new_item_limit_not_taken``.

    To fix it, start a new run from it with ``again``, which makes none of its calls a second time.

    Args:
        status: The run's status: ``cancelled`` or ``declined``.
    """
    return f"The run is {status}, which ended it for good, so it can't be resumed. Start a new run from it with again."


@SERVING_PROBLEMS.problem
def new_item_limit_not_taken(*, status: RunStatus) -> str:
    """A resume gives a new item limit to a run that is running, waits or is complete.

    Only a run that ended early takes one, a status of ``RUN_ENDED_EARLY``, such as one that stopped at its limit.
    Without the limit, the same resume is no error: a running run goes on, and any other is given as it is.

    To fix it, leave the limit out. If the run stops at its item limit later, give it then.

    Args:
        status: The run's status: ``running``, ``waiting`` or ``complete``.
    """
    return (
        f"The run is {status}, and a new item limit is taken only by a run that ended early, such as one that stopped "
        "at its limit. Resume it without one, and give it if the run stops at its limit."
    )


@SERVING_PROBLEMS.problem
def raised_outside_a_node(*, error: str) -> str:
    """Something raised outside any node while the worker resumed the run, such as ``nodes_for`` or ``context``.

    It is the cause of a run that failed. A reply queued for the run that the worker couldn't give it, such as when the
    run couldn't be loaded, has it in the run's ``refused``. An answer that a type's own check refuses, whatever that
    check raises, is conductor's ``invalid_answer``, not this. The server log has the traceback.

    To fix it, fix what raised. Then resume the run if it failed, and send again a reply that was refused.

    Args:
        error: The exception's class name.
    """
    return (
        f"The worker hit {error} outside any node; the server log says why. Once that is fixed, resume the run if it "
        "failed, and send again each answer or decline refused with this."
    )


#: The HTTP status a ``RefusalRoute`` answers a refused call with, by the code of the first problem. Every other code,
#: conductor's own among them, is a 422. ``raised_outside_a_node`` refuses no call, so it has none: a run's view has it.
STATUS: dict[str, int] = {
    "no_such_run": 404,
    "run_not_resumable": 409,
    "new_item_limit_not_taken": 409,
}
