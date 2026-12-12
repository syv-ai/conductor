"""``node_error``, which turns a problem of one of the package's kinds into the ``NodeError`` a node raises.

Each module declares the kinds of problem its nodes fail with on a ``ProblemCatalogue`` of its own, its
``PROBLEMS``. Calling a kind makes a ``Problem``, and a node raises it as a ``NodeError``::

    raise node_error(division_by_zero())
"""

from conductor import NodeError, Problem


def node_error(problem: Problem) -> NodeError:
    """Makes the ``NodeError`` that fails a node with ``problem``: its code, its message and its ``ctx``.

    Conductor fills in the ``loc`` when the call fails, so the kinds of this package have no part of ``loc``.

    Args:
        problem: The problem, made by calling one of the package's kinds.
    """
    return NodeError(problem.msg, code=problem.type, ctx=problem.ctx)
