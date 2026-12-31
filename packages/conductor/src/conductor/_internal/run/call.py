"""One call of a node's function, with what goes in and what comes out checked.

The scheduler calls a node through ``call``. On the way in, the node's edge validator checks the arguments the
graph's types can't vouch for (see ``validator.py``). Then the function is called. On the way out, the node's
return validator turns what the function returned into the node's outputs.

For example, ``call(shout, {"line": "b", "mark": "!"}, None, None)`` returns ``({"result": "B!"}, None)``. If
``shout`` raises, it returns ``(None, the exception)``. If it returns something that isn't a ``str``, it returns
``(None, a Problem)``, here ``invalid_output``.
"""

from __future__ import annotations

import functools
from typing import Any

from pydantic_core import PydanticSerializationError

from conductor._internal.base import Loc, place_text, plain_json
from conductor._internal.node import context_parameter
from conductor._internal.problem import (
    InvalidCallError,
    Problem,
    RunError,
    author_code_problem,
    run_problems,
)
from conductor._internal.table import json_fallback

from .blueprint import BlueprintFunctionNode
from .emitted import CALL_SCOPE, CallScope, DroppedEvents


def call(
    node: BlueprintFunctionNode,
    arguments: dict[str, Any],
    context: Any,
    scope: CallScope | DroppedEvents | None,
) -> tuple[Any, BaseException | Problem | None]:
    """Calls the function of ``node`` with ``arguments``, and checks what goes in and what comes out.

    The arguments are passed by name. If the node takes the run's context, ``context`` is passed first.

    Before the call, the node's edge validator checks the inputs whose type asks for more than their edges promise.
    An edge from an output of type ``Any`` is one example. After the call, the node's return validator turns what
    the function returned into its outputs.

    While the function runs, ``scope`` is where the values it hands to ``emit`` go (``emitted.py``). It is set for
    this call alone, so a graph the function runs inside it sets its own, and it closes when the function returns or
    raises. ``None`` drops what the function emits.

    The function's own exceptions are returned, not raised, so the scheduler can decide what to do with them. Only
    ``KeyboardInterrupt`` and ``SystemExit`` are raised from the function. From a validator, only an ``Exception``
    is turned into a problem, so any other ``BaseException`` is raised.

    Args:
        node: The node to call.
        arguments: The call's arguments by input name, as ``arguments_for`` returns them.
        context: The run's context, already checked when the run started. Only a node that takes it gets it.
        scope: Where the values the function emits go, in a stream.
            ``None`` everywhere else.

    Returns:
        One of three pairs:

        - ``(outputs, None)``: the call worked. ``outputs`` are the node's outputs by name, as the run stores them.
        - ``(None, problem)``: a validator refused an argument (``invalid_edge_value``), a value the function
          emitted (``invalid_event``) or what the function returned (``invalid_output``). Or a type's own validator
          raised an exception pydantic doesn't turn into a refusal, such as a ``KeyError`` (``execution_failed``,
          logged as ``author_code_problem`` does, and not retried). The problem has no loc yet. The scheduler adds
          the call's.
        - ``(None, error)``: what the function raised. That includes an ``Ask``, which the scheduler checks next
          (a node that didn't declare ``asks=True`` fails with ``ask_not_declared``). It also includes an
          ``InvalidCallError`` raised inside the function, which counts as the node's own failure.
    """
    compiled_node = node.compiled_node
    definition = compiled_node.definition
    try:
        if (edge_validator := node.edge_validator) is not None:
            arguments = edge_validator(arguments)
        token = CALL_SCOPE.set(scope)
        try:
            returned = (
                definition.function(**arguments)
                if context_parameter(definition) is None
                else definition.function(context, **arguments)
            )
        except BaseException as error:  # noqa: BLE001  the scheduler turns it into a problem, or a call that waits for a person
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
            # a value emit refused fails the call, whatever the function raised after it
            return None, error if scope is None or scope.refused is None else scope.refused
        finally:
            CALL_SCOPE.reset(token)
            if scope is not None:
                scope.close()
        if scope is not None and scope.refused is not None:
            return None, scope.refused
        return compiled_node.return_validator(returned), None
    # The edge validator or the return validator refused. Each reports only its first fault.
    except InvalidCallError as refused:
        (problem,) = refused.problems
        return None, problem
    # A type's own validator raised what pydantic doesn't turn into a refusal, such as a KeyError. That is a fault
    # in code a developer wrote, as the function's own exception is, but it is never retried.
    except Exception as error:
        return None, author_code_problem(
            error,
            "a validator of node %r raised",
            place_text(node.node_path),
            raised=run_problems.execution_failed,
        )


def jsonable(arguments: dict[str, Any], loc: Loc) -> dict[str, object]:
    """Returns a call's arguments as JSON values, to show the person a node asks.

    For example, ``jsonable({"line": "b", "mark": "!"}, ("approve", 1))`` returns the same dict. ``inf`` and ``nan`` become the
    strings ``"Infinity"`` and ``"NaN"``.

    Args:
        arguments: The call's arguments, by input name.
        loc: Which call it is, for the problem.

    Raises:
        RunError: ``question_unwritable`` if an argument can't be turned into JSON. The problem names the
            first input that can't, and the exception's class. Its text goes to the ``conductor`` logger.
    """
    written: dict[str, object] = {}
    # each on its own: in one text, a value as deep as JSON is read would be one level deeper than that
    for name, value in arguments.items():
        try:
            written[name] = plain_json(value, fallback=json_fallback)
        except (TypeError, ValueError, PydanticSerializationError) as unwritable:
            problem = author_code_problem(
                unwritable,
                "the input %r of a call that asks can't be written as JSON",
                name,
                raised=functools.partial(run_problems.question_unwritable, *loc, input=name),
            )
            raise RunError(problem) from None
    return written
