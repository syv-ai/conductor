"""One call of a node's function, with what goes in and what comes out checked.

The scheduler calls a node through ``call`` or ``async_call``. On the way in, the node's edge validator checks the arguments the
graph's types can't vouch for (see ``validator.py``). Then the function is called. On the way out, the node's
return validator turns what the function returned into the node's outputs.

For example, ``call(shout, {"line": "b", "mark": "!"}, None, None)`` returns ``({"result": "B!"}, None)``. If
``shout`` raises, it returns ``(None, the exception)``. If it returns something that isn't a ``str``, it returns
``(None, a Problem)``, here ``invalid_output``.

There is one for each kind of function: ``call`` for a plain ``def``, and ``async_call`` for an ``async def``.
"""

from __future__ import annotations

import asyncio
import functools
from asyncio import CancelledError
from collections.abc import Callable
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

    ``async_call`` does the same for an ``async def``.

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
    arguments, refused = _checked_arguments(node, arguments)
    if refused is not None:
        return None, refused
    token = CALL_SCOPE.set(scope)
    try:
        returned = _start(node, arguments, context)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as error:  # noqa: BLE001  the scheduler turns it into a problem, or a call that waits for a person
        return None, _failed_with(error, scope)
    finally:
        CALL_SCOPE.reset(token)
        if scope is not None:
            scope.close()
    return _checked_outputs(node, returned, scope)


async def async_call(
    node: BlueprintFunctionNode,
    arguments: dict[str, Any],
    context: Any,
    scope: CallScope | DroppedEvents | None,
) -> tuple[Any, BaseException | Problem | None]:
    """Does what ``call`` does for a node whose function is an ``async def``, and awaits the function.

    It runs as a task with context variables of its own, so the scope it sets there is never set back.

    Raises:
        CancelledError: The task was cancelled. One the function raised itself, by waiting for something else that was
            cancelled, is returned, like any other exception.
        GeneratorExit: The loop is gone, and Python throws the coroutine away.
    """
    arguments, refused = _checked_arguments(node, arguments)
    if refused is not None:
        return None, refused
    CALL_SCOPE.set(scope)
    try:
        returned = await _start(node, arguments, context)
    except (KeyboardInterrupt, SystemExit, GeneratorExit):
        raise
    except BaseException as error:  # noqa: BLE001  as in call
        if isinstance(error, CancelledError) and _task_is_cancelled():
            raise
        return None, _failed_with(error, scope)
    finally:
        if scope is not None:
            scope.close()
    return _checked_outputs(node, returned, scope)


def _task_is_cancelled() -> bool:
    """Whether somebody cancelled the task that runs now.

    It is a function of its own so that ``async_call`` has no local for the task. An exception keeps the frames it went
    through, and the task keeps the exception it returns, so each would keep the other.
    """
    task = asyncio.current_task()
    return task is not None and task.cancelling() > 0


def _start(node: BlueprintFunctionNode, arguments: dict[str, Any], context: Any) -> Any:
    """Calls the node's function, with the run's context first if it takes it. An ``async def`` gives its coroutine."""
    definition = node.compiled_node.definition
    if context_parameter(definition) is None:
        return definition.function(**arguments)
    return definition.function(context, **arguments)


def _failed_with(
    error: BaseException, scope: CallScope | DroppedEvents | None
) -> BaseException | Problem:
    """Returns why a call whose function raised ``error`` failed. A value ``emit`` refused fails the call, whatever the
    function raised after it."""
    return error if scope is None or scope.refused is None else scope.refused


def _checked_arguments(
    node: BlueprintFunctionNode, arguments: dict[str, Any]
) -> tuple[dict[str, Any], Problem | None]:
    """Returns a call's arguments as its edge validator reads them, or why it refused them."""
    if (edge_validator := node.edge_validator) is None:
        return arguments, None
    return _validated(node, edge_validator, arguments)


def _checked_outputs(
    node: BlueprintFunctionNode, returned: Any, scope: CallScope | DroppedEvents | None
) -> tuple[Any, Problem | None]:
    """Returns the outputs of a call whose function returned ``returned``, or the first refusal: of a value it emitted,
    then of what it returned."""
    if scope is not None and scope.refused is not None:
        return None, scope.refused
    return _validated(node, node.compiled_node.return_validator, returned)


def _validated(
    node: BlueprintFunctionNode, validator: Callable[[Any], Any], value: Any
) -> tuple[Any, Problem | None]:
    """Returns what ``validator`` gives for ``value``, or the problem it refused it with. It reports only its first
    fault."""
    try:
        return validator(value), None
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
