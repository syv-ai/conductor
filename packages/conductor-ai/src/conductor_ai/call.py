"""What a call of a tool does, in every toolset here: it runs a graph, and tells the model what came of it."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Mapping
from contextlib import aclosing
from typing import Any

from conductor import Graph, InvalidCallError, Run, RunError
from conductor.events import Event, NodeEmitted, RunEnd
from pydantic import JsonValue
from pydantic_ai import CallDeferred, CustomEvent, RunContext, ToolFailed, UserError

from conductor_ai.result import tool_result

#: The metadata key by which pydantic-ai-harness keeps a tool out of the code a model writes. A question there would be
#: an error to that code, and the saved run would be lost.
NATIVE_IN_CODE_MODE = "native_in_code_mode"


async def run_for_model(
    graph: Graph[Any], inputs: Mapping[str, Any], ctx: RunContext[Any]
) -> dict[str, JsonValue]:
    """Runs the graph for a tool call, and returns what the model is told of it.

    What its nodes emit for the agent goes into the agent's event stream.

    Raises:
        InvalidCallError: An input is wrong. It is a pydantic ``ValidationError``, which Pydantic AI sends back to the
            model to mend.
        CallDeferred: The run waits for a person. The metadata has the graph's record and the saved run.
        ToolFailed: The run failed. Its ``__cause__`` is a ``RunError`` with the run's ``cause``.
        UserError: The agent's ``deps`` can't be the run's context.
    """
    run = await _run_to_its_end(Run(graph, inputs), ctx)
    if run.status == "waiting":
        held = {"graph": graph.record.model_dump(mode="json"), "run": run.to_json()}
        raise CallDeferred(held, kind="question")
    result = tool_result(run)
    if isinstance(result, ToolFailed):
        raise result from (None if run.cause is None else RunError(run.cause))
    return result


async def _run_to_its_end(run: Run[Any], ctx: RunContext[Any]) -> Run[Any]:
    """Runs until the run is done, waits or fails, and puts each ``CustomEvent`` in the agent's event stream."""
    async with aclosing(_events(run, ctx.deps)) as events:
        async for event in events:
            match event:
                case NodeEmitted(event=CustomEvent() as emitted):
                    await ctx.emit(emitted)
                case RunEnd():
                    return event.run
    raise AssertionError("the stream of a run ended without its run_end")


def _events(run: Run[Any], deps: Any) -> AsyncGenerator[Event]:
    """Returns the run's events, with the agent's ``deps`` as its context.

    A graph whose registry names no ``context_type`` takes no context, and runs without one.

    Raises:
        UserError: The ``deps`` isn't the context the registry names. The host gave it, so the model can't mend it,
            and is not asked to.
    """
    try:
        return run.stream(context=deps)
    except InvalidCallError as refused:
        if refused.problems[0].type == "invalid_context_no_context_type":
            return run.stream()
        raise UserError(f"The agent's deps can't be the run's context. {refused}") from refused
