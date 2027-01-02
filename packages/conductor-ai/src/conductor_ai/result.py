"""``tool_result``, what a model is told of a run that was made for its tool call, and the JSON schema of it."""

from __future__ import annotations

import json
from typing import Any

from conductor import Graph, Run
from pydantic import JsonValue
from pydantic_ai import ToolFailed


def tool_result(run: Run) -> dict[str, JsonValue] | ToolFailed:
    """Makes of a run what the model is told of its tool call.

    The tools of ``NodeToolset`` and ``GraphToolset`` give this by themselves. You call it for a run that waited for a
    person, once the person has answered and the run has gone on. It goes to the agent as the result of the call that
    waited::

        run = await run.answer(answers).resume(context=services)
        results = requests.build_results(calls={call_id: tool_result(run)})
        await agent.run(message_history=messages, deferred_tool_results=results, deps=services)

    - A complete run gives its outputs by name, as JSON, and the message of each call that failed and that the node's
      ``Policy(on_failure="skip")`` went on without: ``{"outputs": {"result": "ab"}, "failed_calls": []}``.
    - A declined run gives a ``ToolFailed`` that says a person was asked and said no, with their reason if they gave one.
    - A run that failed or ended early in another way gives a ``ToolFailed`` with the message of its
      cause. Nothing else of the cause is in it, since its ``ctx`` may hold values the model wasn't given.

    Raises:
        RunError: The run still waits or has calls left to make, so there is nothing to tell yet
            (``run_not_complete``). Or an output has no JSON form (``run_unwritable``).
    """
    if run.status == "declined":
        reason = run.asked[-1].reason
        return ToolFailed(
            "A person was asked and said no."
            if not reason
            else f"A person was asked and said no: {reason}"
        )
    if run.cause is not None:
        return ToolFailed(run.cause.msg)
    return {
        "outputs": json.loads(run.outputs_to_json()),
        "failed_calls": [problem.msg for problem in run.failed_calls],
    }


def result_schema(graph: Graph[Any]) -> dict[str, Any]:
    """Returns the JSON schema of what ``tool_result`` gives of a complete run of ``graph``."""
    outputs = graph.schemas.outputs_schema()
    # a "$ref" in the outputs counts from the root of the whole
    definitions = {"$defs": outputs.pop("$defs")} if "$defs" in outputs else {}
    return {
        "type": "object",
        "properties": {
            "outputs": outputs,
            "failed_calls": {
                "type": "array",
                "items": {"type": "string"},
                "description": "The message of each call that failed and that the run went on without.",
            },
        },
        "required": ["outputs", "failed_calls"],
        "additionalProperties": False,
        **definitions,
    }
