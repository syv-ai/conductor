"""``tool_result``, what a model is told of a run that was made for its tool call."""

from __future__ import annotations

import json

from conductor import Run
from pydantic import JsonValue
from pydantic_ai import ToolFailed


def tool_result(run: Run) -> JsonValue | ToolFailed:
    """Makes of a run what the model is told of its tool call.

    A tool of a ``NodeToolset`` gives this by itself. You call it for a run that waited for a person, once the person
    has answered and the run has gone on. It goes to the agent as the result of the call that waited::

        run = await run.with_answers(answers).resume(context=services)
        results = requests.build_results(calls={call_id: tool_result(run)})
        await agent.run(message_history=messages, deferred_tool_results=results, deps=services)

    - A complete run gives its outputs by name, as JSON: ``{"result": "ab"}``.
    - Where a call failed and the node's ``Policy(on_failure="skip")`` went on without it, the outputs lack what that
      call would have given. So the model is told of both: ``{"outputs": {"result": None}, "failed_calls": ["..."]}``.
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
            if reason is None
            else f"A person was asked and said no: {reason}"
        )
    if run.cause is not None:
        return ToolFailed(run.cause.msg)
    outputs = json.loads(run.outputs_to_json())
    if run.failed_calls:
        return {"outputs": outputs, "failed_calls": [problem.msg for problem in run.failed_calls]}
    return outputs
