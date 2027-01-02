"""A scripted model, and what it was told. No test here calls a real model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from conductor import RunError
from pydantic_ai import (
    Agent,
    AgentRunResult,
    DeferredToolRequests,
    ToolFailed,
    ToolReturnPart,
    WrapperToolset,
)
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.toolsets import AbstractToolset

#: A tool's name, and the arguments to call it with.
type Call = tuple[str, Mapping[str, Any]]


def calling(*responses: Sequence[Call]) -> FunctionModel:
    """Returns a model that makes the calls of each response in turn, and then says ``done``.

    The calls of one response have the ids ``0-0``, ``0-1`` and so on, and those of the next ``1-0``.
    """

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        turn = sum(isinstance(message, ModelResponse) for message in messages)
        if turn >= len(responses):
            return ModelResponse([TextPart("done")])
        return ModelResponse(
            [
                ToolCallPart(name, dict(arguments), tool_call_id=f"{turn}-{number}")
                for number, (name, arguments) in enumerate(responses[turn])
            ]
        )

    return FunctionModel(reply)


def agent_of(
    toolset: AbstractToolset[Any], *responses: Sequence[Call], **more: Any
) -> Agent[Any, str | DeferredToolRequests]:
    """Returns an agent with the toolset, whose model makes those calls."""
    return Agent(
        calling(*responses),
        toolsets=[toolset],
        output_type=[str, DeferredToolRequests],
        **more,
    )


def told(result: AgentRunResult[Any]) -> list[tuple[str, Any]]:
    """Returns how each tool call ended and what the model was told of it, in order."""
    return [
        (part.outcome, part.content)
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]


def succeeded(outputs: Mapping[str, Any]) -> tuple[str, Any]:
    """Returns what ``told`` gives of a call that succeeded with those outputs, and no failed call."""
    return ("success", {"outputs": outputs, "failed_calls": []})


class EndsOnFailure(WrapperToolset[Any]):
    """A host's own toolset around another, which raises why a tool's run failed in place of telling the model."""

    async def call_tool(self, *args: Any) -> Any:
        try:
            return await super().call_tool(*args)
        except ToolFailed as failed:
            assert isinstance(failed.__cause__, RunError)
            raise failed.__cause__ from None
