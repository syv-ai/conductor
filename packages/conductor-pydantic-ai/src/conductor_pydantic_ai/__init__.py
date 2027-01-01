"""Conductor's nodes as the tools of a Pydantic AI agent.

``NodeToolset`` makes a tool of each node and subgraph you name from a registry. The model fills in a node's inputs, and is told
its outputs, or why it failed::

    agent = Agent("anthropic:claude-sonnet-5-6", deps_type=Services, toolsets=[NodeToolset(registry, ["cut"])])
    result = await agent.run("Cut 'abcdef' to two letters.", deps=Services())

A node that asks a person a question pauses the agent. The run that waits for the answer is in the agent's
``DeferredToolRequests``. Once the run has its answer and has gone on, ``tool_result`` makes of it what the agent goes
on with.
"""

from conductor_pydantic_ai.result import tool_result
from conductor_pydantic_ai.toolset import NodeToolset

__all__ = ["NodeToolset", "tool_result"]
