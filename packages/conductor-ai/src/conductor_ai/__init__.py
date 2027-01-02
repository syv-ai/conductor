"""Conductor's nodes and graphs as the tools of a Pydantic AI agent.

``NodeToolset`` makes a tool of each node and subgraph you name from a registry. The model fills in a node's
inputs, and is told its outputs, or why it failed::

    agent = Agent("anthropic:claude-sonnet-5-6", deps_type=Services, toolsets=[NodeToolset(registry, ["cut"])])
    result = await agent.run("Cut 'abcdef' to two letters.", deps=Services())

``GraphToolset`` lets the agent run any graph you have, with two tools: one reads the inputs of a graph, the other runs
it. You say which graph an id is, and whether this caller may run it::

    agent = Agent("anthropic:claude-sonnet-5-6", deps_type=Services, toolsets=[GraphToolset(find)])

A node that asks a person a question pauses the agent. The run that waits for the answer is in the agent's
``DeferredToolRequests``. Once the run has its answer and has gone on, ``tool_result`` makes of it what the agent goes
on with.
"""

from conductor_ai.graph_toolset import GraphToolset
from conductor_ai.node_toolset import NodeToolset
from conductor_ai.result import tool_result

__all__ = ["GraphToolset", "NodeToolset", "tool_result"]
