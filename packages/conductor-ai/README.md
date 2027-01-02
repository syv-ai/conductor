# syv-conductor-ai

This package is built on [Pydantic AI](https://pydantic.dev/docs/ai/). It makes your [conductor](https://github.com/syv-ai/conductor) nodes the tools of a Pydantic AI agent. The model fills in a node's inputs, conductor checks them and runs the node, and a node that asks a person pauses the agent until there is an answer.

```bash
uv add syv-conductor-ai "pydantic-ai-slim[anthropic]"
```

The package brings Pydantic AI without a model provider. You choose yours, as `anthropic` here.

```python
from conductor import NodeRegistry
from conductor_ai import NodeToolset
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

registry = NodeRegistry()


@registry.node("price")
def price(order: str) -> int:
    """Finds what an order cost."""
    return 250


model = TestModel()  # yours: "anthropic:claude-sonnet-5-6"
agent = Agent(model, toolsets=[NodeToolset(registry, ["price"])])
print(agent.run_sync("What did A1 cost?").output)  # {"price":{"outputs":{"result":250},"failed_calls":[]}}
```

It has three names. `NodeToolset` makes a tool of each node and subgraph you name. `GraphToolset(find)` gives the agent the graphs your app has in two tools, one that reads the inputs of a graph and one that runs it, and your function `find` says which graph an id is and who may run it. `tool_result` says what the model is told of a run, which you need for one that waited for a person.

The guide is [Nodes as an agent's tools](https://syv-ai.github.io/conductor/agents/): what the model reads, how a call ends, which tools and graphs a person approves, and what reaches the model's provider. [A chat with an agent over HTTP](https://syv-ai.github.io/conductor/agent-chat/) is a whole host. [A model in your graph](https://syv-ai.github.io/conductor/model-in-a-graph/) is the other way round: a node that asks a model, and may give it tools.
