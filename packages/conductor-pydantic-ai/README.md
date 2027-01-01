# syv-conductor-pydantic-ai

Your [conductor](https://github.com/syv-ai/conductor) nodes as the tools of a [Pydantic AI](https://pydantic.dev/docs/ai/) agent. The model fills in a node's inputs, conductor checks them and runs the node, and a node that asks a person pauses the agent until there is an answer.

```bash
uv add syv-conductor-pydantic-ai "pydantic-ai-slim[anthropic]"
```

The package brings Pydantic AI without a model provider. You choose yours, as `anthropic` here.

```python
from conductor import NodeRegistry
from conductor_pydantic_ai import NodeToolset
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

registry = NodeRegistry()


@registry.node("price")
def price(order: str) -> int:
    """Finds what an order cost."""
    return 250


model = TestModel()  # yours: "anthropic:claude-sonnet-5-6"
agent = Agent(model, toolsets=[NodeToolset(registry, ["price"])])
print(agent.run_sync("What did A1 cost?").output)  # {"price":{"result":250}}
```

It has two names. `NodeToolset` makes a tool of each node and subgraph you name. `tool_result` says what the model is told of a run, which you need for one that waited for a person.

The guide is [Nodes as an agent's tools](https://github.com/syv-ai/conductor/blob/main/docs/agents.md): what the model reads, how a call ends, which tools a person approves, and what reaches the model's provider. [A chat with an agent over HTTP](https://github.com/syv-ai/conductor/blob/main/docs/agent-chat.md) is a whole host.
