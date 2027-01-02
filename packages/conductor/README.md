# syv-conductor

Conductor runs graphs of typed Python functions. You write the functions, a graph of them is plain data, and conductor checks the graph and runs it.

```bash
uv add syv-conductor
```

```python
from conductor import Graph, NodeRegistry, Series, make_graph

registry = NodeRegistry()


@registry.node("lines")
def lines(text: str) -> Series[str]:
    """The lines of a text."""
    return text.splitlines()


@registry.node("shout")
def shout(line: str) -> str:
    """Puts a line in capitals."""
    return line.upper()


graph = Graph.compile(make_graph(lines, shout), registry)
print(graph.run_sync({"text": "hello\nada"}).outputs)  # {'result': ['HELLO', 'ADA']}
```

A node's type hints are its interface. `lines` returns a `Series`, and `shout` takes one text, so conductor calls `shout` once per line.

A node can also be retried when it fails, or stop to ask a person, and a run is saved as JSON and goes on in another process. The [README](https://github.com/syv-ai/conductor#readme) goes on from here, and `python -m conductor.about` prints the whole reference for the version you installed.

Three companion packages are released with it at the same version: `syv-conductor-nodes`, nodes that only compute, `syv-conductor-providers`, a worker that keeps runs in a database, with a FastAPI router that serves them, and `syv-conductor-ai`, your nodes as the tools of a Pydantic AI agent. The documentation is at https://syv-ai.github.io/conductor/, and the code and the changelog are in the repository: https://github.com/syv-ai/conductor
