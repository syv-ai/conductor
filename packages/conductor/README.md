# syv-conductor

Conductor runs graphs of typed Python functions. You write the functions, a graph of them is plain data, and conductor checks the graph and runs it.

```bash
uv add syv-conductor
```

```python
from conductor import Graph, NodeRegistry, Series, make_graph

registry = NodeRegistry()


@registry.node("lines", title="Lines", description="The lines of a text.")
def lines(text: str) -> Series[str]:
    return text.splitlines()


@registry.node("shout", title="Shout", description="Puts a line in capitals.")
def shout(line: str) -> str:
    return line.upper()


graph = Graph.compile(make_graph(lines, shout), registry)
print(graph.run({"text": "hello\nada"}).outputs)  # {'result': ['HELLO', 'ADA']}
```

A node's type hints are its interface. `lines` returns a `Series`, and `shout` takes one text, so conductor calls `shout` once per line.

A node can also be retried when it fails, or stop to ask a person, and a run is saved as JSON and goes on in another process. The [README](https://github.com/syv-ai/conductor#readme) goes on from here, and `python -m conductor.about` prints the whole reference for the version you installed.

Two companion packages are released with it at the same version: `syv-conductor-nodes`, nodes that only compute, and `syv-conductor-providers`, a worker that keeps runs in a database, with a FastAPI router that serves them. The documentation, the examples and the changelog live in the repository: https://github.com/syv-ai/conductor
