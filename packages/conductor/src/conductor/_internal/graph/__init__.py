"""Compiled graphs: a graph record checked against the nodes it uses, and ready to run.

A host stores a graph as a ``GraphRecord``. That's plain data: which nodes there are, and how they're wired.
Before it can run, the record is compiled against a registry of node definitions. Compiling checks every node and
edge. It also works out how the graph runs: where each input gets its value, and which nodes are called once per
item of a list. The result is a ``Graph``, which a host keeps and starts runs from.

The files:

- ``type.py``: ``Graph`` itself.
- ``compile.py``: the compiler behind ``Graph.compile``, which walks a record node by node.
- ``subgraphs.py``: compiles a record and each subgraph in it once, and finds the subgraphs that contain themselves.
- ``order.py``, ``edge_types.py``, ``loops.py`` and ``branches.py``: the rules the compiler applies, which keep no
  state: the order of the nodes, the types an edge carries and expects, which loops a node is in, and which branches
  it needs.
- ``declared_type.py`` and ``agreed_type.py``: the type of a graph input that the record declares, and of one that it
  gives none.
- ``no_value.py``: which outputs of a compiled graph may be ``None`` on a run, or skipped because of one.
- ``node.py`` and ``input.py``: the compiled nodes, and where each of their inputs gets its value.
- ``describe.py``: what ``graph.describe()`` shows a host.
- ``schemas.py``: ``graph.schemas``, one JSON schema of the graph's inputs and one of its outputs.
- ``unfinished.py``: which nodes the graph's problems stop, for a run that goes up to other nodes.
- ``validator.py``: the checks on what a graph is given, such as a caller's inputs and a run's limits.

Code outside this package imports from here only. The graph record itself is in ``record/``.
"""

from .compile import inputs_added_by_hooks
from .describe import (
    GraphDescription,
    GraphNodeDescription,
    InputSource,
    NodeInputDescription,
)
from .input import (
    GRAPH,
    CollectingInput,
    ConstantInput,
    Edge,
    EdgeInput,
    Input,
    MissingInput,
    loops_in_outer_graph,
    path_in_outer_graph,
    reads_whole_graph_input,
)
from .node import (
    CompiledFunctionNode,
    CompiledNode,
    CompiledSubgraphNode,
)
from .order import node_order
from .type import Definitions, Graph
from .validator import INPUTS_MAPPING, InstanceValidator, Limits, LimitsValidator, check_limits

__all__ = [
    "GRAPH",
    "INPUTS_MAPPING",
    "CollectingInput",
    "CompiledFunctionNode",
    "CompiledNode",
    "CompiledSubgraphNode",
    "ConstantInput",
    "Definitions",
    "Edge",
    "EdgeInput",
    "Graph",
    "GraphDescription",
    "GraphNodeDescription",
    "Input",
    "InputSource",
    "InstanceValidator",
    "Limits",
    "LimitsValidator",
    "MissingInput",
    "NodeInputDescription",
    "check_limits",
    "inputs_added_by_hooks",
    "loops_in_outer_graph",
    "node_order",
    "path_in_outer_graph",
    "reads_whole_graph_input",
]
