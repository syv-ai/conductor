"""Nodes: the building blocks a graph is made of.

A node is a step in a graph. Most nodes are a Python function under ``@node``. Its typed parameters are the
node's inputs, and its return type gives its outputs::

    @node("shout", title="Shout", description="Shouts a line.")
    def shout(line: str, mark: str = "!") -> str:
        return line.upper() + mark

A node can also be a whole graph record, used as one step in another graph. That is a subgraph, made with
``subgraph()``.

The package has these parts:

- ``declare.py`` has ``@node`` and ``subgraph()``, which make a node definition.
- ``docstring.py`` reads a person's texts from a function's docstring.
- ``type.py`` has what they make, ``FunctionDefinition`` and ``SubgraphDefinition``, and ``Upgrade``, which moves a
  graph from one version of a node to the next.
- ``hook.py`` has ``Hook``, a function that works out some of a node's inputs or outputs when a graph is compiled.
- ``source.py`` reads the function's source once: its code as text, with the code of what it uses from its own
  package, for the code fingerprint, and whether it raises ``Ask``.
- ``policy.py`` has ``Policy``, how the engine calls a node.
- ``running_calls.py`` has ``RunningCalls``, which counts how many calls of a node are running at once.
- ``describe.py`` has ``NodeDescription``, a node as an editor's palette shows it, and ``NodeTitles``, a
  registry's own words for a node, which ``type.py``'s ``retitled`` gives it.
- ``validator.py`` checks what a developer gives ``@node``, ``subgraph``, ``NodeRegistry`` and its methods
  (``DeclarationValidator``), and what a node's code returns: ``ReturnValidator`` for the function, ``HookValidator`` for
  its hooks, and ``RewriteValidator`` for the rewrite of an ``Upgrade``.
"""

from .declare import node, subgraph
from .describe import NodeDescription, NodeTitles
from .hook import Hook
from .policy import LONGEST_WAIT, Policy
from .running_calls import RunningCalls
from .type import (
    FunctionDefinition,
    NodeDefinition,
    SubgraphDefinition,
    Upgrade,
    code_text,
    context_parameter,
    description_of,
    gone_inputs,
    graph_as_code,
    hooks_of,
    input_default,
    input_names,
    input_ports,
    is_async,
    output_names,
    output_ports,
    required_constants,
    required_inputs,
    retitled,
    return_shape,
    shared_running_calls,
    with_added_inputs,
    with_defaults,
)
from .validator import (
    DeclarationValidator,
    EventValidator,
    Extra,
    HookValidator,
    ReturnValidator,
    RewriteValidator,
    node_definition,
)

__all__ = [
    "LONGEST_WAIT",
    "DeclarationValidator",
    "EventValidator",
    "Extra",
    "FunctionDefinition",
    "Hook",
    "HookValidator",
    "NodeDefinition",
    "NodeDescription",
    "NodeTitles",
    "Policy",
    "ReturnValidator",
    "RewriteValidator",
    "RunningCalls",
    "SubgraphDefinition",
    "Upgrade",
    "code_text",
    "context_parameter",
    "description_of",
    "gone_inputs",
    "graph_as_code",
    "hooks_of",
    "input_default",
    "input_names",
    "input_ports",
    "is_async",
    "node",
    "node_definition",
    "output_names",
    "output_ports",
    "required_constants",
    "required_inputs",
    "retitled",
    "return_shape",
    "shared_running_calls",
    "subgraph",
    "with_added_inputs",
    "with_defaults",
]
