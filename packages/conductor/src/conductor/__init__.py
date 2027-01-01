"""Conductor runs graphs of typed Python functions.

A node is a Python function under ``@node``. Its type hints say what it takes and what it returns. A graph is
data: a ``GraphRecord`` lists the nodes it uses and which outputs feed which inputs. A run is data too, so it can be
saved as JSON and picked up again later.

A node author writes nodes with ``@node``, and uses ``Param``, ``Series``, ``Table``, ``SKIPPED``, ``Ask``,
``Choice`` and ``emit`` inside them. A host puts the nodes in a ``NodeRegistry``, compiles a record into a
``Graph`` and runs it. A ``Run`` can stop to wait for a person, take their answer and carry on.

Code outside conductor imports from five modules, and each lists its names in ``__all__``:

- ``conductor``, this module.
- ``conductor.widgets``, the controls an editor shows for an input.
- ``conductor.events``, what a run reports as it goes.
- ``conductor.testing``, one test for a whole registry.
- ``conductor.about``, the reference, also printed by ``python -m conductor.about``.

Everything in ``conductor._internal`` is private and may change.
"""

from typing import TYPE_CHECKING

from conductor._internal.ask import Ask
from conductor._internal.base import (
    JSON_CONFIG,
    SKIPPED,
    GraphInputEntry,
    Name,
    Source,
    SubgraphSource,
)
from conductor._internal.context import Context
from conductor._internal.graph import (
    Graph,
    GraphDescription,
    GraphNodeDescription,
    InputSource,
    NodeInputDescription,
    check_limits,
)
from conductor._internal.make_graph import make_graph
from conductor._internal.node import (
    FunctionDefinition,
    NodeDefinition,
    NodeDescription,
    NodeTitles,
    Policy,
    SubgraphDefinition,
    Upgrade,
    node,
    subgraph,
)
from conductor._internal.port import PortDescription, PortTitles
from conductor._internal.problem import (
    DECLARATION_PROBLEMS,
    PROBLEMS,
    ExternalError,
    InvalidCallError,
    NodeDeclarationError,
    NodeError,
    Problem,
    ProblemCatalogue,
    ProblemKind,
    RunError,
)
from conductor._internal.record import (
    ColumnRecord,
    ConstantEntry,
    GraphInputRecord,
    GraphOutputRecord,
    GraphRecord,
    InputEntry,
    NodeRecord,
    SourcesEntry,
    read_json,
)
from conductor._internal.registry import NodeRegistry, RegistryDescription, TypeDescription
from conductor._internal.run import (
    RUN_ENDED_EARLY,
    RUN_ENDED_FOR_GOOD,
    RUN_GOING_ON,
    Asked,
    CallCount,
    NoneInputCall,
    Run,
    RunProgress,
    RunStatus,
    Waiting,
    emit,
)
from conductor._internal.series import Series
from conductor._internal.table import Table
from conductor._internal.types import Choice, ChoiceTitles, Column, Param, host_type, type_fields

# The reference (``python -m conductor.about``) lists the names in this order, so they are grouped by subject.
__all__ = [
    # Writing a node
    "node",
    "subgraph",
    "NodeDefinition",
    "FunctionDefinition",
    "SubgraphDefinition",
    "Upgrade",
    "Policy",
    "Param",
    "Context",
    "Series",
    "Table",
    "Column",
    "host_type",
    "type_fields",
    # Inside a node
    "SKIPPED",
    "Ask",
    "Choice",
    "emit",
    "NodeError",
    "ExternalError",
    # The registry
    "NodeRegistry",
    "NodeTitles",
    "PortTitles",
    "ChoiceTitles",
    # A graph
    "GraphRecord",
    "GraphInputRecord",
    "ColumnRecord",
    "GraphOutputRecord",
    "NodeRecord",
    "InputEntry",
    "ConstantEntry",
    "GraphInputEntry",
    "SourcesEntry",
    "Source",
    "Name",
    "JSON_CONFIG",
    "make_graph",
    "Graph",
    "read_json",
    # A run
    "Run",
    "Waiting",
    "Asked",
    "NoneInputCall",
    "RunProgress",
    "CallCount",
    "RunStatus",
    "RUN_GOING_ON",
    "RUN_ENDED_EARLY",
    "RUN_ENDED_FOR_GOOD",
    "check_limits",
    # What an editor reads
    "PortDescription",
    "NodeDescription",
    "RegistryDescription",
    "TypeDescription",
    "GraphDescription",
    "GraphNodeDescription",
    "NodeInputDescription",
    "InputSource",
    "SubgraphSource",
    # Errors
    "NodeDeclarationError",
    "InvalidCallError",
    "RunError",
    "Problem",
    "PROBLEMS",
    "DECLARATION_PROBLEMS",
    "ProblemCatalogue",
    "ProblemKind",
]
