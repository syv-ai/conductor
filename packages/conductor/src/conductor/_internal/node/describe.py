"""``NodeDescription``, a node as an editor's palette shows it, and ``NodeTitles``, a host's own words for it.

``shout.describe()`` gives ``NodeDescription(id="shout", ...)``. A function node and a subgraph are described the
same way.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TypedDict

from pydantic import ConfigDict, JsonValue, with_config

from conductor._internal.base import ConductorModel
from conductor._internal.port import PortDescription, PortTitles
from conductor._internal.types import NotBlank


@with_config(ConfigDict(strict=True, extra="forbid"))
class NodeTitles(TypedDict, total=False):
    """A host's own title and description for a node, and the titles of its inputs and outputs.

    ``registry.with_titles`` gives them to a node by its id, as in another language. Every place a host reads the node
    shows them in place of the node's own, and what they leave out keeps the node's words::

        {
            "title": "Store bogstaver",
            "inputs": {"text": {"title": "Tekst"}},
            "outputs": {"result": {"title": "Med store bogstaver"}},
        }

    They go to every version of the node, and each port to every version that has it. A port one of the node's hooks
    gives can be named too, though it exists only once a graph is compiled.

    Attributes:
        title: The node's title.
        description: What the node does.
        inputs: The titles of the node's inputs, by name.
        outputs: The titles of the node's outputs, by name.
    """

    title: NotBlank
    description: NotBlank
    inputs: Mapping[str, PortTitles]
    outputs: Mapping[str, PortTitles]


class NodeDescription(ConductorModel):
    """A node as an editor's palette shows it, whether it is a function or a subgraph.

    A palette lets a person pick a node and wire it into a graph. So this has what that needs: what the node is,
    its inputs and outputs, and whether a call can wait for a person (``asks``). The node's ``Policy`` isn't here.
    It stays on the definition, since a subgraph is never called and has none.

    Attributes:
        id: The id a graph names the node by.
        version: The version described, which is the newest.
        versions: Every version there is, newest first.
        title: The node's name, as a person reads it.
        description: What the node does, for a person who isn't a developer. It is ``None`` when nobody wrote one.
        category: The group a palette lists the node under.
        tags: Words a palette can filter by.
        extra: The host's own data on the node. Conductor never looks at it.
        docs: A longer text or a link about the node.
        deprecated: What to use instead, for a version that is going away. ``None`` for one that isn't.
        inputs: The node's inputs, by name, in the order the node declares them.
        outputs: The node's outputs, by name, in that order too.
        asks: Whether a call may wait for a person. That is a function that raises ``Ask``, or a subgraph with such
            a node somewhere inside. A graph with such a node can pause, so a host can't run it unattended.
        takes_added_inputs: Whether the node's constants can add inputs. Never for a subgraph.
        computes_outputs: Whether the node's outputs depend on its constants and on the types its edges bring.
            Never for a subgraph.
    """

    id: str
    version: int
    versions: list[int]
    title: str
    description: str | None
    category: str
    tags: list[str]
    extra: dict[str, JsonValue]
    docs: str | None
    deprecated: str | None
    inputs: dict[str, PortDescription]
    outputs: dict[str, PortDescription]
    asks: bool
    takes_added_inputs: bool
    computes_outputs: bool
