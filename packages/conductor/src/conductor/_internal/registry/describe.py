"""``RegistryDescription`` and ``TypeDescription``, a registry as an editor's palette is shown it.

``registry.describe()`` gives a ``RegistryDescription``: every node, every category and every type. Each type says
which types a value of it can be wired into, so an editor knows which edges to allow.
"""

from __future__ import annotations

from conductor._internal.base import ConductorModel
from conductor._internal.node import NodeDescription


class TypeDescription(ConductorModel):
    """A value type, as an editor is shown it.

    Attributes:
        id: The type's id.
        title: The type's name, as a person reads it: the one ``registry.with_titles`` gives, or else its own.
        accepted_as: The ids of every type that takes a value of this one, this type included. An edge from an
            output of this type may lead into an input of any of them.
    """

    id: str
    title: str
    accepted_as: list[str]


class RegistryDescription(ConductorModel):
    """A registry as an editor's palette is shown it: every node, every category and every type.

    Attributes:
        nodes: Every node in the registry, by id, in the order they were added.
        types: Every type the nodes use, and every type the host named, by id.
        categories: The title of each category a node has, by the category's id, in the order the nodes were
            added, as ``{"logic": "Logik"}``. The title is the one ``registry.with_titles`` gives, or else the id.
            A node with no category adds none.
    """

    nodes: dict[str, NodeDescription]
    types: dict[str, TypeDescription]
    categories: dict[str, str] = {}
