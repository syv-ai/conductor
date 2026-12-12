"""Checking the titles a host gives a registry, for ``registry.with_titles``.

``TitlesValidator`` checks the titles of the nodes and of their categories in two steps. First their shape, as
every argument of a declaration is checked (``DeclarationValidator``): a ``NodeTitles`` per node id, a title per
category, no blank title, no key the shape doesn't name. Then each key against the registry:
``{"text-uppr": {...}}`` names no node there, and ``categories={"lgic": "Logik"}`` no category of its nodes, so
both are refused.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any, NamedTuple

from conductor._internal.base import Validator, canonical_json
from conductor._internal.node import (
    DeclarationValidator,
    FunctionDefinition,
    NodeDefinition,
    NodeTitles,
    SubgraphDefinition,
)
from conductor._internal.problem import (
    NodeDeclarationError,
    arguments_reason,
    conductor_error,
    declaration_problems,
    shape_error,
)
from conductor._internal.types import choice_key

#: How the method that takes the titles is named in a message.
_DECLARED_WITH = "registry.with_titles"


class GivenTitles(NamedTuple):
    """The titles ``registry.with_titles`` was given, once checked.

    Attributes:
        nodes: A ``NodeTitles`` for each node, by its id.
        categories: A title for each category, by its id.
    """

    nodes: dict[str, NodeTitles]
    categories: dict[str, str]


class TitlesValidator(Validator[Mapping[str, Any], GivenTitles]):
    """A validator for the titles a host gives a registry's nodes and their categories.

    It is called with both arguments of ``with_titles`` by name, ``{"titles": ..., "categories": ...}``, always
    both, and returns them checked as ``GivenTitles``. Each key must name something the registry has. Under
    ``titles`` that is a node by its id, under it a port some function version of the node declares, and under that a
    choice of the port by its key (``choice_key``). A subgraph declares no ports of its own, since its ports are its
    graph's inputs and outputs. Under ``categories`` it is a category one of the nodes has, such as ``"logic"``.

    Raises (when called):
        NodeDeclarationError: One ``invalid_declaration_argument``. A fault in the shape is refused as
            ``DeclarationValidator`` refuses it, ``blank_text`` for a blank title among them. Once the shape is right,
            each key that names nothing here is ``not_in_registry`` in ``ctx.errors``, at the key: ``["titles", id,
            "[key]"]`` for a node, ``["titles", id, "inputs", name, "[key]"]`` for a port, and ``[..., "choices", key,
            "[key]"]`` for a choice, and ``["categories", category, "[key]"]`` for a category. So is a choice key
            that names two of a port's choices, as ``"1"`` names both ``1`` and ``"1"``.
    """

    def __init__(self, nodes: Mapping[str, NodeDefinition], categories: Collection[str]) -> None:
        """Builds the validator for the titles of a registry's nodes and categories.

        Args:
            nodes: The registry's nodes, by id.
            categories: The categories those nodes have.
        """
        self._nodes = nodes
        self._categories = categories

    def __call__(self, arguments: Mapping[str, Any]) -> GivenTitles:
        """Checks ``arguments``, the ``titles`` and ``categories`` given to ``with_titles``, and returns them.

        Raises:
            NodeDeclarationError: See the class.
        """
        read = DeclarationValidator(_DECLARED_WITH)(arguments)
        given = GivenTitles(nodes=dict(read["titles"]), categories=dict(read["categories"]))
        faults: list[dict[str, Any]] = []

        def refuse(loc: tuple[str, ...], message: str, **ctx: str) -> None:
            fault = conductor_error("not_in_registry", message, ctx)
            faults.append(shape_error(fault, [*loc, "[key]"]))

        for node_id, node_titles in given.nodes.items():
            definition = self._nodes.get(node_id)
            if definition is None:
                refuse(
                    ("titles", node_id),
                    "'{key}' isn't the id of a node in the registry",
                    key=node_id,
                )
                continue
            declared = _declared_ports(definition)
            named = {
                "inputs": node_titles.get("inputs", {}),
                "outputs": node_titles.get("outputs", {}),
            }
            for side, ports in named.items():
                for name, port_titles in ports.items():
                    if name not in declared[side]:
                        refuse(
                            ("titles", node_id, side, name),
                            "'{key}' isn't one of the {side} the node '{node}' declares",
                            key=name,
                            side=side,
                            node=node_id,
                        )
                        continue
                    for key in port_titles.get("choices", {}):
                        choices = declared[side][name].get(key, set())
                        if len(choices) != 1:
                            refuse(
                                ("titles", node_id, side, name, "choices", key),
                                "'{key}' isn't the id of a choice of '{port}' on the node '{node}'"
                                if not choices
                                else "'{key}' names more than one choice of '{port}' on the node '{node}'",
                                key=key,
                                port=name,
                                node=node_id,
                            )
        for category in given.categories:
            if category not in self._categories:
                refuse(
                    ("categories", category),
                    "'{key}' isn't the category of a node in the registry",
                    key=category,
                )
        if faults:
            raise NodeDeclarationError(
                declaration_problems.invalid_declaration_argument(
                    declared_with=_DECLARED_WITH, reason=arguments_reason(faults), errors=faults
                )
            )
        return given


def _declared_ports(definition: NodeDefinition) -> dict[str, dict[str, dict[str, set[str]]]]:
    """Returns the ports the function versions of ``definition`` declare, by side (``"inputs"`` or ``"outputs"``) and
    name, each with its choices across those versions: by key (``choice_key``), the JSON text of each choice's id."""
    declared: dict[str, dict[str, dict[str, set[str]]]] = {"inputs": {}, "outputs": {}}
    for version in definition.versions.values():
        match version:
            case FunctionDefinition():
                for side, ports in (("inputs", version.inputs), ("outputs", version.outputs)):
                    for name, port in ports.items():
                        by_key = declared[side].setdefault(name, {})
                        for choice in port.type.choices or ():
                            by_key.setdefault(choice_key(choice.id), set()).add(
                                canonical_json(choice.id)
                            )
            case SubgraphDefinition():
                pass
    return declared
