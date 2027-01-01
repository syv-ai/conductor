"""Checking what a host gives a registry: the arguments of ``NodeRegistry`` and its methods, and its titles.

``REGISTRY_ARGUMENTS`` checks each argument by its annotation, for ``DeclarationValidator``. So a function with no
``@node`` above it is refused where ``registry.add`` is given it.

``TitlesValidator`` checks the titles of the nodes, the types and the categories in two steps. First their shape, as
every argument of a declaration is checked (``DeclarationValidator``): a ``NodeTitles`` per node id, a title per type
and per category, no blank title, no key the shape doesn't name. Then each key against the registry:
``nodes={"text-uppr": {...}}`` names no node there, ``types={"strr": "Tekst"}`` no type, and
``categories={"lgic": "Logik"}`` no category of its nodes, so all three are refused.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Annotated, Any, NamedTuple, TypedDict

from pydantic import (
    ConfigDict,
    PlainValidator,
    StrictStr,
    TypeAdapter,
    with_config,
)
from pydantic_core import PydanticKnownError

from conductor._internal.base import Validator, canonical_json
from conductor._internal.graph import Definitions
from conductor._internal.node import (
    DeclarationValidator,
    Extra,
    FunctionDefinition,
    Hook,
    NodeDefinition,
    NodeTitles,
    SubgraphDefinition,
    hooks_of,
    input_ports,
    node_definition,
    output_ports,
)
from conductor._internal.problem import (
    NodeDeclarationError,
    arguments_reason,
    conductor_error,
    declaration_problems,
    shape_error,
)
from conductor._internal.types import NotBlank, choice_key

#: How the method that takes the titles is named in a message.
_DECLARED_WITH = "registry.with_titles"


def _a_registry(given: Any) -> Any:
    """Takes a ``NodeRegistry``, known by what a graph is compiled against (``Definitions``).

    Raises:
        PydanticKnownError: ``is_instance_of``, for anything else.
    """
    if isinstance(given, Definitions):
        return given
    raise PydanticKnownError("is_instance_of", {"class": "NodeRegistry"})


@with_config(ConfigDict(strict=True))
class RegistryArguments(TypedDict, total=False):
    """The arguments of ``NodeRegistry`` and of the methods that add to it, by name.

    Each caller gives only the arguments it has: ``registry.add`` its ``definitions``, ``registry.replace`` its
    ``definition``, and ``registry.add_subregistry`` its ``subregistry``.
    """

    category: StrictStr
    tags: Sequence[StrictStr]
    extra: Extra
    types: Iterable[Any]
    context_type: type | None
    definitions: Sequence[Annotated[NodeDefinition, PlainValidator(node_definition)]]
    definition: Annotated[NodeDefinition, PlainValidator(node_definition)]
    subregistry: Annotated[Any, PlainValidator(_a_registry)]


REGISTRY_ARGUMENTS = TypeAdapter(RegistryArguments)


@with_config(ConfigDict(strict=True))
class TitlesArguments(TypedDict):
    """The arguments of ``registry.with_titles``, by name, as its signature declares them. No title is blank."""

    nodes: Mapping[StrictStr, NodeTitles]
    types: Mapping[StrictStr, NotBlank]
    categories: Mapping[StrictStr, NotBlank]


_TITLES_ARGUMENTS = TypeAdapter(TitlesArguments)


class GivenTitles(NamedTuple):
    """The titles ``registry.with_titles`` was given, once checked.

    Attributes:
        nodes: A ``NodeTitles`` for each node, by its id.
        types: A title for each type, by its id.
        categories: A title for each category, by its id.
    """

    nodes: dict[str, NodeTitles]
    types: dict[str, str]
    categories: dict[str, str]


class TitlesValidator(Validator[Mapping[str, Any], GivenTitles]):
    """A validator for the titles a host gives a registry's nodes, types and categories.

    It is called with every argument of ``with_titles`` by name, ``{"nodes": ..., "types": ..., "categories": ...}``,
    always all three, and returns them checked as ``GivenTitles``. Each key must name something the registry has. Under
    ``nodes`` that is a node by its id, under it a port some function version of the node declares, and under that a
    choice or a suggestion of the port by its key (``choice_key``). A version with a hook may get a port of any other name once a graph
    is compiled (``Hook.may_give``), so a title for such a name is taken unchecked, with its choices. A subgraph
    declares no ports of its own, since its ports are its graph's inputs and outputs. Under ``types`` it is a type of
    the registry by its id, such as ``"str"``, and under ``categories`` a category one of the nodes has, such as
    ``"logic"``.

    Raises (when called):
        NodeDeclarationError: One ``invalid_declaration_argument``. A fault in the shape is refused as
            ``DeclarationValidator`` refuses it, ``blank_text`` for a blank title among them. Once the shape is right,
            each key that names nothing here is ``not_in_registry`` in ``ctx.errors``, at the key: ``["nodes", id,
            "[key]"]`` for a node, ``["nodes", id, "inputs", name, "[key]"]`` for a port, ``[..., "choices", key,
            "[key]"]`` for a choice, ``["types", id, "[key]"]`` for a type and ``["categories", category, "[key]"]``
            for a category. So is a choice key that names two of a port's choices, as ``"1"`` names both ``1`` and
            ``"1"``.
    """

    def __init__(
        self,
        nodes: Mapping[str, NodeDefinition],
        types: Collection[str],
        categories: Collection[str],
    ) -> None:
        """Builds the validator for the titles of what is in a registry.

        Args:
            nodes: The registry's nodes, by id.
            types: The ids of the registry's types.
            categories: The categories those nodes have.
        """
        self._nodes = nodes
        self._types = types
        self._categories = categories

    def __call__(self, arguments: Mapping[str, Any]) -> GivenTitles:
        """Checks ``arguments``, what ``with_titles`` was given, and returns them.

        Raises:
            NodeDeclarationError: See the class.
        """
        read = DeclarationValidator(_DECLARED_WITH, _TITLES_ARGUMENTS)(arguments)
        given = GivenTitles(
            nodes=dict(read["nodes"]),
            types=dict(read["types"]),
            categories=dict(read["categories"]),
        )
        faults: list[dict[str, Any]] = []

        def refuse(loc: tuple[str, ...], message: str, **ctx: str) -> None:
            fault = conductor_error("not_in_registry", message, ctx)
            faults.append(shape_error(fault, [*loc, "[key]"]))

        for node_id, node_titles in given.nodes.items():
            definition = self._nodes.get(node_id)
            if definition is None:
                refuse(
                    ("nodes", node_id),
                    "'{key}' isn't the id of a node in the registry",
                    key=node_id,
                )
                continue
            declared = _declared_ports(definition)
            named = {
                "inputs": node_titles.get("inputs", {}),
                "outputs": node_titles.get("outputs", {}),
            }
            hooks = _hooks(definition)
            for side, ports in named.items():
                for name, port_titles in ports.items():
                    if name not in declared[side]:
                        if any(hook.may_give(name) for hook in hooks[side]):
                            continue
                        refuse(
                            ("nodes", node_id, side, name),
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
                                ("nodes", node_id, side, name, "choices", key),
                                "'{key}' isn't the id of a choice or a suggestion of '{port}' on the node '{node}'"
                                if not choices
                                else "'{key}' names more than one choice or suggestion of '{port}' on the node '{node}'",
                                key=key,
                                port=name,
                                node=node_id,
                            )
        for type_id in given.types:
            if type_id not in self._types:
                refuse(
                    ("types", type_id),
                    "'{key}' isn't the id of a type in the registry",
                    key=type_id,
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


def _hooks(definition: NodeDefinition) -> dict[str, list[Hook]]:
    """Returns the hooks of the versions of ``definition``, by the side whose ports they give (``"inputs"`` or
    ``"outputs"``)."""
    hooks = [hooks_of(version) for version in definition.versions.values()]
    return {
        "inputs": [
            each["compute_added_inputs"] for each in hooks if "compute_added_inputs" in each
        ],
        "outputs": [each["compute_outputs"] for each in hooks if "compute_outputs" in each],
    }


def _declared_ports(definition: NodeDefinition) -> dict[str, dict[str, dict[str, set[str]]]]:
    """Returns the ports the function versions of ``definition`` declare, by side (``"inputs"`` or ``"outputs"``) and
    name, each with its choices and suggestions across those versions: by key (``choice_key``), the JSON text of each choice's id."""
    declared: dict[str, dict[str, dict[str, set[str]]]] = {"inputs": {}, "outputs": {}}
    for version in definition.versions.values():
        match version:
            case FunctionDefinition():
                for side, ports in (
                    ("inputs", input_ports(version)),
                    ("outputs", output_ports(version)),
                ):
                    for name, port in ports.items():
                        by_key = declared[side].setdefault(name, {})
                        for choice in port.named_values:
                            by_key.setdefault(choice_key(choice.id), set()).add(
                                canonical_json(choice.id)
                            )
            case SubgraphDefinition():
                pass
    return declared
