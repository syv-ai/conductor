"""Node definitions: what ``@node`` and ``subgraph()`` make.

A node definition is one version of a node. It comes in two kinds. A ``FunctionDefinition`` wraps a Python
function, and a ``SubgraphDefinition`` wraps a graph record. ``NodeDefinition`` is either one.

For example, ``@node("shout", ...)`` on ``def shout(line: str, mark: str = "!") -> str`` makes a
``FunctionDefinition`` with the inputs ``line`` and ``mark`` and the output ``result``. ``declare.py`` builds it
from the function's signature.

A newer version names the one it replaces, and an ``Upgrade`` says how a graph moves from one to the other.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Generic, Literal, ParamSpec, Protocol, Self, TypeVar

from pydantic import MISSING, ConfigDict, JsonValue

from conductor._internal.base import REQUIRED
from conductor._internal.context import ContextParameter
from conductor._internal.port import Port, PortDescription, PortTitles, ReturnShape
from conductor._internal.record import GraphRecord

from .describe import NodeDescription, NodeTitles
from .policy import Policy
from .running_calls import RunningCalls

if TYPE_CHECKING:
    from .hook import Hook


class NodeFunction[**P, R](Protocol):
    """The function a node is made from: it can be called, and it knows where it was written.

    Every function, method and static method has these names. A message about the node uses them to say where the
    node was declared.
    """

    __name__: str
    __module__: str
    __qualname__: str

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R: ...


#: The names of the hooks a node may have, the same as the keywords ``@node`` takes them by.
HookName = Literal["compute_added_inputs", "compute_outputs"]


@dataclass(frozen=True)
class Upgrade:
    """How a graph that uses an older version of a node moves to the newer one.

    It goes on the newer version's ``@node``, beside ``replaces``. It is needed only when the newer version drops
    an input or an output the older one had. A dropped input needs a rename, a ``rewrite`` or a place in
    ``dropped_inputs``, and a dropped output a rename or a place in ``dropped_outputs``. A drop is said by name, so
    a port left out by accident is still refused where the version is declared.

    Only ``registry.upgrade`` uses it. Compiling never upgrades, so a graph saved at an old version runs that
    version.

    ``@node`` and ``subgraph`` hold each field to its annotation, strictly, where the newer version is declared, so
    ``Upgrade(renamed_inputs=5)`` is made, and refused there (``invalid_declaration_argument``). The declaration
    keeps the checked copy pydantic makes, each rename as a ``dict``, not the object it was given.

    Attributes:
        renamed_inputs: Old input names to new ones. Each input's constant, graph input and edges move to the new
            name, before ``rewrite`` runs.
        renamed_outputs: Old output names to new ones. Every edge that reads the old output, or a field of it,
            moves to the new name.
        rewrite: A function that takes the node's constants as one dict, and returns them for the newer version.
            Every key it returns becomes a constant, and a constant it leaves out is dropped. An input that takes a
            graph input or edges isn't in the dict, and a key returned for one is refused.
        dropped_inputs: Old input names that are gone, with no input taking their place. Each loses its constant,
            its graph input or the edges into it. Drops apply before renames, by old names. A ``rewrite`` still
            sees a dropped input's constant first, under its old name, unless a rename lands on that name.
        dropped_outputs: Old output names that are gone, with no output taking their place. Every edge that reads
            one, or a field of it, is removed, and so is every graph output that names it.
    """

    # @node checks its fields by these annotations, strictly, and not only that it is an Upgrade
    __pydantic_config__: ClassVar[ConfigDict] = ConfigDict(
        strict=True, revalidate_instances="always"
    )

    renamed_inputs: Mapping[str, str] = dataclasses.field(default_factory=dict[str, str])
    renamed_outputs: Mapping[str, str] = dataclasses.field(default_factory=dict[str, str])
    rewrite: Callable[[dict[str, JsonValue]], Mapping[str, object]] | None = None
    dropped_inputs: tuple[str, ...] = ()
    dropped_outputs: tuple[str, ...] = ()


@dataclass(frozen=True, eq=False, kw_only=True)
class _Version:
    """What every version of a node has, whether it is a function or a subgraph.

    It is never made on its own: a version is a ``FunctionDefinition`` or a ``SubgraphDefinition``. What conductor
    asks of either kind, such as the names of its inputs, is a function below (``input_names``). So a caller never
    has to ask which kind it has. Only work that differs by kind, such as compiling the node, matches on it.

    Attributes:
        id: The id a graph names the node by. Every saved graph that uses the node stores it, so changing it means
            changing saved data, not just a rename.
        version: Which version of the node this is, counted from 1. A graph names the version it uses.
        title: The node's name, as a person reads it. By default it is the id written out.
        description: What the node does, for a person. By default it is the first paragraph of the function's
            docstring (``read_docstring``), and ``None`` for a function with none and for a subgraph.
        category: The group an editor lists the node under. The host decides what the groups are.
        tags: The host's labels for finding the node.
        extra: The host's own JSON about the node. Conductor keeps it and shows it in ``describe()``, but never
            looks at it. It is this version's: for a record's node or a ``Waiting``, read
            ``registry[id].versions[version].extra``.
        docs: Longer markdown help, for when the description isn't enough.
        deprecated: What to use instead, for a version that is going away. ``None`` for one that isn't.
        replaces: The version before this one, with the same id, or ``None`` for a first version. It may be of
            the other kind.
        upgrade: How a graph moves from ``replaces`` to this version. Used only when ``replaces`` is set.
    """

    id: str
    version: int
    title: str
    description: str | None
    category: str = ""
    tags: tuple[str, ...] = ()
    extra: Mapping[str, JsonValue] = dataclasses.field(default_factory=dict[str, JsonValue])
    docs: str | None = None
    deprecated: str | None = None
    replaces: NodeDefinition | None = None
    upgrade: Upgrade = Upgrade()

    def __repr__(self) -> str:
        parts = [f"id={self.id!r}", f"version={self.version}", f"title={self.title!r}"]
        if self.category:
            parts.append(f"category={self.category!r}")
        if self.tags:
            parts.append(f"tags={self.tags!r}")
        return f"{type(self).__name__}({', '.join(parts)})"

    @functools.cached_property
    def versions(self) -> Mapping[int, Self | NodeDefinition]:
        """Every version of this node, by version number, newest first.

        If ``v3`` replaces ``v2``, which replaces ``v1``, then ``v3.versions`` is ``{3: v3, 2: v2, 1: v1}``. The
        mapping is read-only, since the definition is frozen.
        """
        older = {} if self.replaces is None else self.replaces.versions
        return MappingProxyType({self.version: self, **older})


#: The parameters of a node's function, which ``FunctionDefinition`` is generic over.
P = ParamSpec("P")

#: What a node's function returns. A definition is frozen, so one that returns a ``str`` is also one that returns an
#: ``object``, as ``NodeDefinition`` takes it. That is declared here, since ``class FunctionDefinition[**P, R]`` leaves
#: it to the type checker to work out. From Python 3.13 a dataclass has a ``__replace__`` that takes its fields, and
#: pyright then finds that the two differ and refuses every node given to ``make_graph``.
R_co = TypeVar("R_co", covariant=True)


@dataclass(frozen=True, eq=False, kw_only=True, repr=False)  # the version's own __repr__
class FunctionDefinition(_Version, Generic[P, R_co]):
    """A version of a node that is a Python function.

    ``@node`` on a ``def`` or an ``async def`` makes one. It is frozen, and it can be called with the function's own
    signature, so a node is tested by calling it: ``upper("a")``, or ``await fetch(url)`` for an ``async def``. A host
    gets it from ``registry[id]`` or ``registry.values()``.

    Attributes:
        function: The function each call runs.
        policy: How the engine calls the node: how many calls at once, retries, a time limit, and whether it
            reuses earlier results.
        asks: Whether the function may raise ``Ask`` to wait for a person, as ``@node(asks=True)`` says. The answer
            then becomes its outputs. Without it, ``@node`` or the run refuses the ``Ask``
            (``python -m conductor.about asking-a-person``).
    """

    function: NodeFunction[P, R_co]
    #: Each input by name, as the signature declares it (``input_ports``).
    _inputs: Mapping[str, Port]
    #: Each output by name, as the return type declares it (``output_ports``).
    _outputs: Mapping[str, Port]
    #: How the function returns its outputs (``return_shape``).
    _return_shape: ReturnShape
    #: The function's code as text (``code_text``).
    _code_text: str
    policy: Policy = Policy()
    #: The node's hooks, by name (``hooks_of``).
    _hooks: Mapping[HookName, Hook] = dataclasses.field(default_factory=dict[HookName, "Hook"])
    #: The first parameter, when it is ``Context[X]`` (``context_parameter``).
    _context: ContextParameter | None = None
    asks: bool = False
    #: How many calls of the node are running (``shared_running_calls``). ``@node`` makes it, and every copy a
    #: registry makes of the definition shares it.
    _running_calls: RunningCalls = dataclasses.field(default_factory=RunningCalls)

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R_co:
        """Calls the function, as a test or a host would."""
        return self.function(*args, **kwargs)

    def describe(self) -> NodeDescription:
        """Describes the node for an editor's palette."""
        return description_of(
            self,
            inputs={name: port.description for name, port in self._inputs.items()},
            outputs={name: port.description for name, port in self._outputs.items()},
            takes_added_inputs="compute_added_inputs" in self._hooks,
            computes_outputs="compute_outputs" in self._hooks,
            asks=self.asks,
        )


@dataclass(frozen=True, eq=False, kw_only=True, repr=False)  # the version's own __repr__
class SubgraphDefinition(_Version):
    """A version of a node that is a whole graph, used as one step in another graph.

    ``subgraph("loud", record)`` makes one. When a graph that uses it is compiled, the subgraph's own record is
    compiled on its own first. Its nodes then run in the outer graph where the subgraph node is.

    It has no function, so calling it is a type error. Its inputs and outputs are the graph's, and they are worked
    out when it is compiled.

    Attributes:
        graph: The graph record this subgraph is.
    """

    graph: GraphRecord


def graph_as_code(definition: SubgraphDefinition) -> str:
    """Returns the Python that reads a subgraph's graph record from a registry, for a message to show.

    It is ``registry['loud'].versions[1].graph`` for version 1 of ``loud``. An id may have a quote or a backslash in
    it, which ``repr`` escapes.
    """
    return f"registry[{definition.id!r}].versions[{definition.version}].graph"


#: One version of a node: a function, or a subgraph.
type NodeDefinition = FunctionDefinition[..., object] | SubgraphDefinition


def version_number(version: int | None, replaces: NodeDefinition | None) -> int:
    """Returns a node's version number: ``version`` if it is given, else one past the version ``replaces`` names, or 1
    for a first version."""
    if version is not None:
        return version
    if replaces is not None:
        return replaces.version + 1
    return 1


def input_names(definition: NodeDefinition) -> tuple[str, ...]:
    """Returns the names of a version's inputs.

    A function's are those its signature declares, in that order. A subgraph's are the graph inputs its record
    offers (``GraphRecord.inputs_offered``), sorted.
    """
    match definition:
        case FunctionDefinition():
            return tuple(definition._inputs)
        case SubgraphDefinition():
            return tuple(sorted(definition.graph.inputs_offered))


def required_inputs(definition: NodeDefinition) -> tuple[str, ...]:
    """Returns the names of the inputs an edge or a graph input must give a value, in the order of ``input_names``.

    That is each one with no default that isn't ``constant_only``.
    """
    match definition:
        case FunctionDefinition():
            return tuple(
                name
                for name, port in definition._inputs.items()
                if port.default is REQUIRED and not port.param.constant_only
            )
        case SubgraphDefinition():
            offered = definition.graph.inputs_offered
            return tuple(sorted(name for name in offered if offered[name].default is MISSING))


def required_constants(definition: NodeDefinition) -> tuple[str, ...]:
    """Returns the names of the inputs a graph must give a constant: each one with no default that is
    ``constant_only``.

    A subgraph has none: its inputs are graph inputs, and a graph input never takes only a constant.
    """
    match definition:
        case FunctionDefinition():
            return tuple(name for name, port in definition._inputs.items() if port.needs_a_constant)
        case SubgraphDefinition():
            return ()


def input_default(definition: NodeDefinition, name: str) -> JsonValue | MISSING:
    """Returns the default a version declares for the input ``name``, as JSON, or ``MISSING`` when it has none.

    An input a hook adds is in no definition but the one ``with_added_inputs`` returns, so it has none in any other.
    """
    match definition:
        case FunctionDefinition():
            port = definition._inputs.get(name)
            return MISSING if port is None else port.default_json
        case SubgraphDefinition():
            declared = definition.graph.inputs.get(name)
            return MISSING if declared is None else declared.default


def output_names(definition: NodeDefinition) -> tuple[str, ...]:
    """Returns the names of a version's outputs.

    A function's are in the order it declares them. A subgraph's are the graph outputs its record offers
    (``GraphRecord.outputs_offered``), sorted.
    """
    match definition:
        case FunctionDefinition():
            return tuple(definition._outputs)
        case SubgraphDefinition():
            return tuple(sorted(definition.graph.outputs_offered))


def input_ports(definition: FunctionDefinition[..., object]) -> Mapping[str, Port]:
    """Returns the inputs of a node's function by name, in the order its signature declares them.

    The ``Context`` parameter isn't an input, it is the ``context_parameter``. An input a hook adds isn't here either:
    it exists only on the node in a compiled graph.
    """
    return definition._inputs


def output_ports(definition: FunctionDefinition[..., object]) -> Mapping[str, Port]:
    """Returns the outputs of a node's function by name, in the order its return type declares them.

    That is ``result`` for one value, or one per field of a returned dataclass with no ``@host_type``. It is empty for
    a node with a ``compute_outputs`` hook, whose outputs exist only on the node in a compiled graph.
    """
    return definition._outputs


def return_shape(definition: FunctionDefinition[..., object]) -> ReturnShape:
    """Returns how a node's function returns its outputs.

    It is the dataclass of outputs the function declares, ``"mapping"`` when a ``compute_outputs`` hook gives them,
    ``"nothing"`` for ``-> None``, and ``"value"`` for one value, the output ``result``. A dataclass declared with
    ``@host_type`` is one value.
    """
    return definition._return_shape


def hooks_of(definition: NodeDefinition) -> Mapping[HookName, Hook]:
    """Returns the hooks of a version, by name, each as conductor read it from ``@node``.

    A subgraph has none: its inputs and outputs are all in its record.
    """
    match definition:
        case FunctionDefinition():
            return definition._hooks
        case SubgraphDefinition():
            return {}


def with_added_inputs(
    definition: FunctionDefinition[..., object], added: Mapping[str, Port]
) -> FunctionDefinition[..., object]:
    """Returns ``definition`` with the inputs its ``compute_added_inputs`` hook adds in one graph, as if declared.

    So ``input_names``, ``required_inputs`` and ``input_default`` say of them what they say of any input.
    """
    return dataclasses.replace(definition, _inputs={**definition._inputs, **added})


def context_parameter(definition: FunctionDefinition[..., object]) -> ContextParameter | None:
    """Returns the first parameter of a node's function, when it is ``Context[X]``, or ``None``.

    Each call gets the run's context there, first by position.
    """
    return definition._context


def is_async(definition: FunctionDefinition[..., object]) -> bool:
    """Whether a node's function is an ``async def``, so each call is awaited on an event loop."""
    return inspect.iscoroutinefunction(definition.function)


def code_text(definition: FunctionDefinition[..., object]) -> str:
    """Returns the code of a node's function as text that's the same on every Python version and in every process.

    It leaves out docstrings, and the code of the definitions of the function's own package that it uses comes after
    it (see ``read_code`` in ``source.py``). ``@node`` works it out when it declares the function, so a file replaced
    on disk later, as a deploy does while old processes still run, doesn't change it. A compiled node hashes it into
    its code fingerprint, which says whether an earlier call can be reused.
    """
    return definition._code_text


def shared_running_calls(definition: FunctionDefinition[..., object]) -> RunningCalls | None:
    """Returns the counter of a node's running calls across the process, which ``policy.concurrency`` limits.

    It is ``None`` for a node that sets no ``concurrency``, since each run counts the calls of such a node itself.
    """
    return None if definition.policy.concurrency is None else definition._running_calls


def description_of(
    definition: NodeDefinition,
    *,
    inputs: dict[str, PortDescription],
    outputs: dict[str, PortDescription],
    asks: bool,
    takes_added_inputs: bool,
    computes_outputs: bool,
) -> NodeDescription:
    """Describes a version of a node for an editor's palette.

    The parts that differ between a function and a subgraph are passed in, since each kind works them out its own
    way: ``FunctionDefinition.describe`` from its signature, and a registry by compiling the subgraph.

    Args:
        definition: The version.
        inputs: The node's inputs, by name.
        outputs: The node's outputs, by name.
        asks: Whether a call may wait for a person.
        takes_added_inputs: Whether the node's constants can add inputs.
        computes_outputs: Whether the node's outputs depend on its constants and on the types its edges bring.
    """
    return NodeDescription(
        id=definition.id,
        version=definition.version,
        versions=list(definition.versions),
        title=definition.title,
        description=definition.description,
        category=definition.category,
        tags=list(definition.tags),
        extra=dict(definition.extra),
        docs=definition.docs,
        deprecated=definition.deprecated,
        inputs=inputs,
        outputs=outputs,
        asks=asks,
        takes_added_inputs=takes_added_inputs,
        computes_outputs=computes_outputs,
    )


def gone_inputs(older: NodeDefinition, newer: NodeDefinition) -> set[str]:
    """Returns the inputs of ``older`` that ``newer``, the version replacing it, neither has nor renames."""
    return set(input_names(older)) - set(input_names(newer)) - newer.upgrade.renamed_inputs.keys()


def gone_outputs(older: NodeDefinition, newer: NodeDefinition) -> set[str]:
    """Returns the outputs of ``older`` that ``newer``, the version replacing it, neither has nor renames."""
    return (
        set(output_names(older)) - set(output_names(newer)) - newer.upgrade.renamed_outputs.keys()
    )


def with_defaults(
    definition: NodeDefinition,
    *,
    tags: tuple[str, ...],
    category: str,
    extra: Mapping[str, JsonValue],
) -> NodeDefinition:
    """Returns ``definition`` with a registry's default tags, category and ``extra`` filled in.

    The node's own values win. Say ``shout`` has ``tags=("text",)`` and no category, and it is added to a registry
    with ``tags=("demo",)`` and ``category="Text"``. It gets ``tags=("demo", "text")``, with the registry's tags
    first, and ``category="Text"``. A node's own category and its own ``extra`` keys are kept.

    Every older version it replaces gets the same defaults. If nothing changes, ``definition`` itself is returned.
    """
    merged_tags = tuple(dict.fromkeys((*tags, *definition.tags)))
    merged_category = definition.category or category
    merged_extra = {**extra, **definition.extra}
    replaces = (
        None
        if definition.replaces is None
        else with_defaults(definition.replaces, tags=tags, category=category, extra=extra)
    )
    if (merged_tags, merged_category, merged_extra, replaces) == (
        definition.tags,
        definition.category,
        dict(definition.extra),
        definition.replaces,
    ):
        return definition
    return dataclasses.replace(
        definition,
        tags=merged_tags,
        category=merged_category,
        extra=MappingProxyType(merged_extra),
        replaces=replaces,
    )


def retitled(definition: NodeDefinition, titles: NodeTitles) -> NodeDefinition:
    """Returns ``definition`` with a registry's own words for it (``registry.with_titles``).

    The title and description ``titles`` gives replace the node's own. Each port it names gets its titles on top of
    any it has (``Port.retitled``). A hook gets them for the ports it gives (``Hook.retitled``), since those exist only
    when a graph is compiled. Every older version it replaces is retitled the same way, each port where that version
    has it. A subgraph's ports are its graph's inputs and outputs, so only its title and description
    are here.
    """
    title = titles.get("title", definition.title)
    description = titles.get("description", definition.description)
    replaces = None if definition.replaces is None else retitled(definition.replaces, titles)
    match definition:
        case FunctionDefinition():
            input_titles, output_titles = titles.get("inputs", {}), titles.get("outputs", {})
            titles_by_hook: dict[HookName, Mapping[str, PortTitles]] = {
                "compute_added_inputs": input_titles,
                "compute_outputs": output_titles,
            }
            return dataclasses.replace(
                definition,
                title=title,
                description=description,
                _inputs=_retitled_ports(definition._inputs, input_titles),
                _outputs=_retitled_ports(definition._outputs, output_titles),
                _hooks={
                    name: hook.retitled(titles_by_hook[name])
                    for name, hook in definition._hooks.items()
                },
                replaces=replaces,
            )
        case SubgraphDefinition():
            return dataclasses.replace(
                definition, title=title, description=description, replaces=replaces
            )


def _retitled_ports(ports: Mapping[str, Port], titles: Mapping[str, PortTitles]) -> dict[str, Port]:
    """Returns ``ports``, each one ``titles`` names with those titles on top of its own."""
    return {
        name: port.retitled(titles[name]) if name in titles else port
        for name, port in ports.items()
    }
