"""``NodeRegistry``, the nodes a host offers, by id, and the types they use.

Making a node and offering it are two steps. ``@node`` makes it, and a registry offers it. Nodes go on a registry
much like routes go on a FastAPI router::

    text = NodeRegistry(category="text", tags=["builtin"])

    @text.node("upper", title="Upper", description="Upper-cases a text.")
    def upper(value: str) -> str:
        return value.upper()

    registry = NodeRegistry()
    registry.add_subregistry(text)
    registry.add(shout)              # a plain @node from elsewhere

A registry can give its nodes a default ``category``, ``tags`` and ``extra``. A node keeps any of its own. Here
``upper`` gets the category ``"text"`` and the tag ``"builtin"``.

A registry also knows every value type its nodes use, each by its id. Types belong to one registry, not the whole
process, so two registries may each have their own ``text`` type. ``registry.describe()`` shows an editor every node
and every type.

A host can give the nodes titles of its own, as in another language: ``registry.with_titles`` returns a new registry
whose nodes are copies with those titles, so everything that reads them shows them. It can title the nodes' types and
categories too, which ``registry.describe()`` shows.

``Graph.compile(record, registry)`` compiles a graph record against a registry. The graph keeps its own copy of the
nodes it used, so a later change to the registry doesn't reach it.
"""

from __future__ import annotations

import copy
from collections import ChainMap
from collections.abc import Callable, Container, Iterable, Iterator, Mapping
from types import MappingProxyType
from typing import Any, Concatenate, Generic, overload

from pydantic import JsonValue

from conductor._internal.context import C
from conductor._internal.graph import Graph, InstanceValidator
from conductor._internal.node import (
    DeclarationValidator,
    EventValidator,
    FunctionDefinition,
    NodeDefinition,
    NodeDescription,
    NodeTitles,
    SubgraphDefinition,
    description_of,
    graph_as_code,
    input_ports,
    node,
    output_ports,
    retitled,
    subgraph,
    with_defaults,
)
from conductor._internal.problem import LOGGER, NodeDeclarationError, declaration_problems
from conductor._internal.record import GivenRecord, GraphRecord
from conductor._internal.types import Type
from conductor._internal.utils import comma_separated, plural, qualified_name

from .describe import RegistryDescription, TypeDescription
from .upgrade import upgraded
from .validator import REGISTRY_ARGUMENTS, TitlesValidator

_NODE_ID = InstanceValidator(str, named="str", function="registry.upgrade", argument="node_id")
_TO = InstanceValidator(int, named="int", function="registry.upgrade", argument="to")


def _takes_the_arguments_of[**P, R](
    declare: Callable[P, R],
) -> Callable[[Callable[..., Any]], Callable[Concatenate[Any, P], R]]:
    """Gives a method ``declare``'s arguments for type checkers, so ``@registry.node`` reads like ``@node``."""

    def typed(method: Callable[..., Any]) -> Callable[Concatenate[Any, P], R]:
        return method

    return typed


class NodeRegistry(Mapping[str, NodeDefinition], Generic[C]):
    """The nodes a host offers, by id, and the types they use.

    A registry is a mapping from id to node, in the order the nodes were added: ``registry["upper"]``,
    ``"upper" in registry``, ``for id, node in registry.items()``. As with any mapping, a loop over it gives the ids,
    ``==`` compares the ids and their nodes and nothing else, an empty one is false, and it can't be hashed.
    ``registry["uper"]`` raises a ``KeyError`` that lists the ids, and ``registry.get("uper")`` gives ``None``.

    Every node that comes in, by ``add``, ``replace``, ``@registry.node`` or a subregistry, gets the registry's
    defaults. The registry's tags come first, then the node's own. A node's own ``category`` and ``extra`` keys win.

    A registry can name the class of the run's context, the one object a host passes to each run:
    ``NodeRegistry(context_type=HostContext)``. That registry is a ``NodeRegistry[HostContext]``. Every graph
    compiled against it is a ``Graph[HostContext]``, and its runs take ``context=HostContext(...)``. A node whose
    ``Context[X]`` the class doesn't satisfy is a problem in that graph. ``NodeRegistry()`` names no class, and is a
    ``NodeRegistry[None]``.

    A registry can also name the type of what its nodes emit as they run: ``NodeRegistry(event_type=PageRead)``.
    A node calls ``emit(PageRead(page=2, of=10))``, and a stream of a graph compiled here gives it as a
    ``NodeEmitted``.
    """

    @overload
    def __init__(
        self: NodeRegistry[None],
        *,
        category: str = "",
        tags: list[str] | tuple[str, ...] = (),
        extra: Mapping[str, JsonValue] = MappingProxyType({}),
        types: Iterable[type] = (),
        context_type: None = None,
        event_type: object = None,
    ) -> None: ...

    @overload
    def __init__(
        self: NodeRegistry[C],
        *,
        category: str = "",
        tags: list[str] | tuple[str, ...] = (),
        extra: Mapping[str, JsonValue] = MappingProxyType({}),
        types: Iterable[type] = (),
        context_type: type[C],
        event_type: object = None,
    ) -> None: ...

    def __init__(
        self,
        *,
        category: str = "",
        tags: list[str] | tuple[str, ...] = (),
        extra: Mapping[str, JsonValue] = MappingProxyType({}),
        types: Iterable[type] = (),
        context_type: type[C] | None = None,
        event_type: object = None,
    ) -> None:
        """Makes an empty registry.

        Args:
            category: The category a node gets if it has none of its own.
            tags: Tags every node gets, before its own.
            extra: ``extra`` keys every node gets, unless it sets the same key itself.
            types: Host types to offer, whether or not a node uses them.
            context_type: The class of the object the host passes as ``context=`` to every run of a graph compiled
                here. Each node's ``Context[X]`` is checked against it when a graph is compiled. A generic class is
                given without its arguments, ``Session`` for ``Session[str]``, since no object is checked by them.
            event_type: The type of the values its nodes hand to ``emit``, such as a model or a union of models. A
                stream checks each one against it. With none, a stream drops what a node emits.

        Raises:
            NodeDeclarationError: ``invalid_declaration_argument`` if ``category``, ``tags``, ``extra``,
                ``types`` or ``context_type`` isn't of the type the signature says, as ``@node`` holds its own.
                ``type_not_supported`` if pydantic can't check ``event_type``. ``duplicate_type_id`` if two of ``types`` have one id.
        """
        read = DeclarationValidator("NodeRegistry", REGISTRY_ARGUMENTS)(
            {
                "category": category,
                "tags": tags,
                "extra": extra,
                "types": types,
                "context_type": context_type,
            }
        )
        self._context_type = context_type
        #: Checks what the nodes emit. Built here, so a type conductor can't check fails where the registry is
        #: declared, and every graph compiled here keeps it.
        self._event_validator = EventValidator(event_type) if event_type is not None else None
        self._category = category
        self._tags = tuple(read["tags"])
        self._extra = dict(read["extra"])
        #: The host's titles for the types and for the nodes' categories, each by id (``with_titles``). Only for a
        #: type or category that is here: ``_set_contents`` drops the rest. Never changed in place, so a copy may
        #: share them.
        self._type_titles: dict[str, str] = {}
        self._category_titles: dict[str, str] = {}
        #: The nodes, by id, in the order they were added. Never changed in place, so a copy may share it.
        self._nodes: dict[str, NodeDefinition] = {}
        #: The classes the nodes use, by id, in the order the nodes declare them. Never changed in place either.
        self._node_types: dict[str, type] = {}
        #: The types the host named, whether or not a node uses them, by id, in the order named. Never changed in
        #: place either.
        self._named_types: dict[str, type] = {}
        #: Each subgraph's own graph, by id, compiled against this registry. Cleared whenever the nodes change.
        self._subgraph_graphs: dict[str, Graph[C]] = {}
        # adds no nodes, and checks that no two named types have one id
        self._put({}, tuple(read["types"]))

    def __repr__(self) -> str:
        """Shows how many nodes there are, then each node's own repr, one per line."""
        if not self._nodes:
            return "<NodeRegistry of 0 nodes>"
        lines = "".join(f"    {definition!r}\n" for definition in self._nodes.values())
        return f"<NodeRegistry of {plural(len(self._nodes), 'node')}:\n{lines}>"

    def __getitem__(self, node_id: str) -> NodeDefinition:
        """Returns the node with the id ``node_id``.

        Raises:
            KeyError: There is no such node. The message lists the ids there are.
        """
        if node_id not in self._nodes:
            raise self._not_here(node_id)
        return self._nodes[node_id]

    def __len__(self) -> int:
        return len(self._nodes)

    def __iter__(self) -> Iterator[str]:
        """Loops over the ids, in the order their nodes were added."""
        return iter(self._nodes)

    # -- the nodes ---------------------------------------------------------------

    @_takes_the_arguments_of(node)
    def node(self, *args: Any, **kwargs: Any) -> Any:
        """Makes a node, as ``@node`` does with the same arguments, and adds it here.

        An id that is already here raises, whatever ``replaces=`` names. Use ``replace`` to swap a node. Only the
        newest version goes here. Its older versions are plain ``@node`` definitions that are never added.

        The decorated name is bound to the node as this registry has it, with the registry's defaults applied.
        """
        declare = node(*args, **kwargs)

        def add(function: Callable[..., Any]) -> NodeDefinition:
            return self._add_one(declare(function))

        return add

    @_takes_the_arguments_of(subgraph)
    def subgraph(self, *args: Any, **kwargs: Any) -> Any:
        """Turns a graph record into a node, as ``subgraph`` does with the same arguments, and adds it here.

        ::

            enrich = registry.subgraph("enrich", record, description="Adds the company's details.")

        An id that is already here raises, as with ``registry.node``. What it returns is the node as this registry
        has it, with the registry's defaults applied.
        """
        return self._add_one(subgraph(*args, **kwargs))

    def _add_one(self, definition: NodeDefinition) -> NodeDefinition:
        """Adds ``definition``, and returns it as this registry has it, with the registry's defaults applied."""
        self.add(definition)
        return self._nodes[definition.id]

    def add(self, *definitions: NodeDefinition) -> None:
        """Adds nodes, each under its id.

        Raises:
            NodeDeclarationError: ``duplicate_node_id`` if an id is already here. It names where both were declared.
                ``invalid_declaration_argument`` if one isn't a node, such as a function with no ``@node``.
        """
        DeclarationValidator("registry.add", REGISTRY_ARGUMENTS)({"definitions": definitions})
        self._put(self._added(definitions))

    def replace(self, definition: NodeDefinition) -> None:
        """Puts ``definition`` in place of the node with the same id.

        Raises:
            KeyError: There is no node with that id.
            NodeDeclarationError: ``invalid_declaration_argument`` if ``definition`` isn't a node.
        """
        DeclarationValidator("registry.replace", REGISTRY_ARGUMENTS)({"definition": definition})
        if definition.id not in self._nodes:
            raise self._not_here(definition.id)
        nodes = {
            **self._nodes,
            definition.id: with_defaults(
                definition, tags=self._tags, category=self._category, extra=self._extra
            ),
        }
        self._set_contents(nodes)

    def remove(self, node_id: str) -> None:
        """Takes out the node with the id ``node_id``.

        Raises:
            KeyError: There is no such node.
        """
        if node_id not in self._nodes:
            raise self._not_here(node_id)
        nodes = {
            held_id: definition for held_id, definition in self._nodes.items() if held_id != node_id
        }
        self._set_contents(nodes)

    def add_subregistry(self, subregistry: NodeRegistry[C] | NodeRegistry[None]) -> None:
        """Adds every node of ``subregistry``, as ``add`` does, and the types it names.

        Its nodes come with its own defaults applied, and then this registry's are applied on top. They are copied
        in, so a later change to ``subregistry`` doesn't reach this one.

        ``subregistry`` must name the same ``context_type`` as this registry, or none, as a registry of pre-built
        nodes does. Its nodes are checked against this registry's class when a graph is compiled. The same goes for
        ``event_type``.

        The titles ``with_titles`` gave it come along: its nodes keep theirs, and those of its types and categories
        are added. Where both registries title one type or category, this registry's title wins, as its defaults do.
        A registry made from this one by ``with_titles`` puts its titles on top.

        Raises:
            NodeDeclarationError: ``subregistry`` names another context class, or names one while this registry
                names none. Name it here too. ``event_type_differs`` if it names an ``event_type`` this registry
                doesn't name. ``invalid_declaration_argument`` if it isn't a ``NodeRegistry``.
        """
        DeclarationValidator("registry.add_subregistry", REGISTRY_ARGUMENTS)(
            {"subregistry": subregistry}
        )
        if subregistry._context_type not in (None, self._context_type):
            if self._context_type is None:
                raise NodeDeclarationError(
                    declaration_problems.context_type_on_subregistry_only(
                        subregistry_type=subregistry._context_type.__name__
                    )
                )
            raise NodeDeclarationError(
                declaration_problems.context_type_differs(
                    subregistry_type=subregistry._context_type.__name__,
                    registry_type=self._context_type.__name__,
                )
            )
        if subregistry.event_type not in (None, self.event_type):
            raise NodeDeclarationError(declaration_problems.event_type_differs())
        # by equality, not identity: each ``list[int]`` or ``int | str`` written is a new object, and an equal one
        # named here already is the same type
        held = self._named_types.values()
        named = tuple(dtype for dtype in subregistry._named_types.values() if dtype not in held)
        self._put(self._added(subregistry.values()), named)
        self._type_titles = {**subregistry._type_titles, **self._type_titles}
        self._category_titles = {**subregistry._category_titles, **self._category_titles}

    def with_titles(
        self,
        *,
        nodes: Mapping[str, NodeTitles] = MappingProxyType({}),
        types: Mapping[str, str] = MappingProxyType({}),
        categories: Mapping[str, str] = MappingProxyType({}),
    ) -> NodeRegistry[C]:
        """Returns a new registry with the host's own titles for what is in it, as in another language.

        A host titles nodes by id, rather than declaring each node again: its title and description, and its inputs,
        outputs and choices::

            danish = registry.with_titles(nodes={
                "text-uppercase": {
                    "title": "Store bogstaver",
                    "description": "Skriver teksten med store bogstaver.",
                    "inputs": {"text": {"title": "Tekst"}},
                    "outputs": {"result": {"title": "Med store bogstaver"}},
                },
            })

        A port one of the node's hooks gives is titled by name too. A title the hook gives it itself wins, since it may
        be the graph author's. Such a port exists only once a graph is compiled, so a misspelt name isn't refused
        among the inputs of a node whose hook adds inputs, or among the outputs of one whose hook gives them.

        A type and a category are titled by id too, as ``types={"str": "Tekst"}`` and
        ``categories={"logic": "Logik"}``. ``describe().types`` and ``describe().categories`` show those titles. A type
        left out keeps its own title, and a category left out shows its id.

        This registry is left as it is, so one registry can serve several languages, and a module's registry is never
        retitled for the whole process. The new one has the same defaults, named types, ``context_type`` and
        ``event_type``, as ``filter`` gives.

        Everywhere a host reads a node of the new registry shows its titles: ``describe()``, and every graph compiled
        against it, in ``graph.describe()``, ``graph.inputs``, ``graph.outputs``, a subgraph node's ports and the
        questions a waiting call asks. What ``nodes`` leaves out keeps the node's own words. A title is only what a
        person reads, so it changes no fingerprint, no run's results and no saved run.

        It titles what is here when it is called, each version of the nodes. A node added to the new registry later
        has its own titles, and so has a type it brings, so add the nodes first. A title lasts as long as what it
        titles is here: a node's goes with the node, and a type's or a category's when no node here has it any more,
        by ``filter``, ``remove`` or ``replace``. A type the host named (``NodeRegistry(types=...)``) stays. Titles
        given again go on top of earlier ones, so a registry that takes a subregistry's titled nodes, or titles a
        titled registry, wins.

        Args:
            nodes: A ``NodeTitles`` for each node, by its id. Under it go the node's title and description, and its
                ports by name under ``inputs`` and ``outputs``, each with a title, a description and its choices by
                id (``PortTitles``), each of those with a title and a description too (``ChoiceTitles``).
            types: A title for each type, by the type's id: conductor's own, such as ``"str"``, or one of a
                host's class.
            categories: A title for each category, by the category's id.

        Raises:
            NodeDeclarationError: ``invalid_declaration_argument`` if ``nodes`` isn't of the shape ``NodeTitles``
                says, ``types`` or ``categories`` isn't a mapping of text to text, or a title is blank
                (``blank_text``). A key that names no node here, no port the node declares or a hook of it may give, no
                one choice of a port it declares, no type in ``types`` of this registry or no category of a node here
                is ``not_in_registry`` in its ``ctx.errors``. A port of a subgraph is its graph's, so it is titled in the subgraph's graph
                record or by the nodes behind it.
        """
        given = TitlesValidator(self._nodes, self.types, self._categories())(
            {"nodes": nodes, "types": types, "categories": categories}
        )
        titled = copy.copy(self)
        titled._set_contents(
            {
                node_id: retitled(definition, given.nodes[node_id])
                if node_id in given.nodes
                else definition
                for node_id, definition in self._nodes.items()
            }
        )
        titled._type_titles = {**self._type_titles, **given.types}
        titled._category_titles = {**self._category_titles, **given.categories}
        return titled

    def filter(self, predicate: Callable[[NodeDefinition], bool]) -> NodeRegistry[C]:
        """Returns a new registry with only the nodes ``predicate`` keeps.

        It has the same defaults, named types, ``context_type`` and ``event_type`` as this one, and what is in it
        keeps its titles (``with_titles``).
        """
        kept = copy.copy(self)
        nodes = {
            definition.id: definition
            for definition in self._nodes.values()
            if predicate(definition)
        }
        kept._set_contents(nodes)
        return kept

    def _categories(self) -> list[str]:
        """Returns the category of each node here, each once, in the order the nodes were added."""
        return _distinct_categories(node.category for node in self._nodes.values())

    def _added(self, definitions: Iterable[NodeDefinition]) -> dict[str, NodeDefinition]:
        """Returns ``definitions`` by id, with the registry's defaults applied, ready for ``_put``.

        Raises:
            NodeDeclarationError: ``duplicate_node_id`` if an id is already here, or comes twice in ``definitions``.
        """
        added: dict[str, NodeDefinition] = {}
        for definition in definitions:
            held = self._nodes.get(definition.id)
            if held is None:
                held = added.get(definition.id)
            if held is not None:
                raise NodeDeclarationError(
                    declaration_problems.duplicate_node_id(
                        id=definition.id,
                        first=_where_declared(held),
                        second=_where_declared(definition),
                    ),
                    definition.id,
                    version=definition.version,
                )
            added[definition.id] = with_defaults(
                definition, tags=self._tags, category=self._category, extra=self._extra
            )
        return added

    def _put(self, added: dict[str, NodeDefinition], named: tuple[type, ...] = ()) -> None:
        """Adds ``added``, from ``_added``, and names the types ``named`` too.

        The types are checked before anything changes, so a refused add leaves the registry as it was. Only the types
        of the nodes added are worked out, not those of the nodes here already. Adding never takes away a type or a
        category, so their titles all stay.
        """
        used = _types_used(added.values(), self._node_types, self._named_types)
        node_types = {**self._node_types, **used}
        named_types = _named(named, node_types, self._named_types)
        self._nodes = {**self._nodes, **added}
        self._node_types, self._named_types = node_types, named_types
        self._subgraph_graphs = {}

    def _set_contents(self, nodes: dict[str, NodeDefinition]) -> None:
        """Replaces the registry's nodes with ``nodes``, and works out their types again.

        The title of a type or a category is dropped once it is no longer here, so a title never outlives what it
        titles, as a node's titles go with the node.
        """
        self._node_types = _types_used(nodes.values(), {}, self._named_types)
        self._nodes = nodes
        self._subgraph_graphs = {}
        self._type_titles = _titles_of(self.types, self._type_titles)
        # only a registry with category titles has any to drop, so filtering or retitling one without stays as cheap
        if self._category_titles:
            self._category_titles = _titles_of(set(self._categories()), self._category_titles)

    def _not_here(self, node_id: str) -> KeyError:
        return KeyError(
            f"{node_id!r} is not registered here; the ids are {comma_separated(self._nodes)}"
        )

    # -- the types ---------------------------------------------------------------

    @property
    def context_type(self) -> type[C] | None:
        """The class of the run's context every graph compiled here takes, or ``None`` if it names none."""
        return self._context_type

    @property
    def event_type(self) -> object:
        """The type of what the nodes emit, which a stream checks each value against, or ``None`` if it names none."""
        return None if self._event_validator is None else self._event_validator.event_type

    @property
    def types(self) -> Mapping[str, type]:
        """Every type by its id, first the ones the nodes use, then the ones the host named. Read-only.

        It is the types there are when it is read: a node added later doesn't show in it.
        """
        return MappingProxyType({**self._node_types, **self._named_types})

    def describe(self) -> RegistryDescription:
        """Describes the registry for an editor's palette: every node, every category and every type.

        A subgraph whose graph doesn't compile on this registry's nodes has no ports to offer, and is left out.
        ``check_registry`` reports its problems (``subgraph_broken``), and a graph that uses it has
        ``subgraph_has_problems``.

        Each type lists the types that take a value of it, its own type included. That list is worked out from
        subclassing and each type's ``accepts``, so nobody keeps a table of it by hand. A type's title is the one
        ``with_titles`` gives it, or else its own.

        The category of each node it lists is listed with its title: the one ``with_titles`` gives it, or else its
        id. So a subgraph left out adds no category, and an editor never draws an empty group.
        """
        types = self.types.items()
        nodes = {
            node_id: described
            for node_id, definition in self._nodes.items()
            if (described := self._described(definition)) is not None
        }
        return RegistryDescription(
            nodes=nodes,
            categories={
                category: self._category_titles.get(category, category)
                for category in _distinct_categories(
                    described.category for described in nodes.values()
                )
            },
            types={
                type_id_: TypeDescription(
                    id=type_id_,
                    title=self._type_titles.get(type_id_, Type(held).title),
                    accepted_as=[
                        landing
                        for landing, target in types
                        if Type(target).fits(Type(held)) is not None
                    ],
                )
                for type_id_, held in types
            },
        )

    def _described(self, definition: NodeDefinition) -> NodeDescription | None:
        """Describes one node for the palette, or returns ``None`` for a subgraph whose graph has problems.

        A subgraph offers its own graph's inputs and outputs, and asks when a node inside it asks. Those depend on
        this registry's nodes, so its graph is compiled here once, and kept until the nodes change. When that graph
        has problems, one warning on the ``conductor`` logger names the subgraph, the types of its problems and the
        line that lists them, so a host that never runs ``check_registry`` still hears why the subgraph is missing.
        """
        match definition:
            case FunctionDefinition():
                return definition.describe()
            case SubgraphDefinition():
                pass
        if definition.id not in self._subgraph_graphs:
            compiled = Graph.compile(definition.graph, self)
            if compiled.problems:
                LOGGER.warning(
                    "the subgraph %r is left out of describe(): its graph has the problems %s. "
                    "To read them: Graph.compile(%s, registry).problems",
                    definition.id,
                    comma_separated(sorted({problem.type for problem in compiled.problems})),
                    graph_as_code(definition),
                )
            self._subgraph_graphs[definition.id] = compiled
        graph = self._subgraph_graphs[definition.id]
        if graph.problems:
            return None
        return description_of(
            definition,
            inputs=dict(graph.inputs),
            outputs=dict(graph.outputs),
            asks=graph.asks,
            takes_added_inputs=False,
            computes_outputs=False,
        )

    # -- graphs ------------------------------------------------------------------

    @overload
    def upgrade(self, record: GivenRecord) -> GraphRecord: ...

    @overload
    def upgrade(
        self, record: GivenRecord, node_id: str, *, to: int | None = None
    ) -> GraphRecord: ...

    def upgrade(
        self, record: GivenRecord, node_id: str | None = None, *, to: int | None = None
    ) -> GraphRecord:
        """Returns ``record`` with every node moved to its newest version, or with the one node ``node_id`` moved.

        ::

            newest = registry.upgrade(record)
            step = registry.upgrade(record, "greet", to=2)

        A node moves from the version it was saved at to the newest, or the one node to ``to``. Each newer version's
        ``Upgrade`` runs in turn. A step works like this:

        - Each renamed input takes along what it got: its constant, its graph input or the edges into it.
        - The ``rewrite``, if there is one, gets the node's constants as one dict. Every key it returns becomes a
          constant. A graph input's default belongs to the whole graph, so no step changes it, and an input that
          takes a graph input or edges isn't in the dict: for a node whose inputs all take graph inputs, the rewrite
          gets ``{}``. A key it returns for such an input gives the input two kinds of entry, and the record is
          refused (``invalid_record_from_upgrade``, whose ``ctx`` names the step).
        - An input the newer version neither has nor renames, or one in ``dropped_inputs``, is dropped, with
          whatever it got. The rewrite still sees its constant first. If the rewrite returns its key, it stays in
          the record as a constant. When a dropped input took a graph input that no other input takes, that graph
          input is dropped from the record's ``inputs`` too, so it leaves what a caller gives the graph.
        - Every edge and graph output from a renamed output, or from a field of it, moves to the new name.
        - Every edge and graph output from an output in ``dropped_outputs``, or from a field of it, is removed. An
          input downstream left with no edge loses its entry: compiling the record reports ``input_has_no_value``
          if it has no default, and it runs on its default if it has one. Drops apply before renames, by old
          names, so a rename may land on a dropped name.

        With no node id, each node is moved after those it reads, so the order of the record's keys never matters.

        A node already at that version stays as it is. A subgraph is a node like any other: it moves to the newest
        version of the subgraph, and the nodes inside belong to that version. The record returned is a new one, and it
        isn't compiled. Compile it to show the author what the newer version makes of it. Compiling never upgrades on its own.

        Args:
            record: The graph record to upgrade.
            node_id: The id of the one node in the record to move, or ``None`` for every node.
            to: The version to move that node to, or ``None`` for the newest.

        Raises:
            TypeError: ``to`` is given with no ``node_id``, since a version is that of one node.
            InvalidCallError: The problems of every node that can't be moved, and then none is. ``node_id`` or ``to`` is of another
                type (``invalid_argument``), the record has no node
                ``node_id``, this registry doesn't have a node or the version it is saved at, or a node can't
                move to ``to``. Also ``cannot_move_to_version_rewrite_failed`` or ``cannot_move_to_version_raised`` if a rewrite raises,
                ``cannot_move_to_version_rewrite_returned_invalid`` if it returns no dict of input names,
                ``invalid_value`` if it returns a value that can't be written as JSON, and
                ``invalid_record_from_upgrade`` if it gives a value to an input that edges lead into.
        """
        if to is not None and node_id is None:
            raise TypeError("registry.upgrade takes to= only with the id of the node to move")
        if node_id is not None:
            _NODE_ID(node_id)
        if to is not None:
            _TO(to)
        return upgraded(self._nodes, record, node_id, to=to)


def _distinct_categories(categories: Iterable[str]) -> list[str]:
    """Returns ``categories`` each once, in the order given, without ``""``, which is no category."""
    return list(dict.fromkeys(category for category in categories if category))


def _titles_of(present: Container[str], titles: Mapping[str, str]) -> dict[str, str]:
    """Returns the ``titles`` of the ids that are ``present``."""
    return {titled_id: title for titled_id, title in titles.items() if titled_id in present}


def _types_used(
    definitions: Iterable[NodeDefinition], held: Mapping[str, type], named: Mapping[str, type]
) -> dict[str, type]:
    """Returns the classes ``definitions`` use that ``held`` doesn't have yet, by id, in the order they are declared.

    ``held`` is the classes of the nodes a registry has already, and ``named`` the types it names, by id. Each new
    class is looked up in ``named`` by its id, so the named types aren't walked.

    Raises:
        NodeDeclarationError: ``duplicate_type_id`` if two classes have the same id: two the nodes use, or one of
            those and a named one. A registry lists its named types after its nodes' (``types``), so a clash between
            two of the nodes' classes is reported first, and then the clash of the type named first.
    """
    used = _by_id(_types_declared_by(definitions), held)
    clashing = [
        type_id for type_id, given in used.items() if named.get(type_id, given) is not given
    ]
    if clashing:
        type_id = min(clashing, key=list(named).index)
        raise _type_clash(type_id, first=used[type_id], second=named[type_id])
    return used


def _named(
    types: tuple[type, ...], node_types: dict[str, type], named: dict[str, type]
) -> dict[str, type]:
    """Returns ``named`` with ``types`` named too, by id, each new one after them.

    Raises:
        NodeDeclarationError: ``duplicate_type_id`` if one of ``types`` has the id of another class, one the nodes
            use, one already named or one before it in ``types``.
    """
    _by_id(types, ChainMap(node_types, named))
    return {**named, **{Type(given).id: given for given in types}}


def _by_id(types: Iterable[type], held: Mapping[str, type]) -> dict[str, type]:
    """Returns ``types`` by id, without the ones ``held`` has.

    Raises:
        NodeDeclarationError: ``duplicate_type_id`` if two classes have the same id, in ``types`` or one in
            ``held``. The class named first is the one that comes first, ``held`` before ``types``.
    """
    by_id: dict[str, type] = {}
    for given in types:
        type_id = Type(given).id
        existing = held[type_id] if type_id in held else by_id.setdefault(type_id, given)
        if existing is not given:
            raise _type_clash(type_id, first=existing, second=given)
    return by_id


def _where_declared(definition: NodeDefinition) -> str:
    """Says where a version of a node was written, for a message about it.

    ``def shout`` in the module ``readme`` gives ``readme.shout``. A subgraph has no module, so it gives something
    like ``the subgraph titled 'Loud lines' (versions 2, 1)``.
    """
    match definition:
        case FunctionDefinition():
            return qualified_name(definition.function)
        case SubgraphDefinition():
            versions = ", ".join(map(str, definition.versions))
            return f"the subgraph titled {definition.title!r} (versions {versions})"


def _type_clash(type_id: str, *, first: type, second: type) -> NodeDeclarationError:
    """Returns the ``duplicate_type_id`` error for two classes declared with the id ``type_id``."""
    return NodeDeclarationError(
        declaration_problems.duplicate_type_id(
            id=type_id, first=qualified_name(first), second=qualified_name(second)
        )
    )


def _types_declared_by(definitions: Iterable[NodeDefinition]) -> list[type]:
    """Returns every class the nodes use on their inputs and outputs, each once.

    Every version of each node counts. The classes come node by node, in the order they are declared.
    """
    found: list[type] = []
    for definition in definitions:
        for step in definition.versions.values():
            match step:
                case FunctionDefinition():
                    ports = (*input_ports(step).values(), *output_ports(step).values())
                case SubgraphDefinition():  # a subgraph declares no classes of its own
                    continue
            found.extend(cls for port in ports for cls in port.whole.classes)
    return list(dict.fromkeys(found))
