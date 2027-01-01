"""``NodeToolset``, a registry's nodes as a Pydantic AI toolset.

Each tool is a graph of one node, so a function and a subgraph become tools the same way. The graph checks the model's
arguments, runs the node under its ``Policy``, and can wait for a person.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from contextlib import aclosing
from typing import Any, overload

from conductor import (
    Choice,
    Graph,
    InvalidCallError,
    NodeDescription,
    NodeRegistry,
    PortDescription,
    Run,
    make_graph,
)
from conductor.events import NodeEmitted, RunEnd
from pydantic import JsonValue
from pydantic_ai import (
    CallDeferred,
    CustomEvent,
    FunctionToolset,
    RunContext,
    Tool,
    ToolFailed,
    UserError,
)

from conductor_pydantic_ai.names import tool_name
from conductor_pydantic_ai.result import tool_result

#: The metadata key by which pydantic-ai-harness keeps a tool out of the code a model writes. A question there would be
#: an error to that code, and the saved run would be lost.
_NATIVE_IN_CODE_MODE = "native_in_code_mode"


class NodeToolset[D](FunctionToolset[D]):
    """Nodes of a registry as the tools of an agent: one tool for each function or subgraph you name.

    ::

        agent = Agent(model, deps_type=Services, toolsets=[NodeToolset(registry, ["price", "refund"])])

    A model can call each node you name, by itself and with any arguments the node takes. A subgraph runs the other
    nodes it is made of, and they are no tools. So where ``refund`` has a person approve before it pays, name
    ``refund`` and not the node that pays. A registry gives its ids, so ``NodeToolset(registry, registry)`` offers
    every node.

    The agent's ``deps`` is the run's context. So an agent with ``deps_type=Services`` takes the nodes of a
    ``NodeRegistry(context_type=Services)``, or those of a registry that names no context.

    A call's arguments are checked before anything else happens, and a wrong one goes back to the model to mend. What
    the model is told of the call is what ``tool_result`` says. A node that raises ``Ask`` defers the call, with
    ``kind="question"``. Its metadata has the run that waits: ``graph``, the record of the tool's graph, and ``run``,
    the saved run.

    A value a node gives ``emit`` goes into the agent's event stream when it is a Pydantic AI ``CustomEvent``.

    A tool has the node's id for a name, with a ``_`` for each character a model provider doesn't take, and its inputs
    are named the same way. ``metadata`` has the node's own ``id``, ``version``, ``category``, ``tags``, ``extra`` and
    ``asks``, to choose tools by with the toolset's ``filtered``. It also has ``native_in_code_mode``, which is ``asks``
    under the name the ``CodeMode`` of pydantic-ai-harness reads.
    """

    @overload
    def __init__(
        self: NodeToolset[object],
        registry: NodeRegistry[None],
        nodes: Iterable[str],
        *,
        id: str | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self, registry: NodeRegistry[D], nodes: Iterable[str], *, id: str | None = None
    ) -> None: ...

    def __init__(
        self, registry: NodeRegistry[Any], nodes: Iterable[str], *, id: str | None = None
    ) -> None:
        """Makes a tool of each node named, as the registry is now.

        Args:
            registry: Where the nodes are, with those a subgraph is made of.
            nodes: The ids of the nodes to offer.
            id: The toolset's id, as any Pydantic AI toolset takes one.

        Raises:
            UserError: A node can't run on what a model gives it, such as one with a ``constant_only`` input and no
                default: a subgraph that sets the input can be a tool. Or two of the nodes, or two inputs of one,
                would have one name as a model sees them.
            KeyError: The registry has no node of an id.
        """
        takes_context = registry.context_type is not None
        described = registry.describe().nodes
        tools = {}
        faults = []
        for node_id in nodes:
            definition = registry[node_id]
            alone = Graph.compile(make_graph(definition), registry)
            if alone.problems:
                faults.append(f"{node_id!r} can't be a tool: {alone.problems[0].msg}")
                continue
            # The graph's own description has the inputs a hook adds too, and the registry's doesn't.
            ports = alone.describe().nodes[node_id].inputs
            inputs = [name for name, given in ports.items() if not given.port.constant_only]
            if alike := _alike(inputs):
                faults += [
                    f"{node_id!r} has the inputs {names}, both named {known!r} to a model: rename one"
                    for known, names in alike.items()
                ]
                continue
            names = {tool_name(name): name for name in inputs}
            offered = {known: f"{node_id}.{name}" for known, name in names.items()}
            graph = Graph.compile(make_graph(definition, inputs=offered), registry)
            tools[node_id] = _tool(described[node_id], graph, names, takes_context=takes_context)
        faults += [
            f"{names} are both named {known!r} to a model: offer one of them, or rename one"
            for known, names in _alike(tools).items()
        ]
        if faults:
            raise UserError("\n".join(faults))
        super().__init__(list(tools.values()), id=id)


def _alike(names: Iterable[str]) -> dict[str, str]:
    """Returns the names a model would know by one name, as ``'a' and 'b'``, by that name."""
    known_as = defaultdict(list)
    for name in names:
        known_as[tool_name(name)].append(name)
    return {
        known: " and ".join(map(repr, several))
        for known, several in known_as.items()
        if len(several) > 1
    }


def _tool(
    node: NodeDescription, graph: Graph[Any], names: Mapping[str, str], *, takes_context: bool
) -> Tool[Any]:
    """Makes the tool of one node.

    Args:
        node: The node, as a palette shows it.
        graph: The graph of that node alone.
        names: The node's own name for each input of the graph.
        takes_context: Whether the registry names a context, so that the agent's ``deps`` is given to a run.
    """

    def check(ctx: RunContext[Any], /, **arguments: Any) -> None:
        # Its InvalidCallError is a pydantic ValidationError, which Pydantic AI sends back to the model to mend.
        graph.with_inputs(arguments)

    async def call(ctx: RunContext[Any], /, **arguments: Any) -> JsonValue:
        run = await _run(graph, arguments, ctx, context=ctx.deps if takes_context else None)
        if run.status == "waiting":
            held = {"graph": graph.record.model_dump(mode="json"), "run": run.to_json()}
            raise CallDeferred(held, kind="question")
        result = tool_result(run)
        if isinstance(result, ToolFailed):
            raise result
        return result

    return Tool.from_schema(
        call,
        name=tool_name(node.id),
        description=_lines(node.title, node.description),
        json_schema=_schema_of(graph, names),
        takes_ctx=True,
        args_validator=check,
        metadata={
            **node.model_dump(
                mode="json", include={"id", "version", "category", "tags", "extra", "asks"}
            ),
            _NATIVE_IN_CODE_MODE: node.asks,
        },
    )


async def _run(
    graph: Graph[Any], arguments: Mapping[str, Any], ctx: RunContext[Any], *, context: Any
) -> Run[Any]:
    """Runs the graph, and puts what its nodes emit for the agent in the agent's event stream.

    Raises:
        UserError: The agent's ``deps`` isn't the context the registry names. The host gave it, so the model can't
            mend it, and is not asked to.
    """
    try:
        async with aclosing(graph.stream(arguments, context=context)) as events:
            async for event in events:
                match event:
                    case NodeEmitted(event=CustomEvent() as emitted):
                        await ctx.emit(emitted)
                    case RunEnd():
                        return event.run
    except InvalidCallError as refused:
        raise UserError(f"The agent's deps can't be the run's context. {refused}") from refused
    raise AssertionError("the stream of a run ended without its run_end")


def _schema_of(graph: Graph[Any], names: Mapping[str, str]) -> dict[str, Any]:
    """Returns the JSON schema of the tool's arguments.

    What a person is shown of an input beside its type goes in its description: the input's title, or its own name,
    where that isn't what the model knows it by, and what there is to say of each choice. Pydantic AI leaves a schema's ``title`` out for some providers.
    """
    schema = graph.schemas.inputs_schema()
    for argument, port in graph.inputs.items():
        shown = port.title or names[argument]
        described = _lines(
            shown if shown != argument else None,
            port.description,
            *_choice_lines(port),
        )
        if described is not None:
            schema["properties"][argument]["description"] = described
    return schema


def _choice_lines(port: PortDescription) -> Iterator[str]:
    """Gives a line for each choice there is something to say of, in the port and in the parts of its value.

    The choice of a part has the part's name in front, as ``kind: pg: Postgres`` has for the field ``kind`` of a model.
    """
    yield from filter(None, map(_choice_line, port.choices or ()))
    for part in (*(port.fields or ()), *(port.one_of or ())):
        yield from (f"{part.name}: {line}" for line in _choice_lines(part))


def _choice_line(choice: Choice) -> str | None:
    """Returns what there is to say of a choice beside its id, as ``pg: Postgres - One server, SQL``, or ``None``."""
    known = str(choice.id)
    title = choice.title if choice.title != known else None
    said = " - ".join(text for text in (title, choice.description) if text is not None)
    return f"{known}: {said}" if said else None


def _lines(*texts: str | None) -> str | None:
    """Joins the texts there are, one to a line, or returns ``None`` when there are none."""
    return "\n".join(text for text in texts if text is not None) or None
