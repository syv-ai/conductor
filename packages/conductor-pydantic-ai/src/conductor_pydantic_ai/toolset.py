"""``NodeToolset``, a registry's nodes as a Pydantic AI toolset.

Each tool is a graph of one node, so a function and a subgraph become tools the same way. The graph checks the model's
arguments, runs the node under its ``Policy``, and can wait for a person.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterable, Mapping
from contextlib import aclosing
from typing import Any, overload

from conductor import (
    Graph,
    InvalidCallError,
    NodeDescription,
    NodeRegistry,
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

LOGGER = logging.getLogger("conductor_pydantic_ai")


class NodeToolset[D](FunctionToolset[D]):
    """The nodes of a registry as the tools of an agent: one tool for each function and each subgraph.

    ::

        agent = Agent(model, deps_type=Services, toolsets=[NodeToolset(registry)])

    The agent's ``deps`` is the run's context. So an agent with ``deps_type=Services`` takes the nodes of a
    ``NodeRegistry(context_type=Services)``, or those of a registry that names no context.

    A call's arguments are checked before anything else happens, and a wrong one goes back to the model to mend. What
    the model is told of the call is what ``tool_result`` says. A node that raises ``Ask`` defers the call, with
    ``kind="question"``. Its metadata has the run that waits: ``graph``, the record of the tool's graph, and ``run``,
    the saved run.

    A value a node gives ``emit`` goes into the agent's event stream when it is a Pydantic AI ``CustomEvent``.

    A tool has the node's id for a name, with a ``_`` for each character a model provider doesn't take, and its inputs
    are named the same way. ``metadata`` has the node's own ``id``, ``version``, ``category``, ``tags``, ``extra`` and
    ``asks``, to choose tools by with the toolset's ``filtered``.

    A node that can't run on what a model gives it is no tool, such as one with a ``constant_only`` input and no
    default. A line at level INFO on the ``conductor_pydantic_ai`` logger says which and why. A subgraph that sets the
    input is a tool, and needs that node in the registry, so the node is no error.
    """

    @overload
    def __init__(
        self: NodeToolset[object], registry: NodeRegistry[None], *, id: str | None = None
    ) -> None: ...

    @overload
    def __init__(self, registry: NodeRegistry[D], *, id: str | None = None) -> None: ...

    def __init__(self, registry: NodeRegistry[Any], *, id: str | None = None) -> None:
        """Makes a tool of each node in the registry, as the registry is now.

        Args:
            registry: The nodes.
            id: The toolset's id, as any Pydantic AI toolset takes one.

        Raises:
            UserError: Two nodes, or two inputs of one node, would have one name as a model sees them.
        """
        takes_context = registry.context_type is not None
        tools = {}
        faults = []
        for node_id, node in registry.describe().nodes.items():
            definition = registry[node_id]
            alone = Graph.compile(make_graph(definition), registry)
            if alone.problems:
                LOGGER.info("the node %r is no tool: %s", node_id, alone.problems[0].msg)
                continue
            # The graph's own description has the inputs a hook adds too, and the registry's doesn't.
            described = alone.describe().nodes[node_id].inputs
            inputs = [name for name, given in described.items() if not given.port.constant_only]
            if alike := _alike(f"the inputs of {node_id!r}", inputs):
                faults += alike
                continue
            names = {tool_name(name): name for name in inputs}
            offered = {known: f"{node_id}.{name}" for known, name in names.items()}
            graph = Graph.compile(make_graph(definition, inputs=offered), registry)
            tools[node_id] = _tool(node, graph, names, takes_context=takes_context)
        faults += _alike("the nodes", tools)
        if faults:
            raise UserError(
                "A model knows two things by one name. Rename one of them, or leave a node out with "
                f"registry.filter: {'; '.join(faults)}."
            )
        super().__init__(list(tools.values()), id=id)


def _alike(what: str, names: Iterable[str]) -> list[str]:
    """Returns a line for each name that several of ``names`` would have as a model knows them."""
    known_as = defaultdict(list)
    for name in names:
        known_as[tool_name(name)].append(name)
    return [
        f"{what}: {' and '.join(map(repr, several))} are both {known!r}"
        for known, several in known_as.items()
        if len(several) > 1
    ]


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
        metadata=node.model_dump(
            mode="json", include={"id", "version", "category", "tags", "extra", "asks"}
        ),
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
    where that isn't what the model knows it by, and the title of each choice. Pydantic AI leaves a schema's ``title``
    out for some providers.
    """
    schema = graph.schemas.inputs_schema()
    for argument, port in graph.inputs.items():
        shown = port.title or names[argument]
        choices = [(str(choice.id), choice.title) for choice in port.choices or ()]
        described = _lines(
            shown if shown != argument else None,
            port.description,
            *(f"{id_}: {title}" for id_, title in choices if id_ != title),
        )
        if described is not None:
            schema["properties"][argument]["description"] = described
    return schema


def _lines(*texts: str | None) -> str | None:
    """Joins the texts there are, one to a line, or returns ``None`` when there are none."""
    return "\n".join(text for text in texts if text is not None) or None
