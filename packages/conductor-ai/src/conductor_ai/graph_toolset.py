"""``GraphToolset``, two tools by which an agent runs any graph the host finds for it."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from conductor import Graph, Run
from pydantic import JsonValue
from pydantic_ai import FunctionToolset, ModelRetry, RunContext, UserError

from conductor_ai.call import NATIVE_IN_CODE_MODE, run_for_model


class GraphToolset[D](FunctionToolset[D]):
    """Two tools by which an agent runs any graph you have: it names one by its id.

    ::

        async def find(ctx: RunContext[Services], id: str) -> Graph[Services] | None:
            return ctx.deps.graphs.get(id)  # only those this user may run

        agent = Agent(model, deps_type=Services, toolsets=[GraphToolset(find)])

    - ``get_graph_inputs(id)`` gives the JSON schema of the graph's inputs.
    - ``run_graph(id, inputs)`` runs the graph, and gives the model what ``tool_result`` says of the run.

    ``find`` is yours. It returns the compiled graph, or ``None`` when there is none by that id, or this caller may not
    run it. The model is told the same of both. It is asked anew when the model reads the inputs, when they are checked
    and when the graph runs, so access is checked each time, also after a person has said yes.

    An id names what runs. If your graphs change, put the version in it, such as ``"12@9"``, and return ``None`` once
    the graph has moved on. Then what runs is what the model read the inputs of and a person said yes to.

    The model learns the ids from you, in the agent's instructions or from a tool of yours that lists them.

    The inputs are checked before anything else happens, and a wrong one goes back to the model to mend. So with Pydantic
    AI's ``approval_required`` around the toolset, a person is asked only of a call that can be made.

    In the rest a call is as one of a ``NodeToolset``: the agent's ``deps`` is the run's context, a graph that asks a
    person defers the call with the run that waits, a failed run raises ``ToolFailed`` with the ``RunError`` as its
    ``__cause__``, and a ``CustomEvent`` a node emits goes into the agent's event stream. Any graph may ask, so
    ``run_graph`` has ``native_in_code_mode`` in its ``metadata``.

    A graph with problems can't run. One that ``find`` returns is a ``UserError``, which ends the agent's run.
    """

    def __init__(
        self,
        find: Callable[[RunContext[D], str], Awaitable[Graph[D] | Graph[None] | None]],
        *,
        id: str | None = None,
    ) -> None:
        """Makes the two tools.

        Args:
            find: Returns the graph of an id for this caller, or ``None``.
            id: The toolset's id, as any Pydantic AI toolset takes one.
        """
        super().__init__(id=id)

        async def found(ctx: RunContext[Any], id: str) -> Graph[Any]:
            graph = await find(ctx, id)
            if graph is None:
                raise ModelRetry(f"There is no graph {id!r}.")
            if graph.problems:
                raise UserError(f"The graph {id!r} can't run: {graph.problems[0].msg}")
            return graph

        # The model reads the docstrings of these two. Pydantic AI reads their annotations too, so they can't name D.
        async def get_graph_inputs(ctx: RunContext[Any], id: str) -> dict[str, JsonValue]:
            """Gives the JSON schema of the inputs a graph takes. Read it before you run the graph.

            Args:
                id: The graph's id.
            """
            return (await found(ctx, id)).schemas.inputs_schema()

        async def run_graph(
            ctx: RunContext[Any], id: str, inputs: dict[str, Any]
        ) -> dict[str, JsonValue]:
            """Runs a graph, and gives its outputs.

            Read the JSON schema of its inputs first, since you can't guess their names.

            Args:
                id: The graph's id.
                inputs: The value of each input by its name, as the JSON schema of the graph's inputs says.
            """
            return await run_for_model(await found(ctx, id), inputs, ctx)

        async def check(ctx: RunContext[Any], id: str, inputs: dict[str, Any]) -> None:
            Run(await found(ctx, id), inputs)

        self.add_function(get_graph_inputs)
        self.add_function(run_graph, args_validator=check, metadata={NATIVE_IN_CODE_MODE: True})
