"""``GraphToolset``, two tools by which an agent runs any graph the host finds for it."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

from conductor import Graph, InvalidCallError, Run
from pydantic import JsonValue, ValidationError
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

    If a graph can change before a person says yes, put the version in the id, such as ``"12@9"``, or give the
    version the person was shown in the ``metadata`` of the results, which ``find`` reads as ``ctx.tool_call_metadata``.
    Return ``None`` once the graph has moved on. Then what runs is what the person said yes to.

    The model learns the ids from you, in the agent's instructions or from a tool of yours that lists them.

    A wrong input goes back to the model to mend, with the JSON schema of them all, since some models guess the inputs
    before they read them. That is checked first, so with Pydantic AI's ``approval_required`` around the toolset, a
    person is never asked about a wrong input.

    One that is only missing goes back to the model when the graph is to run. So your function for
    ``approval_required`` sees the call first, and can have a person fill the input in. A wrapper that raises
    ``CallDeferred`` has to make the ``Run`` itself first, since the graph never runs here.

    In the rest a call is as one of a ``NodeToolset``: the agent's ``deps`` is the run's context, a graph that asks a
    person defers the call with the run that waits, a failed run raises ``ToolFailed`` with the ``RunError`` as its
    ``__cause__``, and a ``CustomEvent`` a node emits goes into the agent's event stream. Any graph may ask,
    so both tools have ``native_in_code_mode`` in their ``metadata``, which keeps them out of code the model writes.

    A graph with problems can't run. One that ``find`` returns is a ``UserError``, which ends the agent's run. So is a
    pydantic ``ValidationError`` in ``find``, such as for a stored graph that can't be read: the model can't mend it.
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
            try:
                graph = await find(ctx, id)
            except ValidationError as wrong:
                # Pydantic AI would send it to the model, with the host's own value in it
                raise UserError(f"find failed on the graph {id!r}.") from wrong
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
            graph = await found(ctx, id)
            try:
                run = Run(graph, inputs)
            except InvalidCallError as refused:
                raise ModelRetry(_what_to_mend(refused, graph)) from refused
            return await run_for_model(run, ctx)

        async def check(ctx: RunContext[Any], id: str, inputs: dict[str, Any]) -> None:
            graph = await found(ctx, id)
            try:
                Run(graph, inputs)
            except InvalidCallError as refused:
                # A missing input is left to run_graph, since approval_required is asked in between
                if any(problem.type != "missing_input" for problem in refused.problems):
                    raise ModelRetry(_what_to_mend(refused, graph)) from refused

        native = {NATIVE_IN_CODE_MODE: True}
        self.add_function(get_graph_inputs, metadata=native)
        self.add_function(run_graph, args_validator=check, metadata=native)


def _what_to_mend(refused: InvalidCallError, graph: Graph[Any]) -> str:
    """Returns what the model is told of wrong inputs: each problem, and the JSON schema of the graph's inputs."""
    problems = [
        problem.model_dump(mode="json", include={"type", "loc", "msg"})
        for problem in refused.problems
    ]
    return json.dumps(
        {"problems": problems, "inputs_schema": graph.schemas.inputs_schema()}, ensure_ascii=False
    )
