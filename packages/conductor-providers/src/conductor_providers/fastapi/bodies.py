"""The models of what the runs routes are sent and refuse with: a request's body, and the body of a refusal.

FastAPI checks each body against its model, and lists the models on the OpenAPI page by these names.
"""

from __future__ import annotations

from typing import Any

from conductor import GraphRecord, Problem
from pydantic import MISSING, BaseModel, ConfigDict, Field, StrictInt, StrictStr


class Refusal(BaseModel):
    """The body of a refused request: everything that is wrong with it, in the shape of FastAPI's own 422."""

    detail: list[Problem]


class StartRun(BaseModel):
    """The body of ``POST /runs`` and ``POST /estimate``: a graph, the values it starts on, and maybe a run to reuse."""

    # a key it doesn't know, such as "previus", is refused, never dropped
    model_config = ConfigDict(extra="forbid")

    graph: GraphRecord = Field(
        description="The graph to run, as its record. It is compiled on the request's nodes."
    )
    inputs: dict[str, Any] = Field(
        default={}, description="Values for the graph's inputs, by name."
    )
    previous: str | None = Field(
        default=None,
        description="The id of a run whose work the new run reuses: a call that gets what it got there isn't made "
        "again.",
    )


class Answers(BaseModel):
    """The body of ``POST /runs/{run_id}/answers``: the answers to what waits in the run."""

    model_config = ConfigDict(extra="forbid")

    answers: dict[str, Any] = Field(
        description="An answer for each waiting call, by its `id` in the run's `waiting`."
    )


class Again(BaseModel):
    """The body of ``POST /runs/{run_id}/again``: what the new run changes, and which nodes it calls again."""

    model_config = ConfigDict(extra="forbid")

    inputs: dict[str, Any] = Field(
        default={},
        description="The inputs to change, each by its name; the rest stay as the run had them.",
    )
    forget: list[str] = Field(
        default=[],
        description="The ids of the nodes to call again, though what they get didn't change. A node inside a subgraph is named by "
        "its path, such as round/notes.",
    )


class Decline(BaseModel):
    """The body of ``POST /runs/{run_id}/declines``: the question a person declines to answer, and why."""

    model_config = ConfigDict(extra="forbid")

    waiting_id: str = Field(
        description="The `id` of the waiting call, as the run's `waiting` lists it."
    )
    reason: StrictStr | None = Field(
        default=None,
        description="Why the person declined, which the run's cause keeps in `ctx.reason`; text, or left out.",
    )


class Cancel(BaseModel):
    """The body of ``POST /runs/{run_id}/cancel``, which may be left out: why the run is cancelled."""

    model_config = ConfigDict(extra="forbid")

    reason: StrictStr | None = Field(
        default=None,
        description="Why the run is cancelled, which its cause keeps in `ctx.reason`; text, or left out.",
    )


class Resume(BaseModel):
    """The body of ``POST /runs/{run_id}/resume``, which may be left out."""

    model_config = ConfigDict(extra="forbid")

    max_items: StrictInt | None | MISSING = Field(
        default=MISSING,
        description="A new item limit for a run that stopped at its limit; null for no limit. It holds for the run from "
        "then on. Left out, the run keeps the one it has.",
    )
