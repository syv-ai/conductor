"""The request bodies the runs routes read, and the JSON schema they declare for them.

A body that carries a graph is read as text, once, by conductor's ``read_json``. So a key written twice, such as two
nodes with one id, is refused rather than quietly dropped, and the graph inside is checked by ``Graph.compile``, the
one place a graph record is checked. FastAPI never parses these bodies, so their schema is only declared, through a
route's ``openapi_extra``, with ``declared``.
"""

from __future__ import annotations

from typing import Annotated, Any

from conductor import GraphRecord, read_json
from fastapi.exceptions import RequestValidationError
from pydantic import (
    MISSING,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    ValidationError,
    WithJsonSchema,
)


def declared(model: type[BaseModel]) -> dict[str, Any]:
    """A model's JSON schema that stands on its own, for a route's ``openapi_extra``.

    FastAPI adds to the document's ``components`` only the models a route's parameters or answer name, so the
    ``$ref`` entries of a schema given through ``openapi_extra`` would point at nothing. Here every ``$defs`` entry is
    written in where it is referred to. ``JsonValue`` refers to itself, so it is written as ``{}``: any JSON value.

    Args:
        model: The model.

    Returns:
        Its schema, with no ``$ref`` left in it.
    """
    schema = model.model_json_schema()
    definitions: dict[str, Any] = {}

    def lifted(value: Any) -> Any:
        if isinstance(value, dict):
            definitions.update(value.get("$defs", {}))
            return {key: lifted(item) for key, item in value.items() if key != "$defs"}
        if isinstance(value, list):
            return [lifted(item) for item in value]
        return value

    def written_in(value: Any) -> Any:
        if isinstance(value, dict):
            if "$ref" in value:
                name = value["$ref"].removeprefix("#/$defs/")
                return {} if name == "JsonValue" else written_in(definitions[name])
            return {key: written_in(item) for key, item in value.items()}
        if isinstance(value, list):
            return [written_in(item) for item in value]
        return value

    schema = lifted(schema)
    definitions = {name: lifted(entry) for name, entry in definitions.items()}
    return written_in(schema)


class StartRun(BaseModel):
    """The body of ``POST /runs`` and ``POST /estimate``: a graph, the values it starts on, and maybe a run to reuse."""

    # a key it doesn't know, such as "previus", is refused, never dropped
    model_config = ConfigDict(extra="forbid")

    graph: Annotated[dict[str, Any], WithJsonSchema(declared(GraphRecord))] = Field(
        description="The graph to run, as its record. Graph.compile checks it on the request's nodes."
    )
    inputs: dict[str, Any] = Field(
        default={}, description="Values for the graph's inputs, by name."
    )
    previous: str | None = Field(
        default=None,
        description="The id of a run whose work the new run reuses: a call that gets what it got there isn't made "
        "again.",
    )

    @classmethod
    def read(cls, text: bytes) -> StartRun:
        """Reads the body from its text.

        Args:
            text: The request's body.

        Returns:
            The body, with its graph left as plain data for ``Graph.compile``.

        Raises:
            InvalidCallError: The text isn't JSON, or writes a key twice (``json_invalid``, ``repeated_key``).
            RequestValidationError: The body isn't an object of this shape, such as inputs that aren't an object.
                FastAPI answers it as it answers any body it refuses.
        """
        # read_json's refusal is conductor's InvalidCallError, also a ValidationError, so it is read outside the try
        data = read_json(text)
        try:
            return cls.model_validate(data)
        except ValidationError as refused:
            errors = refused.errors(include_url=False)
            raise RequestValidationError(
                [{**error, "loc": ("body", *error["loc"])} for error in errors]
            ) from None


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
