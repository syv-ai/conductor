"""Tests for what a caller sees of conductor from the outside.

They cover how the public objects print, and what a problem and an event look like as records. They check which
errors a caller can catch, and that the quick start in the reference runs as written. And they check that the
library imports with no host installed, and uses none of a host's words.
"""

from __future__ import annotations

import ast
import asyncio
import copy
import functools
import itertools
import json
import math
import pickle
import re
import sys
import tomllib
import typing
from ast import Import, ImportFrom
from collections.abc import Mapping
from importlib import metadata
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Any
from unittest.mock import ANY

import conductor
import polars as pl
import pytest
from conductor import (
    PROBLEMS,
    SKIPPED,
    CallCount,
    ExternalError,
    Graph,
    InvalidCallError,
    NodeDeclarationError,
    NodeError,
    NodeRegistry,
    Problem,
    Run,
    RunError,
    Series,
    Table,
    Waiting,
    make_graph,
    node,
    subgraph,
)
from conductor.events import (
    Event,
    EventOf,
    NodeComplete,
    NodeEmitted,
    NodeFailed,
    NodeProgress,
    NodeRetry,
    NodeStart,
    NodeWaiting,
    RunCheckpoint,
    RunEnd,
    RunStart,
)
from pydantic import BaseModel, TypeAdapter, ValidationError

from tests.test_core.nodes import registry_of
from tests.test_core.sentences import filled

PACKAGES = Path(__file__).resolve().parents[2] / "packages"
LIBRARY = Path(conductor.__file__).parent


@node("raised", title="Raise", description="For a test.")
def raised(text: str) -> str:
    return text.upper()


def _registry() -> NodeRegistry:
    registry = NodeRegistry()

    @registry.node("hello", title="Hello", description="For a test.")
    def hello(name: str) -> str:
        return f"hello {name}"

    @registry.node("scale", title="Scale", description="For a test.")
    def scale(value: float, factor: int = 1) -> float:
        return value * factor

    return registry


# --- how things print -------------------------------------------------------


def test_a_node_prints_what_it_declares():
    @node("greet", description="For a test.", title="Greeting", category="text")
    def greet(name: str) -> str:
        return name

    assert (
        repr(greet)
        == "FunctionDefinition(id='greet', version=1, title='Greeting', category='text')"
    )


def test_a_definition_hands_out_nothing_a_host_cannot_import():
    """A class of conductor's own on a public attribute is one a host would rely on and can't name."""

    def names_added(names: str) -> dict[str, Any]:
        return {name: (str, "") for name in names.split(",")}

    def names_given(names: str) -> dict[str, Any]:
        return dict.fromkeys(names.split(","), str)

    @node("hooked", compute_added_inputs=names_added, compute_outputs=names_given)
    def hooked(names: str, **values: str) -> dict[str, str]:
        return values

    loud = subgraph("loud", make_graph(raised))
    public = set(map(id, vars(conductor).values()))
    for definition in (raised, hooked, loud):
        for name in dir(definition):
            if name.startswith("_") or callable(value := getattr(definition, name)):
                continue
            values = [*value.keys(), *value.values()] if isinstance(value, Mapping) else [value]
            for part in values:
                made_of = type(part)
                own = made_of.__module__.startswith("conductor.")
                assert not own or id(made_of) in public, (definition, name, made_of)


def test_a_node_prints_its_tags_only_when_it_has_them():
    @node("old", description="For a test.", title="Old", tags=("legacy",))
    def old(name: str) -> str:
        return name

    @node("plain", description="For a test.", title="Plain")
    def plain(name: str) -> str:
        return name

    assert repr(old) == "FunctionDefinition(id='old', version=1, title='Old', tags=('legacy',))"
    assert "tags" not in repr(plain)


def test_a_registry_prints_its_nodes_each_as_its_own_repr():
    registry = NodeRegistry()
    assert repr(registry) == "<NodeRegistry of 0 nodes>"

    @registry.node("greet", description="For a test.", title="Greeting")
    def greet(name: str) -> str:
        return name

    @registry.node("shout", description="For a test.", title="Shout")
    def shout(name: str) -> str:
        return name

    assert repr(registry) == f"<NodeRegistry of 2 nodes:\n    {greet!r}\n    {shout!r}\n>"


def test_a_compiled_graph_prints_a_one_line_summary():
    registry = _registry()

    assert (
        repr(
            Graph.compile(
                {
                    "inputs": {"value": {}},
                    "nodes": {
                        "s": {"node": "scale", "inputs": {"value": {"graph_input": "value"}}}
                    },
                },
                registry,
            )
        )
        == "<Graph of 1 node, runnable>"
    )
    assert (
        repr(Graph.compile({"nodes": {"s": {"node": "nope"}}}, registry))
        == "<Graph of 1 node, 1 problem>"
    )


def test_a_record_prints_only_what_is_not_at_its_default():
    assert (
        repr(Problem(type="cycle", msg="m", loc=("a",)))
        == "Problem(type='cycle', loc=('a',), msg='m')"
    )


def test_a_record_prints_a_field_set_back_to_its_default_value_as_absent():
    """A record's repr leaves out a field whose value equals its default, even when it was set.

    The repr shows the data, not how the record was built.
    """
    assert repr(Problem(type="cycle", msg="m", ctx={})) == "Problem(type='cycle', msg='m')"


def test_skipped_is_one_object_that_prints_as_its_name():
    assert repr(SKIPPED) == "SKIPPED"
    assert pickle.loads(pickle.dumps(SKIPPED)) is SKIPPED
    assert copy.copy(SKIPPED) is SKIPPED
    assert copy.deepcopy({"long": SKIPPED})["long"] is SKIPPED


# --- a problem as a record --------------------------------------------------


def _misspelt() -> Graph:
    """A graph whose one node is given a constant for ``facter``, an input it doesn't have."""
    return Graph.compile(
        {
            "nodes": {
                "s": {
                    "node": "scale",
                    "inputs": {"value": {"constant": 1.0}, "facter": {"constant": 3}},
                }
            }
        },
        _registry(),
    )


def test_a_problem_dumps_to_json_and_reads_back():
    (told,) = _misspelt().problems

    dumped = json.loads(told.model_dump_json())

    assert dumped == {
        "type": "unknown_input",
        "loc": ["nodes", "s", "inputs", "facter"],
        "msg": told.msg,
        "ctx": {"node_id": "s", "input": "facter", "version": 1},
    }
    assert Problem.model_validate(dumped) == told


def test_a_problem_is_frozen():
    problem = Problem(type="c", msg="m", loc=("n",))

    with pytest.raises(ValidationError):
        problem.type = "other"  # type: ignore[misc]


def test_a_problem_read_back_refuses_a_key_it_does_not_have():
    with pytest.raises(ValidationError):
        Problem.model_validate({"type": "cycle", "loc": ["a"], "msg": "m", "ctx": {}, "unknown": 1})


def test_a_problems_message_is_its_sentence_filled_from_the_ctx_it_keeps():
    graph = Graph.compile(
        {
            "nodes": {
                "a": {"node": "hello", "inputs": {"name": {"constant": "x"}}},
                "b": {
                    "node": "scale",
                    "inputs": {
                        "facter": {"constant": 2},
                        "value": {"sources": [{"node": "a", "output": "reslt"}]},
                    },
                },
            }
        },
        _registry(),
    )

    assert {problem.type for problem in graph.problems} == {"unknown_output", "unknown_input"}
    for problem in graph.problems:
        assert "{" not in problem.msg
        (kind,) = (kind for kind in PROBLEMS if kind.type == problem.type)
        assert filled(kind.sentence, problem.ctx) == problem.msg


def test_an_edge_from_an_output_that_is_not_there_says_to_name_one_there_is():
    graph = Graph.compile(
        {
            "nodes": {
                "a": {"node": "hello", "inputs": {"name": {"constant": "x"}}},
                "b": {
                    "node": "scale",
                    "inputs": {"value": {"sources": [{"node": "a", "output": "reslt"}]}},
                },
            }
        },
        _registry(),
    )

    (found,) = graph.problems
    assert (found.type, found.ctx, found.msg) == (
        "unknown_output",
        {"source": "a.reslt"},
        "'a.reslt' isn't an output of its node. Name one of the node's outputs, which its graph's describe() lists, or remove what reads 'a.reslt'.",
    )


def test_a_wrong_constant_names_the_input_and_the_type_but_never_the_value():
    """A host may send problems straight to a browser, so a problem never shows what a person typed."""
    graph = Graph.compile(
        {
            "nodes": {
                "s": {
                    "node": "scale",
                    "inputs": {"value": {"constant": 1.0}, "factor": {"constant": "seventy"}},
                }
            }
        },
        _registry(),
    )

    (found,) = graph.problems
    assert (found.type, found.loc) == ("invalid_value", ("nodes", "s", "inputs", "factor"))
    assert "integer" in found.msg
    assert "seventy" not in found.msg and "seventy" not in json.dumps(found.ctx)


def test_a_refused_run_lists_each_problem_with_its_place_and_code():
    with pytest.raises(InvalidCallError) as raised:
        _misspelt().run_sync()

    assert (
        str(raised.value)
        == "1 problem(s):\n  nodes.s.inputs.facter — unknown_input: 's' is version 1 of its node, which has no input 'facter'. Use the name of one of its inputs, or remove 'facter' from the node. A node saved without a version is version 1, and registry.describe() has the inputs of the newest."
    )


def test_the_outputs_of_a_failed_run_are_refused_and_its_results_say_what_it_did():
    registry = NodeRegistry()

    @registry.node("numbers", title="Numbers", description="For a test.")
    def numbers(upto: int) -> Series[int]:
        return list(range(upto))

    @registry.node("each", title="Each", description="For a test.")
    def each(n: int) -> int:
        if n == 1:
            raise ValueError("no")
        return n

    run = Graph.compile(
        make_graph(("n", numbers), ("e", each)),
        registry,
    ).run_sync({"upto": 3})

    assert run.status == "failed" and run.cause is not None and run.cause.loc == ("e", 1)
    with pytest.raises(RunError) as raised:
        run.outputs
    assert raised.value.problems == [run.cause]
    assert run.results["e"]["result"][0] == 0


# --- errors a caller catches ------------------------------------------------


def test_the_errors_a_caller_catches_share_one_base():
    (base,) = (
        set(NodeDeclarationError.__mro__)
        & set(InvalidCallError.__mro__)
        & set(RunError.__mro__)
        & set(NodeError.__mro__) - {Exception, BaseException, object}
    )

    assert base.__name__ == "ConductorError"
    assert issubclass(InvalidCallError, ValidationError) and issubclass(
        InvalidCallError, ValueError
    )
    assert issubclass(NodeDeclarationError, TypeError)
    assert not any(
        issubclass(error, ValidationError)
        for error in (NodeDeclarationError, RunError, NodeError, ExternalError)
    )


def _refused() -> InvalidCallError:
    """A refusal of two problems, one with a nested ``ctx`` and braces in its message, one with no ``ctx``."""
    return InvalidCallError(
        [
            Problem(
                type="invalid_input",
                loc=("inputs", "n"),
                msg="write it as {n} or {{n}}",
                ctx={"name": "n", "errors": [{"type": "int_type", "loc": [0], "msg": "x"}]},
            ),
            Problem(type="missing_input", loc=("inputs", "m"), msg="'m' is missing."),
        ]
    )


def test_an_invalid_call_error_is_pydantics_error_with_one_error_per_problem():
    """A host that handles pydantic's errors handles conductor's: ``errors()`` gives each problem's ``type``,
    ``loc`` and ``msg``, a message's braces kept as written, and its ``ctx`` with the message under ``msg``. No
    error quotes a value: its ``input`` is ``None``."""
    refused = _refused()

    assert [
        Problem(
            type=error["type"],
            loc=error["loc"],
            msg=error["msg"],
            ctx={key: value for key, value in error["ctx"].items() if key != "msg"},
        )
        for error in refused.errors()
    ] == refused.problems
    assert all(
        error["input"] is None and error["ctx"]["msg"] == error["msg"] for error in refused.errors()
    )
    assert refused.problems[0].msg == "write it as {n} or {{n}}"
    assert str(refused) == (
        "2 problem(s):\n"
        "  inputs.n — invalid_input: write it as {n} or {{n}}\n"
        "  inputs.m — missing_input: 'm' is missing."
    )


def test_conductors_errors_pickle_and_copy_with_their_problems():
    """A worker process sends an exception back pickled, so each keeps its class, its problems and its text."""
    with pytest.raises(NodeDeclarationError) as declared:

        @node("pickled", title="Pickled", description="For a test.")
        def pickled(text) -> str:  # type: ignore[no-untyped-def]
            return text

    errors: list[InvalidCallError | NodeDeclarationError | NodeError] = [
        _refused(),
        declared.value,
        NodeError("No pages.", type="unreadable", ctx={"pages": 0}),
    ]

    for error in errors:
        for copied in (pickle.loads(pickle.dumps(error)), copy.deepcopy(error)):
            assert type(copied) is type(error)
            assert (copied.problems, str(copied)) == (error.problems, str(error))


@pytest.mark.parametrize(
    "refuse",
    [
        lambda run, text: run.decline(text),
        lambda run, text: run.answer(text, True),
        lambda run, text: run.answer({text: True}),
        lambda run, text: run.graph.answers_as_json({text: text}),
        lambda run, text: run.graph.run_sync({text: 1}),
        lambda run, text: run.again_sync({text: 1}),
        lambda run, text: run.again_sync(forget=[text]),
        lambda run, text: run.resume_sync(up_to=[text]),
        lambda run, text: make_graph(raised, outputs={"out": text}),
        lambda run, text: make_graph(raised, edges=[(text, "raised.text")]),
    ],
    ids=[
        "decline",
        "answer",
        "answer-many",
        "answers_as_json",
        "run",
        "again",
        "forget",
        "up_to",
        "make_graph-outputs",
        "make_graph-edges",
    ],
)
def test_a_refusal_that_names_half_an_emoji_can_be_read_and_written_as_json(refuse):
    """JSON can't write a lone surrogate, half of an emoji's pair. A name with one is refused as any wrong name is,
    and the problem names it by its escape."""
    run = Graph.compile(make_graph(raised), registry_of(raised)).run_sync({"text": "a"})

    with pytest.raises(InvalidCallError) as refused:
        refuse(run, "ida\ud83d")

    (problem, *_) = refused.value.problems
    written = problem.model_dump_json()
    assert Problem.model_validate_json(written) == problem
    # the escape's own backslash is written as two
    assert r"ida\\ud83d" in written
    assert str(refused.value) and refused.value.json()


def test_an_external_failure_is_a_node_error_and_there_is_no_retry_flag():
    """A failure is retried because of its class, not because of a flag on it.

    An ``ExternalError`` is a kind of ``NodeError``. It is retried, and a plain ``NodeError`` never is.
    """
    assert issubclass(ExternalError, NodeError)
    assert not hasattr(NodeError("x"), "retryable")


# --- events as records ------------------------------------------------------


#: The event classes, as the ``EventOf`` union that ``Event`` is lists them, each without the annotation it may have.
EVENT_CLASSES = [
    typing.get_args(member)[0] if typing.get_origin(member) is Annotated else member
    for member in typing.get_args(typing.get_args(EventOf.__value__)[0])
]


@pytest.mark.parametrize("event_class", EVENT_CLASSES, ids=lambda event_class: event_class.__name__)
def test_every_event_names_its_fields_and_requires_them_in_the_schema(event_class: Any):
    """A generated client reads the JSON schema, so every field of an event is in it and required there."""
    definitions = TypeAdapter(Event).json_schema(mode="serialization")["$defs"]
    (schema,) = [
        schema
        for schema in definitions.values()
        if schema.get("properties", {}).get("type", {}).get("const")
        == event_class.model_fields["type"].default
    ]

    assert (
        sorted(schema["properties"])
        == sorted(schema.get("required", []))
        == sorted(event_class.model_fields)
    )


def test_an_event_is_frozen_and_refuses_a_key_it_does_not_have():
    event = NodeStart(loc=("a",))

    with pytest.raises(ValidationError):
        event.loc = ("b",)  # type: ignore[misc]
    with pytest.raises(ValidationError):
        NodeStart(loc=("a",), item=None)  # type: ignore[call-arg]


def test_the_union_reads_an_event_back_by_its_type():
    progress = TypeAdapter(Event).validate_python(
        {
            "type": "node_progress",
            "loc": ["a"],
            "count": {
                "finished": 1,
                "waiting": 0,
                "skipped": 0,
                "left_out": 0,
                "known": 1,
                "total": None,
            },
        }
    )

    assert progress == NodeProgress(
        loc=("a",),
        count=CallCount(finished=1, waiting=0, skipped=0, left_out=0, known=1, total=None),
    )


def _strict(document: str | bytes) -> Any:
    def refuse(token: str) -> None:
        raise AssertionError(f"{token} is not JSON")

    return json.loads(document, parse_constant=refuse)


def _streamed_events() -> list[Any]:
    """Returns the events of a real run, with a checkpoint after each call.

    The run's output is a table with a NaN in it, and a float that isn't finite, each made by a node, since a
    number given to a run is finite.
    """
    registry = NodeRegistry()

    @registry.node("frame", title="Frame", description="For a test.")
    def frame(x: float) -> Table:
        return pl.DataFrame({"a": [x * math.nan, 1.0], "b": ["x", None]})

    @registry.node("same", title="Same", description="For a test.")
    def same(x: float) -> float:
        return x * math.inf

    graph = Graph.compile(
        make_graph(
            ("f", frame),
            ("s", same),
            edges=[],
            inputs={"f_x": "f.x", "s_x": "s.x"},
            outputs={"f_result": "f.result", "s_result": "s.result"},
        ),
        registry,
    )

    async def stream() -> list[Any]:
        return [
            event
            async for event in Run(graph, {"f_x": 1.0, "s_x": 1.0}).stream(checkpoint_every=1e-9)
        ]

    return asyncio.run(stream())


def _every_event() -> list[Any]:
    streamed = _streamed_events()
    waiting = Waiting(
        id="n",
        loc=("n",),
        node="n",
        version=1,
        prompt="Q?",
        questions=[
            {
                "name": "result",
                "title": "Result",
                "is_series": False,
                "type": "float",
                "json_schema": {"type": "number"},
                "required": False,
                "default": 1.5,
            }
        ],
        inputs={"x": "a"},
    )
    cause = Problem(type="external_failed", msg="e", loc=("n",), ctx={"error": "OSError"})
    built = [
        RunStart(waiting=(waiting,)),
        NodeProgress(
            loc=("n",),
            count=CallCount(finished=1, waiting=0, skipped=0, left_out=0, known=1, total=None),
        ),
        NodeEmitted(loc=("n",), call=("n", 0), event={"page": 1, "of": [1.5, None]}),
        NodeFailed(loc=("n",), cause=cause),
        NodeRetry(loc=("n",), attempt=1, retries=2, delay=0.5, cause=cause),
        NodeWaiting(loc=("n",), waiting=waiting),
        RunCheckpoint(),
        RunEnd(status="failed", cause=cause),
        RunEnd(
            status="stopped",
            cause=Problem(type="item_limit", msg="m", loc=("n",), ctx={"items": 3, "max_items": 2}),
        ),
    ]
    return [*streamed, *built]


def _events_of(event_class: Any) -> list[Any]:
    type_ = event_class.model_fields["type"].default
    events = [event for event in _every_event() if event.type == type_]
    assert events, f"no {type_} event to test"
    return events


def test_a_node_complete_of_a_frame_with_floats_that_are_not_finite_is_a_small_summary_in_strict_json():
    by_node = {
        event.loc[0]: event for event in _streamed_events() if isinstance(event, NodeComplete)
    }

    completed = by_node["f"].model_copy(update={"at": None, "seconds": 1.5})
    assert _strict(completed.model_dump_json()) == {
        "at": None,
        "seconds": 1.5,
        "type": "node_complete",
        "loc": ["f"],
        "count": {
            "finished": 1,
            "waiting": 0,
            "skipped": 0,
            "left_out": 0,
            "known": 1,
            "total": 1,
        },
        "reused": 0,
    }


@pytest.mark.parametrize("event_class", EVENT_CLASSES, ids=lambda event_class: event_class.__name__)
def test_every_event_writes_itself_as_json_and_a_strict_parser_reads_it(event_class):
    for event in _events_of(event_class):
        document = _strict(event.model_dump_json())

        assert document == _strict(TypeAdapter(Event).dump_json(event))
        assert document == _strict(json.dumps(event.model_dump(mode="json"), allow_nan=False))


@pytest.mark.parametrize("event_class", EVENT_CLASSES, ids=lambda event_class: event_class.__name__)
def test_every_event_reads_back_from_its_json_as_an_equal_event(event_class):
    for event in _events_of(event_class):
        assert TypeAdapter(Event).validate_json(event.model_dump_json()) == event


def test_an_event_that_hands_over_the_run_equals_one_with_the_same_record_and_no_run():
    streamed = _streamed_events()
    checkpoint = next(event for event in streamed if isinstance(event, RunCheckpoint))

    assert checkpoint.run.status == "running" and streamed[-1].run.status == "complete"
    assert checkpoint == RunCheckpoint(at=checkpoint.at)
    by_hand = RunEnd(at=streamed[-1].at, status="complete")
    assert streamed[-1] == by_hand and len({streamed[-1], by_hand}) == 1


def test_every_streamed_event_equals_mock_any():
    streamed = _streamed_events()

    assert {type(event) for event in streamed} >= {RunCheckpoint, RunEnd}
    assert streamed == [ANY] * len(streamed)


def test_an_event_read_back_from_json_has_no_run():
    read_back = TypeAdapter(Event).validate_json(_streamed_events()[-1].model_dump_json())

    with pytest.raises(AttributeError, match="carries no run: it was read back from JSON"):
        read_back.run


def test_a_model_with_an_event_field_names_the_union_event_in_its_json_schema():
    class Message(BaseModel):
        event: Event

    schema = Message.model_json_schema(mode="serialization")

    assert schema["properties"]["event"] == {"$ref": "#/$defs/Event"}
    assert schema["$defs"]["Event"]["discriminator"]["propertyName"] == "type"


# --- the reference's quick start ---------------------------------------------


def _quick_start() -> str:
    reference = (files("conductor.about") / "llms.txt").read_text()
    section = reference[reference.index("## Quick Start") : reference.index("## Core Concepts")]
    (block,) = re.findall(r"```python\n(.*?)```", section, flags=re.S)
    return block


def _run_quick_start() -> Any:
    namespace: dict[str, Any] = {name: getattr(conductor, name) for name in conductor.__all__}
    exec(_quick_start(), namespace)  # noqa: S102
    return namespace["run"].outputs


def test_the_quick_start_runs_as_written():
    assert _run_quick_start() == {"result": "A+B+C"}


def test_the_quick_start_runs_inside_a_running_loop_as_in_a_notebook():
    async def notebook() -> Any:
        return _run_quick_start()

    assert asyncio.run(notebook()) == {"result": "A+B+C"}


# --- the library stands alone ------------------------------------------------


#: What each package may import besides the standard library. ``pydantic_core`` comes with pydantic.
IMPORTS = {
    "conductor": {
        "conductor",
        "annotated_types",
        "pydantic",
        "pydantic_core",
        "polars",
        "typing_extensions",
    },
    "conductor-nodes": {
        "conductor_nodes",
        "conductor",
        "pydantic",
        "pydantic_core",
        "polars",
        "regex",
        "typing_extensions",
    },
    "conductor-providers": {
        "conductor_providers",
        "conductor",
        "fastapi",
        "pydantic",
        "pydantic_core",
        "polars",
        "typing_extensions",
    },
    "conductor-ai": {"conductor_ai", "conductor", "pydantic", "pydantic_ai"},
}

#: The dependencies each ``pyproject.toml`` may declare, extras included. A host's package can't be added without
#: this test noticing.
DISTRIBUTIONS = {
    "conductor": {
        "annotated-types",
        "pydantic",
        "polars",
        "typing-extensions",
        "syv-conductor-nodes",
        "syv-conductor-providers",
        "syv-conductor-ai",
    },
    "conductor-nodes": {"syv-conductor", "pydantic", "polars", "regex", "typing-extensions"},
    "conductor-providers": {"syv-conductor", "fastapi", "pydantic", "typing-extensions"},
    "conductor-ai": {"syv-conductor", "pydantic", "pydantic-ai-slim"},
}

SOURCES = sorted(
    p
    for p in PACKAGES.glob("*/src/**/*")
    if p.is_file() and p.suffix in {".py", ".pyi", ".txt", ".md"}
) + sorted(PACKAGES.glob("*/pyproject.toml"))

#: The pattern that splits a line into words. Identifiers are split at capitals and underscores, so ``FlowStore``,
#: ``run_flow`` and ``flowId`` give "flow store", "run flow" and "flow id" once lowercased.
_WORD = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")

#: Words that belong to a host, not to conductor: its own names, its access model and its domain. Each pattern is
#: matched against a line's words.
HOST_WORDS = {
    "the host's organisation": r"\b(aka|akademikerne)\b",
    # FastAPI's application object is ``app``: ``app = FastAPI()``, ``app.include_router(...)``, ``TestClient(app)``.
    "a host's product noun": r"(?<!test client )\bapps?\b(?! fast api\b| include router\b)",
    "a host's access model": (
        r"\b(owner id|org wide|resource shares?|user groups?|runner identity|runner authority|compliance officer|user role)\b"
    ),
    "a host's domain": r"\b(risikovurdering\w*|godkend\w*)\b",
    # Conductor's word is graph. "data flow" and "control flow" are plain English, so they pass.
    "a host's word for a graph": r"(?<!data )(?<!control )\b(work)?flows?\b",
}

#: A host's words that only their spelling gives away: its role constants, and the letters of its own language.
HOST_TEXT = {
    "a host's role": r"\b(ADMIN|REVIEWER|DEVELOPER|COMPLIANCE_OFFICER)\b",
    "Danish text": r"[æøåÆØÅ«»]",
}


def _host_words_in(line: str) -> list[str]:
    words = " ".join(word.lower() for word in _WORD.findall(line))
    return [kind for kind, pattern in HOST_WORDS.items() if re.search(pattern, words)] + [
        kind for kind, pattern in HOST_TEXT.items() if re.search(pattern, line)
    ]


def _imported(source: str) -> list[str]:
    """The modules ``source`` imports by their full name, wherever in it the import is: ``polars``,
    ``pydantic_core.core_schema``. A relative import is the package's own, so it isn't one."""
    names: list[str] = []
    for found in ast.walk(ast.parse(source)):
        if isinstance(found, Import):
            names += [alias.name for alias in found.names]
        elif isinstance(found, ImportFrom) and found.level == 0 and found.module is not None:
            names.append(found.module)
    return names


def _imports_outside(package: str, source: str) -> list[str]:
    return [
        name
        for name in _imported(source)
        if name.split(".")[0] not in IMPORTS[package] | sys.stdlib_module_names
    ]


def _requirement_name(requirement: str) -> str:
    """The distribution a requirement names, as packaging compares names: ``"Pydantic_Core==2.1"`` is
    ``"pydantic-core"``."""
    name = re.split(r"[^A-Za-z0-9_.-]", requirement, maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", name).lower()


def _project(package: str) -> dict[str, Any]:
    return tomllib.loads((PACKAGES / package / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]


def _declared(pyproject: Path) -> set[str]:
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    requirements = project.get("dependencies", []) + [
        r for extra in project.get("optional-dependencies", {}).values() for r in extra
    ]
    return {
        re.split(r"[^A-Za-z0-9_.-]", requirement, maxsplit=1)[0].lower()
        for requirement in requirements
    }


def _installed_with(package: str, module: Path) -> set[str]:
    """The distributions a host has installed when it imports ``module`` of ``package``.

    They are the package's runtime ``dependencies``, and those of the extra a folder of its source is named after, as
    ``conductor_providers/fastapi/`` is after the extra ``fastapi``. Then each distribution one of them pins to one
    version (``==``), as pydantic pins pydantic-core. A pinned one is the declared one's own part: its version is the
    declared one's to choose, so declaring it again could only add a second pin.
    """
    project = _project(package)
    extras = project.get("optional-dependencies", {})
    needed = [extras[folder] for folder in module.parent.parts if folder in extras]
    declared = {
        _requirement_name(requirement)
        for requirement in [*project["dependencies"], *itertools.chain(*needed)]
    }
    pinned = {
        _requirement_name(requirement)
        for name in declared
        for requirement in metadata.requires(name) or []
        if ";" not in requirement and "==" in requirement
    }
    return declared | pinned


def _distribution_of(module: str) -> str:
    """The distribution that installs the top-level ``module``: one of this repository's packages, by the modules
    under its ``src``, or the one the environment's metadata names."""
    for pyproject in PACKAGES.glob("*/pyproject.toml"):
        if (pyproject.parent / "src" / module).is_dir():
            return _requirement_name(_project(pyproject.parent.name)["name"])
    (distribution, *_) = _installed_modules()[module]
    return _requirement_name(distribution)


@functools.cache
def _installed_modules() -> Mapping[str, list[str]]:
    """The environment's top-level modules, each with the distributions that install it. Reading it takes a tenth of
    a second, so it is read once."""
    return metadata.packages_distributions()


@pytest.mark.parametrize("package", IMPORTS)
def test_each_package_imports_nothing_but_what_it_builds_on_and_the_standard_library(package):
    outside = [
        f"{source.relative_to(PACKAGES)}: {name}"
        for source in sorted((PACKAGES / package / "src").rglob("*.py"))
        for name in _imports_outside(package, source.read_text(encoding="utf-8"))
    ]

    assert outside == []


@pytest.mark.parametrize("package", DISTRIBUTIONS)
def test_each_package_declares_no_dependency_but_those_allowed_here(package):
    assert _declared(PACKAGES / package / "pyproject.toml") <= DISTRIBUTIONS[package]


@pytest.mark.parametrize("package", IMPORTS)
def test_each_package_installs_every_distribution_its_source_imports(package):
    """What a package's source imports is read from the source itself, so a dependency dropped from its
    ``pyproject.toml`` while the code still imports it fails here. An extra's is declared for the folder named after
    it alone, so the rest of the package imports without it. Beside the check above, a dependency is both
    allowed and needed: declared within what is allowed, and every import declared."""
    own = _requirement_name(_project(package)["name"])
    root = PACKAGES / package / "src"
    undeclared = set()
    for source in sorted(root.rglob("*.py")):
        module = source.relative_to(root)
        names = {name.split(".")[0] for name in _imported(source.read_text(encoding="utf-8"))}
        imported = {_distribution_of(name) for name in names - sys.stdlib_module_names} - {own}
        undeclared |= {f"{module}: {one}" for one in imported - _installed_with(package, module)}

    assert sorted(undeclared) == []


@pytest.mark.parametrize("line", ["import fastapi", "import yaml", "from app.models import Flow"])
def test_an_import_a_package_does_not_build_on_is_found(line):
    assert _imports_outside("conductor", line) != []


def test_no_host_vocabulary_in_the_library():
    found = [
        f"{source.relative_to(PACKAGES)}:{number}: {kinds}: {line.strip()}"
        for source in SOURCES
        for number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1)
        if (kinds := _host_words_in(line))
    ]

    assert found == []


@pytest.mark.parametrize(
    "line",
    [
        "class FlowStore:",
        "def run_flow(x):",
        "workflow_id = 1",
        "flowId: str",
        "Flows run here",
        "app_id = 1",
        "an app runs",
        "AppVersion",
        "Apps are published",
        "AKA",
        "akademikerne",
        "owner_id",
        "org_wide",
        "resource_share",
        "ResourceShare",
        "user_group",
        "UserGroup",
        "RunnerIdentity",
        "UserRole.ADMIN",
        "COMPLIANCE_OFFICER",
        "godkendelse",
        "Risikovurdering",
        "«Kør herfra»",
    ],
)
def test_a_host_word_is_found_in_any_spelling(line):
    assert _host_words_in(line) != []


@pytest.mark.parametrize(
    "line",
    [
        "data flow and control flow",
        "app = FastAPI()",
        "app.include_router(router)",
        "append the rows",
        "Mapping[str, Any]",
        "require_admin",
        "what a developer wrote",
        "overflow",
        "the first group of each",
    ],
)
def test_english_and_other_libraries_words_are_not_a_host_word(line):
    assert _host_words_in(line) == []


def test_a_problems_ctx_keeps_lists_as_lists_and_its_message_writes_them():
    @node("count", title="Count", description="For a test.")
    def counted(text: str) -> int:
        return len(text)

    with pytest.raises(InvalidCallError) as refused:
        make_graph(counted, ("next", counted), constants={"next.text": "x"})
    (empty,) = refused.value.problems
    assert (empty.ctx["inputs"], empty.ctx["outputs"]) == ([], ["result"])
    assert "(it has none)" in empty.msg and "(it has result)" in empty.msg


def test_every_description_is_a_typed_record_a_host_publishes_as_its_schema():
    from conductor import (
        GraphDescription,
        NodeDescription,
        PortDescription,
        RegistryDescription,
        node,
    )

    @node("upper", title="Upper", description="For a test.")
    def upper(text: str) -> str:
        return text.upper()

    registry = registry_of(upper)
    described = registry.describe()
    assert isinstance(described, RegistryDescription) and isinstance(
        described.nodes["upper"], NodeDescription
    )
    assert isinstance(described.nodes["upper"].inputs["text"], PortDescription) and described.nodes[
        "upper"
    ].inputs["text"].json_schema == {"type": "string"}
    assert isinstance(
        Graph.compile(
            make_graph(("u", upper)),
            registry,
        ).describe(),
        GraphDescription,
    )
    for record in (RegistryDescription, GraphDescription):
        assert "json_schema" in json.dumps(record.model_json_schema(mode="serialization"))
    assert RegistryDescription.model_validate_json(described.model_dump_json()) == described


@pytest.mark.parametrize("mode", ["validation", "serialization"])
def test_every_component_of_a_record_or_description_schema_is_a_public_name(mode: Any):
    """A host's OpenAPI names each part of the graph record and of a description by its class, so each is a class
    the host can import. ``JsonValue`` is pydantic's own."""
    from conductor import GraphDescription, GraphRecord, RegistryDescription

    for record in (GraphRecord, GraphDescription, RegistryDescription):
        components = set(record.model_json_schema(mode=mode)["$defs"]) - {"JsonValue"}
        assert components <= set(conductor.__all__), record
    for record in (GraphRecord, GraphDescription):
        properties = record.model_json_schema(mode=mode)["properties"]
        for keyed_by_name in ("nodes", "inputs", "outputs"):
            assert properties[keyed_by_name]["propertyNames"] == {"$ref": "#/$defs/Name"}
