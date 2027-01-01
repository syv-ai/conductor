"""Tests compiling a graph record with ``Graph.compile``.

The tests cover what compiling checks, what the compiled graph offers a caller, and subgraphs.

A record that asks for something impossible doesn't raise. It compiles into a graph whose ``problems`` say what is
wrong and where. A graph with problems refuses to run. A caller gives the graph its inputs, and ``Run``
checks them all at once.
"""

import asyncio
import json
import threading
from dataclasses import InitVar, dataclass, field
from functools import partial
from io import StringIO
from typing import Annotated, Any, Literal, TypedDict, TypeVar

import polars as pl
import pytest
from annotated_types import Ge
from conductor import (
    Choice,
    Graph,
    GraphInputEntry,
    GraphRecord,
    InvalidCallError,
    NodeError,
    NodeRecord,
    NodeRegistry,
    Param,
    Problem,
    Run,
    Series,
    Source,
    SubgraphSource,
    Table,
    host_type,
    make_graph,
    node,
    subgraph,
)
from conductor.testing import check_registry, emitted
from conductor.widgets import Dropdown, Textarea
from pydantic import AfterValidator, BaseModel, ConfigDict, PrivateAttr, ValidationError, constr
from pydantic_core import core_schema

from tests.test_core.nodes import input_entry, registry_of


class Person(TypedDict):
    name: str
    email: str


@node("upper", title="Upper", description="For a test.")
def upper(text: str) -> str:
    return text.upper()


@node("tail", title="Tail", description="For a test.")
def tail(text: str) -> str:
    return text + "."


@node("join", title="Join", description="For a test.")
def join(texts: Series[str]) -> str:
    return "+".join(texts)


@node("both_ints", title="Both ints", description="For a test.")
def both_ints(a: int, b: int) -> str:
    return f"{a}{b}"


@node("fan", title="Fan", description="For a test.")
def fan() -> Series[int]:
    return [1, 2, 3]


@node("maybe", title="Maybe", description="For a test.")
def maybe(text: str | None) -> str:
    return text or "none"


@node("greet", title="Greet", description="For a test.")
def greet(text: str = "hello") -> str:
    return text


@node("people", title="People", description="For a test.")
def people(text: str) -> Table[Person]:
    return pl.read_csv(StringIO(text))


@node("styled", title="Styled", description="For a test.")
def styled(
    mode: Annotated[
        str,
        Param(
            title="Mode",
            choices=[Choice(id="a", title="A"), Choice(id="b", title="B")],
            widget=Dropdown(),
        ),
    ] = "a",
) -> str:
    return mode


@host_type("Name", title="Name")
class Name(str):
    """A subclass of ``str``, so it fits any input that takes a ``str``."""


@node("name", title="Name of", description="For a test.")
def name_of(text: str) -> Name:
    return Name(text)


@host_type("Nonempty", title="Nonempty")
class Nonempty(str):
    def __new__(cls, value: str) -> "Nonempty":
        if not value:
            raise ValueError("empty")
        return super().__new__(cls, value)


@node("nonempty", title="Nonempty", description="For a test.")
def nonempty(text: Nonempty) -> str:
    return text


@dataclass(frozen=True)
class Two:
    zed: str
    alpha: str


@node("two", title="Two", description="For a test.")
def two(text: str) -> Two:
    return Two(f"zed {text}", f"alpha {text}")


def _columns(names: list[str]) -> dict[str, Any]:
    return {name: Annotated[str, Param(title=name.title())] for name in names}


@node("columns", title="Columns", description="For a test.", compute_outputs=_columns)
def columns(text: str, names: list[str] = []) -> dict[str, str]:  # noqa: B006
    return {name: text for name in names}


def _anything(n: int) -> dict[str, Any]:
    return {"items": Series[Any]}


@node("anything", title="Anything", description="For a test.", compute_outputs=_anything)
def anything(n: int = 2) -> dict[str, Any]:
    return {"items": ["x"] * n}


@node("height", title="Height", description="For a test.")
def height(rows: Table) -> int:
    return rows.height


def _refuses(mode: str) -> dict[str, Any]:
    raise ValueError("Not that mode.")


@node("refuses", title="Refuses", description="For a test.", compute_outputs=_refuses)
def refuses(mode: str = "ok") -> dict[str, Any]:
    return {}


enrich = subgraph("enrich", make_graph(upper, tail), title="Enrich", description="For a test.")
inner = subgraph(
    "inner",
    GraphRecord.model_validate(
        {
            "inputs": {"text": {}},
            "nodes": {"up": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}}},
            "outputs": {"result": {"node": "up", "output": "result"}},
        }
    ),
    title="Inner",
    description="For a test.",
)
top = subgraph(
    "top",
    GraphRecord.model_validate(
        {
            "inputs": {"text": {}},
            "nodes": {"inner": {"node": "inner", "inputs": {"text": {"graph_input": "text"}}}},
            "outputs": {"result": {"node": "inner", "output": "result"}},
        }
    ),
    title="Top",
    description="For a test.",
)
defaulted = subgraph(
    "defaulted",
    GraphRecord.model_validate(
        {
            "inputs": {"text": {"default": "inside"}},
            "nodes": {
                "g": {
                    "node": "greet",
                    "inputs": {"text": {"graph_input": "text"}},
                }
            },
            "outputs": {"result": {"node": "g", "output": "result"}},
        }
    ),
    title="Defaulted",
    description="For a test.",
)


@node("each-person", title="Each person", description="For a test.")
def each_person(table: Table[Person]) -> Series[Person]:
    return table.to_dicts()


team = subgraph("team", make_graph(people), title="Team", description="For a test.")
wrapped = subgraph(
    "wrapped",
    make_graph(upper),
    title="Wrapped",
    description="For a test.",
    deprecated="Gone",
)

REGISTRY = registry_of(
    upper,
    tail,
    join,
    fan,
    both_ints,
    maybe,
    greet,
    people,
    each_person,
    styled,
    name_of,
    nonempty,
    two,
    columns,
    anything,
    height,
    refuses,
    enrich,
    inner,
    top,
    defaulted,
    team,
    wrapped,
)


def _problems(record: GraphRecord | dict[str, Any]) -> list[tuple[str, tuple[Any, ...]]]:
    return [(p.type, p.loc) for p in Graph.compile(record, REGISTRY).problems]


def _refused(graph: Any, inputs: dict[str, Any]) -> list[tuple[str, tuple[Any, ...]]]:
    with pytest.raises(InvalidCallError) as refused:
        Run(graph, inputs)
    return [(p.type, p.loc) for p in refused.value.problems]


# -- the record ------------------------------------------------------------------------------------


def test_a_node_record_is_at_version_1_unless_it_says_and_is_frozen():
    record = NodeRecord(node="upper")
    assert record.version == 1
    with pytest.raises(ValidationError):
        record.version = 2  # type: ignore[misc]


@pytest.mark.parametrize(
    ("record", "faults"),
    [
        ('{"nodes": [', [((), "json_invalid")]),
        (b'{"nodes": \xff}', [((), "json_invalid")]),
        ('{"nodes": ' + "1" * 5000 + "}", [((), "json_invalid")]),
        ('{"nodes": ' + "[" * 200_000 + "]" * 200_000 + "}", [((), "json_invalid")]),
        (
            json.dumps({"nodes": {"u": {"type": "upper"}}}),
            [
                (("nodes", "u", "node"), "missing"),
                (("nodes", "u", "type"), "extra_forbidden"),
            ],
        ),
        (
            json.dumps({"nodes": [{"id": "u", "node": "upper"}]}),
            [(("nodes",), "dict_type")],
        ),
        (
            json.dumps({"nodes": {"u": {"node": "upper", "valuse": {"text": "x"}}}}),
            [(("nodes", "u", "valuse"), "extra_forbidden")],
        ),
        (
            json.dumps(
                {
                    "inputs": {"text": {}},
                    "nodes": {
                        "u": {
                            "node": "upper",
                            "inputs": {"text": {"constant": "a", "graph_input": "text"}},
                        }
                    },
                }
            ),
            [(("nodes", "u", "inputs", "text"), "one_of_constant_graph_input_sources")],
        ),
        (
            json.dumps({"nodes": {"u": {"node": "upper"}}, "outputs": {"result": "u.result"}}),
            [(("outputs", "result"), "model_type")],
        ),
    ],
    ids=[
        "not-json",
        "not-utf-8",
        "a-number-too-long",
        "nested-too-deep",
        "a-node-without-its-node",
        "nodes-as-a-list",
        "a-misspelled-key",
        "an-entry-of-two-kinds",
        "an-output-as-text",
    ],
)
def test_each_fault_in_the_shape_of_a_record_is_a_problem_of_its_own_type(record, faults):
    """A record's fault is raised as ``InvalidCallError``, never as the plain ``ValidationError`` the record's model
    raised."""
    with pytest.raises(InvalidCallError) as refused:
        Graph.compile(record, REGISTRY)
    problems = refused.value.problems
    assert [(p.loc, p.type) for p in problems] == faults


def test_a_record_as_plain_data_compiles_as_its_json_does():
    as_a_dict = {
        "inputs": {"text": {}},
        "nodes": {"u": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}}},
        "outputs": {"result": {"node": "u", "output": "result"}},
    }
    from_data = Graph.compile(as_a_dict, REGISTRY)  # type: ignore[arg-type]
    from_text = Graph.compile(json.dumps(as_a_dict), REGISTRY)
    assert from_data.record == from_text.record and from_data.problems == from_text.problems == []


def test_what_a_host_saves_reads_back_as_it_was_written():
    saved = [
        NodeRecord(
            node="upper",
            version=2,
            inputs={"text": input_entry({"constant": "x"})},
            display={"x": 3},
        ),
        GraphRecord.model_validate(
            {
                "inputs": {"text": {}},
                "nodes": {
                    "u": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
                    "t": {
                        "node": "tail",
                        "inputs": {"text": {"sources": [{"node": "u", "output": "result"}]}},
                    },
                },
                "outputs": {"result": {"node": "t", "output": "result"}},
            }
        ),
        Problem(
            type="cycle",
            loc=("a",),
            msg="The node is part of a cycle, so the graph cannot run.",
            ctx={},
        ),
        Choice(id="a", title="A"),
        Textarea(),
    ]
    for model in saved:
        assert type(model).model_validate_json(model.model_dump_json()) == model, model


def test_compiling_leaves_the_record_it_was_given_unchanged():
    record = GraphRecord.model_validate(
        {
            "inputs": {"text": {}},
            "nodes": {
                "u": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
                "t": {
                    "node": "tail",
                    "inputs": {"text": {"sources": [{"node": "u", "output": "result"}]}},
                },
            },
            "outputs": {"result": {"node": "t", "output": "result"}},
        }
    )
    before = record.model_dump_json()
    Graph.compile(record, REGISTRY)
    assert record.model_dump_json() == before


def test_compiling_one_record_twice_gives_the_same_graph():
    record = {
        "inputs": {"text": {}},
        "nodes": {
            "s": {"node": "fan"},
            "n": {"node": "nonempty", "inputs": {"text": {"constant": ""}}},
            "t": {"node": "tail", "inputs": {"text": {"graph_input": "text"}}},
        },
        "outputs": {
            "n_result": {"node": "n", "output": "result"},
            "s_result": {"node": "s", "output": "result"},
            "t_result": {"node": "t", "output": "result"},
        },
    }
    first, second = (
        Graph.compile(record, REGISTRY),
        Graph.compile(record, REGISTRY),
    )
    assert first.problems == second.problems and first.describe() == second.describe()
    good = {
        "inputs": {"text": {}},
        "nodes": {
            "u": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
            "t": {
                "node": "tail",
                "inputs": {"text": {"sources": [{"node": "u", "output": "result"}]}},
            },
        },
        "outputs": {"result": {"node": "t", "output": "result"}},
    }
    first, second = (
        Graph.compile(good, REGISTRY),
        Graph.compile(good, REGISTRY),
    )
    assert (
        first.describe() == second.describe()
        and list(first.inputs) == list(second.inputs)
        and first.outputs == second.outputs
    )


# -- constants ------------------------------------------------------------------------------------


def test_a_constant_is_validated_once_when_the_graph_compiles_and_not_again_per_item():
    reads = []

    @host_type("Counted", title="Counted")
    class Counted(str):
        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> Any:
            def read(value: str) -> "Counted":
                reads.append(value)
                return cls(value)

            return core_schema.no_info_plain_validator_function(read)

    @node("use", title="Use", description="For a test.")
    def use(item: int, fixed: Counted) -> str:
        return f"{item}{fixed}"

    graph = Graph.compile(
        {
            "nodes": {
                "f": {"node": "fan"},
                "u": {
                    "node": "use",
                    "inputs": {
                        "fixed": {"constant": "x"},
                        "item": {"sources": [{"node": "f", "output": "result"}]},
                    },
                },
            },
            "outputs": {"result": {"node": "u", "output": "result"}},
        },
        registry_of(fan, use),
    )
    assert graph.problems == [] and reads == ["x"]
    assert graph.run_sync().outputs == {"result": ["1x", "2x", "3x"]}
    assert reads == ["x"]


def test_a_none_constant_is_refused_unless_the_input_takes_none():
    assert _problems(
        {
            "nodes": {"u": {"node": "upper", "inputs": {"text": {"constant": None}}}},
            "outputs": {"result": {"node": "u", "output": "result"}},
        }
    ) == [("invalid_value", ("nodes", "u", "inputs", "text"))]
    graph = Graph.compile(
        {
            "nodes": {"m": {"node": "maybe", "inputs": {"text": {"constant": None}}}},
            "outputs": {"result": {"node": "m", "output": "result"}},
        },
        REGISTRY,
    )
    assert graph.problems == [] and graph.run_sync().outputs == {"result": "none"}


def test_a_constant_its_types_own_validator_refuses_is_a_problem_on_its_input():
    graph = Graph.compile(
        {
            "nodes": {"n": {"node": "nonempty", "inputs": {"text": {"constant": ""}}}},
            "outputs": {"result": {"node": "n", "output": "result"}},
        },
        REGISTRY,
    )
    [problem] = graph.problems
    assert (problem.type, problem.loc) == ("invalid_value", ("nodes", "n", "inputs", "text"))
    # The message leaves out the type's own error text, since that may quote the value.
    assert "empty" not in problem.msg


def test_a_problem_of_a_refused_value_equals_what_its_own_json_reads_back():
    @node("total", title="Total", description="For a test.")
    def total(numbers: list[int]) -> int:
        return sum(numbers)

    [problem] = Graph.compile(
        {
            "nodes": {"t": {"node": "total", "inputs": {"numbers": {"constant": [1, "a"]}}}},
            "outputs": {"result": {"node": "t", "output": "result"}},
        },
        registry_of(total),
    ).problems

    assert (problem.type, problem.ctx["errors"][0]["loc"]) == ("invalid_value", [1])
    assert Problem.model_validate_json(problem.model_dump_json()) == problem


def test_a_single_value_as_the_constant_of_a_series_input_is_refused_not_wrapped_into_a_list():
    [problem] = Graph.compile(
        {
            "nodes": {"j": {"node": "join", "inputs": {"texts": {"constant": "a"}}}},
            "outputs": {"result": {"node": "j", "output": "result"}},
        },
        REGISTRY,
    ).problems
    assert (problem.type, problem.loc) == ("invalid_value", ("nodes", "j", "inputs", "texts"))
    assert problem.ctx["reason"] == "Input should be a valid array"


# -- what the graph offers -------------------------------------------------------------------------


def test_a_graph_input_has_the_title_type_and_choices_a_form_needs():
    described = Graph.compile(
        {
            "inputs": {"mode": {}},
            "nodes": {"s": {"node": "styled", "inputs": {"mode": {"graph_input": "mode"}}}},
            "outputs": {"result": {"node": "s", "output": "result"}},
        },
        REGISTRY,
    ).inputs["mode"]
    assert described.title == "Mode" and described.type == "str" and described.required is True
    assert described.choices == (Choice("a", "A"), Choice("b", "B"))


def test_graph_inputs_come_in_the_order_of_the_nodes_by_id_and_never_by_name():
    graph = Graph.compile(
        {
            "inputs": {"mode": {}, "alpha": {}, "zed": {}},
            "nodes": {
                "s": {"node": "styled", "inputs": {"mode": {"graph_input": "mode"}}},
                "u": {"node": "upper", "inputs": {"text": {"graph_input": "alpha"}}},
                "f": {"node": "fan"},
                "g": {"node": "greet", "inputs": {"text": {"graph_input": "zed"}}},
            },
            "outputs": {
                "f_result": {"node": "f", "output": "result"},
                "g_result": {"node": "g", "output": "result"},
                "s_result": {"node": "s", "output": "result"},
                "u_result": {"node": "u", "output": "result"},
            },
        },
        REGISTRY,
    )
    assert list(graph.inputs) == ["zed", "mode", "alpha"]


def _in_every_order() -> Graph[None]:
    """A graph whose outputs come in another order by name, by the record and by the ids of their nodes.

    ``a`` reads from ``z``, so ``z`` runs first. ``z`` declares its outputs as its hook gives them.
    """
    return Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {
                "a": {
                    "node": "upper",
                    "inputs": {"text": {"sources": [{"node": "z", "output": "vat"}]}},
                },
                "z": {
                    "node": "columns",
                    "inputs": {
                        "names": {"constant": ["vat", "net"]},
                        "text": {"graph_input": "text"},
                    },
                },
            },
            "outputs": {
                "after": {"node": "a", "output": "result"},
                "again": {"node": "z", "output": "net"},
                "net": {"node": "z", "output": "net"},
                "vat": {"node": "z", "output": "vat"},
            },
        },
        REGISTRY,
    )


def test_graph_outputs_come_in_the_order_of_the_nodes_and_of_each_nodes_own_outputs():
    """Two that read the same output go by name, since nothing else tells them apart."""
    graph = _in_every_order()
    run = graph.run_sync({"text": "x"})

    order = ["vat", "again", "net", "after"]
    assert list(graph.outputs) == order
    assert list(graph.describe().outputs) == order
    assert list(run.outputs) == order
    assert list(json.loads(run.outputs_to_json())) == order


def test_a_subgraph_nodes_outputs_come_in_the_order_of_its_graphs_outputs():
    inner = subgraph("box", _in_every_order().record, title="Box", description="For a test.")
    registry = NodeRegistry()
    registry.add_subregistry(REGISTRY)
    registry.add(inner)
    graph = Graph.compile(make_graph(inner), registry)
    listed = registry.describe().nodes["box"]

    order = ["vat", "again", "net", "after"]
    assert list(graph.describe().nodes["box"].outputs) == order
    assert list(listed.outputs) == order
    assert list(graph.outputs) == order


def test_the_graph_outputs_are_the_outputs_the_record_declares_and_no_other():
    graph = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {
                "w": {"node": "two", "inputs": {"text": {"graph_input": "text"}}},
                "u": {
                    "node": "upper",
                    "inputs": {"text": {"sources": [{"node": "w", "output": "zed"}]}},
                },
            },
            "outputs": {"result": {"node": "u", "output": "result"}},
        },
        REGISTRY,
    )
    assert list(graph.outputs) == ["result"] and graph.run_sync({"text": "a"}).outputs == {
        "result": "ZED A"
    }


def test_an_output_a_hook_computed_is_a_graph_output_with_its_title():
    graph = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {
                "c": {
                    "node": "columns",
                    "inputs": {
                        "names": {"constant": ["net", "vat"]},
                        "text": {"graph_input": "text"},
                    },
                }
            },
            "outputs": {
                "net": {"node": "c", "output": "net"},
                "vat": {"node": "c", "output": "vat"},
            },
        },
        REGISTRY,
    )
    assert graph.problems == [] and list(graph.outputs) == ["net", "vat"]
    assert [o.title for o in graph.describe().nodes["c"].outputs.values()] == ["Net", "Vat"]
    assert graph.run_sync({"text": "9"}).outputs == {"net": "9", "vat": "9"}


def test_a_graph_s_inputs_and_outputs_are_read_only_so_a_host_changes_neither_for_describe():
    graph = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {"g": {"node": "greet", "inputs": {"text": {"graph_input": "text"}}}},
            "outputs": {"result": {"node": "g", "output": "result"}},
        },
        REGISTRY,
    )
    with pytest.raises(TypeError):
        del graph.inputs["text"]  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        graph.outputs["extra"] = graph.outputs["result"]  # type: ignore[index]
    described = graph.describe()
    assert (list(described.inputs), list(described.outputs)) == (["text"], ["result"])
    assert dict(graph.outputs) == described.outputs and graph.inputs == described.inputs


def test_a_graph_input_and_a_graph_output_are_each_named_by_the_record():
    graph = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {"g": {"node": "greet", "inputs": {"text": {"graph_input": "text"}}}},
            "outputs": {"result": {"node": "g", "output": "result"}},
        },
        REGISTRY,
    )
    assert list(graph.inputs) == ["text"] and graph.run_sync({"text": "hi"}).outputs == {
        "result": "hi"
    }
    record = {
        "inputs": {"text": {}},
        "nodes": {
            "u": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
            "t": {
                "node": "two",
                "inputs": {"text": {"sources": [{"node": "u", "output": "result"}]}},
            },
        },
        "outputs": {
            "zed": {"node": "t", "output": "zed"},
            "alpha": {"node": "t", "output": "alpha"},
        },
    }
    assert Graph.compile(record, REGISTRY).run_sync({"text": "a"}).outputs == {
        "zed": "zed A",
        "alpha": "alpha A",
    }


def test_a_description_of_a_broken_graph_is_json_and_includes_its_problems():
    graph = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {
                "n": {"node": "nonempty", "inputs": {"text": {"constant": ""}}},
                "u": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
            },
            "outputs": {
                "n_result": {"node": "n", "output": "result"},
                "u_result": {"node": "u", "output": "result"},
            },
        },
        REGISTRY,
    )
    described = json.loads(graph.describe().model_dump_json())
    assert not graph.is_runnable
    assert [(p["type"], p["loc"]) for p in described["problems"]] == [
        ("invalid_value", ["nodes", "n", "inputs", "text"])
    ]
    assert list(described["inputs"]) == ["text"]


# -- the problems compiling reports ----------------------------------------------------------------


def test_nodes_reading_each_other_are_a_cycle_on_each_and_the_graph_does_not_run():
    graph = Graph.compile(
        {
            "nodes": {
                "a": {
                    "node": "upper",
                    "inputs": {"text": {"sources": [{"node": "b", "output": "result"}]}},
                },
                "b": {
                    "node": "tail",
                    "inputs": {"text": {"sources": [{"node": "a", "output": "result"}]}},
                },
            },
            "outputs": {},
        },
        REGISTRY,
    )
    assert [(p.type, p.loc) for p in graph.problems] == [
        ("cycle", ("nodes", "a")),
        ("cycle", ("nodes", "b")),
    ]
    assert not graph.is_runnable
    assert [p.type for p in _refused_run(graph)] == ["cycle", "cycle"]


def _refused_run(graph: Any) -> list[Problem]:
    with pytest.raises(InvalidCallError) as refused:
        graph.run_sync()
    return refused.value.problems


def test_an_unknown_node_is_one_problem_and_adds_no_inputs_or_outputs():
    graph = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {
                "x": {"node": "uper"},
                "t": {"node": "tail", "inputs": {"text": {"graph_input": "text"}}},
            },
            "outputs": {"result": {"node": "t", "output": "result"}},
        },
        registry_of(upper, tail),
    )
    [problem] = graph.problems
    assert (problem.type, problem.loc) == ("unknown_node", ("nodes", "x"))
    assert problem.ctx == {"node_id": "x", "node": "uper"}
    assert list(graph.inputs) == ["text"] and list(graph.outputs) == ["result"]


def test_a_version_the_node_does_not_have_is_a_problem_never_the_nearest_version():
    [problem] = Graph.compile(
        {"nodes": {"u": {"node": "upper", "version": 2}}, "outputs": {}},
        REGISTRY,
    ).problems
    assert (problem.type, problem.loc, problem.ctx) == (
        "unknown_version",
        ("nodes", "u"),
        {"node_id": "u", "node": "upper", "version": 2, "newest": 1},
    )


def test_a_hook_that_raises_is_a_problem_on_its_node_never_an_exception():
    [problem] = Graph.compile(
        {"nodes": {"r": {"node": "refuses"}}, "outputs": {}}, REGISTRY
    ).problems
    assert (problem.type, problem.loc, problem.ctx["error"]) == (
        "compute_hook_raised",
        ("nodes", "r"),
        "ValueError",
    )


def test_a_constant_its_type_refuses_never_reaches_a_hook_and_is_one_problem():
    # "refuses" reads its mode in a hook. Without the type check first, the hook would get a list for a str input.
    problems = Graph.compile(
        {
            "nodes": {"r": {"node": "refuses", "inputs": {"mode": {"constant": ["a", "b"]}}}},
            "outputs": {},
        },
        REGISTRY,
    ).problems
    assert [(p.type, p.loc) for p in problems] == [
        ("invalid_value", ("nodes", "r", "inputs", "mode"))
    ]


def test_a_subtype_output_fits_an_input_of_its_parent_type_and_not_the_other_way():
    assert (
        _problems(
            {
                "inputs": {"text": {}},
                "nodes": {
                    "n": {"node": "name", "inputs": {"text": {"graph_input": "text"}}},
                    "u": {
                        "node": "upper",
                        "inputs": {"text": {"sources": [{"node": "n", "output": "result"}]}},
                    },
                },
                "outputs": {"result": {"node": "u", "output": "result"}},
            }
        )
        == []
    )
    assert _problems(
        {
            "inputs": {"text": {}},
            "nodes": {
                "u": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
                "n": {
                    "node": "nonempty",
                    "inputs": {"text": {"sources": [{"node": "u", "output": "result"}]}},
                },
            },
            "outputs": {"result": {"node": "n", "output": "result"}},
        }
    ) == [
        ("type_mismatch", ("nodes", "n", "inputs", "text")),
    ]


class _Tally(TypedDict):
    n: int


class _MaybeTally(TypedDict):
    n: int | None


class _Tallies(TypedDict):
    n: list[int | None]


_T = TypeVar("_T")


def _wiring(gives: Any, takes: Any, field: str = "", returned: Any = None) -> Graph:
    """Compiles ``give``, which returns ``returned`` as a ``gives``, wired into ``take(value: takes)``.

    The edge reads the field ``field`` of the value, or the whole value if ``field`` is empty.
    """

    def give() -> gives:  # type: ignore[valid-type]
        return returned

    def take(value: takes) -> str:  # type: ignore[valid-type]
        return repr(value)

    giver = node("give", title="Give", description="For a test.")(give)
    taker = node("take", title="Take", description="For a test.")(take)
    edge = ("give.result" + (f".{field}" if field else ""), "take.value")
    return Graph.compile(make_graph(giver, taker, edges=[edge]), registry_of(giver, taker))


@pytest.mark.parametrize(
    ("gives", "takes", "field"),
    [
        (list[int | None], list[int], ""),
        (dict[str, int | None], dict[str, int], ""),
        (tuple[int | None, str], tuple[int, str], ""),
        (_Tallies, list[int], "n"),
        (Series[_MaybeTally], Series[_Tally], ""),
        (Series[_MaybeTally], Table[_Tally], ""),
        (Table[_MaybeTally], Table[_Tally], ""),
    ],
    ids=[
        "list-item",
        "dict-value",
        "tuple-item",
        "field",
        "series-row",
        "rows-into-table",
        "table",
    ],
)
def test_a_none_inside_a_value_must_be_taken_by_the_input_or_the_edge_is_a_type_mismatch(
    gives: Any, takes: Any, field: str
) -> None:
    """A node is never called for a ``None`` that is the whole value, but a ``None`` inside a value reaches it."""
    assert [(p.type, p.loc) for p in _wiring(gives, takes, field).problems] == [
        ("type_mismatch", ("nodes", "take", "inputs", "value"))
    ]


def test_a_type_variable_fed_a_list_with_none_items_binds_to_its_items_with_none():
    @node("give_maybe", title="Give maybe", description="For a test.")
    def give_maybe() -> list[int | None]:
        return [None]

    @node("same_list", title="Same list", description="For a test.")
    def same_list(values: list[_T]) -> list[_T]:
        return values

    @node("take_ints", title="Take ints", description="For a test.")
    def take_ints(values: list[int]) -> str:
        return repr(values)

    graph = Graph.compile(
        make_graph(give_maybe, same_list, take_ints),
        registry_of(give_maybe, same_list, take_ints),
    )
    assert [(p.type, p.loc) for p in graph.problems] == [
        ("type_mismatch", ("nodes", "take_ints", "inputs", "values"))
    ]


@pytest.mark.parametrize(
    ("gives", "field", "returned"),
    [(int | None, "", None), (_MaybeTally, "n", {"n": None})],
    ids=["whole", "field"],
)
def test_a_none_that_is_the_whole_value_fits_an_input_that_takes_no_none_and_the_node_isnt_called(
    gives: Any, field: str, returned: Any
) -> None:
    graph = _wiring(gives, int, field, returned)
    assert graph.problems == []
    run = graph.run_sync()
    assert (run.status, run.results["take"]) == ("complete", {"result": None})


def test_an_edge_between_two_identical_checked_types_is_not_checked_again_on_its_call():
    """The output's check already took the value, so an input of the very same type doesn't check it again."""
    checked: list[int] = []

    def count(value: int) -> int:
        checked.append(value)
        return value

    counted = Annotated[int, AfterValidator(count), Param(ge=0)]
    graph = _wiring(counted, counted, returned=3)
    assert graph.problems == []
    assert graph.run_sync().status == "complete" and checked == [3]


@pytest.mark.parametrize(
    ("gives", "takes", "message"),
    [
        (
            Series[_MaybeTally],
            Series[_Tally],
            "'give.result' gives Series[{n: int | None}], but 'take.value' takes Series[{n: int}].",
        ),
        (
            list[Literal[1, None]],
            list[Literal[1]],
            "'give.result' gives list[int | None], but 'take.value' takes list[int].",
        ),
    ],
    ids=["row-field", "literal-item"],
)
def test_a_mismatch_over_a_none_inside_a_value_names_both_types_with_their_none(
    gives: Any, takes: Any, message: str
) -> None:
    (problem,) = _wiring(gives, takes).problems
    assert problem.msg.startswith(message)


def test_a_series_of_any_an_output_hook_declares_compiles_into_a_str_input_and_a_table_input():
    into_text = Graph.compile(
        {
            "nodes": {
                "a": {"node": "anything"},
                "u": {
                    "node": "upper",
                    "inputs": {"text": {"sources": [{"node": "a", "output": "items"}]}},
                },
            },
            "outputs": {"result": {"node": "u", "output": "result"}},
        },
        REGISTRY,
    )
    assert into_text.problems == [] and into_text.run_sync().outputs == {"result": ["X", "X"]}
    assert (
        _problems(
            {
                "nodes": {
                    "a": {"node": "anything"},
                    "h": {
                        "node": "height",
                        "inputs": {"rows": {"sources": [{"node": "a", "output": "items"}]}},
                    },
                }
            }
        )
        == []
    )


def test_one_mistyped_edge_among_several_into_a_series_input_is_a_type_mismatch():
    record = {
        "inputs": {"text": {}},
        "nodes": {
            "u": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
            "f": {"node": "fan"},
            "j": {
                "node": "join",
                "inputs": {
                    "texts": {
                        "sources": [
                            {"node": "u", "output": "result"},
                            {"node": "f", "output": "result"},
                        ]
                    }
                },
            },
        },
        "outputs": {"result": {"node": "j", "output": "result"}},
    }
    assert _problems(record) == [("type_mismatch", ("nodes", "j", "inputs", "texts"))]


def test_an_edge_from_another_nodes_input_is_not_a_source():
    problems = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {
                "h": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
                "u": {
                    "node": "tail",
                    "inputs": {"text": {"sources": [{"node": "h", "output": "text"}]}},
                },
            },
            "outputs": {"result": {"node": "u", "output": "result"}},
        },
        REGISTRY,
    ).problems
    assert [(p.type, p.loc, p.ctx["source"]) for p in problems] == [
        ("unknown_output", ("nodes", "u", "inputs", "text"), "h.text")
    ]


def test_an_edge_naming_a_field_of_an_output_that_has_none_is_told_to_wire_the_whole_output():
    """The node has the output, so the message mustn't say that it has none."""
    record = {
        "nodes": {
            "a": {"node": "upper", "inputs": {"text": {"constant": "x"}}},
            "u": {
                "node": "upper",
                "inputs": {"text": {"sources": [{"node": "a", "output": "result", "field": "zz"}]}},
            },
        }
    }
    (found,) = Graph.compile(record, REGISTRY).problems
    assert (found.type, found.ctx, found.msg) == (
        "unknown_output_field",
        {"node_id": "u", "input": "text", "source": "a.result.zz", "field": "zz"},
        "'a.result.zz' reads the field 'zz', which that output's value doesn't have. "
        "Read a field its type declares, or wire the whole output.",
    )


@host_type("vault", title="Vault")
class Vault(BaseModel):
    model_config = ConfigDict(frozen=True)
    code: str
    _key: str = PrivateAttr("k")


@host_type("crate", title="Crate")
@dataclass(frozen=True)
class Crate:
    size: str
    scale: InitVar[int] = 1
    label: str = field(init=False, default="crate")


@node("give_vault", title="Give vault", description="For a test.")
def give_vault() -> Vault:
    return Vault(code="c")


@node("give_crate", title="Give crate", description="For a test.")
def give_crate() -> Crate:
    return Crate(size="s")


@pytest.mark.parametrize(
    ("source", "field", "fields"),
    [
        ("give_vault", "_key", ["code"]),
        ("give_crate", "scale", ["size", "label"]),
    ],
    ids=["private attribute", "InitVar"],
)
def test_an_edge_reads_only_a_field_the_class_declares(source, field, fields):
    """A model's private attribute and a dataclass's ``InitVar`` aren't fields of a value, so an edge to one is
    ``unknown_output_field``. A dataclass's ``field(init=False)`` is one, since every value has it."""
    registry = registry_of(give_vault, give_crate, upper)

    def edge_to(name: str) -> GraphRecord:
        return GraphRecord.model_validate(
            {
                "nodes": {
                    "g": {"node": source},
                    "u": {
                        "node": "upper",
                        "inputs": {
                            "text": {"sources": [{"node": "g", "output": "result", "field": name}]}
                        },
                    },
                },
                "outputs": {"result": {"node": "u", "output": "result"}},
            }
        )

    (found,) = Graph.compile(edge_to(field), registry).problems
    assert (found.type, found.loc) == ("unknown_output_field", ("nodes", "u", "inputs", "text"))
    assert [Graph.compile(edge_to(name), registry).problems for name in fields] == [
        [] for _ in fields
    ]


def test_a_broken_edge_is_one_problem_not_repeated_on_the_nodes_downstream():
    record = {
        "inputs": {"text": {}},
        "nodes": {
            "a": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
            "b": {
                "node": "upper",
                "inputs": {"text": {"sources": [{"node": "a", "output": "nope"}]}},
            },
            "c": {
                "node": "tail",
                "inputs": {"text": {"sources": [{"node": "b", "output": "result"}]}},
            },
        },
        "outputs": {"result": {"node": "c", "output": "result"}},
    }
    assert _problems(record) == [("unknown_output", ("nodes", "b", "inputs", "text"))]


def test_an_edge_from_a_node_that_did_not_compile_is_not_reported_again():
    unknown = {
        "nodes": {
            "x": {"node": "gone"},
            "u": {
                "node": "upper",
                "inputs": {"text": {"sources": [{"node": "x", "output": "result"}]}},
            },
        },
        "outputs": {"result": {"node": "u", "output": "result"}},
    }
    assert _problems(unknown) == [("unknown_node", ("nodes", "x"))]


# -- what a caller gives ---------------------------------------------------------------------------


def test_a_run_takes_the_inputs_as_one_mapping_and_refuses_a_name_it_does_not_offer():
    graph = Graph.compile(
        {
            "inputs": {"a_text": {}, "b_text": {}, "mode": {}},
            "nodes": {
                "a": {"node": "upper", "inputs": {"text": {"graph_input": "a_text"}}},
                "b": {"node": "tail", "inputs": {"text": {"graph_input": "b_text"}}},
                "s": {"node": "styled", "inputs": {"mode": {"graph_input": "mode"}}},
            },
            "outputs": {
                "a_result": {"node": "a", "output": "result"},
                "b_result": {"node": "b", "output": "result"},
                "s_result": {"node": "s", "output": "result"},
            },
        },
        REGISTRY,
    )
    assert Run(graph, inputs={"a_text": "x", "b_text": "y", "mode": "b"}).resume_sync().outputs == {
        "a_result": "X",
        "b_result": "y.",
        "s_result": "b",
    }
    assert _refused(graph, {"a_text": "x", "b_text": "y", "mode": "b", "c_text": "z"}) == [
        ("unknown_graph_input", ("inputs", "c_text"))
    ]


def test_making_a_run_checks_its_inputs_and_calls_no_node_and_refuses_what_is_no_graph():
    called: list[str] = []

    @node("echo")
    def echo(text: str) -> str:
        called.append(text)
        return text

    graph = Graph.compile(make_graph(echo), registry_of(echo))
    run = Run(graph, {"text": "a"}, max_items=3)
    assert (run.status, run.max_items, dict(run.inputs)) == ("ready", 3, {"text": "a"})
    assert called == [] and run.resume_sync().outputs == graph.run_sync({"text": "a"}).outputs

    with pytest.raises(InvalidCallError) as swapped:
        Run({"text": "a"}, graph)  # type: ignore[arg-type]
    (problem,) = swapped.value.problems
    assert (problem.type, problem.loc, problem.ctx["function"]) == (
        "invalid_argument",
        ("graph",),
        "Run",
    )


@pytest.mark.parametrize("given", ["hi", None, ["text"]])
def test_inputs_that_are_not_a_mapping_are_the_same_refusal_on_every_call_that_takes_them(
    given: Any,
):
    graph = Graph.compile(make_graph(upper), REGISTRY)
    done = graph.run_sync({"text": "a"})
    calls = [graph.run_sync, graph.estimate_sync, partial(Run, graph), done.again_sync]
    calls.append(lambda inputs: list(graph.values_of(str, inputs=inputs)))
    for call in calls[: 4 if given is None else 5]:  # values_of takes None as no inputs
        with pytest.raises(InvalidCallError) as refused:
            call(given)
        (problem,) = refused.value.problems
        assert (problem.type, problem.loc) == ("invalid_argument", ("inputs",))
        assert [(e["type"], e["ctx"]) for e in problem.ctx["errors"]] == [
            ("is_instance_of", {"class": "Mapping"})
        ]


def test_a_graph_input_named_max_items_is_given_to_its_node_while_the_keyword_max_items_limits_the_run():
    registry = NodeRegistry()

    @registry.node("words", title="Words", description="For a test.")
    def words(text: str, max_items: str) -> Series[str]:
        return [f"{word}/{max_items}" for word in text.split()]

    @registry.node("shout", title="Shout", description="For a test.")
    def shout(word: str) -> str:
        return word.upper()

    graph = Graph.compile(
        make_graph(words, shout, inputs={"max_items": "words.max_items"}), registry
    )
    assert graph.run_sync({"text": "a b", "max_items": "m"}, max_items=5).outputs == {
        "result": ["A/M", "B/M"]
    }
    stopped = graph.run_sync({"text": "a b c", "max_items": "m"}, max_items=2)
    assert (stopped.status, stopped.cause and stopped.cause.type) == ("stopped", "item_limit")
    assert stopped.inputs["max_items"] == "m"


@pytest.mark.parametrize("name", ["context", "timeout", "previous", "max_items"])
def test_a_graph_input_named_like_a_setting_of_the_call_is_given_to_its_node(name: str):
    registry = NodeRegistry()

    @registry.node("echo", title="Echo", description="For a test.")
    def echo(text: str, value: str) -> str:
        return f"{text}:{value}"

    graph = Graph.compile(make_graph(echo, inputs={name: "echo.value"}), registry)
    first = graph.run_sync({"text": "t", name: "given"})
    assert first.outputs == {"result": "t:given"}
    assert first.again_sync({name: "again"}).outputs == {"result": "t:again"}
    assert Run(graph, {"text": "t", name: "given"}, previous=first).resume_sync().outputs == {
        "result": "t:given"
    }


def test_two_inputs_naming_one_graph_input_with_different_types_is_graph_input_used_two_ways():
    a = {"node": "upper", "inputs": {"text": {"graph_input": "x"}}}
    b = {"node": "both_ints", "inputs": {"a": {"graph_input": "x"}, "b": {"constant": 1}}}
    graph = Graph.compile({"inputs": {"x": {}}, "nodes": {"a": a, "b": b}}, REGISTRY)
    [problem] = graph.problems
    assert (problem.type, problem.loc[1], problem.ctx["graph_input"]) == (
        "graph_input_used_two_ways",
        "b",
        "x",
    )
    assert not graph.is_runnable


def _taking(node_id, hint):
    """Returns a node with one input, ``n``, whose type hint is ``hint``."""

    def count(n):
        return n

    count.__annotations__ = {"n": hint, "return": int}
    return node(node_id, title=node_id, description="For a test.")(count)


def _one_graph_input_feeding(a_hint, b_hint, defaults=None):
    """Returns a graph where one graph input, ``x``, feeds two nodes.

    It feeds ``a.n``, whose type hint is ``a_hint``, and ``b.n``, whose type hint is ``b_hint``. ``defaults`` are
    the record's defaults, keyed ``"a.n"`` or ``"b.n"``.
    """
    a, b = _taking("a", a_hint), _taking("b", b_hint)
    record = make_graph(
        a,
        b,
        edges=[],
        defaults=defaults or {},
        inputs={"x": ["a.n", "b.n"]},
        outputs={"a": "a.result", "b": "b.result"},
    )
    return Graph.compile(record, registry_of(a, b))


@pytest.mark.parametrize(
    ("a_hint", "b_hint"),
    [
        (int, Annotated[int, Param()]),
        (int, Annotated[int, Param(title=None)]),
        (Annotated[int, Param()], int),
        (Annotated[int, Ge(0)], Annotated[int, Param(ge=0)]),
    ],
    ids=["empty param", "param of defaults", "param first", "a limit by annotated types"],
)
def test_two_inputs_of_one_graph_input_written_differently_but_meaning_the_same_agree(
    a_hint, b_hint
):
    graph = _one_graph_input_feeding(a_hint, b_hint)
    assert graph.problems == []
    assert (
        graph.inputs
        == _one_graph_input_feeding(a_hint, a_hint).inputs
        == _one_graph_input_feeding(b_hint, b_hint).inputs
    )
    assert graph.run_sync({"x": 3}).outputs == {"a": 3, "b": 3}


def test_two_inputs_of_one_graph_input_with_one_length_written_by_constr_and_by_param_agree():
    """``constr(min_length=1)`` writes a ``StringConstraints``, whose length is ``Param(min_length=1)``."""
    graph = _one_graph_input_feeding(constr(min_length=1), Annotated[str, Param(min_length=1)])
    assert graph.problems == []


@pytest.mark.parametrize("given_on", ["a.n", "b.n"])
def test_the_record_default_on_one_of_two_inputs_written_differently_is_the_graph_inputs(given_on):
    graph = _one_graph_input_feeding(int, Annotated[int, Param()], defaults={given_on: 5})
    assert graph.problems == []
    assert graph.inputs["x"].default == 5
    assert graph.run_sync().outputs == {"a": 5, "b": 5}


@pytest.mark.parametrize(
    ("a_hint", "b_hint"),
    [
        (int, str),
        (float, Annotated[int, Param(ge=0)] | str),
        (Annotated[int, Param(ge=0)], Annotated[int, Param(le=9)]),
        (Literal["a", "b"], Literal["b", "c"]),
        (Annotated[int, Param(choices=[1])], Annotated[int, Param(choices=[1, 2])]),
        # Both lambdas have one qualified name, so a description writes them alike. Only the type tells them apart.
        (
            Annotated[int, AfterValidator(lambda v: v)],
            Annotated[int, AfterValidator(lambda v: -v)],
        ),
    ],
    ids=["type", "one-of-two", "limits", "literals", "choices", "validator"],
)
@pytest.mark.parametrize("turned", [False, True])
def test_two_inputs_of_one_graph_input_that_each_refuse_values_of_the_other_are_used_two_ways(
    a_hint, b_hint, turned
):
    hints = (b_hint, a_hint) if turned else (a_hint, b_hint)
    graph = _one_graph_input_feeding(*hints)
    [problem] = graph.problems
    assert (problem.type, problem.loc, problem.ctx["graph_input"]) == (
        "graph_input_used_two_ways",
        ("nodes", "b", "inputs", "n"),
        "x",
    )
    sources = {name: node.inputs["n"].source.mode for name, node in graph.describe().nodes.items()}
    assert sources == {"a": "graph_input", "b": "missing"}


@pytest.mark.parametrize(
    ("narrower", "wider"),
    [
        (int, Any),
        (int, int | None),
        (int, int | str),
        (Annotated[int, Param(ge=0)], int),
        (Annotated[int, Param(choices=[1, 2])], int),
        (Literal["a"], Literal["a", "b"]),
        (Literal["a", "b"], str),
        (Series[int], Any),
    ],
    ids=["any", "none", "union", "limit", "choices", "fewer", "literal", "series"],
)
def test_a_graph_input_has_the_narrowest_type_of_the_inputs_it_feeds_whichever_comes_first(
    narrower, wider
):
    alone = _one_graph_input_feeding(narrower, narrower).inputs
    for hints in ((narrower, wider), (wider, narrower)):
        graph = _one_graph_input_feeding(*hints)
        assert graph.problems == []
        assert graph.inputs == alone


def test_a_default_of_a_graph_input_is_read_by_the_narrowest_type_of_the_inputs_that_take_it():
    limited = Annotated[int, Param(ge=0)]
    graph = _one_graph_input_feeding(int, limited, defaults={"a.n": -1})
    assert [(p.type, p.loc) for p in graph.problems] == [
        ("graph_input_default_invalid", ("inputs", "x"))
    ]


def test_a_type_that_comes_last_can_be_the_one_that_two_others_agree_on():
    """``ge=0`` and ``le=9`` don't agree, but both take a 3."""
    nodes = [
        _taking("a", Annotated[int, Param(ge=0)]),
        _taking("b", Annotated[int, Param(le=9)]),
        _taking("c", Literal[3]),
    ]
    names = ["a", "b", "c"]
    record = make_graph(
        *nodes,
        edges=[],
        inputs={"x": [f"{name}.n" for name in names]},
        outputs={name: f"{name}.result" for name in names},
    )
    graph = Graph.compile(record, registry_of(*nodes))
    assert graph.problems == []
    assert graph.run_sync({"x": 3}).outputs == {"a": 3, "b": 3, "c": 3}


def test_each_input_that_does_not_fit_is_told_in_its_place_among_the_problems_of_its_node():
    @node("two", title="Two", description="For a test.")
    def two(first: int, x: str, y: str, last: int) -> int:
        return 1

    whole = _taking("whole", int)
    given = {"graph_input": "n"}
    inputs = {"first": {"constant": "no"}, "x": given, "y": given, "last": {"constant": "no"}}
    graph = Graph.compile(
        {
            "inputs": {"n": {}},
            "nodes": {
                "a": {"node": "whole", "inputs": {"n": given}},
                "b": {"node": "two", "inputs": {**inputs, "gone": {"constant": 1}}},
                "c": {"node": "whole"},
            },
        },
        registry_of(whole, two),
    )
    assert [(p.type, p.loc) for p in graph.problems] == [
        ("invalid_value", ("nodes", "b", "inputs", "first")),
        ("invalid_value", ("nodes", "b", "inputs", "last")),
        ("unknown_input", ("nodes", "b", "inputs", "gone")),
        ("graph_input_used_two_ways", ("nodes", "b", "inputs", "x")),
        ("graph_input_used_two_ways", ("nodes", "b", "inputs", "y")),
        ("input_has_no_value", ("nodes", "c", "inputs", "n")),
    ]


@pytest.mark.parametrize(
    ("a_hint", "b_hint", "shown"),
    [
        (int, Annotated[int, Param(widget=Textarea())], None),
        (
            Annotated[int, Param(widget=Textarea())],
            Annotated[int, Param(widget=Textarea())],
            "textarea",
        ),
        (Annotated[int, Param(widget=Textarea())], Annotated[int, Param(ge=0)], None),
        (int, Annotated[int, Param(ge=0, widget=Textarea())], "textarea"),
    ],
    ids=["one", "both", "of the wider", "of the narrower"],
)
def test_a_graph_input_shows_the_widget_that_the_inputs_of_its_type_agree_on(a_hint, b_hint, shown):
    """A widget never stops a graph from compiling."""
    graph = _one_graph_input_feeding(a_hint, b_hint)
    assert graph.problems == []
    widget = graph.inputs["x"].widget
    assert (widget and widget["type"]) == shown


@pytest.mark.parametrize(
    ("a_hint", "b_hint", "shown"),
    [
        (
            Annotated[int, Param(title="Count")],
            Annotated[int, Param(title="Count")],
            ("Count", None),
        ),
        (int, Annotated[int, Param(title="Count")], (None, None)),
        (Annotated[int, Param(title="Count")], Annotated[int, Param(title="Total")], (None, None)),
        (
            Annotated[int, Param(description="How many.")],
            Annotated[int, Param(title="Count", description="How many.")],
            (None, "How many."),
        ),
    ],
    ids=["one-title", "a-title-and-none", "two-titles", "one-description"],
)
def test_two_inputs_of_one_graph_input_with_other_labels_agree_and_it_shows_only_what_they_agree_on(
    a_hint, b_hint, shown
):
    """A title or a description never stops a graph from compiling. The graph input shows the one both inputs
    give, and none where they differ, so an editor shows its name."""
    graph = _one_graph_input_feeding(a_hint, b_hint)

    assert graph.problems == []
    assert (graph.inputs["x"].title, graph.inputs["x"].description) == shown


def test_a_run_refuses_every_problem_at_once():
    graph = Graph.compile(
        {
            "inputs": {"mode": {}},
            "nodes": {
                "s": {"node": "styled", "inputs": {"mode": {"graph_input": "mode"}}},
                "u": {"node": "upper", "inputs": {"text": {"constant": "fixed"}}},
            },
            "outputs": {
                "s_result": {"node": "s", "output": "result"},
                "u_result": {"node": "u", "output": "result"},
            },
        },
        REGISTRY,
    )
    assert list(graph.inputs) == ["mode"]
    with pytest.raises(InvalidCallError) as refused:
        Run(graph, {"mode": 5, "text": "a fixed input is not offered", "typo": "x"})
    found = sorted((p.type, p.loc) for p in refused.value.problems)
    assert found == [
        ("invalid_input", ("inputs", "mode")),
        ("unknown_graph_input", ("inputs", "text")),
        ("unknown_graph_input", ("inputs", "typo")),
    ]
    assert [p.msg for p in refused.value.problems if p.type == "unknown_graph_input"] == [
        f"The graph has no input '{name}'. Use the name of one of its inputs, or declare '{name}' under the graph's "
        "inputs and name it as the graph_input of the node's input that takes it."
        for name in ("text", "typo")
    ]


def test_an_input_left_at_its_default_can_be_given_by_doing_what_the_refusal_says():
    """``make_graph`` leaves out an input with a default. The refusal names both changes to the record, in its JSON, so a
    person who only has the graph over HTTP can make them."""

    @node("mark")
    def mark(line: str, sign: str = "!") -> str:
        return line + sign

    registry = registry_of(mark)
    record = make_graph(mark).model_dump(mode="json", exclude_unset=True)
    given = {"line": "a", "sign": "?"}
    with pytest.raises(InvalidCallError) as refused:
        Graph.compile(record, registry).run_sync(given)
    (problem,) = refused.value.problems
    assert (
        "declare 'sign' under the graph's inputs and name it as the graph_input of the node's input"
        in problem.msg
    )

    record["inputs"]["sign"] = {}
    record["nodes"]["mark"]["inputs"]["sign"] = {"graph_input": "sign"}

    assert Graph.compile(record, registry).run_sync(given).outputs == {"result": "a?"}


def test_a_table_graph_input_given_one_record_or_a_wrong_key_inside_is_refused_as_its_value_not_as_its_name():
    class Name(TypedDict):
        name: str

    @node("count-names", title="Count names", description="For a test.")
    def count_names(names: Table[Name]) -> int:
        return names.height

    graph = Graph.compile(make_graph(count_names), registry_of(count_names))

    def refused(value: Any) -> list[tuple[str, tuple[str | int, ...], str]]:
        with pytest.raises(InvalidCallError) as error:
            graph.run_sync({"names": value})
        return [(p.type, p.loc, p.ctx["reason"]) for p in error.value.problems]

    assert refused({"name": "Ida"}) == [
        (
            "invalid_input",
            ("inputs", "names"),
            'a table must be a list with one object per row, or an object with its columns, as {"columns": [{"name", "type", "values"}]}; in Python it may be a polars.DataFrame too',
        )
    ]
    assert [problem[:2] for problem in refused({"columns": [], "rows": 1})] == [
        ("invalid_input", ("inputs", "names"))
    ]
    assert graph.run_sync({"names": [{"name": "Ida"}]}).outputs == {"result": 1}


# -- subgraphs -------------------------------------------------------------------------------


def test_a_subgraph_node_offers_its_inner_graph_input_and_output_as_its_own():
    assert enrich.title == "Enrich"
    graph = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {"e": {"node": "enrich", "inputs": {"text": {"graph_input": "text"}}}},
            "outputs": {"result": {"node": "e", "output": "result"}},
        },
        REGISTRY,
    )
    assert (
        graph.problems == []
        and list(graph.inputs) == ["text"]
        and graph.inputs["text"].title is None
    )
    run = graph.run_sync({"text": "hi"})
    assert (
        list(graph.outputs) == ["result"]
        and run.outputs == {"result": "HI."}
        and run.results["e"] == {"result": "HI."}
    )


def test_a_subgraph_node_given_nothing_keeps_its_inner_defaults_and_runs_once():
    graph = Graph.compile(
        {
            "nodes": {"d": {"node": "defaulted"}},
            "outputs": {"result": {"node": "d", "output": "result"}},
        },
        REGISTRY,
    )
    assert (
        graph.problems == []
        and graph.inputs == {}
        and {k: v.loops_over for k, v in graph.describe().nodes.items()} == {"d": None}
    )
    assert graph.run_sync().outputs == {"result": "inside"}


def test_a_graph_input_on_a_subgraph_node_is_required_unless_the_record_gives_it_a_default():
    """The subgraph's own default for the input doesn't count.

    Only the outer record can give the graph input a default.
    """
    assert (
        Graph.compile(
            {
                "inputs": {"text": {}},
                "nodes": {"d": {"node": "defaulted", "inputs": {"text": {"graph_input": "text"}}}},
                "outputs": {"result": {"node": "d", "output": "result"}},
            },
            REGISTRY,
        )
        .inputs["text"]
        .required
        is True
    )
    assert (
        Graph.compile(
            {
                "inputs": {"text": {"default": "x"}},
                "nodes": {
                    "d": {
                        "node": "defaulted",
                        "inputs": {"text": {"graph_input": "text"}},
                    }
                },
                "outputs": {"result": {"node": "d", "output": "result"}},
            },
            REGISTRY,
        )
        .inputs["text"]
        .required
        is False
    )
    assert (
        Graph.compile(
            {
                "inputs": {"text": {}},
                "nodes": {"e": {"node": "enrich", "inputs": {"text": {"graph_input": "text"}}}},
                "outputs": {"result": {"node": "e", "output": "result"}},
            },
            REGISTRY,
        )
        .inputs["text"]
        .required
        is True
    )


def test_a_subgraph_inside_a_subgraph_is_one_node_from_outside():
    run = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {"t": {"node": "top", "inputs": {"text": {"graph_input": "text"}}}},
            "outputs": {"result": {"node": "t", "output": "result"}},
        },
        REGISTRY,
    ).run_sync({"text": "hi"})
    assert run.outputs == run.results["t"] == {"result": "HI"}
    assert list(run.graph.describe().nodes) == ["t"]


def test_renaming_an_inner_node_keeps_the_subgraphs_input_and_output_names():
    renamed = subgraph(
        "enrich",
        GraphRecord.model_validate(
            {
                "inputs": {"text": {}},
                "nodes": {
                    "shout": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
                    "end": {
                        "node": "tail",
                        "inputs": {"text": {"sources": [{"node": "shout", "output": "result"}]}},
                    },
                },
                "outputs": {"result": {"node": "end", "output": "result"}},
            }
        ),
        title="Enrich",
        description="For a test.",
    )
    record = {
        "inputs": {"text": {}},
        "nodes": {
            "g": {"node": "greet", "inputs": {"text": {"graph_input": "text"}}},
            "e": {
                "node": "enrich",
                "inputs": {"text": {"sources": [{"node": "g", "output": "result"}]}},
            },
        },
        "outputs": {"result": {"node": "e", "output": "result"}},
    }
    for definition in (enrich, renamed):
        graph = Graph.compile(record, registry_of(greet, upper, tail, definition))
        assert graph.problems == [] and graph.run_sync({"text": "hi"}).outputs == {"result": "HI."}


def test_a_constant_for_an_input_the_subgraph_does_not_offer_is_unknown_input():
    named_like_an_output = Graph.compile(
        {
            "nodes": {
                "e": {
                    "node": "enrich",
                    "inputs": {"text": {"constant": "a"}, "result": {"constant": "b"}},
                }
            },
            "outputs": {"result": {"node": "e", "output": "result"}},
        },
        REGISTRY,
    ).problems
    assert [(p.type, p.loc) for p in named_like_an_output] == [
        ("unknown_input", ("nodes", "e", "inputs", "result"))
    ]
    with pytest.raises(InvalidCallError) as by_inner_source:
        Graph.compile(
            json.dumps(
                {"nodes": {"e": {"node": "enrich", "inputs": {"upper.text": {"constant": "a"}}}}}
            ),
            REGISTRY,
        )
    assert [(p.type, p.loc) for p in by_inner_source.value.problems] == [
        ("not_a_name", ("nodes", "e", "inputs", "upper.text", "[key]"))
    ]


def test_a_table_returned_inside_a_subgraph_is_offered_whole_as_one_value():
    graph = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {
                "t": {"node": "team", "inputs": {"text": {"graph_input": "text"}}},
                "p": {
                    "node": "each-person",
                    "inputs": {"table": {"sources": [{"node": "t", "output": "result"}]}},
                },
                "u": {
                    "node": "upper",
                    "inputs": {
                        "text": {"sources": [{"node": "p", "output": "result", "field": "email"}]}
                    },
                },
            },
            "outputs": {"result": {"node": "u", "output": "result"}},
        },
        REGISTRY,
    )
    assert graph.problems == []
    assert graph.run_sync({"text": "name,email\nIda,ida@a.dk\nBo,bo@b.dk\n"}).outputs == {
        "result": ["IDA@A.DK", "BO@B.DK"]
    }


def test_a_subgraph_offers_its_inner_inputs_and_the_registry_shows_it_is_deprecated():
    graph = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {"w": {"node": "wrapped", "inputs": {"text": {"graph_input": "text"}}}},
            "outputs": {"result": {"node": "w", "output": "result"}},
        },
        REGISTRY,
    )
    assert list(graph.inputs) == ["text"] and graph.run_sync({"text": "a"}).outputs == {
        "result": "A"
    }
    assert REGISTRY.describe().nodes["wrapped"].deprecated == "Gone"


@node("pair", title="Pair", description="For a test.")
def pair(a: str, b: str) -> str:
    return a + b


def _hint_for(formula: str) -> dict[str, Any]:
    return {name: float for name in formula.split()}


@node("formula", title="Formula", description="For a test.", compute_added_inputs=_hint_for)
def formula(formula: str, **values: float) -> float:
    return sum(values.values())


gone_inside = subgraph(
    "gone_inside",
    GraphRecord.model_validate({"nodes": {"x": {"node": "gone"}}, "outputs": {}}),
    title="Gone inside",
    description="For a test.",
)
invalid_inside = subgraph(
    "invalid_inside",
    GraphRecord.model_validate(
        {
            "nodes": {"n": {"node": "nonempty", "inputs": {"text": {"constant": ""}}}},
            "outputs": {"result": {"node": "n", "output": "result"}},
        }
    ),
    title="Invalid inside",
    description="For a test.",
)
unfed_inside = subgraph(
    "unfed_inside",
    GraphRecord.model_validate(
        {
            "inputs": {"text": {}},
            "nodes": {
                "upper": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
                "pair": {
                    "node": "pair",
                    "inputs": {"a": {"sources": [{"node": "upper", "output": "result"}]}},
                },
            },
            "outputs": {"result": {"node": "pair", "output": "result"}},
        }
    ),
    title="Unfed inside",
    description="For a test.",
)
BROKEN = registry_of(upper, pair, nonempty, formula, gone_inside, invalid_inside, unfed_inside)


def test_a_hook_is_not_called_without_a_required_input_and_the_problem_says_it_needs_a_constant():
    graph = Graph.compile({"nodes": {"f": {"node": "formula"}}, "outputs": {}}, BROKEN)
    assert [(p.type, p.loc) for p in graph.problems] == [
        ("input_has_no_value_constant_only", ("nodes", "f", "inputs", "formula"))
    ]
    given = Graph.compile(
        {
            "inputs": {"a": {}, "b": {}},
            "nodes": {
                "f": {
                    "node": "formula",
                    "inputs": {
                        "formula": {"constant": "a b"},
                        "a": {"graph_input": "a"},
                        "b": {"graph_input": "b"},
                    },
                }
            },
            "outputs": {"result": {"node": "f", "output": "result"}},
        },
        BROKEN,
    )
    assert given.problems == [] and list(given.inputs) == ["a", "b"]


def test_an_input_a_hook_reads_is_a_constant_of_the_graph_never_a_graph_input():
    """A hook works out the outputs once, for every run of the graph.

    So the input it reads has to come from the graph record, never from the caller.
    """

    def outputs(mode: str) -> dict[str, Any]:
        return {"a": int} if mode == "a" else {"b": str}

    @node("by-mode", title="By mode", description="For a test.", compute_outputs=outputs)
    def by_mode(mode: str = "a") -> dict[str, Any]:
        return {"a": 1} if mode == "a" else {"b": "x"}

    registry = registry_of(by_mode)
    graph = Graph.compile(
        {"nodes": {"m": {"node": "by-mode"}}, "outputs": {"a": {"node": "m", "output": "a"}}},
        registry,
    )
    assert graph.problems == [] and graph.inputs == {} and graph.run_sync().outputs == {"a": 1}
    with pytest.raises(InvalidCallError):
        graph.run_sync({"mode": "b"})

    [problem] = Graph.compile(
        {
            "inputs": {"mode": {"default": "b"}},
            "nodes": {
                "m": {
                    "node": "by-mode",
                    "inputs": {"mode": {"graph_input": "mode"}},
                }
            },
        },
        registry,
    ).problems
    assert (problem.type, problem.loc) == (
        "input_takes_only_a_constant",
        ("nodes", "m", "inputs", "mode"),
    )
    assert (
        Graph.compile({"nodes": {"f": {"node": "formula"}}, "outputs": {}}, BROKEN).problems[0].type
        == "input_has_no_value_constant_only"
    )


def test_an_invalid_constant_inside_a_subgraph_makes_the_outer_graph_not_runnable():
    graph = Graph.compile(
        {"nodes": {"i": {"node": "invalid_inside"}}, "outputs": {}},
        BROKEN,
    )
    assert [(p.type, p.loc) for p in graph.problems] == [("subgraph_has_problems", ("nodes", "i"))]
    with pytest.raises(InvalidCallError):
        graph.run_sync()


def test_a_subgraph_whose_inner_node_has_a_required_input_with_no_entry_is_input_has_no_value():
    [problem] = Graph.compile(unfed_inside.graph, BROKEN).problems
    assert (problem.type, problem.loc) == ("input_has_no_value", ("nodes", "pair", "inputs", "b"))


def test_a_constant_on_a_broken_subgraph_node_adds_no_second_problem():
    graph = Graph.compile(
        {
            "nodes": {"g": {"node": "gone_inside", "inputs": {"text": {"constant": "x"}}}},
            "outputs": {},
        },
        BROKEN,
    )
    assert [(p.type, p.loc) for p in graph.problems] == [("subgraph_has_problems", ("nodes", "g"))]


@node("both_halves", title="Both halves", description="For a test.")
def both_halves(a: str, b: str) -> str:
    return a + b


def _taken(formula: str) -> dict[str, Any]:
    return {"formula": float}


@node("taken", title="Taken", description="For a test.", compute_added_inputs=_taken)
def taken(formula: str = "", **values: float) -> float:
    return 0.0


def _refuses_bad(mode: str) -> dict[str, Any]:
    if mode == "bad":
        raise ValueError("Not that mode.")
    return {"result": str}


@node("refuses_bad", title="Refuses bad", description="For a test.", compute_outputs=_refuses_bad)
def refuses_bad(mode: str = "ok") -> dict[str, Any]:
    return {"result": mode}


halves = subgraph(
    "halves",
    GraphRecord.model_validate(
        {
            "inputs": {"x_text": {}, "y_text": {}},
            "nodes": {
                "x": {"node": "upper", "inputs": {"text": {"graph_input": "x_text"}}},
                "y": {"node": "upper", "inputs": {"text": {"graph_input": "y_text"}}},
                "b": {
                    "node": "both_halves",
                    "inputs": {
                        "a": {"sources": [{"node": "x", "output": "result"}]},
                        "b": {"sources": [{"node": "y", "output": "result"}]},
                    },
                },
            },
            "outputs": {"result": {"node": "b", "output": "result"}},
        }
    ),
    title="Halves",
    description="For a test.",
)
picky = subgraph(
    "picky",
    make_graph(refuses_bad, outputs={"result": "refuses_bad.result"}),
    title="Picky",
    description="For a test.",
)
OUTSIDE = registry_of(upper, tail, refuses_bad, both_halves, taken, enrich, halves, picky)


def test_describe_lists_every_node_of_a_half_broken_graph_and_which_definitions_were_found():
    graph = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {
                "a": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
                "b": {
                    "node": "upper",
                    "inputs": {"text": {"sources": [{"node": "a", "output": "nope"}]}},
                },
                "c": {
                    "node": "tail",
                    "inputs": {"text": {"sources": [{"node": "b", "output": "result"}]}},
                },
                "x": {"node": "gone"},
            },
            "outputs": {"result": {"node": "c", "output": "result"}},
        },
        REGISTRY,
    )
    described_nodes = json.loads(graph.describe().model_dump_json())["nodes"]
    assert list(described_nodes) == ["a", "b", "c", "x"]
    assert {node_id: d["found"] for node_id, d in described_nodes.items()} == {
        "a": True,
        "b": True,
        "c": True,
        "x": False,
    }


def test_describe_gives_each_node_the_deprecated_text_of_the_version_its_record_names():
    """A saved graph keeps the version it names, so an editor reads that version's notice, not the newest's. A
    version or node the registry doesn't have has none."""

    @node("shout", title="Shout", description="For a test.", deprecated="Old")
    def shout_v1(text: str) -> str:
        return text

    @node("shout", title="Shout", description="For a test.", replaces=shout_v1)
    def shout(text: str) -> str:
        return text

    registry = registry_of(shout)
    graph = Graph.compile(
        {
            "nodes": {
                "old": {"node": "shout", "version": 1, "inputs": {"text": {"constant": "a"}}},
                "new": {"node": "shout", "version": 2, "inputs": {"text": {"constant": "a"}}},
                "none": {"node": "shout", "version": 3},
                "gone": {"node": "gone"},
            },
        },
        registry,
    )
    described = graph.describe().nodes
    assert {node_id: d.deprecated for node_id, d in described.items()} == {
        "gone": None,
        "new": None,
        "none": None,
        "old": "Old",
    }
    assert json.loads(graph.describe().model_dump_json())["nodes"]["old"]["deprecated"] == "Old"


def test_a_deprecated_release_of_a_subgraph_shows_it_is_deprecated_even_when_it_no_longer_compiles():
    """An old release of an embedded graph is the one most likely to break as the nodes around it move on, and it
    is then that the editor most needs to say a newer release exists."""
    gone_since = make_graph(registry_of(upper, tail)["tail"])
    release_1 = subgraph(
        "flow",
        gone_since,
        title="Flow",
        description="For a test.",
        deprecated="Newer",
    )
    release_2 = subgraph(
        "flow", make_graph(upper), title="Flow", description="For a test.", replaces=release_1
    )
    registry = registry_of(upper, release_2)
    graph = Graph.compile(
        {"nodes": {"f": {"node": "flow", "version": 1}, "g": {"node": "flow", "version": 2}}},
        registry,
    )

    old, new = graph.describe().nodes["f"], graph.describe().nodes["g"]
    assert (old.found, old.deprecated) == (False, "Newer")
    assert (new.found, new.deprecated) == (True, None)


def test_described_nodes_come_in_the_order_a_run_counts_them():
    """So a host shows a graph and its progress side by side without sorting either."""
    graph = Graph.compile(
        {
            "nodes": {
                "a-last": {
                    "node": "upper",
                    "inputs": {"text": {"sources": [{"node": "m-loud", "output": "result"}]}},
                },
                "m-loud": {
                    "node": "upper",
                    "inputs": {"text": {"sources": [{"node": "z-first", "output": "result"}]}},
                },
                "z-first": {"node": "upper", "inputs": {"text": {"constant": "x"}}},
            },
        },
        REGISTRY,
    )

    described = graph.describe()
    assert list(described.nodes) == ["z-first", "m-loud", "a-last"]
    assert list(described.nodes) == list(graph.run_sync().progress.nodes)
    assert list(json.loads(described.model_dump_json())["nodes"]) == list(described.nodes)


def test_a_node_that_did_not_compile_is_described_in_its_place():
    graph = Graph.compile(
        {
            "nodes": {
                "a-last": {
                    "node": "upper",
                    "inputs": {"text": {"sources": [{"node": "m-gone", "output": "result"}]}},
                },
                "m-gone": {
                    "node": "nobody",
                    "inputs": {"text": {"sources": [{"node": "z-first", "output": "result"}]}},
                },
                "z-first": {"node": "upper", "inputs": {"text": {"constant": "x"}}},
            },
        },
        REGISTRY,
    )

    nodes = graph.describe().nodes
    assert list(nodes) == ["z-first", "m-gone", "a-last"]
    assert [each.found for each in nodes.values()] == [True, False, True]


def test_a_deprecated_node_inside_a_subgraph_shows_when_the_subgraphs_own_record_is_described():
    """``describe()`` lists the nodes of the graph it is called on, and a subgraph node is one node there. Its own
    ``deprecated`` is that of its release, and the nodes inside are described with its record."""

    @node("old", title="Old", description="For a test.", deprecated="Old")
    def old(text: str) -> str:
        return text

    inner = make_graph(old, defaults={"old.text": "a"})
    flow = subgraph("flow", inner, title="Flow", description="For a test.")
    registry = registry_of(old, flow)

    outer = Graph.compile(make_graph(flow), registry)
    assert [(d.node, d.deprecated) for d in outer.describe().nodes.values()] == [("flow", None)]
    inside = Graph.compile(registry["flow"].graph, registry).describe().nodes
    assert [d.deprecated for d in inside.values()] == ["Old"]


def _described(
    graph: Any, node_id: str
) -> tuple[
    bool, Source | GraphInputEntry | SubgraphSource | None, dict[str, str], list[str], list[str]
]:
    """Returns what ``describe()`` tells an editor about one node.

    That is five things: whether its definition was found, which loop it is in, where each input gets its value,
    its outputs, and its problems.
    """
    described = graph.describe().nodes[node_id]
    return (
        described.found,
        described.loops_over,
        {i.port.name: i.source.mode for i in described.inputs.values()},
        list(described.outputs),
        [p.type for p in graph.problems if node_id in p.loc],
    )


def test_a_node_with_a_refused_edge_is_described_with_its_inputs_and_so_is_each_node_downstream():
    """A refused edge doesn't stop the rest of the graph from being described.

    The node with the problem keeps its inputs and outputs, with the refused input marked missing. The nodes after
    it are compiled as drawn: with ``u.text`` refused, ``u`` and ``t`` are in no loop, so ``j.texts`` is given one
    value and has a problem of its own.
    """
    graph = Graph.compile(
        {
            "nodes": {
                "f": {"node": "fan"},
                "u": {
                    "node": "upper",
                    "inputs": {"text": {"sources": [{"node": "f", "output": "result"}]}},
                },
                "t": {
                    "node": "tail",
                    "inputs": {"text": {"sources": [{"node": "u", "output": "result"}]}},
                },
                "j": {
                    "node": "join",
                    "inputs": {"texts": {"sources": [{"node": "t", "output": "result"}]}},
                },
            },
            "outputs": {"result": {"node": "j", "output": "result"}},
        },
        REGISTRY,
    )
    assert [(p.type, p.loc) for p in graph.problems] == [
        ("type_mismatch", ("nodes", "u", "inputs", "text")),
        ("type_mismatch_series_given_one_value", ("nodes", "j", "inputs", "texts")),
    ]  # u falls out of fan's loop, so as drawn j is given one value
    assert _described(graph, "u") == (
        True,
        None,
        {"text": "missing"},
        ["result"],
        ["type_mismatch"],
    )
    assert _described(graph, "t") == (True, None, {"text": "one_value"}, ["result"], [])
    assert _described(graph, "j") == (
        True,
        None,
        {"texts": "missing"},
        ["result"],
        ["type_mismatch_series_given_one_value"],
    )
    assert graph.describe().nodes["f"].found and not graph.is_runnable
    with pytest.raises(InvalidCallError) as refused:
        graph.run_sync()
    assert [p.type for p in refused.value.problems] == [
        "type_mismatch",
        "type_mismatch_series_given_one_value",
    ]


def test_the_nodes_on_a_cycle_and_a_node_downstream_are_described_with_their_inputs():
    graph = Graph.compile(
        {
            "nodes": {
                "c": {
                    "node": "tail",
                    "inputs": {"text": {"sources": [{"node": "b", "output": "result"}]}},
                },
                "a": {
                    "node": "upper",
                    "inputs": {"text": {"sources": [{"node": "b", "output": "result"}]}},
                },
                "b": {
                    "node": "upper",
                    "inputs": {"text": {"sources": [{"node": "a", "output": "result"}]}},
                },
            },
            "outputs": {"result": {"node": "c", "output": "result"}},
        },
        REGISTRY,
    )
    assert [(p.type, p.loc) for p in graph.problems] == [
        ("cycle", ("nodes", "a")),
        ("cycle", ("nodes", "b")),
    ]
    assert _described(graph, "a") == (
        True,
        None,
        {"text": "missing"},
        ["result"],
        ["cycle"],
    )  # The edge that closes the cycle gives it no value.
    assert _described(graph, "b") == (True, None, {"text": "one_value"}, ["result"], ["cycle"])
    assert _described(graph, "c") == (True, None, {"text": "one_value"}, ["result"], [])


def test_an_input_looping_over_a_series_not_nested_with_the_others_is_marked_missing_and_the_node_described():
    graph = Graph.compile(
        {
            "nodes": {
                "x": {"node": "fan"},
                "y": {"node": "fan"},
                "b": {
                    "node": "both_ints",
                    "inputs": {
                        "a": {"sources": [{"node": "x", "output": "result"}]},
                        "b": {"sources": [{"node": "y", "output": "result"}]},
                    },
                },
                "t": {
                    "node": "tail",
                    "inputs": {"text": {"sources": [{"node": "b", "output": "result"}]}},
                },
            },
            "outputs": {"result": {"node": "t", "output": "result"}},
        },
        REGISTRY,
    )
    assert [(p.type, p.loc) for p in graph.problems] == [("series_not_nested", ("nodes", "b"))]
    assert _described(graph, "b") == (
        True,
        Source("x", "result"),
        {"a": "item", "b": "missing"},
        ["result"],
        ["series_not_nested"],
    )
    assert _described(graph, "t") == (True, Source("x", "result"), {"text": "item"}, ["result"], [])


def test_a_node_not_found_or_whose_hook_failed_has_no_inputs_or_outputs_and_the_nodes_downstream_keep_theirs():
    graph = Graph.compile(
        {
            "nodes": {
                "gone": {"node": "gone"},
                "old": {"node": "upper", "version": 9},
                "r": {"node": "refuses", "inputs": {"mode": {"constant": "bad"}}},
                "u": {
                    "node": "upper",
                    "inputs": {"text": {"sources": [{"node": "gone", "output": "result"}]}},
                },
                "t": {
                    "node": "tail",
                    "inputs": {"text": {"sources": [{"node": "old", "output": "result"}]}},
                },
                "v": {
                    "node": "upper",
                    "inputs": {"text": {"sources": [{"node": "r", "output": "result"}]}},
                },
            },
            "outputs": {
                "t_result": {"node": "t", "output": "result"},
                "u_result": {"node": "u", "output": "result"},
                "v_result": {"node": "v", "output": "result"},
            },
        },
        REGISTRY,
    )
    assert [(p.type, p.loc) for p in graph.problems] == [
        ("unknown_node", ("nodes", "gone")),
        ("unknown_version", ("nodes", "old")),
        ("compute_hook_raised", ("nodes", "r")),
    ]
    for unknown in ("gone", "old", "r"):
        assert _described(graph, unknown)[:4] == (False, None, {}, [])
    for downstream in ("u", "t", "v"):
        assert _described(graph, downstream) == (True, None, {"text": "missing"}, ["result"], [])


def test_an_input_a_hook_adds_under_a_name_the_node_declares_is_the_hooks_failure():
    [problem] = Graph.compile(
        {
            "nodes": {"d": {"node": "taken", "inputs": {"formula": {"constant": "x"}}}},
            "outputs": {},
        },
        OUTSIDE,
    ).problems
    assert (problem.type, problem.loc, problem.ctx["errors"][0]["type"]) == (
        "compute_hook_returned_invalid",
        ("nodes", "d"),
        "added_input_exists",
    )


def test_a_wrong_source_on_a_subgraph_node_is_unknown_output_or_unknown_input_on_it():
    def found(record: dict[str, Any]) -> list[tuple[str, tuple[Any, ...]]]:
        return [(p.type, p.loc) for p in Graph.compile(record, OUTSIDE).problems]

    def record(e_inputs: dict[str, Any], u_inputs: dict[str, Any]) -> dict[str, Any]:
        return {
            "nodes": {
                "e": {"node": "enrich", "inputs": e_inputs},
                "u": {"node": "upper", "inputs": u_inputs},
            }
        }

    assert found(
        record(
            {"text": {"constant": "a"}}, {"text": {"sources": [{"node": "e", "output": "nope"}]}}
        )
    ) == [("unknown_output", ("nodes", "u", "inputs", "text"))]
    assert found(
        record(
            {"text": {"constant": "a"}}, {"text": {"sources": [{"node": "e", "output": "tail"}]}}
        )
    ) == [("unknown_output", ("nodes", "u", "inputs", "text"))]
    assert found(
        record(
            {"text": {"constant": "a"}, "tail": {"sources": [{"node": "u", "output": "result"}]}},
            {"text": {"constant": "a"}},
        )
    ) == [("unknown_input", ("nodes", "e", "inputs", "tail"))]


@pytest.mark.parametrize(
    "ctx", [{"tables": [1, 2]}, {"source": "e/report.pdf", "node_id": "anything"}]
)
def test_an_inner_nodes_error_is_reported_at_its_node_path_with_the_ctx_its_author_wrote(ctx):
    @node("unreadable", title="Unreadable", description="For a test.")
    def unreadable(text: str) -> str:
        raise NodeError("The document could not be read.", type="unreadable", ctx=ctx)

    sub = subgraph("e", make_graph(unreadable), title="E", description="For a test.")
    run = Graph.compile(make_graph(sub), registry_of(unreadable, sub)).run_sync({"text": "hi"})

    assert (run.status, run.cause.msg) == ("failed", "The document could not be read.")
    assert (run.cause.type, run.cause.loc, run.cause.ctx) == (
        "unreadable",
        ("e", "unreadable"),
        ctx,
    )


def test_an_outer_edge_cannot_read_an_inner_node_by_its_node_path():
    with pytest.raises(InvalidCallError) as refused:
        Graph.compile(
            json.dumps(
                {
                    "nodes": {
                        "e": {"node": "enrich"},
                        "u": {
                            "node": "upper",
                            "inputs": {
                                "text": {"sources": [{"node": "e/upper", "output": "result"}]}
                            },
                        },
                    }
                }
            ),
            OUTSIDE,
        )
    [problem] = refused.value.problems
    assert (problem.type, problem.loc) == (
        "not_a_name",
        ("nodes", "u", "inputs", "text", "sources", 0, "node"),
    )


def test_an_edge_from_a_missing_node_into_a_subgraph_node_is_a_problem_at_the_input_it_offers():
    [problem] = Graph.compile(
        {
            "nodes": {
                "e": {
                    "node": "enrich",
                    "inputs": {"text": {"sources": [{"node": "ghost", "output": "result"}]}},
                }
            },
            "outputs": {"result": {"node": "e", "output": "result"}},
        },
        OUTSIDE,
    ).problems
    assert (problem.type, problem.loc, problem.ctx["missing"]) == (
        "unknown_source_node",
        ("nodes", "e", "inputs", "text"),
        "ghost",
    )
    assert problem.ctx["source"] == "ghost.result"


def test_an_inner_input_a_hook_reads_is_not_offered_so_a_constant_for_it_on_the_subgraph_node_is_unknown_input():
    assert (
        Graph.compile(
            {
                "nodes": {"p": {"node": "picky"}},
                "outputs": {"result": {"node": "p", "output": "result"}},
            },
            OUTSIDE,
        ).inputs
        == {}
    )
    [problem] = Graph.compile(
        {
            "nodes": {"p": {"node": "picky", "inputs": {"mode": {"constant": "bad"}}}},
            "outputs": {"result": {"node": "p", "output": "result"}},
        },
        OUTSIDE,
    ).problems
    assert (problem.type, problem.loc) == ("unknown_input", ("nodes", "p", "inputs", "mode"))


def test_a_subgraph_nodes_inputs_are_given_by_the_graph_inputs_the_outer_record_names():
    graph = Graph.compile(
        {
            "inputs": {"e_text": {}, "u_text": {}},
            "nodes": {
                "e": {"node": "enrich", "inputs": {"text": {"graph_input": "e_text"}}},
                "u": {"node": "upper", "inputs": {"text": {"graph_input": "u_text"}}},
            },
            "outputs": {
                "e_result": {"node": "e", "output": "result"},
                "u_result": {"node": "u", "output": "result"},
            },
        },
        OUTSIDE,
    )
    assert list(graph.inputs) == ["e_text", "u_text"]
    assert graph.run_sync({"e_text": "hi", "u_text": "yo"}).outputs == {
        "e_result": "HI.",
        "u_result": "YO",
    }


def test_a_subgraphs_inputs_are_the_graph_inputs_its_record_names():
    assert [f.name for f in OUTSIDE.describe().nodes["halves"].inputs.values()] == [
        "x_text",
        "y_text",
    ]
    graph = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {
                "s": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
                "c": {
                    "node": "halves",
                    "inputs": {
                        "y_text": {"constant": "b"},
                        "x_text": {"sources": [{"node": "s", "output": "result"}]},
                    },
                },
            },
            "outputs": {"result": {"node": "c", "output": "result"}},
        },
        OUTSIDE,
    )
    assert (
        graph.problems == []
        and list(graph.inputs) == ["text"]
        and graph.run_sync({"text": "a"}).outputs == {"result": "AB"}
    )


def test_a_subgraph_whose_two_inner_inputs_name_one_graph_input_takes_one_value_that_feeds_both():
    both = subgraph(
        "both",
        GraphRecord.model_validate(
            {
                "inputs": {"text": {}},
                "nodes": {
                    "x": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
                    "y": {"node": "tail", "inputs": {"text": {"graph_input": "text"}}},
                    "b": {
                        "node": "both_halves",
                        "inputs": {
                            "a": {"sources": [{"node": "x", "output": "result"}]},
                            "b": {"sources": [{"node": "y", "output": "result"}]},
                        },
                    },
                },
                "outputs": {"result": {"node": "b", "output": "result"}},
            }
        ),
        title="Both",
        description="For a test.",
    )
    registry = registry_of(upper, tail, both_halves, both)
    assert [f.name for f in registry.describe().nodes["both"].inputs.values()] == ["text"]
    graph = Graph.compile(
        make_graph(
            upper, both, edges=[("upper.result", "both.text")], outputs={"result": "both.result"}
        ),
        registry,
    )
    assert (
        graph.problems == []
        and list(graph.inputs) == ["text"]
        and graph.run_sync({"text": "a"}).outputs == {"result": "AA."}
    )


def test_a_set_given_for_a_series_input_is_refused_as_it_has_no_order():
    from conductor import make_graph, node

    @node("send", title="Send", description="For a test.")
    def send(contacts: Series[str]) -> str:
        return ",".join(contacts)

    registry = registry_of(send)
    graph = Graph.compile(make_graph(send), registry)
    with pytest.raises(InvalidCallError) as refused:
        graph.run_sync({"contacts": {"b", "a"}})
    assert "a set has no order" in refused.value.problems[0].msg
    assert graph.run_sync({"contacts": ["b", "a"]}).outputs == {"result": "b,a"}


def _nested_forty_deep() -> tuple[Any, str]:
    """Returns a registry of forty nested subgraphs, and the id of the outermost one.

    Each subgraph has one node, the subgraph before it.
    """
    from conductor import NodeRegistry

    registry = NodeRegistry()

    @registry.node("upper", title="Upper", description="For a test.")
    def upper(text: str) -> str:
        return text.upper()

    inner = "upper"
    for depth in range(40):
        registry.add(
            subgraph(
                f"nest-{depth}",
                GraphRecord.model_validate(
                    {
                        "inputs": {"text": {}},
                        "nodes": {
                            "n": {"node": inner, "inputs": {"text": {"graph_input": "text"}}}
                        },
                        "outputs": {"result": {"node": "n", "output": "result"}},
                    }
                ),
                title=f"Nest {depth}",
                description="For a test.",
            )
        )
        inner = f"nest-{depth}"
    return registry, inner


def test_subgraphs_nested_forty_deep_run_as_the_one_function_node_inside_them():
    registry, outermost = _nested_forty_deep()
    record = {
        "inputs": {"text": {}},
        "nodes": {"top": {"node": outermost, "inputs": {"text": {"graph_input": "text"}}}},
        "outputs": {"result": {"node": "top", "output": "result"}},
    }
    assert Graph.compile(record, registry).run_sync({"text": "z"}).outputs == {"result": "Z"}


def test_describe_lists_the_graphs_problems_once_and_says_which_node_did_not_compile():
    graph = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {
                "u": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
                "x": {"node": "uper"},
            },
            "outputs": {"result": {"node": "u", "output": "result"}},
        },
        REGISTRY,
    )
    described = graph.describe()
    assert [problem.type for problem in described.problems] == ["unknown_node"]
    assert described.problems == graph.problems and "x" in graph.problems[0].loc
    assert {node_id: node.found for node_id, node in described.nodes.items()} == {
        "u": True,
        "x": False,
    }
    assert "problems" not in described.model_dump(mode="json")["nodes"]["x"]


def test_a_type_mismatch_into_a_series_says_the_series_it_reads():
    from conductor import Series, make_graph, node

    @node("words", title="Words", description="For a test.")
    def words(text: str) -> Series[str]:
        return text.split()

    @node("count", title="Count", description="For a test.")
    def count(flags: Series[bool]) -> int:
        return sum(flags)

    registry = registry_of(words, count)
    (problem,) = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {
                "w": {"node": "words", "inputs": {"text": {"graph_input": "text"}}},
                "c": {
                    "node": "count",
                    "inputs": {"flags": {"sources": [{"node": "w", "output": "result"}]}},
                },
            },
            "outputs": {"result": {"node": "c", "output": "result"}},
        },
        registry,
    ).problems
    assert (problem.type, problem.ctx["got"], problem.ctx["expected"]) == (
        "type_mismatch",
        "Series[str]",
        "Series[bool]",
    )
    assert [p.type for p in Graph.compile(make_graph(words, count), registry).problems] == [
        "type_mismatch"
    ]


def test_a_series_wired_into_a_list_input_says_to_declare_the_input_a_series_and_that_fix_compiles():
    """A ``Series`` into ``list[str]`` gives one item per call, which is no list, and ``Series[str]`` collects it.

    A ``Series`` of items the list doesn't take stays a plain ``type_mismatch``, since declaring the input a
    ``Series`` wouldn't fix it.
    """
    from conductor import Series, make_graph, node

    @node("words", title="Words", description="For a test.")
    def words(text: str) -> Series[str]:
        return text.split()

    @node("glue", title="Glue", description="For a test.")
    def glue(parts: list[str]) -> str:
        return " ".join(parts)

    @node("glue", title="Glue", description="For a test.")
    def glue_series(parts: Series[str]) -> str:
        return " ".join(parts)

    @node("total", title="Total", description="For a test.")
    def total(numbers: list[int]) -> int:
        return sum(numbers)

    (problem,) = Graph.compile(make_graph(words, glue), registry_of(words, glue)).problems
    assert (problem.type, problem.loc, problem.ctx) == (
        "type_mismatch_series_into_list",
        ("nodes", "glue", "inputs", "parts"),
        {
            "node_id": "glue",
            "input": "parts",
            "source": "words.result",
            "got": "Series[str]",
            "expected": "list[str]",
            "item": "str",
        },
    )
    assert problem.msg == (
        "'words.result' gives Series[str], but 'glue.parts' takes list[str]. To take every item as one list, "
        "declare the input Series[str] in place of list[str]."
    )
    fixed = Graph.compile(make_graph(words, glue_series), registry_of(words, glue_series))
    assert fixed.run_sync({"text": "a b"}).outputs == {"result": "a b"}
    assert [
        p.type for p in Graph.compile(make_graph(words, total), registry_of(words, total)).problems
    ] == ["type_mismatch"]


def test_a_constant_default_or_edge_on_a_subgraph_node_replaces_the_inner_default():
    from conductor import make_graph, node

    @node("upper", title="Upper", description="For a test.")
    def upper(text: str) -> str:
        return text.upper()

    @node("hello", title="Hello", description="For a test.")
    def hello() -> str:
        return "hi"

    registry = registry_of(
        upper,
        hello,
        subgraph(
            "shout",
            make_graph(upper, defaults={"upper.text": "inner"}),
            title="Shout",
            description="For a test.",
        ),
    )
    shout = registry["shout"]
    assert Graph.compile(make_graph(shout), registry).run_sync().outputs == {"result": "INNER"}
    with_constant = Graph.compile(make_graph(shout, constants={"shout.text": "outer"}), registry)
    assert with_constant.problems == [] and with_constant.run_sync().outputs == {"result": "OUTER"}
    defaulted = Graph.compile(make_graph(shout, defaults={"shout.text": "outer"}), registry)
    assert defaulted.problems == [] and defaulted.run_sync().outputs == {"result": "OUTER"}
    fed = Graph.compile(make_graph(hello, shout, edges=[("hello.result", "shout.text")]), registry)
    assert fed.problems == [] and fed.run_sync().outputs == {"result": "HI"}


def test_a_bool_output_into_a_float_input_is_a_type_mismatch_and_a_union_is_named_by_its_members():
    from conductor import node

    @host_type("Text", title="Text")
    class Text(str):
        pass

    @node("flag", title="Flag", description="For a test.")
    def flag() -> bool:
        return True

    @node("maybe", title="Maybe", description="For a test.")
    def maybe() -> Text | None:
        return None

    @node("double", title="Double", description="For a test.")
    def double(x: float) -> float:
        return x * 2

    registry = registry_of(flag, maybe, double)
    for source, got in (("flag", "bool"), ("maybe", "Text | None")):
        (problem,) = Graph.compile(
            {
                "nodes": {
                    "s": {"node": source},
                    "d": {
                        "node": "double",
                        "inputs": {"x": {"sources": [{"node": "s", "output": "result"}]}},
                    },
                }
            },
            registry,
        ).problems
        assert (problem.type, problem.ctx["got"]) == ("type_mismatch", got)


def test_a_graph_input_has_its_field_and_writes_as_json():
    import json

    from conductor import PortDescription, make_graph, node

    @node("u", title="U", description="For a test.")
    def u(t: str, n: int = 1) -> str:
        return t

    registry = registry_of(u)
    graph = Graph.compile(make_graph(u, defaults={"u.n": 1}), registry)
    assert (
        isinstance(graph.inputs["t"], PortDescription) and graph.describe().inputs == graph.inputs
    )
    assert {
        name: json.loads(i.model_dump_json()).get("default", "no default")
        for name, i in graph.inputs.items()
    } == {"t": "no default", "n": 1}
    assert (graph.inputs["t"].name, graph.inputs["t"].required) == ("t", True)


def test_a_bool_as_a_constant_or_a_graph_input_is_refused_for_a_float_input():
    from conductor import node

    @node("double", title="Double", description="For a test.")
    def double(x: float) -> float:
        return x * 2

    registry = registry_of(double)
    (problem,) = Graph.compile(
        {
            "nodes": {"d": {"node": "double", "inputs": {"x": {"constant": True}}}},
            "outputs": {"result": {"node": "d", "output": "result"}},
        },
        registry,
    ).problems
    assert (problem.type, problem.ctx["reason"]) == (
        "invalid_value",
        "a yes or no is not a number",
    )
    with pytest.raises(InvalidCallError) as refused:
        Graph.compile(
            {
                "inputs": {"x": {}},
                "nodes": {"d": {"node": "double", "inputs": {"x": {"graph_input": "x"}}}},
                "outputs": {"result": {"node": "d", "output": "result"}},
            },
            registry,
        ).run_sync({"x": True})
    assert refused.value.problems[0].type == "invalid_input"
    assert Graph.compile(
        {
            "inputs": {"x": {}},
            "nodes": {"d": {"node": "double", "inputs": {"x": {"graph_input": "x"}}}},
            "outputs": {"result": {"node": "d", "output": "result"}},
        },
        registry,
    ).run_sync({"x": 2}).outputs == {"result": 4.0}


def test_a_table_wired_into_a_series_input_is_a_type_mismatch_naming_table():
    import polars as pl
    from conductor import Series, Table, node

    @node("sheet", title="Sheet", description="For a test.")
    def sheet() -> Table:
        return pl.DataFrame({"a": [1]})

    @node("count", title="Count", description="For a test.")
    def count(items: Series[int]) -> int:
        return len(items)

    registry = registry_of(sheet, count)
    (problem,) = Graph.compile(
        {
            "nodes": {
                "s": {"node": "sheet"},
                "c": {
                    "node": "count",
                    "inputs": {"items": {"sources": [{"node": "s", "output": "result"}]}},
                },
            },
            "outputs": {"result": {"node": "c", "output": "result"}},
        },
        registry,
    ).problems
    assert (problem.ctx["got"], problem.ctx["expected"]) == ("Table", "Series[int]")


def test_a_bool_is_refused_for_a_hosts_number_type_that_accepts_int():
    from conductor import Ask, NodeRegistry, make_graph

    @host_type("number", title="Number", accepts=[int])
    class Number(float):
        pass

    registry = NodeRegistry(types=[Number, bool])

    @registry.node("yes", title="Yes", description="For a test.")
    def yes(value: bool = True) -> bool:
        return value

    @registry.node("half", title="Half", description="For a test.")
    def half(value: Number) -> Number:
        return Number(value / 2)

    @registry.node("ask_number", title="Ask number", description="For a test.", asks=True)
    def ask_number() -> Number:
        raise Ask("How many?")

    accepted_as = {t.id: t.accepted_as for t in registry.describe().types.values()}
    assert "number" not in accepted_as["bool"] and "number" in accepted_as["number"]
    mistyped = {
        "inputs": {"value": {}},
        "nodes": {
            "yes": {"node": "yes", "inputs": {"value": {"graph_input": "value"}}},
            "half": {
                "node": "half",
                "inputs": {"value": {"sources": [{"node": "yes", "output": "result"}]}},
            },
        },
        "outputs": {"result": {"node": "half", "output": "result"}},
    }
    assert [p.type for p in Graph.compile(mistyped, registry).problems] == ["type_mismatch"]
    (problem,) = Graph.compile(
        {
            "nodes": {"h": {"node": "half", "inputs": {"value": {"constant": True}}}},
            "outputs": {"result": {"node": "h", "output": "result"}},
        },
        registry,
    ).problems
    assert problem.type == "invalid_value"
    with pytest.raises(InvalidCallError):
        Graph.compile(make_graph(half), registry).run_sync({"value": True})
    waiting = Graph.compile(make_graph(ask_number), registry).run_sync()
    with pytest.raises(InvalidCallError):
        waiting.answer(waiting.waiting[0], True)


def test_a_graph_is_compiled_once_and_freed_without_the_cycle_collector() -> None:
    """Compiling calls each node's hook once, and a graph nothing refers to any more is freed right away."""
    import gc
    import weakref

    hook_calls: list[str] = []

    def result_is_text() -> dict[str, Any]:
        hook_calls.append("called")
        return {"result": str}

    @node("upper", title="Upper", description="For a test.", compute_outputs=result_is_text)
    def upper(text: str) -> dict[str, Any]:
        return {"result": text.upper()}

    registry = registry_of(upper)
    gc.disable()
    try:
        graph = Graph.compile(
            {
                "inputs": {"text": {"default": "a"}},
                "nodes": {
                    "u": {
                        "node": "upper",
                        "inputs": {"text": {"graph_input": "text"}},
                    }
                },
                "outputs": {"result": {"node": "u", "output": "result"}},
            },
            registry,
        )
        graph_ref = weakref.ref(graph)
        del graph
        assert hook_calls == ["called"]
        assert graph_ref() is None
    finally:
        gc.enable()


def _wait_for_conductors_threads() -> None:
    """A run is handed over just before its threads end, and they hold it until then."""
    for thread in threading.enumerate():
        if thread.name.startswith("conductor-"):
            thread.join(10)


@pytest.mark.parametrize("how", ["def", "async, plainly", "async, awaited"])
@pytest.mark.parametrize("ran", ["once", "per item", "again per item"])
def test_a_run_keeps_its_graph_and_both_are_freed_without_the_cycle_collector(
    ran: str, how: str
) -> None:
    import gc
    import weakref

    @node("words", title="Words", description="For a test.")
    def words(text: str) -> Series[str]:
        return text.split()

    @node("upper", title="Upper", description="For a test.")
    def upper(text: str) -> str:
        return text.upper()

    @node("join", title="Join", description="For a test.")
    def join(texts: Series[str]) -> str:
        return "+".join(texts)

    @node("upper")
    async def async_upper(text: str) -> str:
        return text.upper()

    called = upper if how == "def" else async_upper
    registry = registry_of(words, called, join)
    gc.collect()
    gc.disable()
    try:
        graph = Graph.compile(
            make_graph(called) if ran == "once" else make_graph(words, called, join), registry
        )
        run = (
            asyncio.run(graph.run({"text": "a b"}))
            if how == "async, awaited"
            else graph.run_sync({"text": "a b"})
        )
        if ran == "again per item":
            run = (
                asyncio.run(run.again({"text": "c"}))
                if how == "async, awaited"
                else run.again_sync({"text": "c"})
            )
        assert run.graph is graph
        _wait_for_conductors_threads()
        refs = [weakref.ref(graph), weakref.ref(run)]
        del graph, run
        assert [ref() for ref in refs] == [None, None]
    finally:
        gc.enable()


def test_a_typed_dict_output_is_a_record_and_an_edge_may_name_one_of_its_fields():
    class Contact(TypedDict):
        name: str

    @node("contact", title="Contact", description="For a test.")
    def contact() -> Contact:
        return {"name": "Bo"}

    described = contact.describe().outputs["result"]
    assert (described.type, list(described.json_schema["properties"])) == ("{name: str}", ["name"])
    graph = Graph.compile(
        make_graph(contact, upper, edges=[("contact.result.name", "upper.text")]),
        registry_of(contact, upper),
    )
    assert graph.problems == [] and graph.run_sync().outputs == {"result": "BO"}


def _named_inputs(names: list[str] = []) -> dict[str, Any]:  # noqa: B006
    return {name: str for name in names}


@node("adds", title="Adds", description="For a test.", compute_added_inputs=_named_inputs)
def adds(names: list[str] = [], **values: Any) -> str:  # noqa: B006
    return ",".join(f"{k}={v}" for k, v in values.items())


def test_a_subgraph_offers_the_inputs_and_outputs_its_inner_hooks_add():
    added = GraphRecord.model_validate(
        {
            "inputs": {"who": {}},
            "nodes": {
                "a": {
                    "node": "adds",
                    "inputs": {"names": {"constant": ["who"]}, "who": {"graph_input": "who"}},
                }
            },
            "outputs": {"result": {"node": "a", "output": "result"}},
        }
    )
    computed = GraphRecord.model_validate(
        {
            "inputs": {"text": {}},
            "nodes": {
                "c": {
                    "node": "columns",
                    "inputs": {"names": {"constant": ["x", "y"]}, "text": {"graph_input": "text"}},
                }
            },
            "outputs": {"x": {"node": "c", "output": "x"}, "y": {"node": "c", "output": "y"}},
        }
    )
    registry = registry_of(
        adds,
        columns,
        subgraph("box_in", added, title="Box in", description="For a test."),
        subgraph("box_out", computed, title="Box out", description="For a test."),
    )
    assert list(Graph.compile(added, registry).inputs) == ["who"]
    graph = Graph.compile(
        {
            "inputs": {"who": {}},
            "nodes": {"b": {"node": "box_in", "inputs": {"who": {"graph_input": "who"}}}},
            "outputs": {"result": {"node": "b", "output": "result"}},
        },
        registry,
    )
    assert (
        graph.problems == []
        and list(graph.inputs) == ["who"]
        and graph.run_sync({"who": "x"}).outputs == {"result": "who=x"}
    )
    graph = Graph.compile(
        {
            "inputs": {"text": {}},
            "nodes": {"b": {"node": "box_out", "inputs": {"text": {"graph_input": "text"}}}},
            "outputs": {"x": {"node": "b", "output": "x"}, "y": {"node": "b", "output": "y"}},
        },
        registry,
    )
    assert list(graph.outputs) == ["x", "y"] and graph.run_sync({"text": "hi"}).outputs == {
        "x": "hi",
        "y": "hi",
    }


@pytest.mark.parametrize(
    ("give", "function", "argument", "named"),
    [
        (
            lambda graph: Graph.compile(graph.record, [upper]),
            "Graph.compile",
            "registry",
            "NodeRegistry",
        ),
        (
            lambda graph: Graph.compile(graph.record, NodeRegistry),
            "Graph.compile",
            "registry",
            "NodeRegistry",
        ),
        (lambda graph: Run.from_json("{}", REGISTRY), "Run.from_json", "graph", "Graph"),
        (
            lambda graph: graph.run_sync({"text": "a"}, previous=graph),
            "Run",
            "previous",
            "Run",
        ),
        (lambda graph: check_registry([upper]), "check_registry", "registry", "NodeRegistry"),
        (lambda graph: emitted([upper]).__enter__(), "emitted", "registry", "NodeRegistry"),
    ],
)
def test_an_argument_that_is_another_object_than_the_one_it_takes_is_named(
    give: Any, function: str, argument: str, named: str
):
    graph = Graph.compile(make_graph(upper), REGISTRY)

    with pytest.raises(InvalidCallError) as refused:
        give(graph)

    (problem,) = refused.value.problems
    assert (problem.type, problem.loc) == ("invalid_argument", (argument,))
    assert problem.ctx["function"] == function
    assert [(e["type"], e["ctx"]) for e in problem.ctx["errors"]] == [
        ("is_instance_of", {"class": named})
    ]


def test_a_hosts_own_model_with_a_graph_in_it_is_refused_with_nothing_of_conductors_own_in_the_ctx():
    """As a FastAPI route with a graph in its body refuses it, with pydantic's errors as they are."""

    class Body(BaseModel):
        graph: GraphRecord
        size: Annotated[int, Param(choices=[1, 2])]
        rows: Table[_BodyRow]

    record = {"nodes": {"a": {"node": "upper", "inputs": {"text": {"sources": []}}}}}
    with pytest.raises(ValidationError) as refused:
        Body.model_validate({"graph": record, "size": 3, "rows": [{}]})

    given = {error["type"]: error.get("ctx") for error in refused.value.errors()}
    assert given["no_sources"] is None
    assert given["not_a_choice"] == {"expected": "1 or 2"}
    assert "conductor" not in refused.value.json(include_input=False, include_url=False)


class _BodyRow(TypedDict):
    name: str
