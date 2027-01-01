"""``graph.values_of(cls)`` yields every value of a host's class that a compiled graph sets, with its place.

A host finds its own types in a stored graph with it, such as references to its documents. It reads the values as
compiling typed them: node constants, a hook's added inputs, graph-input defaults, and the same in every subgraph.
"""

from dataclasses import dataclass
from typing import Any

import pytest
from conductor import Graph, InvalidCallError, host_type, node, subgraph
from pydantic import BaseModel, ConfigDict

from tests.test_core.nodes import registry_of


@host_type("values-of-document", title="Document")
class Document(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: str


@host_type("values-of-folder", title="Folder")
class Folder(BaseModel):
    model_config = ConfigDict(frozen=True)
    name: str
    documents: dict[str, tuple[Document, ...]]


@host_type("values-of-shelf", title="Shelf")
@dataclass(frozen=True)
class Shelf:
    folders: list[Folder]


@node("read", title="Read", description="Reads a document.")
def read(document: Document) -> str:
    return document.id


@node("read-shelf", title="Read shelf", description="Reads every document on a shelf.")
def read_shelf(shelf: Shelf, extra: list[Document]) -> int:
    return len(extra)


def _documents(count: int) -> dict[str, type]:
    return {f"document_{n}": Document for n in range(1, count + 1)}


@node(
    "read-several",
    title="Read several",
    description="Reads a number of documents.",
    compute_added_inputs=_documents,
)
def read_several(count: int, **documents: Document) -> int:
    return len(documents)


@node("keep", title="Keep", description="Gives its value back.")
def keep[T](value: T) -> T:
    return value


def _doc(id: str) -> dict[str, str]:
    return {"id": id}


def _reading(document: dict[str, Any], *, default: dict[str, str] | None = None) -> dict[str, Any]:
    """A record whose node ``r`` reads ``document``, and whose node ``p`` reads the graph input ``picked``."""
    picked = {} if default is None else {"default": default}
    return {
        "inputs": {"picked": picked},
        "nodes": {
            "r": {"node": "read", "inputs": {"document": {"constant": document}}},
            "p": {"node": "read", "inputs": {"document": {"graph_input": "picked"}}},
        },
        "outputs": {"a": {"node": "r", "output": "result"}, "b": {"node": "p", "output": "result"}},
    }


def _found(graph: Graph[Any], **inputs: Any) -> list[tuple[tuple[str, ...], str]]:
    found = graph.values_of(Document, inputs=inputs) if inputs else graph.values_of(Document)
    return [(loc, document.id) for loc, document in found]


REGISTRY = registry_of(read, read_shelf, read_several, keep)


def test_a_node_constant_and_a_graph_input_default_are_found_where_problems_would_name_them():
    graph = Graph.compile(_reading(_doc("a"), default=_doc("b")), REGISTRY)

    assert _found(graph) == [
        (("inputs", "picked"), "b"),
        (("nodes", "r", "inputs", "document"), "a"),
    ]


def test_values_are_found_inside_lists_tuples_dict_values_and_fields_of_models_and_dataclasses():
    shelf = {"folders": [{"name": "f", "documents": {"x": [_doc("a"), _doc("b")]}}]}
    record = {
        "nodes": {
            "s": {
                "node": "read-shelf",
                "inputs": {"shelf": {"constant": shelf}, "extra": {"constant": [_doc("c")]}},
            }
        },
        "outputs": {"n": {"node": "s", "output": "result"}},
    }

    found = _found(Graph.compile(record, REGISTRY))

    assert found == [
        (("nodes", "s", "inputs", "shelf"), "a"),
        (("nodes", "s", "inputs", "shelf"), "b"),
        (("nodes", "s", "inputs", "extra"), "c"),
    ]


def test_an_input_a_hook_adds_is_read_with_the_type_the_hook_gave_it():
    record = {
        "nodes": {
            "s": {
                "node": "read-several",
                "inputs": {"count": {"constant": 1}, "document_1": {"constant": _doc("a")}},
            }
        },
        "outputs": {"n": {"node": "s", "output": "result"}},
    }

    assert _found(Graph.compile(record, REGISTRY)) == [
        (("nodes", "s", "inputs", "document_1"), "a")
    ]


def test_a_value_is_found_two_subgraphs_deep_with_each_subgraph_nodes_id_in_front():
    deep = subgraph(
        "deep",
        _reading(_doc("deep"), default=_doc("deep-default")),
        title="Deep",
        description="Reads a document.",
    )
    middle_record = {
        "nodes": {"d": {"node": "deep", "inputs": {"picked": {"constant": _doc("middle")}}}},
        "outputs": {"a": {"node": "d", "output": "a"}},
    }
    middle = subgraph("middle", middle_record, title="Middle", description="Holds deep.")
    outer = {"nodes": {"m": {"node": "middle"}}, "outputs": {"a": {"node": "m", "output": "a"}}}

    graph = Graph.compile(outer, registry_of(read, deep, middle))

    # middle sets deep's graph input, so deep's own default isn't what the run reads, and isn't found
    assert _found(graph) == [
        (("nodes", "m", "nodes", "d", "inputs", "picked"), "middle"),
        (("nodes", "m", "nodes", "d", "nodes", "r", "inputs", "document"), "deep"),
    ]


def test_a_subgraphs_default_that_its_node_leaves_unset_is_found_under_the_nodes_id():
    deep = subgraph(
        "deep",
        _reading(_doc("deep"), default=_doc("deep-default")),
        title="Deep",
        description="Reads a document.",
    )
    outer = {"nodes": {"d": {"node": "deep"}}, "outputs": {"a": {"node": "d", "output": "a"}}}

    graph = Graph.compile(outer, registry_of(read, deep))

    assert _found(graph) == [
        (("nodes", "d", "inputs", "picked"), "deep-default"),
        (("nodes", "d", "nodes", "r", "inputs", "document"), "deep"),
    ]


def test_a_callers_inputs_are_checked_as_a_run_checks_them_and_replace_the_defaults():
    graph = Graph.compile(_reading(_doc("a"), default=_doc("b")), REGISTRY)

    assert _found(graph, picked=Document(id="given")) == [
        (("inputs", "picked"), "given"),
        (("nodes", "r", "inputs", "document"), "a"),
    ]
    with pytest.raises(InvalidCallError) as refused:
        graph.values_of(Document, inputs={"picked": {"id": 3}})
    assert [(p.type, p.loc) for p in refused.value.problems] == [
        ("invalid_input", ("inputs", "picked"))
    ]


def test_a_class_the_graph_sets_no_value_of_finds_nothing():
    graph = Graph.compile(_reading(_doc("a"), default=_doc("b")), REGISTRY)

    assert list(graph.values_of(Folder)) == []


def test_a_constant_given_to_a_type_variable_stays_the_json_the_record_holds():
    record = {
        "nodes": {"k": {"node": "keep", "inputs": {"value": {"constant": _doc("a")}}}},
        "outputs": {"v": {"node": "k", "output": "result"}},
    }
    graph = Graph.compile(record, REGISTRY)

    assert _found(graph) == []
    assert list(graph.values_of(dict)) == [(("nodes", "k", "inputs", "value"), {"id": "a"})]


def test_a_constants_place_and_a_callers_value_are_named_as_a_problem_there_names_them():
    deep = subgraph("deep", _reading({"id": 3}), title="Deep", description="Reads a document.")
    outer = {
        "inputs": {"picked": {}},
        "nodes": {"d": {"node": "deep", "inputs": {"picked": {"graph_input": "picked"}}}},
        "outputs": {"a": {"node": "d", "output": "a"}},
    }
    refused = Graph.compile(deep.graph, registry_of(read, deep))
    fixed = Graph.compile(
        outer,
        registry_of(
            read, subgraph("deep", _reading(_doc("a")), title="Deep", description="Reads.")
        ),
    )

    # the problem is in the subgraph's own graph, and the value is found from the graph that uses it
    assert [p.loc for p in refused.problems] == [("nodes", "r", "inputs", "document")]
    assert _found(fixed, picked=Document(id="b")) == [
        (("inputs", "picked"), "b"),
        (("nodes", "d", "nodes", "r", "inputs", "document"), "a"),
    ]


def test_every_value_found_is_yielded_so_equal_values_at_one_place_come_each_in_order():
    record = {
        "nodes": {
            "s": {
                "node": "read-shelf",
                "inputs": {
                    "shelf": {"constant": {"folders": []}},
                    "extra": {"constant": [_doc("a"), _doc("b"), _doc("a")]},
                },
            }
        },
        "outputs": {"n": {"node": "s", "output": "result"}},
    }

    assert _found(Graph.compile(record, REGISTRY)) == [
        (("nodes", "s", "inputs", "extra"), "a"),
        (("nodes", "s", "inputs", "extra"), "b"),
        (("nodes", "s", "inputs", "extra"), "a"),
    ]


def test_a_value_found_is_a_copy_so_changing_it_leaves_the_graph_as_it_was():
    record = {
        "nodes": {"k": {"node": "keep", "inputs": {"value": {"constant": _doc("a")}}}},
        "outputs": {"v": {"node": "k", "output": "result"}},
    }
    graph = Graph.compile(record, REGISTRY)

    _, found = next(graph.values_of(dict))
    found["id"] = "changed"

    assert list(graph.values_of(dict)) == [(("nodes", "k", "inputs", "value"), {"id": "a"})]
    assert graph.run_sync().outputs["v"] == {"id": "a"}
