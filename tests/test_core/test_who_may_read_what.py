"""What the page ``docs/OVERVIEW.md`` says about who may read a document: the check in the node, and the walk.

The walk tells a person early which documents a graph sets. It can't find all that a run may open, so each case here
is one it finds, or one the page names among what it misses, where a node still gets the document.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from types import ModuleType
from typing import Any
from uuid import UUID

import pytest
from conductor import (
    Ask,
    Context,
    Graph,
    GraphRecord,
    NodeRegistry,
    Policy,
    Series,
    Table,
    host_type,
    make_graph,
)
from pydantic import BaseModel, ConfigDict
from pytest import MonkeyPatch

from tests.test_core.doc_examples import pages

ID = "7c9e6679-7425-40de-944b-e07fc1f90ae7"


@host_type("page-model", title="Document")
class Model(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: str


@host_type("page-strict", title="Document")
class Strict(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)
    id: UUID


@host_type("page-text", title="Document")
class Text(str):
    pass


@host_type("page-dataclass", title="Document")
@dataclass(frozen=True)
class Plain:
    id: str


@host_type("page-other", title="Other")
class Other(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: str
    note: str = ""


@host_type("page-accepting", title="Document", accepts=[Other])
class Accepting(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)
    id: str


@host_type("page-renamed", title="Renamed")
@dataclass(frozen=True)
class Renamed:
    key: str

    @property
    def id(self) -> str:
        return self.key


@host_type("page-reading", title="Document", accepts=[Renamed])
class Reading(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)
    id: str


@host_type("page-forbidding", title="Document", accepts=[Other])
class Forbidding(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True, extra="forbid")
    id: str


@host_type("page-with-table", title="With a table")
@dataclass(frozen=True)
class WithTable:
    id: str
    rows: Table


@host_type("page-from-table", title="Document", accepts=[WithTable])
class FromTable(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)
    id: str


@pytest.fixture
def page(tmp_path: Any, monkeypatch: MonkeyPatch) -> ModuleType:
    monkeypatch.chdir(tmp_path)
    page = ModuleType("overview")
    monkeypatch.setitem(sys.modules, page.__name__, page)
    exec(compile(pages()["doc_docs_OVERVIEW_md"], "overview", "exec"), page.__dict__)  # noqa: S102
    return page


def _registry(document: type) -> tuple[NodeRegistry[Any], list[object]]:
    """A registry of nodes a document may come through, and what its node ``use`` was given."""
    registry, given = NodeRegistry(), []

    @registry.node("any", title="Any", description="For a test.")
    def pass_on(value: Any) -> Any:
        return value

    @registry.node("rows", title="Rows", description="For a test.")
    def rows(value: Table) -> Series[Any]:
        return value.to_dicts()

    @registry.node("make", title="Make", description="For a test.")
    def make(value: str) -> Any:
        return {"id": value.strip("<>")}

    @registry.node("keys", title="Keys", description="For a test.")
    def keys(value: dict[str, int]) -> Series[Any]:
        return list(value)

    def use(document: Any) -> str:
        given.append(document)
        return "used"

    def give(value: Any) -> Any:
        return value

    use.__annotations__["document"] = document
    registry.node("use", title="Use", description="For a test.")(use)
    for id, other in (("other", Other), ("renamed", Renamed), ("with-table", WithTable)):
        give.__annotations__.update(value=other, **{"return": other})
        registry.node(id, title="Give", description="For a test.")(give)
    return registry, given


def _through(registry: NodeRegistry[Any], node: str, value: object) -> GraphRecord:
    return make_graph(
        registry[node],
        registry["use"],
        constants={f"{node}.value": value},
        edges=[(f"{node}.result", "use.document")],
    )


@pytest.mark.parametrize(
    ("document", "node", "value"),
    [
        (Model, "any", {"id": ID}),
        (Strict, "any", {"id": ID}),
        (Text, "any", ID),
        (Plain, "any", {"id": ID}),
        (Accepting, "other", {"id": ID}),
    ],
)
def test_the_walk_finds_a_document_kept_as_plain_json_whatever_its_class(
    document: type, node: str, value: object, page: ModuleType
) -> None:
    registry, given = _registry(document)
    graph = Graph.compile(_through(registry, node, value), registry)
    inside = registry.subgraph("inside", graph.record, title="Inside", description="For a test.")
    page.__dict__["Document"] = document

    for compiled in (graph, Graph.compile(make_graph(inside), registry)):
        given.clear()
        assert compiled.run_sync().status == "complete"
        assert set(given) <= set(page.documents_found(compiled)) and given


@pytest.mark.parametrize(
    ("document", "node", "value"),
    [
        (Plain, "rows", [{"id": ID}]),
        (Plain, "make", f"<{ID}>"),
        (Text, "keys", {ID: 1}),
        (Reading, "renamed", {"key": ID}),
        (Forbidding, "other", {"id": ID}),
        (FromTable, "with-table", {"id": ID, "rows": [{"a": 1}]}),
    ],
    ids=["in a table", "made by a node", "a key", "other names", "forbids extra", "holds a table"],
)
def test_the_walk_misses_what_the_page_says_it_misses(
    document: type, node: str, value: object, page: ModuleType
) -> None:
    registry, given = _registry(document)
    graph = Graph.compile(_through(registry, node, value), registry)
    page.__dict__["Document"] = document

    assert graph.run_sync().status == "complete" and given
    assert not set(given) & set(page.documents_found(graph))


def test_the_walk_misses_a_document_on_a_node_that_did_not_compile(page: ModuleType) -> None:
    registry, _ = _registry(Plain)
    record = {"nodes": {"a": {"node": "gone", "inputs": {"value": {"constant": {"id": ID}}}}}}
    page.__dict__["Document"] = Plain

    assert list(page.documents_found(Graph.compile(record, registry))) == []


def test_the_node_refuses_a_document_that_comes_through_a_table(page: ModuleType) -> None:
    """The check in the node holds where the walk finds nothing."""

    def rows(value: Table) -> Series[Any]:
        return value.to_dicts()

    split = page.reading.node("rows", title="Rows", description="For a test.")(rows)
    record = make_graph(
        split,
        page.open_document,
        constants={"rows.value": [{"id": "pay"}]},
        edges=[("rows.result", "open.document")],
    )
    graph = Graph.compile(record, page.reading)

    assert list(page.documents_found(graph)) == []
    assert graph.run_sync(context=page.ida).status == "complete"
    refused = graph.run_sync(context=page.bo).cause
    assert refused is not None and refused.type == "may_not_read"


def test_the_walk_misses_a_nodes_own_default_and_a_persons_answer(page: ModuleType) -> None:
    registry = NodeRegistry()

    def defaulted(document: Any = page.Document("pay")) -> str:
        return "used"

    def choose() -> Any:
        raise Ask("Which?")

    defaulted.__annotations__["document"] = page.Document
    choose.__annotations__["return"] = page.Document
    nodes = [
        registry.node("defaulted", title="Defaulted", description="For a test.")(defaulted),
        registry.node("choose", title="Choose", description="For a test.", asks=True)(choose),
    ]

    for node in nodes:
        graph = Graph.compile(make_graph(node), registry)
        assert graph.is_runnable and list(page.documents_found(graph)) == []


@pytest.mark.parametrize("how", ["calls the node", "runs a graph with it"])
@pytest.mark.parametrize(
    ("policy", "status"),
    [(Policy(), "complete"), (Policy(reuse_when_inputs_match=False), "failed")],
    ids=["reused", "checked again"],
)
def test_a_node_that_opens_a_document_inside_its_function_needs_the_same_policy(
    how: str, policy: Policy, status: str, page: ModuleType
) -> None:
    """With the default policy, a run for Bo reuses what the node opened for Ida."""

    def around(ctx: Any, id: str) -> str:
        if how == "calls the node":
            text: str = page.open_document(ctx, page.Document(id))
            return text
        run = page.opening.run_sync(context=ctx)
        if run.cause is not None:
            raise RuntimeError(run.cause.type)
        return str(run.outputs["result"])

    around.__annotations__["ctx"] = Context[page.Reader]
    node = page.reading.node("around", title="Around", description="For a test.", policy=policy)(
        around
    )
    run = Graph.compile(make_graph(node), page.reading).run_sync({"id": "pay"}, context=page.ida)

    assert run.status == "complete"
    assert run.again_sync(context=page.bo).status == status


def test_a_run_made_from_anothers_has_what_later_nodes_made_in_its_json_alone(
    page: ModuleType,
) -> None:
    def shout(text: str) -> str:
        return text.upper()

    node = page.reading.node("shout", title="Shout", description="For a test.")(shout)
    record = make_graph(page.open_document, node, constants={"open.document": {"id": "pay"}})
    refused = (
        Graph.compile(record, page.reading).run_sync(context=page.ida).again_sync(context=page.bo)
    )

    assert refused.status == "failed"
    assert page.TEXTS["pay"].upper() not in str(refused.results)
    assert page.TEXTS["pay"].upper() in refused.to_json()
