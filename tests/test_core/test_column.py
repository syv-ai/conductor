"""``Column[R]``, the name of a column of ``Table[R]``.

It means the ``Literal`` of ``R``'s column names, so conductor's rules for a ``Literal`` hold for it. These tests show
where each rule reaches it: a constant, an edge, a graph input, a hook, and a type it sits inside.
"""

from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict, TypeVar, get_args

import polars as pl
import pytest
from conductor import (
    SKIPPED,
    Column,
    Graph,
    NodeDeclarationError,
    NodeDefinition,
    Param,
    Series,
    Table,
    node,
    type_fields,
)
from conductor.testing import check_registry
from pydantic import BaseModel

from tests.test_core.nodes import registry_of

R = TypeVar("R")


class Sale(TypedDict):
    region: str
    amount: int


class SaleAgain(TypedDict):
    region: str
    amount: int


class Visit(TypedDict):
    region: str
    page: str


class By[R](TypedDict):
    column: Column[R]
    descending: bool


@node("sales", title="Sales", description="For a test.")
def sales() -> Table[Sale]:
    return pl.DataFrame({"region": ["south", "north"], "amount": [3, 9]})


@node("sales-again", title="Sales again", description="For a test.")
def sales_again() -> Table[SaleAgain]:
    return pl.DataFrame({"region": ["south", "north"], "amount": [3, 9]})


@node("visits", title="Visits", description="For a test.")
def visits() -> Table[Visit]:
    return pl.DataFrame({"region": ["north"], "page": ["home"]})


@node("unknown", title="Unknown", description="For a test.")
def unknown() -> Table:
    return pl.DataFrame({"region": ["south", "north"], "amount": [3, 9]})


@node("sort", title="Sort", description="For a test.")
def sort[R](table: Table[R], by: Column[R]) -> Table[R]:
    assert type(by) is str
    return table.sort(by)


@node("first-column", title="First column", description="For a test.")
def first_column[R](table: Table[R]) -> Column[R]:
    return table.columns[0]


@node("text", title="Text", description="For a test.")
def text() -> str:
    return "amuont"


_ALL = (sales, sales_again, visits, unknown, sort, first_column, text)


def _from(node_id: str, output: str = "result") -> dict[str, Any]:
    return {"sources": [{"node": node_id, "output": output}]}


def _graph(
    nodes: dict[str, dict[str, Any]], *more: NodeDefinition, inputs: tuple[str, ...] = ()
) -> Graph:
    """Compiles ``nodes``, each id with its inputs. The part before a ``_`` is the node it uses."""
    return Graph.compile(
        {
            "nodes": {
                node_id: {"node": node_id.partition("_")[0], "inputs": given}
                for node_id, given in nodes.items()
            },
            "inputs": {name: {} for name in inputs},
        },
        registry_of(*_ALL, *more),
    )


def _faults(graph: Graph) -> list[tuple[str, tuple[str | int, ...]]]:
    return [(problem.type, tuple(problem.loc)) for problem in graph.problems]


def _port(graph: Graph, node_id: str, name: str) -> Any:
    return next(one.port for one in graph.describe().nodes[node_id].inputs if one.port.name == name)


def test_a_constant_is_one_of_the_arriving_tables_columns() -> None:
    right = _graph({"sales": {}, "sort": {"table": _from("sales"), "by": {"constant": "amount"}}})
    wrong = _graph({"sales": {}, "sort": {"table": _from("sales"), "by": {"constant": "amuont"}}})

    assert right.problems == [] and right.run().status == "complete"
    assert _faults(wrong) == [("invalid_value", ("sort", "by"))]
    assert "'region' or 'amount'" in wrong.problems[0].msg


def test_the_columns_of_a_bare_table_are_not_known_so_a_wrong_name_fails_in_the_nodes_own_call() -> (
    None
):
    graph = _graph(
        {"unknown": {}, "sort": {"table": _from("unknown"), "by": {"constant": "amuont"}}}
    )
    run = graph.run()

    assert graph.problems == [] and _port(graph, "sort", "by").choices is None
    assert (run.status, run.cause and run.cause.type) == ("failed", "execution_failed")


def test_a_compiled_input_is_described_as_a_literal_of_the_columns() -> None:
    """In the node's own description, where no table has arrived, it is text that follows ``R``."""
    graph = _graph({"sales": {}, "sort": {"table": _from("sales"), "by": {"constant": "amount"}}})
    compiled, declared = _port(graph, "sort", "by"), sort.describe().inputs[1]

    assert (compiled.type, compiled.widget) == ("str", None)
    assert [choice.id for choice in compiled.choices] == ["region", "amount"]
    assert compiled.json_schema == {"enum": ["region", "amount"], "type": "string"}
    assert (declared.type, declared.type_variables, declared.choices) == ("str", ["R"], None)
    assert declared.json_schema == {"type": "string"}


def test_a_graph_input_that_gives_a_column_takes_and_describes_the_columns() -> None:
    graph = _graph(
        {"sales": {}, "sort": {"table": _from("sales"), "by": {"graph_input": "by"}}},
        inputs=("by",),
    )

    assert [choice.id for choice in graph.inputs["by"].choices or ()] == ["region", "amount"]
    schema: Any = graph.schemas.inputs_schema()
    assert schema["properties"]["by"]["enum"] == ["region", "amount"]
    assert graph.run({"by": "region"}).status == "complete"
    with pytest.raises(Exception, match="'region' or 'amount'"):
        graph.with_inputs({"by": "amuont"})


@pytest.mark.parametrize(
    ("other", "faults"),
    [
        ("sales-again", []),
        ("visits", [("graph_input_used_two_ways", ("sort_2", "by"))]),
    ],
)
def test_two_inputs_share_a_graph_input_when_their_tables_have_the_same_columns(
    other: str, faults: list[Any]
) -> None:
    graph = _graph(
        {
            "sales": {},
            other: {},
            "sort_1": {"table": _from("sales"), "by": {"graph_input": "by"}},
            "sort_2": {"table": _from(other), "by": {"graph_input": "by"}},
        },
        inputs=("by",),
    )

    assert _faults(graph) == faults


@pytest.mark.parametrize(
    ("hint", "right", "wrong"),
    [
        (Column[R] | None, "amount", "amuont"),
        (list[Column[R]], ["amount", "region"], ["amount", "amuont"]),
        (Series[Column[R]], ["amount", "region"], ["amount", "amuont"]),
        (tuple[Column[R], Column[R]], ["amount", "region"], ["amount", "amuont"]),
        (dict[Column[R], str], {"amount": "kr"}, {"amuont": "kr"}),
        (
            list[By[R]],
            [{"column": "amount", "descending": True}],
            [{"column": "amuont", "descending": True}],
        ),
        (Annotated[Column[R], Param(title="Sort by")], "amount", "amuont"),
    ],
)
def test_a_column_inside_another_type_is_checked_there(hint: Any, right: Any, wrong: Any) -> None:
    @node("use", title="Use", description="For a test.")
    def used(table: Table[R], by: hint) -> int:  # type: ignore[valid-type]
        return 1

    def given(value: Any) -> Graph:
        return _graph(
            {"sales": {}, "use": {"table": _from("sales"), "by": {"constant": value}}}, used
        )

    assert given(right).problems == [] and given(right).run().status == "complete"
    assert _faults(given(wrong)) == [("invalid_value", ("use", "by"))]


def test_a_default_that_the_arriving_table_has_no_column_for_is_refused() -> None:
    @node("by-page", title="By page", description="For a test.")
    def by_page[R](table: Table[R], by: Column[R] = "page") -> Table[R]:
        return table.sort(by)

    fits = _graph({"visits": {}, "by-page": {"table": _from("visits")}}, by_page)
    refused = _graph({"sales": {}, "by-page": {"table": _from("sales")}}, by_page)

    assert fits.problems == []
    assert _faults(refused) == [("invalid_value_bound_default", ("by-page", "by"))]


def test_an_edge_lands_on_a_column_as_on_any_literal() -> None:
    """Text is checked on its call. Another node's ``Column`` lands when the two tables share a column."""

    def wired(source: str, *between: str) -> Graph:
        nodes: dict[str, Any] = {name: {} for name in dict.fromkeys(("sales", *between))}
        if source == "first-column":
            nodes[source] = {"table": _from(between[0])}
        else:
            nodes[source] = {}
        return _graph({**nodes, "sort": {"table": _from("sales"), "by": _from(source)}}, page)

    @node("page", title="Page", description="For a test.")
    def page() -> Literal["page"]:
        return "page"

    from_text = wired("text").run()
    assert (from_text.status, from_text.cause and from_text.cause.type) == (
        "failed",
        "invalid_edge_value",
    )
    assert wired("first-column", "sales").run().status == "complete"
    assert wired("first-column", "visits").run().status == "complete"
    assert _faults(wired("page")) == [("type_mismatch", ("sort", "by"))]


def test_a_returned_column_is_one_the_table_has() -> None:
    @node("liar", title="Liar", description="For a test.")
    def liar[R](table: Table[R]) -> Column[R]:
        return "amuont"

    run = _graph({"sales": {}, "liar": {"table": _from("sales")}}, liar).run()

    assert (run.status, run.cause and run.cause.type) == ("failed", "invalid_output")


def test_an_edge_still_binds_a_variable_that_stands_beside_a_column() -> None:
    @node("units", title="Units", description="For a test.")
    def units() -> dict[str, int]:
        return {"amount": 1}

    @node("rename", title="Rename", description="For a test.")
    def rename[R, V](table: Table[R], values: dict[Column[R], V]) -> V:
        return values[next(iter(values))]

    graph = _graph(
        {"sales": {}, "units": {}, "rename": {"table": _from("sales"), "values": _from("units")}},
        units,
        rename,
    )

    assert graph.problems == [] and graph.run().status == "complete"
    assert graph.describe().nodes["rename"].outputs[0].type == "int"


@dataclass(frozen=True)
class Either:
    sales: Table[Sale] = SKIPPED
    others: Table[SaleAgain] = SKIPPED
    visits: Table[Visit] = SKIPPED
    unknown: Table = SKIPPED


@pytest.mark.parametrize(
    ("branch", "column", "faults"),
    [
        ("unknown", "amount", []),
        ("unknown", "amuont", ["invalid_value"]),
        ("visits", "region", ["union_members_alike_bound"]),
    ],
)
def test_a_table_from_several_branches_has_the_columns_of_the_row_they_bind(
    branch: str, column: str, faults: list[str]
) -> None:
    """A bare table binds nothing, so the other branch's row stands. Two rows are refused for any type variable."""

    @node("either", title="Either", description="For a test.")
    def either() -> Either:
        return Either(sales=pl.DataFrame({"region": ["north"], "amount": [9]}))

    sources = [{"node": "either", "output": output} for output in ("sales", branch)]
    graph = _graph(
        {"either": {}, "sort": {"table": {"sources": sources}, "by": {"constant": column}}}, either
    )

    assert [problem.type for problem in graph.problems] == faults


def test_a_table_collected_from_rows_has_no_known_columns() -> None:
    """Rows bind no type variable of a table that collects them, so the column is text."""

    @node("rows", title="Rows", description="For a test.")
    def rows() -> Series[Sale]:
        return [{"region": "north", "amount": 9}]

    graph = _graph(
        {"rows": {}, "sort": {"table": _from("rows"), "by": {"constant": "amount"}}}, rows
    )

    assert graph.run().status == "complete"
    assert _port(graph, "sort", "by").choices is None


def test_a_column_of_a_row_that_is_known_is_the_literal_of_its_names() -> None:
    """``Column`` of a row that names no columns, a union of rows among them, is ``str``."""

    class Address(BaseModel):
        street: str
        city: str

    odd: Any = TypedDict("odd", {"a b": int, "class": int, "æ.ø": int})  # noqa: UP013
    empty: Any = TypedDict("empty", {})  # noqa: UP013

    assert Column[Sale] == Literal["region", "amount"]
    assert get_args(Column[odd]) == ("a b", "class", "æ.ø")
    assert get_args(Column[Address]) == ("street", "city")
    assert get_args(Column[TypedDict("one", {"only": int})]) == ("only",)  # noqa: UP013
    assert [Column[row] for row in (empty, Any, dict[str, Any], int, Sale | Visit)] == [str] * 5


def test_a_column_is_filled_in_by_python_and_pydantic_too() -> None:
    columns: Any = list[Column[R]]

    class Sorting[Row](BaseModel):
        by: Column[Row]

    assert columns[Sale] == list[Literal["region", "amount"]]
    assert type_fields(By[Sale])["column"] == Literal["region", "amount"]
    assert type_fields(Sorting[Sale]) == {"by": Literal["region", "amount"]}
    assert Sorting(by="any").by == "any"


def test_a_column_is_declared_with_no_table_beside_it() -> None:
    @node("known", title="Known", description="For a test.")
    def known(
        by: Column[Sale], each: list[Column[Sale]], any_text: Column, texts: list[Column]
    ) -> str:
        return by

    @node("as-text", title="As text", description="For a test.")
    def as_text(by: Column["Sale"], each: list[Column["Sale"]]) -> str:
        return by

    names = {"enum": ["region", "amount"], "type": "string"}
    assert [port.json_schema for port in known.describe().inputs] == [
        names,
        {"items": names, "type": "array"},
        {"type": "string"},
        {"items": {"type": "string"}, "type": "array"},
    ]
    assert [port.json_schema for port in as_text.describe().inputs] == [
        names,
        {"items": names, "type": "array"},
    ]


def test_choices_beside_a_known_row_are_refused_as_on_any_literal() -> None:
    with pytest.raises(NodeDeclarationError, match="a Literal's values are its choices already"):

        @node("chosen", title="Chosen", description="For a test.")
        def chosen(by: Annotated[Column[Sale], Param(choices=["amount"])]) -> str:
            return by


def test_a_hook_reads_the_names_and_makes_columns() -> None:
    """A name that the table lacks is refused before the hook is called with it."""

    def chosen_columns(table: type, columns: list[str]) -> dict[str, Any]:
        fields = type_fields(get_args(table)[0])
        return {"result": Table[TypedDict("chosen", {name: fields[name] for name in columns})]}  # type: ignore[misc]

    @node("choose", title="Choose", description="For a test.", compute_outputs=chosen_columns)
    def choose[R](table: Table[R], columns: list[Column[R]]) -> dict[str, Any]:
        return {"result": table.select(columns)}

    def compiled(columns: list[str], by: str) -> Graph:
        return _graph(
            {
                "sales": {},
                "choose": {"table": _from("sales"), "columns": {"constant": columns}},
                "sort": {"table": _from("choose"), "by": {"constant": by}},
            },
            choose,
        )

    assert compiled(["amount"], "amount").run().status == "complete"
    assert _faults(compiled(["amount"], "region")) == [("invalid_value", ("sort", "by"))]
    assert ("invalid_value", ("choose", "columns")) in _faults(compiled(["amuont"], "amount"))


def test_a_hook_adds_an_input_that_is_a_column() -> None:
    def key_of(columns: list[str]) -> dict[str, Any]:
        return {"key": Column[TypedDict("named", dict.fromkeys(columns, str))]}  # type: ignore[misc]

    @node("keyed", title="Keyed", description="For a test.", compute_added_inputs=key_of)
    def keyed(columns: list[str], **values: Any) -> str:
        return str(values["key"])

    def compiled(key: str) -> Graph:
        return _graph(
            {"keyed": {"columns": {"constant": ["a", "b"]}, "key": {"constant": key}}}, keyed
        )

    assert compiled("b").run().status == "complete"
    assert _faults(compiled("c")) == [("invalid_value", ("keyed", "key"))]


def test_check_registry_finds_nothing_wrong_with_nodes_that_take_columns() -> None:
    assert check_registry(registry_of(sales, sort, first_column)) == []
    assert "Column" not in registry_of(sales, sort, first_column).types
