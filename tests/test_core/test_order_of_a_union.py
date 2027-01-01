"""The order of a union's members in a graph's types comes from the graph alone.

Python counts ``int | str`` and ``str | int`` as equal, and ``typing`` keeps the hints it has made. So once one graph is
compiled with ``Series[int | str]``, ``typing`` gives that same hint for the next graph's ``Series[str | int]``. A type's
order is in a node's code fingerprint, and so in what a run reuses and in a waiting id. So a graph must not get its
order from what the process compiled before.

Most tests here compile a graph and its mirror, with the two types swapped, in one process. Whichever comes first,
``typing`` would give one of the two the other's order.
"""

import json
from dataclasses import dataclass
from decimal import Decimal
from typing import Annotated, Any, Literal, TypedDict, get_args

import pytest
from conductor import (
    SKIPPED,
    Graph,
    NodeDeclarationError,
    NodeDefinition,
    Param,
    Series,
    Table,
    make_graph,
    node,
)

from tests.test_core.nodes import printed_in_processes, registry_of


@node("number", title="Number", description="For a test.")
def number() -> int:
    return 1


@node("text", title="Text", description="For a test.")
def text() -> str:
    return "a"


@node("price", title="Price", description="For a test.")
def price() -> Decimal:
    return Decimal(1)


@node("share", title="Share", description="For a test.")
def share() -> float:
    return 0.5


@node("in_a_series", title="In a series", description="For a test.")
def in_a_series[T](one: T, other: T) -> Series[T]:
    return [one, other]


@node("in_a_series_or_none", title="In a series or none", description="For a test.")
def in_a_series_or_none[T](one: T, other: T) -> Series[T] | None:
    return [one, other]


@node("titled", title="Titled", description="For a test.")
def titled[T](one: T, other: T) -> Annotated[list[T], Param(title="Both")]:
    return [one, other]


@node("labelled", title="Labelled", description="For a test.")
def labelled[T](
    one: Annotated[T, Param(title="One")],
    other: Annotated[T, Param(title="Other")],
    extra: Annotated[T, Param(title="Extra")],
) -> str:
    return type(extra).__name__


def _joined(first: NodeDefinition, second: NodeDefinition, by: NodeDefinition) -> Graph[Any]:
    """Compiles ``by`` with its input ``one`` wired from ``first`` and ``other`` from ``second``."""
    record = make_graph(
        first,
        second,
        by,
        edges=[(f"{first.id}.result", f"{by.id}.one"), (f"{second.id}.result", f"{by.id}.other")],
        constants={"labelled.extra": 5} if by is labelled else {},
    )
    graph = Graph.compile(record, registry_of(first, second, by))
    assert graph.problems == []
    return graph


@pytest.mark.parametrize(
    ("by", "written"),
    [
        (in_a_series, "{}"),
        (in_a_series_or_none, "{}"),
        (titled, "list[{}]"),
    ],
    ids=lambda case: getattr(case, "id", case),
)
def test_a_variable_two_edges_bind_has_their_types_in_the_order_of_the_inputs(
    by: NodeDefinition, written: str
) -> None:
    graphs = [_joined(number, text, by), _joined(text, number, by)]

    assert [graph.outputs["result"].type for graph in graphs] == [
        written.format("int | str"),
        written.format("str | int"),
    ]


def test_a_constant_is_read_by_the_first_type_that_takes_it_in_the_order_of_the_inputs() -> None:
    """A ``float`` and a ``Decimal`` take the constant ``5`` equally well, so the first of them reads it."""
    graphs = [_joined(share, price, labelled), _joined(price, share, labelled)]

    assert [graph.run_sync().outputs["result"] for graph in graphs] == ["float", "Decimal"]


@dataclass
class _NumberOrText:
    a: int = SKIPPED
    b: str = SKIPPED


@dataclass
class _TextOrNumber:
    a: str = SKIPPED
    b: int = SKIPPED


@node("number_or_text", title="Number or text", description="For a test.")
def number_or_text() -> _NumberOrText:
    return _NumberOrText(a=1)


@node("text_or_number", title="Text or number", description="For a test.")
def text_or_number() -> _TextOrNumber:
    return _TextOrNumber(b=1)


@node("letters", title="Letters", description="For a test.")
def letters() -> Literal["a", "b"]:
    return "a"


@node("letters_back", title="Letters back", description="For a test.")
def letters_back() -> Literal["b", "a"]:
    return "a"


def _described(both: type) -> dict[str, Any]:
    optional: Any = both | None
    return {
        "same": Annotated[both, Param(title="Same")],
        "maybe": Annotated[list[optional], Param(title="Maybe")],
    }


@node("hooked", title="Hooked", description="For a test.", compute_outputs=_described)
def hooked(both: Any) -> dict[str, Any]:
    return {"same": both, "maybe": [both]}


def _hooked(first: NodeDefinition, *outputs: str, by: NodeDefinition = hooked) -> Graph[Any]:
    """Compiles ``by`` with its one input wired from each of ``outputs`` of ``first``."""
    record = make_graph(
        first,
        by,
        edges=[(f"{first.id}.{output}", f"{by.id}.both") for output in outputs],
        outputs={"same": f"{by.id}.same", "maybe": f"{by.id}.maybe"},
    )
    graph = Graph.compile(record, registry_of(first, by))
    assert graph.problems == []
    return graph


def test_a_type_a_hook_builds_from_an_arriving_one_keeps_its_order() -> None:
    """A hook builds its types with ``typing`` itself, which may give it an equal one another graph made."""
    graphs = [_hooked(number_or_text, "a", "b"), _hooked(text_or_number, "a", "b")]

    assert [[port.type for port in graph.outputs.values()] for graph in graphs] == [
        ["int | str", "list[int | str | None]"],
        ["str | int", "list[str | int | None]"],
    ]


def test_a_type_a_hook_builds_from_an_arriving_literal_keeps_the_order_of_its_values() -> None:
    graphs = [_hooked(letters, "result"), _hooked(letters_back, "result")]

    assert [graph.outputs["same"].json_schema["enum"] for graph in graphs] == [
        ["a", "b"],
        ["b", "a"],
    ]


def _turned_round(both: type) -> dict[str, Any]:
    first, second = get_args(both)
    return {"same": Series[second | first], "maybe": Annotated[list[second | first], Param()]}


@node("turning", title="Turning", description="For a test.", compute_outputs=_turned_round)
def turning(both: Any) -> dict[str, Any]:
    return {"same": [both], "maybe": [both]}


def test_the_order_a_hook_gives_itself_stands() -> None:
    graphs = [_hooked(first, "a", "b", by=turning) for first in (number_or_text, text_or_number)]

    assert [[port.type for port in graph.outputs.values()] for graph in graphs] == [
        ["str | int", "list[str | int]"],
        ["int | str", "list[int | str]"],
    ]


def _one_input(number_first: bool) -> dict[str, Any]:
    both: Any = int | str if number_first else str | int
    return {"value": Annotated[both, Param(title="Value")]}


@node("adding", title="Adding", description="For a test.", compute_added_inputs=_one_input)
def adding(number_first: bool, **value: Any) -> str:
    return ""


def test_an_input_a_hook_adds_has_the_order_the_hook_gives_it() -> None:
    types = []
    for number_first in (True, False):
        record = make_graph(
            number,
            adding,
            edges=[("number.result", "adding.value")],
            constants={"adding.number_first": number_first},
        )
        described = Graph.compile(record, registry_of(number, adding)).describe()
        types.append(described.nodes["adding"].inputs["value"].port.type)

    assert types == ["int | str", "str | int"]


def test_a_refused_column_is_named_by_the_type_its_own_table_declares() -> None:
    class Row(TypedDict):
        cell: dict[str, int | str]

    class Mirrored(TypedDict):
        cell: dict[str, str | int]

    reasons = []
    for row in (Row, Mirrored):

        def table(rows: Any) -> str:
            return ""

        table.__annotations__["rows"] = Table[row]  # type: ignore[valid-type]
        with pytest.raises(NodeDeclarationError) as refused:
            node("table", title="Table", description="For a test.")(table)
        reasons.append(str(refused.value))

    assert "dict[str, int | str]" in reasons[0]
    assert "dict[str, str | int]" in reasons[1]


_WAITING_AND_SAVED = """
import json
import os

from conductor import Ask, Graph, NodeRegistry, Series, make_graph, node


@node("number", title="Number", description="For a test.")
def number() -> int:
    return 1


@node("text", title="Text", description="For a test.")
def text() -> str:
    return "a"


@node("both", title="Both", description="For a test.")
def both[T](one: T, other: T) -> Series[T]:
    return [one, other]


@node("approve", title="Approve", description="For a test.", asks=True)
def approve[T](values: Series[T]) -> bool:
    raise Ask("Approve?")


registry = NodeRegistry()
for each in (number, text, both, approve):
    registry.add(each)


def compiled(first, second):
    edges = [(first, "both.one"), (second, "both.other"), ("both.result", "approve.values")]
    return Graph.compile(make_graph(number, text, both, approve, edges=edges), registry)


# one of the processes has compiled another graph first, as a worker that serves several has
if os.environ["PYTHONHASHSEED"] == "2":
    compiled("text.result", "number.result")
paused = compiled("number.result", "text.result").run_sync()
print(json.dumps([paused.waiting[0].id, json.loads(paused.to_json())["outcomes"]]))
"""


def test_a_waiting_id_and_what_a_run_reuses_are_the_same_whatever_the_process_compiled_before() -> (
    None
):
    """So an answer given to one worker, and a run lent to another as ``previous``, find the calls they are for."""
    printed = printed_in_processes(_WAITING_AND_SAVED, ("1", "2", "3"))

    assert len(printed) == 1
    waiting_id, outcomes = json.loads(printed.pop())
    assert waiting_id.startswith("approve~") and outcomes["both"]["fingerprints"]


_WRITTEN_AS_TEXT = """
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from conductor import Graph, NodeRegistry, Param, host_type, make_graph, node

type Named = Annotated[int | str, Param()]
type NamedBack = Annotated[str | int, Param()]


class Row(TypedDict):
    cell: Annotated[int | str, Param()]


class Mirrored(TypedDict):
    cell: Annotated[str | int, Param()]


@host_type("held", title="Held")
@dataclass(frozen=True)
class Held:
    cell: Annotated[int | str, Param()]


@host_type("held-back", title="Held back")
@dataclass(frozen=True)
class HeldBack:
    cell: Annotated[str | int, Param()]


def made(id: str, returned: Any) -> Any:
    def give():
        return None

    give.__annotations__["return"] = returned
    return node(id, title=id, description="For a test.")(give)


@node("take", title="Take", description="For a test.")
def take[T](value: T) -> T:
    return value


pairs = [
    ("Row", "Mirrored", "cell"),
    ("Held", "HeldBack", "cell"),
    ("Named", "NamedBack", None),
    ("Annotated[int | str, Param()]", "Annotated[str | int, Param()]", None),
]


def seen(order: int) -> list[Any]:
    found = []
    for index, (*texts, field) in enumerate(pairs):
        given = made(f"give-{index}-{order}", texts[order])
        registry = NodeRegistry()
        registry.add(given)
        registry.add(take)
        source = f"{given.id}.result" + (f".{field}" if field else "")
        graph = Graph.compile(make_graph(given, take, edges=[(source, "take.value")]), registry)
        assert not graph.problems, graph.problems
        ports = graph.describe().nodes
        described = ports[given.id].outputs["result"]
        found.append([ports["take"].outputs["result"].json_schema, described.type, described.json_schema])
    return found


# half of the processes read the mirrored types first
orders = (1, 0) if os.environ["PYTHONHASHSEED"] == "2" else (0, 1)
read = {order: seen(order) for order in orders}
print(json.dumps([read[0], read[1]]))
"""


def test_a_type_written_as_text_has_the_order_it_is_written_in() -> None:
    """``typing`` builds such a type when conductor first reads it, so after whatever the process did before."""
    printed = printed_in_processes(_WRITTEN_AS_TEXT, ("1", "2"))

    assert len(printed) == 1
    first, mirrored = json.loads(printed.pop())
    for (bound, *_), (bound_back, *_) in zip(first, mirrored, strict=True):
        members, back = bound.get("anyOf"), bound_back.get("anyOf")
        assert members == [{"type": "integer"}, {"type": "string"}] and back == members[::-1]
