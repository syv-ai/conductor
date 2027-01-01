"""Tests of loops, ``None``, collecting, branches, tables and subgraphs, through the public API.

Most tests here build on one small picture. Take the graph ``split -> upper -> join``:

- ``split`` returns ``["a", "b"]``.
- ``upper`` takes one ``str``, so it runs in a loop over ``split.result``, once per item.
- ``join`` takes a ``Series[str]``, so it collects the loop. It is called once, with ``["A", "B"]``.

A node outside the loop is called once. Its output is an outer value, and every call inside the loop gets the
same one.

A table is one value. A node that splits a table returns a ``Series`` of its records.

A node given ``None`` on an input that doesn't take ``None`` is not called. A node that reads a skipped branch
is skipped.
"""

import asyncio
import datetime
import json
import logging
import time
from collections.abc import AsyncGenerator, Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from threading import Event, Timer
from types import MappingProxyType
from typing import Annotated, Any, Literal, Optional, TypedDict

import polars as pl
import pytest
from conductor import (
    SKIPPED,
    Ask,
    Graph,
    GraphInputRecord,
    GraphRecord,
    InvalidCallError,
    LeftOut,
    NodeRecord,
    Param,
    Policy,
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
from pydantic import MISSING, BaseModel, TypeAdapter, ValidationError
from pydantic import Field as PydanticField

from tests.test_core.nodes import input_entry, registry_of

# -- the nodes ---------------------------------------------------------------------------------

CALLED: list[str] = []


class Contact(TypedDict):
    name: str
    email: str | None


class Invoice(TypedDict):
    vendor: str
    amount: float


@node(
    "contacts",
    title="Contacts",
    description="``Ida,ida@x;Bo,;Nina,nina@x``: a contact per ``;``, the email ``None`` where nothing follows the comma.",
)
def contacts(text: str) -> Table[Contact]:
    """``Ida,ida@x;Bo,;Nina,nina@x``: a contact per ``;``, the email ``None`` where nothing follows the comma."""
    rows = [part.split(",") for part in text.split(";") if part]
    return pl.DataFrame(
        {"name": [r[0] for r in rows], "email": [r[1] or None for r in rows]},
        schema={"name": pl.String, "email": pl.String},
    )


@node("records", title="Records", description="A table of contacts, split into its rows.")
def records(table: Table[Contact]) -> Series[Contact]:
    return table.to_dicts()


@node("split", title="Split", description="For a test.")
def split(text: str, sep: str = ",") -> Series[str]:
    return [part for part in text.split(sep)] if text else []


@node("upper", title="Upper", description="For a test.")
def upper(text: str) -> str:
    CALLED.append(f"upper {text}")
    return text.upper()


@node("join", title="Join", description="For a test.")
def join(texts: Series[str]) -> str:
    CALLED.append(f"join {texts}")
    return "+".join(texts)


@node("count", title="Count", description="For a test.")
def count(values: Series[Any]) -> int:
    CALLED.append(f"count {len(values)}")
    return len(values)


@node("pair", title="Pair", description="For a test.")
def pair(a: str, b: str) -> str:
    return f"{a}:{b}"


@node("send", title="Send", description="For a test.")
def send(email: str) -> str:
    CALLED.append(f"send {email}")
    return f"sent to {email}"


@node("send-or-say", title="Send or say", description="For a test.")
def send_or_say(email: str | None) -> str:
    return f"sent to {email}" if email else "no address"


@node("show", title="Show", description="For a test.")
def show(table: Table) -> Table:
    return table


@dataclass(frozen=True)
class YesNo:
    yes: str = SKIPPED
    no: str = SKIPPED


@node("decide", title="Decide", description="``yes`` unless the text has ``no`` in it.")
def decide(text: str) -> YesNo:
    """``yes`` unless the text has ``no`` in it."""
    return YesNo(SKIPPED, text) if "no" in text else YesNo(text, SKIPPED)


@node("docs", title="Docs", description="Documents, one per ``|``.")
def docs(text: str) -> Series[str]:
    """Documents, one per ``|``."""
    return text.split("|")


@node(
    "invoices",
    title="Invoices",
    description="``acme:10,beta:5``: an invoice per ``,``; ``skip`` returns ``SKIPPED``.",
)
def invoices(text: str) -> Table[Invoice]:
    """``acme:10,beta:5``: an invoice per ``,``; ``skip`` returns ``SKIPPED``."""
    if text == "skip":
        return SKIPPED
    rows = [part.split(":") for part in text.split(",") if part]
    return pl.DataFrame(
        {"vendor": [r[0] for r in rows], "amount": [float(r[1]) for r in rows]},
        schema={"vendor": pl.String, "amount": pl.Float64},
    )


@node(
    "invoice-lines",
    title="Invoice lines",
    description="A table of invoices, split into its records.",
)
def invoice_lines(table: Table[Invoice]) -> Series[Invoice]:
    return table.to_dicts()


@node("check", title="Check", description="For a test.")
def check(vendor: str) -> str:
    return SKIPPED if vendor == "unknown" else f"{vendor} ok"


@node("total", title="Total", description="For a test.")
def total(amounts: Series[float]) -> float:
    return sum(amounts)


REGISTRY = registry_of(
    contacts,
    records,
    split,
    upper,
    join,
    count,
    pair,
    send,
    send_or_say,
    show,
    decide,
    docs,
    invoices,
    invoice_lines,
    check,
    total,
)

CSV = "Ida,ida@x;Bo,;Nina,nina@x"
CONTACTS = ({"id": "c", "node": "contacts"}, {"id": "r", "node": "records"})
SPLIT_CONTACTS = ("c.result", "r.table")


def record_of(
    *nodes: dict[str, Any],
    edges: tuple[tuple[str, str], ...] = (),
    registry: Any = REGISTRY,
    inputs: Mapping[str, str | list[str]] = MappingProxyType({}),
    outputs: Mapping[str, str] = MappingProxyType({}),
) -> GraphRecord:
    """Builds a graph record with ``make_graph``.

    Each node is a dict ``{"id", "node", "constants"?}``, and its definition is looked up in ``registry``. Each edge
    is a pair ``(output, input)``. ``inputs`` and ``outputs`` name the graph's own inputs and outputs, where a test
    needs them.
    """
    return make_graph(
        *((n["id"], registry[n["node"]]) for n in nodes),
        edges=list(edges),
        constants={
            f"{n['id']}.{name}": value
            for n in nodes
            for name, value in n.get("constants", {}).items()
        },
        inputs=inputs,
        outputs=outputs,
    )


def graph(
    *nodes: dict[str, Any],
    edges: tuple[tuple[str, str], ...] = (),
    registry: Any = REGISTRY,
    **ports: Any,
) -> Any:
    """Compiles ``record_of(nodes, edges, inputs, outputs)`` and returns the graph, problems or not."""
    return Graph.compile(record_of(*nodes, edges=edges, registry=registry, **ports), registry)


def ran(
    *nodes: dict[str, Any],
    edges: tuple[tuple[str, str], ...] = (),
    registry: Any = REGISTRY,
    ports: dict[str, Any] | None = None,
    **given: Any,
) -> Any:
    """Compiles the graph and runs it with ``given``.

    The graph must compile with no problems, and the run must complete. ``ports`` are the ``inputs`` and
    ``outputs`` passed to ``record_of``.
    """
    compiled = graph(*nodes, edges=edges, registry=registry, **(ports or {}))
    assert compiled.problems == [], compiled.problems
    run = compiled.run_sync(given)
    assert run.status == "complete", run.cause
    return run


def problems(
    *nodes: dict[str, Any],
    edges: tuple[tuple[str, str], ...] = (),
    registry: Any = REGISTRY,
    **ports: Any,
) -> list[str]:
    return [p.type for p in graph(*nodes, edges=edges, registry=registry, **ports).problems]


def through_json(run: Any) -> Any:
    return Run.from_json(run.to_json(), run.graph)


def streamed(run: Any) -> list[Any]:
    async def collect() -> list[Any]:
        return [event async for event in run.stream()]

    return asyncio.run(collect())


# -- None --------------------------------------------------------------------------------------


def test_a_node_with_no_outputs_that_returns_skipped_is_complete_not_skipped():
    @node("log", title="Log", description="For a test.")
    def log(text: str) -> None:
        return SKIPPED

    said = streamed(
        Run(graph({"id": "l", "node": "log"}, registry=registry_of(log)), {"text": "x"})
    )
    assert [
        (e.type, e.count.finished, e.count.skipped) for e in said if e.type == "node_complete"
    ] == [("node_complete", 1, 0)]


def test_an_optional_series_input_given_a_none_constant_is_called_as_if_left_out():
    @node("maybe", title="Maybe", description="For a test.")
    def maybe(xs: Series[str] | None = None) -> str:
        return str(xs)

    reg = registry_of(maybe)
    set_to_none = ran({"id": "m", "node": "maybe", "constants": {"xs": None}}, registry=reg)
    left_out = ran({"id": "m", "node": "maybe"}, registry=reg)
    assert set_to_none.outputs == left_out.outputs == {"result": "None"}


class Amount(TypedDict):
    a: int


def test_an_optional_table_input_gets_none_from_the_caller_from_a_return_and_from_a_none_input_call():
    @node("count-rows", title="Count rows", description="For a test.")
    def count_rows(t: Table[Amount] | None = None) -> int:
        return -1 if t is None else t.height

    @node("maybe-table", title="Maybe table", description="For a test.")
    def maybe_table(x: int) -> Table[Amount] | None:
        return None if x < 0 else pl.DataFrame({"a": [x]})

    @node("always-none", title="Always none", description="For a test.")
    def always_none(y: int) -> int | None:
        return None

    from_the_caller = graph(
        {"id": "c", "node": "count-rows"}, registry=registry_of(count_rows), inputs={"t": "c.t"}
    )
    alone = graph({"id": "c", "node": "count-rows"}, registry=registry_of(count_rows))
    assert (
        from_the_caller.run_sync({"t": None}).outputs == alone.run_sync().outputs == {"result": -1}
    )

    from_a_node = graph(
        {"id": "m", "node": "maybe-table"},
        {"id": "c", "node": "count-rows"},
        edges=(("m.result", "c.t"),),
        registry=registry_of(maybe_table, count_rows),
    )
    assert from_a_node.run_sync({"x": -1}).outputs == {"result": -1} and from_a_node.run_sync(
        {"x": 3}
    ).outputs == {"result": 1}
    assert Run.from_json(from_a_node.run_sync({"x": -1}).to_json(), from_a_node).results["m"] == {
        "result": None
    }

    never = graph(
        {"id": "b", "node": "always-none"},
        {"id": "m", "node": "maybe-table"},
        {"id": "c", "node": "count-rows"},
        edges=(("b.result", "m.x"), ("m.result", "c.t")),
        registry=registry_of(always_none, maybe_table, count_rows),
    )
    assert never.run_sync({"y": 1}).outputs == {"result": -1}


def test_an_optional_series_input_gets_none_from_a_return_and_from_a_none_input_call():
    @node("count-items", title="Count items", description="For a test.")
    def count_items(xs: Series[int] | None = None) -> int:
        return -1 if xs is None else len(xs)

    @node("maybe-items", title="Maybe items", description="For a test.")
    def maybe_items(x: int) -> Series[int] | None:
        return None if x < 0 else [x]

    @node("always-none", title="Always none", description="For a test.")
    def always_none(y: int) -> int | None:
        return None

    from_a_node = graph(
        {"id": "m", "node": "maybe-items"},
        {"id": "c", "node": "count-items"},
        edges=(("m.result", "c.xs"),),
        registry=registry_of(maybe_items, count_items),
    )
    assert from_a_node.run_sync({"x": -1}).outputs == {"result": -1} and from_a_node.run_sync(
        {"x": 3}
    ).outputs == {"result": 1}

    never = graph(
        {"id": "b", "node": "always-none"},
        {"id": "m", "node": "maybe-items"},
        {"id": "c", "node": "count-items"},
        edges=(("b.result", "m.x"), ("m.result", "c.xs")),
        registry=registry_of(always_none, maybe_items, count_items),
    )
    assert never.run_sync({"y": 1}).outputs == {"result": -1}


@pytest.mark.parametrize(
    ("annotation", "takes_none"),
    [
        (str, False),
        (str | None, True),
        (Optional[str], True),  # noqa: UP045  Optional[str] is str | None
        (Annotated[str | None, Param(title="X")], True),
        (Annotated[str, Param(title="X")] | None, True),
        (Any, True),
        (Series[str], False),
        (Series[str | None], True),
        (Series[Any], True),
    ],
)
def test_an_input_takes_none_when_its_type_hint_allows_none(annotation, takes_none):
    def seen(x):
        return str(x)

    seen.__annotations__ = {"x": annotation, "return": str}
    reader = node("seen", title="Seen", description="For a test.")(seen)
    run = ran(
        *CONTACTS,
        {"id": "s", "node": "seen"},
        edges=(SPLIT_CONTACTS, ("r.result.email", "s.x")),
        registry=registry_of(contacts, records, reader),
        text=CSV,
    )
    got = run.results["s"]["result"]
    if isinstance(got, list):  # one value per contact
        assert got[1] == ("None" if takes_none else None), got
    else:  # one value collecting every contact
        assert got == ("['ida@x', None, 'nina@x']" if takes_none else "['ida@x', 'nina@x']"), got


def test_a_default_is_for_an_unwired_input_never_in_place_of_a_none_from_an_edge():
    @node("defaulted", title="Defaulted", description="For a test.")
    def defaulted(email: str = "fallback") -> str:
        return email

    run = ran(
        *CONTACTS,
        {"id": "d", "node": "defaulted"},
        edges=(SPLIT_CONTACTS, ("r.result.email", "d.email")),
        registry=registry_of(contacts, records, defaulted),
        text=CSV,
    )
    assert run.results["d"]["result"] == ["ida@x", None, "nina@x"]
    assert run.left_out == [LeftOut(loc=("d", 1), input="email")]


def test_a_none_input_call_is_complete_and_never_skipped():
    @node("nothing", title="Nothing", description="For a test.")
    def nothing() -> str | None:
        return None

    compiled = graph(
        {"id": "n", "node": "nothing"},
        {"id": "s", "node": "send"},
        edges=(("n.result", "s.email"),),
        registry=registry_of(nothing, send),
    )

    said = streamed(Run(compiled))
    assert not [e for e in said if e.type == "node_complete" and e.count.skipped]
    (complete,) = [e for e in said if e.type == "node_complete" and e.loc[0] == "s"]
    assert (complete.count.finished, complete.count.left_out) == (1, 1)
    assert said[-1].status == "complete" and said[-1].run.left_out == [
        LeftOut(loc=("s",), input="email")
    ]


@node("maybe-lines", title="Maybe lines", description="For a test.")
def maybe_lines(text: str) -> Series[str | None]:
    return [part or None for part in text.split(",")]


@node("mark", title="Mark", description="Asks a person for the mark.", asks=True)
def mark() -> str:
    raise Ask("which mark?")


def none_into_upper(*more: dict[str, Any]) -> Any:
    """``maybe-lines -> upper``, where a blank line reaches ``upper.text`` as ``None``."""
    return graph(
        {"id": "lines", "node": "maybe-lines"},
        {"id": "shout", "node": "upper"},
        *more,
        edges=(("lines.result", "shout.text"),),
        registry=registry_of(maybe_lines, upper, mark),
        outputs={"result": "shout.result"}
        | {f"{one['id']}_result": f"{one['id']}.result" for one in more},
    )


@pytest.mark.parametrize("listened", [False, True])
def test_a_node_not_called_because_an_input_got_none_is_one_info_line_for_all_its_items(
    listened: bool, caplog
):
    """``run.status`` is ``complete`` all the same, so a host that wants to hear of the calls reads the log at INFO."""
    prepared = Run(none_into_upper(), {"text": "a,,b,"})
    with caplog.at_level(logging.INFO, logger="conductor"):
        run = streamed(prepared)[-1].run if listened else prepared.resume_sync()
    assert run.status == "complete" and len(run.left_out) == 2
    (record,) = caplog.records
    assert record.levelname == "INFO" and record.getMessage() == (
        "shout wasn't called for 2 items: its input 'text' got None, and its type doesn't take None."
        " See run.left_out."
    )


def test_nothing_is_logged_when_no_input_got_none(caplog):
    with caplog.at_level(logging.INFO, logger="conductor"):
        run = none_into_upper().run_sync({"text": "a,b"})
    assert run.status == "complete" and caplog.records == []


def test_a_call_not_made_because_of_none_is_logged_by_the_resume_that_decided_it_not_again(caplog):
    with caplog.at_level(logging.INFO, logger="conductor"):
        waiting = none_into_upper({"id": "m", "node": "mark"}).run_sync({"text": "a,"})
    assert waiting.status == "waiting" and len(caplog.records) == 1
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="conductor"):
        done = waiting.answer(waiting.waiting[0], "!").resume_sync()
    assert done.status == "complete" and caplog.records == []


@pytest.mark.parametrize("none_into", ["a", "b"])
def test_a_skipped_input_wins_over_a_none_input_whichever_parameter_comes_first(none_into):
    """When one input is skipped and the other is ``None``, the node is skipped, not a none input.

    The order of the two parameters doesn't change that.
    """

    @node("nothing", title="Nothing", description="For a test.")
    def nothing(text: str) -> str | None:
        return None

    branch_into = "b" if none_into == "a" else "a"
    run = ran(
        {"id": "d", "node": "decide"},
        {"id": "n", "node": "nothing"},
        {"id": "p", "node": "pair"},
        {"id": "u", "node": "upper"},
        edges=(
            ("d.no", f"p.{branch_into}"),
            ("n.result", f"p.{none_into}"),
            ("p.result", "u.text"),
            ("d.yes", "u.text"),
        ),
        registry=registry_of(decide, nothing, pair, upper),
        ports={"inputs": {"decided": "d.text", "nothing": "n.text"}},
        decided="ok",
        nothing="z",
    )
    assert run.results["u"]["result"] == "OK"
    assert run.left_out == []


@pytest.mark.parametrize("collecting_first", [False, True])
@pytest.mark.parametrize(
    ("one_reads", "many_reads", "outcome"),
    [
        ("skipped", "none", "skipped"),
        ("none", "skipped", "skipped"),
        ("none", "none", "none input"),
    ],
)
def test_an_input_read_from_one_edge_and_a_collecting_input_keep_the_order_a_skip_and_a_none_are_seen_in(
    collecting_first, one_reads, many_reads, outcome
):
    """A skip wins over a ``None``, whichever input it is on. When both are ``None``, the first parameter is named.

    ``mixed`` gets ``one`` through a single edge, and ``many`` by collecting the loop over ``docs.result``. The test
    tries both orders of the two parameters. ``many`` ends up ``None`` or skipped because ``pair``, the node in the
    loop, reads a ``None`` or a skipped branch from outside the loop.
    """

    @node("nothing", title="Nothing", description="For a test.")
    def nothing(text: str) -> str | None:
        return None

    if collecting_first:

        @node("mixed", title="Mixed", description="For a test.")
        def mixed(many: Series[str], one: str) -> str:
            return one + "".join(many)
    else:

        @node("mixed", title="Mixed", description="For a test.")
        def mixed(one: str, many: Series[str]) -> str:
            return one + "".join(many)

    sources = {"skipped": ("decide", "no"), "none": ("nothing", "result")}
    (one_node, one_output), (outside_node, outside_output) = sources[one_reads], sources[many_reads]
    run = ran(
        {"id": "o", "node": one_node},
        {"id": "x", "node": outside_node},
        {"id": "s", "node": "docs"},
        {"id": "p", "node": "pair"},
        {"id": "m", "node": "mixed"},
        edges=(
            (f"o.{one_output}", "m.one"),
            ("s.result", "p.a"),
            (f"x.{outside_output}", "p.b"),
            ("p.result", "m.many"),
        ),
        registry=registry_of(decide, nothing, docs, pair, mixed),
        ports={"inputs": {"text": ["o.text", "x.text"], "docs": "s.text"}},
        text="ok",
        docs="a|b",
    )
    first = "many" if collecting_first else "one"
    states = json.loads(run.to_json())["outcomes"]["m"][
        "states"
    ]  # a call not made because of a None is saved with no state
    left_out = [n for n in run.left_out if n.loc == ("m",)]
    assert (states, left_out) == (
        (["skipped"], []) if outcome == "skipped" else ([None], [LeftOut(loc=("m",), input=first)])
    )


@pytest.mark.parametrize("waiting_into", ["a", "b"])
def test_a_skipped_input_skips_the_node_at_once_while_its_other_input_waits_for_a_person(
    waiting_into,
):
    """When one input is skipped and the other waits for a person, the node is skipped right away.

    It is skipped in the same ``resume()`` call, whichever parameter comes first. So the nodes downstream run while
    the question still waits.
    """

    @node("asking", title="Asking", description="For a test.", asks=True)
    def asking(text: str) -> str:
        raise Ask(f"What about {text}?")

    branch_into = "b" if waiting_into == "a" else "a"
    compiled = graph(
        {"id": "d", "node": "decide"},
        {"id": "q", "node": "asking"},
        {"id": "p", "node": "pair"},
        {"id": "u", "node": "upper"},
        edges=(
            ("d.no", f"p.{branch_into}"),
            ("q.result", f"p.{waiting_into}"),
            ("p.result", "u.text"),
            ("d.yes", "u.text"),
        ),
        registry=registry_of(decide, asking, pair, upper),
        inputs={"decided": "d.text", "asked": "q.text"},
    )
    run = compiled.run_sync({"decided": "ok", "asked": "z"})
    assert run.status == "waiting" and run.results["u"]["result"] == "OK"
    assert json.loads(run.to_json())["outcomes"]["p"]["states"] == [
        "skipped"
    ]  # skipped in this resume() call, before anyone answers
    done = run.answer(run.waiting[0], "yes").resume_sync()
    assert (
        done.status == "complete"
        and done.results["p"]["result"] is None
        and done.results["u"]["result"] == "OK"
    )


def test_both_branches_of_a_none_input_call_are_skipped():
    @node("branched", title="Branched", description="For a test.")
    def branched(email: str) -> YesNo:
        return YesNo(email, SKIPPED)

    run = ran(
        *CONTACTS,
        {"id": "b", "node": "branched"},
        {"id": "u", "node": "upper"},
        edges=(SPLIT_CONTACTS, ("r.result.email", "b.email"), ("b.yes", "u.text")),
        registry=registry_of(contacts, records, branched, upper),
        text=CSV,
    )
    assert run.results["b"] == {"yes": ["ida@x", None, "nina@x"], "no": [None, None, None]}
    assert run.results["u"]["result"] == ["IDA@X", None, "NINA@X"]
    assert [(n.loc[0], n.loc[1:]) for n in run.left_out] == [
        ("b", (1,))
    ]  # b was not called there, so no branch was taken and u is skipped


def test_a_branching_node_with_a_none_input_for_an_item_skips_both_branches_even_an_input_taking_none():
    """A branching node that isn't called for an item chooses no branch, so both branches are skipped there.

    ``d`` isn't called for Bo, whose email is ``None``. So ``y`` and ``n`` are skipped for Bo, even though their
    input takes ``None``.
    """
    run = ran(
        *CONTACTS,
        {"id": "d", "node": "decide"},
        {"id": "y", "node": "send-or-say"},
        {"id": "n", "node": "send-or-say"},
        {"id": "j", "node": "join"},
        edges=(
            SPLIT_CONTACTS,
            ("r.result.email", "d.text"),
            ("d.yes", "y.email"),
            ("d.no", "n.email"),
            ("y.result", "j.texts"),
            ("n.result", "j.texts"),
        ),
        text=CSV,
    )
    assert run.results["d"] == {"yes": ["ida@x", None, "nina@x"], "no": [None, None, None]}
    assert run.results["y"]["result"] == ["sent to ida@x", None, "sent to nina@x"] and run.results[
        "n"
    ]["result"] == [None, None, None]
    assert run.results["j"]["result"] == "sent to ida@x+sent to nina@x"
    assert run.left_out == [LeftOut(loc=("d", 1), input="text")]
    again = through_json(run).again_sync()
    assert (again.results["y"], again.results["n"], again.left_out) == (
        run.results["y"],
        run.results["n"],
        run.left_out,
    )


def test_a_branching_node_outside_loops_with_a_none_input_skips_the_nodes_on_its_branches():
    @node("nothing", title="Nothing", description="For a test.")
    def nothing() -> str | None:
        return None

    said = streamed(
        Run(
            graph(
                {"id": "n", "node": "nothing"},
                {"id": "d", "node": "decide"},
                {"id": "y", "node": "send-or-say"},
                edges=(("n.result", "d.text"), ("d.yes", "y.email")),
                registry=registry_of(nothing, decide, send_or_say),
            )
        )
    )
    run = said[-1].run
    assert (
        run.status == "complete"
        and run.results["y"]["result"] is None
        and run.left_out == [LeftOut(loc=("d",), input="text")]
    )
    assert [
        (e.loc, e.count.finished) for e in said if e.type == "node_complete" and e.count.skipped
    ] == [(("y",), 1)]


@dataclass(frozen=True)
class Noted:
    note: str
    extra: str = SKIPPED  # type: ignore[assignment]


def test_an_output_whose_default_is_skipped_is_a_skipped_branch_where_its_node_has_a_none_input():
    """An output whose default is ``SKIPPED`` is a branch. Where its node isn't called, that branch is skipped.

    Here ``d`` isn't called, because its input is ``None``. So ``extra`` is skipped, and ``y``, which reads it, is
    skipped. ``note`` is just ``None``, and ``z``, whose input takes ``None``, is called.
    """

    @node("nothing", title="Nothing", description="For a test.")
    def nothing() -> str | None:
        return None

    @node("noted", title="Noted", description="For a test.")
    def noted(text: str) -> Noted:
        return Noted(note=text, extra=text)

    run = graph(
        {"id": "n", "node": "nothing"},
        {"id": "d", "node": "noted"},
        {"id": "y", "node": "send-or-say"},
        {"id": "z", "node": "send-or-say"},
        edges=(("n.result", "d.text"), ("d.extra", "y.email"), ("d.note", "z.email")),
        registry=registry_of(nothing, noted, send_or_say),
        outputs={"y": "y.result", "z": "z.result"},
    ).run_sync()

    assert run.results["d"] == {"note": None, "extra": None}
    assert (run.results["y"]["result"], run.results["z"]["result"]) == (None, "no address")


def test_a_node_collecting_calls_that_read_a_table_from_outside_the_loop_is_called():
    """A collecting node runs when the calls it collects read a table from outside the loop.

    Whether collecting is skipped depends on the outcome of the node that returned the outer value. Conductor never
    compares the values themselves, since a table has no plain ``==``.
    """

    @node("with-height", title="With height", description="For a test.")
    def with_height(text: str, table: Table) -> str:
        return f"{text}{table.height}"

    run = ran(
        {"id": "c", "node": "contacts"},
        {"id": "s", "node": "split"},
        {"id": "h", "node": "with-height"},
        {"id": "j", "node": "join"},
        edges=(("s.result", "h.text"), ("c.result", "h.table"), ("h.result", "j.texts")),
        registry=registry_of(contacts, split, with_height, join),
        ports={"inputs": {"contacts": "c.text", "split": "s.text"}},
        contacts=CSV,
        split="a,b",
    )
    assert run.status == "complete" and run.results["j"]["result"] == "a3+b3"


@node(
    "maybe-template",
    title="Maybe template",
    description="``nothing`` returns ``None``, ``skip`` returns ``SKIPPED``.",
)
def maybe_template(kind: str) -> str | None:
    if kind == "skip":
        return SKIPPED
    if kind == "nothing":
        return None
    return kind


@node("count-texts", title="Count texts", description="For a test.")
def count_texts(values: Series[str]) -> int:
    return len(values)


@node("count-or-none", title="Count or none", description="For a test.")
def count_or_none(values: Series[str] | None) -> str:
    return "none" if values is None else str(len(values))


@node("pair-or-alone", title="Pair or alone", description="For a test.")
def pair_or_alone(a: str, b: str | None) -> str:
    return f"{a}+{b}"


def _pairs_with_an_outer_value(
    kind: str, reader: str = "pair", counter: str = "count-texts"
) -> Any:
    """Runs ``split -> pair -> count``, where ``pair.b`` is an outer value from ``maybe-template``.

    ``kind`` picks what ``maybe-template`` returns. ``"nothing"`` returns ``None``, ``"skip"`` returns ``SKIPPED``,
    and any other text is returned as the value.
    """
    return ran(
        {"id": "s", "node": "split"},
        {"id": "t", "node": "maybe-template"},
        {"id": "p", "node": reader},
        {"id": "n", "node": counter},
        edges=(("s.result", "p.a"), ("t.result", "p.b"), ("p.result", "n.values")),
        registry=registry_of(
            split, maybe_template, pair, pair_or_alone, count_texts, count_or_none
        ),
        text="a,b",
        kind=kind,
    )


def test_a_none_from_outside_the_loop_is_a_none_input_of_the_collecting_node_as_a_skip_skips_it():
    """A ``None`` from outside the loop leaves the collecting node not called, while a skip skips it.

    No call of ``pair`` was even tried, so a count of 0 would be wrong.
    """
    nothing = _pairs_with_an_outer_value("nothing")
    assert nothing.status == "complete" and nothing.results["n"]["result"] is None
    assert nothing.left_out == [
        LeftOut(loc=("p", 0), input="b"),
        LeftOut(loc=("p", 1), input="b"),
        LeftOut(loc=("n",), input="values"),
    ]
    assert through_json(nothing).again_sync().left_out == nothing.left_out
    skipped = _pairs_with_an_outer_value("skip")
    assert skipped.results["n"]["result"] is None and skipped.left_out == []
    assert _pairs_with_an_outer_value("x").results["n"]["result"] == 2


def test_a_collecting_input_that_takes_none_gets_the_none_from_outside_the_loop():
    assert (
        _pairs_with_an_outer_value("nothing", counter="count-or-none").results["n"]["result"]
        == "none"
    )


def test_a_none_from_outside_that_an_input_takes_gives_the_collecting_node_every_item():
    """``pair-or-alone`` takes ``None``, so it is called for every item, and ``count`` collects both results."""
    run = _pairs_with_an_outer_value("nothing", reader="pair-or-alone")
    assert run.results["n"]["result"] == 2 and run.left_out == []


def test_a_none_per_item_is_left_out_and_none_for_every_item_collects_an_empty_series():
    run = ran(
        *CONTACTS,
        {"id": "u", "node": "upper"},
        {"id": "n", "node": "count-texts"},
        edges=(SPLIT_CONTACTS, ("r.result.email", "u.text"), ("u.result", "n.values")),
        registry=registry_of(contacts, records, upper, count_texts),
        text="Bo,;Cy,",
    )
    assert run.results["n"]["result"] == 0 and [n.loc for n in run.left_out] == [
        ("u", 0),
        ("u", 1),
    ]


def test_a_table_not_returned_for_an_item_given_none_is_not_split_so_its_count_is_a_none_input():
    run = ran(
        *CONTACTS,
        {"id": "i", "node": "invoices"},
        {"id": "l", "node": "invoice-lines"},
        {"id": "n", "node": "count"},
        edges=(
            SPLIT_CONTACTS,
            ("r.result.email", "i.text"),
            ("i.result", "l.table"),
            ("l.result.vendor", "n.values"),
        ),
        text="Ida,a:1;Bo,",
    )
    assert run.results["n"]["result"] == [1, None]
    assert run.results["i"]["result"][1] is None  # invoices was not called for Bo


@node("zipped", title="Zipped", description="For a test.")
def zipped(a: Series[str], b: Series[str]) -> str:
    return "|".join(x + y for x, y in zip(a, b, strict=True))


def test_two_inputs_collecting_one_series_leave_out_the_same_none_item():
    run = ran(
        *CONTACTS,
        {"id": "z", "node": "zipped"},
        edges=(SPLIT_CONTACTS, ("r.result.name", "z.a"), ("r.result.email", "z.b")),
        registry=registry_of(contacts, records, zipped),
        text=CSV,
    )
    assert run.results["z"]["result"] == "Idaida@x|Ninanina@x"


def test_a_node_downstream_of_a_none_input_call_is_one_too():
    CALLED.clear()
    run = ran(
        *CONTACTS,
        {"id": "u", "node": "upper"},
        {"id": "v", "node": "upper"},
        edges=(SPLIT_CONTACTS, ("r.result.email", "u.text"), ("u.result", "v.text")),
        text=CSV,
    )
    assert run.results["v"]["result"] == ["IDA@X", None, "NINA@X"]
    assert len(CALLED) == 4
    assert [(n.loc[0], n.loc[1:]) for n in run.left_out] == [("u", (1,)), ("v", (1,))]


def test_a_none_item_is_left_out_of_every_collecting_input_so_they_stay_paired():
    @node("none-for-underscore", title="None for underscore", description="For a test.")
    def none_for_underscore(text: str) -> Series[str | None]:
        return [None if x == "_" else x for x in text.split(",")]

    @node("ask", title="Ask", description="For a test.")
    def ask(text: str) -> str | None:
        return text + "?"

    @node("paired", title="Paired", description="For a test.")
    def paired(a: Series[str], b: Series[str | None]) -> str:
        return str(list(zip(a, b, strict=True)))

    run = ran(
        {"id": "a", "node": "none-for-underscore"},
        {"id": "b", "node": "ask"},
        {"id": "z", "node": "paired"},
        edges=(("a.result", "b.text"), ("a.result", "z.a"), ("b.result", "z.b")),
        registry=registry_of(none_for_underscore, ask, paired),
        text="1,_,3",
    )
    assert run.results["z"]["result"] == str([("1", "1?"), ("3", "3?")])


def test_collecting_a_series_not_returned_for_a_none_item_is_a_none_input_not_an_empty_series():
    """A document that is ``None`` is not an empty document.

    Its count isn't called with an empty Series. It isn't called at all, and ``left_out`` says which input got
    the ``None``.
    """

    @node("docs", title="Docs", description="For a test.")
    def docs(text: str) -> Series[str | None]:
        return [None if x == "-" else x for x in text.split(";")]

    @node("lines", title="Lines", description="For a test.")
    def lines(text: str) -> Series[str]:
        return [x for x in text.split(",") if x]

    @node("count", title="Count", description="For a test.")
    def count(items: Series[str]) -> int:
        return len(items)

    @node("width", title="Width", description="For a test.")
    def width(table: Table) -> int:
        return table.width

    @node("as_table", title="As table", description="For a test.")
    def as_table(text: str) -> Table:
        return pl.DataFrame({"part": text.split(",")})

    @node("total", title="Total", description="For a test.")
    def total(ns: Series[int]) -> int:
        return sum(ns)

    reg = registry_of(docs, lines, count, width, as_table, total)
    compiled = Graph.compile(
        GraphRecord(
            inputs={"text": GraphInputRecord()},
            nodes={
                "d": NodeRecord(node="docs", inputs={"text": input_entry({"graph_input": "text"})}),
                "l": NodeRecord(
                    node="lines", inputs={"text": input_entry({"sources": [Source("d", "result")]})}
                ),
                "c": NodeRecord(
                    node="count",
                    inputs={"items": input_entry({"sources": [Source("l", "result")]})},
                ),
                "t": NodeRecord(
                    node="total", inputs={"ns": input_entry({"sources": [Source("c", "result")]})}
                ),
                "a": NodeRecord(
                    node="as_table",
                    inputs={"text": input_entry({"sources": [Source("d", "result")]})},
                ),
                "w": NodeRecord(
                    node="width",
                    inputs={"table": input_entry({"sources": [Source("a", "result")]})},
                ),
            },
        ),
        reg,
    )
    run = compiled.run_sync({"text": "a,b;-;c;"})

    assert run.results["c"]["result"] == [
        2,
        None,
        1,
        0,
    ]  # the last document is empty, so it has 0 lines and is still counted
    assert run.results["w"]["result"] == [1, None, 1, 1]
    assert run.results["t"]["result"] == 3
    assert {(n.loc[0], n.loc[1:], n.input) for n in run.left_out} >= {
        ("c", (1,), "items"),
        ("w", (1,), "table"),
    }


# -- loops, outer values and collecting --------------------------------------------------------

THREE_LEVELS = (
    {"id": "docs", "node": "split", "constants": {"sep": "|"}},
    {"id": "paras", "node": "split", "constants": {"sep": ";"}},
    {"id": "lines", "node": "split"},
)
THREE_EDGES = (("docs.result", "paras.text"), ("paras.result", "lines.text"))


@node("labelled", title="Labelled", description="For a test.")
def labelled(label: str, texts: Series[str]) -> str:
    return f"{label}={','.join(texts)}"


@node("two-series", title="Two series", description="For a test.")
def two_series(a: Series[str], b: Series[str]) -> str:
    return f"{','.join(a)}+{','.join(b)}"


@node("joined-beside", title="Joined beside", description="For a test.")
def joined_beside(items: Series[str], at: str) -> str:
    return f"{at}:{'+'.join(items)}"


DEEP = registry_of(split, labelled, two_series, joined_beside, show)


def test_each_series_output_of_a_node_starts_its_own_loop_of_its_own_length():
    @dataclass(frozen=True)
    class Both:
        a: Series[str]
        b: Series[str]

    @node("uneven", title="Uneven", description="For a test.")
    def uneven(text: str) -> Both:
        return Both(a=["x"], b=("y", "z"))  # any sequence will do

    run = ran(
        {"id": "u", "node": "uneven"},
        {"id": "ua", "node": "upper"},
        {"id": "ub", "node": "upper"},
        edges=(("u.a", "ua.text"), ("u.b", "ub.text")),
        registry=registry_of(uneven, upper),
        ports={"outputs": {"a": "ua.result", "b": "ub.result"}},
        text="t",
    )
    assert {k: v.loops_over for k, v in run.graph.describe().nodes.items()} == {
        "u": None,
        "ua": Source("u", "a"),
        "ub": Source("u", "b"),
    }
    assert (run.results["u"]["a"], run.results["u"]["b"]) == (["x"], ["y", "z"])
    assert (run.results["ua"]["result"], run.results["ub"]["result"]) == (["X"], ["Y", "Z"])


def test_a_node_receives_a_plain_list_and_may_return_any_sequence():
    seen = []

    @node("tuple-split", title="Tuple split", description="For a test.")
    def tuple_split(text: str) -> Series[str]:
        return tuple(text.split(","))

    @node("collect", title="Collect", description="For a test.")
    def collect(parts: Series[str]) -> str:
        seen.append(type(parts))
        return "+".join(parts)

    run = ran(
        {"id": "s", "node": "tuple-split"},
        {"id": "c", "node": "collect"},
        edges=(("s.result", "c.parts"),),
        registry=registry_of(tuple_split, collect),
        text="a,b",
    )
    assert run.results == {"s": {"result": ["a", "b"]}, "c": {"result": "a+b"}}
    assert seen == [list]


def test_a_polars_series_returned_for_a_series_output_is_its_values():
    @node("lengths", title="Lengths", description="For a test.")
    def lengths(text: str) -> Series[int]:
        return pl.Series([len(word) for word in text.split()])

    assert Graph.compile(make_graph(lengths), registry_of(lengths)).run_sync(
        {"text": "a bb ccc"}
    ).outputs == {"result": [1, 2, 3]}


def test_an_outer_value_is_the_same_on_each_call_inside_the_loop():
    run = ran(
        {"id": "docs", "node": "split"},
        {"id": "prefix", "node": "upper"},
        {"id": "p", "node": "pair"},
        edges=(("prefix.result", "p.a"), ("docs.result", "p.b")),
        ports={"inputs": {"docs": "docs.text", "prefix": "prefix.text"}},
        docs="a,b",
        prefix="p",
    )
    assert run.graph.describe().nodes["p"].loops_over == Source("docs", "result")
    assert run.results["p"]["result"] == ["P:a", "P:b"]


def test_a_document_is_the_outer_value_of_each_call_for_one_of_its_lines():
    run = ran(
        {"id": "docs", "node": "split", "constants": {"sep": "|"}},
        {"id": "lines", "node": "split", "constants": {"sep": "/"}},
        {"id": "p", "node": "pair"},
        edges=(("docs.result", "lines.text"), ("lines.result", "p.a"), ("docs.result", "p.b")),
        text="a/b|c",
    )
    assert run.graph.describe().nodes["p"].loops_over == Source("lines", "result")
    assert run.results["p"]["result"] == [["a:a/b", "b:a/b"], ["c:c"]]


@node("words", title="Words", description="For a test.")
def _words(text: str) -> Series[str]:
    return text.split()


@node("letters", title="Letters", description="For a test.")
def _letters(text: str) -> Series[str]:
    return list(text)


@node("gather", title="Gather", description="For a test.")
def _gather(texts: Series[str]) -> Series[str]:
    return list(texts)


@node("rank", title="Rank", description="For a test.")
def _rank(word: str, everyone: Series[str]) -> int:
    return sorted(everyone).index(word.upper())


def _one_value_problems(graph: Graph[Any]) -> list[tuple[Any, ...]]:
    """Returns each problem's type, ``loc`` and message."""
    return [(p.type, p.loc, p.msg) for p in graph.problems]


def test_one_value_per_word_into_a_series_input_is_a_type_mismatch_and_collecting_first_runs():
    registry = registry_of(_words, upper, _gather, _rank)
    ranked = make_graph(
        _words,
        upper,
        _rank,
        edges=[
            ("words.result", "upper.text"),
            ("words.result", "rank.word"),
            ("upper.result", "rank.everyone"),
        ],
    )
    assert _one_value_problems(Graph.compile(ranked, registry)) == [
        (
            "type_mismatch_series_given_one_value",
            ("nodes", "rank", "inputs", "everyone"),
            "'upper.result' gives each call of 'rank' one str, but 'rank.everyone' takes a Series of str. "
            "To give it every item of a loop, collect them first in a node outside the loop that takes a "
            "Series. Else make it an input that takes one str.",
        )
    ]
    collected_first = make_graph(
        _words,
        upper,
        _gather,
        _rank,
        edges=[
            ("words.result", "upper.text"),
            ("upper.result", "gather.texts"),
            ("words.result", "rank.word"),
            ("gather.result", "rank.everyone"),
        ],
    )
    assert Graph.compile(collected_first, registry).run_sync({"text": "c a b"}).outputs == {
        "result": [2, 0, 1]
    }


def test_a_series_input_given_one_value_per_word_by_another_input_is_refused_flat_and_inside_a_subgraph_alike():
    @node("both", title="Both", description="For a test.")
    def both(a: Series[str], b: Series[str]) -> str:
        return f"{'|'.join(a)}:{''.join(b)}"

    @node("both", title="Both", description="For a test.")
    def both_declared_one(a: str, b: Series[str]) -> str:
        return f"{a}:{''.join(b)}"

    def drawn(both_node: Any) -> tuple[Any, Any, Any]:
        flat = make_graph(
            _words,
            upper,
            _letters,
            both_node,
            edges=[
                ("words.result", "upper.text"),
                ("words.result", "letters.text"),
                ("upper.result", "both.a"),
                ("letters.result", "both.b"),
            ],
        )
        per_word = subgraph(
            "per-word",
            make_graph(
                upper,
                _letters,
                both_node,
                edges=[("upper.result", "both.a"), ("letters.result", "both.b")],
                inputs={"text": ["upper.text", "letters.text"]},
            ),
            title="Per word",
            description="For a test.",
        )
        in_subgraph = make_graph(_words, per_word, edges=[("words.result", "per-word.text")])
        registry = registry_of(_words, upper, _letters, both_node, per_word)
        return registry, (flat, in_subgraph), per_word.graph

    registry, (flat, in_subgraph), inside = drawn(both)
    refused = _one_value_problems(Graph.compile(flat, registry))
    assert [problem[:2] for problem in refused] == [
        ("type_mismatch_series_given_one_value", ("nodes", "both", "inputs", "a"))
    ]
    assert _one_value_problems(Graph.compile(inside, registry)) == refused
    assert not Graph.compile(in_subgraph, registry).is_runnable
    registry, (flat, in_subgraph), _ = drawn(both_declared_one)
    for record in (flat, in_subgraph):
        assert Graph.compile(record, registry).run_sync({"text": "ab c"}).outputs == {
            "result": ["AB:ab", "C:c"]
        }


def test_a_subgraph_called_per_word_that_collects_a_value_it_makes_once_is_refused_and_taking_the_series_runs():
    rank_one = subgraph(
        "rank-one",
        make_graph(
            upper,
            _rank,
            edges=[("upper.result", "rank.everyone")],
            inputs={"word": ["upper.text", "rank.word"]},
        ),
        title="Rank one",
        description="For a test.",
    )
    rank_among = subgraph(
        "rank-among", make_graph(_rank), title="Rank among", description="For a test."
    )  # its graph inputs are rank's: word, and everyone as a Series
    registry = registry_of(_words, upper, _gather, _rank, rank_one, rank_among)
    per_word = make_graph(_words, rank_one, edges=[("words.result", "rank-one.word")])
    refused = Graph.compile(per_word, registry).problems
    assert [(p.type, p.loc) for p in refused] == [("subgraph_has_problems", ("nodes", "rank-one"))]
    assert [(p.type, p.loc) for p in Graph.compile(rank_one.graph, registry).problems] == [
        ("type_mismatch_series_given_one_value", ("nodes", "rank", "inputs", "everyone"))
    ]
    takes_the_series = make_graph(
        _words,
        upper,
        _gather,
        rank_among,
        edges=[
            ("words.result", "upper.text"),
            ("upper.result", "gather.texts"),
            ("words.result", "rank-among.word"),
            ("gather.result", "rank-among.everyone"),
        ],
    )
    assert Graph.compile(takes_the_series, registry).run_sync({"text": "c a b"}).outputs == {
        "result": [2, 0, 1]
    }


def test_every_edge_that_gives_a_series_input_one_value_is_a_problem_a_script_can_list_by_its_source():
    @node("title", title="Title", description="For a test.")
    def title(text: str) -> str:
        return text.title()

    registry = registry_of(upper, title, join)
    graph = Graph.compile(
        make_graph(
            upper,
            title,
            ("join-upper", join),
            ("join-title", join),
            edges=[("upper.result", "join-upper.texts"), ("title.result", "join-title.texts")],
            inputs={"text": ["upper.text", "title.text"]},
            outputs={"upper": "join-upper.result", "title": "join-title.result"},
        ),
        registry,
    )  # compiling reports them, it doesn't raise
    one_value = sorted(
        (problem.ctx["source"], problem.loc)
        for problem in graph.problems
        if problem.type == "type_mismatch_series_given_one_value"
    )
    assert one_value == [
        ("title.result", ("nodes", "join-title", "inputs", "texts")),
        ("upper.result", ("nodes", "join-upper", "inputs", "texts")),
    ]


def test_a_series_input_downstream_of_an_input_not_wired_yet_gets_the_problem_it_has_as_drawn():
    half_drawn = GraphRecord(
        nodes={
            "upper": NodeRecord(node="upper"),
            "join": NodeRecord(
                node="join",
                inputs={"texts": input_entry({"sources": [Source(node="upper", output="result")]})},
            ),
        }
    )  # upper.text may yet be wired to a loop, which would make join collect
    problems = Graph.compile(half_drawn, registry_of(upper, join)).problems
    assert sorted((p.type, p.loc) for p in problems) == [
        ("input_has_no_value", ("nodes", "upper", "inputs", "text")),
        ("type_mismatch_series_given_one_value", ("nodes", "join", "inputs", "texts")),
    ]


def test_an_invalid_constant_upstream_does_not_hide_a_one_value_downstream():
    @node("repeat", title="Repeat", description="For a test.")
    def repeat(text: str, times: int) -> str:
        return text * times

    record = make_graph(
        repeat,
        join,
        edges=[("repeat.result", "join.texts")],
        constants={"repeat.text": "a", "repeat.times": "many"},
    )
    problems = Graph.compile(record, registry_of(repeat, join)).problems
    assert sorted((p.type, p.loc) for p in problems) == [
        ("invalid_value", ("nodes", "repeat", "inputs", "times")),
        ("type_mismatch_series_given_one_value", ("nodes", "join", "inputs", "texts")),
    ]


def test_a_subgraph_collecting_a_node_it_calls_once_is_refused_on_its_own_and_per_word_while_flat_the_loop_is_collected():
    shout_all = subgraph(
        "shout-all",
        make_graph(
            upper, join, edges=[("upper.result", "join.texts")], inputs={"text": "upper.text"}
        ),
        title="Shout all",
        description="For a test.",
    )
    registry = registry_of(_words, upper, join, shout_all)
    own_record = make_graph(
        upper, join, edges=[("upper.result", "join.texts")], inputs={"text": "upper.text"}
    )
    per_word = make_graph(_words, shout_all, edges=[("words.result", "shout-all.text")])
    flat = make_graph(
        _words, upper, join, edges=[("words.result", "upper.text"), ("upper.result", "join.texts")]
    )

    def refused(record: Any) -> list[tuple[Any, ...]]:
        return [(p.type, p.loc) for p in Graph.compile(record, registry).problems]

    assert refused(own_record) == [
        ("type_mismatch_series_given_one_value", ("nodes", "join", "inputs", "texts"))
    ]
    assert refused(per_word) == [("subgraph_has_problems", ("nodes", "shout-all"))]
    assert Graph.compile(flat, registry).run_sync({"text": "a b"}).outputs == {"result": "A+B"}


def test_a_table_input_wired_to_any_made_once_per_call_takes_it_as_a_whole_table_flat_and_inside_a_subgraph():
    class Name(TypedDict):
        name: str

    @node("as-any", title="As any", description="For a test.")
    def as_any(text: str) -> Any:
        return [{"name": letter} for letter in text]

    @node("count", title="Count", description="For a test.")
    def count(word: str, names: Table[Name]) -> str:
        return f"{word}:{names.height}"

    count_letters = subgraph(
        "count-letters",
        make_graph(
            as_any,
            count,
            edges=[("as-any.result", "count.names")],
            inputs={"word": ["as-any.text", "count.word"]},
        ),
        title="Count letters",
        description="For a test.",
    )
    registry = registry_of(_words, as_any, count, count_letters)
    flat = make_graph(
        _words,
        as_any,
        count,
        edges=[
            ("words.result", "as-any.text"),
            ("words.result", "count.word"),
            ("as-any.result", "count.names"),
        ],
    )
    in_subgraph = make_graph(_words, count_letters, edges=[("words.result", "count-letters.word")])
    for record in (flat, in_subgraph):
        assert Graph.compile(record, registry).run_sync({"text": "ab c"}).outputs == {
            "result": ["ab:2", "c:1"]
        }


def test_a_series_input_given_a_constant_list_or_its_default_gets_it_whole_in_one_call():
    @node("join-or-nothing", title="Join or nothing", description="For a test.")
    def join_or_nothing(texts: Series[str] = ()) -> str:
        return "+".join(texts) or "nothing"

    reg = registry_of(join, join_or_nothing)
    run = ran(
        {"id": "typed", "node": "join", "constants": {"texts": ["a", "b"]}},
        {"id": "absent", "node": "join-or-nothing"},
        registry=reg,
        ports={"outputs": {"typed": "typed.result", "absent": "absent.result"}},
    )
    assert {k: v.loops_over for k, v in run.graph.describe().nodes.items()} == {
        "typed": None,
        "absent": None,
    }
    assert run.results == {"typed": {"result": "a+b"}, "absent": {"result": "nothing"}}


def test_a_closed_list_input_is_one_value_with_its_list_and_with_its_default():
    @node("tags", title="Tags", description="For a test.")
    def tags(tags: list[str] = ["x"]) -> str:  # noqa: B006
        return "|".join(tags)

    reg = registry_of(tags)
    assert ran(
        {"id": "t", "node": "tags", "constants": {"tags": ["a", "b", "c"]}}, registry=reg
    ).outputs == {"result": "a|b|c"}
    assert ran({"id": "t", "node": "tags"}, registry=reg).outputs == {"result": "x"}


def test_collecting_ends_one_loop_so_a_node_reading_a_document_and_its_lines_runs_per_paragraph():
    @node("deep", title="Deep", description="For a test.")
    def deep(doc: str, lines: Series[str]) -> str:
        return f"{doc}:{len(lines)}"

    run = ran(
        *THREE_LEVELS,
        {"id": "d", "node": "deep"},
        edges=(*THREE_EDGES, ("docs.result", "d.doc"), ("lines.result", "d.lines")),
        registry=registry_of(split, deep),
        text="a,b;c|d",
    )
    assert run.graph.describe().nodes["d"].loops_over == Source("paras", "result")
    assert run.results["d"]["result"] == [["a,b;c:2", "a,b;c:1"], ["d:1"]]


def test_a_node_per_paragraph_collects_only_that_paragraphs_lines():
    run = ran(
        *THREE_LEVELS,
        {"id": "n", "node": "labelled"},
        edges=(*THREE_EDGES, ("paras.result", "n.label"), ("lines.result", "n.texts")),
        registry=DEEP,
        text="a,b;c|d",
    )
    assert run.results["n"]["result"] == [["a,b=a,b", "c=c"], ["d=d"]]


def test_two_inputs_collecting_at_different_depths_run_the_node_in_the_deeper_loop():
    """When two inputs collect at different depths, the node runs in the deeper loop.

    ``a`` collects a document's paragraphs and ``b`` a paragraph's lines. So the node is called once per paragraph.
    """
    run = ran(
        *THREE_LEVELS,
        {"id": "n", "node": "two-series"},
        edges=(*THREE_EDGES, ("paras.result", "n.a"), ("lines.result", "n.b")),
        registry=DEEP,
        text="a,b;c|d",
    )
    assert run.graph.describe().nodes["n"].loops_over == Source("paras", "result")
    assert run.results["n"]["result"] == [["a,b,c+a,b", "a,b,c+c"], ["d+d"]]


def test_a_document_with_no_lines_is_called_with_an_empty_series():
    run = ran(
        {"id": "docs", "node": "split", "constants": {"sep": "|"}},
        {"id": "lines", "node": "split"},
        {"id": "n", "node": "labelled"},
        edges=(
            ("docs.result", "lines.text"),
            ("docs.result", "n.label"),
            ("lines.result", "n.texts"),
        ),
        registry=DEEP,
        text="a||b",
    )
    assert run.results["n"]["result"] == ["a=a", "=", "b=b"]


def test_a_series_read_whole_beside_its_own_items_is_the_whole_series_on_each_call():
    run = ran(
        {"id": "s", "node": "split"},
        {"id": "j", "node": "joined-beside"},
        edges=(("s.result", "j.items"), ("s.result", "j.at")),
        registry=DEEP,
        text="a,b",
    )
    assert run.graph.describe().nodes["j"].loops_over == Source("s", "result")
    assert run.results["j"]["result"] == ["a:a+b", "b:a+b"]


def test_collecting_another_series_gives_an_outer_value_beside_the_loop_the_node_is_in():
    run = ran(
        {"id": "s", "node": "split"},
        {"id": "o", "node": "split"},
        {"id": "j", "node": "joined-beside"},
        edges=(("o.result", "j.items"), ("s.result", "j.at")),
        registry=DEEP,
        ports={"inputs": {"at": "s.text", "items": "o.text"}},
        at="a,b",
        items="x,y",
    )
    assert run.results["j"]["result"] == ["a:x+y", "b:x+y"]


def test_a_documents_keywords_collected_are_beside_each_of_its_invoices_also_after_json():
    """Each invoice gets all the keywords of its own document, also after a round trip through JSON.

    The keywords are collected once per document.
    """

    @dataclass(frozen=True)
    class Parts:
        invoices: Series[str]
        keywords: Series[str]

    @node("parts", title="Parts", description="For a test.")
    def parts(text: str) -> Parts:
        head, _, tail = text.partition(":")
        return Parts(head.split(","), tail.split(","))

    @node("beside", title="Beside", description="For a test.")
    def beside(invoice: str, keywords: Series[str]) -> str:
        return f"{invoice}[{'/'.join(keywords)}]"

    reg = registry_of(split, parts, beside)
    nodes = (
        {"id": "docs", "node": "split", "constants": {"sep": "|"}},
        {"id": "p", "node": "parts"},
        {"id": "b", "node": "beside"},
    )
    edges = (("docs.result", "p.text"), ("p.invoices", "b.invoice"), ("p.keywords", "b.keywords"))
    run = ran(*nodes, edges=edges, registry=reg, text="i1,i2:k1,k2|i3:k3")

    assert run.results["b"]["result"] == [["i1[k1/k2]", "i2[k1/k2]"], ["i3[k3]"]]
    assert through_json(run).results == run.results
    assert run.graph.describe().nodes["b"].loops_over == Source("p", "invoices")


def test_two_series_outputs_of_one_node_and_two_series_under_one_document_never_pair_up():
    @dataclass(frozen=True)
    class Two:
        a: Series[str]
        b: Series[str]

    @node("two", title="Two", description="For a test.")
    def two(text: str) -> Two:
        return Two([text], [text])

    reg = registry_of(two, split, pair)
    assert problems(
        {"id": "t", "node": "two"},
        {"id": "p", "node": "pair"},
        edges=(("t.a", "p.a"), ("t.b", "p.b")),
        registry=reg,
    ) == ["series_not_nested"]
    assert problems(
        {"id": "s", "node": "split"},
        {"id": "x", "node": "split"},
        {"id": "y", "node": "split"},
        {"id": "p", "node": "pair"},
        edges=(
            ("s.result", "x.text"),
            ("s.result", "y.text"),
            ("x.result", "p.a"),
            ("y.result", "p.b"),
        ),
        registry=reg,
    ) == ["series_not_nested"]


def test_each_input_in_describe_says_how_it_receives_on_each_call_of_its_node():
    compiled = graph(
        {"id": "s", "node": "split"},
        {"id": "u", "node": "upper"},
        {"id": "j", "node": "join"},
        {"id": "p", "node": "pair", "constants": {"b": "x"}},
        {"id": "k", "node": "pair"},
        edges=(
            ("s.result", "u.text"),
            ("u.result", "j.texts"),
            ("u.result", "p.a"),
            ("j.result", "k.a"),
            ("u.result", "k.b"),
        ),
        outputs={"p": "p.result", "k": "k.result"},
    )
    nodes = compiled.describe().nodes

    def source_of(node_id: str) -> dict[str, tuple[str, str | None]]:
        return {
            i.port.name: (i.source.mode, i.source.series) for i in nodes[node_id].inputs.values()
        }

    assert nodes["j"].loops_over is None
    assert nodes["u"].loops_over == Source("s", "result")
    assert source_of("u") == {"text": ("item", Source("s", "result"))}
    assert source_of("j") == {"texts": ("collected", Source("s", "result"))}
    assert source_of("p") == {"a": ("item", Source("s", "result")), "b": ("constant", None)}
    assert source_of("k") == {"a": ("outer_value", None), "b": ("item", Source("s", "result"))}
    assert nodes["k"].loops_over == Source(
        "s", "result"
    )  # a node reading an outer value is still in the loop
    assert source_of("s") == {
        "text": ("graph_input", None),
        "sep": ("constant", None),
    }  # sep has only its default


def test_describe_writes_how_often_a_node_runs_and_where_an_input_gets_its_value_as_this_json():
    compiled = graph(
        {"id": "s", "node": "split"},
        {"id": "u", "node": "upper"},
        {"id": "j", "node": "join"},
        edges=(("s.result", "u.text"), ("u.result", "j.texts")),
    )
    nodes = compiled.describe().model_dump(mode="json")["nodes"]
    assert set(nodes["u"]) == {
        "node",
        "version",
        "found",
        "loops_over",
        "inputs",
        "outputs",
        "deprecated",
    }
    assert {node_id: node["loops_over"] for node_id, node in nodes.items()} == {
        "s": None,
        "u": {"node": "s", "output": "result"},
        "j": None,
    }
    assert nodes["u"]["inputs"]["text"]["source"] == {
        "mode": "item",
        "series": {"node": "s", "output": "result"},
    }
    assert nodes["j"]["inputs"]["texts"]["source"] == {
        "mode": "collected",
        "series": {"node": "s", "output": "result"},
    }


# -- no items, and skips upstream of a loop ----------------------------------------------------


def test_a_node_in_a_loop_over_an_empty_series_never_starts_and_collecting_gets_an_empty_series():
    compiled = graph(
        {"id": "s", "node": "split"},
        {"id": "u", "node": "upper"},
        {"id": "j", "node": "join"},
        edges=(("s.result", "u.text"), ("u.result", "j.texts")),
    )

    said = streamed(Run(compiled, {"text": ""}))
    assert [e.type for e in said if getattr(e, "loc", None) == ("u",)] == [
        "node_complete"
    ]  # never started
    run = said[-1].run
    assert (
        run.status == "complete"
        and run.results["u"]["result"] == []
        and run.results["j"]["result"] == ""
    )
    assert through_json(run).results["u"]["result"] == []


def test_a_skipped_branch_skips_the_node_downstream_which_is_never_called():
    @node("always-fail", title="Always fail", description="For a test.")
    def always_fail(text: str) -> str:
        raise ValueError("never")

    run = ran(
        {"id": "g", "node": "decide"},
        {"id": "y", "node": "upper"},
        {"id": "n", "node": "always-fail"},
        edges=(("g.yes", "y.text"), ("g.no", "n.text")),
        registry=registry_of(decide, upper, always_fail),
        ports={"outputs": {"yes": "y.result", "no": "n.result"}},
        text="hey",
    )
    assert (run.status, run.results["y"]["result"], run.results["n"]["result"]) == (
        "complete",
        "HEY",
        None,
    )


def test_a_series_never_returned_leaves_nodes_downstream_without_results_also_after_json():
    for nodes, edges in (
        (({"id": "s", "node": "split"},), (("g.yes", "s.text"), ("s.result", "u.text"))),
        (CONTACTS, (("g.yes", "c.text"), SPLIT_CONTACTS, ("r.result.name", "u.text"))),
    ):
        run = ran(
            {"id": "g", "node": "decide"},
            *nodes,
            {"id": "u", "node": "upper"},
            edges=edges,
            text="no",
        )
        assert (
            run.results["u"]["result"] is None and through_json(run).results["u"]["result"] is None
        )


def test_no_items_collect_an_empty_series():
    empty = ran(
        {"id": "a", "node": "split"},
        {"id": "j", "node": "join"},
        edges=(("a.result", "j.texts"),),
        text="",
    )
    assert empty.results["j"]["result"] == ""


def test_a_skipped_series_node_has_no_items_so_everything_downstream_is_skipped():
    run = ran(
        {"id": "g", "node": "decide"},
        {"id": "docs", "node": "split"},
        {"id": "u", "node": "upper"},
        {"id": "j", "node": "join"},
        edges=(("g.no", "docs.text"), ("docs.result", "u.text"), ("u.result", "j.texts")),
        text="a,b",
    )
    assert (
        run.results["docs"]["result"] is None
        and run.results["u"]["result"] is None
        and run.results["j"]["result"] is None
    )


def test_a_skipped_branch_outside_the_loop_skips_collecting_but_per_item_collects_an_empty_series():
    CALLED.clear()
    outside = ran(
        {"id": "b", "node": "decide"},
        {"id": "s", "node": "split"},
        {"id": "j", "node": "join"},
        edges=(("b.no", "s.text"), ("s.result", "j.texts")),
        text="yes",
    )
    assert outside.results["j"]["result"] is None and CALLED == []

    per_item = ran(
        {"id": "s", "node": "split"},
        {"id": "b", "node": "decide"},
        {"id": "j", "node": "join"},
        {"id": "p", "node": "pair"},
        edges=(
            ("s.result", "b.text"),
            ("b.no", "j.texts"),
            ("s.result", "p.a"),
            ("j.result", "p.b"),
        ),
        text="p,q",
    )
    assert per_item.results["j"]["result"] == "" and CALLED == [
        "join []"
    ]  # called once, with an empty Series, since neither item went down the no branch
    assert per_item.results["p"]["result"] == ["p:", "q:"]


def test_a_skip_for_one_document_reaches_the_calls_for_its_lines_and_the_other_document_runs():
    run = ran(
        {"id": "d", "node": "split", "constants": {"sep": "|"}},
        {"id": "g", "node": "decide"},
        {"id": "l", "node": "split"},
        {"id": "t", "node": "pair"},
        {"id": "u", "node": "upper"},
        edges=(
            ("d.result", "g.text"),
            ("d.result", "l.text"),
            ("l.result", "t.a"),
            ("g.yes", "t.b"),
            ("t.result", "u.text"),
        ),
        text="a,b|c,no",
    )
    assert run.graph.describe().nodes["u"].loops_over == Source("l", "result")
    assert run.results["u"]["result"] == [["A:A,B", "B:A,B"], None]


def test_a_skip_for_one_document_skips_collecting_its_lines_also_after_json():
    run = ran(
        {"id": "d", "node": "split", "constants": {"sep": "|"}},
        {"id": "g", "node": "decide"},
        {"id": "l", "node": "split"},
        {"id": "p", "node": "pair"},
        {"id": "j", "node": "join"},
        edges=(
            ("d.result", "g.text"),
            ("d.result", "l.text"),
            ("l.result", "p.a"),
            ("g.yes", "p.b"),
            ("p.result", "j.texts"),
        ),
        text="x|y,no",
    )
    assert run.results["j"]["result"] == ["x:x", None]
    assert through_json(run).results["j"]["result"] == ["x:x", None]


def test_a_skip_upstream_of_an_empty_series_skips_the_collecting_node():
    run = ran(
        {"id": "d", "node": "split", "constants": {"sep": "|"}},
        {"id": "g", "node": "decide"},
        {"id": "l", "node": "split"},
        {"id": "t", "node": "pair"},
        {"id": "m", "node": "split"},
        {"id": "x", "node": "pair"},
        {"id": "j", "node": "join"},
        edges=(
            ("d.result", "g.text"),
            ("d.result", "l.text"),
            ("l.result", "t.a"),
            ("g.yes", "t.b"),
            ("l.result", "m.text"),
            ("t.result", "x.a"),
            ("m.result", "x.b"),
            ("x.result", "j.texts"),
        ),
        text="p,no",
    )
    assert run.graph.describe().nodes["j"].loops_over == Source("l", "result")
    assert run.results["j"]["result"] == [None]


def test_a_document_on_the_skipped_branch_has_no_lines_and_collecting_them_is_skipped():
    run = ran(
        {"id": "docs", "node": "split", "constants": {"sep": "|"}},
        {"id": "g", "node": "decide"},
        {"id": "lines", "node": "split"},
        {"id": "up", "node": "upper"},
        {"id": "j", "node": "labelled"},
        edges=(
            ("docs.result", "g.text"),
            ("g.yes", "lines.text"),
            ("lines.result", "up.text"),
            ("docs.result", "j.label"),
            ("up.result", "j.texts"),
        ),
        registry=registry_of(split, decide, upper, labelled),
        text="a,b|no",
    )
    assert run.results["lines"]["result"] == [["a", "b"], None]
    assert run.results["j"]["result"] == ["a,b=A,B", None]


def test_collecting_waits_for_the_branch_upstream_of_its_loop_before_it_is_called_with_nothing():
    release = Event()

    @node("delayed", title="Delayed", description="For a test.", policy=Policy(concurrency=2))
    def delayed(text: str) -> YesNo:
        release.wait(5)
        return YesNo(SKIPPED, text) if "no" in text else YesNo(text, SKIPPED)

    compiled = graph(
        {"id": "docs", "node": "split", "constants": {"sep": "|"}},
        {"id": "g", "node": "delayed"},
        {"id": "l", "node": "split"},
        {"id": "j", "node": "join"},
        edges=(("docs.result", "g.text"), ("g.yes", "l.text"), ("l.result", "j.texts")),
        registry=registry_of(split, delayed, join),
    )
    CALLED.clear()
    timer = Timer(0.2, release.set)
    started = time.monotonic()
    timer.start()
    run = compiled.run_sync({"text": "a|slow-no"})
    assert time.monotonic() - started >= 0.2 and run.status == "complete", run.cause
    assert run.results["j"]["result"] == ["a", None]
    assert "join []" not in CALLED


def test_skipped_items_of_a_returned_series_are_none_downstream_also_after_json():
    @node("sparse", title="Sparse", description="For a test.")
    def sparse() -> Series[str]:
        return ["a", SKIPPED, "c"]

    run = ran(
        {"id": "s", "node": "sparse"},
        {"id": "u", "node": "upper"},
        edges=(("s.result", "u.text"),),
        registry=registry_of(sparse, upper),
    )
    assert run.results["u"]["result"] == ["A", None, "C"]
    assert through_json(run).results == run.results


def test_a_refused_item_of_a_returned_series_is_at_its_own_index_counting_skipped_items():
    @node("patchy", title="Patchy", description="For a test.")
    def patchy() -> Series[int]:
        return [1, SKIPPED, "c"]  # type: ignore[list-item]

    run = graph({"id": "p", "node": "patchy"}, registry=registry_of(patchy)).run_sync({})

    assert (run.cause.type, [e["loc"] for e in run.cause.ctx["errors"]]) == (
        "invalid_output",
        [[2]],
    )


@host_type("Stock", title="Stock")
class Stock(BaseModel, frozen=True):
    count: int = PydanticField(ge=0)


def test_a_refused_field_of_a_returned_series_item_is_at_the_item_s_own_index():
    @node("stocks", title="Stocks", description="For a test.")
    def stocks() -> Series[Stock]:
        return [SKIPPED, {"count": -1}]  # type: ignore[list-item]

    run = graph({"id": "s", "node": "stocks"}, registry=registry_of(stocks)).run_sync({})

    assert (run.cause.type, [e["loc"] for e in run.cause.ctx["errors"]]) == (
        "invalid_output",
        [[1, "count"]],
    )


def test_a_branch_on_a_whole_series_skips_the_nodes_on_the_skipped_branch():
    @dataclass(frozen=True)
    class Decided:
        full: Series[str] = SKIPPED
        empty: Series[str] = SKIPPED

    @node("decide-list", title="Decide list", description="For a test.")
    def decide_list(texts: Series[str]) -> Decided:
        return (
            Decided(full=list(texts), empty=SKIPPED) if texts else Decided(full=SKIPPED, empty=[])
        )

    CALLED.clear()
    run = ran(
        {"id": "docs", "node": "split"},
        {"id": "d", "node": "decide-list"},
        {"id": "full", "node": "join"},
        {"id": "up", "node": "upper"},
        {"id": "after", "node": "join"},
        edges=(
            ("docs.result", "d.texts"),
            ("d.full", "full.texts"),
            ("d.empty", "up.text"),
            ("up.result", "after.texts"),
        ),
        registry=registry_of(split, decide_list, join, upper),
        ports={"outputs": {"full": "full.result", "after": "after.result"}},
        text="a,b",
    )
    assert run.results["full"]["result"] == "a+b"
    assert run.results["up"]["result"] is None and run.results["after"]["result"] is None
    assert CALLED == ["join ['a', 'b']"]


# -- a table is one value ----------------------------------------------------------------------

DOCS = {"id": "docs", "node": "docs"}
READ = {"id": "read", "node": "invoices"}
LINES = {"id": "lines", "node": "invoice-lines"}
READ_EDGES = (("docs.result", "read.text"), ("read.result", "lines.table"))


def test_a_table_wired_into_a_table_input_reaches_the_node_as_that_table():
    seen = []

    @node("relay", title="Relay", description="For a test.")
    def relay(table: Table) -> Table:
        seen.append(table)
        return table

    run = ran(
        {"id": "c", "node": "contacts"},
        {"id": "a", "node": "relay"},
        {"id": "b", "node": "relay"},
        edges=(("c.result", "a.table"), ("a.result", "b.table")),
        registry=registry_of(contacts, relay),
        text=CSV,
    )
    assert seen[0].equals(seen[1]) and seen[0].equals(run.results["c"]["result"])
    assert {k: v.loops_over for k, v in run.graph.describe().nodes.items()} == {
        "c": None,
        "a": None,
        "b": None,
    }


def test_a_node_filtering_every_row_away_returns_a_table_of_no_rows():
    @node("none-left", title="None left", description="For a test.")
    def none_left(table: Table) -> Table:
        return table.filter(pl.lit(False))

    run = ran(
        {"id": "c", "node": "contacts"},
        {"id": "f", "node": "none-left"},
        edges=(("c.result", "f.table"),),
        registry=registry_of(contacts, none_left),
        text=CSV,
    )
    assert run.results["f"]["result"].height == 0


def test_a_column_of_a_table_is_no_source_until_the_table_is_split():
    compiled = graph(
        {"id": "c", "node": "contacts"},
        {"id": "u", "node": "upper"},
        edges=(("c.result.email", "u.text"),),
    )
    assert [(p.type, p.loc) for p in compiled.problems] == [
        ("unknown_output_field_of_whole_table_or_list", ("nodes", "u", "inputs", "text"))
    ]
    assert (
        problems(
            *CONTACTS,
            {"id": "u", "node": "upper"},
            edges=(SPLIT_CONTACTS, ("r.result.email", "u.text")),
        )
        == []
    )


def test_a_filtered_table_is_split_and_each_records_output_is_collected_beside_the_records():
    @node("with-email", title="With email", description="For a test.")
    def with_email(table: Table[Contact]) -> Table[Contact]:
        return table.filter(pl.col("email").is_not_null())

    @node("beside", title="Beside", description="For a test.")
    def beside(table: Table[Contact], sent: Series[str]) -> Table:
        return table.with_columns(pl.Series("sent", sent))

    run = ran(
        {"id": "c", "node": "contacts"},
        {"id": "f", "node": "with-email"},
        {"id": "r", "node": "records"},
        {"id": "s", "node": "send"},
        {"id": "x", "node": "beside"},
        edges=(
            ("c.result", "f.table"),
            ("f.result", "r.table"),
            ("r.result.email", "s.email"),
            ("r.result", "x.table"),
            ("s.result", "x.sent"),
        ),
        registry=registry_of(contacts, with_email, records, send, beside),
        text=CSV,
    )
    assert run.results["x"]["result"].to_dicts() == [
        {"name": "Ida", "email": "ida@x", "sent": "sent to ida@x"},
        {"name": "Nina", "email": "nina@x", "sent": "sent to nina@x"},
    ]


def test_a_sorted_table_is_split_in_its_sorted_order_and_a_none_email_is_not_sent():
    @node("sort", title="Sort", description="For a test.")
    def sort(table: Table[Contact]) -> Table[Contact]:
        return table.sort("name", descending=True)

    run = ran(
        {"id": "c", "node": "contacts"},
        {"id": "o", "node": "sort"},
        {"id": "r", "node": "records"},
        {"id": "s", "node": "send"},
        edges=(("c.result", "o.table"), ("o.result", "r.table"), ("r.result.email", "s.email")),
        registry=registry_of(contacts, sort, records, send),
        text=CSV,
    )
    assert run.results["s"]["result"] == ["sent to nina@x", "sent to ida@x", None]


def test_each_invoice_of_each_document_is_checked_and_a_skipped_check_is_none_for_that_invoice():
    run = ran(
        DOCS,
        READ,
        LINES,
        {"id": "check", "node": "check"},
        {"id": "total", "node": "total"},
        edges=(
            *READ_EDGES,
            ("lines.result.vendor", "check.vendor"),
            ("lines.result.amount", "total.amounts"),
        ),
        ports={"outputs": {"checks": "check.result", "totals": "total.result"}},
        text="acme:10,unknown:5|beta:7",
    )
    assert {k: v.loops_over for k, v in run.graph.describe().nodes.items()} == {
        "docs": None,
        "read": Source("docs", "result"),
        "lines": Source("docs", "result"),
        "check": Source("lines", "result"),
        "total": Source("docs", "result"),
    }
    assert run.results["check"]["result"] == [["acme ok", None], ["beta ok"]]
    assert run.results["total"]["result"] == [15.0, 7.0]


def test_a_document_with_no_invoices_totals_nothing():
    run = ran(
        DOCS,
        READ,
        LINES,
        {"id": "total", "node": "total"},
        edges=(*READ_EDGES, ("lines.result.amount", "total.amounts")),
        text="acme:10|",
    )
    assert run.results["total"]["result"] == [10.0, 0.0]


def test_a_document_skipped_upstream_of_its_table_has_no_total_and_the_others_do():
    run = ran(
        DOCS,
        {"id": "gate", "node": "decide"},
        READ,
        LINES,
        {"id": "total", "node": "total"},
        edges=(
            ("docs.result", "gate.text"),
            ("gate.yes", "read.text"),
            ("read.result", "lines.table"),
            ("lines.result.amount", "total.amounts"),
        ),
        text="acme:10|no|beta:7",
    )
    assert run.results["total"]["result"] == [10.0, None, 7.0]


def test_a_table_input_collects_each_documents_records_into_one_table_per_document():
    @node("checked", title="Checked", description="For a test.")
    def checked(table: Table[Invoice], checks: Series[str | None]) -> Table:
        return table.with_columns(pl.Series("check", checks, dtype=pl.String))

    run = ran(
        DOCS,
        READ,
        LINES,
        {"id": "check", "node": "check"},
        {"id": "x", "node": "checked"},
        edges=(
            *READ_EDGES,
            ("lines.result.vendor", "check.vendor"),
            ("lines.result", "x.table"),
            ("check.result", "x.checks"),
        ),
        registry=registry_of(docs, invoices, invoice_lines, check, checked),
        text="acme:10,unknown:5||gamma:7",
    )
    assert run.graph.describe().nodes["x"].loops_over == Source("docs", "result")
    assert [sheet.to_dicts() for sheet in run.results["x"]["result"]] == [
        [
            {"vendor": "acme", "amount": 10.0, "check": "acme ok"},
            {"vendor": "unknown", "amount": 5.0, "check": None},
        ],
        [],
        [{"vendor": "gamma", "amount": 7.0, "check": "gamma ok"}],
    ]
    assert run.results["x"]["result"][1].columns == [
        "vendor",
        "amount",
        "check",
    ]  # no invoices: no rows, every column


@host_type("Cents", title="Cents")
class Cents(BaseModel, frozen=True):
    amount: float


@host_type("Shade", title="Shade")
class Shade(Enum):
    LIGHT = "light"
    DARK = "dark"


class Point(TypedDict):
    x: int


#: A column type of each kind, with the polars type a table keeps it as, with rows or without.
COLUMN_KINDS = {
    "int": (int, pl.Int64),
    "float": (float, pl.Float64),
    "str": (str, pl.String),
    "date": (datetime.date, pl.Date),
    "Decimal": (Decimal, pl.Decimal(38, 0)),
    "Literal": (Literal["a", "b"], pl.String),
    "enum": (Shade, pl.String),
    "list": (list[int], pl.List(pl.Int64)),
    "model": (Cents, pl.Struct({"amount": pl.Float64})),
    "TypedDict": (Point, pl.Struct({"x": pl.Int64})),
}
COLUMN_HINTS = [
    pytest.param(hint, dtype, id=label) for label, (hint, dtype) in COLUMN_KINDS.items()
] + [
    pytest.param(hint | None, dtype, id=f"{label} | None")
    for label, (hint, dtype) in COLUMN_KINDS.items()
]


@pytest.mark.parametrize(("hint", "dtype"), COLUMN_HINTS)
def test_a_loop_over_no_items_collects_a_table_whose_every_column_is_of_its_declared_type(
    hint, dtype
):
    """A ``Table[R]`` input collecting a loop that has no items gets a table of no rows, each column of the polars
    type one row would give it, so a node's polars code on it runs as it does on rows."""
    row = TypedDict("Row", {"c": hint})  # type: ignore[misc]

    @node("words", title="Words", description="For a test.")
    def words(text: str) -> Series[str]:
        return text.split()

    @node("one-row", title="One row", description="For a test.")
    def one_row(word: str) -> row:  # type: ignore[valid-type]
        return {"c": None}

    @node("column-type", title="Column type", description="For a test.")
    def column_type(rows: Table[row]) -> str:  # type: ignore[valid-type]
        return str(rows.schema["c"])

    run = ran(
        {"id": "w", "node": "words"},
        {"id": "r", "node": "one-row"},
        {"id": "t", "node": "column-type"},
        edges=(("w.result", "r.word"), ("r.result", "t.rows")),
        registry=registry_of(words, one_row, column_type),
        text="",
    )
    assert run.results["t"]["result"] == str(dtype)


@pytest.mark.parametrize(("hint", "dtype"), list(COLUMN_KINDS.values()), ids=list(COLUMN_KINDS))
def test_a_table_of_no_rows_or_of_only_none_has_each_column_of_its_declared_type(hint, dtype):
    adapter = TypeAdapter(Table[TypedDict("Row", {"c": hint | None})])  # type: ignore[misc]

    assert adapter.validate_python([]).schema["c"] == dtype
    assert adapter.validate_python([{"c": None}, {"c": None}]).schema["c"] == dtype


class Nested(TypedDict):
    money: Cents | None
    tags: list[str] | None
    monies: list[Cents] | None


NESTED_SCHEMA = {
    "money": pl.Struct({"amount": pl.Float64}),
    "tags": pl.List(pl.String),
    "monies": pl.List(pl.Struct({"amount": pl.Float64})),
}


def test_a_column_of_only_none_keeps_its_declared_type_in_a_saved_run_read_back():
    """A run's table whose nested columns hold only ``None`` is read back from its JSON with the same polars types,
    so a node's ``rows["tags"].list.len()`` runs on a resumed run as on the live one."""

    @node("blank-rows", title="Blank rows", description="For a test.")
    def blank_rows(count: int) -> Table[Nested]:
        return [{"money": None, "tags": None, "monies": None}] * count  # type: ignore[return-value]

    run = ran({"id": "b", "node": "blank-rows"}, registry=registry_of(blank_rows), count=2)
    read_back = Run.from_json(run.to_json(), run.graph)

    assert run.results["b"]["result"].schema == NESTED_SCHEMA
    assert read_back.results["b"]["result"].schema == NESTED_SCHEMA


def test_a_table_s_json_of_only_null_cells_has_each_column_of_its_declared_type():
    written = {
        "columns": [
            {"name": name, "type": "json", "values": [None, None]} for name in NESTED_SCHEMA
        ]
    }

    assert TypeAdapter(Table[Nested]).validate_json(json.dumps(written)).schema == NESTED_SCHEMA


def test_cells_polars_has_no_one_column_type_for_are_refused_as_not_kept():
    """A ``datetime`` with a time zone beside one without, at any depth, and a ``Decimal`` of more than 38 digits
    have no one polars column type, so a table of them is refused with ``cells_without_one_type``."""

    @host_type("Stamped", title="Stamped")
    @dataclass(frozen=True)
    class Stamped:
        when: datetime.datetime

    naive = datetime.datetime(2026, 1, 1)
    aware = naive.replace(tzinfo=datetime.UTC)
    for hint, cells in (
        (datetime.datetime, [naive, aware]),
        (list[datetime.datetime], [[naive], [aware]]),
        (Stamped, [Stamped(naive), Stamped(aware)]),
        (list[Stamped], [[Stamped(naive)], [Stamped(aware)]]),
        (Decimal, [Decimal("1" * 39)]),
    ):
        adapter = TypeAdapter(Table[TypedDict("Row", {"c": hint})])  # type: ignore[misc]
        with pytest.raises(ValidationError) as raised:
            adapter.validate_python([{"c": cell} for cell in cells])
        (error,) = raised.value.errors()
        assert error["type"] == "cells_without_one_type", hint
        assert "Give its cells values polars holds in one column type" in error["msg"]


@pytest.mark.parametrize(
    ("given", "hint", "dtype"),
    [
        pytest.param(pl.Series("c", [], dtype=pl.String), int, pl.Int64, id="String for int"),
        pytest.param(pl.Series("c", [], dtype=pl.Int64), str, pl.String, id="Int64 for str"),
        pytest.param(
            pl.Series("c", [], dtype=pl.String),
            Cents,
            NESTED_SCHEMA["money"],
            id="String for a model",
        ),
        pytest.param(
            pl.Series("c", [], dtype=pl.Struct({"amount": pl.Float64, "x": pl.Int64})),
            Cents,
            NESTED_SCHEMA["money"],
            id="a struct with a field the model lacks",
        ),
        pytest.param(
            pl.Series("c", [], dtype=pl.Struct({"y": pl.Int64})),
            Cents,
            NESTED_SCHEMA["money"],
            id="a struct without the model's field",
        ),
    ],
)
def test_a_frame_of_no_rows_with_a_column_of_another_type_gets_it_of_its_declared_type(
    given, hint, dtype
):
    """A column of no rows has no value to lose, so a frame of no rows is taken whatever its columns' types, and
    each column is of its declared type."""
    adapter = TypeAdapter(Table[TypedDict("Row", {"c": hint})])  # type: ignore[misc]

    assert adapter.validate_python(pl.DataFrame([given])).schema == {"c": dtype}


def test_a_decimal_column_keeps_the_scale_of_its_cells_at_any_depth():
    @dataclass(frozen=True)
    class Priced:
        price: Decimal

    adapter = TypeAdapter(
        Table[TypedDict("Row", {"one": Decimal, "many": list[Decimal], "priced": Priced | None})]  # type: ignore[misc]
    )
    table = adapter.validate_python(
        [
            {"one": Decimal("1.25"), "many": [Decimal("0.5")], "priced": None},
            {"one": Decimal("2"), "many": [], "priced": Priced(Decimal("3.125"))},
        ]
    )

    assert table.schema == {
        "one": pl.Decimal(38, 2),
        "many": pl.List(pl.Decimal(38, 1)),
        "priced": pl.Struct({"price": pl.Decimal(38, 3)}),
    }
    assert table["one"].to_list() == [Decimal("1.25"), Decimal("2.00")]


def test_rows_with_a_whole_number_too_big_for_an_int64_are_refused_as_a_frame_with_one_is():
    adapter = TypeAdapter(Table[TypedDict("Row", {"n": int | None})])  # type: ignore[misc]

    with pytest.raises(ValidationError) as raised:
        adapter.validate_python([{"n": 2**63}, {"n": 1}])

    assert raised.value.errors()[0]["type"] == "column_not_saved"


def test_a_table_returned_per_document_is_described_as_a_table_with_its_columns():
    compiled = graph(
        DOCS,
        READ,
        LINES,
        {"id": "check", "node": "check"},
        edges=(*READ_EDGES, ("lines.result.vendor", "check.vendor")),
    )
    assert compiled.problems == []
    (result,) = compiled.describe().nodes["read"].outputs.values()
    assert (
        not result.is_series
        and result.type.startswith("Table")
        and {
            c["properties"]["name"]["const"]: c["properties"]["values"]["items"]
            for c in result.json_schema["properties"]["columns"]["prefixItems"]
        }["amount"]
        == {"type": "number"}
    )


def test_a_bare_table_offers_no_columns():
    (result,) = graph({"id": "s", "node": "show"}).describe().nodes["s"].outputs.values()
    assert (result.is_series, result.type) == (
        False,
        "Table",
    ) and "prefixItems" not in result.json_schema["properties"]["columns"]


def test_a_constant_list_of_records_is_one_table_not_a_loop():
    run = ran({"id": "x", "node": "show", "constants": {"table": [{"a": "1"}, {"a": "2"}]}})
    assert run.graph.describe().nodes["x"].loops_over is None
    assert isinstance(run.results["x"]["result"], pl.DataFrame) and run.results["x"][
        "result"
    ].to_dicts() == [{"a": "1"}, {"a": "2"}]


class Dated(TypedDict):
    name: str
    when: datetime.date


@host_type("Comma", title="Comma")
class Comma(float):
    """A host's own type: a number written with a decimal comma, such as ``2,5``."""

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> Any:
        from pydantic_core import core_schema

        return core_schema.no_info_before_validator_function(
            lambda v: float(v.replace(",", ".")) if isinstance(v, str) else v,
            core_schema.float_schema(),
        )


class Priced(TypedDict):
    price: Comma


@node("describe-dated", title="Describe dated", description="For a test.")
def describe_dated(rows: Table[Dated]) -> str:
    return f"{rows.columns}:{rows['when'].to_list()}"


@node("total-price", title="Total price", description="For a test.")
def total_price(rows: Table[Priced]) -> float:
    return float(rows["price"].sum())


DATED = registry_of(describe_dated, total_price, show, upper)


def test_a_table_the_caller_gives_is_read_by_its_column_types_and_read_back_alike_from_json():
    compiled = graph({"id": "d", "node": "describe-dated"}, registry=DATED)

    run = compiled.run_sync({"rows": [{"name": "a", "when": "2024-01-02", "extra": 1}]})

    assert run.results["d"]["result"] == "['name', 'when']:[datetime.date(2024, 1, 2)]"
    assert through_json(run).results == run.results
    assert (
        compiled.run_sync(
            {"rows": pl.DataFrame({"name": ["b"], "when": [datetime.date(2024, 5, 6)]})}
        ).status
        == "complete"
    )


def test_a_caller_s_table_missing_a_column_is_refused_naming_it_and_an_empty_list_is_a_table_of_no_rows():
    compiled = graph({"id": "d", "node": "describe-dated"}, registry=DATED)

    with pytest.raises(InvalidCallError) as refused:
        compiled.run_sync({"rows": [{"name": "a"}]})
    (problem,) = refused.value.problems
    assert (problem.type, problem.loc, problem.ctx["column"]) == (
        "invalid_input",
        ("inputs", "rows"),
        "when",
    )
    assert compiled.run_sync({"rows": []}).results["d"]["result"] == "['name', 'when']:[]"


def test_a_constant_table_reads_each_cell_by_its_columns_own_type():
    run = ran(
        {
            "id": "t",
            "node": "total-price",
            "constants": {"rows": [{"price": "1,5"}, {"price": "2"}]},
        },
        registry=DATED,
    )

    assert run.results["t"]["result"] == 3.5


def test_a_constant_cell_its_column_type_cannot_read_is_a_compile_problem_naming_the_column():
    compiled = graph(
        {
            "id": "d",
            "node": "describe-dated",
            "constants": {"rows": [{"name": "a", "when": "junk"}]},
        },
        registry=DATED,
    )

    (problem,) = compiled.problems
    assert (problem.type, problem.loc, problem.ctx["column"]) == (
        "invalid_value",
        ("nodes", "d", "inputs", "rows"),
        "when",
    )
    assert (
        ran(
            {
                "id": "d",
                "node": "describe-dated",
                "constants": {"rows": [{"name": "a", "when": "2024-01-02"}]},
            },
            registry=DATED,
        ).status
        == "complete"
    )


def test_a_constant_on_a_table_of_any_columns_arrives_with_its_own_columns():
    run = ran(
        {"id": "s", "node": "show", "constants": {"table": [{"email": "a@b.dk", "n": 1}]}},
        registry=DATED,
    )

    assert run.results["s"]["result"].columns == ["email", "n"]


# -- branches ----------------------------------------------------------------------------------


@node("parity", title="Parity", description="For a test.")
def parity(n: str) -> YesNo:
    return YesNo(n, SKIPPED) if int(n) % 2 == 0 else YesNo(SKIPPED, n)


def test_collecting_inputs_downstream_of_opposite_branches_per_item_are_a_problem():
    assert problems(
        {"id": "n", "node": "split"},
        {"id": "r", "node": "parity"},
        {"id": "x", "node": "upper"},
        {"id": "y", "node": "upper"},
        {"id": "c", "node": "two-series"},
        edges=(
            ("n.result", "r.n"),
            ("r.yes", "x.text"),
            ("r.no", "y.text"),
            ("x.result", "c.a"),
            ("y.result", "c.b"),
        ),
        registry=registry_of(split, parity, upper, two_series),
    ) == ["series_from_different_branches"]


def test_series_from_different_branches_names_the_node_they_go_into():
    """The problem is at the node itself, so only ``ctx`` tells a host's own sentence which one it is."""
    registry = registry_of(split, parity, two_series)
    record = make_graph(
        ("n", split),
        ("r", parity),
        ("c", two_series),
        edges=[("n.result", "r.n"), ("r.yes", "c.a"), ("r.no", "c.b")],
    )

    (problem,) = Graph.compile(record, registry).problems

    assert (problem.type, problem.loc) == ("series_from_different_branches", ("nodes", "c"))
    assert (problem.ctx["node_id"], problem.ctx["inputs"]) == ("c", ["a", "b"])


@node("item-and-two-series", title="Item and two series", description="For a test.")
def item_and_two_series(item: str, a: Series[str], b: Series[str]) -> str:
    return item


def test_two_lists_on_opposite_branches_are_a_problem_also_when_another_input_puts_the_node_inside_their_loop():
    assert problems(
        {"id": "n", "node": "split"},
        {"id": "r", "node": "parity"},
        {"id": "c", "node": "item-and-two-series"},
        edges=(("n.result", "r.n"), ("n.result", "c.item"), ("r.yes", "c.a"), ("r.no", "c.b")),
        registry=registry_of(split, parity, item_and_two_series),
    ) == ["series_from_different_branches"]


def test_a_decision_per_document_read_by_nodes_per_line_still_keeps_two_branches_apart():
    assert problems(
        {"id": "s", "node": "split", "constants": {"sep": "|"}},
        {"id": "d", "node": "parity"},
        {"id": "sp", "node": "split"},
        {"id": "ua", "node": "pair"},
        {"id": "ub", "node": "pair"},
        {"id": "z", "node": "two-series"},
        edges=(
            ("s.result", "d.n"),
            ("s.result", "sp.text"),
            ("sp.result", "ua.a"),
            ("d.yes", "ua.b"),
            ("sp.result", "ub.a"),
            ("d.no", "ub.b"),
            ("ua.result", "z.a"),
            ("ub.result", "z.b"),
        ),
        registry=registry_of(split, parity, pair, two_series),
    ) == ["series_from_different_branches"]


def test_an_item_skipped_on_one_series_input_is_left_out_of_every_series_input_of_the_node():
    run = ran(
        {"id": "n", "node": "split"},
        {"id": "r", "node": "parity"},
        {"id": "x", "node": "upper"},
        {"id": "z", "node": "zipped"},
        edges=(("n.result", "r.n"), ("r.yes", "x.text"), ("n.result", "z.a"), ("x.result", "z.b")),
        registry=registry_of(split, parity, upper, zipped),
        text="1,2,3,4",
    )
    assert run.results["z"]["result"] == "22|44"


def test_two_edges_into_one_input_that_can_both_have_a_value_are_a_problem_never_first_wins():
    """Two edges into one input that can both have a value are a problem. The first edge never just wins.

    With ``upper`` reading both ``a`` and ``b``, the value of ``b`` would be lost without a word. And two edges from
    the items of one Series would give each item twice.
    """
    assert problems(
        {"id": "a", "node": "upper"},
        {"id": "b", "node": "upper"},
        {"id": "u", "node": "upper"},
        edges=(("a.result", "u.text"), ("b.result", "u.text")),
        inputs={"text": ["a.text", "b.text"]},
    ) == ["several_edges_into_one_input"]
    compiled = graph(
        {"id": "s", "node": "split"},
        {"id": "a", "node": "upper"},
        {"id": "b", "node": "upper"},
        {"id": "m", "node": "upper"},
        edges=(
            ("s.result", "a.text"),
            ("s.result", "b.text"),
            ("a.result", "m.text"),
            ("b.result", "m.text"),
        ),
    )
    (problem,) = compiled.problems
    assert (problem.type, problem.loc, problem.ctx) == (
        "several_edges_into_one_input",
        ("nodes", "m", "inputs", "text"),
        {"node_id": "m", "input": "text", "sources": ["a.result", "b.result"]},
    )


def test_two_branches_wired_into_one_input_merge_back_per_item_and_the_chain_stays_per_item():
    run = ran(
        {"id": "s", "node": "split"},
        {"id": "d", "node": "decide"},
        {"id": "u", "node": "upper"},
        {"id": "after", "node": "upper"},
        edges=(
            ("s.result", "d.text"),
            ("d.yes", "u.text"),
            ("d.no", "u.text"),
            ("u.result", "after.text"),
        ),
        text="ok,no,fine",
    )

    assert run.results["u"]["result"] == ["OK", "NO", "FINE"]
    assert run.graph.describe().nodes["after"].loops_over == Source("s", "result")


def test_nodes_downstream_of_two_branches_merge_back_too():
    """Nodes downstream of different branches can feed one input, since they never both have a value."""
    run = ran(
        {"id": "s", "node": "split"},
        {"id": "d", "node": "decide"},
        {"id": "y", "node": "upper"},
        {"id": "n", "node": "upper"},
        {"id": "u", "node": "upper"},
        edges=(
            ("s.result", "d.text"),
            ("d.yes", "y.text"),
            ("d.no", "n.text"),
            ("y.result", "u.text"),
            ("n.result", "u.text"),
        ),
        text="ok,no",
    )

    assert run.results["u"]["result"] == ["OK", "NO"]


def test_a_node_reading_both_branches_through_one_input_lies_on_neither_so_it_pairs_only_with_items_that_have_both():
    run = ran(
        {"id": "s", "node": "split"},
        {"id": "d", "node": "decide"},
        {"id": "p", "node": "pair"},
        edges=(("s.result", "d.text"), ("d.yes", "p.a"), ("d.no", "p.a"), ("d.yes", "p.b")),
        text="ok,no,fine",
    )

    assert run.results["p"]["result"] == ["ok:ok", None, "fine:fine"]


def test_a_series_input_fed_by_both_branches_shares_items_with_one_fed_by_either():
    assert (
        problems(
            {"id": "s", "node": "split"},
            {"id": "d", "node": "decide"},
            {"id": "z", "node": "zipped"},
            edges=(("s.result", "d.text"), ("d.yes", "z.a"), ("d.no", "z.a"), ("d.yes", "z.b")),
            registry=registry_of(split, decide, zipped),
        )
        == []
    )


def test_opposite_branches_through_one_series_input_are_one_series_in_item_order():
    """Opposite branches into one Series input give one Series, in the order of the items.

    ``join`` reads ``d.no`` and ``d.yes``. It gets the items in their own order, not one branch's items after the
    other's.
    """
    run = ran(
        {"id": "s", "node": "split"},
        {"id": "d", "node": "decide"},
        {"id": "j", "node": "join"},
        edges=(("s.result", "d.text"), ("d.no", "j.texts"), ("d.yes", "j.texts")),
        text="v10,no11,v12",
    )

    assert run.results["j"]["result"] == "v10+no11+v12"


def test_branches_per_item_of_different_series_into_one_input_are_a_problem_never_a_value_lost():
    """Branches over different Series into one input are a problem, so no value is lost.

    ``d.yes`` is split into words, and ``d.no`` is used as it is. A document that went ``no`` has no words to put its
    value on.
    """

    @node("words-of", title="Words of", description="For a test.")
    def words_of(text: str) -> Series[str]:
        return text.split("+")

    assert problems(
        {"id": "s", "node": "split"},
        {"id": "d", "node": "decide"},
        {"id": "w", "node": "words-of"},
        {"id": "m", "node": "upper"},
        edges=(
            ("s.result", "d.text"),
            ("d.yes", "w.text"),
            ("w.result", "m.text"),
            ("d.no", "m.text"),
        ),
        registry=registry_of(split, decide, words_of, upper),
    ) == ["branches_from_different_loops"]


def test_a_node_returning_values_on_two_branches_fails_with_invalid_output():
    @node("both", title="Both", description="For a test.")
    def both(text: str) -> YesNo:
        return YesNo(text, text)

    run = graph({"id": "b", "node": "both"}, registry=registry_of(both)).run_sync({"text": "a"})

    assert (run.status, run.cause.type, run.cause.loc, run.cause.ctx["output"]) == (
        "failed",
        "invalid_output",
        ("b",),
        "no",
    )


class Line(TypedDict):
    text: str


@dataclass(frozen=True)
class BigOrSmall:
    big: Table[Line] = SKIPPED
    small: Table[Line] = SKIPPED


@node(
    "sort-out",
    title="Sort out",
    description="A table of the text's words, as ``big`` when there are more than two, else ``small``.",
)
def sort_out(text: str) -> BigOrSmall:
    """A table of the text's words, as ``big`` when there are more than two, else ``small``."""
    words = pl.DataFrame({"text": text.split()})
    return BigOrSmall(words, SKIPPED) if words.height > 2 else BigOrSmall(SKIPPED, words)


@node("words", title="Words", description="For a test.")
def words(table: Table[Line]) -> str:
    return "-".join(table["text"])


@node("lines-of", title="Lines of", description="For a test.")
def lines_of(text: str) -> Table[Line]:
    return pl.DataFrame({"text": [text.upper()]})


ALTERNATIVES = registry_of(split, sort_out, words, lines_of, upper)


def test_alternative_tables_into_one_table_input_are_the_branch_that_ran():
    nodes = ({"id": "o", "node": "sort-out"}, {"id": "w", "node": "words"})
    edges = (("o.big", "w.table"), ("o.small", "w.table"))

    assert ran(*nodes, edges=edges, registry=ALTERNATIVES, text="a b c").outputs == {
        "result": "a-b-c"
    }
    assert ran(*nodes, edges=edges, registry=ALTERNATIVES, text="a b").outputs == {"result": "a-b"}


def test_alternative_tables_per_item_are_the_branch_each_item_chose_also_after_json():
    run = ran(
        {"id": "s", "node": "split"},
        {"id": "o", "node": "sort-out"},
        {"id": "w", "node": "words"},
        edges=(("s.result", "o.text"), ("o.big", "w.table"), ("o.small", "w.table")),
        registry=ALTERNATIVES,
        text="a b c,d e",
    )

    assert run.results["w"]["result"] == ["a-b-c", "d-e"]
    assert through_json(run).results["w"] == run.results["w"]


def test_tables_downstream_of_two_branches_into_one_table_input_are_the_branch_that_ran():
    nodes = (
        {"id": "s", "node": "split"},
        {"id": "d", "node": "decide"},
        {"id": "y", "node": "lines-of"},
        {"id": "n", "node": "lines-of"},
        {"id": "w", "node": "words"},
    )
    edges = (
        ("s.result", "d.text"),
        ("d.yes", "y.text"),
        ("d.no", "n.text"),
        ("y.result", "w.table"),
        ("n.result", "w.table"),
    )
    reg = registry_of(split, decide, lines_of, words)

    assert ran(*nodes, edges=edges, registry=reg, text="ok,no").results["w"]["result"] == [
        "OK",
        "NO",
    ]


def test_a_table_not_returned_on_the_branch_that_ran_is_none_as_from_a_single_source():
    @node("nothing", title="Nothing", description="For a test.")
    def nothing(text: str) -> str | None:
        return None

    @node("lines-with", title="Lines with", description="For a test.")
    def lines_with(text: str, extra: str) -> Table[Line]:
        return pl.DataFrame({"text": [text]})

    reg = registry_of(decide, nothing, lines_with, lines_of, words)
    nodes = (
        {"id": "d", "node": "decide"},
        {"id": "n", "node": "nothing"},
        {"id": "y", "node": "lines-with"},
        {"id": "w", "node": "words"},
    )
    edges = (("d.yes", "y.text"), ("n.result", "y.extra"), ("y.result", "w.table"))
    given = {
        "ports": {"inputs": {"decided": "d.text", "nothing": "n.text"}},
        "decided": "ok",
        "nothing": "z",
    }
    one_source = ran(*nodes, edges=edges, registry=reg, **given)
    alternatives = ran(
        *nodes,
        {"id": "o", "node": "lines-of"},
        edges=(*edges, ("d.no", "o.text"), ("o.result", "w.table")),
        registry=reg,
        **given,
    )

    for run in (one_source, alternatives):
        assert run.results["w"] == {"result": None}
        assert LeftOut(loc=("w",), input="table") in run.left_out


def test_two_tables_that_can_both_have_a_value_into_one_table_input_are_a_problem():
    assert problems(
        {"id": "a", "node": "lines-of"},
        {"id": "b", "node": "lines-of"},
        {"id": "w", "node": "words"},
        edges=(("a.result", "w.table"), ("b.result", "w.table")),
        registry=ALTERNATIVES,
        inputs={"text": ["a.text", "b.text"]},
    ) == ["several_edges_into_one_input"]


# -- a list node per document ------------------------------------------------------------------


@node(
    "questions",
    title="Questions",
    description="The constant questions, as a Series; wired to ``for_each``, it is called once per item.",
)
def questions(items: list[str], for_each: Any = None) -> Series[str]:
    return items


@node("answer", title="Answer", description="For a test.", asks=True)
def answer(doc: str, question: str) -> bool:
    raise Ask(f"{doc}: {question}")


ASKING = registry_of(split, decide, questions, answer)
QUESTIONS = {"id": "l", "node": "questions", "constants": {"items": ["a", "b", "c"]}}


def test_questions_listed_per_document_are_asked_of_each_document_and_each_answer_goes_to_its_question():
    """Three questions and two documents give six questions asked, and each answer goes to the call that asked it."""
    compiled = graph(
        {"id": "d", "node": "split"},
        QUESTIONS,
        {"id": "q", "node": "answer"},
        edges=(("d.result", "l.for_each"), ("d.result", "q.doc"), ("l.result", "q.question")),
        registry=ASKING,
    )
    assert compiled.problems == []
    run = compiled.run_sync({"text": "x,y"})

    assert compiled.describe().nodes["q"].loops_over == Source("l", "result")
    assert [w.prompt for w in run.waiting] == ["x: a", "x: b", "x: c", "y: a", "y: b", "y: c"]
    assert [w.loc[1:] for w in run.waiting] == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    saved = Run.from_json(run.to_json(), compiled)
    done = saved.answer({w.id: w.loc[1:] == (1, 2) for w in saved.waiting}).resume_sync()
    assert done.results["q"]["result"] == [[False, False, False], [False, False, True]]


def test_questions_listed_once_beside_documents_are_two_series_that_never_pair_up():
    assert problems(
        {"id": "d", "node": "split"},
        QUESTIONS,
        {"id": "q", "node": "answer"},
        edges=(("d.result", "q.doc"), ("l.result", "q.question")),
        registry=ASKING,
    ) == ["series_not_nested"]


def test_no_documents_ask_no_questions_and_a_skipped_document_asks_none_of_its_own():
    nothing = ran(
        {"id": "d", "node": "split"},
        QUESTIONS,
        {"id": "q", "node": "answer"},
        edges=(("d.result", "l.for_each"), ("d.result", "q.doc"), ("l.result", "q.question")),
        registry=ASKING,
        text="",
    )
    assert nothing.results["q"]["result"] == []

    skipped = graph(
        {"id": "d", "node": "split"},
        {"id": "y", "node": "decide"},
        QUESTIONS,
        {"id": "q", "node": "answer"},
        edges=(
            ("d.result", "y.text"),
            ("y.yes", "l.for_each"),
            ("y.yes", "q.doc"),
            ("l.result", "q.question"),
        ),
        registry=ASKING,
    ).run_sync({"text": "ok,no"})
    assert [w.prompt for w in skipped.waiting] == ["ok: a", "ok: b", "ok: c"]


# -- the output of a node called inside two loops ------------------------------------------------


@node("documents", title="Documents", description="For a test.")
def _documents(text: str) -> Series[str | None]:
    return [document or None for document in text.split("|")]


@node("lines", title="Lines", description="For a test.")
def _lines(document: str) -> Series[str]:
    return document.split(",") if document != "-" else []


@node("shout", title="Shout", description="For a test.")
def _shout(line: str) -> str:
    return line.upper()


@node("words-of", title="Words of", description="For a test.")
def _words_of(line: str) -> Series[str]:
    return line.split()


_PER_LINE = make_graph(
    _documents,
    _lines,
    _shout,
    edges=[("documents.result", "lines.document"), ("lines.result", "shout.line")],
)


def test_an_output_inside_two_loops_is_a_list_per_outer_item_and_none_where_no_inner_series_was_returned():
    """An output inside two loops is a list per outer item, with ``None`` where the inner Series is missing.

    Three documents are split into lines. In ``"a,b||c"`` the second document is empty, so it is ``None`` and its
    lines are never split: its entry is ``None``. A document that is there but has no lines gives ``[]``.
    """
    registry = registry_of(_documents, _lines, _shout, _words_of)
    flat = Graph.compile(_PER_LINE, registry).run_sync({"text": "a,b||c"})

    assert flat.results["shout"] == {"result": [["A", "B"], None, ["C"]]}
    assert flat.outputs == {"result": [["A", "B"], None, ["C"]]} and json.loads(
        flat.outputs_to_json()
    ) == {"result": [["A", "B"], None, ["C"]]}
    assert Graph.compile(_PER_LINE, registry).run_sync({"text": "a,b|-|c"}).results["shout"] == {
        "result": [["A", "B"], [], ["C"]]
    }
    assert Run(Graph.compile(_PER_LINE, registry), {"text": "a,b||c"}).results["shout"] == {
        "result": None
    }
    assert through_json(flat).results == flat.results

    per_line = subgraph(
        "per-line",
        make_graph(_lines, _shout, edges=[("lines.result", "shout.line")]),
        title="Per line",
        description="For a test.",
    )
    outer_graph = Graph.compile(
        make_graph(_documents, per_line, edges=[("documents.result", "per-line.document")]),
        registry_of(_documents, _lines, _shout, per_line),
    )
    outer_run = outer_graph.run_sync({"text": "a,b||c"})
    assert outer_run.results["per-line"] == {"result": [["A", "B"], None, ["C"]]}
    assert json.loads(outer_run.outputs_to_json()) == {"result": [["A", "B"], None, ["C"]]}

    per_word = make_graph(
        _documents,
        _lines,
        _words_of,
        _shout,
        edges=[
            ("documents.result", "lines.document"),
            ("lines.result", "words-of.line"),
            ("words-of.result", "shout.line"),
        ],
    )
    assert Graph.compile(per_word, registry).run_sync({"text": "a b,c||d"}).results["shout"] == {
        "result": [[["A", "B"], ["C"]], None, [["D"]]]
    }


# -- the item limit ----------------------------------------------------------------------------


def test_a_series_longer_than_the_item_limit_stops_the_run_before_any_call_in_its_loop():
    CALLED.clear()
    compiled = graph(
        {"id": "s", "node": "split"}, {"id": "u", "node": "upper"}, edges=(("s.result", "u.text"),)
    )

    stopped = compiled.run_sync({"text": "a,b,c"}, max_items=2)

    assert (stopped.status, stopped.cause.type, stopped.cause.loc) == (
        "stopped",
        "item_limit",
        ("s",),
    )
    assert stopped.cause.ctx == {"series": "s.result", "items": 3, "max_items": 2} and CALLED == []
    assert stopped.resume_sync(max_items=3).results["u"]["result"] == ["A", "B", "C"]


async def _last_run(events: AsyncGenerator[Any]) -> Run:
    return [event async for event in events][-1].run


@pytest.mark.parametrize(
    "go_on",
    [
        lambda run, **limit: run.resume_sync(**limit),
        lambda run, **limit: asyncio.run(run.resume(**limit)),
        lambda run, **limit: asyncio.run(_last_run(run.stream(**limit))),
        lambda run, **limit: run.again_sync(**limit),
        lambda run, **limit: asyncio.run(run.again(**limit)),
        lambda run, **limit: Run(run.graph, run.inputs, previous=run, **limit).resume_sync(),
        lambda run, **limit: Run.from_json(run.to_json(), run.graph, **limit).resume_sync(),
        lambda run, **limit: run.graph.run_sync(run.inputs, previous=run, **limit),
        lambda run, **limit: asyncio.run(run.graph.run(run.inputs, previous=run, **limit)),
        lambda run, **limit: asyncio.run(
            _last_run(run.graph.stream(run.inputs, previous=run, **limit))
        ),
    ],
    ids=[
        "resume_sync",
        "resume",
        "stream",
        "again_sync",
        "again",
        "Run",
        "Run.from_json",
        "graph.run_sync",
        "graph.run",
        "graph.stream",
    ],
)
def test_a_run_goes_on_under_a_new_item_limit_which_it_keeps(go_on: Callable[..., Run]) -> None:
    """Left out, the limit of the run it goes on from stays. ``None`` is a limit too: it removes the one there was."""
    compiled = graph(
        {"id": "s", "node": "split"}, {"id": "u", "node": "upper"}, edges=(("s.result", "u.text"),)
    )
    stopped = compiled.run_sync({"text": "a,b,c"}, max_items=2)

    kept = go_on(stopped)
    assert (kept.status, kept.max_items) == ("stopped", 2)
    for limit in (3, None):
        raised = go_on(stopped, max_items=limit)
        assert raised.results["u"]["result"] == ["A", "B", "C"]
        assert raised.max_items == limit and stopped.max_items == 2
        assert Run.from_json(raised.to_json(), compiled).max_items == limit
        assert raised.resume_sync().max_items == raised.again_sync().max_items == limit
    with pytest.raises(InvalidCallError) as refused:
        go_on(stopped, max_items=0)
    assert [(p.type, p.loc) for p in refused.value.problems] == [("invalid_limit", ("max_items",))]


def test_a_new_item_limit_and_a_wrong_timeout_are_refused_together() -> None:
    compiled = graph({"id": "u", "node": "upper"})
    with pytest.raises(InvalidCallError) as refused:
        Run(compiled, {"text": "a"}).resume_sync(max_items=0, timeout=0)
    assert [p.loc for p in refused.value.problems] == [("max_items",), ("timeout",)]


@pytest.mark.parametrize(
    ("max_items", "error"),
    [
        (0, "greater_than_equal"),
        (-1, "greater_than_equal"),
        (True, "bool_is_not_a_number"),
        (False, "bool_is_not_a_number"),
        (2.5, "int_type"),
        ("5", "int_type"),
    ],
)
def test_max_items_is_a_whole_number_of_at_least_one_and_a_bool_is_not_one(
    max_items: Any, error: str
) -> None:
    compiled = graph(
        {"id": "s", "node": "split"}, {"id": "u", "node": "upper"}, edges=(("s.result", "u.text"),)
    )
    calls = [
        lambda: Run(compiled, {"text": "a"}, max_items=max_items),
        lambda: compiled.run_sync({"text": "a"}, max_items=max_items),
        lambda: Run(compiled, {"text": "a"}).resume_sync(max_items=max_items),
    ]
    for call in calls:
        with pytest.raises(InvalidCallError) as refused:
            call()
        refusal = refused.value.problems[0].ctx["errors"][0]
        assert [(p.type, p.loc, p.ctx) for p in refused.value.problems] == [
            (
                "invalid_limit",
                ("max_items",),
                {
                    "limit": "max_items",
                    "expected": "int >= 1",
                    "errors": [refusal],
                },
            )
        ]
        assert refusal["type"] == error and "value" not in refused.value.problems[0].ctx


def test_the_item_limit_is_on_each_series_never_on_all_their_items_together():
    compiled = graph(
        {"id": "d", "node": "split", "constants": {"sep": "|"}},
        {"id": "l", "node": "split"},
        {"id": "u", "node": "upper"},
        edges=(("d.result", "l.text"), ("l.result", "u.text")),
    )

    assert (
        compiled.run_sync({"text": "a,b|c,d|e,f"}, max_items=3).status == "complete"
    )  # six lines in all, but no Series has more than three
    stopped = compiled.run_sync({"text": "a,b|c,d,e,f|g"}, max_items=3)
    assert (stopped.status, stopped.cause.type, stopped.cause.loc, stopped.cause.ctx) == (
        "stopped",
        "item_limit",
        ("l", 1),
        {"series": "l.result", "items": 4, "max_items": 3},
    )


def test_the_item_limit_problem_names_the_call_that_returned_the_series_inside_two_loops():
    """The problem's loc is the node's id and the item indexes of its call, so a host can tell which call it was."""
    nested = graph(
        {"id": "d", "node": "split", "constants": {"sep": "|"}},
        {"id": "l", "node": "split", "constants": {"sep": ";"}},
        {"id": "m", "node": "split"},
        {"id": "u", "node": "upper"},
        edges=(("d.result", "l.text"), ("l.result", "m.text"), ("m.result", "u.text")),
    ).run_sync({"text": "a|b;c,d,e,f"}, max_items=3)

    assert (nested.cause.type, nested.cause.loc) == ("item_limit", ("m", 1, 1))


@pytest.mark.timeout(10)
def test_the_item_limit_stops_a_run_whose_calls_wait_for_threads_and_resume_calls_each_item_once():
    calls: list[str] = []

    @node("explode", title="Explode", description="For a test.", policy=Policy(concurrency=2))
    def explode(letter: str) -> Series[str]:
        calls.append(letter)
        return [letter + str(i) for i in range(20 if letter == "c" else 2)]

    compiled = graph(
        {"id": "s", "node": "split"},
        {"id": "e", "node": "explode"},
        {"id": "u", "node": "upper"},
        edges=(("s.result", "e.letter"), ("e.result", "u.text")),
        registry=registry_of(split, explode, upper),
    )

    stopped = compiled.run_sync({"text": ",".join("abcdefghij")}, max_items=10)

    assert (stopped.status, stopped.cause.type) == ("stopped", "item_limit") and len(calls) < 10
    assert stopped.resume_sync(max_items=100).status == "complete" and sorted(calls) == list(
        "abcdefghij"
    )


# -- a subgraph is one node -------------------------------------------------------------


def as_subgraph(
    node_id: str,
    *nodes: dict[str, Any],
    edges: tuple[tuple[str, str], ...] = (),
    registry: Any = REGISTRY,
    **ports: Any,
) -> Any:
    """Builds a subgraph definition with the id ``node_id`` from ``record_of(nodes, edges, inputs, outputs)``."""
    title = node_id.replace("-", " ").replace("_", " ").strip().capitalize()
    return subgraph(
        node_id,
        record_of(*nodes, edges=edges, registry=registry, **ports),
        title=title,
        description="For a test.",
    )


def test_two_series_into_one_subgraph_node_are_one_problem_with_the_outer_graphs_sources():
    inner = as_subgraph("pairs", {"id": "p", "node": "pair"})
    compiled = graph(
        {"id": "d1", "node": "split"},
        {"id": "d2", "node": "split"},
        {"id": "sub", "node": "pairs"},
        edges=(("d1.result", "sub.a"), ("d2.result", "sub.b")),
        registry=registry_of(split, pair, inner),
        inputs={"text": ["d1.text", "d2.text"], "sep": ["d1.sep", "d2.sep"]},
    )
    (problem,) = compiled.problems
    assert (problem.type, problem.loc, problem.ctx) == (
        "series_not_nested",
        ("nodes", "sub"),
        {"node_id": "sub", "series": ["d1.result", "d2.result"], "inputs": ["a", "b"]},
    )
    assert "sub/" not in problem.msg


def test_two_series_out_of_one_subgraph_are_a_problem_where_they_meet():
    @dataclass(frozen=True)
    class Left:
        a: Series[str]

    @dataclass(frozen=True)
    class Right:
        b: Series[str]

    @node("left", title="Left", description="For a test.")
    def left() -> Left:
        return Left(["x", "y"])

    @node("right", title="Right", description="For a test.")
    def right() -> Right:
        return Right(["p", "q"])

    inner = as_subgraph(
        "two-lists",
        {"id": "l", "node": "left"},
        {"id": "r", "node": "right"},
        registry=registry_of(left, right),
    )
    assert problems(
        {"id": "sub", "node": "two-lists"},
        {"id": "after", "node": "pair"},
        edges=(("sub.a", "after.a"), ("sub.b", "after.b")),
        registry=registry_of(left, right, pair, inner),
    ) == ["series_not_nested_inside_subgraph"]


def test_a_loop_over_a_series_returned_inside_a_subgraph_is_named_by_its_inner_source():
    inner = as_subgraph(
        "splitup",
        {"id": "split", "node": "split"},
        {"id": "upper", "node": "upper"},
        edges=(("split.result", "upper.text"),),
    )
    compiled = graph(
        {"id": "e", "node": "splitup"},
        {"id": "split", "node": "split"},
        {"id": "u2", "node": "upper"},
        edges=(("e.result", "u2.text"),),
        registry=registry_of(split, upper, inner),
        inputs={"text": ["e.text", "split.text"], "sep": ["e.sep", "split.sep"]},
        outputs={"split": "split.result", "upper": "u2.result"},
    )

    assert {k: v.loops_over for k, v in compiled.describe().nodes.items()} == {
        "e": None,
        "split": None,
        "u2": SubgraphSource(node="e", inside=Source("split", "result")),
    }
    assert compiled.describe().nodes["u2"].inputs["text"].source.series == SubgraphSource(
        node="e", inside=Source("split", "result")
    )


def test_outputs_read_from_branches_inside_a_subgraph_are_described_as_may_be_skipped():
    inner = as_subgraph("decider", {"id": "d", "node": "decide"})
    compiled = graph({"id": "e", "node": "decider"}, registry=registry_of(decide, inner))

    assert {
        output.name: (output.required, output.default)
        for output in compiled.describe().nodes["e"].outputs.values()
    } == {"no": (False, MISSING), "yes": (False, MISSING)}


TWO_DECISIONS = {
    "inputs": {"first": "d1.text", "second": "d2.text"},
    "outputs": {
        "first-yes": "d1.yes",
        "first-no": "d1.no",
        "second-yes": "d2.yes",
        "second-no": "d2.no",
    },
}


def test_no_two_outputs_of_one_subgraph_node_may_share_an_input_outside():
    """A subgraph node's outputs are never branches, so no two of them may share an input.

    That holds for two branches of ``d1`` too: they are merged inside the subgraph, not outside it.
    """
    inner = as_subgraph(
        "two", {"id": "d1", "node": "decide"}, {"id": "d2", "node": "decide"}, **TWO_DECISIONS
    )

    def wired(first: str, second: str) -> list[str]:
        compiled = graph(
            {"id": "e", "node": "two"},
            {"id": "u", "node": "upper"},
            edges=((f"e.{first}", "u.text"), (f"e.{second}", "u.text")),
            registry=registry_of(decide, upper, inner),
        )
        return [problem.type for problem in compiled.problems]

    assert wired("first-yes", "first-no") == ["several_edges_into_one_input"]
    assert wired("first-yes", "second-no") == ["several_edges_into_one_input"]


def test_two_branching_nodes_inside_one_subgraph_each_choose_their_own_branch():
    inner = as_subgraph(
        "two", {"id": "d1", "node": "decide"}, {"id": "d2", "node": "decide"}, **TWO_DECISIONS
    )
    compiled = graph({"id": "e", "node": "two"}, registry=registry_of(decide, inner))

    assert compiled.run_sync({"first": "yes", "second": "no"}).outputs == {
        "first-yes": "yes",
        "first-no": None,
        "second-yes": None,
        "second-no": "no",
    }


def test_a_subgraph_node_wired_from_upstream_needs_every_other_input_wired_too():
    inner = as_subgraph("pairer", {"id": "p", "node": "pair"})
    record = {
        "inputs": {"text": {}},
        "nodes": {
            "u": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
            "e": {
                "node": "pairer",
                "inputs": {"a": {"sources": [{"node": "u", "output": "result"}]}},
            },
        },
        "outputs": {"p": {"node": "e", "output": "result"}},
    }
    compiled = Graph.compile(record, registry_of(upper, pair, inner))

    assert [(p.type, p.loc) for p in compiled.problems] == [
        ("input_has_no_value", ("nodes", "e", "inputs", "b"))
    ]


def _nested() -> Any:
    """Compiles a graph of subgraphs nested two deep.

    The graph has one node, ``outer``. It is a subgraph of ``two`` and one more node, and ``two`` is itself a
    subgraph of two nodes. Each graph record gives its own names to its inputs and outputs.
    """
    two = as_subgraph(
        "two",
        {"id": "x", "node": "upper"},
        {"id": "y", "node": "upper"},
        inputs={"first": "x.text", "second": "y.text"},
        outputs={"first": "x.result", "second": "y.result"},
    )
    outer = as_subgraph(
        "outer",
        {"id": "f", "node": "two"},
        {"id": "z", "node": "upper"},
        registry=registry_of(upper, two),
        inputs={"a": "f.first", "b": "f.second", "c": "z.text"},
        outputs={"a": "f.first", "b": "f.second", "c": "z.result"},
    )
    return graph({"id": "o", "node": "outer"}, registry=registry_of(upper, two, outer))


def test_a_nested_subgraph_names_its_inputs_and_outputs_by_the_names_each_graph_record_declares():
    compiled = _nested()

    assert compiled.problems == [] and sorted(compiled.inputs) == ["a", "b", "c"]
    assert list(compiled.describe().nodes["o"].outputs) == ["a", "b", "c"]


def test_a_nested_subgraph_runs_with_its_inputs_and_outputs_named_by_each_graph_record():
    assert _nested().run_sync({"a": "a", "b": "b", "c": "c"}).results["o"] == {
        "a": "A",
        "b": "B",
        "c": "C",
    }


def test_a_series_returned_inside_a_subgraph_in_a_loop_is_returned_per_item_wired_or_constant():
    wired_inside = as_subgraph(
        "splitter",
        {"id": "lines", "node": "split", "constants": {"sep": "/"}},
        {"id": "join", "node": "join"},
        edges=(("lines.result", "join.texts"),),
    )
    run = ran(
        {"id": "docs", "node": "split"},
        {"id": "sub", "node": "splitter"},
        edges=(("docs.result", "sub.text"),),
        registry=registry_of(split, join, wired_inside),
        text="a/b,c",
    )
    assert run.graph.describe().nodes["sub"].loops_over == Source("docs", "result")
    assert run.results["sub"]["result"] == ["a+b", "c"]

    constant_inside = as_subgraph(
        "splitter-constant",
        {"id": "entered", "node": "upper"},
        {"id": "lines", "node": "split", "constants": {"text": "x/y", "sep": "/"}},
        {"id": "join", "node": "join"},
        {"id": "p", "node": "pair"},
        edges=(("lines.result", "join.texts"), ("entered.result", "p.a"), ("join.result", "p.b")),
    )
    run = ran(
        {"id": "docs", "node": "split"},
        {"id": "sub", "node": "splitter-constant"},
        edges=(("docs.result", "sub.text"),),
        registry=registry_of(split, join, upper, pair, constant_inside),
        text="a,b",
    )
    assert run.results["sub"]["result"] == ["A:x+y", "B:x+y"]


def test_an_inner_output_in_a_loop_inside_is_a_series_for_each_item_of_the_outer_loop():
    """An inner output from a loop inside a subgraph is a Series for each item of the outer loop.

    Inside, ``p`` reads the subgraph's input and each item of ``lines``. So the subgraph gives a list per outer item.
    """
    inner = as_subgraph(
        "letters",
        {"id": "entered", "node": "upper"},
        {"id": "lines", "node": "split", "constants": {"text": "x/y", "sep": "/"}},
        {"id": "p", "node": "pair"},
        edges=(("entered.result", "p.a"), ("lines.result", "p.b")),
    )
    run = ran(
        {"id": "docs", "node": "split"},
        {"id": "sub", "node": "letters"},
        edges=(("docs.result", "sub.text"),),
        registry=registry_of(split, upper, pair, inner),
        text="a,b",
    )
    assert run.results["sub"]["result"] == [["A:x", "A:y"], ["B:x", "B:y"]]


def test_inputs_from_a_document_and_from_its_lines_call_the_subgraph_per_line():
    @node("shout", title="Shout", description="For a test.")
    def shout(word: str) -> str:
        return word.upper()

    inner = as_subgraph(
        "pair-up",
        {"id": "ua", "node": "shout"},
        {"id": "ub", "node": "upper"},
        {"id": "p", "node": "pair"},
        edges=(("ua.result", "p.a"), ("ub.result", "p.b")),
        registry=registry_of(shout, upper, pair),
    )
    run = ran(
        {"id": "docs", "node": "split", "constants": {"sep": "|"}},
        {"id": "lines", "node": "split"},
        {"id": "sub", "node": "pair-up"},
        edges=(
            ("docs.result", "lines.text"),
            ("docs.result", "sub.word"),
            ("lines.result", "sub.text"),
        ),
        registry=registry_of(split, upper, pair, shout, inner),
        text="a,b|c",
    )
    assert run.graph.describe().nodes["sub"].loops_over == Source("lines", "result")
    assert run.results["sub"]["result"] == [["A,B:A", "A,B:B"], ["C:C"]]


def test_a_series_into_a_subgraphs_series_input_is_collected_and_the_subgraph_runs_once():
    inner = as_subgraph("joiner", {"id": "join", "node": "join"})
    run = ran(
        {"id": "docs", "node": "split"},
        {"id": "sub", "node": "joiner"},
        edges=(("docs.result", "sub.texts"),),
        registry=registry_of(split, join, inner),
        text="a,b",
    )
    assert (
        run.graph.describe().nodes["sub"].loops_over is None
        and run.results["sub"]["result"] == "a+b"
    )


def test_a_subgraph_reading_a_series_whole_and_per_item_gets_the_whole_series_on_each_call():
    inner = as_subgraph(
        "mixed",
        {"id": "u", "node": "upper"},
        {"id": "j", "node": "join"},
        outputs={"u": "u.result", "j": "j.result"},
    )
    run = ran(
        {"id": "docs", "node": "split"},
        {"id": "sub", "node": "mixed"},
        edges=(("docs.result", "sub.text"), ("docs.result", "sub.texts")),
        registry=registry_of(split, upper, join, inner),
        text="a,b",
    )
    assert set(run.graph.describe().nodes) == {"docs", "sub"} and run.graph.describe().nodes[
        "sub"
    ].loops_over == Source("docs", "result")
    assert run.results["sub"] == {"u": ["A", "B"], "j": ["a+b", "a+b"]}


def test_a_subgraph_in_a_loop_gives_what_its_nodes_give_in_the_outer_graph_itself():
    nodes = (
        {"id": "i", "node": "split", "constants": {"sep": ";"}},
        {"id": "c", "node": "split", "constants": {"sep": "/"}},
        {"id": "p", "node": "pair"},
    )
    edges = (("i.result", "c.text"), ("c.result", "p.a"), ("i.result", "p.b"))
    inner = as_subgraph("deep", *nodes, edges=edges)
    reg = registry_of(split, pair, inner)
    subgraph_run = ran(
        {"id": "s", "node": "split"},
        {"id": "e", "node": "deep"},
        edges=(("s.result", "e.text"),),
        registry=reg,
        text="a/b;c,d",
    )
    flat_run = ran(
        {"id": "s", "node": "split"},
        *nodes,
        edges=(("s.result", "i.text"), *edges),
        registry=reg,
        text="a/b;c,d",
    )
    assert subgraph_run.results["e"]["result"] == flat_run.results["p"]["result"]
    assert subgraph_run.graph.describe().nodes["e"].loops_over == Source(
        "s", "result"
    )  # the loop the subgraph node is wired into; its own loops stay inside it


def test_a_skipped_branch_inside_a_subgraph_skips_its_inner_collecting_node_per_outer_item():
    inner = as_subgraph(
        "skips",
        {"id": "b", "node": "decide"},
        {"id": "sp", "node": "split"},
        {"id": "j", "node": "join"},
        edges=(("b.no", "sp.text"), ("sp.result", "j.texts")),
    )
    run = ran(
        {"id": "s", "node": "split"},
        {"id": "e", "node": "skips"},
        edges=(("s.result", "e.text"),),
        registry=registry_of(split, decide, join, inner),
        text="p,q",
    )
    assert run.results["e"]["result"] == [None, None]


def test_a_subgraph_with_an_output_per_inner_item_and_one_per_call_runs_per_item_wired_into_it():
    @node("names", title="Names", description="For a test.")
    def names(text: str) -> Series[str]:
        return text.split()

    @node("case", title="Case", description="For a test.")
    def case(value: str) -> str:
        return value

    @node("greet", title="Greet", description="For a test.")
    def greet(name: str, case: str) -> str:
        return f"{name} {case}"

    @node("shout", title="Shout", description="For a test.")
    def shout(text: str) -> str:
        return text.upper()

    @node("count", title="Count", description="For a test.")
    def count(texts: Series[str]) -> int:
        return len(texts)

    inner = make_graph(
        names,
        case,
        greet,
        count,
        shout,
        edges=[
            ("names.result", "greet.name"),
            ("case.result", "greet.case"),
            ("greet.result", "count.texts"),
            ("greet.result", "shout.text"),
        ],
        constants={"names.text": "Ida Bo"},
        outputs={"count": "count.result", "shout": "shout.result"},
    )
    registry = registry_of(split, names, case, greet, count, shout)
    registry.add(subgraph("inner", inner, title="Inner", description="For a test."))
    graph = Graph.compile(
        make_graph(
            split,
            registry["inner"],
            edges=[("split.result", "inner.value")],
            constants={"split.text": "A-1,B-2"},
        ),
        registry,
    )
    assert graph.describe().nodes["inner"].loops_over == Source("split", "result")
    assert graph.run_sync().results["inner"] == {
        "count": [2, 2],
        "shout": [["IDA A-1", "BO A-1"], ["IDA B-2", "BO B-2"]],
    }


@node("each", title="Each", description="For a test.")
def each(texts: Series[str]) -> Series[str]:
    return texts


def test_an_inner_node_collecting_an_inner_series_and_the_subgraph_input_gets_the_same_in_either_node_order():
    """The order of the inner nodes in a graph record doesn't change what a collecting inner node gets.

    ``c`` collects both the lines split inside the subgraph and the texts wired into it. Listing the inner nodes in
    the opposite order gives the same outputs.
    """
    inner_nodes = {
        "lines": {"id": "lines", "node": "split", "constants": {"text": "x/y", "sep": "/"}},
        "ent": {"id": "ent", "node": "each"},
        "c": {"id": "c", "node": "two-series"},
    }
    found = []
    for order in (("lines", "ent", "c"), ("c", "ent", "lines")):
        inner = as_subgraph(
            "inner",
            *(inner_nodes[n] for n in order),
            edges=(("lines.result", "c.a"), ("ent.result", "c.b")),
            registry=registry_of(split, each, two_series),
        )
        compiled = graph(
            {"id": "docs", "node": "split"},
            {"id": "sub", "node": "inner"},
            edges=(("docs.result", "sub.texts"),),
            registry=registry_of(split, each, two_series, inner),
        )
        assert compiled.problems == []
        found.append(compiled.run_sync({"text": "a,b"}).outputs)
    assert found[0] == found[1] == {"result": "x,y+a,b"}


def test_a_subgraph_node_listed_before_its_upstream_node_compiles_and_runs_the_same():
    """A subgraph node may come before its upstream node in the graph record, and the graph runs the same."""
    inner = as_subgraph(
        "letters",
        {"id": "entered", "node": "upper"},
        {"id": "lines", "node": "split", "constants": {"text": "x/y", "sep": "/"}},
        {"id": "p", "node": "pair"},
        edges=(("entered.result", "p.a"), ("lines.result", "p.b")),
    )
    registry = registry_of(split, upper, pair, inner)
    found = []
    docs = {"node": "split", "inputs": {"text": {"graph_input": "text"}}}
    sub = {
        "node": "letters",
        "inputs": {"text": {"sources": [{"node": "docs", "output": "result"}]}},
    }
    for outer in ({"docs": docs, "sub": sub}, {"sub": sub, "docs": docs}):
        compiled = Graph.compile(
            {
                "inputs": {"text": {}},
                "nodes": outer,
                "outputs": {"result": {"node": "sub", "output": "result"}},
            },
            registry,
        )
        assert compiled.problems == []
        found.append(compiled.run_sync({"text": "a,b"}).outputs)
    assert found[0] == found[1]


# -- three graphs an author writes --------------------------------------------------------------


class Named(TypedDict):
    name: str


def test_a_contact_with_no_email_is_not_mailed_and_keeps_its_row_in_the_collected_table_with_none():
    """A contact with no email isn't mailed, and keeps its row in the collected table, with ``None``.

    The contacts come in as a table and are split into records. Each email gets a mail. Then the records are
    collected into a table again, with what each mail returned.
    """
    mailed: list[str] = []

    @node("mail", title="Mail", description="Sends one mail.")
    def mail(email: str) -> bool:
        mailed.append(email)
        return True

    @node(
        "collect",
        title="Collect",
        description="The records as a table, with a column saying whether each was mailed.",
    )
    def collect(records: Table[Named], sent: Series[bool | None]) -> Table:
        return records.with_columns(pl.Series("sent", sent, dtype=pl.Boolean))

    compiled = graph(
        *CONTACTS,
        {"id": "m", "node": "mail"},
        {"id": "k", "node": "collect"},
        edges=(
            SPLIT_CONTACTS,
            ("r.result.email", "m.email"),
            ("r.result", "k.records"),
            ("m.result", "k.sent"),
        ),
        registry=registry_of(contacts, records, mail, collect),
    )
    assert compiled.problems == []
    run = compiled.run_sync({"text": CSV})

    assert run.status == "complete" and mailed == ["ida@x", "nina@x"]
    assert run.left_out == [LeftOut(loc=("m", 1), input="email")]
    sheet = run.outputs["result"]
    assert sheet.select("name", "sent").to_dicts() == [
        {"name": "Ida", "sent": True},
        {"name": "Bo", "sent": None},
        {"name": "Nina", "sent": True},
    ]
    assert through_json(run).outputs["result"].equals(sheet)


def test_a_document_with_no_lines_counts_zero_and_its_count_is_called():
    counted: list[int] = []

    @node("documents", title="Documents", description="The documents of a folder, one per ``|``.")
    def documents(folder: str) -> Series[str]:
        return folder.split("|")

    @node("lines", title="Lines", description="The lines of a document, one per ``,``.")
    def lines(document: str) -> Series[str]:
        return [line for line in document.split(",") if line]

    @node("count-lines", title="Count lines", description="How many lines a document has.")
    def count_lines(items: Series[str]) -> int:
        counted.append(len(items))
        return len(items)

    @node("sum", title="Sum", description="For a test.")
    def sum_(counts: Series[int]) -> int:
        return sum(counts)

    run = ran(
        {"id": "d", "node": "documents"},
        {"id": "l", "node": "lines"},
        {"id": "c", "node": "count-lines"},
        {"id": "t", "node": "sum"},
        edges=(("d.result", "l.document"), ("l.result", "c.items"), ("c.result", "t.counts")),
        registry=registry_of(documents, lines, count_lines, sum_),
        folder="x,y||z",
    )

    assert run.results["c"]["result"] == [2, 0, 1] and counted == [2, 0, 1]
    assert run.outputs == {"result": 3} and run.left_out == []


def test_an_approval_per_line_of_each_document_pauses_saves_resumes_and_a_new_document_asks_only_its_own_lines():
    asked: list[str] = []

    @node("documents", title="Documents", description="The documents of a folder, one per ``|``.")
    def documents(folder: str) -> Series[str]:
        return folder.split("|")

    @node("lines", title="Lines", description="The lines of a document, one per ``,``.")
    def lines(document: str) -> Series[str]:
        return document.split(",")

    @node("approve", title="Approve", description="Asks a person about one line.", asks=True)
    def approve(line: str) -> Literal["yes", "no"]:
        asked.append(line)
        raise Ask(f"approve {line}?")

    @node("approved", title="Approved", description="How many lines of a document were approved.")
    def approved(answers: Series[str]) -> int:
        return answers.count("yes")

    compiled = graph(
        {"id": "d", "node": "documents"},
        {"id": "l", "node": "lines"},
        {"id": "a", "node": "approve"},
        {"id": "n", "node": "approved"},
        edges=(("d.result", "l.document"), ("l.result", "a.line"), ("a.result", "n.answers")),
        registry=registry_of(documents, lines, approve, approved),
    )
    assert compiled.problems == []

    paused = compiled.run_sync({"folder": "a1,a2|b1"})
    assert paused.status == "waiting"
    assert [(w.loc[0], w.loc[1:], w.prompt) for w in paused.waiting] == [
        ("a", (0, 0), "approve a1?"),
        ("a", (0, 1), "approve a2?"),
        ("a", (1, 0), "approve b1?"),
    ]

    saved = Run.from_json(paused.to_json(), compiled)
    assert [w.id for w in saved.waiting] == [w.id for w in paused.waiting]
    done = saved.answer(
        {w.id: "no" if w.prompt == "approve a2?" else "yes" for w in saved.waiting}
    ).resume_sync()
    assert done.status == "complete" and done.results["a"]["result"] == [["yes", "no"], ["yes"]]
    assert done.outputs == {"result": [1, 1]}

    asked.clear()
    again = done.again_sync({"folder": "a1,a2|new1,new2|b1"})
    assert again.status == "waiting" and asked == ["new1", "new2"]
    assert [(w.loc[1:], w.prompt) for w in again.waiting] == [
        ((1, 0), "approve new1?"),
        ((1, 1), "approve new2?"),
    ]
    finished = again.answer({w.id: "yes" for w in again.waiting}).resume_sync()
    assert finished.results["a"]["result"] == [["yes", "no"], ["yes", "yes"], ["yes"]]
    assert finished.outputs == {"result": [1, 2, 1]}


# -- a collecting node while an outer value is not known ----------------------------------------


def test_a_collecting_node_over_no_items_waits_for_a_value_its_loop_reads_from_outside():
    """A collecting node waits for a value its loop reads from outside, even when the loop has no items.

    ``p`` is called once per item of ``s``, and also reads ``m``, which is outside the loop. Until ``m`` has a value,
    no one knows whether any call of ``p`` could run. So ``n``, which collects ``p``, isn't called yet, even when
    ``s`` has no items. ``m`` may still turn out to be a skipped branch, and then ``n`` is skipped.
    """

    @node("mark", title="Mark", description="Asks a person for the mark.", asks=True)
    def mark() -> str:
        raise Ask("which mark?")

    CALLED.clear()
    compiled = graph(
        {"id": "s", "node": "split"},
        {"id": "m", "node": "mark"},
        {"id": "p", "node": "pair"},
        {"id": "n", "node": "count"},
        edges=(("s.result", "p.a"), ("m.result", "p.b"), ("p.result", "n.values")),
        registry=registry_of(split, mark, pair, count),
    )
    assert compiled.problems == []
    paused = compiled.run_sync({"text": ""})
    assert paused.status == "waiting" and CALLED == []
    done = paused.answer(paused.waiting[0], "!").resume_sync()
    assert done.status == "complete" and done.results["n"]["result"] == 0 and CALLED == ["count 0"]
