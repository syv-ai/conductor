"""Tests for ``conductor.testing.check_registry``, which checks every node of a registry in one go.

A host calls it from one test of its own. Each of its checks should pass for nodes that keep the rules, and name each
node that breaks one.
"""

import functools
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal, NotRequired, Protocol, TypedDict

import polars as pl
import pytest
from conductor import (
    JSON_CONFIG,
    Ask,
    Context,
    ExternalError,
    Graph,
    GraphRecord,
    NodeError,
    NodeRegistry,
    Param,
    Series,
    SubgraphDefinition,
    Table,
    Upgrade,
    host_type,
    make_graph,
    node,
    subgraph,
)
from conductor.testing import REGISTRY_CHECK_PROBLEMS, check_registry
from pydantic import BaseModel, ConfigDict, PrivateAttr


class Session:
    pass


def registry_of(*definitions: Any) -> NodeRegistry[Session]:
    held = NodeRegistry(context_type=Session)
    held.add(*definitions)
    return held


def found(registry: NodeRegistry, **options: Any) -> list[tuple[str, tuple[str | int, ...]]]:
    return [(p.type, p.loc) for p in check_registry(registry, **options)]


# -- nodes that keep the contract ------------------------------------------------------------------


@node("upper", title="Upper", description="For a test.")
def upper(text: str, times: Annotated[int, Param(ge=1)] = 1) -> str:
    return text.upper() * times


def _columns(names: str) -> dict[str, Any]:
    return {name: str for name in names.split(",")}


@node("columns", title="Columns", description="For a test.", compute_outputs=_columns)
def columns(text: str, names: str) -> dict[str, Any]:
    return dict.fromkeys(names.split(","), text)


@node("count", title="Count v1", description="For a test.")
def count_v1(n: int) -> int:
    return n


@node(
    "count",
    title="Count",
    description="For a test.",
    replaces=count_v1,
    upgrade=Upgrade(renamed_inputs={"n": "number"}),
)
def count(number: int) -> int:
    return number


@node("approve", title="Approve", description="For a test.", asks=True)
def approve(text: str) -> bool:
    raise Ask(f"Approve {text}?")


@node("who", title="Who", description="For a test.")
def who(ctx: Context[Session], text: str) -> str:
    return text


shout = subgraph("shout", make_graph(upper), title="Shout", description="For a test.")

GOOD_EXAMPLES: dict[Any, list[dict[str, Any]]] = {
    "upper": [{"text": "a", "times": 2}],
    "approve": [{"text": "the plan"}],
    "who": [{"text": "a"}],
    ("count", 1): [{"n": 3}],
}


def test_nodes_that_keep_the_contract_give_no_problem():
    assert (
        found(
            registry_of(upper, columns, count, approve, who),
            examples=GOOD_EXAMPLES,
            context=Session(),
        )
        == []
    )


def test_a_node_built_from_a_graph_runs_its_example_as_any_node_does():
    assert found(registry_of(upper, shout), examples={"shout": [{"text": "hi"}]}) == []


@pytest.mark.parametrize(
    "examples",
    [{}, {"shout": [{"text": "hi"}]}],
    ids=["without-an-example", "with-an-example-that-is-not-run"],
)
def test_a_subgraph_whose_graph_does_not_compile_is_reported_with_its_graphs_problems(
    examples: dict[str, Any],
):
    """The subgraph uses upper, which the registry doesn't have. One fault gives one type, whether or not the
    subgraph has an example."""
    (problem,) = check_registry(registry_of(shout), examples=examples)

    assert (problem.type, problem.loc, problem.ctx["problem"]) == (
        "subgraph_broken",
        ("shout", 1),
        "unknown_node",
    )
    assert found(registry_of(upper, shout), examples=examples) == []


def _wraps(used: str, version: int = 1) -> dict[str, Any]:
    """A graph of one node, which uses ``used`` at ``version`` and hands on a text."""
    return {
        "inputs": {"text": {}},
        "nodes": {
            "x": {"node": used, "version": version, "inputs": {"text": {"graph_input": "text"}}}
        },
        "outputs": {"result": {"node": "x", "output": "result"}},
    }


def _wrapped(subgraph_id: str, record: dict[str, Any], **options: Any) -> SubgraphDefinition:
    return subgraph(
        subgraph_id,
        GraphRecord.model_validate(record),
        title=subgraph_id,
        description="For a test.",
        **options,
    )


@node("number", title="Number", description="For a test.")
def asks_for_a_number(ctx: Context[int], text: str) -> str:
    return text


@pytest.mark.parametrize(
    ("newest", "behind"),
    [
        (_wraps("nowhere"), "unknown_node"),
        (_wraps("number"), "context_does_not_fit"),
        (_wraps("wrapped", 2), "subgraph_contains_itself"),
    ],
    ids=["a-node-that-is-gone", "a-context-that-does-not-fit", "itself"],
)
def test_a_broken_newest_version_of_a_subgraph_is_no_fault_of_the_upgrade_to_it(
    newest: dict[str, Any], behind: str
):
    """No graph can use the newest version, however it came to. So it is told there, and only there."""
    older = _wrapped("wrapped", _wraps("upper"))
    registry = registry_of(upper, _wrapped("wrapped", newest, replaces=older), asks_for_a_number)

    assert [
        (p.type, p.loc, p.ctx["problem"]) for p in check_registry(registry) if p.loc[0] == "wrapped"
    ] == [("subgraph_broken", ("wrapped", 2), behind)]


def test_an_upgrade_that_is_refused_is_told_also_when_the_newest_version_is_broken():
    def raising(values: dict[str, Any]) -> dict[str, Any]:
        raise KeyError

    older = _wrapped("wrapped", _wraps("upper"))
    newest = _wrapped(
        "wrapped", _wraps("nowhere"), replaces=older, upgrade=Upgrade(rewrite=raising)
    )

    assert found(registry_of(upper, newest)) == [
        ("subgraph_broken", ("wrapped", 2)),
        ("upgrade_broken", ("wrapped", 1)),
    ]


def test_an_older_versions_example_runs_beside_the_newer_version_its_graph_uses():
    """``wrapped`` version 1 uses ``between``, which uses ``wrapped`` version 2. That is no circle."""
    older = _wrapped("wrapped", _wraps("between"))
    newest = _wrapped("wrapped", _wraps("upper"), replaces=older)
    registry = registry_of(upper, newest, _wrapped("between", _wraps("wrapped", 2)))

    assert found(registry, examples={("wrapped", 1): [{"text": "a"}]}) == []


def test_two_nodes_of_a_subgraph_with_the_same_fault_are_told_apart_by_where_they_are():
    """Each problem behind ``subgraph_broken`` says where it is in the subgraph's graph, in ``ctx.loc``."""
    twice = subgraph(
        "twice",
        GraphRecord.model_validate(
            {
                "nodes": {
                    "a": {
                        "node": "upper",
                        "inputs": {"text": {"constant": "x"}, "times": {"constant": "many"}},
                    },
                    "b": {
                        "node": "upper",
                        "inputs": {"text": {"constant": "y"}, "times": {"constant": "lots"}},
                    },
                },
                "outputs": {"result": {"node": "a", "output": "result"}},
            }
        ),
        title="Twice",
        description="For a test.",
    )

    assert [
        (p.type, p.ctx["problem"], p.ctx["loc"]) for p in check_registry(registry_of(upper, twice))
    ] == [
        ("subgraph_broken", "invalid_value", ["nodes", "a", "inputs", "times"]),
        ("subgraph_broken", "invalid_value", ["nodes", "b", "inputs", "times"]),
    ]


def test_the_loc_behind_a_check_problem_is_the_problem_s_own_loc_whatever_its_shape():
    """``ctx.loc`` is the ``loc`` of the problem behind it, as it is, so nothing about its shape is guessed.

    An edge from a missing node and an output a node lacks are at an input, a hook's failure is at the node, and a
    missing context at the call's argument.
    """
    edges = subgraph(
        "edges",
        GraphRecord.model_validate(
            {
                "nodes": {
                    "j": {
                        "node": "upper",
                        "inputs": {"text": {"sources": [{"node": "ghost", "output": "result"}]}},
                    },
                    "k": {
                        "node": "upper",
                        "inputs": {"text": {"sources": [{"node": "j", "output": "nope"}]}},
                    },
                },
                "outputs": {"result": {"node": "j", "output": "result"}},
            }
        ),
        title="Edges",
        description="For a test.",
    )
    checked = check_registry(
        registry_of(upper, who, columns, edges),
        examples={"who": [{"text": "a"}], "columns": [{"text": "a", "names": "a.b"}]},
    )

    assert [(p.type, p.ctx["problem"], p.ctx["loc"]) for p in checked] == [
        ("example_refused", "context_missing", ["context"]),
        ("example_hook_failed", "compute_hook_returned_invalid", ["nodes", "columns"]),
        ("subgraph_broken", "edge_names_missing_node", ["nodes", "j", "inputs", "text"]),
        ("subgraph_broken", "unknown_output", ["nodes", "k", "inputs", "text"]),
    ]


def test_no_body_is_called_without_an_example_and_each_example_calls_it_once():
    calls: list[str] = []

    @node("noted", title="Noted", description="For a test.")
    def noted(text: str) -> str:
        calls.append(text)
        return text

    assert found(registry_of(noted)) == [] and calls == []
    assert found(
        registry_of(noted), examples={"noted": [{"text": "a"}, {"text": "b"}]}
    ) == [] and calls == ["a", "b"]


# -- hooks -----------------------------------------------------------------------------------------


def _breaks(names: str) -> dict[str, Any]:
    raise KeyError(names)


@node("breaks", title="Breaks", description="For a test.", compute_outputs=_breaks)
def breaks(names: str) -> dict[str, Any]:
    return {}


def test_each_code_check_registry_returns_is_in_the_catalogue_conductor_testing_exports():
    """``REGISTRY_CHECK_PROBLEMS`` is public, so a test can pin a developer's own handling to its types."""
    returned = {
        problem.type for problem in check_registry(registry_of(breaks), examples={"nowhere": [{}]})
    }
    assert returned == {"example_for_no_node", "hook_failed"}
    assert returned <= REGISTRY_CHECK_PROBLEMS.types


def test_a_hook_that_fails_on_made_up_values_or_an_example_is_hook_failed():
    assert found(registry_of(breaks)) == [("hook_failed", ("breaks", 1))]
    assert found(registry_of(breaks), examples={"breaks": [{"names": "a"}]}) == [
        ("example_hook_failed", ("breaks", 1))
    ]


def test_a_hook_reading_an_input_no_value_can_be_made_up_for_needs_an_example():
    def _code(code: str) -> dict[str, Any]:
        return {"x": str}

    @node("coded", title="Coded", description="For a test.", compute_outputs=_code)
    def coded(code: Annotated[str, Param(pattern=r"^\d{4}$")]) -> dict[str, Any]:
        return {"x": code}

    assert found(registry_of(coded)) == [("needs_example", ("coded", 1))]
    assert found(registry_of(coded), examples={"coded": [{"code": "1234"}]}) == []


def test_a_hook_reading_a_number_between_two_limits_is_checked_on_a_value_between_them():
    def _cut(threshold: float) -> dict[str, Any]:
        return {"x": bool}

    @node(
        "cut",
        title="Cut",
        description="Tells whether a value passes a threshold.",
        compute_outputs=_cut,
    )
    def cut(threshold: Annotated[float, Param(gt=0, lt=1)]) -> dict[str, Any]:
        return {"x": True}

    assert found(registry_of(cut)) == []


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        (list[str], []),
        (Annotated[list[Annotated[str, Param(min_length=3)]], Param(min_length=2)], []),
        (list[Annotated[str, Param(pattern=r"^\d{4}$")]], [("needs_example", ("columns", 1))]),
    ],
    ids=["a-list", "a-list-with-limits", "a-list-of-what-cant-be-made-up"],
)
def test_a_hook_reading_a_list_is_checked_on_a_list_of_made_up_items(names, expected):
    def _columns(names: list[str]) -> dict[str, Any]:
        return {names[0]: str}

    def columns(names) -> dict[str, Any]:
        return dict.fromkeys(names, "")

    columns.__annotations__["names"] = names
    definition = node(
        "columns", title="Columns", description="For a test.", compute_outputs=_columns
    )(columns)

    assert found(registry_of(definition)) == expected


class _Column(TypedDict):
    name: str
    title: NotRequired[Annotated[str, Param(pattern=r"^\d{4}$")]]


class _CodedColumn(TypedDict):
    code: Annotated[str, Param(pattern=r"^\d{4}$")]


class _NestedColumn(TypedDict):
    name: str
    parent: "_NestedColumn | None"
    parts: "list[_NestedColumn]"


@pytest.mark.parametrize(
    ("item", "expected"),
    [
        (_Column, []),
        (_CodedColumn, [("needs_example", ("columns", 1))]),
        (_NestedColumn, [("needs_example", ("columns", 1))]),
    ],
    ids=["only-the-keys-it-needs", "a-key-no-value-can-be-made-up-for", "one-that-needs-itself"],
)
def test_a_hook_reading_a_list_of_typed_dicts_is_checked_on_a_made_up_one(item, expected):
    def _columns(names) -> dict[str, Any]:
        return {names[0]["name"]: str}

    def columns(names) -> dict[str, Any]:
        return {name["name"]: "" for name in names}

    columns.__annotations__["names"] = list[item]
    definition = node(
        "columns", title="Columns", description="For a test.", compute_outputs=_columns
    )(columns)

    assert found(registry_of(definition)) == expected


# -- upgrades --------------------------------------------------------------------------------------


def test_an_older_version_whose_input_no_value_can_be_made_up_for_upgrades_without_an_example():
    """An input of type ``T`` takes no made-up value, so the upgraded graph gets it as a graph input."""

    @node("relay", title="Relay v1", description="For a test.")
    def relay_v1[T](value: T) -> T:
        return value

    @node("relay", title="Relay", description="For a test.", replaces=relay_v1)
    def relay[T](value: T, loud: bool = False) -> T:
        return value

    assert found(registry_of(relay)) == []


def _narrowed(names: list[Literal["a", "b"]]) -> int:
    return len(names)


def _at_least_two(names: Annotated[list[str], Param(min_length=2)]) -> int:
    return len(names)


def _as_before(names: list[str]) -> int:
    return len(names)


def _only_known(values: Mapping[str, Any]) -> dict[str, Any]:
    if not set(values.get("names", ())) <= {"a", "b"}:
        raise NodeError("a name must be a or b")
    return dict(values)


@pytest.mark.parametrize(
    ("newest", "upgrade"),
    [
        (_narrowed, Upgrade()),
        (_at_least_two, Upgrade()),
        (_as_before, Upgrade(rewrite=_only_known)),
    ],
    ids=["narrower-items", "a-longer-list", "a-rewrite-that-knows-its-names"],
)
def test_an_older_versions_list_that_an_edge_can_give_is_not_made_up(newest, upgrade):
    """No made-up item could be right for them all, and the upgrade is sound: its list comes from the graph."""
    older = node("count", title="Count v1", description="For a test.")(_as_before)
    count = node(
        "count", title="Count", description="For a test.", replaces=older, upgrade=upgrade
    )(newest)

    assert found(registry_of(count)) == []


def test_an_older_subgraph_whose_input_gets_no_value_upgrades_without_an_example():
    """A subgraph's inputs take no made-up value, so the upgraded graph gets each as a graph input."""

    @node("pass-on", title="Pass on", description="For a test.")
    def pass_on[T](value: T) -> T:
        return value

    wrapped_v1 = subgraph(
        "wrapped", make_graph(pass_on), title="Wrapped v1", description="For a test."
    )
    wrapped = subgraph(
        "wrapped",
        make_graph(pass_on),
        title="Wrapped",
        description="For a test.",
        replaces=wrapped_v1,
    )

    assert found(registry_of(pass_on, wrapped)) == []


def test_an_older_version_whose_constant_only_input_no_value_can_be_made_up_for_needs_an_example():
    """Its upgrade can't be checked without that value, so the version needs an example.

    A version whose hooks read the input gets the same one problem, not a second for its hooks.
    """
    pinned = Annotated[str, Param(constant_only=True, pattern=r"^\d{4}$")]

    @node("pin", title="Pin v1", description="For a test.")
    def pin_v1(code: pinned) -> str:
        return code

    @node("pin", title="Pin", description="For a test.", replaces=pin_v1)
    def pin(code: pinned, loud: bool = False) -> str:
        return code

    def _pin_fields(code: str) -> dict[str, Any]:
        return {"x": str}

    @node(
        "hooked-pin", title="Hooked pin v1", description="For a test.", compute_outputs=_pin_fields
    )
    def hooked_pin_v1(code: pinned) -> dict[str, Any]:
        return {"x": code}

    @node("hooked-pin", title="Hooked pin", description="For a test.", replaces=hooked_pin_v1)
    def hooked_pin(code: pinned) -> str:
        return code

    checked = registry_of(pin, hooked_pin)
    assert found(checked) == [("needs_example", ("pin", 1)), ("needs_example", ("hooked-pin", 1))]
    examples = {("pin", 1): [{"code": "1234"}], ("hooked-pin", 1): [{"code": "1234"}]}
    assert found(checked, examples=examples) == []


def test_an_upgrade_that_raises_is_upgrade_broken_with_the_refusal_of_registry_upgrade_behind_it(
    caplog,
):
    """``registry.upgrade`` refuses a rewrite that raises, and ``check_registry`` reports that refusal.

    The problem behind it has the exception's class, and its text goes to the log.
    """

    @node("leak", title="Leak v1", description="For a test.")
    def leak_v1(n: int) -> int:
        return n

    def leaking(values: dict[str, Any]) -> dict[str, Any]:
        raise KeyError("the secret is 42")

    @node(
        "leak",
        title="Leak",
        description="For a test.",
        replaces=leak_v1,
        upgrade=Upgrade(rewrite=leaking),
    )
    def leak(n: int) -> int:
        return n

    with caplog.at_level(logging.ERROR, logger="conductor"):
        [problem] = check_registry(registry_of(leak))
    assert (problem.type, problem.loc, problem.ctx["problem"]) == (
        "upgrade_broken",
        ("leak", 1),
        "cannot_move_to_version_raised",
    )
    assert "KeyError" in problem.ctx["reason"]
    assert "secret" not in problem.model_dump_json() and "the secret is 42" in caplog.text


def test_an_upgrade_that_returns_none_is_upgrade_broken_and_the_other_nodes_are_still_checked():
    """A rewrite that forgets its ``return`` is reported for its node, and the check goes on to the next node."""

    @node("forgets", title="Forgets v1", description="For a test.")
    def forgets_v1(n: int) -> int:
        return n

    @node(
        "forgets",
        title="Forgets",
        description="For a test.",
        replaces=forgets_v1,
        upgrade=Upgrade(rewrite=lambda values: None),
    )
    def forgets(n: int) -> int:
        return n

    @node("fails", title="Fails v1", description="For a test.")
    def fails_v1(n: int) -> int:
        return n

    def failing(values: dict[str, Any]) -> dict[str, Any]:
        raise ValueError("no")

    @node(
        "fails",
        title="Fails",
        description="For a test.",
        replaces=fails_v1,
        upgrade=Upgrade(rewrite=failing),
    )
    def fails(n: int) -> int:
        return n

    checked = check_registry(registry_of(forgets, fails))
    assert [(p.type, p.loc, p.ctx["problem"]) for p in checked] == [
        ("upgrade_broken", ("forgets", 1), "cannot_move_to_version_rewrite_returned_invalid"),
        ("upgrade_broken", ("fails", 1), "cannot_move_to_version_raised"),
    ]


def test_each_problem_behind_a_check_is_one_problem_with_its_message_and_its_code():
    """A ``check_registry`` problem is about one problem behind it.

    Its ``reason`` is that problem's message, and its ``problem`` that problem's type, so a test reads both without
    unpacking anything. An example with two faults gives two problems. This holds for every kind alike.
    """

    @node("size", title="Size v1", description="For a test.")
    def size_v1(n: int) -> int:
        return n

    @node(
        "size",
        title="Size",
        description="For a test.",
        replaces=size_v1,
        upgrade=Upgrade(rewrite=lambda typed: {**typed, "n": "many"}),
    )
    def size(n: int) -> int:
        return n

    [problem] = check_registry(registry_of(size))
    assert (problem.ctx["problem"], problem.ctx["reason"]) == (
        "invalid_value",
        "The graph record gives 'n' a value that isn't valid: Input should be a valid integer. Give it a value of"
        " the input's type.",
    )

    @node("pair", title="Pair", description="For a test.")
    def pair(left: str, right: str) -> str:
        return left + right

    checked = check_registry(registry_of(pair), examples={"pair": [{"lft": "a", "right": "b"}]})
    assert [(p.type, p.ctx["problem"], p.ctx["reason"]) for p in checked] == [
        (
            "example_not_compiled",
            "unknown_input",
            "'pair' is version 1 of its node, which has no input 'lft'. Use the name of one of its inputs, or remove 'lft' from the node. A node saved without a version is version 1, and registry.describe() has the inputs of the newest.",
        ),
        (
            "example_not_compiled",
            "input_has_no_value",
            "'left' gets no value. Wire an edge into it, give it a constant, or make it a graph input.",
        ),
    ]


# -- calling the body ------------------------------------------------------------------------------


class Line(TypedDict):
    amount: int


@host_type("basket", title="Basket")
class Basket(BaseModel):
    model_config = ConfigDict(frozen=True)
    items: list[str]


@host_type("ledger", title="Ledger")
class Ledger(BaseModel):
    model_config = ConfigDict(**JSON_CONFIG, frozen=True)
    lines: Table[Line]


@host_type("folder", title="Folder")
@dataclass(frozen=True)
class Folder:
    lines: Table[Line]


def _set_cell(given: pl.DataFrame) -> None:
    given[0, "amount"] = 99


@node("appends", title="Appends", description="For a test.")
def appends(items: Series[int]) -> int:
    items.append(1)
    return len(items)


@node("tags", title="Tags", description="For a test.")
def tags(items: list[str]) -> list[str]:
    items.append("new")
    return items


@node("sets_key", title="Sets key", description="For a test.")
def sets_key(counts: dict[str, int]) -> int:
    counts["new"] = 1
    return len(counts)


@node("sets_cell", title="Sets cell", description="For a test.")
def sets_cell(lines: Table[Line]) -> int:
    _set_cell(lines)
    return lines.height


@node("inserts_column", title="Inserts column", description="For a test.")
def inserts_column(lines: Table[Line]) -> int:
    lines.insert_column(1, pl.Series("note", ["x"]))
    return lines.height


@node("fills_basket", title="Fills basket", description="For a test.")
def fills_basket(basket: Basket) -> int:
    basket.items.append("new")
    return len(basket.items)


@node("edits_ledger", title="Edits ledger", description="For a test.")
def edits_ledger(ledger: Ledger) -> int:
    _set_cell(ledger.lines)
    return ledger.lines.height


@node("edits_folder", title="Edits folder", description="For a test.")
def edits_folder(folder: Folder) -> int:
    _set_cell(folder.lines)
    return folder.lines.height


class Order(BaseModel):
    total: int


@node("raises_total", title="Raises total", description="For a test.")
def raises_total(order: Order) -> int:
    order.total += 1
    return order.total


class Counter(BaseModel):
    start: int
    _seen: list[int] = PrivateAttr(default_factory=list)

    @functools.cached_property
    def after(self) -> int:
        return self.start + 1


@node("counts_seen", title="Counts seen", description="For a test.")
def counts_seen(counter: Counter) -> int:
    counter._seen.append(1)  # noqa: SLF001
    return counter.start


def test_a_body_that_reads_a_cached_property_changes_nothing():
    @node("reads_after", title="Reads after", description="For a test.")
    def reads_after(counter: Counter) -> int:
        return counter.after

    examples = {"reads_after": [{"counter": {"start": 1}}]}
    assert check_registry(registry_of(reads_after), examples=examples) == []


@pytest.mark.parametrize(
    ("changes", "example"),
    [
        (counts_seen, {"counter": {"start": 1}}),
        (raises_total, {"order": {"total": 1}}),
        (appends, {"items": [1, 2]}),
        (tags, {"items": ["old"]}),
        (sets_key, {"counts": {"old": 1}}),
        (sets_cell, {"lines": [{"amount": 1}]}),
        (inserts_column, {"lines": [{"amount": 1}]}),
        (fills_basket, {"basket": {"items": ["old"]}}),
        (edits_ledger, {"ledger": {"lines": [{"amount": 1}]}}),
        (edits_folder, {"folder": {"lines": [{"amount": 1}]}}),
    ],
)
def test_a_body_that_changes_a_value_it_was_given_is_changed_its_inputs(
    changes: Any, example: dict[str, Any]
):
    """A list, a dict, a frame, a model's field or private attribute, and a list or a frame in a field of a frozen model or dataclass, each
    changed in place."""
    [problem] = check_registry(registry_of(changes), examples={changes.id: [example]})
    [name] = example
    assert (problem.type, problem.loc, problem.ctx["input"]) == (
        "changed_its_inputs",
        (changes.id, 1),
        name,
    )
    assert problem.msg == (
        f"The node changed the value of its input {name!r} in place, which every other node that reads it sees."
        " Make a new value instead, such as [*items, item], dataclasses.replace(...), model_copy(update=...) or"
        " frame.with_columns(...)."
    )


def test_a_body_that_makes_a_new_value_is_fine():
    @node("tags_anew", title="Tags anew", description="For a test.")
    def tags_anew(items: list[str], ledger: Ledger, lines: Table[Line]) -> int:
        tagged = [*items, "new"]
        widened = lines.with_columns(note=pl.lit("x"))
        return len(tagged) + ledger.model_copy(update={"lines": widened}).lines.width

    example = {"items": ["old"], "ledger": {"lines": [{"amount": 1}]}, "lines": [{"amount": 1}]}
    assert check_registry(registry_of(tags_anew), examples={"tags_anew": [example]}) == []


def test_a_body_that_puts_a_frame_where_its_input_had_a_list_is_changed_its_inputs():
    """A frame is never the same value as a list of records with its rows, and comparing the two doesn't raise.

    ``==`` between a list and a frame raises a polars error, which was reported as the node's own failure.
    """

    @node("tabulates", title="Tabulates", description="For a test.")
    def tabulates(data: dict[str, Any]) -> int:
        data["rows"] = pl.DataFrame(data["rows"])
        return data["rows"].height

    examples = {"tabulates": [{"data": {"rows": [{"amount": 1}, {"amount": 2}]}}]}
    [problem] = check_registry(registry_of(tabulates), examples=examples)
    assert (problem.type, problem.loc, problem.ctx["input"]) == (
        "changed_its_inputs",
        ("tabulates", 1),
        "data",
    )


def test_an_example_that_does_not_run_to_the_end_or_a_pause_is_run_failed():
    @node("unsure", title="Unsure", description="For a test.", asks=True)
    def unsure(text: str) -> bool:
        raise Ask("Sure?", default="maybe")  # type: ignore[arg-type]

    @node("offline", title="Offline", description="For a test.")
    def offline(text: str) -> str:
        raise ExternalError("The service is down.")

    examples = {"unsure": [{"text": "a"}], "offline": [{"text": "a"}]}
    problems = check_registry(registry_of(unsure, offline), examples=examples)
    assert [(p.type, p.loc, p.ctx["problem"]) for p in problems] == [
        ("example_run_failed", ("unsure", 1), "invalid_ask"),
        ("example_run_failed", ("offline", 1), "external_failed"),
    ]


# -- what check_registry is given --------------------------------------------------------------------------


def test_an_example_for_a_node_or_version_not_there_is_example_for_no_node():
    examples = {"nope": [{}], ("upper", 7): [{}]}
    assert found(registry_of(upper), examples=examples) == [
        ("example_for_no_node", ("nope",)),
        ("example_for_no_node", ("upper", 7)),
    ]


def test_an_example_with_a_float_that_is_not_finite_is_not_compiled():
    @node("reads", title="Reads", description="For a test.")
    def reads(values: Series[float], thing: Any) -> int:
        return len(values)

    examples = {"reads": [{"values": [1.0, float("nan")], "thing": float("nan")}]}
    assert found(registry_of(reads), examples=examples) == [
        ("example_not_compiled", ("reads", 1)),
        ("example_not_compiled", ("reads", 1)),
    ]


def test_an_example_with_no_json_form_is_run_failed_by_its_node_and_input_and_raises_nothing():
    class Opaque:
        pass

    @node("takes", title="Takes", description="For a test.")
    def takes(thing: Any) -> str:
        return repr(thing)

    (problem,) = check_registry(registry_of(takes), examples={"takes": [{"thing": Opaque()}]})
    assert (problem.type, problem.loc, problem.ctx["problem"]) == (
        "example_not_compiled",
        ("takes", 1),
        "invalid_value",
    )
    assert "'thing'" in problem.ctx["reason"]


def test_a_body_returning_what_its_type_refuses_is_run_failed():
    @node("counts", title="Counts", description="For a test.")
    def counts(text: str) -> int:
        return "many"  # type: ignore[return-value]

    @node("tally", title="Tally", description="For a test.")
    def tally(labels: Series[str]) -> dict[str, int]:
        return {label: "one" for label in labels}  # type: ignore[misc]

    problems = check_registry(
        registry_of(counts, tally),
        examples={"counts": [{"text": "a"}], "tally": [{"labels": ["a"]}]},
    )
    assert [(p.type, p.loc, p.ctx["problem"]) for p in problems] == [
        ("example_run_failed", ("counts", 1), "invalid_output"),
        ("example_run_failed", ("tally", 1), "invalid_output"),
    ]


def test_what_a_check_says_is_made_from_its_ctx_alone():
    @node("halve", title="Halve", description="Halves a number.")
    def halve(n: int) -> float:
        return 1 / (n - n)

    registry = NodeRegistry()
    registry.add(halve)

    (found,) = check_registry(registry, examples={"halve": [{"n": 2}], "halv": [{"n": 2}]})[1:]
    (missing,) = check_registry(registry, examples={"halv": [{"n": 2}]})

    assert (
        found.type,
        found.loc,
        found.ctx["status"],
        found.ctx["reason"],
        found.ctx["problem"],
    ) == (
        "example_run_failed",
        ("halve", 1),
        "failed",
        "the node raised ZeroDivisionError",
        "execution_failed",
    )
    assert (missing.type, missing.loc, missing.ctx) == (
        "example_for_no_node",
        ("halv",),
        {"named": "'halv'"},
    )
    assert found.msg == "The example's run ended {status}: {reason}".format(**found.ctx)
    assert (
        missing.msg
        == "The example {named} is for a node the registry doesn't have. Correct its key, or remove the example.".format(
            **missing.ctx
        )
    )


# -- a node whose context the registry's class doesn't fit -----------------------------------------


class HasDatabase(Protocol):
    @property
    def database(self) -> str: ...


def _asking_for(needs: Any, **options: Any) -> Any:
    def reads(ctx: Any, text: str = "") -> str:
        raise AssertionError("no graph can call it")

    reads.__annotations__["ctx"] = Context[needs]
    return node("reads", title="Reads", description="For a test.", **options)(reads)


@pytest.mark.parametrize(
    ("needs", "code"),
    [(int, "context_does_not_fit"), (HasDatabase, "context_does_not_fit_missing_member")],
)
def test_a_node_whose_context_the_registrys_class_does_not_fit_is_found_once(needs, code):
    """No graph on the registry can use such a node, so it is reported with the code the graph would get.

    An example of it would fail on the same thing, and so would the upgrade of its older version, so neither says it
    again. An older version is looked at too, since a saved graph names it.
    """
    registry = registry_of(_asking_for(needs, replaces=_asking_for(needs)))

    assert found(registry) == [(code, ("reads", 2)), (code, ("reads", 1))]
    assert found(registry, examples={"reads": [{"text": "a"}]}, context=Session())[0] == (
        code,
        ("reads", 2),
    )
    assert Graph.compile(make_graph(registry["reads"]), registry).problems[0].type == code


def test_a_hook_of_a_node_whose_context_does_not_fit_is_still_checked():
    def broken() -> dict[str, Any]:
        raise KeyError

    def reads(ctx: Context[int]) -> dict[str, Any]:
        return {}

    definition = node("reads", title="Reads", description="For a test.", compute_outputs=broken)(
        reads
    )

    assert [code for code, _ in found(registry_of(definition))] == [
        "context_does_not_fit",
        "hook_failed",
    ]


def test_nodes_that_take_a_context_are_checked_where_the_registry_names_its_class():
    """A registry with no ``context_type`` may be a package's, meant for a host's registry. So its nodes are left be
    there, the upgrade of an older version included, and checked once they are added to the host's."""
    package = NodeRegistry()
    package.add(_asking_for(HasDatabase, replaces=_asking_for(HasDatabase)))
    host = NodeRegistry(context_type=Session)
    host.add_subregistry(package)

    assert found(package) == []
    assert {code for code, _ in found(host)} == {"context_does_not_fit_missing_member"}
