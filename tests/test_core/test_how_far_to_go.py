"""Tests for how far a ``resume()`` goes: ``up_to=``, on ``resume``, ``stream`` and ``estimate``.

``up_to=["answer"]`` calls the node ``answer`` and every node it needs, and never another. A node outside keeps the
outcomes it has, and reuses those of an earlier run that still hold.

Most tests use an editor's graph of two branches. A person presses one node many times::

    fetch  -> answer
    letter -> mail -> receipt

``mail`` says ``reuse_when_inputs_match=False``, since it sends a mail. Each call is written down in ``CALLS``.
"""

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from random import Random
from threading import Event
from typing import Any

import pytest
from conductor import (
    SKIPPED,
    Ask,
    Graph,
    GraphRecord,
    InvalidCallError,
    NodeDefinition,
    NodeError,
    Policy,
    Run,
    RunProgress,
    Series,
    make_graph,
    node,
    subgraph,
)
from conductor.events import NodeComplete, NodeStart, RunCheckpoint, RunEnd

from tests.test_core.nodes import registry_of

CALLS: list[str] = []


@pytest.fixture(autouse=True)
def _no_calls_yet() -> None:
    CALLS.clear()


def _called() -> list[str]:
    """Returns the calls made since it was last asked."""
    made = list(CALLS)
    CALLS.clear()
    return made


def _writes_down(name: str, policy: Policy = Policy()) -> NodeDefinition:
    """Returns a node of one text that writes down its call."""

    @node(name, title=name, description="For a test.", policy=policy)
    def called(text: str) -> str:
        CALLS.append(name)
        return f"{name}({text})"

    return called


fetch, answer, letter, receipt = map(_writes_down, ("fetch", "answer", "letter", "receipt"))
mail = _writes_down("mail", Policy(reuse_when_inputs_match=False))


@node("lines", title="Lines", description="For a test.")
def lines(text: str) -> Series[str]:
    CALLS.append("lines")
    return text.split(",") if text else []


@node("sign", title="Sign", description="For a test.", asks=True)
def sign(text: str) -> str:
    CALLS.append(f"sign {text}")
    raise Ask(f"Sign {text}?")


def _graph(*definitions: NodeDefinition, edges: list[tuple[str, str]] | None = None) -> Graph:
    """Returns a graph of ``definitions``, wired in a chain when ``edges`` is left out.

    With ``edges``, a node whose ``text`` no edge gives takes the graph input named for the node, and each node no
    edge reads gives the graph output named for it.
    """
    named: dict[str, Any] = {}
    if edges is not None:
        read = {source.split(".")[0] for source, _ in edges}
        given = {target for _, target in edges}
        ids = [definition.id for definition in definitions]
        named = {
            "edges": edges,
            "inputs": {name: f"{name}.text" for name in ids if f"{name}.text" not in given},
            "outputs": {name: f"{name}.result" for name in ids if name not in read},
        }
    graph = Graph.compile(make_graph(*definitions, **named), registry_of(*definitions))
    assert not graph.problems
    return graph


def _editor() -> Graph:
    return _graph(
        fetch,
        answer,
        letter,
        mail,
        receipt,
        edges=[
            ("fetch.result", "answer.text"),
            ("letter.result", "mail.text"),
            ("mail.result", "receipt.text"),
        ],
    )


INPUTS = {"fetch": "Why?", "letter": "Ida"}


def _events(run: Run, **options: Any) -> list[Any]:
    async def go() -> list[Any]:
        return [event async for event in run.stream(**options)]

    return asyncio.run(go())


def _announced(events: list[Any]) -> list[tuple[str, Any]]:
    return [(type(e).__name__, e.loc) for e in events if isinstance(e, NodeStart | NodeComplete)]


def _refused(call: Callable[[], object]) -> list[tuple[str, tuple[Any, ...], Any]]:
    with pytest.raises(InvalidCallError) as refused:
        call()
    return [(p.type, p.loc, p.ctx.get("function")) for p in refused.value.problems]


# -- the named nodes and what they need ---------------------------------------------------------------------------


def test_up_to_calls_the_named_node_and_what_it_needs_and_the_next_resume_the_rest() -> None:
    run = Run(_editor(), INPUTS).resume_sync(up_to=["answer"])

    assert _called() == ["fetch", "answer"]
    assert run.status == "ready"
    assert run.results["answer"] == {"result": "answer(fetch(Why?))"}
    assert run.results["mail"] == {"result": None}
    done = run.resume_sync()
    assert _called() == ["letter", "mail", "receipt"] and done.status == "complete"
    assert done.results == _editor().run_sync(INPUTS).results


def test_up_to_nodes_that_need_every_node_leaves_the_run_complete() -> None:
    assert _editor().run_sync(INPUTS, up_to=["answer", "receipt"]).status == "complete"


def test_an_empty_up_to_calls_nothing_and_none_is_no_bound() -> None:
    ready = Run(_editor(), INPUTS)

    assert ready.resume_sync(up_to=[]).status == "ready" and _called() == []
    assert ready.resume_sync(up_to=None).status == "complete"


def test_an_outcome_the_run_has_is_not_made_again() -> None:
    run = _editor().run_sync(INPUTS, up_to=["mail"])
    _called()

    assert run.resume_sync(up_to=["mail"]).results == run.results and _called() == []


@pytest.mark.parametrize("function", ["resume_sync", "stream", "estimate_sync"])
def test_a_wrong_up_to_is_refused_at_the_call(function: str) -> None:
    ready = Run(_editor(), INPUTS)
    go = getattr(ready, function)

    named = f"run.{function}"
    assert _refused(lambda: go(up_to="mail")) == [("invalid_argument", ("up_to",), named)]
    assert _refused(lambda: go(up_to=[5])) == [("invalid_argument", ("up_to",), named)]
    assert _refused(lambda: go(up_to=["mail", "b", "a"])) == [
        ("node_not_in_graph", ("up_to", 1), None),
        ("node_not_in_graph", ("up_to", 2), None),
    ]
    assert _called() == []


def test_a_missing_input_is_refused_only_where_a_node_that_is_needed_takes_it() -> None:
    graph = _editor()

    run = graph.run_sync({"fetch": "Why?"}, up_to=["answer"])
    assert run.status == "ready" and _called() == ["fetch", "answer"]
    for call in (
        lambda: graph.run_sync({"fetch": "Why?"}, up_to=["mail"]),
        lambda: run.resume_sync(up_to=["mail"]),
        run.resume_sync,
    ):
        assert _refused(call) == [("missing_input", ("inputs", "letter"), None)]
    assert run.again_sync({"letter": "Ida"}).status == "complete"
    assert _called() == ["letter", "mail", "receipt"]


def test_in_an_estimate_up_to_a_node_one_is_called_only_if_both_allow_it() -> None:
    free = [_writes_down(name, Policy(costs_nothing=True)) for name in ("a", "c")]
    graph = _graph(free[0], fetch, free[1], edges=[("a.result", "fetch.text")])
    inputs = dict.fromkeys(graph.inputs, "x")

    Run(graph, inputs).estimate_sync(up_to=["fetch"])
    assert _called() == ["a"]
    Run(graph, inputs).estimate_sync()
    assert sorted(_called()) == ["a", "c"]


# -- an editor: one node is pressed many times --------------------------------------------------------------------


def test_pressing_one_branch_never_calls_the_other_and_keeps_its_outcome() -> None:
    """The run is saved and read back between the presses, as a server keeps it."""
    graph = _editor()

    def kept(run: Run) -> Run:
        return Run.from_json(run.to_json(), graph)

    run = kept(graph.run_sync(INPUTS, up_to=["mail"]))
    sent = run.results["mail"]
    assert _called() == ["letter", "mail"]

    run = kept(run.resume_sync(up_to=["answer"]))
    assert _called() == ["fetch", "answer"] and run.results["mail"] == sent
    run = kept(run.resume_sync(up_to=["answer"]))
    assert _called() == [] and run.results["mail"] == sent

    # A new question is a new run. mail is never reused in one, and isn't called either.
    for question in ("How?", "When?"):
        run = kept(run.again_sync({"fetch": question}, up_to=["answer"]))
        assert _called() == ["fetch", "answer"]
        assert run.results["letter"] == {"result": "letter(Ida)"} and run.status == "ready"
    run = kept(run.again_sync(forget=["answer"], up_to=["answer"]))
    assert _called() == ["answer"]

    # Going on to the end is a run made from another, which calls mail again, as its policy says.
    run = kept(run.resume_sync())
    assert _called() == ["mail", "receipt"] and run.status == "complete"


def test_nothing_is_called_twice_whose_arguments_did_not_change() -> None:
    graph = _graph(
        fetch,
        answer,
        letter,
        receipt,
        edges=[("fetch.result", "answer.text"), ("letter.result", "receipt.text")],
    )
    run = graph.run_sync(INPUTS)
    _called()

    unchanged = run.again_sync(up_to=["fetch"])
    assert _called() == [] and unchanged.status == "complete" and unchanged.results == run.results
    changed = {"fetch": "How?", "letter": "Bo"}
    run = Run(graph, changed, previous=run).resume_sync(up_to=["fetch"])
    assert _called() == ["fetch"] and run.results["letter"] == {"result": None}
    run = Run(graph, changed, previous=run).resume_sync(up_to=["letter"])
    assert _called() == ["letter"] and run.results["fetch"] == {"result": "fetch(How?)"}
    run = Run(graph, changed, previous=run).resume_sync()
    assert _called() == ["answer", "receipt"] and run.status == "complete"


def test_an_outcome_that_does_not_hold_waits_until_its_arguments_are_back() -> None:
    graph = _editor()
    run = graph.run_sync(INPUTS)
    _called()

    for _ in range(3):
        run = Run.from_json(run.again_sync({"letter": "Bo"}, up_to=["answer"]).to_json(), graph)
        assert run.results["letter"] == {"result": None}
    assert run.again_sync({"letter": "Ida"}, up_to=["answer"]).results["letter"] == {
        "result": "letter(Ida)"
    }
    assert _called() == []


@pytest.mark.parametrize("seed", range(40))
def test_random_presses_call_only_what_is_needed_and_what_changed(seed: int) -> None:
    """A press is compared with a record of every call's arguments: a node is called when it is needed and its last
    outcome was made from other arguments, and never otherwise."""
    chance = Random(seed)

    @node("step", title="Step", description="For a test.")
    def step(said: str, x: str = "", y: str = "") -> str:
        CALLS.append(said.split("|")[0])
        return f"[{said};{x};{y}]"

    ids = [f"n{index}" for index in range(chance.randint(2, 9))]
    reads = {
        name: chance.sample(ids[:index], min(index, chance.randint(0, 2)))
        for index, name in enumerate(ids)
    }
    said = dict.fromkeys(ids, 0)
    registry = registry_of(step)
    last: dict[str, tuple[Any, ...]] = {}
    previous: Run | None = None
    for _ in range(10):
        if chance.random() < 0.7:
            said[chance.choice(ids)] = chance.randint(0, 3)
        pressed = chance.choice([*ids, None])
        needed = set(ids if pressed is None else [pressed])
        for name in reversed(ids):
            if name in needed:
                needed.update(reads[name])
        value: dict[str, str] = {}
        expected = []
        for name in ids:
            arguments = (f"{name}|{said[name]}", *(value.get(source) for source in reads[name]))
            holds = last.get(name) == arguments
            if name in needed and not holds:
                expected.append(name)
                last[name] = arguments
            if name in needed or holds:
                read = [text or "" for text in arguments[1:]]
                value[name] = f"[{arguments[0]};{';'.join([*read, '', ''][:2])}]"
        graph = Graph.compile(
            GraphRecord.model_validate(
                {
                    "nodes": {
                        name: {
                            "node": "step",
                            "inputs": {
                                "said": {"constant": f"{name}|{said[name]}"},
                                **{
                                    port: {"sources": [{"node": source, "output": "result"}]}
                                    for port, source in zip("xy", reads[name], strict=False)
                                },
                            },
                        }
                        for name in ids
                    }
                }
            ),
            registry,
        )
        run = Run(graph, previous=previous).resume_sync(up_to=pressed and [pressed])
        assert sorted(_called()) == sorted(expected)
        assert {name: shown["result"] for name, shown in run.results.items()} == {
            name: value.get(name) for name in ids
        }
        previous = Run.from_json(run.to_json(), graph)


# -- branches, loops and subgraphs --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Way:
    left: str = SKIPPED
    right: str = SKIPPED


def test_a_branch_not_taken_is_skipped_inside_and_outside() -> None:
    @node("choose", title="Choose", description="For a test.")
    def choose(text: str) -> Way:
        CALLS.append("choose")
        return Way(right=text)

    graph = _graph(
        choose, answer, mail, edges=[("choose.left", "answer.text"), ("choose.right", "mail.text")]
    )
    run = graph.run_sync({"choose": "x"}, up_to=["answer"])
    assert _called() == ["choose"] and run.status == "ready"
    assert run.progress.nodes["answer"].skipped == 1

    run = graph.run_sync({"choose": "x"}, up_to=["mail"])
    assert _called() == ["choose", "mail"] and run.status == "complete"


def test_a_node_switched_off_needs_nothing_and_a_node_outside_it_is_skipped_too() -> None:
    record = make_graph(fetch, answer).model_dump(mode="json")
    record["nodes"]["answer"]["off"] = True
    graph = Graph.compile(record, registry_of(fetch, answer))

    run = graph.run_sync({"text": "x"}, up_to=["answer"])
    assert _called() == [] and run.progress.nodes["answer"].skipped == 1
    assert graph.run_sync({"text": "x"}, up_to=["fetch"]).status == "complete"


def test_up_to_a_node_in_a_loop_calls_it_for_every_item_and_not_what_collects_it() -> None:
    @node("join", title="Join", description="For a test.")
    def join(texts: Series[str]) -> str:
        CALLS.append("join")
        return "+".join(texts)

    graph = _graph(lines, answer, join)
    run = graph.run_sync({"text": "a,b"}, up_to=["answer"])

    assert _called() == ["lines", "answer", "answer"] and run.status == "ready"
    # a node with no item to be called for has no call left, wherever it is
    empty = graph.run_sync({"text": ""}, up_to=["lines"])
    assert empty.progress.nodes["answer"].total == 0 and _called() == ["lines"]


def test_a_node_outside_reuses_the_items_that_hold_and_is_not_called_for_the_rest() -> None:
    graph = _graph(lines, answer)
    first = graph.run_sync({"text": "a,b"})
    _called()

    run = first.again_sync({"text": "new,b,a"}, up_to=["lines"])
    assert _called() == ["lines"] and run.status == "ready"
    assert run.results["answer"] == {"result": [None, "answer(b)", "answer(a)"]}
    assert run.resume_sync().status == "complete" and _called() == ["answer"]


def test_a_subgraph_named_means_all_of_it_and_one_that_is_read_only_what_is_needed() -> None:
    both = subgraph(
        "both",
        make_graph(
            fetch,
            mail,
            edges=[],
            inputs={"text": ["fetch.text", "mail.text"]},
            outputs={"fetched": "fetch.result", "mailed": "mail.result"},
        ),
        title="Both",
        description="For a test.",
    )
    graph = Graph.compile(
        make_graph(both, answer, edges=[("both.fetched", "answer.text")]),
        registry_of(both, fetch, mail, answer),
    )
    assert not graph.problems

    assert graph.run_sync({"text": "x"}, up_to=["answer"]).status == "ready"
    assert _called() == ["fetch", "answer"]
    graph.run_sync({"text": "x"}, up_to=["both"])
    assert sorted(_called()) == ["fetch", "mail"]
    ready = Run(graph, {"text": "x"})
    assert _refused(lambda: ready.resume_sync(up_to=["both/mail"])) == [
        ("node_not_in_graph", ("up_to", 0), None)
    ]


# -- what stops a run ---------------------------------------------------------------------------------------------


def test_a_needed_node_that_asks_leaves_the_run_waiting_and_an_answer_goes_on() -> None:
    graph = _graph(sign, answer, mail, edges=[("sign.result", "answer.text")])
    inputs = dict.fromkeys(graph.inputs, "x")
    run = graph.run_sync(inputs, up_to=["answer"])

    assert run.status == "waiting" and _called() == ["sign x"]
    run = run.answer(run.waiting[0], "Ida").resume_sync(up_to=["answer"])
    assert run.status == "ready" and _called() == ["answer"]


def test_a_question_outside_goes_on_waiting_while_the_named_node_is_called() -> None:
    graph = _graph(sign, answer, edges=[])
    first = graph.run_sync(dict.fromkeys(graph.inputs, "x"))
    assert first.status == "waiting"
    _called()

    run = first.again_sync({"answer": "y"}, up_to=["answer"])
    assert _called() == ["answer"]
    assert run.status == "waiting" and run.waiting == first.waiting
    # nothing holds for another text, so nothing waits, and it is asked only when the run goes on
    other = first.again_sync({"sign": "z"}, up_to=["answer"])
    assert other.status == "ready" and other.resume_sync().status == "waiting"


def test_answers_outside_are_kept_by_their_items_and_never_asked_again() -> None:
    graph = _graph(lines, sign)
    run = graph.run_sync({"text": "a,b,a"})
    run = run.answer({waiting.id: waiting.id for waiting in run.waiting}).resume_sync()
    replies = run.results["sign"]["result"]
    assert isinstance(replies, list)
    assert run.status == "complete"
    _called()

    moved = Run.from_json(run.again_sync({"text": "new,a,b,a"}, up_to=["lines"]).to_json(), graph)
    assert _called() == ["lines"] and moved.status == "ready"
    assert moved.results["sign"] == {"result": [None, *replies]}
    asked = moved.resume_sync()
    assert _called() == ["sign new"] and [w.loc for w in asked.waiting] == [("sign", 0)]


def test_a_needed_node_that_fails_fails_the_run_and_the_other_branch_still_goes() -> None:
    @node("fetch", title="Fetch", description="For a test.")
    def fetch(text: str) -> str:
        raise NodeError("Closed.")

    graph = _graph(fetch, answer, mail, edges=[("fetch.result", "answer.text")])
    run = graph.run_sync(dict.fromkeys(graph.inputs, "x"), up_to=["answer"])

    assert run.status == "failed" and run.cause is not None and run.cause.loc == ("fetch",)
    for up_to in ([], ["mail"]):
        pressed = run.resume_sync(up_to=up_to)
        assert pressed.status == "ready" and pressed.cause is None and _called() == up_to
        assert pressed.resume_sync().status == "failed"
        _called()


def test_a_node_outside_never_fails_the_run() -> None:
    """``answer`` reads a field the value doesn't have, which fails the run when ``answer`` may be called."""

    @node("fetch", title="Fetch", description="For a test.")
    def fetch(text: str) -> dict[str, str]:
        return {}

    graph = _graph(fetch, answer, edges=[("fetch.result.name", "answer.text")])

    run = graph.run_sync({"fetch": "x"}, up_to=["fetch"])
    assert run.status == "ready" and run.resume_sync().status == "failed"


def test_the_item_limit_stops_a_needed_series_and_no_other() -> None:
    graph = _graph(lines, answer, mail, edges=[("lines.result", "answer.text")])
    inputs = {"lines": "a,b,c", "mail": "x"}

    stopped = graph.run_sync(inputs, max_items=2, up_to=["lines"])
    assert stopped.status == "stopped" and _called() == ["lines"]
    # the run is over its limit, and the other branch still goes
    mailed = stopped.resume_sync(up_to=["mail"])
    assert mailed.status == "ready" and _called() == ["mail"]
    assert mailed.resume_sync().status == "stopped"
    assert mailed.resume_sync(max_items=3).status == "complete"


@pytest.mark.parametrize("up_to", [["mail"], []])
@pytest.mark.parametrize("called_again", [["lines", "mail"], ["mail"]])
def test_a_run_over_its_item_limit_still_stops_after_going_up_to_another_node(
    up_to: list[str], called_again: list[str]
) -> None:
    """The earlier run has an outcome for every item of the series. If they were reused, the run would be complete,
    though a plain ``resume()`` stops at the limit. That holds for a series called again and for one reused."""
    graph = _graph(lines, answer, mail, edges=[("lines.result", "answer.text")])
    first = graph.run_sync({"lines": "a,b,c", "mail": "x"})
    stopped = first.again_sync(max_items=2, forget=called_again)
    assert stopped.status == "stopped"
    _called()

    pressed = Run.from_json(stopped.resume_sync(up_to=up_to).to_json(), graph)
    assert pressed.status == "ready" and _called() == up_to
    # the series is shown, and nothing for its items
    assert pressed.results["lines"] == {"result": ["a", "b", "c"]}
    assert pressed.results["answer"] == {"result": [None, None, None]}
    assert pressed.resume_sync().status == stopped.resume_sync().status == "stopped"
    # what the items may reuse is still there under a higher limit
    _called()
    done = pressed.resume_sync(max_items=3)
    assert done.results == first.results and "answer" not in _called()


def test_a_skipped_item_of_a_series_over_the_limit_is_left_too() -> None:
    """A skipped call has an outcome without being made, so it could make the run complete just as a reused one."""

    @node("choose", title="Choose", description="For a test.")
    def choose(text: str) -> Way:
        return Way(right=text)

    @node("both", title="Both", description="For a test.")
    def both(text: str, left: str) -> str:
        return text + left

    graph = _graph(
        lines,
        choose,
        both,
        mail,
        edges=[("lines.result", "both.text"), ("choose.left", "both.left")],
    )
    inputs = {"lines": "a,b,c", "choose": "x", "mail": "x"}
    first = Run(graph, inputs, max_items=2, previous=graph.run_sync(inputs))

    pressed = first.resume_sync(up_to=["choose", "mail"])
    assert pressed.status == "ready" and pressed.progress.nodes["both"].skipped == 0
    assert pressed.resume_sync().status == first.resume_sync().status == "stopped"


@node("words", title="Words", description="For a test.")
def words(text: str) -> Series[str]:
    return text.split()


def test_only_the_items_of_the_inner_series_over_the_limit_are_left() -> None:
    graph = _graph(
        lines,
        words,
        answer,
        mail,
        edges=[("lines.result", "words.text"), ("words.result", "answer.text")],
    )
    inputs = {"lines": "a b c,d", "mail": "x"}
    first = Run(graph, inputs, max_items=2, previous=graph.run_sync(inputs))

    pressed = first.resume_sync(up_to=["mail"])
    assert pressed.status == "ready"
    assert pressed.results["answer"] == {"result": [[None, None, None], ["answer(d)"]]}
    assert pressed.resume_sync().status == first.resume_sync().status == "stopped"


def test_the_items_of_every_loop_inside_a_series_over_the_limit_are_left() -> None:
    """``lines`` is over the limit and each line's ``words`` isn't. A call per word is left all the same."""

    @node("both", title="Both", description="For a test.")
    def both(text: str, left: str) -> str:
        return text + left

    graph = _graph(
        lines,
        words,
        mail,
        both,
        edges=[
            ("lines.result", "words.text"),
            ("words.result", "both.text"),
            ("mail.result", "both.left"),
        ],
    )
    first = graph.run_sync({"lines": "a,b,c", "mail": "x"})
    looped = first.again_sync(forget=["mail"], up_to=["words"])

    pressed = looped.resume_sync(up_to=["mail"], max_items=2)
    assert pressed.status == "ready"
    assert pressed.resume_sync().status == looped.resume_sync(max_items=2).status == "stopped"


def test_a_reused_series_over_the_limit_stops_an_estimate_when_a_node_it_may_call_runs_per_item() -> (
    None
):
    """Only ``free`` may be called, once per line. ``lines`` is reused, so its items are known, and are too many."""
    free = _writes_down("free", Policy(costs_nothing=True))
    graph = _graph(lines, free)
    text = {"text": "a,b,c"}
    first = graph.run_sync(text)
    _called()

    estimated = graph.estimate_sync(text, max_items=2, previous=first, forget=["free"])
    free_calls = estimated.nodes["free"]
    assert (free_calls.finished, free_calls.total) == (0, 3) and _called() == []


def test_an_answered_series_over_the_limit_outside_is_reused_and_shown() -> None:
    @node("pick", title="Pick", description="For a test.", asks=True)
    def pick(text: str) -> Series[str]:
        raise Ask("Which?")

    graph = _graph(pick, answer, mail, edges=[("pick.result", "answer.text")])
    run = graph.run_sync(dict.fromkeys(graph.inputs, "x"))
    run = run.answer(run.waiting[0], ["a", "b", "c"])

    mailed = run.again_sync(up_to=["mail"], max_items=2)
    assert mailed.status == "ready"
    assert mailed.results["pick"] == {"result": ["a", "b", "c"]}
    assert mailed.resume_sync().status == "stopped"
    assert mailed.resume_sync(max_items=None).status == "complete"


def test_a_timeout_leaves_the_named_nodes_to_the_next_resume() -> None:
    @node("slow", title="Slow", description="For a test.")
    def slow(text: str) -> str:
        time.sleep(0.05)
        return text

    graph = _graph(slow, answer, mail, edges=[("slow.result", "answer.text")])
    run = graph.run_sync(dict.fromkeys(graph.inputs, "x"), up_to=["answer"], timeout=0.01)

    assert run.status == "timed_out"
    assert run.resume_sync(up_to=["answer"]).status == "ready" and _called() == ["answer"]


# -- a stream -----------------------------------------------------------------------------------------------------


def test_a_stream_announces_the_nodes_it_calls_and_those_that_reuse() -> None:
    graph = _editor()
    first = Run(graph, INPUTS)

    events = _events(first, up_to=["answer"])
    assert _announced(events) == [
        ("NodeStart", ("fetch",)),
        ("NodeStart", ("answer",)),
        ("NodeComplete", ("fetch",)),
        ("NodeComplete", ("answer",)),
    ]
    assert isinstance(events[-1], RunEnd) and events[-1].status == "ready"

    done = events[-1].run.resume_sync()
    pressed = Run(graph, {**INPUTS, "fetch": "How?"}, previous=done)
    events = _events(pressed, up_to=["fetch"])
    assert [(e.loc, e.reused) for e in events if isinstance(e, NodeComplete)] == [
        (("fetch",), 0),
        (("letter",), 1),
    ]
    # the next stream announces only what is left
    assert {loc for _, loc in _announced(_events(events[-1].run))} == {
        ("answer",),
        ("mail",),
        ("receipt",),
    }


def test_a_run_handed_back_and_its_checkpoints_go_on_as_if_up_to_was_never_said() -> None:
    hand_back = Event()

    @node("fetch", title="Fetch", description="For a test.")
    def fetch(text: str) -> str:
        CALLS.append("fetch")
        hand_back.set()
        return text

    graph = _graph(fetch, answer, mail, edges=[("fetch.result", "answer.text")])
    ready = Run(graph, {"fetch": "x", "mail": "y"})
    events = _events(ready, up_to=["answer"], checkpoint_every=0, hand_back=hand_back)

    assert _called() == ["fetch"] and events[-1].run.status == "running"
    copies = [event.run for event in events if isinstance(event, RunCheckpoint)]
    assert len(copies) == 2
    for copy in copies:
        saved = Run.from_json(copy.to_json(), graph)
        assert saved.resume_sync(up_to=["answer"]).status == "ready" and _called() == ["answer"]
        assert saved.resume_sync().status == "complete" and sorted(_called()) == ["answer", "mail"]


# -- forget -------------------------------------------------------------------------------------------------------


def test_forget_is_taken_wherever_a_run_is_made_from_another() -> None:
    graph = _editor()
    run = graph.run_sync(INPUTS)
    _called()

    def pressed(ready: Run) -> Run:
        return ready.resume_sync(up_to=["answer"])

    ways: list[Callable[[], Run]] = [
        lambda: run.again_sync(forget=["fetch"], up_to=["answer"]),
        lambda: pressed(Run(graph, INPUTS, previous=run, forget=["fetch"])),
        lambda: graph.run_sync(INPUTS, previous=run, forget=["fetch"], up_to=["answer"]),
    ]
    for way in ways:
        again = way()
        assert _called() == ["fetch"] and again.results["answer"] == run.results["answer"]


def test_a_forgotten_node_outside_is_called_when_the_run_goes_on() -> None:
    run = _editor().run_sync(INPUTS)
    _called()

    pressed = run.again_sync(forget=["letter"], up_to=["answer"])
    assert _called() == [] and pressed.results["letter"] == {"result": None}
    pressed.resume_sync()
    assert _called() == ["letter", "mail"]


def test_forget_without_a_previous_run_only_checks_the_ids() -> None:
    graph = _editor()

    assert graph.run_sync(INPUTS, forget=["fetch"]).status == "complete"
    for forget, code, loc in (
        ("fetch", "invalid_argument", ("forget",)),
        (None, "invalid_argument", ("forget",)),
        (["nope"], "node_not_in_graph", ("forget", 0)),
    ):
        function = "Run" if code == "invalid_argument" else None
        assert _refused(lambda forget=forget: Run(graph, INPUTS, forget=forget)) == [
            (code, loc, function)
        ]


# -- estimates ----------------------------------------------------------------------------------------------------


def test_an_estimate_of_a_run_made_from_another_counts_what_is_reused() -> None:
    free = _writes_down("free", Policy(costs_nothing=True))
    graph = _graph(lines, fetch, free)
    first = graph.run_sync({"text": "a,b"})
    _called()

    unchanged = Run(first.graph, first.inputs, previous=first).estimate_sync()
    assert unchanged.finished == unchanged.total and _called() == []
    grown = first.again_sync({"text": "a,b,c"}, up_to=["lines"])
    _called()
    estimated = Run(grown.graph, grown.inputs, previous=grown).estimate_sync().nodes["fetch"]
    assert (estimated.finished, estimated.total) == (2, 3) and _called() == []


@pytest.mark.parametrize("awaited", [False, True])
def test_a_graph_estimates_the_run_it_would_make_of_the_same_arguments(awaited: bool) -> None:
    """``graph.estimate`` counts the run that ``graph.run`` makes of the same arguments, and calls only what is free."""
    free = _writes_down("free", Policy(costs_nothing=True))
    given = {"text": "a,b,c"}

    @node("listed", title="Listed", description="For a test.", policy=Policy(costs_nothing=True))
    def listed(text: str) -> Series[str]:
        CALLS.append("listed")
        return text.split(",")

    graph = _graph(listed, free, fetch)

    def estimate(*args: Any, **kwargs: Any) -> RunProgress:
        if awaited:
            return asyncio.run(graph.estimate(*args, **kwargs))
        return graph.estimate_sync(*args, **kwargs)

    new = estimate(given)
    assert (new.nodes["fetch"].finished, new.nodes["fetch"].total) == (0, 3)
    assert set(_called()) == {"listed", "free"}
    # past the item limit it stops as the run would, before any call per item
    limited = estimate(given, max_items=2)
    assert (limited.nodes["free"].finished, limited.nodes["free"].total) == (0, 3)
    assert _called() == ["listed"]
    # what an earlier run lends counts as finished, but for the nodes forgotten
    first = graph.run_sync({"text": "a,b"})
    _called()
    assert estimate(given, previous=first).nodes["fetch"].finished == 2
    assert estimate(given, previous=first, forget=["fetch"]).nodes["fetch"].finished == 0
    _called()
    assert estimate(up_to=[]).finished == 0 and _called() == []
    assert _refused(lambda: estimate(given, timeout=0)) == [("invalid_limit", ("timeout",), None)]
    assert _refused(estimate) == [("missing_input", ("inputs", "text"), None)]
