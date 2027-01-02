"""Tests of the ``Worker`` that ``run_router`` serves runs through.

The tests call the worker directly, the way the routes do, with no HTTP in between. The store is kept in memory, and
a test waits for the store's own writes where it can, rather than sleeping.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import threading
import time
from asyncio import AbstractEventLoop, Task
from asyncio import Event as AsyncioEvent
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from functools import lru_cache, partial, wraps
from threading import Barrier
from threading import Event as ThreadEvent
from typing import Any, TypedDict

import polars as pl
import pytest
from conductor import (
    Ask,
    Context,
    Graph,
    GraphRecord,
    InvalidCallError,
    NodeError,
    NodeRegistry,
    Policy,
    Problem,
    Run,
    Series,
    Table,
    emit,
    host_type,
    make_graph,
)
from conductor.events import EventOf, NodeEmitted
from conductor_providers import (
    RunChanges,
    RunOutcome,
    RunView,
    StoredRun,
    StoreFailedError,
    Worker,
    current_run_id,
    run_id_filter,
)
from pydantic import BaseModel, ConfigDict, GetCoreSchemaHandler, TypeAdapter
from pydantic_core import core_schema
from pytest import LogCaptureFixture, MonkeyPatch

from tests.test_providers.in_memory import (
    BEGUN_RUN_STATE,
    EVERY_RUN,
    Door,
    MemoryStore,
    Stoppable,
    applied,
    asking,
    gated,
    handed_back,
    is_checkpoint,
    left_running,
    stoppable,
    stopping,
)

#: The metadata of the runs the tests start: the user who started each one.
ANNA = {"user": "anna"}


def _worker(store: MemoryStore, registry: NodeRegistry[Any], **settings: Any) -> Worker[Any, Any]:
    """Returns a worker on ``store`` whose runs keep a dict of metadata.

    Any setting that ``settings`` leaves out keeps the worker's own default.
    """
    worker: Worker[Any, Any] = Worker(store, nodes_for=lambda metadata: registry, **settings)
    return worker


async def _started(
    worker: Worker[Any, Any],
    graph: GraphRecord,
    inputs: Mapping[str, Any],
    metadata: Any = ANNA,
    previous: str | None = None,
) -> str:
    """Starts a run, and returns its id."""
    return (await worker.create(graph, inputs, metadata, previous=previous, allows=EVERY_RUN)).id


async def _again(worker: Worker[Any, Any], store: MemoryStore, run_id: str) -> RunView:
    """Makes a new run from the run ``run_id``, with its inputs as they are, and returns it as it ends."""
    again = await worker.again(run_id, {}, ANNA, allows=EVERY_RUN)
    return await store.ended(again.id)


async def _resume_calls(store: MemoryStore, run_id: str) -> int:
    """Counts the resume calls that have started on the run. Each one stores a ``run_start`` event."""
    return [event["type"] for event in await store.stored_events(run_id)].count("run_start")


# -- making a worker ------------------------------------------------------------------------------


#: What a context function gives when it has nothing to close.
_Entered = AbstractAsyncContextManager[str]


class _Contexts:
    """A host's class that makes contexts, by a method and by being called."""

    def context(self, run_id: str, metadata: object, stop: ThreadEvent) -> _Entered:
        return nullcontext(run_id)

    def __call__(self, run_id: str, metadata: object, stop: ThreadEvent) -> _Entered:
        return nullcontext(run_id)

    def without_a_run_id(self, metadata: object, stop: ThreadEvent) -> _Entered:
        return nullcontext("no id")


class _UnreadableSignature:
    """A callable whose signature Python can't read, as some written in C are."""

    __signature__ = "not a signature"

    def __call__(self, run_id: str, metadata: object, stop: ThreadEvent) -> _Entered:
        return nullcontext(run_id)


def _with_a_database(database: str, run_id: str, metadata: object, stop: ThreadEvent) -> _Entered:
    return nullcontext(run_id)


def _without_a_run_id(metadata: object, stop: ThreadEvent) -> _Entered:
    return nullcontext("no id")


@wraps(_without_a_run_id)
def _wrapper_that_takes_the_run_id(run_id: str, metadata: object, stop: ThreadEvent) -> _Entered:
    return _without_a_run_id(metadata, stop) and nullcontext(run_id)


def _handing_on(function: Callable[..., Any]) -> Callable[..., Any]:
    """An ordinary decorator, which hands on whatever it is given."""

    @wraps(function)
    def call(*args: Any, **kwargs: Any) -> Any:
        return function(*args, **kwargs)

    return call


@wraps(_without_a_run_id)
def _wrapper_that_drops_the_run_id(run_id: str, *rest: Any) -> _Entered:
    return _without_a_run_id(*rest) and nullcontext(run_id)


@pytest.mark.parametrize(
    "context",
    [
        pytest.param(_handing_on(_Contexts().context), id="decorated method"),
        pytest.param(_handing_on(_wrapper_that_takes_the_run_id), id="decorated wrapper"),
        pytest.param(_wrapper_that_drops_the_run_id, id="wrapper that names the run's id alone"),
        pytest.param(lambda run_id, metadata, stop: nullcontext(run_id), id="lambda"),
        pytest.param(_Contexts().context, id="method"),
        pytest.param(_Contexts(), id="called object"),
        pytest.param(partial(_with_a_database, "runs.db"), id="partial"),
        pytest.param(lambda *args: nullcontext(args[0]), id="*args"),
        pytest.param(lambda run_id, *rest: nullcontext(run_id), id="the rest as *args"),
        pytest.param(
            lambda run_id, metadata, stop, database="runs.db": nullcontext(run_id), id="default"
        ),
        pytest.param(
            lambda run_id, metadata, stop, *, db="runs.db": nullcontext(run_id),
            id="keyword default",
        ),
        pytest.param(_UnreadableSignature(), id="unreadable signature"),
        pytest.param(_wrapper_that_takes_the_run_id, id="wrapper of one that doesn't"),
    ],
)
async def test_a_context_that_can_be_called_with_the_three_arguments_is_taken_and_gets_the_runs_id(
    context: Any,
) -> None:
    registry, store = NodeRegistry(context_type=str), MemoryStore()

    @registry.node("who", title="Who", description="For a test.")
    def who(ctx: Context[str], text: str) -> str:
        return ctx

    worker = _worker(store, registry, context=context)
    async with worker.serving():
        run_id = await _started(worker, make_graph(who), {"text": ""})
        ended = await store.ended(run_id)

    assert ended.outputs == {"result": run_id}


@pytest.mark.parametrize(
    "context",
    [
        pytest.param(_handing_on(_without_a_run_id), id="decorated"),
        pytest.param(_handing_on(_handing_on(_without_a_run_id)), id="decorated twice"),
        pytest.param(lru_cache(_without_a_run_id), id="lru_cache"),
        pytest.param(lambda metadata, stop: metadata, id="lambda"),
        pytest.param(_Contexts().without_a_run_id, id="method"),
        pytest.param(partial(_with_a_database, "runs.db", "r1"), id="partial"),
        pytest.param(lambda run_id, metadata, stop, database: run_id, id="four arguments"),
        pytest.param(lambda run_id, metadata, *, stop: run_id, id="stop by keyword only"),
        pytest.param("a context", id="not a function"),
    ],
)
def test_a_context_that_cant_be_called_with_the_three_arguments_is_refused_as_the_worker_is_made(
    context: Any,
) -> None:
    """Every resume call would raise, and every run the worker takes would end ``failed``."""
    with pytest.raises(TypeError, match=r"can't be called as context\(run_id, metadata, stop\)"):
        _worker(MemoryStore(), NodeRegistry(), context=context)


# -- creating a run -------------------------------------------------------------------------------


def test_a_cached_context_that_takes_the_three_arguments_is_taken() -> None:
    """Python can't read the signature of a cached function as its own, so it is judged by the one it caches."""
    _worker(
        MemoryStore(),
        NodeRegistry(),
        context=lru_cache(lambda run_id, metadata, stop: nullcontext(run_id)),
    )


async def test_a_run_created_from_a_previous_one_of_an_earlier_version_of_its_graph_calls_only_what_the_edit_changed() -> (
    None
):
    registry, store, calls = NodeRegistry(), MemoryStore(), []

    @registry.node("split", title="Split", description="For a test.")
    def split(n: int) -> Series[int]:
        return list(range(n))

    @registry.node("square", title="Square", description="For a test.")
    def square(i: int) -> int:
        calls.append(f"square {i}")
        return i * i

    @registry.node("add", title="Add", description="For a test.")
    def add(i: int, amount: int) -> int:
        calls.append(f"add {i}")
        return i + amount

    worker = _worker(store, registry)
    async with worker.serving():
        first = await _started(worker, make_graph(split, square), {"n": 3})
        assert (await store.ended(first)).status == "complete"

        edited = make_graph(split, square, add, constants={"add.amount": 1})
        second = await _started(worker, edited, {"n": 3}, previous=first)
        ended = await store.ended(second)
        assert (ended.status, ended.outputs) == ("complete", {"result": [1, 2, 5]})
        assert calls == ["square 0", "square 1", "square 2", "add 0", "add 1", "add 4"]


async def test_a_waiting_run_moves_onto_an_edited_record_as_a_new_run_from_it_and_the_old_one_is_cancelled() -> (
    None
):
    """A host moves a waiting run onto an edited record with ``create(..., previous=)``, then cancels the old run.

    The new run asks nothing it was answered, and its question waits under the old waiting id. In the old run, now
    cancelled, nothing waits.
    """
    registry, store, calls = NodeRegistry(), MemoryStore(), []

    @registry.node("names", title="Names", description="For a test.")
    def names(text: str) -> Series[str]:
        return text.split()

    @registry.node("approve", title="Approve", description="For a test.", asks=True)
    def approve(name: str) -> bool:
        calls.append(name)
        raise Ask(f"Pay {name}?")

    @registry.node("tally", title="Tally", description="For a test.")
    def tally(approved: Series[bool], prefix: str) -> str:
        return f"{prefix}{sum(approved)} of {len(approved)}"

    def drawn(prefix: str) -> GraphRecord:
        return make_graph(names, approve, tally, constants={"tally.prefix": prefix})

    worker = _worker(store, registry)
    async with worker.serving():
        old = await _started(worker, drawn("v1: "), {"text": "ida bo"})
        first_waiting = (await store.ended(old)).waiting[0].id
        await worker.answer(old, {first_waiting: True}, allows=EVERY_RUN)
        still_waiting = [w.id for w in (await store.ended(old)).waiting]
        calls.clear()

        moved = await _started(worker, drawn("v2: "), {"text": "ida bo"}, previous=old)
        assert (await store.ended(moved)).status == "waiting"
        await worker.cancel(old, allows=EVERY_RUN)
        cancelled = await store.ended(old)

        assert calls == [] and [w.id for w in (await store.ended(moved)).waiting] == still_waiting
        assert (cancelled.status, cancelled.waiting) == ("cancelled", [])
        await worker.answer(moved, {still_waiting[0]: False}, allows=EVERY_RUN)
        assert (await store.ended(moved)).outputs == {"result": "v2: 1 of 2"} and calls == []


def _registry_that_drops_old() -> tuple[
    NodeRegistry[Any], NodeRegistry[Any], GraphRecord, GraphRecord
]:
    """Returns two registries and two graphs, for a node that a later version drops.

    The first registry has the nodes ``split``, ``square`` and ``old``, and the second is the same without ``old``.
    The first graph uses all three nodes, and the second is that graph edited to drop ``old``.
    """
    later: NodeRegistry[Any] = NodeRegistry()

    @later.node("split", title="Split", description="For a test.")
    def split(n: int) -> Series[int]:
        return list(range(n))

    @later.node("square", title="Square", description="For a test.")
    def square(i: int) -> int:
        return i * i

    earlier: NodeRegistry[Any] = NodeRegistry()
    earlier.add_subregistry(later)

    @earlier.node("old", title="Old", description="For a test.")
    def old(i: int) -> int:
        return i

    return earlier, later, make_graph(split, square, old), make_graph(split, square)


async def test_a_run_created_from_a_previous_run_that_cant_be_loaded_on_the_callers_nodes_is_refused_with_its_graphs_problems() -> (
    None
):
    earlier, later, uses_old, edited = _registry_that_drops_old()
    store = MemoryStore()
    starter = _worker(store, earlier)
    async with starter.serving():
        first = await _started(starter, uses_old, {"n": 2})
        assert (await store.ended(first)).status == "complete"
    worker = _worker(store, later)
    async with worker.serving():
        with pytest.raises(InvalidCallError) as refused:
            await worker.create(edited, {"n": 2}, ANNA, previous=first, allows=EVERY_RUN)

        # the previous run's own graph, the one it was saved from, uses a node the caller's nodes don't have
        assert [(problem.type, problem.loc) for problem in refused.value.problems] == [
            ("unknown_node", ("previous", "nodes", "old"))
        ]
        assert list(store.rows) == [first]  # nothing is stored
        created = await _started(worker, edited, {"n": 2})  # without previous=, it goes through
        assert (await store.ended(created)).outputs == {"result": [0, 1]}


async def test_a_graph_created_from_a_previous_run_is_refused_for_its_own_problems_and_its_inputs_before_the_previous_runs() -> (
    None
):
    earlier, later, uses_old, edited = _registry_that_drops_old()
    store = MemoryStore()
    starter = _worker(store, earlier)
    async with starter.serving():
        first = await _started(starter, uses_old, {"n": 2})
        await store.ended(first)
    worker = _worker(store, later)
    async with worker.serving():
        previous = first
        with pytest.raises(InvalidCallError) as broken:
            await worker.create(
                {"nodes": {"x": {"node": "nonesuch"}}},
                {},
                ANNA,
                previous=previous,
                allows=EVERY_RUN,
            )
        with pytest.raises(InvalidCallError) as wrong_input:
            await worker.create(edited, {"n": "two"}, ANNA, previous=previous, allows=EVERY_RUN)

    assert [problem.type for problem in broken.value.problems] == ["unknown_node"]
    assert [problem.type for problem in wrong_input.value.problems] == ["invalid_input"]


async def test_a_worker_that_never_served_refuses_to_make_a_run_running_and_one_that_left_hands_the_run_back() -> (
    None
):
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    worker = _worker(store, registry)

    with pytest.raises(RuntimeError, match=r"serving\(\)"):
        await _started(worker, graph, inputs)
    assert store.rows == {}  # refused before anything was stored
    # a process that only stores runs uses writes, and the first sweep of a worker that serves starts them
    await store.create(worker.writes.create(graph, inputs, ANNA, run_id="stored"))

    async with worker.serving():
        assert (await store.ended("stored")).status == "waiting"
        run_id = await _started(worker, graph, inputs)
        assert (await store.ended(run_id)).status == "waiting"

    assert (await worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN)).status == "running"
    created = await _started(worker, graph, inputs)
    for each_handed_back in (
        run_id,
        created,
    ):  # handed back, so the next worker to serve takes them over
        row = await store.until(each_handed_back, lambda row: row.owner is None)
        assert (row.status, row.lease_until) == ("running", 0.0)

    async with _worker(store, registry).serving():
        assert (await store.ended(run_id)).outputs == {"busy": "x", "after": True}
        assert (await store.ended(created)).status == "waiting"


class _TransactionStore(MemoryStore):
    """A ``MemoryStore`` whose ``create`` and ``update`` inside ``transaction()`` land only when the transaction
    commits, as a host's writes inside a database transaction of its own do. It counts the reads of each run."""

    def __init__(self) -> None:
        super().__init__()
        self.reads: dict[str, int] = {}
        self._uncommitted: list[Callable[[], Awaitable[object]]] | None = None

    async def create(self, run: StoredRun) -> None:
        if self._uncommitted is None:
            await super().create(run)
        else:
            self._uncommitted.append(partial(MemoryStore.create, self, run))

    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        if self._uncommitted is None:
            return await super().update(run_id, rev, changes, event)
        if self.rows[run_id].rev != rev:
            return False
        self._uncommitted.append(partial(MemoryStore.update, self, run_id, rev, changes, event))
        return True

    async def get(self, run_id: str) -> StoredRun | None:
        self.reads[run_id] = self.reads.get(run_id, 0) + 1
        return await super().get(run_id)

    async def transaction(self, unit: Callable[[], Awaitable[str]]) -> str:
        """Runs ``unit`` in a transaction, once more if it raises, as a host retries a serializable transaction."""
        for attempt in (1, 2):
            self._uncommitted = []
            try:
                created = await unit()
                if attempt == 1:
                    raise _SerializationFailure
            except _SerializationFailure:
                continue
            finally:
                uncommitted, self._uncommitted = self._uncommitted, None
            for write in uncommitted:
                await write()
            return created
        raise AssertionError("the retry failed too")


class _SerializationFailure(Exception):
    """What a database raises to make a host retry a serializable transaction."""


async def test_a_run_created_in_a_transaction_that_is_retried_is_started_once_and_only_after_the_commit(
    caplog: LogCaptureFixture,
) -> None:
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    store = _TransactionStore()
    worker = _worker(store, registry)
    created: list[str] = []

    async def unit() -> str:
        created.append(f"try-{len(created)}")
        await store.create(worker.writes.create(graph, inputs, ANNA, run_id=created[-1]))
        return created[-1]

    async with worker.serving():
        committed = await store.transaction(unit)
        assert list(store.rows) == [committed] and store.written[committed] == []
        await worker.resume(committed, allows=EVERY_RUN)
        assert (await store.ended(committed)).status == "waiting"

    rolled_back = created[0]
    assert rolled_back != committed and rolled_back not in store.reads
    assert await _resume_calls(store, committed) == 1
    assert [record.getMessage() for record in caplog.records if record.levelname == "ERROR"] == []


async def test_a_run_the_host_stored_is_started_by_a_resume_and_by_the_sweep_when_nobody_resumes_it() -> (
    None
):
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        await store.swept.wait()  # so no sweep takes the run before the resume does
        await store.create(worker.writes.create(graph, inputs, ANNA, run_id="run"))
        row = store.rows["run"]
        assert (row.status, row.owner, row.lease_until) == ("running", None, 0.0)
        resumed = await worker.resume("run", allows=EVERY_RUN)
        # this worker has it now, so this one is left as it is
        again = await worker.resume("run", allows=EVERY_RUN)
        assert (resumed.status, again.status) == ("running", "running")
        assert (await store.ended("run")).status == "waiting"
        assert await _resume_calls(store, "run") == 1

    swept = MemoryStore()
    sweeping = _worker(swept, registry, lease=0.3)
    async with sweeping.serving():
        await swept.create(sweeping.writes.create(graph, inputs, ANNA, run_id="forgotten"))
        assert (await swept.ended("forgotten")).status == "waiting"
        assert await _resume_calls(swept, "forgotten") == 1


# -- how a run's values are read back -------------------------------------------------------------


async def test_an_output_that_isnt_finite_is_stored_as_its_text() -> None:
    registry, store = NodeRegistry(), MemoryStore()

    @registry.node("edges", title="Edges", description="For a test.")
    def edges(x: int) -> list[float]:
        return [float("inf"), float("-inf"), float("nan"), x]

    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, make_graph(edges), {"x": 1})

        assert (await store.ended(run_id)).outputs == {
            "result": ["Infinity", "-Infinity", "NaN", 1.0]
        }


@host_type("cents", title="Cents")
class Cents:
    """A host's own type, which only its own pydantic schema can write as JSON."""

    def __init__(self, cents: int) -> None:
        self.cents = cents

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        return core_schema.no_info_plain_validator_function(
            lambda value: value if isinstance(value, cls) else cls(int(value)),
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda price: price.cents
            ),
        )


async def test_an_output_only_its_own_type_can_write_completes_as_it_does_in_the_engine() -> None:
    registry, store = NodeRegistry(), MemoryStore()

    @registry.node("price", title="Price", description="For a test.")
    def price(cents: int) -> Cents:
        return Cents(cents)

    @registry.node("prices", title="Prices", description="For a test.")
    def prices(cents: int) -> Series[Cents]:
        return [Cents(cents), Cents(cents + 1)]

    graph = make_graph(
        price,
        prices,
        edges=[],
        inputs={"price": "price.cents", "prices": "prices.cents"},
        outputs={"price": "price.result", "prices": "prices.result"},
    )
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, {"price": 5, "prices": 7})

        ended = await store.ended(run_id)
        assert (ended.status, ended.outputs, ended.cause) == (
            "complete",
            {"price": 5, "prices": [7, 8]},
            None,
        )


class Part(TypedDict):
    text: str


async def test_a_table_made_for_each_item_is_stored_as_its_columns_per_item() -> None:
    registry, store = NodeRegistry(), MemoryStore()

    @registry.node("split", title="Split", description="For a test.")
    def split(text: str) -> Series[str]:
        return text.split(",")

    @registry.node("as-table", title="As table", description="For a test.")
    def as_table(text: str) -> Table[Part]:
        return pl.DataFrame({"text": [text]})

    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, make_graph(split, as_table), {"text": "a,b"})

        ended = await store.ended(run_id)
        columns = [
            {"columns": [{"name": "text", "type": "str", "values": [text]}]} for text in ("a", "b")
        ]
        assert (ended.status, ended.outputs) == ("complete", {"result": columns})


# -- an item limit, a resume ----------------------------------------------------------------------


@pytest.mark.parametrize("higher", [2, None])
async def test_a_run_stopped_at_its_item_limit_says_why_and_is_resumed_at_the_same_or_a_higher_limit(
    higher: int | None,
) -> None:
    """A resume with no ``max_items`` keeps the run's limit, and ``None`` removes it."""
    registry, store = NodeRegistry(), MemoryStore()

    @registry.node("split", title="Split", description="For a test.")
    def split(text: str) -> Series[str]:
        return text.split(",")

    @registry.node("up", title="Up", description="For a test.")
    def up(text: str) -> str:
        return text.upper()

    worker = _worker(store, registry, max_items=1)
    async with worker.serving():

        async def last_end() -> dict[str, Any]:
            return [
                event for event in await store.stored_events(run_id) if event["type"] == "run_end"
            ][-1]

        run_id = await _started(worker, make_graph(split, up), {"text": "a,b"})
        stopped = await store.ended(run_id)
        assert stopped.status == "stopped" and stopped.cause is not None
        assert stopped.cause.type == (await last_end())["cause"]["type"] == "item_limit"
        assert stopped.cause.ctx == {"series": "split.result", "items": 2, "max_items": 1}

        await worker.resume(run_id, allows=EVERY_RUN)
        assert (await store.ended(run_id)).status == "stopped"
        await worker.resume(run_id, max_items=higher, allows=EVERY_RUN)
        completed = await store.ended(run_id)
        assert completed.outputs == {"result": ["A", "B"]}
        assert completed.cause is None and (await last_end())["cause"] is None


async def test_an_item_limit_raised_by_a_resume_applies_to_every_resume_call_after_it() -> None:
    registry, store = NodeRegistry(), MemoryStore()

    @registry.node("split", title="Split", description="For a test.")
    def split(n: int) -> Series[int]:
        return list(range(n))

    @registry.node("ask", title="Ask", description="For a test.", asks=True)
    def ask(x: int) -> int:
        raise Ask("ok?")

    worker = _worker(store, registry, max_items=3)
    async with worker.serving():
        run_id = await _started(
            worker,
            make_graph(split, ask, edges=[("split.result", "ask.x")], constants={"split.n": 5}),
            {},
        )
        assert (await store.ended(run_id)).status == "stopped"

        await worker.resume(run_id, max_items=10, allows=EVERY_RUN)
        assert (
            json.loads(store.rows[run_id].run)["max_items"] == 10
        )  # stored with the claim, so a call given up before its first checkpoint is resumed with it
        waiting = (await store.ended(run_id)).waiting
        assert len(waiting) == 5
        assert (
            await worker.answer(run_id, {waiting[0].id: 7}, allows=EVERY_RUN)
        ).status == "running"
        after = await store.ended(run_id)
        assert (after.status, len(after.waiting)) == ("waiting", 4)


async def test_a_resume_with_a_higher_item_limit_of_an_unreadable_saved_run_is_refused_and_leaves_the_row() -> (
    None
):
    registry, store = NodeRegistry(), MemoryStore()

    @registry.node("split", title="Split", description="For a test.")
    def split(text: str) -> Series[str]:
        return text.split(",")

    @registry.node("up", title="Up", description="For a test.")
    def up(text: str) -> str:
        return text.upper()

    worker = _worker(store, registry, max_items=1)
    async with worker.serving():
        run_id = await _started(worker, make_graph(split, up), {"text": "a,b"})
        assert (await store.ended(run_id)).status == "stopped"
        store.rows[run_id] = unreadable = dataclasses.replace(store.rows[run_id], run="{")

        with pytest.raises(InvalidCallError) as refused:
            await worker.resume(run_id, max_items=5, allows=EVERY_RUN)

        assert [problem.type for problem in refused.value.problems] == [
            "saved_run_unreadable"
        ] and store.rows[run_id] == unreadable


@pytest.mark.parametrize("ends", ["admitted", "cancelled"])
async def test_an_item_limit_raised_before_any_resume_call_is_kept_by_the_row(ends: str) -> None:
    """Under ``hold_runs`` no resume call follows the resume until the host admits the run, and none may ever."""
    registry, store = NodeRegistry(), MemoryStore()

    @registry.node("split", title="Split", description="For a test.")
    def split(text: str) -> Series[str]:
        return text.split(",")

    @registry.node("up", title="Up", description="For a test.")
    def up(text: str) -> str:
        return text.upper()

    worker = _worker(store, registry, max_items=1, hold_runs=True)
    async with worker.serving():
        run_id = await _started(worker, make_graph(split, up), {"text": "a,b"})
        await worker.admit(run_id, allows=EVERY_RUN)
        assert (await store.ended(run_id)).status == "stopped"

        for wrong in (0, True):
            with pytest.raises(InvalidCallError) as refused:
                await worker.resume(run_id, max_items=wrong, allows=EVERY_RUN)
            assert [(p.type, p.loc) for p in refused.value.problems] == [
                ("invalid_limit", ("max_items",))
            ]
        assert (await worker.resume(run_id, max_items=2, allows=EVERY_RUN)).status == "running"
        assert (await worker.load(run_id, allows=EVERY_RUN)).max_items == 2
        if ends == "cancelled":
            await worker.cancel(run_id, allows=EVERY_RUN)
            run_id = (await worker.again(run_id, {}, ANNA, allows=EVERY_RUN)).id
        await worker.admit(run_id, allows=EVERY_RUN)
        assert (await store.ended(run_id)).outputs == {"result": ["A", "B"]}


@pytest.mark.parametrize(
    ("status", "max_items", "refusal"),
    [
        ("running", 5, ("new_item_limit_not_taken", {"status": "running"})),
        ("waiting", 5, ("new_item_limit_not_taken", {"status": "waiting"})),
        ("complete", 5, ("new_item_limit_not_taken", {"status": "complete"})),
        ("cancelled", 5, ("new_item_limit_not_taken", {"status": "cancelled"})),
        ("declined", 5, ("new_item_limit_not_taken", {"status": "declined"})),
        ("waiting", None, ("new_item_limit_not_taken", {"status": "waiting"})),
    ],
)
async def test_only_a_run_whose_last_resume_call_ended_early_takes_a_new_item_limit(
    status: str, max_items: int | None, refusal: tuple[str, dict[str, str]]
) -> None:
    """Without a limit, a resume leaves each of these runs as it is, and is no error."""
    registry, graph, gate, inputs, waiting_id = asking()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        if status != "running":
            gate.set()
            await store.ended(run_id)
        if status == "complete":
            await worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN)
            await store.ended(run_id)
        if status == "cancelled":
            await worker.cancel(run_id, allows=EVERY_RUN)
        if status == "declined":
            await worker.decline(run_id, waiting_id, allows=EVERY_RUN)

        with pytest.raises(InvalidCallError) as refused:
            await worker.resume(run_id, max_items, allows=EVERY_RUN)
        assert (await worker.resume(run_id, allows=EVERY_RUN)).status == status

        assert [(problem.type, problem.ctx) for problem in refused.value.problems] == [refusal]
        gate.set()


# -- taking a run over ----------------------------------------------------------------------------


@pytest.mark.parametrize("owner", ["a-dead-worker", None])
async def test_a_takeover_logs_one_line_with_the_runs_id_and_a_run_handed_back_logs_none(
    owner: str | None, caplog: LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, "conductor_providers")
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    store = MemoryStore()
    left = left_running("r1", graph, Run(Graph.compile(graph, registry), inputs), owner=owner)
    await store.create(left)

    async with _worker(store, registry).serving():
        assert (await store.ended("r1")).status == "waiting"

    logged = [
        (record.levelname, vars(record)["run_id"], "taken over" in record.getMessage())
        for record in caplog.records
        if record.name == "conductor_providers"
    ]
    assert logged == ([("INFO", "r1", True)] if owner else [])


# -- loading a run --------------------------------------------------------------------------------


async def test_load_gives_what_each_node_gave_for_a_run_in_any_state() -> None:
    registry, store, gate = NodeRegistry(), MemoryStore(), ThreadEvent()

    @registry.node("fetch", title="Fetch", description="For a test.")
    def fetch(url: str) -> str:
        return f"the page at {url}"

    @registry.node("approve", title="Approve", description="For a test.", asks=True)
    def approve(text: str) -> bool:
        raise Ask("Go on?")

    @registry.node("send", title="Send", description="For a test.", policy=Policy(concurrency=2))
    def send(ok: bool, text: str) -> str:
        gate.wait(5)
        if text == "bad":
            raise NodeError("There is no mail server.", type="no_server")
        return "sent"

    fetched = {"result": "the page at a"}
    worker = _worker(store, registry, checkpoint_every=0)

    async def loaded(run_id: str) -> tuple[Run, str]:
        view = await worker.read(run_id, allows=EVERY_RUN)
        return await worker.load(run_id, allows=EVERY_RUN), view.status

    graph = make_graph(fetch, approve, send, inputs={"send": "send.text"})
    async with worker.serving():
        ids = {
            name: await _started(worker, graph, {"url": "a", "send": name})
            for name in ("sent", "bad", "declined", "cancelled")
        }
        for run_id in ids.values():
            await store.ended(run_id)
            run, status = await loaded(run_id)
            assert (run.status, status, run.results["fetch"]) == ("waiting", "waiting", fetched)
            asked = run.waiting[0].id
        await worker.decline(ids["declined"], asked, reason="No", allows=EVERY_RUN)
        await worker.cancel(ids["cancelled"], reason="Closed", allows=EVERY_RUN)
        for name in ("sent", "bad"):
            await worker.answer(ids[name], {asked: True}, allows=EVERY_RUN)
        run, status = await loaded(ids["sent"])
        assert (status, run.results["approve"]) == ("running", {"result": True})
        gate.set()
        for name, ends in (("sent", "complete"), ("bad", "failed")):
            assert (await store.ended(ids[name])).status == ends

    found = {name: await loaded(run_id) for name, run_id in ids.items()}
    assert {name: run.results["fetch"] for name, (run, _) in found.items()} == dict.fromkeys(
        ids, fetched
    )
    assert {name: (run.status, status) for name, (run, status) in found.items()} == {
        "sent": ("complete", "complete"),
        "bad": ("failed", "failed"),
        "declined": ("declined", "declined"),
        "cancelled": ("cancelled", "cancelled"),
    }
    assert found["sent"][0].results["send"] == {"result": "sent"}
    reasons = [found[name][0].cause for name in ("declined", "cancelled")]
    assert [cause and cause.ctx["reason"] for cause in reasons] == ["No", "Closed"]


async def test_load_refuses_a_run_the_request_may_not_see_and_one_its_nodes_cant_read() -> None:
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        await store.ended(run_id)

    for asked_for, by, allows, code in (
        ("nothing", worker, EVERY_RUN, "unknown_run"),
        (run_id, worker, lambda metadata: False, "unknown_run"),
        (run_id, _worker(store, NodeRegistry()), EVERY_RUN, "unknown_node"),
    ):
        with pytest.raises(InvalidCallError) as refused:
            await by.load(asked_for, allows=allows)
        assert {problem.type for problem in refused.value.problems} == {code}


# -- a cancel -------------------------------------------------------------------------------------


async def test_a_cancel_reaches_the_resume_call_that_an_answer_queued_during_the_previous_one_started() -> (
    None
):
    registry, graph, gates, calls = gated()
    inputs = {"csv": "a,b", "text": "x", "question": "y"}
    for gate in ("first", "second"):
        gates[gate].set()
    (waiting,) = Graph.compile(graph, registry).run_sync(inputs).waiting
    gates["first"].clear()
    gates["second"].clear()
    calls.clear()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        assert (
            await worker.answer(run_id, {waiting.id: True}, allows=EVERY_RUN)
        ).status == "running"
        gates["first"].set()
        await asyncio.to_thread(gates["per_item_called"].wait, 5)
        assert (await worker.cancel(run_id, allows=EVERY_RUN)).status == "running"
        gates["second"].set()

        assert (await store.ended(run_id)).status == "cancelled" and calls == ["a"]


async def test_a_cancel_sent_while_a_dead_worker_held_the_run_is_kept_when_another_takes_it_over() -> (
    None
):
    registry, graph, gates, calls = gated()
    for gate in gates.values():
        gate.set()
    run = Graph.compile(graph, registry).run_sync({"csv": "a,b", "text": "x", "question": "y"})
    answered = run.answer({run.waiting[0].id: True})
    calls.clear()
    store = MemoryStore()
    worker = _worker(store, registry)
    await store.create(left_running("taken", graph, answered, owner="a-dead-worker"))

    assert (await worker.cancel("taken", allows=EVERY_RUN)).status == "running"
    async with worker.serving():  # the worker takes over the run whose lease ran out straight away
        assert (await store.ended("taken")).status == "cancelled" and calls == []

        assert (await _again(worker, store, "taken")).status == "complete" and calls == ["a", "b"]


async def test_a_pending_cancels_reason_reaches_the_cause_and_the_run_end_and_a_second_cancel_keeps_the_first_reason() -> (
    None
):
    """The worker that takes over a run hears the pending cancel, and its ``run_cancelled`` keeps the cancel's reason
    in ``ctx.reason``. A second cancel while the first is pending keeps the first one's reason, as the first reply to a
    question wins."""
    registry, graph, gates, calls = gated()
    for gate in gates.values():
        gate.set()
    run = Graph.compile(graph, registry).run_sync({"csv": "a,b", "text": "x", "question": "y"})
    answered = run.answer({run.waiting[0].id: True})
    store = MemoryStore()
    worker = _worker(store, registry)
    await store.create(left_running("taken", graph, answered, owner="a-dead-worker"))

    await worker.cancel("taken", allows=EVERY_RUN, reason="The run's time ran out")
    await worker.cancel("taken", allows=EVERY_RUN, reason="The flow was withdrawn")
    async with worker.serving():
        cancelled = await store.ended("taken")

    timed_out = {"reason": "The run's time ran out"}
    assert cancelled.cause is not None
    assert (cancelled.status, cancelled.cause.type, cancelled.cause.ctx) == (
        "cancelled",
        "run_cancelled",
        timed_out,
    )
    assert (await store.stored_events("taken"))[-1]["cause"]["ctx"] == timed_out


async def test_a_cancel_whose_reason_is_not_text_json_can_write_is_refused_and_leaves_the_run_as_it_was() -> (
    None
):
    """A cancel's reason is checked as ``run.cancel`` checks it before anything is written, and refused in the name of
    ``cancel``, the method the host called."""
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    store = MemoryStore()
    async with (serving := _worker(store, registry)).serving():
        run_id = await _started(serving, graph, inputs)
        await store.ended(run_id)
    before = store.rows[run_id]

    for reason in (3, "\ud800"):
        with pytest.raises(InvalidCallError) as refused:
            await _worker(store, registry).cancel(run_id, allows=EVERY_RUN, reason=reason)  # type: ignore[arg-type]
        assert [
            (problem.type, problem.loc, problem.ctx["function"])
            for problem in refused.value.problems
        ] == [("invalid_argument", ("reason",), "cancel")]
    assert store.rows[run_id] == before


async def test_a_cancel_of_a_waiting_run_ends_it_cancelled_at_once_in_one_write_with_no_resume_call() -> (
    None
):
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    async with (serving := _worker(store, registry)).serving():
        run_id = await _started(serving, graph, inputs)
        waiting = await store.ended(run_id)
    assert waiting.status == "waiting"
    before = store.rows[run_id]
    events_while_waiting = len(await store.stored_events(run_id))

    # a worker that never served: it would raise if the cancel resumed the run
    cancelled = await _worker(store, registry).cancel(run_id, allows=EVERY_RUN)

    row = store.rows[run_id]
    assert cancelled.cause is not None
    assert (cancelled.status, cancelled.cause.type, cancelled.waiting) == (
        "cancelled",
        "run_cancelled",
        [],
    )
    assert cancelled.progress is not None and waiting.progress is not None
    assert (cancelled.progress.waiting, cancelled.progress.finished) == (
        0,
        waiting.progress.finished,
    )
    assert (row.rev, row.owner, row.lease_until, row.run) == (
        before.rev + 1,
        None,
        None,
        before.run,
    )
    assert [
        (event["type"], event["status"], event["cause"]["type"])
        for event in (await store.stored_events(run_id))[events_while_waiting:]
    ] == [("run_end", "cancelled", "run_cancelled")]
    assert await _worker(store, registry).read(run_id, allows=EVERY_RUN) == cancelled

    async with (answering := _worker(store, registry)).serving():
        # it has ended: nothing to cancel
        assert (await answering.cancel(run_id, allows=EVERY_RUN)) == cancelled
    assert await _resume_calls(store, run_id) == 1


async def test_a_cancel_of_a_run_free_for_any_worker_ends_it_cancelled_at_once_with_no_resume_call() -> (
    None
):
    """An answer a host wrote leaves the run running, held by no worker, with nothing queued. A cancel then ends it
    as it ends a waiting run: in one write, with its ``run_end``, and with no resume call, so a worker that never
    served takes it. The answered run is kept, so a new run made from it asks nothing."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    async with (serving := _worker(store, registry)).serving():
        run_id = await _started(serving, graph, inputs)
        await store.ended(run_id)
    never_served = _worker(store, registry)
    before = await store.commit(
        run_id, partial(never_served.writes.answer, answers={waiting_id: True})
    )
    events_while_free = len(await store.stored_events(run_id))

    cancelled = await never_served.cancel(run_id, allows=EVERY_RUN)

    row = store.rows[run_id]
    assert cancelled.cause is not None
    assert (cancelled.status, cancelled.cause.type, cancelled.waiting) == (
        "cancelled",
        "run_cancelled",
        [],
    )
    assert (row.rev, row.owner, row.lease_until, row.run) == (
        before.rev + 1,
        None,
        None,
        before.run,
    )
    assert [
        (event["type"], event["status"], event["cause"]["type"])
        for event in (await store.stored_events(run_id))[events_while_free:]
    ] == [("run_end", "cancelled", "run_cancelled")]

    async with serving.serving():
        assert (await _again(serving, store, run_id)).outputs == {"busy": "x", "after": True}
    assert await _resume_calls(store, run_id) == 1


@pytest.mark.parametrize("status", ["failed", "stopped", "timed_out"])
@pytest.mark.parametrize("written_by", ["the worker", "the host"])
async def test_a_cancel_of_a_run_that_ended_early_ends_it_for_good_so_no_resume_makes_its_calls_again(
    status: str, written_by: str
) -> None:
    """``run.cancel()`` cancels such a run, and so does the worker, with the reason, in one write with its
    ``run_end``. A worker that never served takes it. A new run made from it reuses the call that finished."""
    registry, store, calls = NodeRegistry(), MemoryStore(), []

    @registry.node("items", title="Items", description="For a test.")
    def items(csv: str) -> Series[str]:
        calls.append("items")
        if status == "timed_out":
            time.sleep(0.05)
        return csv.split(",")

    @registry.node("pay", title="Pay", description="For a test.")
    def pay(item: str) -> str:
        calls.append(f"pay {item}")
        raise NodeError("The bank refused it.", type="refused")

    settings = {"stopped": {"max_items": 1}, "timed_out": {"timeout": 0.01}}.get(status, {})
    never_served = _worker(store, registry)
    async with (serving := _worker(store, registry, **settings)).serving():
        run_id = await _started(serving, make_graph(items, pay), {"csv": "a,b"})
        early = await store.ended(run_id)
        assert early.status == status
        before, made = store.rows[run_id], list(calls)

        if written_by == "the worker":
            await never_served.cancel(run_id, reason="Closed", allows=EVERY_RUN)
        else:
            await store.commit(run_id, partial(never_served.writes.cancel, reason="Closed"))

        row = store.rows[run_id]
        cancelled = await serving.resume(run_id, allows=EVERY_RUN)
        assert cancelled.cause is not None
        assert (cancelled.status, cancelled.cause.type, cancelled.cause.ctx) == (
            "cancelled",
            "run_cancelled",
            {"reason": "Closed"},
        )
        assert (row.rev, row.run, store.rows[run_id]) == (before.rev + 1, before.run, row)
        last = (await store.stored_events(run_id))[-1]
        assert (last["type"], last["status"]) == ("run_end", "cancelled")
        assert calls == made
        assert never_served.writes.cancel(row) is None

        await _again(serving, store, run_id)
        assert calls.count("items") == 1


@pytest.mark.parametrize("ended_by", ["a decline", "a cancel at once", "a cancel a worker heard"])
async def test_a_cancelled_run_refuses_a_reply_and_a_resume_gives_it_as_it_is_as_for_a_declined_one(
    ended_by: str,
) -> None:
    """A cancelled run has ended for good, however the cancel ended it, and by the rule a declined one has: an answer
    and a decline are ``not_waiting``, a resume gives the run as it is, and the row and its events are left as they
    were. A new run made from it reuses the call that finished and asks again."""
    registry, graph, gate, inputs, waiting_id = asking()
    store = MemoryStore()
    worker = _worker(store, registry)
    status = "declined" if ended_by == "a decline" else "cancelled"
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        if ended_by == "a cancel a worker heard":
            await worker.cancel(run_id, allows=EVERY_RUN)
        gate.set()
        await store.ended(run_id)
        if ended_by == "a cancel at once":
            await worker.cancel(run_id, allows=EVERY_RUN)
        if ended_by == "a decline":
            await worker.decline(run_id, waiting_id, allows=EVERY_RUN)
        row, events = store.rows[run_id], await store.stored_events(run_id)
        ended = await worker.read(run_id, allows=EVERY_RUN)
        assert (ended.status, ended.waiting) == (status, [])

        refusals = []
        for act in (
            lambda: worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN),
            lambda: worker.decline(run_id, waiting_id, allows=EVERY_RUN),
        ):
            with pytest.raises(InvalidCallError) as refused:
                await act()
            (problem,) = refused.value.problems
            refusals.append((problem.type, problem.ctx["status"]))
        assert refusals == [("not_waiting", status)] * 2
        assert await worker.resume(run_id, allows=EVERY_RUN) == ended
        assert (store.rows[run_id], await store.stored_events(run_id)) == (row, events)

        again = await _again(worker, store, run_id)
        assert (again.status, [waiting.id for waiting in again.waiting]) == (
            "waiting",
            [waiting_id],
        )


async def test_the_worker_goes_by_a_runs_state_and_never_reads_the_status_column() -> None:
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()

    class DropsStatus(MemoryStore):
        """Writes every column except ``status``.

        That is what a host's store does if its ``update`` forgets the one column it only uses in queries.
        """

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            return await super().update(
                run_id, rev, {name: value for name, value in changes.items() if name != "status"}
            )

    store = DropsStatus()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        row = await store.until(run_id, lambda row: row.owner is None)
        waiting = await worker.read(run_id, allows=EVERY_RUN)
        assert (row.status, waiting.status) == ("running", "waiting")

        assert (await worker.resume(run_id, allows=EVERY_RUN)).status == "waiting"
        assert (
            await worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN)
        ).status == "running"
        await store.until(run_id, lambda row: row.owner is None)
        completed = await worker.read(run_id, allows=EVERY_RUN)
        assert completed.outputs == {"busy": "x", "after": True}
        assert (await worker.cancel(run_id, allows=EVERY_RUN)).status == "complete"


# -- the stop event a node reads ------------------------------------------------------------------


async def test_a_node_sees_the_stop_event_set_when_its_run_is_cancelled_and_a_new_run_gets_one_not_set() -> (
    None
):
    """``stream`` raises once it sees the stop event, so the run ends ``cancelled``.

    A new run made from it gets a new stop event that isn't set, and calls ``stream`` again.
    """
    graph = stopping()
    store = MemoryStore()
    worker = _worker(store, graph.registry, context=stoppable)
    async with worker.serving():
        run_id = await _started(
            worker, graph.graph, {"question": "y", "text": "x", "seconds": 60.0}
        )
        await asyncio.to_thread(graph.started.wait, 60)
        assert (await worker.cancel(run_id, allows=EVERY_RUN)).status == "running"
        assert (await store.ended(run_id)).status == "cancelled"

        again = await _again(worker, store, run_id)
        await worker.answer(again.id, {graph.waiting_id: True}, allows=EVERY_RUN)
        assert (await store.ended(again.id)).status == "complete"
    assert graph.seen == [True, False, False]


async def test_a_worker_hears_a_cancel_sent_to_another_at_its_first_lease_renewal_after_the_cancel() -> (
    None
):
    """The run's one node waits for its stop event, which the worker holding the run sets when it hears the cancel.
    The store keeps whether each renewal tried since the cancel was written landed, so nothing rests on a clock. The
    first one finds the row moved on by the cancel, and the holder reads the row again and hears it. The node makes
    no checkpoint, since it never returns, so that renewal is the only read."""
    registry, started, heard = NodeRegistry(context_type=Stoppable), ThreadEvent(), []

    class CountsRenewals(MemoryStore):
        """Keeps whether each lease renewal tried once a cancel is written landed."""

        def __init__(self) -> None:
            super().__init__()
            self.cancelled = False
            self.renewals: list[bool] = []

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            written = await super().update(run_id, rev, changes, event)
            if changes.keys() == {"owner", "lease_until"} and self.cancelled:
                self.renewals.append(written)
            if written and "state" in changes and json.loads(changes["state"])["cancel_asked"]:
                self.cancelled = True
            return written

    store = CountsRenewals()

    @registry.node("listen", title="Listen", description="Waits until it is told to stop.")
    def listen(ctx: Context[Stoppable], text: str) -> str:
        started.set()
        assert ctx.stop.wait(10)
        heard.append(list(store.renewals))
        raise NodeError("The call was stopped.", type="stopped")

    holder = _worker(store, registry, context=stoppable, lease=0.6)
    other = _worker(store, registry, context=stoppable)
    async with holder.serving():
        run_id = await _started(holder, make_graph(listen), {"text": "x"})
        await asyncio.to_thread(started.wait, 10)
        assert (await other.cancel(run_id, allows=EVERY_RUN)).status == "running"

        assert (await store.ended(run_id)).status == "cancelled"
    assert heard[0][:1] == [False]


async def test_a_cancel_sent_to_another_worker_ends_the_run_cancelled_though_it_completes_before_its_holder_hears_it() -> (
    None
):
    """The worker holding a run hears a cancel sent to another worker only at its next checkpoint or lease renewal.
    A run that completes before then still ends ``cancelled``, as the cancel's answer said. Every call's outcome is
    kept, so a new run made from it makes no call and completes."""
    registry, started, gate, calls = NodeRegistry(), ThreadEvent(), ThreadEvent(), []

    @registry.node("parts", title="Parts", description="Splits a text at its commas.")
    def parts(text: str) -> Series[str]:
        return text.split(",")

    @registry.node("work", title="Work", description="Waits on a gate, then gives its part back.")
    def work(part: str) -> str:
        calls.append(part)
        started.set()
        gate.wait(10)
        return part

    store = MemoryStore()
    graph = make_graph(parts, work, edges=[("parts.result", "work.part")])
    holder, other = _worker(store, registry), _worker(store, registry)
    async with holder.serving(), other.serving():
        await store.swept.wait()  # so no sweep takes the run before its create does
        run_id = await _started(holder, graph, {"text": "p,q,r"})
        await asyncio.to_thread(started.wait, 10)
        assert (await other.cancel(run_id, allows=EVERY_RUN)).status == "running"
        gate.set()

        cancelled = await store.ended(run_id)
        assert (cancelled.status, cancelled.outputs, sorted(calls)) == (
            "cancelled",
            None,
            ["p", "q", "r"],
        )
        assert cancelled.cause is not None and cancelled.cause.type == "run_cancelled"
        ends = [
            event["status"]
            for event in await store.stored_events(run_id)
            if event["type"] == "run_end"
        ]
        assert ends == ["cancelled"]

        completed = await _again(other, store, run_id)
    assert (completed.status, completed.outputs, len(calls)) == (
        "complete",
        {"result": ["p", "q", "r"]},
        3,
    )


async def test_the_stop_event_is_not_set_without_a_cancel() -> None:
    graph = stopping()
    store = MemoryStore()
    worker = _worker(store, graph.registry, context=stoppable)
    async with worker.serving():
        run_id = await _started(worker, graph.graph, {"question": "y", "text": "x", "seconds": 0.0})
        assert (await store.ended(run_id)).status == "waiting"
        await worker.answer(run_id, {graph.waiting_id: True}, allows=EVERY_RUN)
        assert (await store.ended(run_id)).status == "complete"
    assert graph.seen == [False, False]


async def test_the_stop_event_is_not_set_when_the_worker_hands_the_run_back() -> None:
    """A worker that shuts down waits for the call in progress and keeps its result, so the node isn't told to stop."""
    registry, started, release, seen = (
        NodeRegistry(context_type=Stoppable),
        ThreadEvent(),
        ThreadEvent(),
        [],
    )

    @registry.node("held", title="Held", description="For a test.")
    def held(ctx: Context[Stoppable], text: str) -> str:
        started.set()
        release.wait(60)
        seen.append(ctx.stop.is_set())
        return text

    @registry.node("after", title="After", description="For a test.")
    def after(text: str) -> str:
        return text

    store = MemoryStore()
    worker = _worker(store, registry, context=stoppable)
    serving = worker.serving()
    await serving.__aenter__()
    run_id = await _started(worker, make_graph(held, after), {"text": "x"})
    await asyncio.to_thread(started.wait, 60)
    leaving = asyncio.create_task(serving.__aexit__(None, None, None))
    await asyncio.sleep(0)  # the worker is handing its runs back, and waits for the call
    release.set()
    await leaving

    assert (await worker.read(run_id, allows=EVERY_RUN)).status == "running"
    assert seen == [False]


async def test_a_worker_that_shuts_down_during_a_runs_last_call_stores_it_complete() -> None:
    """Nothing is left for another worker to do, so the run doesn't wait for one."""
    registry, started, release = NodeRegistry(), ThreadEvent(), ThreadEvent()

    @registry.node("held", title="Held", description="For a test.")
    def held(text: str) -> str:
        started.set()
        release.wait(60)
        return text

    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, make_graph(held), {"text": "x"})
        await asyncio.to_thread(started.wait, 60)
        # set once the worker has begun to leave
        asyncio.get_running_loop().call_later(0.1, release.set)

    row, view = store.rows[run_id], await worker.read(run_id, allows=EVERY_RUN)
    assert (row.owner, view.status, view.outputs) == (None, "complete", {"result": "x"})
    assert (await store.stored_events(run_id))[-1]["type"] == "run_end"


async def test_a_node_sees_the_stop_event_set_when_another_worker_takes_its_run_over() -> None:
    graph = stopping()
    store = MemoryStore()
    worker = _worker(store, graph.registry, context=stoppable, lease=0.6)
    async with worker.serving():
        run_id = await _started(
            worker, graph.graph, {"question": "y", "text": "x", "seconds": 60.0}
        )
        await asyncio.to_thread(graph.started.wait, 60)
        row = store.rows[run_id]
        # write the row the way another worker does when it takes over a run whose lease ran out
        assert await store.update(
            run_id, row.rev, {"owner": "another-worker", "lease_until": time.time() + 60}
        )

        await asyncio.to_thread(graph.returned.wait, 60)  # the holder learns it at its next renewal
    assert graph.seen == [True]


async def test_a_node_sees_the_stop_event_set_when_the_store_raises_and_the_worker_gives_the_run_up() -> (
    None
):
    """A worker that gives a run up tells the call in progress to stop.

    Once the lease runs out, another worker goes on with the run, so this call shouldn't keep working on it.
    """
    graph = stopping()

    class DownForEvents(MemoryStore):
        """Raises when the ``node_start`` event of ``stream`` is written, once ``stream`` has been called."""

        async def add_event(self, run_id: str, owner: str, body: str) -> bool:
            if json.loads(body)["type"] == "node_start" and "stream" in body:
                await asyncio.to_thread(graph.started.wait, 60)
                raise ConnectionError("the store is down")
            return await super().add_event(run_id, owner, body)

    store = DownForEvents()
    worker = _worker(store, graph.registry, context=stoppable)
    async with worker.serving():
        await _started(worker, graph.graph, {"question": "y", "text": "x", "seconds": 60.0})
        await asyncio.to_thread(graph.returned.wait, 60)
    assert graph.seen == [True]


async def test_an_attempt_that_timed_out_keeps_seeing_the_stop_event_of_its_resume_call_set_after_the_next_one_starts() -> (
    None
):
    """The old call's stop event stays set, even after the next resume call starts with a new one.

    ``slow`` sets its own resume call's stop event, as a cancel would, and that stops the resume call. ``slow`` then
    keeps running on its thread past its ``attempt_timeout``, so the first resume call only ends once that attempt has
    timed out. Nothing was asked of the run, so it goes on in a next resume call, which gets a new stop event and calls
    ``slow`` again. The first call's event stays set.

    The store holds back the write that ends that call until an answer is queued, so the run goes on once more.

    Each step waits on the one before it, never on a clock.
    """
    registry, release, events = NodeRegistry(context_type=Stoppable), ThreadEvent(), []

    @registry.node("ask", title="Ask", description="For a test.", asks=True)
    def ask(question: str) -> bool:
        raise Ask("Go on?")

    @registry.node(
        "slow", title="Slow", description="For a test.", policy=Policy(attempt_timeout=0.2)
    )
    def slow(ctx: Context[Stoppable], text: str) -> str:
        events.append(ctx.stop)
        if len(events) == 1:
            ctx.stop.set()  # as a cancel sets it, before the attempt can time out
            release.wait(60)  # ignores the stop event, like a call that can't be stopped
        return text

    @registry.node("after", title="After", description="For a test.")
    def after(text: str, ok: bool) -> str:
        return text

    graph = make_graph(
        ask,
        slow,
        after,
        edges=[("slow.result", "after.text"), ("ask.result", "after.ok")],
        outputs={"after": "after.result"},
    )
    inputs = {"question": "y", "text": "x"}
    release.set()
    (waiting,) = (
        Graph.compile(graph, registry).run_sync(inputs, context=Stoppable(ThreadEvent())).waiting
    )
    release.clear()
    events.clear()

    class HoldsTheFirstEnd(MemoryStore):
        """Holds back the first write that would stop the run until ``let_end`` is set.

        ``ending`` is set as soon as that write arrives.
        """

        ending, let_end = AsyncioEvent(), AsyncioEvent()

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if changes.get("status") not in (None, "running") and not self.let_end.is_set():
                self.ending.set()
                await self.let_end.wait()
            return await super().update(run_id, rev, changes, event)

    store = HoldsTheFirstEnd()
    worker = _worker(store, registry, context=stoppable)
    try:
        async with worker.serving():
            run_id = await _started(worker, graph, inputs)
            await (
                store.ending.wait()
            )  # the attempt timed out, and the next resume call ends waiting
            assert (
                await worker.answer(run_id, {waiting.id: True}, allows=EVERY_RUN)
            ).status == "running"
            store.let_end.set()

            completed = await store.until(run_id, lambda row: row.status == "complete")
            ends = [
                event["status"]
                for event in await store.stored_events(run_id)
                if event["type"] == "run_end"
            ]
            assert (completed.status, ends) == ("complete", ["waiting", "complete"])
    finally:
        release.set()
    first, second = events
    assert first.is_set() and not second.is_set()


# -- answers --------------------------------------------------------------------------------------


async def test_two_workers_answering_one_run_at_once_start_one_resume_call() -> None:
    """One answer is taken, and only one resume call starts; the other answer is refused as ``not_waiting``.

    The worker that loses the race reads the run again. Before the winner claims it, no worker holds the run, so
    the loser acts on it at once and is refused then. After the claim, it queues its answer, and the run refuses it
    when it stops. Either way the question is answered once.
    """
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    one, other = _worker(store, registry), _worker(store, registry)
    async with one.serving(), other.serving():
        run_id = await _started(one, graph, inputs)
        await store.ended(run_id)
        outcomes = await asyncio.gather(
            one.answer(run_id, {waiting_id: True}, allows=EVERY_RUN),
            other.answer(run_id, {waiting_id: True}, allows=EVERY_RUN),
            return_exceptions=True,
        )

        ended = await store.ended(run_id)
        refused_at_once = [
            [problem.type for problem in outcome.problems]
            for outcome in outcomes
            if isinstance(outcome, InvalidCallError)
        ]
        refused_later = [
            [problem.type for problem in problems] for problems in ended.refused.values()
        ]
        assert ended.status == "complete"
        assert refused_at_once + refused_later == [["not_waiting"]]
        assert await _resume_calls(store, run_id) == 2


async def test_a_second_answer_queued_for_a_question_is_refused_as_not_waiting_when_the_run_stops() -> (
    None
):
    """The first answer is taken. When the second is applied, nothing waits on the question any more.

    The run still has calls to make at that point, so the refusal's ``ctx.status`` is ``ready``.
    """
    registry, graph, gate, inputs, waiting_id = asking()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)

        assert (
            await worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN)
        ).status == "running"
        assert (
            await worker.answer(run_id, {waiting_id: False}, allows=EVERY_RUN)
        ).status == "running"
        gate.set()
        ended = await store.ended(run_id)

        assert ended.outputs == {"busy": "x", "after": True}
        assert [(problem.type, problem.ctx["status"]) for problem in ended.refused[waiting_id]] == [
            ("not_waiting", "ready")
        ]


async def test_a_wrong_first_answer_and_a_right_second_leave_nothing_refused() -> None:
    registry, graph, gate, inputs, waiting_id = asking()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        await worker.answer(run_id, {waiting_id: "not a bool"}, allows=EVERY_RUN)
        await worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN)
        gate.set()
        ended = await store.ended(run_id)

    assert (ended.status, ended.refused, ended.outputs) == (
        "complete",
        {},
        {"busy": "x", "after": True},
    )


async def test_an_answer_to_a_complete_run_is_refused_by_conductor_as_not_waiting() -> None:
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        await store.ended(run_id)
        await worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN)
        assert (await store.ended(run_id)).status == "complete"

        with pytest.raises(InvalidCallError) as refused:
            await worker.answer(run_id, {waiting_id: False}, allows=EVERY_RUN)

    assert [(problem.type, problem.ctx["status"]) for problem in refused.value.problems] == [
        ("not_waiting", "complete")
    ]


async def test_an_answer_and_a_decline_given_through_the_worker_are_in_the_rows_run_asked() -> None:
    """The worker gives the run a reply as ``run.answer`` and ``run.decline`` do, so the row's saved run
    reads back with what the person was shown and what they replied, as a run saved in the engine does."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        await store.ended(run_id)
        await worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN)
        assert (await store.ended(run_id)).status == "complete"
        other = await _started(worker, graph, inputs)
        await store.ended(other)
        await worker.decline(other, waiting_id, reason="Not now", allows=EVERY_RUN)

    compiled = Graph.compile(graph, registry)
    answered = Run.from_json(store.rows[run_id].run, compiled).asked
    declined = Run.from_json(store.rows[other].run, compiled).asked
    assert [(a.loc, a.prompt, a.answer, a.reason) for a in answered + declined] == [
        (("confirm",), "Go on?", {"result": True}, None),
        (("confirm",), "Go on?", None, "Not now"),
    ]


# -- declines -------------------------------------------------------------------------------------


class _UpdatesKept(MemoryStore):
    """A ``MemoryStore`` that keeps the changes of every ``update`` it took, in order."""

    def __init__(self) -> None:
        super().__init__()
        self.updates: list[RunChanges] = []

    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        written = await super().update(run_id, rev, changes, event)
        if written:
            self.updates.append(changes)
        return written


async def test_a_decline_of_a_waiting_run_ends_it_declined_for_good_with_one_run_end_and_no_claim() -> (
    None
):
    """The run is given the decline once and written as it ends: never ``running``, no lease, no resume call.

    Its events get one ``run_end`` that says what the row says, so a host that follows them learns the run ended.
    The run has ended for good: a resume gives it as it is, and an answer or a decline is ``not_waiting``.
    """
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = _UpdatesKept()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        await store.ended(run_id)
        events, updates = len(await store.stored_events(run_id)), len(store.updates)

        written = await worker.decline(run_id, waiting_id, reason="Over budget", allows=EVERY_RUN)

        row = store.rows[run_id]
        assert written == await store.view(run_id)
        assert (written.status, written.cause.type, written.cause.ctx, written.waiting) == (
            "declined",
            "answer_declined",
            {"reason": "Over budget"},
            [],
        )
        assert (row.status, row.owner, row.lease_until) == ("declined", None, None)
        assert [changes.get("status") for changes in store.updates[updates:]] == ["declined"]
        assert [
            (event["type"], event["status"], event["cause"]["type"])
            for event in (await store.stored_events(run_id))[events:]
        ] == [("run_end", "declined", "answer_declined")]
        assert await _resume_calls(store, run_id) == 1

        refused = []
        for later in (
            worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN),
            worker.decline(run_id, waiting_id, allows=EVERY_RUN),
        ):
            with pytest.raises(InvalidCallError) as refusal:
                await later
            refused.extend(
                (problem.type, problem.ctx["status"]) for problem in refusal.value.problems
            )
        assert refused == [
            ("not_waiting", "declined"),
            ("not_waiting", "declined"),
        ]
        assert await worker.resume(run_id, allows=EVERY_RUN) == written
        assert store.rows[run_id] == row


async def test_a_worker_that_never_served_declines_a_waiting_run() -> None:
    """A declined run is never resumed, so declining it needs no worker that hands runs back."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    served = _worker(store, registry)
    async with served.serving():
        run_id = await _started(served, graph, inputs)
        await store.ended(run_id)

    written = await _worker(store, registry).decline(run_id, waiting_id, allows=EVERY_RUN)

    assert (written.status, written.cause.type) == ("declined", "answer_declined")


def _event_types(events: list[dict[str, Any]]) -> list[str]:
    return [
        ":".join(
            [event["type"], event.get("status") or "", (event.get("cause") or {}).get("type", "")]
        )
        for event in events
    ]


def _two_questions() -> tuple[NodeRegistry, GraphRecord, dict[str, Any], dict[str, str]]:
    """A graph that asks ``a_first`` at once and ``c_second`` only once ``b_busy`` has its result.

    Nodes no edge puts in order are called in the order of their ids. Returns the registry, the graph, its inputs,
    and the waiting id of each question, by node id.
    """
    registry = NodeRegistry()

    @registry.node("b_busy", title="Busy", description="Gives its text back.")
    def busy(text: str) -> str:
        return text

    @registry.node("a_first", title="First", description="Asks.", asks=True)
    def first(question: str) -> bool:
        raise Ask("first?")

    @registry.node(
        "c_second", title="Second", description="Asks once busy has its result.", asks=True
    )
    def second(text: str) -> bool:
        raise Ask("second?")

    @registry.node("z_after", title="After", description="Joins the answers.")
    def after(a: bool, b: bool) -> str:
        return f"{a}/{b}"

    graph = make_graph(
        busy,
        first,
        second,
        after,
        edges=[
            ("b_busy.result", "c_second.text"),
            ("a_first.result", "z_after.a"),
            ("c_second.result", "z_after.b"),
        ],
        outputs={"after": "z_after.result"},
    )
    inputs = {"text": "x", "question": "y"}
    ids = {
        str(waiting.loc[0]): waiting.id
        for waiting in Graph.compile(graph, registry).run_sync(inputs).waiting
    }
    return registry, graph, inputs, ids


async def test_a_decline_ends_every_question_so_a_decline_of_another_is_not_waiting() -> None:
    """A run that waits on two questions is declined on one. The run has ended, so the other waits no more, and a
    decline of it is refused with nothing written."""
    registry, graph, inputs, ids = _two_questions()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        await store.ended(run_id)
        written = await worker.decline(run_id, ids["a_first"], allows=EVERY_RUN)
        row = store.rows[run_id]

        with pytest.raises(InvalidCallError) as refused:
            await worker.decline(run_id, ids["c_second"], reason="No", allows=EVERY_RUN)

    assert (written.status, written.waiting) == ("declined", [])
    assert [(problem.type, problem.ctx["status"]) for problem in refused.value.problems] == [
        ("not_waiting", "declined")
    ]
    assert store.rows[run_id] == row and await _resume_calls(store, run_id) == 1


async def test_one_call_that_answers_one_waiting_call_twice_is_refused_on_a_stopped_run() -> None:
    """``run.answer`` refuses a mapping that answers one call by its id and by its node id, and nothing is
    answered; the worker gives a stopped run's answers to ``run.answer`` as they came."""
    registry, graph, inputs, ids = _two_questions()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        await store.ended(run_id)
        before = store.rows[run_id]

        with pytest.raises(InvalidCallError) as refused:
            await worker.answer(run_id, {ids["a_first"]: True, "a_first": False}, allows=EVERY_RUN)

    assert [problem.type for problem in refused.value.problems] == ["answer_given_twice"]
    assert store.rows[run_id] == before


async def test_a_decline_queued_during_a_resume_call_that_raised_ends_the_run_then_so_no_later_reply_calls_a_node() -> (
    None
):
    """A person declines ``a_first`` while the run runs, and the resume call then raises outside any node. The run
    as the row has it takes the queue as the call fails, so it ends ``declined`` at once, as it would on a running
    run. A later answer to ``c_second`` is ``not_waiting`` and a resume gives the run as it is: no node is called
    after the person said stop."""
    registry, graph, inputs, ids = _two_questions()
    checkpoint = Graph.compile(graph, registry).run_sync(inputs)
    assert sorted(waiting.loc[0] for waiting in checkpoint.waiting) == ["a_first", "c_second"]
    store, calls = MemoryStore(), []

    def raises(run_id: str, metadata: object, stop: ThreadEvent) -> None:
        calls.append(metadata)
        raise ConnectionError("the secrets service is down")

    worker = _worker(store, registry, context=raises)
    await store.create(left_running("left", graph, checkpoint, owner="a-dead-worker"))
    queued = await worker.decline("left", ids["a_first"], reason="No", allows=EVERY_RUN)
    assert queued.status == "running"
    async with worker.serving():
        ended = await store.ended("left")
    row = store.rows["left"]

    with pytest.raises(InvalidCallError) as refused:
        await worker.answer("left", {ids["c_second"]: True}, allows=EVERY_RUN)
    resumed = await worker.resume("left", allows=EVERY_RUN)

    assert (ended.status, ended.cause.type, ended.cause.ctx, ended.waiting) == (
        "declined",
        "answer_declined",
        {"reason": "No"},
        [],
    )
    assert store.state("left")["queued"] == []
    assert _event_types(await store.stored_events("left"))[-1] == "run_end:declined:answer_declined"
    assert [(problem.type, problem.ctx["status"]) for problem in refused.value.problems] == [
        ("not_waiting", "declined")
    ]
    assert resumed == ended
    assert store.rows["left"] == row and len(calls) == 1


class _FailsAnUpdateWithAnEvent(MemoryStore):
    """A ``MemoryStore`` whose ``update`` raises when it is given an event once ``failing`` is set, as a database that
    goes away would."""

    failing = False

    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        if self.failing and event is not None:
            raise ConnectionError("the database went away")
        return await super().update(run_id, rev, changes, event)


async def test_a_decline_whose_write_the_store_fails_writes_neither_the_row_nor_its_run_end() -> (
    None
):
    """The failed row and its ``run_end`` are one write, so an outage leaves the run waiting, as it was, with no
    ``run_end`` to repair. The decline raises the outage."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = _FailsAnUpdateWithAnEvent()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        await store.ended(run_id)
    before, events = store.rows[run_id], await store.stored_events(run_id)
    store.failing = True

    with pytest.raises(StoreFailedError):
        await worker.decline(run_id, waiting_id, allows=EVERY_RUN)

    assert (store.rows[run_id], await store.stored_events(run_id)) == (before, events)


class _FollowedAsItEnds(MemoryStore):
    """A ``MemoryStore`` that awaits ``hook`` once, right after an ``update`` with an event lands. ``read`` is set
    each time ``events`` is called."""

    def __init__(self) -> None:
        super().__init__()
        self.hook: Callable[[], Awaitable[None]] | None = None
        self.read = AsyncioEvent()

    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        written = await super().update(run_id, rev, changes, event)
        if written and event is not None and self.hook is not None:
            hook, self.hook = self.hook, None
            await hook()
        return written

    async def events(self, run_id: str, after: int) -> list[tuple[int, str]]:
        self.read.set()
        return await super().events(run_id, after)


async def test_a_follower_that_connects_the_moment_a_decline_is_written_gets_its_run_end() -> None:
    """The row and its ``run_end`` are written together, so a follower that reads the row stopped has the event."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = _FollowedAsItEnds()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        await store.ended(run_id)
        last = len(await store.stored_events(run_id)) - 1
        got: list[str] = []

        async def follow() -> None:
            async for _, body in await worker.events(run_id, last, allows=EVERY_RUN):
                got.append(json.loads(body)["type"])

        following: list[Task[None]] = []

        async def connect() -> None:
            store.read.clear()
            following.append(asyncio.create_task(follow()))
            await store.read.wait()  # the follower has read the row and asked for its events

        store.hook = connect
        await worker.decline(run_id, waiting_id, allows=EVERY_RUN)
        await asyncio.wait_for(following[0], 5)

    assert got == ["run_end"]


class _EventsByMethod(MemoryStore):
    """A ``MemoryStore`` that keeps, for each event, whether it came through ``update`` or ``add_event``."""

    def __init__(self) -> None:
        super().__init__()
        self.came: list[tuple[str, str]] = []

    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        written = await super().update(run_id, rev, changes, event)
        if written and event is not None:
            self.came.append(("update", json.loads(event)["type"]))
        return written

    async def add_event(self, run_id: str, owner: str, body: str) -> bool:
        added = await super().add_event(run_id, owner, body)
        if added:
            self.came.append(("add_event", json.loads(body)["type"]))
        return added


async def test_a_held_runs_run_end_is_written_in_the_update_that_writes_how_it_stopped() -> None:
    """A run that ends while a worker holds it gets its ``run_end`` the one way any run does: with its row."""
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    store = _EventsByMethod()
    worker = _worker(store, registry)
    async with worker.serving():
        await store.ended(await _started(worker, graph, inputs))

    assert [came for came in store.came if came[1] == "run_end"] == [("update", "run_end")]


async def test_a_decline_sent_while_a_resume_call_runs_is_queued_and_ends_the_run_when_it_stops() -> (
    None
):
    registry, graph, gate, inputs, waiting_id = asking()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)

        assert (await worker.decline(run_id, waiting_id, allows=EVERY_RUN)).status == "running"
        gate.set()
        ended = await store.ended(run_id)

    assert (ended.status, ended.cause.type, ended.outputs, ended.refused) == (
        "declined",
        "answer_declined",
        None,
        {},
    )
    assert await _resume_calls(store, run_id) == 1


@pytest.mark.parametrize("sent_to", ["the holder", "another worker"])
async def test_a_decline_queued_while_a_run_runs_stops_its_resume_call_and_ends_it_declined(
    sent_to: str,
) -> None:
    """``ask`` asks, and ``stream`` waits for its stop event. A decline of the question that waits stops the call, as
    a cancel does: the worker that holds the run hears it at once, and another worker's decline at the holder's next
    lease renewal. No node is called after it, and the run takes the decline as the call ends."""
    graph = stopping()
    store = MemoryStore()
    # a long lease, so a decline to the holder is heard at once or not at all
    lease = 60.0 if sent_to == "the holder" else 0.6
    holder = _worker(store, graph.registry, context=stoppable, lease=lease, checkpoint_every=0)
    other = _worker(store, graph.registry, context=stoppable)
    sender = holder if sent_to == "the holder" else other
    async with holder.serving():
        run_id = await _started(
            holder, graph.graph, {"question": "y", "text": "x", "seconds": 60.0}
        )
        await asyncio.to_thread(graph.started.wait, 60)
        await store.until(
            run_id, lambda row: RunOutcome.model_validate_json(row.outcome).waiting != []
        )
        assert (
            await sender.decline(run_id, graph.waiting_id, allows=EVERY_RUN)
        ).status == "running"
        if sent_to == "the holder":
            assert await asyncio.to_thread(graph.returned.wait, 5)
        ended = await store.ended(run_id)

    assert ended.cause is not None
    assert (ended.status, ended.cause.type, graph.seen) == ("declined", "answer_declined", [True])
    ends = _event_types(await store.stored_events(run_id))
    assert [end for end in ends if end.startswith("run_end")] == [
        "run_end:declined:answer_declined"
    ]


async def test_a_decline_queued_before_its_question_is_asked_stops_the_call_at_the_checkpoint_that_lists_it() -> (
    None
):
    """``b_busy`` waits on a gate, then ``c_ask`` asks beside a chain of steps. A decline of ``c_ask``'s question is
    queued while ``b_busy`` waits, so no checkpoint lists the question yet. ``d1``, on a thread of its own, waits
    until the store has written the first checkpoint that lists it. The holder hears the decline in that very write,
    so once ``d1`` returns, no other step is called."""
    registry, gate, listed, calls = NodeRegistry(), ThreadEvent(), ThreadEvent(), []

    @registry.node("b_busy", title="Busy", description="For a test.")
    def busy(text: str) -> str:
        gate.wait(5)
        return text

    @registry.node("c_ask", title="Ask", description="For a test.", asks=True)
    def ask(text: str) -> bool:
        raise Ask("Go on?")

    @registry.node("d1", title="d1", description="For a test.", policy=Policy(attempt_timeout=10.0))
    def first_step(text: str) -> str:
        assert listed.wait(5)
        calls.append("d1")
        return text

    def step(name: str) -> Any:
        @registry.node(name, title=name, description="For a test.")
        def one_step(text: str) -> str:
            calls.append(name)
            return text

        return one_step

    steps = [step(f"d{number}") for number in range(2, 4)]
    graph = make_graph(
        busy,
        ask,
        first_step,
        *steps,
        edges=[
            ("b_busy.result", "c_ask.text"),
            ("b_busy.result", "d1.text"),
            ("d1.result", "d2.text"),
            ("d2.result", "d3.text"),
        ],
        outputs={"ok": "c_ask.result", "last": "d3.result"},
    )
    gate.set()
    listed.set()
    (waiting,) = Graph.compile(graph, registry).run_sync({"text": "x"}).waiting
    gate.clear()
    listed.clear()
    calls.clear()

    class SaysWhenListed(MemoryStore):
        """Lets ``d1`` go on once a write that lists the question has landed, after the writer has taken it in."""

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            landed = await super().update(run_id, rev, changes, event)
            if landed and "outcome" in changes and waiting.id in changes["outcome"]:
                # at the loop's next turn, so the holder has already heard the row it wrote
                asyncio.get_running_loop().call_soon(listed.set)
            return landed

    store = SaysWhenListed()
    worker = _worker(store, registry, lease=30.0, checkpoint_every=0)
    async with worker.serving():
        run_id = await _started(worker, graph, {"text": "x"})
        assert (await worker.decline(run_id, waiting.id, allows=EVERY_RUN)).status == "running"
        gate.set()
        ended = await store.ended(run_id)

    assert (ended.status, calls) == ("declined", ["d1"])


async def test_a_decline_that_stopped_a_resume_call_and_is_refused_lets_the_run_go_on() -> None:
    """A worker died after its run asked a question. The id the row's outcome lists, and a decline queued meanwhile
    names, is out of date: the node's code changed since, as after a deploy. The worker that takes the run over stops
    the call for the decline, the run refuses it as ``answer_stale``, and the run goes on in a new resume call. The
    stopped call stores no ``run_end``, as a hand-back stores none: nobody cancelled the run."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    checkpoint = Graph.compile(graph, registry).run_sync(inputs)
    (waiting,) = checkpoint.waiting
    stale = waiting.model_copy(update={"id": waiting_id.partition("~")[0] + "~00000000"})
    store = MemoryStore()
    worker = _worker(store, registry)
    outcome = RunOutcome(waiting=[stale], outputs=None)
    row = dataclasses.replace(
        left_running("run", graph, checkpoint, owner="a-dead-worker"),
        outcome=outcome.model_dump_json(),
    )
    await store.create(applied(row, partial(worker.writes.decline, waiting_id=stale.id)))

    async with worker.serving():
        ended = await store.ended("run")

    assert (ended.status, [each.id for each in ended.waiting]) == ("waiting", [waiting_id])
    assert [problem.type for problem in ended.refused[stale.id]] == ["answer_stale"]
    ends = _event_types(await store.stored_events("run"))
    assert [end for end in ends if end.startswith("run_")] == [
        "run_start::",
        "run_start::",
        "run_end:waiting:",
    ]


async def test_a_decline_queued_after_an_answer_to_the_same_question_stops_no_call() -> None:
    """Of two replies to one question the first is taken, so a decline after an answer will be refused. It doesn't
    stop the resume call: ``stream`` runs out its wait, sees no stop event, and the answered run completes."""
    graph = stopping()
    store = MemoryStore()
    worker = _worker(store, graph.registry, context=stoppable, lease=0.3, checkpoint_every=0)
    async with worker.serving():
        run_id = await _started(worker, graph.graph, {"question": "y", "text": "x", "seconds": 1.0})
        await asyncio.to_thread(graph.started.wait, 60)
        await store.until(
            run_id, lambda row: RunOutcome.model_validate_json(row.outcome).waiting != []
        )
        await worker.answer(run_id, {graph.waiting_id: True}, allows=EVERY_RUN)
        await worker.decline(run_id, graph.waiting_id, allows=EVERY_RUN)
        ended = await store.ended(run_id)

    assert (ended.status, graph.seen) == ("complete", [False, False])
    assert [problem.type for problem in ended.refused[graph.waiting_id]] == ["not_waiting"]


async def test_a_cancel_of_a_run_handed_back_with_an_answer_queued_ends_it_cancelled_with_the_answer_kept() -> (
    None
):
    """A worker handed the run back with an answer queued, so the run is free but holds a queue, and the cancel only
    asks it to stop. The worker that takes it gives it the answer, and the pending cancel wins: the run ends
    ``cancelled`` with no node called, and a new run made from it asks nothing."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    checkpoint = Graph.compile(graph, registry).run_sync(inputs)
    store = MemoryStore()
    worker = _worker(store, registry)
    row = left_running("run", graph, checkpoint, owner=None)
    await store.create(handed_back(row, partial(worker.writes.answer, answers={waiting_id: True})))
    assert (await store.commit("run", worker.writes.cancel)).status == "running"

    async with worker.serving():
        cancelled = await store.ended("run")
        assert (cancelled.status, cancelled.waiting, cancelled.refused) == ("cancelled", [], {})
        assert await _resume_calls(store, "run") == 1
        completed = await _again(worker, store, "run")
    assert completed.outputs == {"busy": "x", "after": True}


async def test_a_decline_to_a_running_run_needs_no_graph_while_an_answer_is_read_by_the_rows_graph() -> (
    None
):
    """An answer is read by the node its waiting id names, so a row whose graph no longer compiles on its nodes refuses
    it. A decline reads only its reason, so it is queued whatever the graph."""
    registry, gate, started = NodeRegistry(), ThreadEvent(), ThreadEvent()

    @registry.node("approve", title="Approve", description="For a test.", asks=True)
    def approve(amount: int) -> bool:
        raise Ask("Approve?")

    @registry.node("busy", title="Busy", description="For a test.")
    def busy(text: str) -> str:
        started.set()
        gate.wait(5)
        return text

    graph = make_graph(
        approve, busy, edges=[], outputs={"ok": "approve.result", "text": "busy.result"}
    )
    nodes = {"now": registry}
    store = MemoryStore()
    worker: Worker[Any, Any] = Worker(store, nodes_for=lambda metadata: nodes["now"])
    async with worker.serving():
        run_id = await _started(worker, graph, {"amount": 5, "text": "x"})
        await asyncio.to_thread(started.wait, 5)
        nodes["now"] = NodeRegistry()

        with pytest.raises(InvalidCallError) as refused:
            await worker.answer(run_id, {"approve": True}, allows=EVERY_RUN)
        declined = await worker.decline(run_id, "approve", allows=EVERY_RUN)
        nodes["now"] = registry
        gate.set()
        ended = await store.ended(run_id)

    assert {problem.type for problem in refused.value.problems} == {"unknown_node"}
    assert (declined.status, ended.status) == ("running", "declined")


@pytest.mark.parametrize("cancel", [False, True], ids=["alone", "with-a-cancel"])
async def test_a_decline_sent_while_another_call_runs_ends_the_runs_events_declined(
    cancel: bool,
) -> None:
    """The last ``run_end`` stored says what the row says: ``declined`` with ``answer_declined``.

    ``approve`` asks, then ``busy`` waits on the gate, so the decline is queued while the question waits. The resume
    call's own ``run_end`` says ``waiting``, or ``cancelled`` with a cancel asked too, and a host that follows the
    events would never learn that the run was declined if it were the last.
    """
    registry, gate = NodeRegistry(), ThreadEvent()

    @registry.node("approve", title="Approve", description="For a test.", asks=True)
    def approve(amount: int) -> bool:
        raise Ask("Approve?")

    @registry.node("busy", title="Busy", description="For a test.")
    def busy(text: str) -> str:
        gate.wait(5)
        return text

    graph = make_graph(
        approve, busy, edges=[], outputs={"ok": "approve.result", "text": "busy.result"}
    )
    inputs = {"amount": 5, "text": "x"}
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        while not (
            asked := [
                event["waiting"]["id"]
                for event in await store.stored_events(run_id)
                if event["type"] == "node_waiting"
            ]
        ):
            await asyncio.sleep(0.01)
        await worker.decline(run_id, asked[0], allows=EVERY_RUN)
        if cancel:
            await worker.cancel(run_id, allows=EVERY_RUN)
        gate.set()
        ended = await store.ended(run_id)

    last = (await store.stored_events(run_id))[-1]
    assert (ended.status, ended.cause.type) == ("declined", "answer_declined")
    assert (last["type"], last["status"], last["cause"]["type"]) == (
        "run_end",
        "declined",
        "answer_declined",
    )


async def test_an_answer_or_a_reason_json_cant_write_is_refused_alike_whether_or_not_the_run_runs() -> (
    None
):
    """An answer or a reason JSON can't write is refused with the problem the run gives it, whether the run is running
    (and the answer would be queued) or not. Either way the row is as it was.
    """
    registry, graph, gate, inputs, waiting_id = asking()
    store = MemoryStore()
    worker = _worker(store, registry)

    async def refusals(run_id: str) -> list[list[Problem]]:
        refused = []
        before = store.rows[run_id]
        for sent in (
            worker.answer(run_id, {waiting_id: "\ud800"}, allows=EVERY_RUN),
            worker.decline(run_id, waiting_id, reason="\ud800", allows=EVERY_RUN),
        ):
            with pytest.raises(InvalidCallError) as refusal:
                await sent
            refused.append(refusal.value.problems)
        assert store.rows[run_id] == before
        return refused

    async with worker.serving():
        running = await _started(worker, graph, inputs)
        while_running = await refusals(running)
        gate.set()
        await store.ended(running)
        stopped = await refusals(running)

    assert while_running == stopped
    assert [[problem.type for problem in each] for each in stopped] == [
        ["invalid_answer"],
        ["invalid_argument"],
    ]
    (reason,) = stopped[1]
    assert (reason.loc, reason.ctx["function"], reason.ctx["waiting_id"]) == (
        ("reason",),
        "decline",
        waiting_id,
    )


async def test_an_answer_pydantic_cant_write_itself_is_queued_as_its_json_and_taken_when_the_run_stops() -> (
    None
):
    registry, gate = NodeRegistry(), ThreadEvent()

    @registry.node("busy", title="Busy", description="For a test.")
    def busy(text: str) -> str:
        gate.wait(5)
        return text

    @registry.node("parts", title="Parts", description="For a test.", asks=True)
    def parts(question: str) -> Table[Part]:
        raise Ask("Which parts?")

    graph = make_graph(
        busy, parts, edges=[], outputs={"busy": "busy.result", "parts": "parts.result"}
    )
    inputs = {"text": "x", "question": "y"}
    gate.set()
    (waiting,) = Graph.compile(graph, registry).run_sync(inputs).waiting
    gate.clear()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        answer = pl.DataFrame({"text": ["bolt", "nut"]})
        await worker.answer(run_id, {waiting.id: answer}, allows=EVERY_RUN)
        gate.set()
        ended = await store.ended(run_id)

    assert (ended.status, ended.outputs) == (
        "complete",
        {
            "busy": "x",
            "parts": {"columns": [{"name": "text", "type": "str", "values": ["bolt", "nut"]}]},
        },
    )


def _registry_of_a_release(asks: str) -> NodeRegistry[None]:
    """Returns the nodes ``lines`` and ``approve`` as one release of a host has them.

    ``asks`` is the question ``approve`` asks, so another question is another release of its code. With ``""`` it asks
    nothing.
    """
    registry = NodeRegistry()

    @registry.node("lines", title="Lines", description="For a test.")
    def lines(text: str) -> Series[str]:
        return text.splitlines()

    if asks == "Approve":

        @registry.node("approve", title="Approve", description="For a test.", asks=True)
        def approve(line: str) -> bool:
            raise Ask(f"Approve {line}?")

    elif asks:

        @registry.node("approve", title="Approve", description="For a test.", asks=True)
        def approve(line: str) -> bool:  # type: ignore[no-redef]
            raise Ask(f"Is {line} all right?")

    else:

        @registry.node("approve", title="Approve", description="For a test.")
        def approve(line: str) -> bool:  # type: ignore[no-redef]
            return True

    return registry


async def _waits_over_a_deploy(
    asks: str,
) -> tuple[MemoryStore, Worker[Any, Any], str, list[str]]:
    """Returns a run that asked about two lines in one release, on a worker of the next, where ``approve`` asks
    ``asks``: the store, the worker, the run's id and the two waiting ids its row lists."""
    before, store = _registry_of_a_release("Approve"), MemoryStore()
    async with (worker := _worker(store, before)).serving():
        run_id = await _started(
            worker, make_graph(before["lines"], before["approve"]), {"text": "a\nb"}
        )
        listed = [waiting.id for waiting in (await store.ended(run_id)).waiting]
    return store, _worker(store, _registry_of_a_release(asks)), run_id, listed


@pytest.mark.parametrize("asks", ["Is it all right", ""], ids=["asks otherwise", "asks nothing"])
async def test_a_run_that_waits_over_a_deploy_takes_an_answer_by_the_ids_its_row_lists(
    asks: str,
) -> None:
    """The deploy changed the code of the node that asked, so the run waits under new ids, and its row keeps the old
    ones, also after a resume. A host has only the row to read, and what it shows is the question that still waits."""
    store, worker, run_id, listed = await _waits_over_a_deploy(asks)
    async with worker.serving():
        await worker.resume(run_id, allows=EVERY_RUN)
        view = await worker.read(run_id, allows=EVERY_RUN)
        assert [waiting.id for waiting in view.waiting] == listed
        now = [waiting.id for waiting in (await worker.load(run_id, allows=EVERY_RUN)).waiting]
        assert not {*now} & {*listed}

        await worker.answer(run_id, {listed[0]: False}, allows=EVERY_RUN)
        partly = await store.ended(run_id)
        assert (partly.status, [waiting.id for waiting in partly.waiting]) == ("waiting", now[1:])
        await worker.answer(run_id, {partly.waiting[0].id: True}, allows=EVERY_RUN)
        assert (await store.ended(run_id)).outputs == {"result": [False, True]}


async def test_a_run_that_waits_over_a_deploy_takes_a_decline_by_the_id_its_row_lists() -> None:
    store, worker, run_id, listed = await _waits_over_a_deploy("Is it all right")

    declined = await worker.decline(run_id, listed[1], reason="No", allows=EVERY_RUN)

    assert declined.cause is not None
    assert (declined.status, declined.cause.loc, declined.cause.ctx) == (
        "declined",
        ("approve", 1),
        {"reason": "No"},
    )


async def test_a_refused_answer_over_a_deploy_names_the_id_it_was_sent_under_and_writes_nothing() -> (
    None
):
    """The client finds the question by the id it read. An id the row doesn't list is out of date as before, and so is
    a listed one sent beside the question's id now."""
    store, worker, run_id, listed = await _waits_over_a_deploy("Is it all right")
    now = [waiting.id for waiting in (await worker.load(run_id, allows=EVERY_RUN)).waiting]
    row = store.rows[run_id]

    for answers, refusals in (
        ({listed[0]: "yes"}, [("invalid_answer", listed[0])]),
        ({listed[0]: True, "approve@0": True}, [("answer_given_twice", "approve@0")]),
        ({"approve@0": True, listed[0]: True}, [("answer_given_twice", listed[0])]),
        ({"approve@1~00000000": True, listed[0]: True}, [("answer_stale", "approve@1~00000000")]),
        ({listed[0]: True, now[0]: True}, [("answer_stale", listed[0])]),
    ):
        with pytest.raises(InvalidCallError) as refused:
            await worker.answer(run_id, answers, allows=EVERY_RUN)
        assert [
            (problem.type, problem.ctx["waiting_id"]) for problem in refused.value.problems
        ] == refusals
        assert f"'{now[0]}' names" not in str(refused.value)
    assert store.rows[run_id] == row


async def test_a_decline_to_a_complete_run_is_not_waiting_and_to_a_stale_id_answer_stale() -> None:
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        waits = await _started(worker, graph, inputs)
        await store.ended(waits)
        with pytest.raises(InvalidCallError) as stale:
            await worker.decline(waits, waiting_id.split("~")[0] + "~00000000", allows=EVERY_RUN)
        assert (await store.view(waits)).status == "waiting"

        await worker.answer(waits, {waiting_id: True}, allows=EVERY_RUN)
        assert (await store.ended(waits)).status == "complete"
        with pytest.raises(InvalidCallError) as ended:
            await worker.decline(waits, waiting_id, allows=EVERY_RUN)

    assert [problem.type for problem in stale.value.problems] == ["answer_stale"]
    assert [(problem.type, problem.ctx["status"]) for problem in ended.value.problems] == [
        ("not_waiting", "complete")
    ]


async def test_a_run_taken_over_with_a_decline_it_cant_take_yet_is_resumed_and_given_the_decline_when_it_stops() -> (
    None
):
    """A worker died while the run ran, before it asked the question that a decline queued meanwhile names.

    The worker that takes the run over resumes it, since the run refuses the decline as it is. The run asks the
    question, stops, and takes the decline then. A decline for an id that never waits is refused once the run
    stops, and the run ends as its resume call left it.
    """
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    worker = _worker(store, registry)
    never_asked = waiting_id.replace("confirm", "after", 1)
    for run_id, declined in (("asked", waiting_id), ("never", never_asked)):
        ready = Run(Graph.compile(graph, registry), inputs)
        await store.create(left_running(run_id, graph, ready, owner="a-dead-worker"))
        assert (await worker.decline(run_id, declined, allows=EVERY_RUN)).status == "running"

    async with worker.serving():
        asked, never = await store.ended("asked"), await store.ended("never")

    assert (asked.status, asked.cause.type, asked.refused) == ("declined", "answer_declined", {})
    assert (never.status, [waiting.id for waiting in never.waiting]) == ("waiting", [waiting_id])
    assert [problem.type for problem in never.refused[never_asked]] == ["not_waiting"]


@pytest.mark.parametrize("owner", ["a-dead-worker", None])
async def test_a_running_run_taken_over_with_a_queued_decline_ends_declined_when_its_resume_call_stops(
    owner: str | None,
) -> None:
    """A worker died, or handed the run back, after the run asked its question and a decline of it was queued. The
    worker that takes the run over resumes it, and gives it the queue when that call stops, as the worker that died
    would have: the run ends ``declined``, and its last ``run_end`` says so."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    checkpoint = Graph.compile(graph, registry).run_sync(inputs)
    store = MemoryStore()
    worker = _worker(store, registry)
    declined = partial(worker.writes.decline, waiting_id=waiting_id)
    row = left_running("run", graph, checkpoint, owner="a-dead-worker")
    await store.create(applied(row, declined) if owner else handed_back(row, declined))

    async with worker.serving():
        ended = await store.ended("run")

    assert (ended.status, ended.cause and ended.cause.type) == ("declined", "answer_declined")
    assert _event_types(await store.stored_events("run"))[-1] == "run_end:declined:answer_declined"
    assert (store.rows["run"].owner, store.rows["run"].lease_until) == (None, None)


async def test_an_answer_queued_during_a_resume_call_starts_the_next_however_long_the_first_takes_to_write_its_end() -> (
    None
):
    registry, graph, gate, inputs, waiting_id = asking()

    class SlowEnd(MemoryStore):
        """Delays the write that ends a resume call by 0.3 seconds, the time of three lease renewals.

        That is the write that takes the queued answers.
        """

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if {"run", "state"} <= changes.keys():
                await asyncio.sleep(0.3)
            return await super().update(run_id, rev, changes, event)

    store = SlowEnd()
    worker = _worker(store, registry, lease=0.3)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        assert (
            await worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN)
        ).status == "running"
        gate.set()
        ended = await store.ended(run_id)

    assert (ended.status, ended.refused, ended.outputs) == (
        "complete",
        {},
        {"busy": "x", "after": True},
    )
    assert await _resume_calls(store, run_id) == 2


async def test_the_end_of_a_resume_call_costs_one_read_one_event_and_one_write_also_with_an_answer_queued() -> (
    None
):
    registry, graph, gate, inputs, waiting_id = asking()

    class Counts(MemoryStore):
        """Counts the reads, and the attempts to write, whether they succeed or not."""

        def __init__(self) -> None:
            super().__init__()
            self.reads = self.writes = 0

        async def get(self, run_id: str) -> StoredRun | None:
            self.reads += 1
            return await super().get(run_id)

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            self.writes += 1
            return await super().update(run_id, rev, changes, event)

    store = Counts()
    worker = _worker(store, registry)
    async with worker.serving():
        await store.swept.wait()  # so no sweep takes the run before its create does
        run_id = await _started(worker, graph, inputs)
        assert (
            await worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN)
        ).status == "running"
        store.reads = store.writes = 0
        gate.set()

        assert (await store.ended(run_id)).status == "complete"
        assert (store.reads, store.writes) == (
            2,
            2,
        )  # one of each for the end of each of the two resume calls
        assert [event["type"] for event in await store.stored_events(run_id)].count("run_end") == 2


async def test_an_answer_queued_just_before_a_resume_call_writes_its_end_starts_the_next_resume_call() -> (
    None
):
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()

    class AnswerAtTheEnd(MemoryStore):
        """Has another worker answer the run just before the write that ends the running resume call.

        Since that resume call is still running, the answer is queued for it.
        """

        answered = False

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if not self.answered and changes.get("status") == "waiting":
                self.answered = True
                assert (
                    await other.answer(run_id, {waiting_id: True}, allows=EVERY_RUN)
                ).status == "running"
            return await super().update(run_id, rev, changes, event)

    store = AnswerAtTheEnd()
    worker, other = _worker(store, registry), _worker(store, registry)
    async with worker.serving(), other.serving():
        run_id = await _started(worker, graph, inputs)
        ended = await store.ended(run_id)

        assert store.answered and (ended.status, ended.refused, ended.outputs) == (
            "complete",
            {},
            {"busy": "x", "after": True},
        )
        assert [
            event["status"]
            for event in await store.stored_events(run_id)
            if event["type"] == "run_end"
        ] == ["waiting", "complete"]


async def test_a_run_that_takes_longer_than_the_lease_to_write_stays_with_its_worker_and_is_written_once(
    monkeypatch: MonkeyPatch,
) -> None:
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    slow_writes = []
    to_json = Run.to_json

    def slow_to_json(self: Run) -> str:
        if self.status == "waiting":  # the run as written at the end of the resume call
            slow_writes.append(self.status)
            time.sleep(0.5)  # like a large run, it takes longer than the lease
        return to_json(self)

    monkeypatch.setattr(Run, "to_json", slow_to_json)
    store = MemoryStore()
    one, other = _worker(store, registry, lease=0.3), _worker(store, registry, lease=0.3)
    async with one.serving(), other.serving():
        run_id = await _started(one, graph, inputs)
        ended = await store.ended(run_id)
        # a second worker that took the run would be running it again by now
        await asyncio.sleep(0.4)

    assert [waiting_call.id for waiting_call in ended.waiting] == [waiting_id] and (
        await one.read(run_id, allows=EVERY_RUN)
    ) == ended
    assert await _resume_calls(store, run_id) == 1
    assert slow_writes == ["waiting"]


async def test_an_answer_queued_during_a_resume_call_stopped_at_the_item_limit_starts_the_next_resume_call() -> (
    None
):
    registry, graph, gate, inputs, waiting_id = asking(items=True)
    store = MemoryStore()
    worker = _worker(store, registry, max_items=1)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        assert (
            await worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN)
        ).status == "running"
        gate.set()
        ended = await store.ended(run_id)  # the next resume call stops at the same item limit

        assert (ended.status, ended.waiting, ended.refused) == ("stopped", [], {})
        assert await _resume_calls(store, run_id) == 2


async def test_a_run_has_no_time_limit_unless_the_host_sets_one(monkeypatch: MonkeyPatch) -> None:
    """The clock moves on a day during the first node call. The next call is made all the same."""
    registry, store, clock, passed = NodeRegistry(), MemoryStore(), time.monotonic, [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock() + passed[0])

    @registry.node("long", title="Long", description="For a test.")
    def long(text: str) -> str:
        passed[0] += 24 * 60 * 60
        return text

    @registry.node("after", title="After", description="For a test.")
    def after(text: str) -> str:
        return text

    async def status_with(**settings: Any) -> str:
        worker = _worker(store, registry, **settings)
        async with worker.serving():
            run_id = await _started(worker, make_graph(long, after), {"text": "a"})
            while (view := await store.view(run_id)).status == "running":
                await asyncio.sleep(0.01)  # store.ended gives up by the clock this test moves
        return view.status

    assert await status_with() == "complete"
    assert await status_with(timeout=300) == "timed_out"


async def test_an_answer_queued_for_a_question_a_timed_out_resume_call_never_asked_is_refused_as_not_waiting() -> (
    None
):
    registry, graph, gate, inputs, waiting_id = asking(items=True)
    store = MemoryStore()
    worker = _worker(store, registry, timeout=0.2)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        while await _resume_calls(store, run_id) == 0:  # its timeout counts from when it starts
            await asyncio.sleep(0.01)
        assert (
            await worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN)
        ).status == "running"
        # wait past the resume call's timeout, then let the node call it waits for finish
        await asyncio.sleep(0.3)
        gate.set()
        ended = await store.ended(run_id)

        assert ended.status == "timed_out"
        assert [(problem.type, problem.ctx["status"]) for problem in ended.refused[waiting_id]] == [
            ("not_waiting", "timed_out")
        ]
        assert await _resume_calls(store, run_id) == 1


async def test_an_answer_queued_before_a_cancelled_run_asks_its_question_is_refused_as_not_waiting_and_starts_nothing() -> (
    None
):
    registry, graph, gate, inputs, waiting_id = asking()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        assert (
            await worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN)
        ).status == "running"
        assert (await worker.cancel(run_id, allows=EVERY_RUN)).status == "running"
        gate.set()
        ended = await store.ended(run_id)

        assert ended.status == "cancelled"
        assert [(problem.type, problem.ctx["status"]) for problem in ended.refused[waiting_id]] == [
            ("not_waiting", "running")
        ]
        assert await _resume_calls(store, run_id) == 1


async def test_a_reply_queued_for_a_run_whose_saved_run_cant_be_loaded_is_refused_with_the_resume_calls_cause() -> (
    None
):
    """A row a worker can't load, as after a deploy its saved run no longer fits, has no run to give its queue to. So
    each queued reply is refused with why the resume call failed, never kept or dropped unseen."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    worker = _worker(store, registry)
    left = left_running(
        "left", graph, Run(Graph.compile(graph, registry), inputs), owner="a-dead-worker"
    )
    await store.create(dataclasses.replace(left, run='{"format": 1, "graph": "not this graph"}'))
    assert (await worker.answer("left", {waiting_id: True}, allows=EVERY_RUN)).status == "running"

    async with worker.serving():
        failed = await store.ended("left")

    assert store.state("left")["queued"] == []
    assert (failed.status, failed.cause.type) == ("failed", "saved_run_of_another_graph")
    assert failed.refused == {waiting_id: [failed.cause]}


async def test_the_replies_queued_for_a_running_run_are_stored_one_per_waiting_id_as_the_next_worker_reads_them() -> (
    None
):
    """What a worker writes into a row's state is what the next worker reads back, maybe after a deploy: each reply
    is one entry, tagged with its kind and holding only what that kind has, in the order the replies came."""
    registry, graph, _, inputs, waiting_id = asking()
    store = MemoryStore()
    worker = _worker(store, registry)
    left = left_running(
        "left", graph, Run(Graph.compile(graph, registry), inputs), owner="a-dead-worker"
    )
    await store.create(left)

    await worker.answer("left", {waiting_id: True}, allows=EVERY_RUN)
    await worker.decline("left", waiting_id, reason="No", allows=EVERY_RUN)

    assert store.state("left")["queued"] == [
        {"kind": "answer", "waiting_id": waiting_id, "answer": True},
        {"kind": "decline", "waiting_id": waiting_id, "reason": "No"},
    ]


async def test_an_answer_queued_for_a_question_the_checkpoint_hasnt_asked_is_refused_loudly_when_the_resume_call_raises() -> (
    None
):
    """The run as the row has it takes the queue as the call fails, so a row that stops holds none. An answer to a
    question the run asked after its last checkpoint finds nothing waiting there: it is ``not_waiting`` in
    ``refused``, never dropped unseen, and the question waits again on the next resume."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    resume_calls = []

    def fails_on_the_first_resume_call(
        run_id: str, metadata: object, stop: ThreadEvent
    ) -> nullcontext[None]:
        resume_calls.append(metadata)
        if len(resume_calls) == 1:
            raise ConnectionError("the secrets service is down")
        return nullcontext()

    store = MemoryStore()
    worker = _worker(store, registry, context=fails_on_the_first_resume_call)
    left = left_running(
        "left", graph, Run(Graph.compile(graph, registry), inputs), owner="a-dead-worker"
    )
    await store.create(left)
    assert (await worker.answer("left", {waiting_id: True}, allows=EVERY_RUN)).status == "running"

    async with worker.serving():
        failed = await store.ended("left")
        assert store.state("left")["queued"] == []
        assert (failed.status, failed.cause.type) == ("failed", "raised_outside_a_node")
        assert {key: [p.type for p in value] for key, value in failed.refused.items()} == {
            waiting_id: ["not_waiting"]
        }

        await worker.resume("left", allows=EVERY_RUN)
        asked_again = await store.ended("left")
    assert (asked_again.status, [waiting.id for waiting in asked_again.waiting]) == (
        "waiting",
        [waiting_id],
    )


async def test_an_answer_that_is_taken_leaves_nothing_refused_or_queued_for_its_question() -> None:
    registry, graph, gate, inputs, waiting_id = asking()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        assert (
            await worker.answer(run_id, {waiting_id: "not a bool"}, allows=EVERY_RUN)
        ).status == "running"
        gate.set()
        waiting = await store.ended(run_id)
        assert (waiting.status, list(waiting.refused)) == ("waiting", [waiting_id])

        assert (
            await worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN)
        ).status == "running"
        completed = await store.ended(run_id)
        assert (completed.status, completed.refused, completed.outputs) == (
            "complete",
            {},
            {"busy": "x", "after": True},
        )


@host_type("fragile", title="Fragile")
class Fragile:
    """A host's type with a bug in its own check: it raises a ``KeyError`` instead of refusing the value."""

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        def check(value: Any) -> Fragile:
            raise KeyError("a lookup the host's type forgot to guard")

        return core_schema.no_info_plain_validator_function(
            check,
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda _value: "fragile"
            ),
        )


async def test_a_queued_answer_whose_check_raises_is_refused_and_starts_no_second_resume_call() -> (
    None
):
    registry, store, gate = NodeRegistry(), MemoryStore(), ThreadEvent()

    @registry.node("ask", title="Ask", description="For a test.", asks=True)
    def ask(question: str) -> Fragile:
        raise Ask("Which?")

    @registry.node("busy", title="Busy", description="For a test.")
    def busy(text: str) -> str:
        gate.wait(5)
        return text

    graph = make_graph(ask, busy, edges=[], outputs={"ask": "ask.result", "busy": "busy.result"})
    inputs = {"question": "y", "text": "x"}
    gate.set()
    (waiting,) = Graph.compile(graph, registry).run_sync(inputs).waiting
    gate.clear()
    worker = _worker(store, registry, lease=0.15)

    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        assert (
            await worker.answer(run_id, {waiting.id: "anything"}, allows=EVERY_RUN)
        ).status == "running"
        gate.set()
        ended = await store.ended(run_id)
        await asyncio.sleep(0.4)  # long enough for a resume call given up to be started again

    assert (
        ended.status,
        [(problem.type, problem.ctx) for problem in ended.refused[waiting.id]],
    ) == (
        "waiting",
        [
            (
                "invalid_answer",
                {
                    "waiting_id": waiting.id,
                    "reason": "The value did not pass its type's own check",
                    "errors": [
                        {
                            "type": "value_error",
                            "loc": [],
                            "msg": "The value did not pass its type's own check",
                        }
                    ],
                },
            )
        ],
    )
    assert await _resume_calls(store, run_id) == 1
    # No host reads the queue, and an answer left in it would only show at the run's next stop. This run never stops
    # again, since only a fixed type could answer its question. So the test reads the stored state directly.
    assert store.state(run_id)["queued"] == []


async def test_a_cancel_of_a_run_an_answer_resumed_stops_the_answered_resume_call() -> None:
    registry, graph, gates, calls = gated()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, {"csv": "a,b", "text": "x", "question": "y"})
        gates["first"].set()
        waiting = await store.ended(run_id)
        assert (
            await worker.answer(run_id, {waiting.waiting[0].id: True}, allows=EVERY_RUN)
        ).status == "running"
        await asyncio.to_thread(gates["per_item_called"].wait, 5)

        assert (await worker.cancel(run_id, allows=EVERY_RUN)).status == "running"
        gates["second"].set()
        cancelled = await store.ended(run_id)
        assert (cancelled.status, cancelled.waiting, calls) == ("cancelled", [], ["a"])

        completed = await _again(worker, store, run_id)  # the answer is kept: nothing is asked
        assert (completed.status, completed.outputs, calls) == (
            "complete",
            {"busy": "x", "per_item": ["a", "b"]},
            ["a", "b"],
        )


def _asked_beside_a_chain() -> tuple[
    NodeRegistry, GraphRecord, dict[str, Any], dict[str, ThreadEvent], list[str], str
]:
    """Builds a graph with a question beside a chain of three steps.

    Step ``one`` waits on the gate ``first``. Step ``two`` sets ``in_second``, then waits on the gate ``second``.

    Returns:
        The registry, the graph, its inputs, the gates by name, ``calls`` (the steps called, in order), and the
        waiting id of the question.
    """
    registry, gates, calls = (
        NodeRegistry(),
        {name: ThreadEvent() for name in ("first", "in_second", "second")},
        [],
    )

    @registry.node("approve", title="Approve", description="For a test.", asks=True)
    def approve(question: str) -> bool:
        raise Ask("Go on?")

    @registry.node("one", title="One", description="For a test.")
    def one(text: str) -> str:
        calls.append("one")
        gates["first"].wait(5)
        return text

    @registry.node("two", title="Two", description="For a test.")
    def two(text: str) -> str:
        calls.append("two")
        gates["in_second"].set()
        gates["second"].wait(5)
        return text

    @registry.node("three", title="Three", description="For a test.")
    def three(text: str) -> str:
        calls.append("three")
        return text

    graph = make_graph(
        approve,
        one,
        two,
        three,
        edges=[("one.result", "two.text"), ("two.result", "three.text")],
        outputs={"approve": "approve.result", "three": "three.result"},
    )
    inputs = {"question": "y", "text": "x"}
    for gate in gates.values():
        gate.set()
    (waiting,) = Graph.compile(graph, registry).run_sync(inputs).waiting
    for gate in gates.values():
        gate.clear()
    calls.clear()
    return registry, graph, inputs, gates, calls, waiting.id


async def test_a_cancel_sent_after_an_answer_to_a_running_run_ends_it_cancelled_with_the_answer_kept() -> (
    None
):
    """The answer is queued, then the cancel. The cancel came last, so it wins: the resume call stops before
    ``three``, and the run ends ``cancelled`` as the call ends, with the answer taken, so a new run made from it asks
    nothing."""
    registry, graph, inputs, gates, calls, waiting_id = _asked_beside_a_chain()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        gates["first"].set()
        await asyncio.to_thread(gates["in_second"].wait, 5)
        assert (
            await worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN)
        ).status == "running"
        assert (await worker.cancel(run_id, allows=EVERY_RUN)).status == "running"
        gates["second"].set()

        cancelled = await store.ended(run_id)
        ends = [
            event["status"]
            for event in await store.stored_events(run_id)
            if event["type"] == "run_end"
        ]
        assert (cancelled.status, cancelled.waiting, ends, calls) == (
            "cancelled",
            [],
            ["cancelled"],
            ["one", "two"],
        )

        assert (await _again(worker, store, run_id)).status == "complete"
    assert calls == ["one", "two", "three"]


def _two_questions_beside_a_gate() -> tuple[
    NodeRegistry, GraphRecord, dict[str, Any], ThreadEvent, list[str]
]:
    """Builds a graph that asks ``q1`` and ``q2`` at once, then calls ``z_busy``, which waits on a gate; ``after``
    joins all three. Nodes no edge puts in order are called in the order of their ids, so both questions are asked,
    and a checkpoint can list them, before ``z_busy`` blocks.

    Returns:
        The registry, the graph, its inputs, the gate, and the waiting ids of ``q1`` and ``q2``, in that order.
    """
    registry, gate = NodeRegistry(), ThreadEvent()

    @registry.node("z_busy", title="Busy", description="For a test.")
    def busy(text: str) -> str:
        gate.wait(5)
        return text

    @registry.node("q1", title="One", description="For a test.", asks=True)
    def q1(question: str) -> bool:
        raise Ask("One?")

    @registry.node("q2", title="Two", description="For a test.", asks=True)
    def q2(prompt: str) -> bool:
        raise Ask("Two?")

    @registry.node("after", title="After", description="For a test.")
    def after(text: str, one: bool, two: bool) -> str:
        return f"{text}/{one}/{two}"

    graph = make_graph(
        busy,
        q1,
        q2,
        after,
        edges=[
            ("z_busy.result", "after.text"),
            ("q1.result", "after.one"),
            ("q2.result", "after.two"),
        ],
        outputs={"after": "after.result"},
    )
    inputs = {"text": "x", "question": "y", "prompt": "z"}
    gate.set()
    ids = sorted(waiting.id for waiting in Graph.compile(graph, registry).run_sync(inputs).waiting)
    gate.clear()
    return registry, graph, inputs, gate, ids


@pytest.mark.parametrize("held_by", ["a worker", "no worker, with a queue"])
async def test_answers_queued_around_a_pending_cancel_are_kept_and_the_run_ends_cancelled(
    held_by: str,
) -> None:
    """Answer ``q1``, cancel, answer ``q2``, while the run runs: a pending cancel wins over every answer queued
    around it. The run takes both answers and ends ``cancelled`` in the write that ends the call, and a new run made
    from it asks nothing. A worker holds it, or a worker handed it back with the first answer queued. The cancel to
    a held run goes through another worker, which the holder hears only after the call ends, so the second answer is
    queued too."""
    registry, graph, inputs, gate, (one, two) = _two_questions_beside_a_gate()
    store = MemoryStore()
    worker, other = _worker(store, registry, checkpoint_every=0), _worker(store, registry)
    run_id = "run"
    if held_by == "no worker, with a queue":
        gate.set()
        checkpoint = Graph.compile(graph, registry).run_sync(inputs)
        row = left_running(run_id, graph, checkpoint, owner=None)
        await store.create(handed_back(row, partial(worker.writes.answer, answers={one: True})))
        await store.commit(run_id, worker.writes.cancel)
        await store.commit(run_id, partial(worker.writes.answer, answers={two: True}))
    async with worker.serving():
        if held_by == "a worker":
            run_id = await _started(worker, graph, inputs)
            await store.until(
                run_id, lambda row: len(RunOutcome.model_validate_json(row.outcome).waiting) == 2
            )
            await worker.answer(run_id, {one: True}, allows=EVERY_RUN)
            assert (await other.cancel(run_id, allows=EVERY_RUN)).status == "running"
            await worker.answer(run_id, {two: True}, allows=EVERY_RUN)
            gate.set()
        cancelled = await store.ended(run_id)
        assert (cancelled.status, cancelled.waiting, cancelled.refused) == ("cancelled", [], {})
        assert await _resume_calls(store, run_id) == 1

        completed = await _again(worker, store, run_id)
    assert completed.outputs == {"after": "x/True/True"}


async def test_an_answer_after_a_cancel_ended_a_free_run_at_once_is_refused() -> None:
    """No worker holds the run after a host's own ``writes.answer``, so the cancel ends it at once, for good. An answer
    to its other question is ``not_waiting``, and a new run made from it keeps the first answer and asks only that."""
    registry, graph, inputs, gate, (one, two) = _two_questions_beside_a_gate()
    gate.set()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        await store.ended(run_id)
        await store.commit(run_id, partial(worker.writes.answer, answers={one: True}))
        assert (await worker.cancel(run_id, allows=EVERY_RUN)).status == "cancelled"
        with pytest.raises(InvalidCallError) as refused:
            await worker.answer(run_id, {two: True}, allows=EVERY_RUN)
        assert [problem.type for problem in refused.value.problems] == ["not_waiting"]
        again = await _again(worker, store, run_id)
    assert (again.status, [waiting.id for waiting in again.waiting]) == ("waiting", [two])


@pytest.mark.parametrize("second", ["answer", "decline"])
async def test_a_reply_to_a_run_handed_back_with_a_reply_queued_joins_the_queue_so_the_first_wins(
    second: str,
) -> None:
    """A worker handed the run back with an answer to ``q1`` queued. A second reply to ``q1`` joins the queue rather
    than being taken at once, so the answer queued first is taken and the second is refused as ``not_waiting``, as on
    a run a worker holds."""
    registry, graph, inputs, gate, (one, two) = _two_questions_beside_a_gate()
    gate.set()
    checkpoint = Graph.compile(graph, registry).run_sync(inputs)
    store = MemoryStore()
    worker = _worker(store, registry)
    row = left_running("run", graph, checkpoint, owner=None)
    await store.create(handed_back(row, partial(worker.writes.answer, answers={one: True})))
    if second == "answer":
        sent = await store.commit("run", partial(worker.writes.answer, answers={one: False}))
    else:
        sent = await store.commit("run", partial(worker.writes.decline, waiting_id=one))
    assert sent.status == "running"
    await store.commit("run", partial(worker.writes.answer, answers={two: True}))

    async with worker.serving():
        completed = await store.until("run", lambda row: row.status != "running")

    view = await store.view("run")
    assert (completed.status, view.outputs) == ("complete", {"after": "x/True/True"})
    assert [problem.type for problem in view.refused[one]] == ["not_waiting"]


async def test_a_row_an_earlier_release_wrote_with_a_cancel_and_answers_queued_reads_and_ends_cancelled_with_the_answers_kept() -> (
    None
):
    """A row 2.8.0 wrote, its ``state`` written out by hand from ``BEGUN_RUN_STATE``, with a cancel asked and two
    answers queued, is read and taken over as any row is: the pending cancel wins, so the run takes both answers and
    ends ``cancelled``."""
    registry, graph, inputs, gate, (one, two) = _two_questions_beside_a_gate()
    gate.set()
    checkpoint = Graph.compile(graph, registry).run_sync(inputs)
    row = left_running("run", graph, checkpoint, owner="a-dead-worker")
    queued = [
        {"kind": "answer", "waiting_id": one, "answer": True},
        {"kind": "answer", "waiting_id": two, "answer": False},
    ]
    state = {**json.loads(BEGUN_RUN_STATE), "queued": queued, "cancel_asked": True}
    store = MemoryStore()
    await store.create(dataclasses.replace(row, state=json.dumps(state)))

    async with _worker(store, registry).serving():
        cancelled = await store.ended("run")

    assert (cancelled.status, cancelled.waiting, cancelled.refused) == ("cancelled", [], {})


async def test_a_cancel_sent_after_an_answer_as_a_resume_call_ends_ends_the_run_cancelled_in_that_write() -> (
    None
):
    registry, graph, gate, inputs, waiting_id = asking()

    class CancelAtTheEnd(MemoryStore):
        """Has another worker cancel the run just before the write that ends the first resume call."""

        cancelled = False

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if not self.cancelled and "outcome" in changes:
                self.cancelled = True
                assert (await other.cancel(run_id, allows=EVERY_RUN)).status == "running"
            return await super().update(run_id, rev, changes, event)

    store = CancelAtTheEnd()
    worker, other = _worker(store, registry), _worker(store, registry)
    async with worker.serving(), other.serving():
        run_id = await _started(worker, graph, inputs)
        assert (
            await worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN)
        ).status == "running"
        gate.set()

        ended = await store.ended(run_id)
        ends = [
            event["status"]
            for event in await store.stored_events(run_id)
            if event["type"] == "run_end"
        ]
        # the answer came before the cancel, so the cancel wins, in the write that ends the call
        assert store.cancelled and (ended.status, ends, ended.outputs, ended.waiting) == (
            "cancelled",
            ["cancelled"],
            None,
            [],
        )
        assert (await _again(worker, store, run_id)).status == "complete"


async def test_a_cancel_that_lands_just_before_a_resume_call_writes_its_waiting_end_ends_the_run_cancelled_in_that_write() -> (
    None
):
    """A run that ends ``waiting`` after a cancel was asked, without hearing it, ends ``cancelled`` in the write of
    that end: no resume call is made only to end it."""
    registry, graph, gate, inputs, _ = asking()

    class LandsFirst(MemoryStore):
        """Has another worker cancel the run just before the write that ends the first resume call."""

        landed = False

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if not self.landed and event is not None:
                self.landed = True
                assert (await other.cancel(run_id, allows=EVERY_RUN)).status == "running"
            return await super().update(run_id, rev, changes, event)

    store = LandsFirst()
    worker, other = _worker(store, registry), _worker(store, registry)
    async with worker.serving(), other.serving():
        run_id = await _started(worker, graph, inputs)
        gate.set()
        await store.until(run_id, lambda row: store.landed and row.status != "running")
        ended = await worker.read(run_id, allows=EVERY_RUN)

    run_ends = [
        event["status"] for event in await store.stored_events(run_id) if event["type"] == "run_end"
    ]
    assert ended.cause is not None
    assert (ended.status, ended.cause.type, len(ended.waiting), run_ends) == (
        "cancelled",
        "run_cancelled",
        0,
        ["cancelled"],
    )
    assert await _resume_calls(store, run_id) == 1


@pytest.mark.parametrize("meanwhile", ["declined", "taken"])
async def test_a_decline_or_a_takeover_that_lands_just_before_a_resume_call_writes_its_end_decides_that_end(
    meanwhile: str,
) -> None:
    """The write that ends a resume call loses to a write that lands just before it, and the end is worked out again
    from the row as it is then.

    A decline queued then ends the run ``declined``: the call's own ``run_end`` said ``waiting``, but the one stored
    says what the row says. A run another worker took then is left as the taker has it, with no ``run_end`` from the
    worker that lost it.
    """
    registry, graph, gate, inputs, waiting_id = asking()

    class LandsFirst(MemoryStore):
        """Has another worker decline or take the run just before the write that ends the first resume call."""

        landed = False

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if not self.landed and event is not None:
                self.landed = True
                if meanwhile == "declined":
                    declined = await other.decline(run_id, waiting_id, allows=EVERY_RUN)
                    assert declined.status == "running"
                else:
                    taken = self.rows[run_id]
                    lease = time.time() + 30
                    changed = {"owner": "another-worker", "lease_until": lease}
                    assert await super().update(run_id, taken.rev, changed)
            return await super().update(run_id, rev, changes, event)

    store = LandsFirst()
    worker, other = _worker(store, registry), _worker(store, registry)
    async with worker.serving(), other.serving():
        run_id = await _started(worker, graph, inputs)
        gate.set()
        row = await store.until(
            run_id,
            lambda row: store.landed and (row.status != "running" or row.owner == "another-worker"),
        )
        run_ends = [
            f"{event['status']}:{event['cause']['type'] if event['cause'] else ''}"
            for event in await store.stored_events(run_id)
            if event["type"] == "run_end"
        ]
        if meanwhile == "declined":
            assert (row.status, row.owner, run_ends) == (
                "declined",
                None,
                ["declined:answer_declined"],
            )
        else:
            await asyncio.sleep(
                0.05
            )  # what the worker that lost the run would write has landed by now
            assert store.rows[run_id] == row
            assert (row.status, row.owner, run_ends) == ("running", "another-worker", [])


async def test_a_question_that_waits_in_a_failed_run_is_answered_without_a_resume() -> None:
    registry, store = NodeRegistry(), MemoryStore()

    @registry.node("many", title="Many", description="For a test.")
    def many(n: int) -> Series[int]:
        return list(range(n))

    @registry.node("approve", title="Approve", description="For a test.", asks=True)
    def approve(x: int) -> bool:
        if x == 2:
            raise NodeError("item 2 fails")
        raise Ask(f"approve {x}?")

    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, make_graph(many, approve), {"n": 3})
        failed = await store.ended(run_id)
        assert (failed.status, len(failed.waiting)) == ("failed", 2)

        assert (
            await worker.answer(run_id, {failed.waiting[0].id: True}, allows=EVERY_RUN)
        ).status == "running"
        after = await store.ended(run_id)
        assert (after.status, [waiting_call.id for waiting_call in after.waiting]) == (
            "failed",
            [failed.waiting[1].id],
        )


# -- a resume call that raised --------------------------------------------------------------------


@pytest.mark.parametrize("fails", ["the write of an event", "the write of a checkpoint"])
async def test_a_resume_call_the_store_raises_in_is_given_up_and_the_run_is_resumed_once_its_lease_runs_out(
    fails: str, caplog: LogCaptureFixture
) -> None:
    registry, graph, called, calls = _slow_items()

    class RaisesOnce(MemoryStore):
        """Raises once in the middle of a resume call, like a database that drops one statement."""

        def __init__(self) -> None:
            super().__init__()
            self.raised = AsyncioEvent()

        def down(self) -> bool:
            if not self.raised.is_set() and len(calls) >= 5:
                self.raised.set()
                return True
            return False

        async def add_event(self, run_id: str, owner: str, body: str) -> bool:
            if fails == "the write of an event" and self.down():
                raise ConnectionError("the store is down for one statement")
            return await super().add_event(run_id, owner, body)

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if fails == "the write of a checkpoint" and is_checkpoint(changes) and self.down():
                raise ConnectionError("the store is down for one statement")
            return await super().update(run_id, rev, changes, event)

    store = RaisesOnce()
    worker = _worker(store, registry, lease=0.3, checkpoint_every=0.01)
    async with worker.serving():
        run_id = await _started(worker, graph, {"n": 40})
        async with asyncio.timeout(5):
            await store.raised.wait()
        at_the_raise = len(calls)
        # a resume call that was still going would have called more by now, and the lease hasn't run out yet
        await asyncio.sleep(0.1)
        assert len(calls) <= at_the_raise + 1 and store.rows[run_id].status == "running"
        ended = await store.ended(run_id)  # once the lease ran out and a sweep took the run

    ends = [
        event["status"] for event in await store.stored_events(run_id) if event["type"] == "run_end"
    ]
    assert (ended.status, ended.cause, ends, ended.outputs) == (
        "complete",
        None,
        ["complete"],
        {"result": list(range(40))},
    )
    assert await _resume_calls(store, run_id) == 2
    # the outage is logged as one, naming the run, never as the run's fault
    assert any(
        f"the store raised while run {run_id} was resumed" in record.getMessage()
        for record in caplog.records
    )


def _shout() -> tuple[NodeRegistry, GraphRecord]:
    registry = NodeRegistry()

    @registry.node("shout", title="Shout", description="For a test.")
    def shout(text: str) -> str:
        return text.upper()

    return registry, make_graph(shout)


def _context_raises(run_id: str, metadata: object, stop: ThreadEvent) -> None:
    raise ConnectionError("the secrets service is down")


async def test_a_resume_call_that_raised_outside_a_node_fails_the_run_with_a_cause_its_run_end_has_too() -> (
    None
):
    registry, graph = _shout()
    store = MemoryStore()

    worker = _worker(store, registry, context=_context_raises)
    async with worker.serving():
        run_id = await _started(worker, graph, {"text": "a"})
        failed = await store.ended(run_id)

        assert failed.cause is not None and (
            failed.status,
            failed.cause.type,
            failed.cause.loc,
            failed.cause.ctx,
        ) == (
            "failed",
            "raised_outside_a_node",
            (),
            {"error": "ConnectionError"},
        )
        (end,) = await store.stored_events(run_id)
        assert (end["type"], end["status"], end["cause"]) == (
            "run_end",
            "failed",
            failed.cause.model_dump(mode="json"),
        )


@pytest.mark.parametrize("function", ["nodes_for", "context"])
async def test_a_failure_of_another_run_that_the_hosts_function_read_is_never_this_runs_cause(
    function: str,
) -> None:
    """The host's ``context`` or ``nodes_for`` reads the outputs of a run of its own, which failed. Its problem is not
    about this run, and may hold what the reader of this one mustn't see."""
    registry, graph = _shout()
    others = NodeRegistry()

    @others.node("lookup", title="Look up", description="For a test.")
    def lookup() -> str:
        raise NodeError("Customer 4711 is blocked.", type="blocked", ctx={"customer": 4711})

    looked_up = Graph.compile(make_graph(lookup), others)
    created = False

    def nodes_for(metadata: Any) -> NodeRegistry[Any]:
        if function == "nodes_for" and created:
            looked_up.run_sync().outputs
        return registry

    def context(run_id: str, metadata: object, stop: ThreadEvent) -> nullcontext[None]:
        if function == "context":
            looked_up.run_sync().outputs
        return nullcontext()

    store = MemoryStore()
    worker: Worker[Any, Any] = Worker(store, nodes_for=nodes_for, context=context)
    write = worker.writes.create(graph, {"text": "a"}, {}, run_id="r1")
    created = True
    await store.create(write)
    async with worker.serving():
        await worker.resume("r1", allows=EVERY_RUN)
        failed = await store.ended("r1")

    assert failed.cause is not None
    assert (failed.status, failed.cause.type, failed.cause.loc, failed.cause.ctx) == (
        "failed",
        "raised_outside_a_node",
        (),
        {"error": "RunError"},
    )
    assert "4711" not in json.dumps(await store.stored_events("r1"))


async def test_a_runs_run_end_says_when_the_run_ended_however_long_its_write_takes() -> None:
    """Another writer moves the row on just before the run's end is written, so the write is worked out twice. Both
    have the time the call ended, not the time of the write."""

    class LosesTheFirstEnd(MemoryStore):
        """Moves the row's ``rev`` on under the first write that carries an event."""

        def __init__(self) -> None:
            super().__init__()
            self.ends: list[str] = []

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if event is not None:
                self.ends.append(event)
                if len(self.ends) == 1:
                    assert await super().update(run_id, rev, {})
            return await super().update(run_id, rev, changes, event)

    registry, store = NodeRegistry(), LosesTheFirstEnd()

    @registry.node("stamp", title="Stamp", description="For a test.")
    def stamp(text: str) -> str:
        return text

    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, make_graph(stamp), {"text": "a"})
        await store.ended(run_id)

    stored = await store.stored_events(run_id)
    lost, landed = store.ends
    assert lost == landed and json.loads(landed) == stored[-1]
    assert all(event["at"] is not None for event in stored)


class Tenant:
    """A context class the registry expects, which this test's worker never gives."""


async def test_a_run_conductor_refuses_to_resume_fails_with_its_first_problem_and_logs_them_all(
    caplog: LogCaptureFixture,
) -> None:
    registry, store = NodeRegistry(context_type=Tenant), MemoryStore()

    @registry.node("stamp", title="Stamp", description="For a test.")
    def stamp(tenant: Context[Tenant], text: str) -> str:
        return text

    @registry.node("seal", title="Seal", description="For a test.")
    def seal(tenant: Context[Tenant], text: str) -> str:
        return text

    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, make_graph(stamp, seal), {"text": "a"})
        failed = await store.ended(run_id)

        assert failed.cause is not None and (
            failed.status,
            failed.cause.type,
            failed.cause.loc,
        ) == (
            "failed",
            "context_missing",
            ("context",),
        )
        assert failed.cause.ctx["needs"] == "Tenant"
        (end,) = await store.stored_events(run_id)
        assert (end["type"], end["status"], end["cause"]) == (
            "run_end",
            "failed",
            failed.cause.model_dump(mode="json"),
        )
        (logged,) = [
            record.getMessage() for record in caplog.records if run_id in record.getMessage()
        ]
        assert "'stamp'" in logged and "'seal'" in logged and "\n" not in logged


async def test_a_run_whose_resume_call_raised_after_a_checkpoint_lists_the_calls_waiting_in_that_checkpoint() -> (
    None
):
    registry, store = NodeRegistry(), MemoryStore()

    @registry.node("approve", title="Approve", description="For a test.", asks=True)
    def approve(question: str) -> bool:
        raise Ask("Go on?")

    @registry.node("busy", title="Busy", description="For a test.")
    def busy(text: str) -> str:
        # longer than checkpoint_every, so a checkpoint is due when this call's outcome is written
        time.sleep(0.02)
        return text

    @registry.node("opaque", title="Opaque", description="For a test.")
    def opaque(text: str) -> Opaque:
        return Opaque()

    graph = make_graph(
        approve,
        busy,
        opaque,
        edges=[("busy.result", "opaque.text")],
        outputs={"approve": "approve.result", "opaque": "opaque.result"},
    )
    worker = _worker(store, registry, checkpoint_every=0.01)
    async with worker.serving():
        run_id = await _started(worker, graph, {"question": "y", "text": "x"})
        failed = await store.ended(run_id)

        assert failed.cause is not None and (failed.status, failed.cause.type) == (
            "failed",
            "run_unwritable",
        )
        stored = Run.from_json(store.rows[run_id].run, Graph.compile(graph, registry))
        assert [waiting_call.id for waiting_call in failed.waiting] == [
            waiting_call.id for waiting_call in stored.waiting
        ] and len(failed.waiting) == 1


async def test_a_run_whose_resume_call_raised_lists_the_calls_waiting_as_stored_and_takes_answers_without_a_resume() -> (
    None
):
    registry, store, resume_calls = NodeRegistry(), MemoryStore(), []

    @registry.node("many", title="Many", description="For a test.")
    def many(n: int) -> Series[int]:
        return list(range(n))

    @registry.node("approve", title="Approve", description="For a test.", asks=True)
    def approve(x: int) -> bool:
        raise Ask(f"approve {x}?")

    def fails_on_the_second_resume_call(
        run_id: str, metadata: object, stop: ThreadEvent
    ) -> nullcontext[None]:
        resume_calls.append(metadata)
        if len(resume_calls) == 2:
            raise ConnectionError("the secrets service is down")
        return nullcontext()

    worker = _worker(store, registry, context=fails_on_the_second_resume_call)
    async with worker.serving():
        run_id = await _started(worker, make_graph(many, approve), {"n": 3})
        first, second, third = (
            waiting_call.id for waiting_call in (await store.ended(run_id)).waiting
        )

        assert (await worker.answer(run_id, {first: True}, allows=EVERY_RUN)).status == "running"
        failed = await store.ended(run_id)
        assert failed.cause is not None and (
            failed.status,
            failed.cause.type,
            [waiting_call.id for waiting_call in failed.waiting],
        ) == ("failed", "raised_outside_a_node", [second, third])

        assert (await worker.answer(run_id, {second: True}, allows=EVERY_RUN)).status == "running"
        assert [waiting_call.id for waiting_call in (await store.ended(run_id)).waiting] == [third]


async def test_a_saved_run_that_cant_be_read_fails_the_run_and_lists_nothing_as_waiting() -> None:
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    store = MemoryStore()
    worker = _worker(store, registry)
    await store.create(
        dataclasses.replace(
            left_running(
                "left",
                graph,
                Graph.compile(graph, registry).run_sync(inputs),
                owner="a-dead-worker",
            ),
            run="{",
        )
    )

    async with worker.serving():
        failed = await store.ended("left")
    assert failed.cause is not None and (failed.status, failed.cause.type, failed.waiting) == (
        "failed",
        "saved_run_unreadable",
        [],
    )


async def test_a_graph_with_no_node_to_call_begins_running_with_no_outputs_and_shows_them_once_complete() -> (
    None
):
    """The run is complete before its first resume call, but its row says ``running`` until that call ends, and a
    row shows outputs only once it says ``complete``."""
    store = MemoryStore()
    worker = _worker(store, NodeRegistry())
    async with worker.serving():
        created = await worker.create(GraphRecord(nodes={}, outputs={}), {}, ANNA, allows=EVERY_RUN)
        completed = await store.ended(created.id)

    assert (created.status, created.outputs) == ("running", None)
    assert (completed.status, completed.outputs) == ("complete", {})


async def test_a_queued_answer_that_completes_a_run_whose_resume_call_failed_shows_no_outputs() -> (
    None
):
    """The run as the row has it takes the answer as the call fails, and every node is then complete. The row says
    ``failed``, so it shows no outputs; a resume makes no call and completes it."""
    registry = NodeRegistry()

    @registry.node("sign", title="Sign", description="Asks for a signature.", asks=True)
    def sign(document: str) -> bool:
        raise Ask("Sign?")

    graph = make_graph(sign, outputs={"signed": "sign.result"})
    checkpoint = Graph.compile(graph, registry).run_sync({"document": "x"})
    (waiting,) = checkpoint.waiting
    contexts: list[object] = []

    def fails_once(run_id: str, metadata: object, stop: ThreadEvent) -> nullcontext[None]:
        contexts.append(metadata)
        if len(contexts) == 1:
            raise ConnectionError("the secrets service is down")
        return nullcontext()

    store = MemoryStore()
    worker = _worker(store, registry, context=fails_once)
    await store.create(left_running("left", graph, checkpoint, owner="a-dead-worker"))
    await worker.answer("left", {waiting.id: True}, allows=EVERY_RUN)
    async with worker.serving():
        failed = await store.ended("left")
        await worker.resume("left", allows=EVERY_RUN)
        completed = await store.ended("left")

    assert (failed.status, failed.outputs, failed.refused) == ("failed", None, {})
    assert (completed.status, completed.outputs) == ("complete", {"signed": True})


async def test_a_run_whose_end_the_store_fails_to_write_stays_running_and_is_resumed_once_its_lease_runs_out() -> (
    None
):
    registry, graph = _shout()

    class EndFailsOnce(MemoryStore):
        """Raises once on the write that ends a resume call, which carries that call's ``run_end``, so neither lands."""

        raised = False

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if changes.get("status") == "complete" and not self.raised:
                self.raised = True
                raise ConnectionError("the store went away for one statement")
            return await super().update(run_id, rev, changes, event)

    store = EndFailsOnce()
    worker = _worker(store, registry, lease=0.15)
    async with worker.serving():
        run_id = await _started(worker, graph, {"text": "a"})
        ended = await store.ended(run_id)  # once the lease ran out and a sweep took the run

    ends = [
        event["status"] for event in await store.stored_events(run_id) if event["type"] == "run_end"
    ]
    assert store.raised and (ended.status, ended.cause, ends) == (
        "complete",
        None,
        ["complete"],
    )
    assert await _resume_calls(store, run_id) == 2


@host_type("opaque", title="Opaque")
class Opaque:
    """A host's type that pydantic can carry but can't write as JSON."""

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        return core_schema.is_instance_schema(cls)


@pytest.mark.parametrize(
    ("graph_of", "at"),
    [(("opaque",), "opaque.result"), (("opaque", "shown"), "opaque.result")],
    ids=["an output of the graph", "a value inside the run"],
)
async def test_a_run_that_cant_be_written_fails_with_run_unwritable_the_first_time_and_is_not_resumed_again(
    graph_of: tuple[str, ...], at: str
) -> None:
    registry, store = NodeRegistry(), MemoryStore()

    @registry.node("opaque", title="Opaque", description="For a test.")
    def opaque(text: str) -> Opaque:
        return Opaque()

    @registry.node("shown", title="Shown", description="For a test.")
    def shown(value: Opaque) -> str:
        return "shown"

    graph = make_graph(*(registry[node_id] for node_id in graph_of))
    worker = _worker(store, registry, lease=0.15)
    async with worker.serving():
        run_id = await _started(worker, graph, {"text": "a"})
        ended = await store.ended(run_id)
        await asyncio.sleep(0.4)  # long enough for a retried resume call to start

    ends = [
        (event["status"], event["cause"]["type"])
        for event in await store.stored_events(run_id)
        if event["type"] == "run_end"
    ]
    assert ended.cause is not None
    assert (ended.status, ended.cause.type, ended.cause.ctx["where"], ended.waiting, ends) == (
        "failed",
        "run_unwritable",
        at,
        [],
        [("failed", "run_unwritable")],
    )
    assert (
        await _resume_calls(store, run_id) == 1
        and (await worker.read(run_id, allows=EVERY_RUN)).status == "failed"
    )


# -- a follower -----------------------------------------------------------------------------------


async def test_a_follower_reads_the_row_only_to_learn_whether_a_run_end_was_the_last() -> None:
    registry, graph, gate, inputs, _ = asking()

    class CountsReads(MemoryStore):
        reads = 0

        async def get(self, run_id: str) -> StoredRun | None:
            self.reads += 1
            return await super().get(run_id)

    store = CountsReads()
    worker = _worker(store, registry, poll=0.01)
    async with worker.serving():
        run = await worker.read(await _started(worker, graph, inputs), allows=EVERY_RUN)

        async def followed(after: int = -1) -> list[tuple[int, str]]:
            return [event async for event in await worker.events(run.id, after, allows=EVERY_RUN)]

        following = asyncio.create_task(followed())
        await asyncio.sleep(0.1)  # the follower has the resume call's first events by now
        before = store.reads
        await asyncio.sleep(0.3)  # about thirty polls, none of which finds an event
        during = store.reads - before
        gate.set()
        events = await following

        assert during == 0 and [number for number, _ in events] == list(range(len(events)))
        assert [json.loads(body) for _, body in events] == await store.stored_events(run.id)
        assert (
            await followed(len(events) - 1) == []
        )  # a follower that already has every event of a waiting run gets an answer at once
        assert await followed(len(events) - 2) == events[-1:]


async def test_a_follower_that_got_a_run_end_while_the_row_still_reads_running_keeps_asking_until_it_changes() -> (
    None
):
    registry, graph = _shout()

    class RowLags(MemoryStore):
        """Reads a completed run as still running, the first five times.

        That is what a reader sees between the stored ``run_end`` event and the write of the row.
        """

        lagged = 0

        async def get(self, run_id: str) -> StoredRun | None:
            row = self.rows[run_id]
            if row.status == "complete" and self.lagged < 5:
                self.lagged += 1
                return dataclasses.replace(row, status="running", state=BEGUN_RUN_STATE)
            return row

    store = RowLags()
    worker = _worker(store, registry, poll=0.01)
    async with worker.serving():
        run_id = await _started(worker, graph, {"text": "a"})
        await store.ended(run_id)

        async with asyncio.timeout(5):
            events = [
                json.loads(body) async for _, body in await worker.events(run_id, allows=EVERY_RUN)
            ]

        assert [event["type"] for event in events].count("run_end") == 1 and events[-1][
            "type"
        ] == "run_end"
        assert store.lagged >= 5


class PageRead(BaseModel):
    """What the node in the test below emits for each page it reads."""

    page: int


async def test_a_value_a_node_emits_is_stored_and_followed_and_reads_back_typed_through_event_of() -> (
    None
):
    registry, store = NodeRegistry(event_type=PageRead), MemoryStore()

    @registry.node("read", title="Read", description="For a test.")
    def read(text: str) -> str:
        emit(PageRead(page=1))
        return text

    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, make_graph(read), {"text": "a"})
        await store.ended(run_id)
        async with asyncio.timeout(5):
            followed = [body async for _, body in await worker.events(run_id, allows=EVERY_RUN)]

    stored = await store.stored_events(run_id)
    (body,) = [body for body in followed if json.loads(body)["type"] == "node_emitted"]
    assert [event["type"] for event in stored] == [json.loads(body)["type"] for body in followed]
    read_back = TypeAdapter(EventOf[PageRead]).validate_json(body)
    assert read_back == NodeEmitted(
        at=read_back.at, loc=("read",), call=("read",), event=PageRead(page=1)
    )


class Kroner:
    """An amount of money with its own pydantic schema, which writes itself as text."""

    def __init__(self, cents: int) -> None:
        self.cents = cents

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        return core_schema.no_info_after_validator_function(
            lambda value: value if isinstance(value, Kroner) else Kroner(value),
            core_schema.union_schema(
                [core_schema.is_instance_schema(Kroner), core_schema.int_schema()]
            ),
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda money: f"{money.cents / 100:.2f} kr"
            ),
        )


async def test_a_value_a_node_emits_is_stored_as_its_types_own_serializer_writes_it() -> None:
    registry, store = NodeRegistry(event_type=Kroner), MemoryStore()

    @registry.node("pay", title="Pay", description="For a test.")
    def pay(text: str) -> str:
        emit(Kroner(1250))
        return text

    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, make_graph(pay), {"text": "a"})
        assert (await store.ended(run_id)).status == "complete"

    (stored,) = [
        event for event in await store.stored_events(run_id) if event["type"] == "node_emitted"
    ]
    assert stored["event"] == "12.50 kr"


# -- several workers, a shutdown ------------------------------------------------------------------


def _slow_items() -> tuple[NodeRegistry, GraphRecord, ThreadEvent, list[int]]:
    """Builds a graph that works through a Series one slow item at a time.

    Returns:
        The registry, the graph, ``called`` (set once the first item is called), and ``calls`` (every item called).
    """
    registry, called, calls = NodeRegistry(), ThreadEvent(), []

    @registry.node("many", title="Many", description="Gives several items.")
    def many(n: int) -> Series[int]:
        return list(range(n))

    @registry.node("slow", title="Slow", description="Waits before it answers.")
    def slow(x: int) -> int:
        calls.append(x)
        called.set()
        time.sleep(0.02)
        return x

    return registry, make_graph(many, slow, edges=[("many.result", "slow.x")]), called, calls


async def test_each_checkpoint_writes_how_far_the_run_is_and_only_the_first_its_outcome_while_nothing_waits() -> (
    None
):
    registry, graph, _, _ = _slow_items()
    written: list[tuple[str, str | None]] = []

    class Recording(MemoryStore):
        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if is_checkpoint(changes):
                written.append((changes["state"], changes.get("outcome")))
            return await super().update(run_id, rev, changes, event)

    store = Recording()
    worker = _worker(store, registry, checkpoint_every=0.01)
    async with worker.serving():
        run_id = await _started(worker, graph, {"n": 20})
        await store.ended(run_id)

        # nothing waits in any checkpoint, so only the first writes the outcome
        (first, *later) = [outcome for _, outcome in written]
        assert json.loads(first) == {"waiting": [], "outputs": None, "failed_calls": []}
        assert later and set(later) == {None}
        slow = [json.loads(state)["progress"]["nodes"]["slow"] for state, _ in written]
        finished = [count["finished"] for count in slow]
        assert finished == sorted(finished) and finished[0] < 20 and slow[0]["total"] == 20
        assert (await store.view(run_id)).outputs == {"result": list(range(20))}


def _asks_while_busy(
    in_subgraph: bool = False,
) -> tuple[NodeRegistry[Any], GraphRecord, ThreadEvent, dict[str, Any]]:
    """Builds a graph whose ``approve`` asks while ``busy`` holds the resume call open until ``gate`` is set.

    Nodes that no edge puts in order are called in the order of their ids, so ``approve`` asks before ``busy`` is
    called. With ``in_subgraph``, ``approve`` is inside the subgraph node ``approval``.

    Returns:
        The registry, the graph, the gate, and the graph's inputs.
    """
    registry, gate = NodeRegistry(), ThreadEvent()

    @registry.node("approve", title="Approve", description="For a test.", asks=True)
    def approve(question: str) -> bool:
        raise Ask("Go on?")

    @registry.node("busy", title="Busy", description="For a test.")
    def busy(text: str) -> str:
        gate.wait(5)
        return text

    asks = approve
    if in_subgraph:
        asks = registry.subgraph(
            "approval", make_graph(approve), title="Approval", description="For a test."
        )
    graph = make_graph(
        asks, busy, edges=[], outputs={"ok": f"{asks.id}.result", "text": "busy.result"}
    )
    return registry, graph, gate, {"question": "y", "text": "x"}


async def _asked_and_handed_back(
    registry: NodeRegistry[Any], graph: GraphRecord, gate: ThreadEvent, inputs: dict[str, Any]
) -> tuple[MemoryStore, str]:
    """Starts a run of ``_asks_while_busy``'s graph, and has the worker hand it back at shutdown once a node asked,
    so the only checkpoint is the one written as the run is handed back.

    Returns:
        The store, and the run's id.
    """
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        async with asyncio.timeout(5):
            while "node_waiting" not in [
                event["type"] for event in await store.stored_events(run_id)
            ]:
                await asyncio.sleep(0.01)
        asyncio.get_running_loop().call_later(0.05, gate.set)
    return store, run_id


async def test_a_run_handed_back_after_a_node_asked_shows_the_question_as_its_saved_run_has_it_and_takes_an_answer() -> (
    None
):
    registry, graph, gate, inputs = _asks_while_busy()
    store, run_id = await _asked_and_handed_back(registry, graph, gate, inputs)

    view = await store.view(run_id)
    saved = Run.from_json(store.rows[run_id].run, Graph.compile(graph, registry))
    (waiting,) = view.waiting
    assert (view.status, waiting.loc) == ("running", ("approve",))
    assert view.waiting == saved.waiting and view.progress == saved.progress
    assert view.progress is not None and view.progress.waiting == 1
    # busy returned before the run was handed back, but a running run shows no outputs
    assert view.outputs is None

    # no worker holds the run, so it takes the answer at once; a serving worker could take the run first
    other = _worker(store, registry)
    await store.commit(run_id, partial(other.writes.answer, answers={waiting.id: True}))
    answered = await store.view(run_id)
    assert (answered.status, answered.waiting) == ("running", [])
    async with other.serving():
        assert (await store.ended(run_id)).outputs == {"ok": True, "text": "x"}


async def test_a_run_handed_back_after_a_node_in_a_subgraph_asked_shows_the_question_where_its_subgraph_is() -> (
    None
):
    store, run_id = await _asked_and_handed_back(*_asks_while_busy(in_subgraph=True))

    view = await store.view(run_id)
    assert [waiting.loc for waiting in view.waiting] == [("approval", "approve")]
    assert view.progress is not None and view.progress.nodes["approval"].waiting == 1


async def test_a_run_whose_resume_call_failed_for_a_store_outage_shows_the_question_its_last_checkpoint_saved() -> (
    None
):
    registry, graph, gate, inputs = _asks_while_busy()
    failed = AsyncioEvent()

    class DownOnceTheQuestionIsSaved(MemoryStore):
        """Raises on every write after the question's ``node_waiting``, which comes after the checkpoint of the call
        that asked."""

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if failed.is_set():
                raise ConnectionError("the store is down")
            return await super().update(run_id, rev, changes, event)

        async def add_event(self, run_id: str, owner: str, body: str) -> bool:
            if failed.is_set():
                raise ConnectionError("the store is down")
            if json.loads(body)["type"] == "node_waiting":
                failed.set()
            return await super().add_event(run_id, owner, body)

    store = DownOnceTheQuestionIsSaved()
    worker = _worker(store, registry, checkpoint_every=0)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        await asyncio.wait_for(failed.wait(), 5)
        gate.set()  # busy returns, and the resume call fails for the outage as it writes that

    view = await store.view(run_id)
    assert (view.status, [waiting.loc for waiting in view.waiting]) == ("running", [("approve",)])
    assert view.progress is not None and view.progress.waiting == 1 and view.outputs is None


async def test_a_run_handed_back_at_shutdown_is_running_with_no_cause_and_no_run_end_and_the_worker_that_takes_it_repeats_no_call() -> (
    None
):
    registry, graph, called, calls = _slow_items()
    store = MemoryStore()
    worker, second = _worker(store, registry), _worker(store, registry)

    async with worker.serving():
        run_id = await _started(worker, graph, {"n": 40})
        await asyncio.to_thread(called.wait, 5)

    row, view = store.rows[run_id], (await worker.read(run_id, allows=EVERY_RUN))
    assert (view.status, view.cause, row.owner, row.lease_until) == (
        "running",
        None,
        None,
        0.0,
    )
    assert (
        Run.from_json(row.run, Graph.compile(row.graph, registry)).status == "ready"
    )  # the saved run is only ready: it's the row that says a worker should go on
    assert "run_end" not in [event["type"] for event in await store.stored_events(run_id)]

    async with second.serving():
        assert (await store.ended(run_id)).outputs == {"result": list(range(40))}
    events = [event["type"] for event in await store.stored_events(run_id)]
    assert (events.count("run_start"), events.count("run_end"), events[-1]) == (2, 1, "run_end")
    assert sorted(calls) == list(range(40))


@pytest.mark.parametrize("fails", ["a node raises", "the resume call times out", "context raises"])
async def test_a_run_that_ends_early_before_its_holder_hears_a_cancel_still_ends_cancelled(
    fails: str,
) -> None:
    """The cancel was written before the run's end, so it decides that end, however the resume call went: the cancel
    answered ``running``, and nothing may resume the run after it."""
    registry, started, gate = NodeRegistry(), ThreadEvent(), ThreadEvent()

    def hold() -> None:
        started.set()
        gate.wait(5)

    @asynccontextmanager
    async def context(*_: object) -> AsyncIterator[None]:
        await asyncio.to_thread(hold)
        raise RuntimeError("no database")
        yield

    @registry.node("work", title="Work", description="For a test.")
    def work(text: str) -> str:
        if fails != "context raises":
            hold()
        if fails == "a node raises":
            raise NodeError("No work.", type="no_work")
        return text

    @registry.node("after", title="After", description="For a test.")
    def after(text: str) -> str:
        return text

    store = MemoryStore()
    holder: Worker[Any, Any] = Worker(
        store,
        nodes_for=lambda metadata: registry,
        context=context if fails == "context raises" else None,
        timeout=0.05 if fails == "the resume call times out" else None,
    )
    other = _worker(store, registry)
    async with holder.serving():
        run_id = await _started(
            holder, make_graph(work, after, edges=[("work.result", "after.text")]), {"text": "x"}
        )
        await asyncio.to_thread(started.wait, 5)
        await asyncio.sleep(0.06)
        assert (await other.cancel(run_id, allows=EVERY_RUN)).status == "running"
        gate.set()
        ended = await store.ended(run_id)
        row = store.rows[run_id]
        assert await holder.resume(run_id, allows=EVERY_RUN) == ended
        assert store.rows[run_id] == row

    assert ended.cause is not None
    assert (ended.status, ended.cause.type) == ("cancelled", "run_cancelled")


@pytest.mark.parametrize("reply", ["answer", "decline"])
async def test_a_cancel_ends_a_run_that_cant_be_loaded_and_refuses_the_reply_queued_before_it(
    reply: str,
) -> None:
    """The host's code may raise every time, so the cancel ends the run at the first try. The view says why the reply
    wasn't taken, and how far the run came."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    asked = Graph.compile(graph, registry).run_sync(inputs)
    outcome = RunOutcome(waiting=asked.waiting, outputs=None)
    row = dataclasses.replace(
        left_running("run", graph, asked, owner="a-dead-worker"), outcome=outcome.model_dump_json()
    )
    store = MemoryStore()
    writes = _worker(store, registry).writes
    replied = (
        partial(writes.answer, answers={waiting_id: True})
        if reply == "answer"
        else partial(writes.decline, waiting_id=waiting_id)
    )
    await store.create(applied(row, replied, writes.cancel))

    def no_nodes(metadata: object) -> NodeRegistry[Any]:
        raise RuntimeError("no database")

    async with Worker(store, nodes_for=no_nodes).serving():
        ended = await store.ended("run")

    assert (ended.status, ended.waiting) == ("cancelled", [])
    assert [problem.type for problem in ended.refused[waiting_id]] == ["raised_outside_a_node"]
    assert ended.progress is not None and asked.progress is not None
    assert (ended.progress.finished, ended.progress.waiting) == (asked.progress.finished, 0)


async def test_a_run_that_completed_as_its_cancel_arrived_refuses_replies_as_the_cancelled_run_its_row_says() -> (
    None
):
    registry, calls = NodeRegistry(), []
    started, gate = ThreadEvent(), ThreadEvent()

    @registry.node("work", title="Work", description="For a test.")
    def work(text: str) -> str:
        calls.append(text)
        started.set()
        gate.wait(5)
        return text

    graph = make_graph(work)
    store = MemoryStore()
    holder, other = _worker(store, registry), _worker(store, registry)
    async with holder.serving():
        run_id = await _started(holder, graph, {"text": "x"})
        await asyncio.to_thread(started.wait, 5)
        await other.cancel(run_id, allows=EVERY_RUN)
        gate.set()
        assert (await store.ended(run_id)).status == "cancelled"

    for reply in (
        other.answer(run_id, {"work": 1, "work@0": 2}, allows=EVERY_RUN),
        other.decline(run_id, "work", allows=EVERY_RUN),
    ):
        with pytest.raises(InvalidCallError) as refused:
            await reply
        assert {(p.type, p.ctx["status"]) for p in refused.value.problems} == {
            ("not_waiting", "cancelled")
        }
        assert all(
            "The run's status is cancelled." in problem.msg for problem in refused.value.problems
        )
    assert calls == ["x"]


async def test_a_cancel_from_another_worker_that_arrives_as_a_worker_hands_the_run_back_ends_it_cancelled_in_that_write() -> (
    None
):
    """The write that hands the run back loses to the cancel's, so the worker that leaves reads the cancel and ends the
    run itself: no other worker takes it only to end it."""
    registry, graph, gate, inputs, _ = asking()

    class CancelAtHandBack(MemoryStore):
        """Has another worker cancel the run just before the write that hands the run back."""

        cancelled = False

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if not self.cancelled and changes.get("lease_until") == 0.0:
                self.cancelled = True
                assert (await other.cancel(run_id, allows=EVERY_RUN)).status == "running"
            return await super().update(run_id, rev, changes, event)

    store = CancelAtHandBack()
    worker, other = _worker(store, registry), _worker(store, registry)

    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        asyncio.get_running_loop().call_later(0.05, gate.set)

    row = store.rows[run_id]
    assert store.cancelled and await _resume_calls(store, run_id) == 1
    assert (row.status, row.owner, row.lease_until) == ("cancelled", None, None)
    assert [
        event["status"] for event in await store.stored_events(run_id) if event["type"] == "run_end"
    ] == ["cancelled"]


async def test_one_renewal_the_store_never_answers_is_followed_at_once_by_the_next_so_the_worker_keeps_the_run() -> (
    None
):
    registry, graph, called, calls = _slow_items()

    class OneRenewalHangs(MemoryStore):
        """Never answers the first lease renewal, like one statement on a connection that went quiet."""

        hung = False

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if changes.keys() == {"owner", "lease_until"} and not self.hung:
                self.hung = True
                await AsyncioEvent().wait()
            return await super().update(run_id, rev, changes, event)

    store = OneRenewalHangs()
    worker, other = _worker(store, registry, lease=0.45), _worker(store, registry, lease=0.45)

    async with worker.serving(), other.serving():
        run_id = await _started(worker, graph, {"n": 40})
        ended = await store.ended(run_id)

    assert store.hung and (ended.status, sorted(calls)) == ("complete", list(range(40)))
    assert await _resume_calls(store, run_id) == 1


async def test_a_worker_whose_renewal_never_returns_stops_once_another_took_the_run_and_can_shut_down() -> (
    None
):
    registry, graph, called, calls = _slow_items()

    class RenewalHangs(MemoryStore):
        """Never answers the lease renewals of the worker that began the run, like a connection that went quiet."""

        of: str | None = None

        async def create(self, run: StoredRun) -> None:
            if self.of is None:
                self.of = run.owner  # the worker that begins the run
            await super().create(run)

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if changes.keys() == {"owner", "lease_until"} and self.rows[run_id].owner == self.of:
                await AsyncioEvent().wait()
            return await super().update(run_id, rev, changes, event)

    store = RenewalHangs()
    hung, other = (
        _worker(store, registry, lease=0.15, checkpoint_every=0.02),
        _worker(store, registry, lease=0.15, checkpoint_every=0.02),
    )

    async with asyncio.timeout(8):
        async with hung.serving():
            run_id = await _started(hung, graph, {"n": 40})
            async with other.serving():
                ended = await store.ended(run_id)
        # leaving ``hung.serving()`` waits for its resume call, which ends only once it learns it lost the run

    ends = [
        event["status"] for event in await store.stored_events(run_id) if event["type"] == "run_end"
    ]
    assert (ended.status, ends, ended.outputs) == (
        "complete",
        ["complete"],
        {"result": list(range(40))},
    )
    assert (
        len(calls) < 2 * 40
    )  # the resume call that lost the run stopped before it had called everything again


async def test_a_deploy_whose_last_checkpoint_the_store_fails_to_take_leaves_the_run_running_for_the_worker_that_takes_it() -> (
    None
):
    registry, graph, called, calls = _slow_items()

    class HandBackFails(MemoryStore):
        """Once ``armed``, raises on one checkpoint write.

        The test arms it as the worker shuts down, so the write that fails is the last checkpoint, written as the
        run is handed back.
        """

        armed = raised = False

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if self.armed and not self.raised and is_checkpoint(changes):
                self.raised = True
                raise ConnectionError("the store is down for one statement")
            return await super().update(run_id, rev, changes, event)

    store = HandBackFails()
    deployed, other = _worker(store, registry, lease=0.15), _worker(store, registry, lease=0.15)

    async with deployed.serving():
        run_id = await _started(deployed, graph, {"n": 40})
        owner = store.rows[run_id].owner
        await asyncio.to_thread(called.wait, 5)
        store.armed = True
    row = store.rows[run_id]
    assert store.raised and (row.status, row.owner) == ("running", owner)

    async with other.serving():
        ended = await store.ended(run_id)  # once the lease the deployed worker left ran out

    ends = [
        event["status"] for event in await store.stored_events(run_id) if event["type"] == "run_end"
    ]
    assert (ended.status, ended.cause, ends, ended.outputs) == (
        "complete",
        None,
        ["complete"],
        {"result": list(range(40))},
    )


async def test_a_run_created_as_a_worker_shuts_down_is_handed_back_before_the_worker_has_shut_down() -> (
    None
):
    registry, graph, called, _ = _slow_items()

    class CreatesAtHandBack(MemoryStore):
        """Starts a second run on the worker just as the worker hands its first run back."""

        late: str | None = None

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if self.late is None and changes.get("lease_until") == 0.0:
                self.late = await _started(worker, graph, {"n": 40})
            return await super().update(run_id, rev, changes, event)

    store = CreatesAtHandBack()
    worker = _worker(store, registry)

    async with worker.serving():
        await _started(worker, graph, {"n": 40})
        await asyncio.to_thread(called.wait, 5)

    assert store.late is not None
    late = store.rows[store.late]
    assert (late.status, late.owner, late.lease_until) == ("running", None, 0.0)


async def test_a_run_answered_while_its_last_resume_call_still_writes_its_end_is_handed_back_at_shutdown() -> (
    None
):
    registry, graph, gates, _ = gated()

    class AnswersItsEndLate(MemoryStore):
        """Writes a row at once, but returns from the write that ends the first resume call only when told to."""

        def __init__(self) -> None:
            super().__init__()
            self.end_written, self.answer_end = AsyncioEvent(), AsyncioEvent()

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            written = await super().update(run_id, rev, changes, event)
            if written and changes.get("owner", "kept") is None and not self.end_written.is_set():
                self.end_written.set()
                await self.answer_end.wait()
            return written

    store, errors = AnswersItsEndLate(), []
    asyncio.get_running_loop().set_exception_handler(lambda _, context: errors.append(context))
    worker = _worker(store, registry)
    gates["first"].set()
    async with worker.serving():
        run_id = await _started(worker, graph, {"csv": "a,b", "text": "x", "question": "y"})
        await store.end_written.wait()
        (waiting,) = (await worker.read(run_id, allows=EVERY_RUN)).waiting
        await worker.answer(run_id, {waiting.id: True}, allows=EVERY_RUN)
        store.answer_end.set()
        await asyncio.to_thread(gates["per_item_called"].wait, 5)
        asyncio.get_running_loop().call_later(0.1, gates["second"].set)
    row = store.rows[run_id]
    # The answered resume call is handed back like any other, though the first one's end came back after it began.
    assert (row.status, row.owner, row.lease_until) == ("running", None, 0.0)
    assert errors == []


@pytest.mark.parametrize(
    "fails", ["the read of the expired runs", "the claim of a run", "a row that can't be read"]
)
async def test_a_sweep_that_raises_is_logged_and_the_next_one_takes_the_run(
    fails: str, caplog: LogCaptureFixture
) -> None:
    registry, graph = _shout()

    class SweepFailsOnce(MemoryStore):
        raised = False

        async def expired(self, now: float) -> list[StoredRun]:
            if fails == "the read of the expired runs" and not self.raised:
                self.raised = True
                raise ConnectionError("the store is down for one statement")
            return await super().expired(now)

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if fails == "the claim of a run" and not self.raised:
                self.raised = True
                raise ConnectionError("the store is down for one statement")
            return await super().update(run_id, rev, changes, event)

    store = SweepFailsOnce()
    worker = _worker(store, registry, lease=0.15)
    left = left_running(
        "left", graph, Run(Graph.compile(graph, registry), {"text": "a"}), owner=None
    )
    if fails == "a row that can't be read":
        await store.create(dataclasses.replace(left, id="broken", state="{"))
    await store.create(left)

    async with worker.serving():
        ended = await store.ended("left")

    assert ended.outputs == {"result": "A"}
    logged = [
        record.exc_info is not None
        for record in caplog.records
        if record.name == "conductor_providers"
    ]
    assert logged and all(logged)


async def test_a_renewal_that_raises_is_logged_and_the_next_one_renews_the_lease(
    caplog: LogCaptureFixture,
) -> None:
    """The first renewal of the run's lease raises. The run's one node waits until the next renewal lands, so nothing
    rests on a clock. That renewal is written by the worker that holds the run, and moves the lease on past the one
    the run was claimed with. A sweep takes only a run whose lease is past, as the sweep tests show."""
    registry, renewed = NodeRegistry(), ThreadEvent()

    @registry.node("wait", title="Wait", description="Waits for the lease to be renewed.")
    def wait(text: str) -> str:
        assert renewed.wait(5)
        return text

    class RenewalFailsOnce(MemoryStore):
        def __init__(self) -> None:
            super().__init__()
            self.raised = False
            self.renewals: list[tuple[str | None, float | None]] = []

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if changes.keys() == {"owner", "lease_until"} and not self.raised:
                self.raised = True
                raise ConnectionError("the store is down for one statement")
            written = await super().update(run_id, rev, changes, event)
            if written and changes.keys() == {"owner", "lease_until"}:
                self.renewals.append((self.rows[run_id].owner, changes["lease_until"]))
                renewed.set()
            return written

    store = RenewalFailsOnce()
    worker = _worker(store, registry, lease=0.3)
    async with worker.serving():
        run_id = await _started(worker, make_graph(wait), {"text": "x"})
        claimed = store.rows[run_id]
        ended = await store.ended(run_id)

    (holder, renewed_until), *_ = store.renewals
    assert store.raised and ended.status == "complete"
    assert holder == claimed.owner and renewed_until > claimed.lease_until
    assert await _resume_calls(store, run_id) == 1
    logged = [
        record.exc_info is not None
        for record in caplog.records
        if record.name == "conductor_providers"
    ]
    assert logged and all(logged)


@pytest.mark.parametrize("ends", ["complete", "waiting"])
async def test_a_run_that_stopped_running_has_no_lease_so_no_sweep_takes_it_again(
    ends: str,
) -> None:
    registry = NodeRegistry()

    @registry.node("shout", title="Shout", description="For a test.")
    def shout(text: str) -> str:
        return text.upper()

    @registry.node("approve", title="Approve", description="For a test.", asks=True)
    def approve(text: str) -> bool:
        raise Ask("Go on?")

    store = MemoryStore()
    worker = _worker(store, registry, lease=0.3)  # a sweep each tenth of a second
    async with worker.serving():
        run_id = await _started(
            worker, make_graph(shout if ends == "complete" else approve), {"text": "a"}
        )
        assert (await store.ended(run_id)).status == ends

        row = store.rows[run_id]
        assert (row.owner, row.lease_until) == (None, None)
        assert await store.expired(time.time()) == []
        store.swept.clear()
        await store.swept.wait()
    assert store.rows[run_id] == row and await _resume_calls(store, run_id) == 1


async def test_a_run_whose_worker_died_is_taken_by_one_of_two_workers_and_finished_from_its_checkpoint() -> (
    None
):
    registry, graph, gates, calls = gated()
    for gate in gates.values():
        gate.set()
    run = Graph.compile(graph, registry).run_sync({"csv": "a,b", "text": "x", "question": "y"})
    checkpoint = run.answer({run.waiting[0].id: True})
    calls.clear()
    store = MemoryStore()
    one, other = _worker(store, registry), _worker(store, registry)
    await store.create(left_running("left", graph, checkpoint, owner="a-dead-worker"))

    async with one.serving(), other.serving():
        ended = await store.ended("left")

    assert ended.outputs == {"busy": "x", "per_item": ["a", "b"]}
    assert calls == ["a", "b"] and await _resume_calls(store, "left") == 1


async def test_a_worker_whose_run_another_took_stops_resuming_it_and_writes_nothing_more() -> None:
    registry, graph, gates, calls = gated()
    inputs = {"csv": "a,b", "text": "x", "question": "y"}
    store = MemoryStore()
    slow, taker = _worker(store, registry, lease=0.15), _worker(store, registry)

    async with slow.serving():  # leaving it waits for the resume call the slow worker still runs
        run_id = await _started(slow, graph, inputs)
        row = store.rows[run_id]
        assert await store.update(
            run_id, row.rev, {"lease_until": 0.0}
        )  # as if its lease had run out without being renewed
        async with taker.serving():
            taken = await store.until(run_id, lambda now: now.owner not in (None, row.owner))
            await asyncio.sleep(0.2)  # the slow worker's renewals would have landed by now
            assert store.rows[run_id] == taken
            gates["first"].set()
            ended = await store.ended(run_id)

    assert ended.status == "waiting" and await store.view(run_id) == ended
    assert [event["type"] for event in await store.stored_events(run_id)].count("run_end") == 1
    for gate in gates.values():
        gate.set()


async def test_a_call_on_a_run_by_id_names_its_run_filter_and_a_start_from_a_previous_run_does_too() -> (
    None
):
    """``allows=`` is required, so a host's own route can't skip the access check by leaving it out. ``create`` and
    ``estimate`` require it too, with or without a previous run, so no method has a rule of its own."""
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        await store.ended(run_id)

        with pytest.raises(TypeError):
            await worker.read(run_id)  # type: ignore[call-arg]
        for start in (worker.create, worker.estimate):
            with pytest.raises(TypeError, match="allows"):
                await start(graph, inputs, ANNA, previous=run_id)  # type: ignore[call-arg]
            with pytest.raises(TypeError, match="allows"):
                await start(graph, inputs, ANNA)  # type: ignore[call-arg]
        assert (await worker.read(run_id, allows=EVERY_RUN)).id == run_id


async def test_a_run_taken_over_whose_metadata_the_type_refuses_is_failed_once_with_its_run_end(
    caplog: LogCaptureFixture,
) -> None:
    """The sweep takes the run without reading its metadata, and the resume call fails it, as any call that raises."""
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    store = MemoryStore()
    left = left_running("bad", graph, Run(Graph.compile(graph, registry), inputs), owner="dead")
    await store.create(dataclasses.replace(left, metadata='{"user": 5}'))
    worker = Worker(store, nodes_for=lambda metadata: registry, poll=0.01, lease=0.15)

    async with worker.serving():
        # a reader's view reads the metadata too, so the row is read as the store has it
        row = await asyncio.wait_for(store.until("bad", lambda row: row.status != "running"), 5)
        await asyncio.sleep(0.3)  # two more sweeps, which must leave the failed run alone

    assert (row.status, store.state("bad")["cause"]["type"]) == ("failed", "raised_outside_a_node")
    assert [event["type"] for event in await store.stored_events("bad")] == ["run_end"]
    assert sum("bad" in record.getMessage() for record in caplog.records) == 1


class _Owner(BaseModel):
    model_config = ConfigDict(extra="ignore")
    user: str
    team: str = "none"


async def test_a_views_metadata_is_the_json_the_row_keeps_not_as_the_type_reads_it_now() -> None:
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    store = MemoryStore()
    worker = Worker(store, nodes_for=lambda metadata: registry, poll=0.01, metadata_type=_Owner)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs, _Owner(user="anna"))
        await store.ended(run_id)
        store.rows[run_id] = dataclasses.replace(
            store.rows[run_id], metadata='{"user": "anna", "legacy": 7}'
        )

        view = await worker.read(run_id, allows=EVERY_RUN)

    assert view.metadata == {"user": "anna", "legacy": 7}


async def test_a_held_run_that_stops_on_a_row_it_cant_read_logs_it_with_the_runs_id(
    caplog: LogCaptureFixture,
) -> None:
    """A row the worker can't read can't fail the run, since the failure would be written to that row. The held run
    stops, and the log says which run and why, rather than the task dying unseen."""
    registry, graph, gate, inputs, _ = asking()

    class Unreadable(MemoryStore):
        """Writes a ``state`` the worker can't read just before the write that ends the first resume call."""

        broken = False

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if not self.broken and event is not None:
                self.broken = True
                row = self.rows[run_id]
                self.rows[run_id] = dataclasses.replace(row, state="{}", rev=row.rev + 1)
            return await super().update(run_id, rev, changes, event)

    store = Unreadable()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        gate.set()
        async with asyncio.timeout(5):
            while not any("stopped resuming run" in record.message for record in caplog.records):
                await asyncio.sleep(0.01)

    assert any(
        f"the worker stopped resuming run {run_id}" in record.message and record.exc_info
        for record in caplog.records
    )


# -- a cap on the runs a worker resumes, a checkpoint after every call ----------------------------


def _waits_on(gate: ThreadEvent) -> tuple[NodeRegistry, GraphRecord]:
    """A graph of one node that waits on ``gate`` (at most 5 seconds) and returns its text."""
    registry = NodeRegistry()

    @registry.node("hold", title="Hold", description="For a test.")
    def hold(text: str) -> str:
        gate.wait(5)
        return text

    return registry, make_graph(hold)


async def test_two_workers_capped_at_one_run_each_share_three_due_runs_and_complete_them_all() -> (
    None
):
    registry, graph = _waits_on(gate := ThreadEvent())

    class CountsHeld(Door):
        """Keeps the most running runs the worker of this door held at once, after each of its writes."""

        most = 0

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            written = await super().update(run_id, rev, changes, event)
            held = [row for row in self.rows.values() if row.owner in self.owners]
            self.most = max(self.most, len(held))
            return written

    store = MemoryStore()
    doors = [CountsHeld(store), CountsHeld(store)]
    first, second = (_worker(door, registry, max_runs=1, lease=0.3) for door in doors)
    run_ids = ["a", "b", "c"]
    for run_id in run_ids:
        await store.create(first.writes.create(graph, {"text": run_id}, ANNA, run_id=run_id))
    async with first.serving(), second.serving():
        # each worker takes one, and the third waits for a slot
        await store.until(run_ids[0], lambda _: all(door.most for door in doors))
        gate.set()
        ended = [await store.ended(run_id) for run_id in run_ids]

    assert [(view.status, view.outputs) for view in ended] == [
        ("complete", {"result": text}) for text in ("a", "b", "c")
    ]
    assert [door.most for door in doors] == [1, 1]


async def test_a_worker_that_takes_a_run_again_while_its_first_resume_call_goes_on_keeps_the_answer_it_took() -> (
    None
):
    """The worker can't reach the store past its lease, and another worker takes the run until it waits. Then the first
    worker takes an answer, and so holds the run again. Its first resume call still waits for a node, and what it
    writes as that node returns must not land over the answered run."""
    registry = NodeRegistry()
    calls: list[str] = []
    slow_returns, after_started, after_returns = ThreadEvent(), ThreadEvent(), ThreadEvent()

    @registry.node("a_ask", title="Ask", description="For a test.", asks=True)
    def ask(question: str) -> bool:
        raise Ask("Go on?")

    @registry.node("b_slow", title="Slow", description="Waits on its first call alone.")
    def slow(text: str) -> str:
        calls.append("b_slow")
        if len(calls) == 1:
            slow_returns.wait(10)
        return text

    @registry.node("c_after", title="After", description="For a test.")
    def after(ok: bool, text: str) -> bool:
        after_started.set()
        after_returns.wait(10)
        return ok

    graph = make_graph(
        ask, slow, after, edges=[("a_ask.result", "c_after.ok"), ("b_slow.result", "c_after.text")]
    )
    store = MemoryStore()
    door = Door(store)
    first = _worker(door, registry, lease=0.3, checkpoint_every=0)
    second = _worker(store, registry, lease=0.3, checkpoint_every=0)

    async with first.serving():
        await store.swept.wait()  # so no sweep takes the run before its create does
        run_id = await _started(first, graph, {"question": "q", "text": "x"})
        await store.until(run_id, lambda row: '"a_ask~' in row.outcome)
        door.down = True
        async with second.serving():
            waiting = await store.ended(run_id)
        door.down = False
        await first.answer(run_id, {waiting.waiting[0].id: True}, allows=EVERY_RUN)
        await asyncio.to_thread(after_started.wait, 10)
        slow_returns.set()
        await asyncio.sleep(
            0.2
        )  # the first resume call takes the node's return in, and tries to write it
        after_returns.set()
        ended = await store.ended(run_id)

    assert (ended.status, ended.outputs, ended.refused) == ("complete", {"result": True}, {})
    assert calls == ["b_slow", "b_slow"] and len(door.owners) == 2


async def test_resume_on_a_full_worker_leaves_the_run_due_and_the_worker_takes_it_once_a_slot_frees() -> (
    None
):
    registry, graph = _waits_on(gate := ThreadEvent())
    store = MemoryStore()
    worker = _worker(store, registry, max_runs=1, lease=0.3)
    async with worker.serving():
        holding = await _started(worker, graph, {"text": "a"})
        waiting = await worker.create(graph, {"text": "b"}, ANNA, allows=EVERY_RUN)
        held = _worker(store, registry, hold_runs=True)
        stopped = await held.create(graph, {"text": "c"}, ANNA, allows=EVERY_RUN)
        row = store.rows[stopped.id]
        cause = Problem(type="item_limit", loc=("many",), msg="Too many items.")
        state = json.loads(row.state) | {"status": "stopped", "cause": cause.model_dump()}
        store.rows[stopped.id] = dataclasses.replace(row, status="stopped", state=json.dumps(state))

        # a running run is left as it is, and one that ended early is written running, held by no worker
        for run_id in (waiting.id, stopped.id):
            assert (await worker.resume(run_id, allows=EVERY_RUN)).status == "running"
            row = store.rows[run_id]
            assert (row.status, row.owner, row.lease_until) == ("running", None, 0.0)
            assert await _resume_calls(store, run_id) == 0

        gate.set()
        ended = [await store.ended(run_id) for run_id in (holding, waiting.id, stopped.id)]

    assert [view.status for view in ended] == ["complete"] * 3


async def test_two_runs_created_at_once_on_a_worker_with_one_free_slot_take_one_slot() -> None:
    registry, graph = _waits_on(gate := ThreadEvent())
    store = MemoryStore()
    worker = _worker(store, registry, max_runs=1)
    async with worker.serving():
        created = await asyncio.gather(
            *(_started(worker, graph, {"text": text}) for text in ("a", "b"))
        )
        owners = [store.rows[run_id].owner for run_id in created]
        gate.set()

    assert sorted(owner is None for owner in owners) == [False, True]


async def test_a_slot_that_frees_is_filled_at_once_rather_than_at_the_next_sweep() -> None:
    registry, graph = _waits_on(gate := ThreadEvent())
    store = MemoryStore()
    # a sweep every 3 seconds, so a run taken sooner was taken when the slot freed
    worker = _worker(store, registry, max_runs=1, lease=9.0)
    async with worker.serving():
        holding = await _started(worker, graph, {"text": "a"})
        queued = (await worker.create(graph, {"text": "b"}, ANNA, allows=EVERY_RUN)).id
        await store.swept.wait()
        gate.set()
        await store.ended(holding)
        freed = time.monotonic()
        await store.until(queued, lambda row: row.owner is not None or row.status != "running")
        taken_after = time.monotonic() - freed
        await store.ended(queued)

    assert taken_after < 1.0


async def test_a_full_worker_takes_the_run_whose_lease_ran_out_longest_ago_first() -> None:
    registry, graph = _waits_on(gate := ThreadEvent())
    gate.set()
    taken: list[str] = []

    class Order(MemoryStore):
        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if changes.get("owner") is not None and run_id not in taken:
                taken.append(run_id)
            return await super().update(run_id, rev, changes, event)

    store = Order()
    worker = _worker(store, registry, max_runs=1, lease=0.3)
    created = ["a", "b", "c"]
    for run_id in created:
        await store.create(worker.writes.create(graph, {"text": run_id}, ANNA, run_id=run_id))
    # the last run stored has waited longest
    for age, run_id in enumerate(reversed(created)):
        store.rows[run_id] = dataclasses.replace(store.rows[run_id], lease_until=float(age))
    async with worker.serving():
        for run_id in created:
            await store.ended(run_id)

    assert taken == created[::-1]


@pytest.mark.parametrize("hold_runs", [None, 1, "no"])
def test_a_hold_runs_that_is_not_true_or_false_is_refused_when_the_worker_is_made(
    hold_runs: object,
) -> None:
    """A setting that reads as ``None`` would otherwise start every run, with no word that the gate is off."""
    registry, _ = _shout()
    with pytest.raises(ValueError, match="hold_runs must be True or False"):
        _worker(MemoryStore(), registry, hold_runs=hold_runs)


@pytest.mark.parametrize("max_runs", [0, -1, True, 1.5])
def test_a_max_runs_that_is_not_a_whole_number_of_one_or_more_is_refused_when_the_worker_is_made(
    max_runs: object,
) -> None:
    registry, _ = _shout()
    with pytest.raises(ValueError, match="max_runs must be a whole number of 1 or more"):
        _worker(MemoryStore(), registry, max_runs=max_runs)


@pytest.mark.parametrize(
    ("setting", "value", "problem"),
    [
        ("max_items", 0, ("invalid_limit", "max_items")),
        ("checkpoint_every", -1, ("invalid_limit", "checkpoint_every")),
        ("checkpoint_every", True, ("invalid_limit", "checkpoint_every")),
        ("timeout", 0, ("invalid_limit", "timeout")),
        ("timeout", float("nan"), ("invalid_limit", "timeout")),
    ],
)
def test_a_limit_a_run_refuses_is_refused_when_the_worker_is_made(
    setting: str, value: object, problem: tuple[str, str]
) -> None:
    registry, _ = _shout()
    with pytest.raises(InvalidCallError) as refused:
        _worker(MemoryStore(), registry, **{setting: value})
    assert [(p.type, p.ctx["limit"]) for p in refused.value.problems] == [problem]


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("lease", 0),
        ("lease", -1.0),
        ("lease", float("inf")),
        ("poll", 0),
        ("poll", True),
        ("poll", float("nan")),
    ],
)
def test_a_lease_or_poll_that_is_not_seconds_above_zero_is_refused_when_the_worker_is_made(
    setting: str, value: object
) -> None:
    registry, _ = _shout()
    with pytest.raises(ValueError, match=f"{setting} must be a finite number of seconds above 0"):
        _worker(MemoryStore(), registry, **{setting: value})


def test_a_worker_takes_checkpoint_every_zero_and_no_timeout() -> None:
    registry, _ = _shout()
    _worker(MemoryStore(), registry, checkpoint_every=0, timeout=None, max_runs=None)


async def test_a_checkpoint_the_store_fails_to_write_stops_a_slow_node_at_once() -> None:
    registry, stops, slow_started, stopped_after = NodeRegistry(), [], ThreadEvent(), []

    @registry.node("many", title="Many", description="For a test.")
    def many(n: int) -> Series[int]:
        return list(range(n))

    @registry.node(
        "slow", title="Slow", description="Watches its stop event.", policy=Policy(concurrency=2)
    )
    def slow(i: int) -> int:
        if i == 0:
            # returns once item 1 runs, so the checkpoint after it fails while item 1 goes on
            slow_started.wait(5)
            return i
        slow_started.set()
        started = time.monotonic()
        while time.monotonic() - started < 3:
            if stops[-1].is_set():
                stopped_after.append(time.monotonic() - started)
                break
            time.sleep(0.01)
        return i

    class CheckpointsFail(MemoryStore):
        """Fails every checkpoint written once item 1 runs."""

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if is_checkpoint(changes) and slow_started.is_set():
                raise ConnectionError("the store is down")
            return await super().update(run_id, rev, changes, event)

    store = CheckpointsFail()
    worker = _worker(
        store,
        registry,
        checkpoint_every=0,
        context=lambda run_id, metadata, stop: nullcontext(stops.append(stop)),
    )
    async with worker.serving():
        await _started(worker, make_graph(many, slow, edges=[("many.result", "slow.i")]), {"n": 2})
        async with asyncio.timeout(5):
            while not stopped_after:
                await asyncio.sleep(0.01)

    assert stopped_after[0] < 1


class _SlowCheckpoints(MemoryStore):
    """Takes 10 milliseconds to write a checkpoint, and counts the checkpoints written.

    It lets other tasks run on each event added, as a store that talks to a database does.
    """

    checkpoints = 0

    async def add_event(self, run_id: str, owner: str, body: str) -> bool:
        await asyncio.sleep(0)
        return await super().add_event(run_id, owner, body)

    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        if is_checkpoint(changes):
            self.checkpoints += 1
            await asyncio.sleep(0.01)
        return await super().update(run_id, rev, changes, event)


async def test_checkpoint_every_zero_on_many_quick_calls_writes_the_newest_run_as_often_as_the_store_keeps_up() -> (
    None
):
    registry = NodeRegistry()

    @registry.node("split", title="Split", description="For a test.")
    def split(n: int) -> Series[int]:
        return list(range(n))

    @registry.node("double", title="Double", description="For a test.")
    def double(i: int) -> int:
        return i * 2

    store = _SlowCheckpoints()
    worker = _worker(store, registry, checkpoint_every=0)
    async with worker.serving():
        ended = await store.ended(await _started(worker, make_graph(split, double), {"n": 500}))

    assert (ended.status, ended.outputs) == ("complete", {"result": [i * 2 for i in range(500)]})
    assert 0 < store.checkpoints < 50


async def test_a_store_that_takes_the_whole_interval_to_write_a_checkpoint_is_not_asked_again_at_once(
    monkeypatch: MonkeyPatch,
) -> None:
    """The clock moves on by the interval during the first node call and during each write of a checkpoint. The calls
    after the first write take no time, so they bring no second one."""
    registry, clock, passed = NodeRegistry(), time.monotonic, [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock() + passed[0])
    written = ThreadEvent()

    @registry.node("split", title="Split", description="For a test.")
    def split(n: int) -> Series[int]:
        passed[0] += 60
        return list(range(n))

    @registry.node("double", title="Double", description="For a test.")
    def double(i: int) -> int:
        written.wait(5)
        return i * 2

    class TakesTheInterval(MemoryStore):
        checkpoints = 0

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if is_checkpoint(changes):
                self.checkpoints += 1
                passed[0] += 60
                written.set()
            return await super().update(run_id, rev, changes, event)

    store = TakesTheInterval()
    worker = _worker(store, registry, checkpoint_every=60)
    async with worker.serving():
        run_id = await _started(worker, make_graph(split, double), {"n": 20})
        while (view := await store.view(run_id)).status == "running":
            await asyncio.sleep(0.01)  # store.ended gives up by the clock this test moves

    assert (view.status, view.outputs) == ("complete", {"result": [i * 2 for i in range(20)]})
    assert store.checkpoints == 1


async def test_a_run_handed_back_with_checkpoint_every_zero_keeps_every_outcome_and_no_call_is_made_twice() -> (
    None
):
    registry, graph, called, calls = _slow_items()
    store = _SlowCheckpoints()
    deployed, other = (_worker(store, registry, checkpoint_every=0) for _ in range(2))

    async with deployed.serving():
        run_id = await _started(deployed, graph, {"n": 40})
        await asyncio.to_thread(called.wait, 5)
        await asyncio.sleep(0.1)
    # the last checkpoint written as the run was handed back is the newest: it has every call made
    handed_back = Run.from_json(store.rows[run_id].run, Graph.compile(graph, registry))
    made = len(calls)
    assert sum(r is not None for r in handed_back.results["slow"]["result"]) == made < 40

    async with other.serving():
        ended = await store.ended(run_id)

    assert (ended.status, ended.outputs) == ("complete", {"result": list(range(40))})
    assert sorted(calls) == list(range(40))


# -- answers and cancels that only write to the store ---------------------------------------------


async def test_an_answer_the_host_wrote_needs_no_serving_worker_and_a_resume_then_does_the_rest() -> (
    None
):
    """``writes.answer`` writes the waiting run running, held by no worker, and starts nothing, so a worker that never
    served gives it. The ``resume`` after, or the sweep, then ends the run as ``worker.answer`` would have."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        assert (await store.ended(run_id)).status == "waiting"

    never_served = _worker(store, registry)
    row = await store.commit(
        run_id, partial(never_served.writes.answer, answers={waiting_id: True})
    )
    assert (row.status, row.owner, row.lease_until) == ("running", None, 0.0)
    assert await _resume_calls(store, run_id) == 1

    resuming = _worker(store, registry)
    async with resuming.serving():
        await resuming.resume(run_id, allows=EVERY_RUN)
        ended = await store.ended(run_id)
    assert await _resume_calls(store, run_id) == 2
    assert (ended.status, ended.outputs) == ("complete", {"busy": "x", "after": True})


async def test_an_answer_stored_in_a_transaction_that_is_retried_resumes_the_run_once_and_only_after_the_commit() -> (
    None
):
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = _TransactionStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        assert (await store.ended(run_id)).status == "waiting"

        async def unit() -> str:
            await store.commit(run_id, partial(worker.writes.answer, answers={waiting_id: True}))
            return run_id

        await store.transaction(unit)
        assert store.rows[run_id].status == "running"
        await worker.resume(run_id, allows=EVERY_RUN)
        assert (await store.ended(run_id)).outputs == {"busy": "x", "after": True}
    assert await _resume_calls(store, run_id) == 2


@pytest.mark.parametrize("first", ["the cancel", "the claim"])
async def test_an_at_once_cancel_of_a_free_run_and_a_sweeps_claim_end_it_cancelled_whichever_lands_first(
    first: str,
) -> None:
    """A cancel and the sweep's claim are worked out from the same free row, at one ``rev``. A cancel that lands
    first ends the run, so the claim misses and nothing is resumed. A claim that lands first makes the cancel miss:
    worked out again from the row the claim wrote, it asks the worker that now holds the run to stop."""
    registry, graph, gate, inputs, _ = asking()
    gate.set()

    class CancelBesideTheClaim(MemoryStore):
        """Writes the cancel, worked out from the row the claim was worked out from, just before or after it."""

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            read = self.rows[run_id]
            claim = read.owner is None and changes.get("owner") is not None
            if not claim:
                return await super().update(run_id, rev, changes, event)
            cancel = worker.writes.cancel(read)
            assert cancel is not None
            if first == "the cancel":
                assert await super().update(run_id, cancel.rev, cancel.changes, cancel.event)
                return await super().update(run_id, rev, changes, event)
            claimed = await super().update(run_id, rev, changes, event)
            assert claimed and not self.apply(run_id, cancel)
            again = worker.writes.cancel(self.rows[run_id])
            assert again is not None and self.apply(run_id, again)
            return claimed

    store = CancelBesideTheClaim()
    worker = _worker(store, registry, lease=0.3)
    ready = Run(Graph.compile(graph, registry), inputs)
    await store.create(left_running("run", graph, ready, owner=None))

    async with worker.serving():
        cancelled = await store.ended("run")

    assert cancelled.status == "cancelled"
    assert await _resume_calls(store, "run") == (0 if first == "the cancel" else 1)


async def test_a_cancel_written_as_a_resume_call_ends_and_the_run_goes_on_stops_the_next_call_before_any_node() -> (
    None
):
    """The first call ends waiting and takes a queued answer, so the run goes on. A cancel sent to the holder lands
    just after that end write, before the next call starts. The next call still hears it: ``after_one``, which the
    answer lets run, is never called, and the run ends ``cancelled``."""
    registry, gate, calls = NodeRegistry(), ThreadEvent(), []

    @registry.node("a_one", title="One", description="For a test.", asks=True)
    def one(question: str) -> bool:
        raise Ask("One?")

    @registry.node("b_two", title="Two", description="For a test.", asks=True)
    def two(prompt: str) -> bool:
        raise Ask("Two?")

    # on a thread of its own, so the run checkpoints while it waits
    @registry.node(
        "z_busy", title="Busy", description="For a test.", policy=Policy(attempt_timeout=10.0)
    )
    def busy(text: str) -> str:
        gate.wait(5)
        return text

    @registry.node("after_one", title="After", description="For a test.")
    def after_one(ok: bool) -> bool:
        calls.append("after_one")
        return ok

    graph = make_graph(
        one,
        two,
        busy,
        after_one,
        edges=[("a_one.result", "after_one.ok")],
        outputs={"after": "after_one.result", "two": "b_two.result", "busy": "z_busy.result"},
    )
    inputs = {"question": "y", "prompt": "z", "text": "x"}
    gate.set()
    first = next(
        waiting.id
        for waiting in Graph.compile(graph, registry).run_sync(inputs).waiting
        if waiting.loc[0] == "a_one"
    )
    gate.clear()

    class CancelAfterTheEnd(MemoryStore):
        """Has the holder cancel the run right after the end write of a call that leaves it running."""

        cancelled = False

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            written = await super().update(run_id, rev, changes, event)
            goes_on = written and event is not None and changes.get("status") == "running"
            if goes_on and not self.cancelled:
                self.cancelled = True
                assert (await worker.cancel(run_id, allows=EVERY_RUN)).status == "running"
            return written

    store = CancelAfterTheEnd()
    worker = _worker(store, registry, lease=30.0, checkpoint_every=0)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        await store.until(
            run_id, lambda row: len(RunOutcome.model_validate_json(row.outcome).waiting) == 2
        )
        await worker.answer(run_id, {first: True}, allows=EVERY_RUN)
        gate.set()
        ended = await store.ended(run_id)

    assert store.cancelled and (ended.status, calls) == ("cancelled", [])


async def test_a_cancel_the_host_wrote_is_heard_at_once_on_a_resume_sent_to_the_worker_that_holds_the_run() -> (
    None
):
    """The run's node waits for its stop event. A host writes the cancel in a transaction of its own, and sends the
    ``resume`` after its commit to the worker that holds the run. That worker's resume call hears the cancel then: the
    node stops, and no node is called after it."""
    graph = stopping()
    store = MemoryStore()
    # a long lease, so no renewal is what hears it
    worker = _worker(store, graph.registry, context=stoppable, lease=60.0)
    async with worker.serving():
        run_id = await _started(
            worker, graph.graph, {"question": "y", "text": "x", "seconds": 60.0}
        )
        await asyncio.to_thread(graph.started.wait, 60)
        await store.commit(run_id, worker.writes.cancel)
        assert (await worker.resume(run_id, allows=EVERY_RUN)).status == "running"
        assert await asyncio.to_thread(graph.returned.wait, 5)
        assert (await store.ended(run_id)).status == "cancelled"
    assert graph.seen == [True]


class _OneStaleRead(MemoryStore):
    """A ``MemoryStore`` whose next ``get`` gives ``stale``, once it is set: a row as it was some writes ago, as a
    read replica that lags gives it."""

    stale: StoredRun | None = None

    async def get(self, run_id: str) -> StoredRun | None:
        stale, self.stale = self.stale, None
        return stale if stale is not None else await super().get(run_id)


async def test_a_resume_that_reads_a_decline_an_earlier_resume_call_was_refused_leaves_the_current_call_going() -> (
    None
):
    """A decline under an id that is out of date stops the first resume call, and the run refuses it and goes on in a
    second. A ``resume`` whose read of the row is older than the end of the first still shows the decline, and leaves
    the second going."""
    registry, calls = NodeRegistry(), []
    started = {"b_work": ThreadEvent(), "c_work": ThreadEvent()}
    gates = {"b_work": ThreadEvent(), "c_work": ThreadEvent()}

    @registry.node("a_ask", title="Ask", description="For a test.", asks=True)
    def ask(question: str) -> bool:
        raise Ask("Go on?")

    def work(name: str) -> Any:
        @registry.node(name, title=name, description="Fails as the run is made, and then waits.")
        def one_call(text: str) -> str:
            calls.append(name)
            if len(calls) == 1:
                raise NodeError("The service is down.", type="service_down")
            started[name].set()
            gates[name].wait(5)
            return text

        return one_call

    @registry.node("d_after", title="After", description="For a test.")
    def after(text: str) -> str:
        return text

    graph = make_graph(
        ask,
        work("b_work"),
        work("c_work"),
        after,
        edges=[("b_work.result", "c_work.text"), ("c_work.result", "d_after.text")],
        outputs={"ok": "a_ask.result", "text": "d_after.result"},
    )
    begun = Graph.compile(graph, registry).run_sync({"question": "q", "text": "x"})
    stale = begun.waiting[0].model_copy(update={"id": "a_ask~00000000"})
    outcome = RunOutcome(waiting=[stale], outputs=None)
    store = _OneStaleRead()
    worker = _worker(store, registry)
    await store.create(
        dataclasses.replace(
            left_running("run", graph, begun, owner="a-dead-worker"),
            outcome=outcome.model_dump_json(),
        )
    )
    async with worker.serving():
        await asyncio.to_thread(started["b_work"].wait, 5)
        await worker.decline("run", stale.id, allows=EVERY_RUN)
        with_the_decline = store.rows["run"]
        gates["b_work"].set()
        await asyncio.to_thread(started["c_work"].wait, 5)

        store.stale = with_the_decline
        assert (await worker.resume("run", allows=EVERY_RUN)).status == "running"
        gates["c_work"].set()
        ended = await store.ended("run")

    assert (ended.status, list(ended.refused)) == ("waiting", [stale.id])
    assert calls == ["b_work", "b_work", "c_work"]
    assert await _resume_calls(store, "run") == 2  # the one the decline stopped, and the next


async def test_a_cancel_whose_checkpoint_the_store_takes_and_whose_end_it_loses_ends_the_run_when_it_is_taken_over() -> (
    None
):
    """The worker saves the run as it stopped before it writes the end. When it dies between the two, the row says
    ``running`` with the cancel asked, and the worker that takes the run over ends it ``cancelled``."""
    registry, graph, gate, inputs, _ = asking()

    class LosesTheEnd(MemoryStore):
        lost = False

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if not self.lost and changes.get("status") == "cancelled":
                self.lost = True
                raise ConnectionError("the database went away")
            return await super().update(run_id, rev, changes, event)

    store = LosesTheEnd()
    worker = _worker(store, registry, lease=0.3)
    async with worker.serving():
        run_id = await _started(worker, graph, inputs)
        await worker.cancel(run_id, allows=EVERY_RUN)
        gate.set()
        ended = await store.ended(run_id)
    assert store.lost and ended.status == "cancelled"


async def test_a_worker_that_dies_after_it_stopped_a_call_for_a_decline_leaves_a_run_the_next_worker_declines() -> (
    None
):
    """A decline of a question that waits stops the resume call. A node is on a thread then, so the call saves a
    checkpoint before that node returns, and the worker dies. The saved run is one going on, never a cancelled one, so
    the worker that takes it over gives it the decline, and it ends ``declined``."""
    registry, started, gate = NodeRegistry(), ThreadEvent(), ThreadEvent()

    @registry.node("approve", title="Approve", description="For a test.", asks=True)
    def approve(question: str) -> bool:
        raise Ask("Go on?")

    @registry.node(
        "busy", title="Busy", description="For a test.", policy=Policy(attempt_timeout=10.0)
    )
    def busy(text: str) -> str:
        started.set()
        gate.wait(5)
        return text

    saved: list[Any] = []

    class DiesOnceStopped(MemoryStore):
        """Takes the checkpoint the stopped call makes, and fails the first save after the node returns."""

        declined = died = False

        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if self.declined and not self.died and "run" in changes:
                saved.append(json.loads(changes["run"])["ended_early"])
                if gate.is_set():
                    self.died = True
                    raise ConnectionError("the database went away")
            return await super().update(run_id, rev, changes, event)

    store = DiesOnceStopped()
    worker = _worker(store, registry, lease=0.3, checkpoint_every=0)
    graph = make_graph(
        approve, busy, edges=[], outputs={"ok": "approve.result", "text": "busy.result"}
    )
    async with worker.serving():
        run_id = await _started(worker, graph, {"question": "y", "text": "x"})
        await asyncio.to_thread(started.wait, 5)
        listed = await store.until(run_id, lambda row: bool(json.loads(row.outcome)["waiting"]))
        (waiting,) = json.loads(listed.outcome)["waiting"]
        store.declined = True
        await worker.decline(run_id, waiting["id"], allows=EVERY_RUN)
        await store.until(run_id, lambda row: bool(saved))
        gate.set()
        ended = await store.ended(run_id)

    assert store.died and not any(saved)  # no saved run says it ended
    assert (ended.status, ended.refused) == ("declined", {})


async def test_a_call_that_fails_as_its_worker_shuts_down_is_made_again_by_the_next_worker() -> (
    None
):
    """What a node uses may close as the worker shuts down, so a call that fails then doesn't fail its run. The run is
    handed back without the call, and the worker that takes it makes the call again."""
    registry, started, gate, calls = NodeRegistry(), ThreadEvent(), ThreadEvent(), []

    @registry.node("fetch", title="Fetch", description="Fails the first time, once its gate opens.")
    def fetch(url: str) -> str:
        calls.append(url)
        started.set()
        if len(calls) == 1:
            gate.wait(5)
            raise NodeError("The connection was closed.", type="closed")
        return url.upper()

    store = MemoryStore()
    deployed, other = _worker(store, registry), _worker(store, registry)
    async with deployed.serving():
        run_id = await _started(deployed, make_graph(fetch), {"url": "a"})
        await asyncio.to_thread(started.wait, 5)
        asyncio.get_running_loop().call_later(0.1, gate.set)
    assert (store.rows[run_id].status, store.rows[run_id].owner) == ("running", None)

    async with other.serving():
        ended = await store.ended(run_id)
    assert (ended.outputs, calls) == ({"result": "A"}, ["a", "a"])


async def test_an_answer_queued_before_its_question_is_asked_is_kept_across_a_shutdown_and_taken_once_it_is_asked() -> (
    None
):
    """No question waits as the first worker shuts down, so a run given its queue then would refuse the answer. The
    queue stays in the row, and the next worker's resume call asks the question and takes the answer."""
    registry, started, gate = NodeRegistry(), ThreadEvent(), ThreadEvent()

    @registry.node("draft", title="Draft", description="For a test.")
    def draft(text: str) -> str:
        started.set()
        gate.wait(5)
        return text

    @registry.node("approve", title="Approve", description="For a test.", asks=True)
    def approve(text: str) -> bool:
        raise Ask("Send it?")

    graph = make_graph(draft, approve, edges=[("draft.result", "approve.text")])
    gate.set()
    (waiting,) = Graph.compile(graph, registry).run_sync({"text": "x"}).waiting
    gate.clear()
    started.clear()
    store = MemoryStore()
    worker = _worker(store, registry)
    async with worker.serving():
        run_id = await _started(worker, graph, {"text": "x"})
        await asyncio.to_thread(started.wait, 5)
        await worker.answer(run_id, {waiting.id: True}, allows=EVERY_RUN)
        asyncio.get_running_loop().call_later(0.1, gate.set)
    handed_back_run = await store.view(run_id)
    assert (handed_back_run.status, handed_back_run.waiting, handed_back_run.refused) == (
        "running",
        [],
        {},
    )

    async with _worker(store, registry).serving():
        ended = await store.ended(run_id)
    assert (ended.status, ended.outputs, ended.refused) == ("complete", {"result": True}, {})


async def test_of_calls_that_all_stop_for_a_cancel_the_events_tell_of_one_failure() -> None:
    registry, running = NodeRegistry(context_type=Stoppable), Barrier(4)

    @registry.node("three", title="Three", description="For a test.")
    def three(n: int) -> Series[int]:
        return list(range(n))

    @registry.node("wait", title="Wait", description="For a test.", policy=Policy(concurrency=3))
    def wait(ctx: Context[Stoppable], i: int) -> int:
        running.wait(5)
        ctx.stop.wait(5)
        raise NodeError("Stopped.", type="stopped")

    store = MemoryStore()
    worker: Worker[Any, Any] = Worker(store, nodes_for=lambda metadata: registry, context=stoppable)
    async with worker.serving():
        run_id = await _started(
            worker, make_graph(three, wait, edges=[("three.result", "wait.i")]), {"n": 3}
        )
        await asyncio.to_thread(running.wait, 5)
        await worker.cancel(run_id, allows=EVERY_RUN)
        ended = await store.ended(run_id)

    types = [event["type"] for event in await store.stored_events(run_id)]
    assert (ended.status, types.count("node_failed")) == ("cancelled", 1)


async def test_a_call_that_always_times_out_is_made_again_after_each_shutdown_and_fails_the_run_on_a_worker_that_stays(
    caplog: LogCaptureFixture,
) -> None:
    """No shutdown fails a run, so each worker that shuts down during the call leaves it for the next. Each says so, in
    a warning with the run's id and in the run's events. The first worker that stays up until the call times out ends
    the run ``failed``."""
    registry, release, calls = NodeRegistry(), ThreadEvent(), []

    @registry.node(
        "slow", title="Slow", description="For a test.", policy=Policy(attempt_timeout=0.4)
    )
    def slow(text: str) -> str:
        calls.append(text)
        release.wait(10)
        return text

    store = MemoryStore()
    run_id = "run"
    writes = _worker(store, registry).writes
    await store.create(writes.create(make_graph(slow), {"text": "x"}, ANNA, run_id=run_id))
    try:
        for shutdowns in (1, 2):
            async with _worker(store, registry).serving():
                async with asyncio.timeout(5):
                    while len(calls) < shutdowns:
                        await asyncio.sleep(0.01)
            assert (store.rows[run_id].status, store.rows[run_id].owner) == ("running", None)
        async with _worker(store, registry).serving():
            ended = await store.ended(run_id)
    finally:
        release.set()

    assert ended.cause is not None
    assert (ended.status, ended.cause.type, calls) == ("failed", "timeout", ["x"] * 3)
    failures = [e for e in await store.stored_events(run_id) if e["type"] == "node_failed"]
    assert [event["cause"]["type"] for event in failures] == ["timeout"] * 3
    warnings = [
        record
        for record in caplog.records
        if "failed as the worker shut down" in record.getMessage()
    ]
    assert [getattr(record, "run_id") for record in warnings] == [run_id] * 2


# -- the host's functions, off the event loop -----------------------------------------------------


async def test_nodes_for_is_called_on_threads_and_context_on_the_event_loop() -> None:
    """A host's ``nodes_for`` may read a database, so the worker calls it on threads: when it stores, estimates, answers
    and resumes a run. Its ``context`` may open a session that is tied to the loop, so it is entered and left there."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    loop_thread = threading.get_ident()
    threads: list[tuple[str, int]] = []

    def nodes_for(metadata: object) -> NodeRegistry[Any]:
        threads.append(("nodes_for", threading.get_ident()))
        return registry

    @asynccontextmanager
    async def context(run_id: str, metadata: object, stop: ThreadEvent) -> AsyncIterator[None]:
        threads.append(("context", threading.get_ident()))
        yield
        threads.append(("context left", threading.get_ident()))

    store = MemoryStore()
    worker: Worker[Any, Any] = Worker(store, nodes_for=nodes_for, context=context)
    async with worker.serving():
        await worker.estimate(graph, inputs, ANNA, allows=EVERY_RUN)
        run_id = await _started(worker, graph, inputs)
        assert (await store.ended(run_id)).status == "waiting"
        await worker.answer(run_id, {waiting_id: True}, allows=EVERY_RUN)
        assert (await store.ended(run_id)).status == "complete"

    assert {name for name, _ in threads} == {"nodes_for", "context", "context left"}
    assert {name for name, thread in threads if thread == loop_thread} == {
        "context",
        "context left",
    }
    assert ("nodes_for", loop_thread) not in threads


# -- the run's id, for the host -------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _Traced:
    """A run's context that carries the id of the run, as a host's tracing would."""

    run_id: str


async def test_the_context_is_given_the_runs_id_which_every_node_call_sees_and_an_estimate_asks_for_no_context() -> (
    None
):
    """The host's ``context`` is given the run's id, and ``current_run_id`` gives it there and in every node call,
    whether the node is called on the run's own thread or on a pool thread. An estimate is no stored run, and calls no node
    that takes a context: ``context`` isn't called, and ``current_run_id`` is ``None`` in its calls, as it is in the
    code that calls the worker."""
    registry: NodeRegistry[_Traced] = NodeRegistry(context_type=_Traced)
    seen: list[tuple[str, str | None]] = []

    def traced(run_id: str, metadata: object, stop: ThreadEvent) -> nullcontext[_Traced]:
        seen.extend([("context", run_id), ("in context", current_run_id())])
        return nullcontext(_Traced(run_id))

    @registry.node("with_context", title="With context", description="For a test.")
    def with_context(ctx: Context[_Traced], text: str) -> str:
        seen.extend([("its context", ctx.run_id), ("in order", current_run_id())])
        return text

    @registry.node(
        "on_threads",
        title="On threads",
        description="For a test.",
        policy=Policy(concurrency=2, costs_nothing=True),
    )
    def on_threads(word: str) -> str:
        seen.append(("on threads", current_run_id()))
        return word

    graph = make_graph(
        with_context,
        on_threads,
        edges=[],
        outputs={"with_context": "with_context.result", "on_threads": "on_threads.result"},
    )
    store = MemoryStore()
    worker = _worker(store, registry, context=traced)
    async with worker.serving():
        await worker.estimate(graph, {"text": "x", "word": "y"}, ANNA, allows=EVERY_RUN)
        estimated, seen[:] = list(seen), []
        run_id = await _started(worker, graph, {"text": "x", "word": "y"})
        assert (await store.ended(run_id)).status == "complete"

    assert estimated == [("on threads", None)]
    assert sorted(seen) == [
        ("context", run_id),
        ("in context", run_id),
        ("in order", run_id),
        ("its context", run_id),
        ("on threads", run_id),
    ]
    assert current_run_id() is None


async def test_a_handler_with_the_run_id_filter_gets_the_run_id_on_conductors_and_the_workers_records(
    caplog: LogCaptureFixture,
) -> None:
    """A node that raises is logged on conductor's logger, from the run's thread, and the run's failed resume call on
    the worker's. A handler with ``run_id_filter`` gets both with the run's id as ``record.run_id``; a record made
    outside a resume call gets ``None``. The worker adds no filter of its own to any logger."""
    registry, store = NodeRegistry(), MemoryStore()

    @registry.node("breaks", title="Breaks", description="For a test.")
    def breaks(text: str) -> str:
        raise RuntimeError("the model's service is down")

    shout_registry, shout_graph = _shout()
    caplog.set_level(logging.ERROR)
    caplog.handler.addFilter(run_id_filter)
    worker = _worker(store, registry)
    failing = _worker(store, shout_registry, context=_context_raises)
    async with worker.serving(), failing.serving():
        await store.swept.wait()  # so no sweep takes the run before its create does
        broken = await _started(worker, make_graph(breaks), {"text": "x"})
        assert (await store.ended(broken)).status == "failed"
        raised = await _started(failing, shout_graph, {"text": "x"})
        assert (await store.ended(raised)).status == "failed"

    logging.getLogger("my_nodes").error("outside any run")

    by_logger = {(record.name, getattr(record, "run_id", "missing")) for record in caplog.records}
    assert ("conductor", broken) in by_logger
    assert ("conductor_providers", raised) in by_logger
    assert ("my_nodes", None) in by_logger
    assert logging.getLogger("conductor").filters == []
    assert logging.getLogger("conductor_providers").filters == []


# -- nodes that are an async def ------------------------------------------------------------------


@dataclasses.dataclass
class _Session:
    """What a host opens for each resume call, tied to the loop it was made on."""

    loop: AbstractEventLoop
    steps: list[str] = dataclasses.field(default_factory=list)


def _with_sessions(*nodes: Callable[..., Any]) -> tuple[MemoryStore, Any, GraphRecord, list[Any]]:
    """A store, a worker that opens a ``_Session`` for each resume call, a graph of ``nodes`` in a line, and the
    sessions opened."""
    registry: NodeRegistry[_Session] = NodeRegistry(context_type=_Session)
    declared = [
        registry.node(function.__name__, title="Step", description="For a test.")(function)
        for function in nodes
    ]
    sessions: list[_Session] = []

    @asynccontextmanager
    async def session(run_id: str, metadata: object, stop: ThreadEvent) -> AsyncIterator[_Session]:
        sessions.append(_Session(asyncio.get_running_loop(), [f"opened for {run_id}"]))
        opened = sessions[-1]
        yield opened
        opened.steps.append("closed")

    store = MemoryStore()
    return store, _worker(store, registry, context=session), make_graph(*declared), sessions


async def test_an_async_node_uses_the_session_the_host_opened_for_its_resume_call() -> None:
    async def lookup(ctx: Context[_Session], text: str) -> str:
        assert asyncio.get_running_loop() is ctx.loop
        ctx.steps.append(f"asked by {current_run_id()}")
        return text.upper()

    store, worker, graph, sessions = _with_sessions(lookup)
    async with worker.serving():
        run_ids = [await _started(worker, graph, {"text": text}) for text in "ab"]
        outputs = [(await store.ended(run_id)).outputs for run_id in run_ids]

    assert outputs == [{"result": "A"}, {"result": "B"}]
    assert sorted(session.steps for session in sessions) == sorted(
        [f"opened for {run_id}", f"asked by {run_id}", "closed"] for run_id in run_ids
    )


async def _waits(ctx: _Session, started: AsyncioEvent) -> None:
    """Goes on until it is cancelled, and uses the session to clean up."""
    started.set()
    try:
        await asyncio.sleep(60)
    finally:
        await asyncio.sleep(0)
        ctx.steps.append("cleaned up")


async def test_a_cancel_of_a_run_cancels_its_async_call_before_the_session_closes() -> None:
    started = AsyncioEvent()

    async def quick(text: str) -> str:
        return text.upper()

    async def slow(ctx: Context[_Session], text: str) -> str:
        await _waits(ctx, started)
        return text

    store, worker, graph, sessions = _with_sessions(quick, slow)
    async with worker.serving():
        run_id = await _started(worker, graph, {"text": "a"})
        await started.wait()
        await worker.cancel(run_id, allows=EVERY_RUN)
        ended = await store.ended(run_id)
        loaded = await worker.load(run_id, allows=EVERY_RUN)

    assert ended.status == "cancelled"
    assert loaded.results["quick"] == {"result": "A"}
    assert sessions[0].steps[1:] == ["cleaned up", "closed"]
    assert [event["type"] for event in await store.stored_events(run_id)].count("node_failed") == 0


async def test_a_worker_that_shuts_down_waits_for_an_async_call_and_keeps_what_it_gave() -> None:
    started, may_return = AsyncioEvent(), AsyncioEvent()

    async def slow(ctx: Context[_Session], text: str) -> str:
        started.set()
        await may_return.wait()
        return text.upper()

    async def after(text: str) -> str:
        return f"{text}!"

    store, worker, graph, _ = _with_sessions(slow, after)
    async with worker.serving():
        run_id = await _started(worker, graph, {"text": "a"})
        await started.wait()
        asyncio.get_running_loop().call_soon(may_return.set)

    left = await worker.load(run_id, allows=EVERY_RUN)
    assert (left.results["slow"], left.results["after"]) == ({"result": "A"}, {"result": None})


async def test_a_context_that_raises_as_it_closes_fails_the_run_outside_a_node() -> None:
    @asynccontextmanager
    async def cant_commit(*_: object) -> AsyncIterator[None]:
        yield
        raise ConnectionError("the commit failed")

    registry, graph = _shout()
    store = MemoryStore()
    worker = _worker(store, registry, context=cant_commit)
    async with worker.serving():
        failed = await store.ended(await _started(worker, graph, {"text": "a"}))

    assert failed.cause is not None
    assert (failed.status, failed.cause.type, failed.cause.ctx) == (
        "failed",
        "raised_outside_a_node",
        {"error": "ConnectionError"},
    )


async def test_a_context_that_raises_as_it_closes_loses_no_call_the_run_made() -> None:
    called: list[str] = []
    closing: list[Exception] = [ConnectionError("the commit failed")]

    @asynccontextmanager
    async def fails_once(*_: object) -> AsyncIterator[None]:
        yield
        if closing:
            raise closing.pop()

    registry, store = NodeRegistry(), MemoryStore()

    @registry.node("paid")
    async def paid(text: str) -> str:
        called.append(text)
        return text.upper()

    worker = _worker(store, registry, context=fails_once)
    async with worker.serving():
        run_id = await _started(worker, make_graph(paid), {"text": "a"})
        failed = await store.ended(run_id)
        assert failed.status == "failed"
        kept = await worker.load(run_id, allows=EVERY_RUN)
        assert kept.results["paid"] == {"result": "A"}
        await worker.resume(run_id, allows=EVERY_RUN)
        await store.until(run_id, lambda row: row.status == "complete")
        ended = await store.view(run_id)

    assert (ended.outputs, called) == ({"result": "A"}, ["a"])


async def test_an_outage_of_the_store_never_fails_the_run_though_the_context_raises_too(
    caplog: LogCaptureFixture,
) -> None:
    class Outage(MemoryStore):
        async def add_event(self, *_: object) -> bool:
            raise OSError("the database is gone")

    @asynccontextmanager
    async def cant_close(*_: object) -> AsyncIterator[None]:
        try:
            yield
        finally:
            closed.set()
            raise ConnectionError("so is its session")

    registry, graph = _shout()
    store, closed = Outage(), AsyncioEvent()
    worker = _worker(store, registry, context=cant_close)
    async with worker.serving():
        run_id = await _started(worker, graph, {"text": "a"})
        await closed.wait()

    assert store.rows[run_id].status == "running", (
        "a worker goes on with it once its lease runs out"
    )
    assert "the store raised while run" in caplog.text and "so is its session" in caplog.text


async def test_a_context_that_isnt_a_context_manager_is_told_what_to_write(
    caplog: LogCaptureFixture,
) -> None:
    registry, graph = _shout()
    store = MemoryStore()
    worker = _worker(store, registry, context=lambda run_id, metadata, stop: "a session")
    async with worker.serving():
        failed = await store.ended(await _started(worker, graph, {"text": "a"}))

    assert failed.cause is not None
    assert failed.cause.ctx == {"error": "TypeError"}
    assert "asynccontextmanager above it, or return contextlib.nullcontext(" in caplog.text


async def test_a_context_that_swallows_what_is_raised_inside_it_hides_no_failure() -> None:
    @asynccontextmanager
    async def swallows(*_: object) -> AsyncIterator[str]:
        try:
            yield "not the class the registry names"
        except Exception:
            pass

    registry, store = NodeRegistry(context_type=_Session), MemoryStore()

    @registry.node("shout", title="Shout", description="For a test.")
    def shout(ctx: Context[_Session], text: str) -> str:
        return text

    worker = _worker(store, registry, context=swallows)
    async with worker.serving():
        failed = await store.ended(await _started(worker, make_graph(shout), {"text": "a"}))

    assert failed.cause is not None
    assert (failed.status, failed.cause.type) == ("failed", "invalid_context")
