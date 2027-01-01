"""``check_run_store``, one test that your ``RunStore`` does what the worker relies on, and ``resume_here``, which
runs a stored run to rest inside a test.

Put one test like this in your suite, on an empty database of the test's own::

    from conductor_providers.testing import check_run_store

    async def test_run_store():
        assert await check_run_store(PostgresRunStore(test_database_url)) == []

The check writes runs and events through the store's six methods and reads them back. Each fault it finds is one
plain message that starts with the method at fault, such as ``"update: wrote at rev 1 while the run was at rev 2;
write only while the run is at the rev given"``. The runs it writes stay in the database, so don't point a serving
worker at the same one.

Each run's id is one the worker would make, a UUID as 32 hex digits, and each row and event is one the worker
writes. So a store that reads a run's ``outcome`` as a ``RunOutcome`` passes. A store keyed by a UUID column passes
when it gives each id back as it was written, in the 32-hex form, such as ``UUID(value).hex`` in Python or
``replace(id::text, '-', '')`` in SQL. A plain cast to text, ``str(UUID)`` or ``uuid::text``, gives the hyphenated
form, which fails.

``resume_here(worker, run_id)`` resumes a run in the test's own task, on the worker's store, until the run stops
running. So a test whose store never commits, such as one inside a savepoint, can run a run end to end.

A host that applies ``worker.writes``' ``RunWrite``s itself, in its own transaction, checks that too, with the
function it applies them with::

    from conductor_providers.testing import check_run_writes

    async def test_run_writes():
        assert await check_run_writes(PostgresRunStore(test_database_url), apply_run_write) == []
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from conductor import CallCount, Graph, NodeRegistry, Run, make_graph
from conductor.events import NodeComplete, RunEnd, RunStart
from pydantic import BaseModel, ValidationError
from pydantic_core import to_json

from conductor_providers.state import (
    RunState,
    RunView,
    outcome_of,
)
from conductor_providers.store import (
    ANY_WORKER,
    HELD,
    RunChanges,
    RunStore,
    RunWrite,
    StoredRun,
    StoreFailedError,
    guarded,
    new_run_id,
    refuse_an_update_without_an_event,
    run_write,
)
from conductor_providers.worker import Worker

__all__ = ["check_run_store", "check_run_writes", "resume_here"]

#: How many updates at one ``rev`` the check sends at once, as several workers that claim one run at the same moment do.
_AT_ONCE = 8

#: How many times it sends them, so a store that sometimes lets two through is very likely caught.
_ROUNDS = 5

#: The columns that hold JSON. They are compared as the JSON values they read back as, so a ``jsonb`` column passes.
_JSON_COLUMNS = frozenset({"graph", "metadata", "run", "state", "outcome"})


#: The registry of the one node the checks' runs call, ``echo``.
_ECHO = NodeRegistry()


@_ECHO.node("echo", title="Echo", description="Gives its text back.")
def _echo(text: str) -> str:
    return text


#: The graph the checks' runs are of, one ``echo`` node, so each row they write is one conductor itself writes.
_GRAPH = Graph.compile(make_graph(_echo), _ECHO)


def _echoing(text: str) -> Run[Any]:
    """A new run of ``_GRAPH`` on ``text``, which its saved form keeps, so a large text makes a large ``run``."""
    return _GRAPH.with_inputs({"text": text})


#: A ``run_start`` event, as a run's stream writes it.
_RUN_START = RunStart(at=datetime.now(UTC), waiting=()).model_dump_json()

#: A ``run_end`` event of a run that completed, as a run's stream writes it.
_RUN_END = RunEnd(at=datetime.now(UTC), status="complete").model_dump_json()


def _node_complete(node: str) -> str:
    """The ``node_complete`` event of ``node``'s one call, as a run's stream writes it."""
    count = CallCount(finished=1, waiting=0, skipped=0, none_input=0, known=1, total=1)
    return NodeComplete(
        at=datetime.now(UTC), loc=(node,), count=count, seconds=0.25
    ).model_dump_json()


#: What the row of a check's run takes once a cancel ends it at once, as ``HostWrites.cancel`` writes one no worker holds.
_CANCELLED = RunState.new(_echoing("").progress).cancelled_at_once(None, "{}")


def _cancel(rev: int) -> RunWrite:
    """The write, at ``rev``, that ends a check's run cancelled at once, with its ``run_end``, as
    ``HostWrites.cancel`` writes a run no worker holds."""
    return run_write(rev, state=_CANCELLED.state, outcome=_CANCELLED.outcome)


def _new_run(
    metadata: _Metadata,
    *,
    owner: str | None,
    lease_until: float | None,
    text: str = "",
) -> StoredRun:
    """A new run on ``text``, its columns as the worker writes them, under an id the worker would give it.

    Args:
        metadata: Its metadata.
        owner: The worker that holds it.
        lease_until: Until when the owner's lease holds.
        text: The run's input.
    """
    run = _echoing(text)
    state = RunState.new(run.progress)
    written = run_write(
        0,
        state=state,
        run=run.to_json(),
        outcome=outcome_of(run, state.status),
        lease=(owner, lease_until),
    )
    return StoredRun(
        id=new_run_id(),
        graph=_GRAPH.record.model_dump_json(),
        metadata=metadata.written,
        rev=0,
        **written.changes,
    )


def _as_json_value(text: str) -> str:
    """The JSON value ``text`` reads as, written one fixed way (keys sorted, no spaces); text that isn't JSON as itself.

    So ``'{"b": 1, "a": 2.0}'`` and the same object read back from a ``jsonb`` column both give ``'{"a":2.0,"b":1}'``.
    A column a store lost comes back as ``None``, whatever ``StoredRun`` says, and is given back too.
    """
    try:
        return json.dumps(json.loads(text), sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        return text


@dataclasses.dataclass(frozen=True)
class _Metadata:
    """The metadata the check creates its runs with, and how it tells whether a store gave it back.

    Attributes:
        given: What the host gave ``check_run_store``.
        written: It as JSON, by alias: what ``create`` is given.
    """

    given: object
    written: str

    @classmethod
    def of(cls, metadata: object) -> _Metadata:
        """The metadata a check was given, ``None`` for ``{"user": "Zoë"}``, with its JSON written by alias."""
        given = {"user": "Zoë"} if metadata is None else metadata
        return cls(given, to_json(given, by_alias=True).decode())

    def kept_in(self, text: str) -> bool:
        """Whether ``text``, the metadata a store gave back, is what ``create`` was given.

        A model is compared as the model reads ``text`` back, so a store may give it in any form the model reads
        as the same value. Anything else is compared as the JSON value ``text`` reads as.
        """
        if isinstance(self.given, BaseModel):
            try:
                return type(self.given).model_validate_json(text) == self.given
            except ValidationError:
                return False
        return _as_json_value(text) == _as_json_value(self.written)


def _columns_not_kept(found: StoredRun, written: StoredRun, metadata: _Metadata) -> list[str]:
    """The columns of ``found`` that differ from ``written``, in the order ``StoredRun`` declares them.

    Metadata is kept when it is what ``create`` was given, as ``_Metadata`` compares it, or the same JSON value as
    ``written``'s: the update check's runs are as ``get`` gave them after ``create``, so a fault of ``create`` is
    not blamed on ``update`` too.
    """

    def kept(name: str) -> bool:
        if name == "metadata" and metadata.kept_in(found.metadata):
            return True
        if name in _JSON_COLUMNS:
            return _as_json_value(getattr(found, name)) == _as_json_value(getattr(written, name))
        return bool(getattr(found, name) == getattr(written, name))

    return [field.name for field in dataclasses.fields(StoredRun) if not kept(field.name)]


def _as_events(given: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Events with each body as the JSON value it reads as."""
    return [(number, _as_json_value(body)) for number, body in given]


def _not_kept(gave: str, columns: list[str]) -> str:
    """The message for a run read back with ``columns`` not as written.

    Args:
        gave: Who gave it, after the method at fault, such as ``"update: get gave"`` or ``"expired: gave"``.
        columns: The columns not as written.
    """
    return (
        f"{gave} a run whose {', '.join(columns)} are not what was written; keep every column as written, and a "
        "column an update doesn't give as it was (metadata may be built from columns of your own, if it reads back "
        "as the same JSON value create was given), and add one to rev on each update"
    )


async def _read_back(
    store: RunStore, written: StoredRun, method: str, metadata: _Metadata
) -> str | None:
    """What is wrong with the run ``get`` gives back for ``written``; ``None`` when it is the run as written.

    Args:
        store: The store.
        written: The run as ``method`` just wrote it.
        method: ``create`` or ``update``.
        metadata: The metadata ``written`` was created with.
    """
    found = await guarded("get", store.get(written.id))
    if found is None:
        return f"{method}: get gave None for the run just written; read from the database that create and update write to"
    if columns := _columns_not_kept(found, written, metadata):
        return _not_kept(f"{method}: get gave", columns)
    return None


async def _sent_at_once(calls: list[Awaitable[bool]], sent: str, loses: str) -> list[bool] | str:
    """What each call gives, sent at once from tasks of their own, as workers acting on one run send them.

    The ``rev`` and the owner already decide which call wins. A store that raises for one of them, as one connection
    used from two tasks or a SERIALIZABLE transaction does, leaves the worker a ``StoreFailedError`` and the run
    waiting for its lease.

    Args:
        calls: The calls, each through ``guarded``, not yet awaited.
        sent: What was sent, for the message, such as ``"8 updates at one rev"``.
        loses: What the store gives the calls that lose, for the message.

    Returns:
        What each call gave, in order; or, when one raised, the message for it.
    """
    given = await asyncio.gather(*calls, return_exceptions=True)
    for answer in given:
        if isinstance(answer, StoreFailedError):
            return (
                f"{answer.method}: raised {type(answer.error).__name__}: {answer.error} when {sent} were sent at "
                "once; take calls at once, as a serving worker makes them, through a pool of connections or one "
                "connection behind a lock, and run each method as one statement at READ COMMITTED (or your "
                "database's default where it has none, as SQLite's), not inside a SERIALIZABLE transaction, giving "
                f"False to {loses}"
            )
    return [bool(answer) for answer in given]


async def _created_runs_are_kept(store: RunStore, metadata: _Metadata) -> list[str]:
    """A run with a large text that isn't ASCII, an owner and a lease reads back as written, and so does one with
    neither. An id no run has reads as ``None``."""
    held = _new_run(
        metadata, owner="worker-a", lease_until=time.time() + 3600.25, text="é" * 500_000
    )
    found = []
    for run in (held, _new_run(metadata, owner=None, lease_until=None)):
        await guarded("create", store.create(run))
        found.append(await _read_back(store, run, "create", metadata))
    if await guarded("get", store.get(new_run_id())) is not None:
        found.append(
            "get: gave a run for an id no run has; give None when there is no run by the id"
        )
    return [fault for fault in found if fault is not None]


async def _updates_are_compared_and_set(store: RunStore, metadata: _Metadata) -> list[str]:
    """``update`` writes every column it is given, at the run's ``rev``, and moves the ``rev`` on by one. It leaves the
    other columns and the other runs alone, such as the ``outcome`` at a checkpoint that gives none, and refuses an
    older ``rev``. Of several updates sent at once at one ``rev``, from tasks of their own, it lets exactly one through,
    and raises for none."""
    created = [_new_run(metadata, owner="worker-a", lease_until=12.5) for _ in range(2)]
    for each in created:
        await guarded("create", store.create(each))
    # each as get gives it, so a column create didn't keep is the check of create's to report
    read = [await guarded("get", store.get(each.id)) for each in created]
    run, beside = [found or each for found, each in zip(read, created, strict=True)]
    checkpoint, ended = _echoing("ö").resume_sync(), _echoing("ü" * 200_000)
    # each write as a function of the rev it is made at
    writes: tuple[Callable[[int], RunWrite], ...] = (
        # a checkpoint where nothing new waits: the row keeps its outcome
        lambda rev: run_write(
            rev, state=RunState.new(checkpoint.progress), run=checkpoint.to_json()
        ),
        # a run a cancel ends, as the worker writes it, with its run_end
        lambda rev: run_write(
            rev, state=_CANCELLED.state, run=ended.to_json(), outcome=_CANCELLED.outcome
        ),
        lambda rev: run_write(rev, lease=("worker-b", 7.75)),
    )
    not_written = (
        "update: gave False for a run at the rev it was given; write the changes and give True while the run is at "
        "the rev given"
    )
    for make in writes:
        write = make(run.rev)
        if not await guarded("update", store.update(run.id, write.rev, write.changes, write.event)):
            return [not_written]
        run = dataclasses.replace(run, **write.changes, rev=run.rev + 1)
        if fault := await _read_back(store, run, "update", metadata) or await _read_back(
            store, beside, "update", metadata
        ):
            return [fault]
    if await guarded("update", store.update(run.id, run.rev - 1, {"owner": "worker-c"})):
        return [
            f"update: wrote at rev {run.rev - 1} while the run was at rev {run.rev}; write only while the run is "
            "at the rev given, and give False otherwise"
        ]
    if fault := await _read_back(store, run, "update", metadata):
        return [fault]
    for _ in range(_ROUNDS):
        claims: list[RunChanges] = [{"owner": f"worker-{number}"} for number in range(_AT_ONCE)]
        written = await _sent_at_once(
            [guarded("update", store.update(run.id, run.rev, claim)) for claim in claims],
            f"{_AT_ONCE} updates at one rev",
            "the updates that lose",
        )
        if isinstance(written, str):
            return [written]
        if not any(written):
            return [not_written]
        if sum(written) > 1:
            return [
                f"update: {sum(written)} of {_AT_ONCE} updates at one rev, sent at once, were written; check the "
                "rev and write in one statement, so that only one is"
            ]
        winner = next(claim for claim, won in zip(claims, written, strict=True) if won)
        run = dataclasses.replace(run, **winner, rev=run.rev + 1)
    return []


async def _expired_gives_the_runs_whose_lease_ran_out(
    store: RunStore, metadata: _Metadata
) -> list[str]:
    """Of four runs, ``expired`` gives the one whose lease ran out and the one no worker holds, created as ``create``
    creates it (``0.0``), each whole, as written. It gives neither the one whose lease holds nor the one that isn't
    running. Runs that aren't the check's own are ignored."""
    now = time.time()
    due = {
        now - 60: _new_run(metadata, owner="worker-a", lease_until=now - 60),
        0.0: _new_run(metadata, owner=None, lease_until=0.0),
    }
    held_until = now + 60
    held, not_running = (
        _new_run(metadata, owner="worker-a", lease_until=held_until),
        _new_run(metadata, owner=None, lease_until=None),
    )
    for run in (*due.values(), held, not_running):
        await guarded("create", store.create(run))
    given = {run.id: run for run in await guarded("expired", store.expired(now))}
    found = [
        f"expired: left out a run whose lease_until, {lease}, is before now; give every run whose lease_until is "
        "before the time given"
        for lease, run in due.items()
        if run.id not in given
    ]
    late = due[now - 60]
    if late.id in given and (columns := _columns_not_kept(given[late.id], late, metadata)):
        found.append(_not_kept("expired: gave", columns))
    if held.id in given:
        found.append(
            f"expired: gave a run whose lease_until, {held_until}, is not before now; give only the runs whose "
            "lease_until is before the time given"
        )
    if not_running.id in given:
        found.append(
            "expired: gave a run with no lease_until: one that isn't running, or a held one; never give a run that "
            "has no lease_until"
        )
    return found


async def _events_are_numbered_and_kept_for_the_owner(
    store: RunStore, metadata: _Metadata
) -> list[str]:
    """The run's owner adds events, numbered from ``0`` for each run, and ``events`` gives those above a number, in
    order. A worker that doesn't hold the run gets ``False`` and adds nothing: on a run another worker holds, once
    the run has a new owner, and on a run that isn't running, which has no owner."""
    other, run = (
        _new_run(metadata, owner=owner, lease_until=None) for owner in ("worker-b", "worker-a")
    )
    held = _new_run(metadata, owner=None, lease_until=None)
    for each in (other, run, held):
        await guarded("create", store.create(each))
    # held, then cancelled, as a cancel ends it: no owner, and its run_end
    stopped = _cancel(held.rev)
    if not await guarded(
        "update", store.update(held.id, stopped.rev, stopped.changes, stopped.event)
    ):
        return []  # the check of update reports it
    bodies = [_RUN_START, _node_complete("ü"), _RUN_END]
    added = [await guarded("add_event", store.add_event(other.id, "worker-b", bodies[0]))]
    added += [
        await guarded("add_event", store.add_event(run.id, "worker-a", body)) for body in bodies
    ]
    if not all(added):
        return [
            "add_event: gave False for the run's owner; add the event and give True while the owner given is the "
            "run's owner"
        ]
    for after in (-1, 0, 2):
        given = await guarded("events", store.events(run.id, after))
        if _as_events(given) != _as_events(list(enumerate(bodies))[after + 1 :]):
            numbers = ", ".join(str(number) for number, _ in given)
            return [
                f"events: events(run_id, {after}) gave the events numbered [{numbers}]; give each event numbered "
                "above after, in order, as it was added"
            ]
    if not await guarded("update", store.update(run.id, run.rev, {"owner": "worker-b"})):
        return []  # the check of update reports it
    by_another = (
        "add_event: added an event for a worker that doesn't hold the run; add one only while the owner given is "
        "the run's owner"
    )
    # by worker-a, which holds none of them now
    for not_held in (run, other, held):
        if await guarded("add_event", store.add_event(not_held.id, "worker-a", _RUN_END)):
            return [by_another]
    if _as_events(await guarded("events", store.events(run.id, -1))) != _as_events(
        list(enumerate(bodies))
    ):
        return [by_another]
    return []


async def _the_owner_and_a_worker_that_lost_the_run_add_at_once(
    store: RunStore, metadata: _Metadata
) -> list[str]:
    """The run's owner and a worker whose lease ran out add an event at once, from tasks of their own, as they do
    while a run is taken over. Exactly the owner's lands, numbered next, and neither raises."""
    run = _new_run(metadata, owner="worker-b", lease_until=time.time() + 60)
    await guarded("create", store.create(run))
    bodies = []
    for number in range(_ROUNDS):
        body = _node_complete(f"n{number}")
        added = await _sent_at_once(
            [
                guarded("add_event", store.add_event(run.id, "worker-a", _RUN_END)),
                guarded("add_event", store.add_event(run.id, "worker-b", body)),
            ],
            "add_event by the run's owner and by a worker that lost it",
            "the worker that doesn't hold the run",
        )
        if isinstance(added, str):
            return [added]
        if added != [False, True]:
            return []  # the check of add_event reports it
        bodies.append(body)
    if _as_events(await guarded("events", store.events(run.id, -1))) != _as_events(
        list(enumerate(bodies))
    ):
        return [
            "add_event: events added at once by the run's owner and by a worker that lost it are not the owner's "
            "alone, numbered from 0; check the owner and number the event in one statement"
        ]
    return []


async def _an_update_with_an_event_writes_both_or_neither(
    store: RunStore, metadata: _Metadata
) -> list[str]:
    """An ``update`` with an event appends it, numbered after the run's last, exactly when the row is written: at the
    run's ``rev``, on a row with no owner, as the worker writes a run's end. At an older ``rev`` it writes neither."""
    run = _new_run(metadata, owner="worker-a", lease_until=time.time() + 60)
    await guarded("create", store.create(run))
    if not await guarded("add_event", store.add_event(run.id, "worker-a", _RUN_START)):
        return []  # the check of add_event reports it
    unheld: RunChanges = {"owner": None, "lease_until": None}
    if not await guarded("update", store.update(run.id, run.rev, unheld)) or await guarded(
        "update", store.update(run.id, run.rev, unheld)
    ):
        return []  # the check of update reports it
    stop = _cancel(run.rev + 1)
    assert stop.event is not None, "a write that stops a run carries its run_end"
    if not await guarded("update", store.update(run.id, stop.rev, stop.changes, stop.event)):
        return [
            "update: gave False for an update with an event at the run's rev; write the changes, append the event "
            "and give True while the run is at the rev given"
        ]
    if _as_events(await guarded("events", store.events(run.id, -1))) != _as_events(
        [(0, _RUN_START), (1, stop.event)]
    ):
        return [
            "update: an update with an event, at the run's rev, did not append the event numbered after the run's "
            "last; append it in the same statement or transaction as the write, whatever the row's owner"
        ]
    await guarded(
        "update", store.update(run.id, stop.rev, stop.changes, stop.event)
    )  # again, at an old rev
    if len(await guarded("events", store.events(run.id, -1))) != 2:
        return [
            "update: appended the event of an update that was not written; append it only when the write lands, "
            "in the same statement or transaction"
        ]
    return []


async def check_run_store(store: RunStore, *, metadata: object = None) -> list[str]:
    """Every way ``store`` differs from what the worker relies on, as plain messages.

    It checks that a run reads back as written, from ``get`` and from ``expired``, that ``update`` writes only at the
    ``rev`` it is given (and lets one of several sent at once through), that ``expired`` gives exactly the runs whose
    lease ran out, that ``add_event`` and ``events`` number a run's events and add them only for its owner, and that an
    ``update`` with an event writes both or neither. A method that raises is reported once, at that method, since the
    worker reads an exception from the store as an outage. That includes a call that loses a race, such as one of
    several updates at one ``rev``: give it ``False``, as one statement at READ COMMITTED gives it. The check sends
    calls at once, as a serving worker does, so run it on a store as you serve with it. A store on one connection,
    such as one in a savepoint, raises then; it suits ``resume_here`` instead.

    Args:
        store: Your store, on a database of its own. The runs the check writes stay there.
        metadata: The metadata the check creates its runs with, as you give it to ``Worker.create``, such as a
            pydantic model of yours; ``None`` for ``{"user": "Zoë"}``. Give your own when your store keeps metadata
            in columns of its own, so that ``create`` can write it there. It is written by alias. What ``get`` and
            ``expired`` give back is compared as a model reads it back, ``type(metadata).model_validate_json``, when
            it is a pydantic model, and else as the JSON value it reads as.

    Returns:
        One message per fault, each starting with the method at fault; empty when the store does all the worker
        relies on.

    Raises:
        TypeError: The store's ``update`` can't be given ``event`` as its fourth argument, so the check can't call
            it as the worker does; the message says how to add it.
    """
    refuse_an_update_without_an_event(store)
    written = _Metadata.of(metadata)
    found: list[str] = []
    for check in (
        _created_runs_are_kept,
        _updates_are_compared_and_set,
        _expired_gives_the_runs_whose_lease_ran_out,
        _events_are_numbered_and_kept_for_the_owner,
        _the_owner_and_a_worker_that_lost_the_run_add_at_once,
        _an_update_with_an_event_writes_both_or_neither,
    ):
        try:
            faults = await check(store, written)
        except StoreFailedError as failed:
            faults = [
                f"{failed.method}: raised {type(failed.error).__name__}: {failed.error}; answer None or False for "
                "what isn't so, and raise only when the database fails"
            ]
        found += [fault for fault in dict.fromkeys(faults) if fault not in found]
    return found


async def resume_here(worker: Worker[Any, Any], run_id: str) -> RunView:
    """Resume a run in this task, as a sweep of a serving worker would, and return it once it stops running.

    The run is taken as the sweep takes it: only when ``expired`` gives it, its lease run out, as the writes of
    ``worker.writes`` leave a run they start. Then it is resumed through the worker's own resume path, with no
    background task, no sweep and no lease renewed, on the worker's store. So the row ends as a serving worker leaves
    it, and a store that never commits, such as one inside a savepoint of the test's own, can run a run end to end.
    The worker need not serve::

        await store.create(worker.writes.create(graph, inputs, metadata, run_id="r1"))
        waiting = await resume_here(worker, "r1")
        write = worker.writes.answer(await store.get("r1"), {waiting.waiting[0].id: True})
        await store.update("r1", write.rev, write.changes, write.event)
        assert (await resume_here(worker, "r1")).status == "complete"

    A run that isn't running is given back as it is. The worker's ``max_runs`` caps only the runs it resumes in the
    background, so it never stops this.

    Args:
        worker: The worker, on the store to run the run on.
        run_id: The run's id.

    Returns:
        The run as a reader sees it once it stops running.

    Raises:
        InvalidCallError: No run has the id (``unknown_run``).
        RuntimeError: The run is held, stored under ``hold_runs`` and not admitted. Or it is still running: a
            worker whose lease holds has it, or it was handed back since the worker left ``serving()``.
        StoreFailedError: A method of the store raised.
    """
    await worker._resume_here(run_id)
    view = await worker.read(run_id, allows=lambda metadata: True)
    if not view.admitted:
        raise RuntimeError(
            f"run {run_id} is held: admit it first, by applying worker.writes.admit(row); resume_here takes no held "
            "run, as no sweep does"
        )
    if view.status == "running":
        raise RuntimeError(
            f"run {run_id} is still running: a worker whose lease holds has it, or it was handed back as its "
            "worker left serving(); resume_here takes only a run whose lease ran out, as the sweep does"
        )
    return view


async def _applied(
    apply: Callable[[str, RunWrite], bool | Awaitable[bool]], run_id: str, write: RunWrite
) -> bool:
    """What ``apply(run_id, write)`` gives, called on a thread and awaited if it gives an awaitable, or
    ``StoreFailedError`` for ``apply`` when it raises."""
    try:
        written = await asyncio.to_thread(apply, run_id, write)
        if inspect.isawaitable(written):
            written = await written
    except Exception as error:
        raise StoreFailedError("apply", error) from error
    return bool(written)


async def _writes_land_at_the_rows_rev(
    store: RunStore, apply: Callable[[str, RunWrite], bool | Awaitable[bool]], metadata: _Metadata
) -> list[str]:
    """A write at the row's ``rev`` writes every column it changes, ``None`` and ``0.0`` included, and moves ``rev``
    one on; it leaves the other columns alone. A write at an older ``rev`` writes nothing and gives ``False``."""
    created = _new_run(metadata, owner="worker-a", lease_until=12.5)
    await guarded("create", store.create(created))
    # as get gives it, so a column create didn't keep is check_run_store's to report
    run = await guarded("get", store.get(created.id)) or created
    held = _echoing("é" * 100_000)
    # each write as a function of the rev it is made at
    writes: tuple[Callable[[int], RunWrite], ...] = (
        # a run written held: no owner and no lease at all
        lambda rev: run_write(
            rev, state=RunState.new(held.progress), run=held.to_json(), lease=HELD
        ),
        # an admit: a lease already out
        lambda rev: run_write(rev, lease=ANY_WORKER),
    )
    for make in writes:
        write = make(run.rev)
        if not await _applied(apply, run.id, write):
            return [
                "apply: gave False for a write at the run's rev; write the changes, move rev one on and give True "
                "while the run is at the write's rev"
            ]
        run = dataclasses.replace(run, **write.changes, rev=run.rev + 1)
        if fault := await _read_back(store, run, "apply", metadata):
            return [fault]
    if await _applied(apply, run.id, RunWrite(run.rev - 1, {"owner": "worker-c"}, None)):
        return [
            f"apply: wrote at rev {run.rev - 1} while the run was at rev {run.rev}; write only while the run is at "
            "the write's rev (UPDATE ... WHERE id = ? AND rev = ?), and give False otherwise"
        ]
    if fault := await _read_back(store, run, "apply", metadata):
        return [fault]
    for _ in range(_ROUNDS):
        claims = [
            RunWrite(run.rev, {"lease_until": float(number)}, None) for number in range(_AT_ONCE)
        ]
        written = await _sent_at_once(
            [_applied(apply, run.id, claim) for claim in claims],
            f"{_AT_ONCE} writes at one rev",
            "the writes that lose",
        )
        if isinstance(written, str):
            return [written]
        if sum(written) != 1:
            return [
                f"apply: {sum(written)} of {_AT_ONCE} writes at one rev, applied at once, were written; check the "
                "rev and write in one statement, so that exactly one is"
            ]
        winner = next(claim for claim, won in zip(claims, written, strict=True) if won)
        run = dataclasses.replace(run, **winner.changes, rev=run.rev + 1)
    return []


async def _an_event_lands_with_its_write(
    store: RunStore, apply: Callable[[str, RunWrite], bool | Awaitable[bool]], metadata: _Metadata
) -> list[str]:
    """A write with an event appends it, numbered after the run's last, exactly when the row is written, as a cancel
    of a run no worker holds ends it with its ``run_end``. A write at an older ``rev`` appends nothing."""
    run = _new_run(metadata, owner="worker-a", lease_until=time.time() + 60)
    await guarded("create", store.create(run))
    if not await guarded("add_event", store.add_event(run.id, "worker-a", _RUN_START)):
        return []  # check_run_store reports it
    stop = _cancel(run.rev)
    assert stop.event is not None, "a write that stops a run carries its run_end"
    if not await _applied(apply, run.id, stop):
        return [
            "apply: gave False for a write with an event at the run's rev; write the changes, insert the event and "
            "give True while the run is at the write's rev"
        ]
    if _as_events(await guarded("events", store.events(run.id, -1))) != _as_events(
        [(0, _RUN_START), (1, stop.event)]
    ):
        return [
            "apply: a write with an event, at the run's rev, did not append the event numbered after the run's "
            "last; insert it in the same transaction as the row, numbered as add_event numbers one"
        ]
    await _applied(apply, run.id, stop)  # again, at a rev the row has moved on from
    if len(await guarded("events", store.events(run.id, -1))) != 2:
        return [
            "apply: appended the event of a write that was not written; insert it only when the row is written, "
            "in the same transaction"
        ]
    return []


async def check_run_writes(
    store: RunStore,
    apply: Callable[[str, RunWrite], bool | Awaitable[bool]],
    *,
    metadata: object = None,
) -> list[str]:
    """Every way ``apply``, how you apply a ``RunWrite`` in your own transaction, differs from what the worker relies
    on, as plain messages.

    It checks that a write lands only at the ``rev`` it was worked out from, and of several sent at once, exactly
    one; that it writes every column it changes, ``None`` included, and moves ``rev`` one on; and that its event is
    appended exactly when the row is written. ``check_run_store`` checks the store itself.

    Args:
        store: The store on the same table, which the check creates its runs with and reads them back from. The
            runs it writes stay there.
        apply: Applies ``write`` to the row of ``run_id`` in a transaction of its own, and gives whether the row was
            written: ``apply(run_id, write) -> bool``. It may be sync, as a host's own transactions are, or async.
            A sync one is called on a thread, several at once, so give it a connection of its own on each call.
            Give ``False`` for a write that loses a race: the check applies at READ COMMITTED (or your database's
            default), where a write at a stale ``rev`` takes no row; a serialization failure it raises is a fault
            here, though in a SERIALIZABLE transaction of your own it is yours to retry.
        metadata: The metadata the check creates its runs with, as ``check_run_store`` takes it.

    Returns:
        One message per fault, each starting with ``apply`` or the store method at fault; empty when ``apply`` does
        all the worker relies on.
    """
    written = _Metadata.of(metadata)
    found: list[str] = []
    for check in (_writes_land_at_the_rows_rev, _an_event_lands_with_its_write):
        try:
            faults = await check(store, apply, written)
        except StoreFailedError as failed:
            faults = [
                f"{failed.method}: raised {type(failed.error).__name__}: {failed.error}; give False for a write "
                "that no row takes, and raise only when the database fails"
            ]
        found += [fault for fault in faults if fault not in found]
    return found
