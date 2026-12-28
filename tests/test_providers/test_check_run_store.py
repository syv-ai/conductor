"""Tests of ``check_run_store``, the test a host runs on its own ``RunStore``.

The stores in this suite pass it. Each broken store below has one kind of fault, and the check gives one message for
it that names the method at fault.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import sys
from collections.abc import Callable, Mapping
from functools import wraps
from pathlib import Path
from types import ModuleType
from typing import Any
from uuid import UUID

import pytest
from conductor import GraphRecord, NodeRegistry
from conductor.events import Event
from conductor_providers import RunChanges, RunOutcome, RunWrite, StoredRun, Worker
from conductor_providers.testing import check_run_store, check_run_writes, resume_here
from pydantic import BaseModel, Field, TypeAdapter
from pytest import MonkeyPatch

from tests.test_providers.in_memory import MemoryStore, asking

PAGE = Path(__file__).parents[2] / "docs" / "runs-in-your-database.md"


async def test_the_store_in_memory_does_all_the_worker_relies_on() -> None:
    assert await check_run_store(MemoryStore()) == []


async def test_every_write_the_checks_end_a_run_with_carries_the_outcome_the_worker_writes_with_it() -> (
    None
):
    """A store or applier that can't take an ``outcome`` beside a ``run_end`` is met by the check, not by a run."""
    ends: list[RunChanges] = []

    class Recording(MemoryStore):
        async def update(
            self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
        ) -> bool:
            if event is not None:
                ends.append(changes)
            return await super().update(run_id, rev, changes, event)

    store = Recording()
    assert await check_run_store(store) == []
    assert (
        await check_run_writes(
            store, lambda run_id, write: store.update(run_id, write.rev, write.changes, write.event)
        )
        == []
    )
    assert ends and all("outcome" in changes for changes in ends)


def _store_section(monkeypatch: MonkeyPatch) -> ModuleType:
    """The Python of the page's section on writing a store, run as one module."""
    text = PAGE.read_text()
    section = text[text.index("## Writing a store") : text.index("## One table")]
    page = ModuleType("runs_in_your_database")
    monkeypatch.setitem(sys.modules, page.__name__, page)
    exec(
        compile(
            "\n".join(re.findall(r"```python\n(.*?)```", section, re.S)),
            "runs in your own database: a store",
            "exec",
        ),
        page.__dict__,
    )  # noqa: S102
    return page


async def test_the_pages_test_of_its_sqlite_store_passes(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    await _store_section(monkeypatch).test_run_store(tmp_path)


async def _waiting_on_the_pages_store(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> tuple[Any, Worker[Any, Any], str, str]:
    """The page's ``WaitingSinceStore`` with one run on it that waits on one question.

    Returns:
        The store, the worker, the run's id and the question's waiting id.
    """
    store = _store_section(monkeypatch).WaitingSinceStore(str(tmp_path / "waiting.db"))
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    worker: Worker[Any, Any] = Worker(store, nodes_for=lambda metadata: registry)
    await store.create(worker.writes.create(graph, inputs, {"user": "anna"}, run_id="run"))
    await resume_here(worker, "run")
    return store, worker, "run", waiting_id


async def _write_outcome(store: Any, run_id: str, outcome: RunOutcome) -> None:
    """Writes ``outcome`` to the run, as the worker writes one when the run stops."""
    await store.update(
        run_id, (await store.get(run_id)).rev, {"outcome": outcome.model_dump_json()}
    )


async def test_the_pages_store_notes_each_waiting_call_once_and_an_answered_one_drops_out(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    store, worker, run_id, waiting_id = await _waiting_on_the_pages_store(monkeypatch, tmp_path)

    assert await store.sql("SELECT run_id, call FROM waiting_since") == [
        (run_id, waiting_id.split("~")[0])
    ]
    assert await store.overdue(0) == [(run_id, waiting_id)]
    assert await store.overdue(3600) == []

    write = worker.writes.answer(await store.get(run_id), {waiting_id: True})
    assert write is not None and await store.update(run_id, write.rev, write.changes, write.event)
    await resume_here(worker, run_id)
    assert await store.overdue(0) == []


async def test_the_pages_store_keeps_the_time_of_a_question_listed_again_after_a_run_that_couldnt_be_loaded(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    """A resume call that can't load the run writes an outcome with nothing waiting, and the question waits again
    once the run loads."""
    store, _, run_id, waiting_id = await _waiting_on_the_pages_store(monkeypatch, tmp_path)
    asked = RunOutcome.model_validate_json((await store.get(run_id)).outcome)
    [(since,)] = await store.sql("SELECT since FROM waiting_since")

    await _write_outcome(store, run_id, RunOutcome(waiting=[], outputs=None))
    await _write_outcome(store, run_id, asked)

    assert await store.sql("SELECT since FROM waiting_since") == [(since,)]
    assert await store.overdue(0) == [(run_id, waiting_id)]


async def test_the_pages_store_keeps_the_time_of_a_question_whose_id_a_deploy_changed(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    """A deploy that changes the node's code changes the hash after the ``~`` of a question still waiting."""
    store, _, run_id, waiting_id = await _waiting_on_the_pages_store(monkeypatch, tmp_path)
    asked = RunOutcome.model_validate_json((await store.get(run_id)).outcome)
    [(since,)] = await store.sql("SELECT since FROM waiting_since")
    moved = f"{waiting_id.split('~')[0]}~0000beef"

    redeployed = asked.model_copy(
        update={"waiting": [asked.waiting[0].model_copy(update={"id": moved})]}
    )
    await _write_outcome(store, run_id, redeployed)

    assert await store.sql("SELECT since FROM waiting_since") == [(since,)]
    assert await store.overdue(0) == [(run_id, moved)]


async def test_runs_of_the_hosts_own_in_the_store_are_left_out() -> None:
    store = MemoryStore()
    await store.create(
        StoredRun(
            "theirs", "{}", '{"user": "anna"}', "{}", "running", "{}", "{}", 0, "worker-z", 1.0
        )
    )

    assert await check_run_store(store) == []


class _KeepsJsonAsJsonb(MemoryStore):
    """Gives back every JSON text reformatted, with sorted keys and new spacing, the way a Postgres ``jsonb`` column
    does."""

    @staticmethod
    def _rewritten(text: str) -> str:
        return json.dumps(json.loads(text), sort_keys=True, indent=1)

    async def create(self, run: StoredRun) -> None:
        columns = {
            name: self._rewritten(getattr(run, name))
            for name in ("graph", "metadata", "run", "state", "outcome")
        }
        await super().create(dataclasses.replace(run, **columns))

    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        rewritten = {
            name: self._rewritten(value) if name in ("run", "state", "outcome") else value
            for name, value in changes.items()
        }
        return await super().update(run_id, rev, rewritten, event)  # type: ignore[arg-type]

    async def add_event(self, run_id: str, owner: str, body: str) -> bool:
        return await super().add_event(run_id, owner, self._rewritten(body))


async def test_a_store_that_writes_its_json_another_way_passes() -> None:
    assert await check_run_store(_KeepsJsonAsJsonb()) == []


class _ReadsEachRowAsTyped(MemoryStore):
    """Keys its runs by a UUID column and reads each row it writes through conductor's own types, as a host's typed
    store does: a ``graph`` as a ``GraphRecord``, an ``outcome`` as a ``RunOutcome``, an event as an ``Event``. Each
    raises for a value it can't read, as the database or the model does."""

    _EVENT = TypeAdapter(Event)

    @classmethod
    def _read(cls, run_id: str, changes: Mapping[str, object], event: str | None = None) -> None:
        UUID(run_id)
        if "graph" in changes:
            GraphRecord.model_validate_json(str(changes["graph"]))
        if "outcome" in changes:
            RunOutcome.model_validate_json(str(changes["outcome"]))
        if event is not None:
            cls._EVENT.validate_json(event)

    async def create(self, run: StoredRun) -> None:
        self._read(run.id, dataclasses.asdict(run))
        await super().create(run)

    async def get(self, run_id: str) -> StoredRun | None:
        UUID(run_id)
        return await super().get(run_id)

    def apply(self, run_id: str, write: RunWrite) -> bool:
        self._read(run_id, write.changes, write.event)
        return super().apply(run_id, write)

    async def add_event(self, run_id: str, owner: str, body: str) -> bool:
        self._read(run_id, {}, body)
        return await super().add_event(run_id, owner, body)


async def test_a_store_that_reads_each_row_as_typed_passes_both_checks() -> None:
    """Every id the checks make is a UUID, and every row and event they write is one conductor itself writes."""
    store = _ReadsEachRowAsTyped()

    assert await check_run_store(store) == []
    assert await check_run_writes(store, store.apply) == []


class _GivesIdsBackHyphenated(MemoryStore):
    """Keys its runs by a UUID column and gives each id back in the column's own form, with hyphens, rather than as
    it was written, so the worker can't find a run it just made by its id."""

    async def get(self, run_id: str) -> StoredRun | None:
        found = await super().get(run_id)
        return None if found is None else dataclasses.replace(found, id=str(UUID(found.id)))


async def test_a_store_that_gives_an_id_back_in_another_form_fails() -> None:
    found = await check_run_store(_GivesIdsBackHyphenated())

    assert found[0].startswith("create: get gave a run whose id are not what was written"), found


async def test_the_pages_waiting_since_store_passes_the_check(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    store = _store_section(monkeypatch).WaitingSinceStore(str(tmp_path / "check.db"))

    assert await check_run_store(store) == []


# -- one broken store for each kind of fault ------------------------------------------------------


class _ReadsAReplicaThatLags(MemoryStore):
    """Finds nothing on its first read, like a read replica that is a moment behind the database."""

    lagged = False

    async def get(self, run_id: str) -> StoredRun | None:
        if not self.lagged:
            self.lagged = True
            return None
        return await super().get(run_id)


class _SkipsNone(MemoryStore):
    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        written = {name: value for name, value in changes.items() if value is not None}
        return await super().update(run_id, rev, written, event)  # type: ignore[arg-type]


class _ForgetsRunAndState(MemoryStore):
    """Leaves out the ``run`` and ``state`` columns on update, like a hand-written ``UPDATE`` that forgot two
    columns."""

    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        kept = {name: value for name, value in changes.items() if name not in ("run", "state")}
        return await super().update(run_id, rev, kept, event)  # type: ignore[arg-type]


class _ClearsAnOutcomeNotGiven(MemoryStore):
    """Writes ``NULL`` to ``outcome`` at a checkpoint that gives none, like an ``UPDATE`` that sets the columns of a
    checkpoint by name."""

    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        if "run" in changes:
            changes = {"outcome": None, **changes}  # type: ignore[typeddict-item]
        return await super().update(run_id, rev, changes, event)


class _GivesAnEmptyRun(MemoryStore):
    async def get(self, run_id: str) -> StoredRun | None:
        found = await super().get(run_id)
        return found or StoredRun(run_id, "", "", "", "running", "", "", 0, None, None)


class _SaysFalseThoughItWrote(MemoryStore):
    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        await super().update(run_id, rev, changes, event)
        return False


class _ForgetsTheRev(MemoryStore):
    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        return await super().update(run_id, self.rows[run_id].rev, changes, event)


class _ReadsThenWrites(MemoryStore):
    """Checks the ``rev`` and writes the row in two steps, with an ``await`` in between.

    That is how two separate SQL statements behave: another write can land between them.
    """

    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        row = self.rows.get(run_id)
        if row is None or row.rev != rev:
            return False
        await asyncio.sleep(0)
        self.rows[run_id] = dataclasses.replace(row, **changes, rev=rev + 1)
        if event is not None:
            self.written[run_id].append(event)
        return True


class _ZeroIsNoLease(MemoryStore):
    async def expired(self, now: float) -> list[StoredRun]:
        return [row for row in await super().expired(now) if row.lease_until]


class _AnHourOut(MemoryStore):
    """Compares lease times an hour off, as happens when one side uses local time and the other UTC."""

    async def expired(self, now: float) -> list[StoredRun]:
        return await super().expired(now + 3600)


class _NoLeaseIsZero(MemoryStore):
    async def expired(self, now: float) -> list[StoredRun]:
        return [row for row in self.rows.values() if (row.lease_until or 0) < now]


class _RefusesEveryEvent(MemoryStore):
    async def add_event(self, run_id: str, owner: str, body: str) -> bool:
        await super().add_event(run_id, owner, body)
        return False


class _AnyoneMayAddOnAStoppedRun(MemoryStore):
    async def add_event(self, run_id: str, owner: str, body: str) -> bool:
        if self.rows[run_id].status == "running":
            return await super().add_event(run_id, owner, body)
        self.written[run_id].append(body)
        return True


class _ForgetsTheEvent(MemoryStore):
    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        return await super().update(run_id, rev, changes)


class _AddsTheEventOfAStaleUpdate(MemoryStore):
    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        written = await super().update(run_id, rev, changes, event)
        if not written and event is not None:
            self.written[run_id].append(event)
        return written


class _AddsTheEventAsTheNewOwner(MemoryStore):
    """Appends an update's event through ``add_event`` with the owner the row has after the write, as a store that
    reuses its ``add_event`` statement does: a row with no owner matches no owner given."""

    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        if not await super().update(run_id, rev, changes):
            return False
        owner = self.rows[run_id].owner
        if event is not None and owner is not None:
            await self.add_event(run_id, owner, event)
        return True


class _AddsTheEventOnlyOverAnOwnedRow(MemoryStore):
    """Appends an update's event only when the row it writes over had an owner."""

    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        before = self.rows.get(run_id)
        if not await super().update(run_id, rev, changes):
            return False
        if event is not None and before is not None and before.owner is not None:
            self.written[run_id].append(event)
        return True


class _AnyoneMayAdd(MemoryStore):
    async def add_event(self, run_id: str, owner: str, body: str) -> bool:
        self.written[run_id].append(body)
        return True


class _FromAfterOn(MemoryStore):
    async def events(self, run_id: str, after: int) -> list[tuple[int, str]]:
        return await super().events(run_id, after - 1)


class _CreateRaises(MemoryStore):
    async def create(self, run: StoredRun) -> None:
        raise ConnectionError("the database is down")


class _UpdatesInASerializableTransaction(MemoryStore):
    """Raises for an update that loses a race, as an update inside a SERIALIZABLE transaction does: it reads the row,
    another update lands meanwhile, and its own is refused."""

    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        read = self.rows.get(run_id)
        await asyncio.sleep(0)
        if self.rows.get(run_id) is not read:
            raise RuntimeError("could not serialize access due to concurrent update")
        return await super().update(run_id, rev, changes, event)


class _AddEventFailsBesideAnother(MemoryStore):
    """Raises for an event added while another is being added to the run, as an insert numbered ``MAX + 1`` inside a
    SERIALIZABLE transaction can."""

    adding = False

    async def add_event(self, run_id: str, owner: str, body: str) -> bool:
        if self.adding:
            raise RuntimeError("could not serialize access due to read/write dependencies")
        self.adding = True
        try:
            await asyncio.sleep(0)
            return await super().add_event(run_id, owner, body)
        finally:
            self.adding = False


class _ExpiredGivesNoMetadata(MemoryStore):
    """Gives each expired run with empty metadata, like a query for expired runs that forgot the column."""

    async def expired(self, now: float) -> list[StoredRun]:
        return [dataclasses.replace(row, metadata="{}") for row in await super().expired(now)]


@pytest.mark.parametrize(
    ("store", "message"),
    [
        (_ReadsAReplicaThatLags, "create: get gave None for the run just written"),
        (_SkipsNone, "update: get gave a run whose owner, lease_until are not what was written"),
        (_ForgetsRunAndState, "update: get gave a run whose run, state are not what was written"),
        (
            _ClearsAnOutcomeNotGiven,
            "update: get gave a run whose outcome are not what was written; keep every column as written, and a "
            "column an update doesn't give as it was",
        ),
        (_GivesAnEmptyRun, "get: gave a run for an id no run has"),
        (_SaysFalseThoughItWrote, "update: gave False for a run at the rev it was given"),
        (_ForgetsTheRev, "update: wrote at rev 2 while the run was at rev 3"),
        (_ReadsThenWrites, "update: 8 of 8 updates at one rev, sent at once, were written"),
        (_ZeroIsNoLease, "expired: left out a run whose lease_until, 0.0, is before now"),
        (_AnHourOut, "expired: gave a run whose lease_until, "),
        (_NoLeaseIsZero, "expired: gave a run with no lease_until"),
        (_RefusesEveryEvent, "add_event: gave False for the run's owner"),
        (
            _AnyoneMayAddOnAStoppedRun,
            "add_event: added an event for a worker that doesn't hold the run",
        ),
        (
            _ForgetsTheEvent,
            "update: an update with an event, at the run's rev, did not append the event",
        ),
        (
            _AddsTheEventOfAStaleUpdate,
            "update: appended the event of an update that was not written",
        ),
        (
            _AddsTheEventAsTheNewOwner,
            "update: an update with an event, at the run's rev, did not append the event",
        ),
        (
            _AddsTheEventOnlyOverAnOwnedRow,
            "update: an update with an event, at the run's rev, did not append the event",
        ),
        (_AnyoneMayAdd, "add_event: added an event for a worker that doesn't hold the run"),
        (_FromAfterOn, "events: events(run_id, 0) gave the events numbered [0, 1, 2]"),
        (_CreateRaises, "create: raised ConnectionError: the database is down"),
        (
            _UpdatesInASerializableTransaction,
            "update: raised RuntimeError: could not serialize access due to concurrent update when 8 updates at "
            "one rev were sent at once; take calls at once, as a serving worker makes them",
        ),
        (
            _AddEventFailsBesideAnother,
            "add_event: raised RuntimeError: could not serialize access due to read/write dependencies when "
            "add_event by the run's owner and by a worker that lost it were sent at once",
        ),
        (_ExpiredGivesNoMetadata, "expired: gave a run whose metadata are not what was written"),
    ],
    ids=lambda case: case.__name__.strip("_") if isinstance(case, type) else "",
)
async def test_each_fault_is_one_message_naming_its_method_and_saying_what_to_do(
    store: type[MemoryStore], message: str
) -> None:
    (found,) = await check_run_store(store())

    assert found.startswith(message), found
    assert "; " in found  # what is wrong, then what to do


class _UpdateTakesNoEvent(MemoryStore):
    async def update(self, run_id: str, rev: int, changes: RunChanges) -> bool:  # type: ignore[override]
        return await super().update(run_id, rev, changes)


class _EventIsKeywordOnly(MemoryStore):
    async def update(  # type: ignore[override]
        self, run_id: str, rev: int, changes: RunChanges, *, event: str | None = None
    ) -> bool:
        return await super().update(run_id, rev, changes, event)


@pytest.mark.parametrize("store", [_UpdateTakesNoEvent, _EventIsKeywordOnly])
async def test_a_store_whose_update_cant_be_given_an_event_is_refused_at_once_naming_the_parameter(
    store: type[MemoryStore],
) -> None:
    """Every write of a run's end would raise, and the worker would read each one as an outage, so the worker and the
    check refuse such a store before they call it."""
    named = rf"{store.__name__}.update can't be given an event as its fourth argument; add the parameter `event"
    with pytest.raises(TypeError, match=named):
        Worker(store(), nodes_for=lambda metadata: NodeRegistry())
    with pytest.raises(TypeError, match=named):
        await check_run_store(store())


class _UpdateWrapsOneWithoutAnEvent(MemoryStore):
    """Adds the event in a wrapper, whose signature Python reports as the one of what it wraps."""

    async def _columns_only(self, run_id: str, rev: int, changes: RunChanges) -> bool:
        return await super().update(run_id, rev, changes)

    @wraps(_columns_only)
    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        return await super().update(run_id, rev, changes, event)


class _UpdateWrapsOneWithAnEvent(MemoryStore):
    """Its own ``update`` takes no event, though the one it wraps does."""

    @wraps(MemoryStore.update)
    async def update(self, run_id: str, rev: int, changes: RunChanges) -> bool:
        return await super().update(run_id, rev, changes)


def _retried(function: Callable[..., Any]) -> Callable[..., Any]:
    """A host's ordinary decorator, which hands on whatever it is given."""

    @wraps(function)
    async def call(*args: Any, **kwargs: Any) -> Any:
        return await function(*args, **kwargs)

    return call


class _RetriedWithoutAnEvent(MemoryStore):
    @_retried
    async def update(self, run_id: str, rev: int, changes: RunChanges) -> bool:
        return await super().update(run_id, rev, changes)


class _RetriedWithAnEvent(MemoryStore):
    @_retried
    @_retried
    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        return await super().update(run_id, rev, changes, event)


async def test_an_update_under_a_decorator_that_hands_on_its_arguments_is_judged_by_what_it_wraps() -> (
    None
):
    """The decorator takes anything, so its own parameters say nothing, and the first write would raise."""
    with pytest.raises(TypeError, match="can't be given an event as its fourth argument"):
        Worker(_RetriedWithoutAnEvent(), nodes_for=lambda metadata: NodeRegistry())

    Worker(_RetriedWithAnEvent(), nodes_for=lambda metadata: NodeRegistry())
    assert await check_run_store(_RetriedWithAnEvent()) == []


async def test_a_wrapped_update_is_judged_by_the_parameters_it_is_called_with() -> None:
    """``functools.wraps`` makes Python report the signature of the wrapped function, but the worker calls the
    wrapper."""
    Worker(_UpdateWrapsOneWithoutAnEvent(), nodes_for=lambda metadata: NodeRegistry())
    assert await check_run_store(_UpdateWrapsOneWithoutAnEvent()) == []

    with pytest.raises(TypeError, match="can't be given an event as its fourth argument"):
        Worker(_UpdateWrapsOneWithAnEvent(), nodes_for=lambda metadata: NodeRegistry())


class _KeepsMetadataInColumnsOfItsOwn(MemoryStore):
    """Keeps a run's metadata as a ``user`` column of its own, and gives it back built from that column, as a host
    whose table has typed columns does with a SELECT expression or a view."""

    def __init__(self) -> None:
        super().__init__()
        self.users: dict[str, str] = {}

    def _with_metadata(self, row: StoredRun) -> StoredRun:
        return dataclasses.replace(row, metadata=json.dumps({"user": self.users[row.id]}))

    async def create(self, run: StoredRun) -> None:
        self.users[run.id] = json.loads(run.metadata)["user"]
        await super().create(dataclasses.replace(run, metadata=""))

    async def get(self, run_id: str) -> StoredRun | None:
        found = await super().get(run_id)
        return None if found is None else self._with_metadata(found)

    async def expired(self, now: float) -> list[StoredRun]:
        return [self._with_metadata(row) for row in await super().expired(now)]


class _Member(BaseModel):
    user: str
    team_id: str = Field(alias="team")


async def test_a_store_that_builds_metadata_from_columns_of_its_own_passes_on_metadata_it_can_keep() -> (
    None
):
    assert await check_run_store(_KeepsMetadataInColumnsOfItsOwn(), metadata={"user": "anna"}) == []


async def test_metadata_a_store_doesnt_give_back_as_create_was_given_is_a_fault_of_get_and_expired() -> (
    None
):
    found = await check_run_store(
        _KeepsMetadataInColumnsOfItsOwn(), metadata={"user": "anna", "team": "a"}
    )

    assert [fault.split(";")[0] for fault in found] == [
        "create: get gave a run whose metadata are not what was written",
        "expired: gave a run whose metadata are not what was written",
    ]


class _GivesMetadataWithoutItsDefaults(MemoryStore):
    """Gives metadata back without a key whose value is its default, as a projection that leaves a NULL column out
    does."""

    async def get(self, run_id: str) -> StoredRun | None:
        found = await super().get(run_id)
        if found is None:
            return None
        kept = {key: value for key, value in json.loads(found.metadata).items() if value != "none"}
        return dataclasses.replace(found, metadata=json.dumps(kept))


class _MemberWithARole(BaseModel):
    user: str
    role: str = "none"


async def test_a_models_metadata_is_compared_as_the_model_reads_it_back_and_a_dicts_as_json() -> (
    None
):
    assert (
        await check_run_store(
            _GivesMetadataWithoutItsDefaults(), metadata=_MemberWithARole(user="anna")
        )
        == []
    )

    (found,) = await check_run_store(
        _GivesMetadataWithoutItsDefaults(), metadata={"user": "anna", "role": "none"}
    )
    assert found.startswith("create: get gave a run whose metadata are not what was written")


async def test_the_check_writes_a_model_as_metadata_by_alias() -> None:
    store = MemoryStore()

    assert await check_run_store(store, metadata=_Member(user="anna", team="a")) == []
    assert {json.loads(row.metadata)["team"] for row in store.rows.values()} == {"a"}
