"""``RunStore``: where the worker keeps runs and their events, written by the host, and the row it keeps.

A stored run is one row of text and numbers, ``StoredRun``, so any database holds it. Every change is a
compare-and-set on ``rev``: ``update`` writes only while the row is still at the ``rev`` the writer read, and moves
it one on. That one rule is what lets several workers act on one run. A writer that loses reads the row again, and
works its change out again from what it reads. ``GuardedStore.change`` is that loop, and every write the worker
tries again goes through it. An ``update`` can append one event in the same write, which is how a run's ``run_end``
lands with the row that says how the run stopped.

``GuardedStore`` is the worker's one door to a host's store. It wraps each row it reads in a ``RunRow``, which
reads the row's JSON into its types. It writes a row's changes back as text, and turns anything the store raises
into one exception, ``StoreFailedError``, which names the method. ``check_run_store`` calls a store with
``guarded`` alone, since it checks the text a store keeps.

A host makes some writes itself, in a transaction of its own: it creates a run, answers, declines, cancels or admits
one. For each it calls a function of ``HostWrites`` (``worker.writes``), which returns the ``StoredRun`` to insert or
a ``RunWrite`` to apply. ``run_write`` works out every write, the host's and the worker's, from what it changes: one
place writes a row's ``status`` from its state, its ``owner`` and ``lease_until`` from who may take the run, and the
``run_end`` of a run that stops. A row whose state stops the run holds no lease, so no sweep takes it again. A
running row with no lease at all is held: the host stored it to start later, and no worker takes it until the host
admits it.
"""

from __future__ import annotations

import asyncio
import inspect
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import cached_property
from types import MethodType
from typing import Generic, Protocol, TypedDict

from conductor import InvalidCallError, RunStatus
from conductor.events import RunEnd
from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypeVar

from conductor_providers.log import log
from conductor_providers.problems import unknown_run
from conductor_providers.state import RunOutcome, RunState

#: The type of a run's metadata: what the host keeps on it. ``dict[str, str]`` unless the host names a model.
M = TypeVar("M", default=dict[str, str])


@dataclass(frozen=True)
class StoredRun:
    """One run as the store keeps it.

    A store acts on ``id``, ``rev``, ``owner`` and ``lease_until``. ``status`` and ``metadata`` are columns for the
    host's own queries. The other four are text the router writes and reads, which a store keeps. Of those, a store
    may read ``outcome``, as a ``RunOutcome``. ``id``, ``graph`` and ``metadata`` are written once, by ``create``, and
    no ``update`` changes them.

    ``graph``, ``metadata``, ``run``, ``state`` and ``outcome`` are JSON, and so is an event's body. A store may keep
    them in any form that reads back as the same JSON value, such as a Postgres ``jsonb`` column, which orders keys and
    spaces its own way: the router and conductor parse them, and never compare or hash the text itself.

    The ten columns are what the worker reads and writes, and the host owns the table they are in, which may hold
    columns of its own. How it keeps ``metadata`` is its own business: a projection of typed columns of its own, such
    as a SELECT expression or a view, is fine, so long as ``get`` and ``expired`` give the JSON value ``create`` was
    given. Once a run is ``complete`` or ``declined``, the host may move its ``run`` to other storage, so long as
    ``get`` still gives it: ``Worker.again`` and ``previous=`` load it, and fail with ``saved_run_unreadable``
    otherwise. A reader of ``outcome`` never needs it.

    Attributes:
        id: The run's id.
        graph: The ``GraphRecord`` the run is of, as JSON.
        metadata: The run's metadata, as JSON: what the host keeps on the run, such as who started it. Any worker
            builds the run's registry and ``context`` again from it.
        run: ``run.to_json()``: the last checkpoint while the run is running, the whole run once it stops.
        status: ``running`` while a worker resumes the run or is to, else how the run was left. It is for the host's own
            queries: the router writes it in the same ``update`` as ``state``, from it, and reads only ``state``.
        state: Where the run is and what was asked of it while it was running, as JSON: its status and why it
            ended early, how far it is, the answers queued and refused, a cancel that was asked. It grows with the
            graph's nodes, by about 100 bytes each, and not with the run's calls or their values.
        outcome: What waits for a person and, once the run is complete, its outputs, as JSON, so a reader gets them
            without loading the run. Written each time the run stops running or takes an answer, and with a checkpoint
            only when what waits may have changed. It can be megabytes.
        rev: Moved one on by every ``update``.
        owner: Who resumes it: the id of one take, new each time a worker takes the run; ``None`` when no worker holds
            it.
        lease_until: Until when the owner's lease holds, as seconds since the epoch; a time already past for a run
            handed back for any worker to go on with; ``None`` when the run is not running, and for a held run: one
            that is running, and that no worker takes until the host admits it.
    """

    id: str
    graph: str
    metadata: str
    run: str
    status: RunStatus
    state: str
    outcome: str
    rev: int
    owner: str | None
    lease_until: float | None


@dataclass(frozen=True)
class RunRow(Generic[M]):
    """A run's row as the worker reads it: the ``StoredRun`` the host's store gave, with its JSON read into types.

    The worker's store wraps each row in one as it gets it. The ``state`` is read at once: it is far smaller than the run, and every
    action on a run looks at it first. The ``metadata`` is read the first time it is asked for, so that a row whose
    metadata the worker's type refuses can still be taken over, and its resume call then fails it. The ``outcome``
    isn't read here: only a reader's view needs it, and ``RunView.of_row`` reads it from the row, as it does for a
    host that read the row itself.

    Attributes:
        stored: The row as the host's store keeps it.
        state: The row's ``state``, read: where the run is, and what was asked of it while it was running.
        metadata_type: Reads the row's ``metadata``: the worker's ``metadata_type``.
    """

    stored: StoredRun
    state: RunState
    metadata_type: TypeAdapter[M] = field(repr=False, compare=False)

    @classmethod
    def of(cls, stored: StoredRun, metadata_type: TypeAdapter[M]) -> RunRow[M]:
        """The row ``stored``, with its state read; its metadata is read when it is first asked for.

        Raises:
            ValidationError: The row's state can't be read.
        """
        return cls(stored, RunState.model_validate_json(stored.state), metadata_type)

    @property
    def held(self) -> bool:
        """Whether the run is held, as ``RunState.is_held`` says, from the row's state and ``lease_until``."""
        return self.state.is_held(self.stored.lease_until)

    @property
    def queues(self) -> bool:
        """Whether a reply to the run joins its state's queue, rather than being taken at once: the one rule for an
        answer, a decline and a cancel, but for a decline sent while a cancel is pending, which is refused
        (``HostWrites.decline``).

        It does while a resume call is to give the run its queue: the run is running and a worker holds it, or it
        already holds replies, as a run handed back with replies queued does. So the first reply to a question wins
        wherever the run is, and a cancel only asks such a run to stop. Any other run takes a reply at once, and a
        cancel ends it at once: one that isn't running, a held one, and one free for any worker with nothing queued.
        """
        return self.state.is_running and (self.stored.owner is not None or bool(self.state.queued))

    @property
    def free(self) -> bool:
        """Whether a worker may take the run now: running, held by no worker, and not held for the host to admit."""
        return (
            self.state.is_running
            and self.stored.owner is None
            and self.stored.lease_until is not None
        )

    @cached_property
    def metadata(self) -> M:
        """The run's metadata, read by its type the first time it is asked for.

        Raises:
            ValidationError: The worker's ``metadata_type`` refuses the row's metadata.
        """
        return self.metadata_type.validate_json(self.stored.metadata)


class RunChanges(TypedDict, total=False):
    """The columns one ``update`` changes: any of those of a ``StoredRun`` that change after it is created.

    A column left out stays as the row has it. A checkpoint gives ``run`` and ``state`` without ``outcome`` when no
    question has been asked since the last, so a store never takes a missing column for ``NULL``.
    """

    run: str
    status: RunStatus
    state: str
    outcome: str
    owner: str | None
    lease_until: float | None


@dataclass(frozen=True)
class RunWrite:
    """One change to a run's row, for the host to apply in a transaction of its own.

    ``worker.writes`` gives one for an answer, a decline, a cancel or an admit. The host applies it as
    ``RunStore.update`` would: it writes ``changes`` and moves ``rev`` one on, only while the row is still at ``rev``,
    and appends ``event`` in the same transaction. In SQL that is ``UPDATE runs SET ..., rev = rev + 1 WHERE id = ?
    AND rev = ?``. When no row is written, another writer moved the row on first: read the row again, and call the
    same function on what was read.

    Attributes:
        rev: The ``rev`` of the row the write was worked out from.
        changes: The columns to write.
        event: The event to append with the write, as JSON, numbered as ``add_event`` numbers one; ``None`` for
            none. It is the ``run_end`` of a run the write stops.
    """

    rev: int
    changes: RunChanges
    event: str | None


def new_run_id() -> str:
    """The id of a new run: a random UUID as 32 hex digits, such as ``"9b2c6f1e4d3a4f0e8c7b6a5d4e3f2a1b"``.

    ``Worker.create`` and ``Worker.again`` name a run with it, and so does ``check_run_store``. A UUID column takes
    this form. A store keyed by one gives each id back as it was written, such as ``UUID(value).hex`` in Python or
    ``replace(id::text, '-', '')`` in SQL; a plain cast to text, ``str(UUID)`` or ``uuid::text``, gives the hyphenated
    form, which the worker can't find its runs by.
    """
    return uuid.uuid4().hex


#: The ``owner`` and ``lease_until`` of a run that is to go on, held by no worker: its lease has already run out, so
#: the next sweep of any worker, or a ``resume``, takes it.
ANY_WORKER: tuple[str | None, float | None] = (None, 0.0)

#: The ``owner`` and ``lease_until`` of a held run: running, with no lease at all, so no sweep takes it, and no
#: ``resume`` either, until the host admits it.
HELD: tuple[str | None, float | None] = (None, None)


def run_write(
    rev: int,
    *,
    state: RunState | None = None,
    run: str | None = None,
    outcome: RunOutcome | None = None,
    lease: tuple[str | None, float | None] | None = None,
    call_end: RunEnd | None = None,
) -> RunWrite:
    """The write that changes some columns of a row at ``rev``: the one place a row's columns are worked out.

    ``status`` is written with ``state``, from it. A state that stops the run writes no ``owner`` and no
    ``lease_until``, whatever ``lease`` says: a stopped row holds no lease, or every sweep would take it again. It also
    appends a ``run_end`` that says what the state says, so a row that stops always carries a matching ``run_end``.
    That is ``call_end`` when it says so, with the time the call ended, and one made here when it doesn't. A write
    that leaves the run running appends ``call_end``, if it is given.

    Args:
        rev: The ``rev`` of the row as read.
        state: The row's new state; ``None`` to leave it and its ``status``.
        run: The row's new ``run``, as JSON; ``None`` to leave it.
        outcome: The row's new outcome; ``None`` to leave it.
        lease: The row's new ``owner`` and ``lease_until``: a take's id and until when it holds the run,
            ``ANY_WORKER`` or ``HELD``; ``None`` to leave both.
        call_end: The ``run_end`` of the resume call this write ends; ``None`` for none.
    """
    changes: RunChanges = {}
    if state is not None:
        changes["status"], changes["state"] = state.status, state.model_dump_json()
    if run is not None:
        changes["run"] = run
    if outcome is not None:
        changes["outcome"] = outcome.model_dump_json()
    if state is not None and not state.is_running:
        lease = (None, None)
        if call_end is None or (call_end.status, call_end.cause) != (state.status, state.cause):
            call_end = RunEnd(at=datetime.now(UTC), status=state.status, cause=state.cause)
    if lease is not None:
        changes["owner"], changes["lease_until"] = lease
    event = None if call_end is None else call_end.model_dump_json()
    return RunWrite(rev, changes, event)


class RunStore(Protocol):
    """What the runs router needs of a database. Each method is one statement, and none holds a lock across calls.

    Run each at READ COMMITTED, or the database's default where it has none, as SQLite's; an ``update`` with an event
    is one transaction. The ``rev`` compare-and-set makes every ``update`` correct, and ``add_event`` is made correct
    by its owner check, inside its one statement. Under SERIALIZABLE, a race the compare-and-set would settle with
    ``False`` reaches the worker as ``StoreFailedError`` instead, and the run waits for its lease to run out. So never
    run the worker's store connection inside a SERIALIZABLE transaction of the host's. A serving worker calls the
    store from several tasks at once, so it takes calls at once: through a pool, or one connection behind a lock.

    A host never removes a run whose ``status`` is ``running``: its worker and its followers read it again and
    take it to be there. Removing runs that stopped running, such as old ones, is the host's own.

    A method raises only when the database fails: the router takes an exception for an outage and waits for the
    run's lease to run out. ``conductor_providers.testing.check_run_store(store)`` checks a store against
    everything written here that can be seen from outside: not the isolation level, but that calls sent at once, as
    racing workers send them, don't raise.
    """

    async def create(self, run: StoredRun) -> None:
        """Insert a new run.

        Args:
            run: The run, whole.
        """

    async def get(self, run_id: str) -> StoredRun | None:
        """Read a run.

        Args:
            run_id: The run's id.

        Returns:
            The run as last written, also by another worker a moment before; ``None`` when there is none by that id.
        """
        ...

    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        """Write some columns of a run and move its ``rev`` one on, only if the run is still at ``rev``.

        With ``event``, the write also appends that event to the run, numbered as ``add_event`` numbers one, in the
        same statement or transaction: both land, or neither does. The worker writes a run's ``run_end`` this way,
        with the row that says how the run stopped, so a reader never finds one without the other. The event is
        appended whoever the row's ``owner`` is, since the ``rev`` already decides which writer wins.

        Args:
            run_id: The run's id.
            rev: The ``rev`` the writer read.
            changes: The columns to write. A column that isn't there keeps its value (``RunChanges``).
            event: An event to append with the write, as JSON; ``None`` for none.

        Returns:
            Whether it was written, and the event with it: the run was still at ``rev``.
        """
        ...

    async def expired(self, now: float) -> list[StoredRun]:
        """The runs whose worker died or handed them back.

        Args:
            now: The time, as seconds since the epoch.

        Returns:
            The runs whose ``lease_until`` is before ``now``. A run that is not running has no ``lease_until``, and
            neither has a held one, so neither is ever one of them.
        """
        ...

    async def add_event(self, run_id: str, owner: str, body: str) -> bool:
        """Append an event to a run, numbered one past the run's last (the first is ``0``), only while ``owner`` holds the run.

        Checking the owner and appending are one statement: a worker whose lease ran out may still add events while
        another worker takes the run over, and its events must not land among the new owner's.

        Args:
            run_id: The run's id.
            owner: Who appends it: the ``owner`` a worker wrote as it took the run.
            body: The event, as JSON.

        Returns:
            Whether it was appended: ``owner`` is the run's ``owner``.
        """
        ...

    async def events(self, run_id: str, after: int) -> list[tuple[int, str]]:
        """Read a run's events.

        Args:
            run_id: The run's id.
            after: The number of the last event the reader has; ``-1`` for none.

        Returns:
            The events numbered above ``after``, in order, each as ``(number, body)``.
        """
        ...


class StoreFailedError(Exception):
    """A method of the host's store raised, which the worker reads as an outage and never as the run's fault.

    A ``Worker`` method raises it when the store fails before it has confirmed the method's own change, so a host's own
    route can answer it, such as with a 503. A run the worker is resuming when the store fails is given up
    and its lease left to run out, so another worker takes it; the run doesn't fail.

    Attributes:
        method: The method that raised, such as ``"update"``.
        error: What it raised.
    """

    def __init__(self, method: str, error: Exception) -> None:
        super().__init__(f"the store's {method} raised {error!r}")
        self.method = method
        self.error = error


async def guarded[T](method: str, answer: Awaitable[T]) -> T:
    """What one call of a store method gives, or ``StoreFailedError`` when it raises.

    It is internal to this package: ``GuardedStore`` calls the host's store through it, and so does
    ``check_run_store``, which checks the text a store keeps rather than the rows the worker reads.

    Args:
        method: The method called, such as ``"update"``, which the error names.
        answer: The call, not yet awaited.
    """
    try:
        return await answer
    except Exception as error:
        raise StoreFailedError(method, error) from error


def can_be_called_with(function: object, *arguments: object) -> bool:
    """Whether a host's ``function`` can be called with ``arguments``, by position, as its signature says.

    One whose signature Python can't read may take them, so the answer is yes. A wrapper made with ``functools.wraps``
    is judged by its own parameters when it names them, since those are what it is called with. One that takes
    ``*args`` alone hands them on, as a retry does, so it is judged by what it wraps, and so is a
    ``functools.lru_cache``.

    It is internal to this package. The worker asks it once, before it uses what a host gave it.

    Args:
        function: What the host gave. Anything that can't be called takes no arguments.
        arguments: What it would be called with. Only their number counts.
    """
    if not callable(function):
        return False
    try:
        signature = inspect.signature(function, follow_wrapped=False)
    except (TypeError, ValueError):
        names_its_own = False
    else:
        try:
            signature.bind(*arguments)
        except TypeError:
            return False
        names_its_own = any(
            parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
            for parameter in signature.parameters.values()
        )
    wrapped = getattr(function, "__wrapped__", None)
    if names_its_own or wrapped is None:
        return True
    # a method's wrapper hands on the object it is called on too
    owner = (function.__self__,) if isinstance(function, MethodType) else ()
    return can_be_called_with(wrapped, *owner, *arguments)


def refuse_an_update_without_an_event(store: RunStore) -> None:
    """Refuse a store whose ``update`` can't be given ``event`` as its fourth argument.

    Every call to it would raise, and the worker would read each one as an outage, so the store is refused once,
    before it is used.

    Raises:
        TypeError: The store's ``update`` can't be given ``event`` as its fourth argument.
    """
    if not can_be_called_with(store.update, "run_id", 0, {}, None):
        raise TypeError(
            f"{type(store).__name__}.update can't be given an event as its fourth argument; add the parameter "
            "`event: str | None = None` after changes, not keyword-only, and "
            "when it is given, append it as add_event does, in the same statement or transaction as the write"
        )


class GuardedStore(Generic[M]):
    """A host's store as the worker uses it: rows read into ``RunRow``, and outages raised as ``StoreFailedError``.

    It has the six methods of ``RunStore``. ``get`` and ``expired`` wrap each row in a ``RunRow``. ``create`` inserts
    a ``StoredRun``, and ``write`` applies a ``RunWrite``, as ``HostWrites`` makes them. ``update`` takes the columns
    it writes as their types and works the write out with ``run_write``. Both give the row as written. ``change``
    tries a write again until it lands. Code that holds a ``GuardedStore`` works on a row's metadata, state and
    outcome as their types, and can tell an outage apart from a fault in its own code by the exception's class alone.

    Args:
        store: The host's store.
        metadata: Reads a run's metadata: the worker's ``metadata_type``.
        lease: The seconds the worker holds a run between renewals.

    Attributes:
        lease: The seconds the worker holds a run between renewals.

    Raises:
        TypeError: The store's ``update`` can't be given ``event`` as its fourth argument.
    """

    def __init__(self, store: RunStore, metadata: TypeAdapter[M], *, lease: float) -> None:
        refuse_an_update_without_an_event(store)
        self._store = store
        self._metadata = metadata
        self.lease = lease

    async def create(self, stored: StoredRun) -> None:
        """``RunStore.create``."""
        await guarded("create", self._store.create(stored))

    async def get(self, run_id: str) -> RunRow[M] | None:
        """``RunStore.get``, its row read.

        Raises:
            ValidationError: The row's state can't be read.
        """
        stored = await guarded("get", self._store.get(run_id))
        return None if stored is None else RunRow.of(stored, self._metadata)

    async def write(
        self, row: RunRow[M], write: RunWrite, state: RunState | None = None
    ) -> RunRow[M] | None:
        """``RunStore.update`` with ``write``, worked out from ``row``. Of two writers at one ``rev``, one wins.

        Args:
            row: The run's row as read.
            write: What to write.
            state: The state ``write`` writes, when the caller has it; else it is read from ``write``'s JSON.

        Returns:
            The row as written; ``None`` when another writer moved its ``rev`` on first, and nothing was written.
        """
        stored = row.stored
        if not await guarded(
            "update", self._store.update(stored.id, write.rev, write.changes, write.event)
        ):
            return None
        written = replace(stored, **write.changes, rev=write.rev + 1)
        if state is None and "state" in write.changes:
            return RunRow.of(written, self._metadata)
        return replace(row, stored=written, state=state or row.state)

    async def update(
        self,
        row: RunRow[M],
        *,
        lease: tuple[str | None, float | None] | None = None,
        state: RunState | None = None,
        run: str | None = None,
        outcome: RunOutcome | None = None,
        call_end: RunEnd | None = None,
    ) -> RunRow[M] | None:
        """Write some columns of ``row``, and a ``run_end`` with them, as ``run_write`` works the write out.

        Args:
            row: The run's row as read.
            lease: Who holds the run once the write lands: ``lease_of`` a take, ``ANY_WORKER`` to let the run go for
                any worker to take, or ``None`` to leave the owner and lease as they are. A state that stops the run
                always writes no owner and no lease.
            state: The row's new state, written as its ``state`` and ``status``; ``None`` to leave both.
            run: The row's new ``run``, as JSON; ``None`` to leave it.
            outcome: The row's new outcome; ``None`` to leave it. It can be megabytes, so the write is worked out on
                a thread.
            call_end: The ``run_end`` of the resume call this write ends; ``None`` for none.

        Returns:
            The row as written; ``None`` when another writer moved its ``rev`` on first, and nothing was written.
        """
        write = await asyncio.to_thread(
            run_write,
            row.stored.rev,
            state=state,
            run=run,
            outcome=outcome,
            lease=lease,
            call_end=call_end,
        )
        return await self.write(row, write, state)

    async def change(
        self,
        row: RunRow[M],
        step: Callable[[RunRow[M]], Awaitable[RunRow[M] | None]],
        *,
        read_first: bool = False,
    ) -> RunRow[M]:
        """Change a run's row by ``step``, trying again each time another writer moved its ``rev`` on first.

        ``step`` is one try. It is given the row as read, works out what to write from it, and writes it with
        ``update`` or ``write``. When the write loses, the row is read again and ``step`` is called on what was read,
        so a change made meanwhile, such as a cancel, is never written over.

        Args:
            row: The run's row as read.
            step: One try at the change. It returns the row as the try leaves it: as written, or as given when the
                try writes nothing. It returns ``None`` when another writer moved the ``rev`` on first.
            read_first: Whether the first try is given the row as the store has it now, read again, rather than
                ``row``.

        Returns:
            The row as the last try left it.

        Raises:
            InvalidCallError: The row is gone when it is read again (``unknown_run``).
        """
        if read_first:
            row = await self._read_again(row)
        while (left := await step(row)) is None:
            row = await self._read_again(row)
        return left

    async def _read_again(self, row: RunRow[M]) -> RunRow[M]:
        """The run's row as the store has it now, read again.

        Raises:
            InvalidCallError: The row is gone (``unknown_run``).
        """
        read = await self.get(row.stored.id)
        if read is None:
            raise InvalidCallError([unknown_run("run_id")])
        return read

    async def expired(self, now: float) -> list[RunRow[M]]:
        """``RunStore.expired``, each row read.

        A row whose state can't be read is logged and left out, so that it doesn't keep the other runs from being
        taken over. A row whose metadata the worker's type refuses is given, since its metadata is read only when
        it is first asked for: its resume call then fails the run.
        """
        rows = []
        for stored in await guarded("expired", self._store.expired(now)):
            try:
                rows.append(RunRow.of(stored, self._metadata))
            except ValidationError:
                log.exception(
                    "run %s, whose lease ran out, was not taken over; the next sweep tries again",
                    stored.id,
                    extra={"run_id": stored.id},
                )
        return rows

    def lease_of(self, take: str) -> tuple[str, float]:
        """The ``owner`` and ``lease_until`` of a run the take ``take`` holds, its lease from now."""
        return take, time.time() + self.lease

    async def add_event(self, run_id: str, owner: str, body: str) -> bool:
        """``RunStore.add_event``."""
        return await guarded("add_event", self._store.add_event(run_id, owner, body))

    async def events(self, run_id: str, after: int) -> list[tuple[int, str]]:
        """``RunStore.events``."""
        return await guarded("events", self._store.events(run_id, after))
