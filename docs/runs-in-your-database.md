# Runs in your own database

## Writing a store

Write a store of your own when your runs belong in your own database: on Postgres, in a table with columns of yours, or [written in your own transactions](#one-table-the-hosts-writes-in-its-own-transaction). On one machine with none of that, `SqliteRunStore` does the job. A store is a small class over your database.

The worker keeps each run as one row of ten columns, a `StoredRun`. Your store does six things with rows: `create` one, `get` one, `update` one, list the `expired` ones, `add_event` and read the `events`.

There is one rule that matters. `update(run_id, rev, changes)` writes only while the row is still at the `rev` it was given, and then moves `rev` on by one. That is what lets several workers share one run safely: of two writes made from the same read, the second loses.

Your store only looks at four columns: `id`, `rev`, `owner` and `lease_until`. `owner` is a new id, 32 hex digits, each time a worker takes the run, so it names that take and not the worker. `status` and `metadata` are there for your own queries, such as a page of the runs that wait for one person. The rest is JSON the worker writes and reads. Keep it as text, or as `jsonb`: anything that reads back as the same JSON value.

The ten columns are what conductor reads and writes, not a table it owns. They can be ten columns of a table of yours, beside columns of your own. `metadata` is written once, by `create`, and conductor only reads it after that. How you keep it is your business: a projection of typed columns of your own, such as a SELECT expression or a view, is fine, as long as `get` and `expired` give back the same JSON value `create` was given.

Here is one on SQLite, for a table you make yourself. One on Postgres looks the same.

```python
import asyncio
import dataclasses
import sqlite3
from contextlib import closing
from typing import Any

from conductor_providers import RunChanges, StoredRun

#: A StoredRun's ten columns, by name, so a table may have columns of yours beside them
COLUMNS = ", ".join(field.name for field in dataclasses.fields(StoredRun))


class OwnRunStore:
    def __init__(self, path: str) -> None:
        self.path = path
        with closing(self.connect()) as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                "CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, graph TEXT, metadata TEXT, run TEXT, status TEXT,"
                " state TEXT, outcome TEXT, rev INTEGER, owner TEXT, lease_until REAL);"  # a StoredRun's fields, in order
                "CREATE TABLE IF NOT EXISTS events (run_id TEXT, seq INTEGER, body TEXT, PRIMARY KEY (run_id, seq));"
            )

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30, isolation_level=None)  # each statement commits

    async def sql(self, statement: str, *args: Any) -> list[Any]:
        """One statement, off the event loop."""

        def execute() -> list[Any]:
            with closing(self.connect()) as connection:
                return connection.execute(statement, args).fetchall()

        return await asyncio.to_thread(execute)

    async def create(self, run: StoredRun) -> None:
        await self.sql(f"INSERT INTO runs ({COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", *dataclasses.astuple(run))

    async def get(self, run_id: str) -> StoredRun | None:
        found = await self.sql(f"SELECT {COLUMNS} FROM runs WHERE id = ?", run_id)
        return StoredRun(*found[0]) if found else None

    async def update(self, run_id: str, rev: int, changes: RunChanges, event: str | None = None) -> bool:
        assignments = "".join(f"{name} = ?, " for name in changes)

        def write() -> bool:  # the row and its event in one transaction: both land, or neither does
            with closing(self.connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                changed = connection.execute(
                    f"UPDATE runs SET {assignments}rev = rev + 1 WHERE id = ? AND rev = ?", (*changes.values(), run_id, rev)
                ).rowcount
                if changed and event is not None:
                    connection.execute(
                        "INSERT INTO events SELECT ?, COALESCE((SELECT MAX(seq) + 1 FROM events WHERE run_id = ?), 0), ?",
                        (run_id, run_id, event),
                    )
                connection.execute("COMMIT")
                return bool(changed)

        return await asyncio.to_thread(write)

    async def expired(self, now: float) -> list[StoredRun]:
        return [StoredRun(*values) for values in await self.sql(f"SELECT {COLUMNS} FROM runs WHERE lease_until < ?", now)]

    async def add_event(self, run_id: str, owner: str, body: str) -> bool:
        added = await self.sql(  # numbered after what is there, and only while `owner` holds the run
            "INSERT INTO events SELECT ?, COALESCE((SELECT MAX(seq) + 1 FROM events WHERE run_id = ?), 0), ?"
            " WHERE EXISTS (SELECT 1 FROM runs WHERE id = ? AND owner = ?) RETURNING seq",
            run_id, run_id, body, run_id, owner,
        )
        return bool(added)

    async def events(self, run_id: str, after: int) -> list[tuple[int, str]]:
        found = await self.sql("SELECT seq, body FROM events WHERE run_id = ? AND seq > ? ORDER BY seq", run_id, after)
        return [(seq, body) for seq, body in found]
```

A store raises only when the database fails, since the worker takes an exception for an outage. It never deletes a run whose `status` is `running`. Deleting old runs is up to you.

Each method is one statement, at READ COMMITTED, or your database's default where it has none, as SQLite's; an `update` with an event is one transaction. No stronger isolation is needed: the `rev` compare-and-set makes every `update` correct, and `add_event` is made correct by its owner check, inside its one statement. Under SERIALIZABLE, two workers racing for one run don't get a `False` for the loser: the database refuses one with a serialization error, which reaches the worker as `StoreFailedError`, and the run waits for its lease to run out. So never run the worker's store connection inside a SERIALIZABLE transaction of yours.

A serving worker calls your store from several tasks at once, so the store must take calls at once: through a pool of connections, or one connection behind a lock. `check_run_store` can't see your isolation level, but it sends updates at one `rev`, and events, at once, and reports any call that raises. So run it on a store as you serve with it. A store on one connection inside a savepoint that never commits suits [`resume_here`](serving-runs.md#your-own-routes), but not `check_run_store`.

A run's `run` column can be megabytes. Once a run is `complete`, `cancelled` or `declined` (`RUN_ENDED_FOR_GOOD`), nothing resumes it, and you may move its `run` text to other storage, such as object storage. `get` must still give it back: `worker.again` and `create(..., previous=)` load it, and fail with `saved_run_unreadable` when `get` gives anything else. A reader of `outcome`, such as `worker.read` and every view the routes answer with, never needs `run`. Keep `run` in place for a run that may still be answered or resumed.

`update` can carry one event, which it appends in the same transaction, only when the row is written. That is how a run's `run_end` lands with the row that says how the run stopped: both, or neither. Number it as `add_event` does, and don't check the owner for it, since the `rev` already decides which writer wins. `check_run_store` tests both halves. A store whose `update` has no `event` parameter is refused with a `TypeError` when the worker is made.

Test your store with one line, on an empty database of the test's own. `check_run_store` gives one plain message per fault it finds, such as `"update: wrote at rev 1 while the run was at rev 2; write only while the run is at the rev given"`.

```python
from pathlib import Path

from conductor_providers.testing import check_run_store


async def test_run_store(tmp_path: Path) -> None:
    assert await check_run_store(OwnRunStore(str(tmp_path / "check.db"))) == []
```

The check creates its runs with the metadata `{"user": "Zoë"}`, under ids the worker would give them: a random UUID as 32 hex digits, such as `"9b2c6f1e4d3a4f0e8c7b6a5d4e3f2a1b"`, which a UUID column takes as well as a text one. A store keyed by a UUID column must give each id back as it was written, in that 32-hex form, such as `UUID(value).hex` in Python or `replace(id::text, '-', '')` in SQL (a plain cast to text, `str(UUID)` or `uuid::text`, gives the hyphenated form): the worker finds a run by the id it wrote, and the check reports an id given back in another form. Each row it writes is one the worker writes, so a store that reads a run's `outcome` as a `RunOutcome`, as `WaitingSinceStore` below does, passes too. If your store keeps metadata in columns of its own, give it metadata it can keep, as you would give `worker.create`: `check_run_store(store, metadata=Member(user="anna", team="a"))`.

### Reading what waits

Of the JSON columns, your store may read one: `outcome`. Read it with `RunOutcome.model_validate_json(changes["outcome"])`. It has `waiting`, the questions that wait for a person (each a `Waiting`, with the `id` to answer it by), `outputs`, the graph's outputs by name once the run is complete and `None` before, and `failed_calls`, the problems of the calls the run went on without. Each `Waiting` carries the inputs of the call that asks, so `outcome` can be megabytes, and the worker writes it only when it may have changed: each time the run stops, each time it takes an answer while no worker holds it, at the first checkpoint of each resume call, and at a later checkpoint once another call has asked, or has failed and been skipped. Any other `update` leaves `outcome` out of `changes`, and the row must keep the one it has: write the columns `changes` has, and never `NULL` for one it doesn't have. `check_run_store` and `check_run_writes` check that. How far a run is changes with every call, so it isn't in `outcome`: `RunView.of_row(row).progress` gives it, from [a row you read](#reading-a-run-from-your-table). `state` is the worker's own, and can change in any release.

Here the store notes when each question started waiting, so you can hold a question to a limit on how long it may wait. It notes each call once, the first time an outcome lists it, and never deletes a note. A call that was answered never asks again in its run, so its note is never needed again. A waiting id ends in `~` and a hash of the call, which a deploy that changes the node's code changes. So the note is keyed by the call, the part before the `~`, and the question keeps waiting since the same time across the deploy. `overdue` reads the run's current `outcome` too, so an answered question, or one whose run ended, drops out on its own.

```python
import json
import time

from conductor_providers import RunOutcome


class WaitingSinceStore(OwnRunStore):
    def __init__(self, path: str) -> None:
        super().__init__(path)
        with closing(self.connect()) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS waiting_since (run_id TEXT, call TEXT, since REAL, PRIMARY KEY (run_id, call))"
            )

    async def update(self, run_id: str, rev: int, changes: RunChanges, event: str | None = None) -> bool:
        written = await super().update(run_id, rev, changes, event)
        if written and "outcome" in changes:  # each call is noted once, when an outcome first lists it
            waiting = RunOutcome.model_validate_json(changes["outcome"]).waiting
            calls = json.dumps([question.id.split("~")[0] for question in waiting])
            await self.sql("INSERT OR IGNORE INTO waiting_since SELECT ?, value, ? FROM json_each(?)", run_id, time.time(), calls)
        return written

    async def overdue(self, seconds: float) -> list[tuple[str, str]]:
        """The questions that wait now and started waiting more than `seconds` ago, as (run id, waiting id)."""
        noted = {(run_id, call): since for run_id, call, since in await self.sql("SELECT * FROM waiting_since")}
        found = []
        for run_id, outcome in await self.sql("SELECT id, outcome FROM runs WHERE status = 'waiting'"):
            for question in RunOutcome.model_validate_json(outcome).waiting:
                since = noted.get((run_id, question.id.split("~")[0]))
                if since is not None and since < time.time() - seconds:
                    found.append((run_id, question.id))
        return found
```

## One table: the host's writes in its own transaction

Conductor owns ten columns, not a table. Your runs can live in a table of your own, with typed columns of yours beside the ten, such as who asked for a run and how urgent it is. Then a run is one row you can query, join and index like any other.

Two kinds of write reach that row:

- **Your writes.** You create a run, answer or decline what waits in it, cancel it, or admit it. These belong in your own transaction, beside your other rows. `worker.writes` works each of them out as plain, sync Python, with no I/O, and you apply the result yourself.
- **The worker's writes.** It claims a run, saves checkpoints, renews its lease, writes the end of a resume call and adds events. These stay on your `RunStore`, which the worker calls on its own.

Here the store keeps runs in a table that has two columns of yours, `requested_by` and `priority`, created before the store's own `CREATE TABLE IF NOT EXISTS`, which then does nothing:

```python
from conductor import NodeRegistry
from conductor_providers import Worker


class TicketStore(OwnRunStore):
    def __init__(self, path: str) -> None:
        with closing(sqlite3.connect(path)) as connection:  # your table: your columns beside conductor's ten
            connection.execute(
                "CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, requested_by TEXT, priority INTEGER, graph TEXT,"
                " metadata TEXT, run TEXT, status TEXT, state TEXT, outcome TEXT, rev INTEGER, owner TEXT, lease_until REAL)"
            )
        super().__init__(path)


worker = Worker(TicketStore("tickets.db"), nodes_for=lambda metadata: NodeRegistry())  # yours: your nodes
```

The store names the ten columns in every statement, so it reads and writes them alone and leaves yours to you.

### Your writes

Each method of `worker.writes` takes the action's arguments and, all but `create`, the row you read, as a `StoredRun`:

- `create(graph, inputs, metadata, run_id=..., previous=None)` and `again(row, inputs, metadata, run_id=..., forget=())` return the whole `StoredRun` to insert. You give the run's id. `previous` is the previous run's row, which you read, and checked the request may see.
- `answer(row, answers)`, `decline(row, waiting_id, reason=None)`, `cancel(row, reason=None)` and `admit(row)` return a `RunWrite(rev, changes, event)`, or `None` when the action changes nothing, such as a cancel of a run that has ended for good.

**Check access yourself.** `worker.writes` takes no `allows`: it works on the row you give it. So test the metadata of each row you read, as your `run_filter` does, before you write, and that of a `previous` run too.

A call the row refuses raises `InvalidCallError`, as the worker's own method does, and you write nothing. The same arguments always give the same write, but for the `at` in its `event`, so a transaction you try again just calls the method again. `create` and `again` compile the run's graph on your `nodes_for`, so they cost what compiling the graph and writing its new run as JSON cost, a few milliseconds for a graph of ten nodes, but conductor does no I/O in them. The worker's own methods of the same names call these, write through your store, and then go on with the run. The methods of `worker.writes` never do: that is your next call, [after the commit](#after-the-commit).

A `RunWrite` is applied at its `rev`: write `changes`, move `rev` on by one, only while the row is still at `rev`, and insert `event` in the same transaction. The event is a run's `run_end`, as when a decline ends the run.

```python
from conductor_providers import RunWrite


def read_run(connection: sqlite3.Connection, run_id: str) -> StoredRun | None:
    found = connection.execute(f"SELECT {COLUMNS} FROM runs WHERE id = ?", (run_id,)).fetchone()
    return StoredRun(*found) if found else None


def apply_run_write(connection: sqlite3.Connection, run_id: str, write: RunWrite) -> bool:
    """Apply one write inside your open transaction; False when another writer moved the row on first."""
    assignments = "".join(f"{name} = ?, " for name in write.changes)
    changed = connection.execute(
        f"UPDATE runs SET {assignments}rev = rev + 1 WHERE id = ? AND rev = ?", (*write.changes.values(), run_id, write.rev)
    ).rowcount
    if changed and write.event is not None:  # numbered as add_event numbers one
        connection.execute(
            "INSERT INTO events SELECT ?, COALESCE((SELECT MAX(seq) + 1 FROM events WHERE run_id = ?), 0), ?",
            (run_id, run_id, write.event),
        )
    return bool(changed)
```

Here a new ticket and its run are one row, written in one transaction with whatever else the request writes:

```python
import uuid

from conductor import GraphRecord


def open_ticket(path: str, graph: GraphRecord, inputs: dict[str, object], user: str, priority: int) -> str:
    stored = worker.writes.create(graph, inputs, {"user": user}, run_id=uuid.uuid4().hex)
    with closing(sqlite3.connect(path, isolation_level=None)) as connection:
        connection.execute("BEGIN IMMEDIATE")
        # conductor's ten columns by name, from the dataclass, beside yours
        values = {**dataclasses.asdict(stored), "requested_by": user, "priority": priority}
        names = ", ".join(values)
        placeholders = ", ".join(f":{name}" for name in values)
        connection.execute(f"INSERT INTO runs ({names}) VALUES ({placeholders})", values)
        # yours: the other rows of the same request
        connection.execute("COMMIT")
    return stored.id
```

`StoredRun` is a plain dataclass, so your statements never list its ten columns; only your `CREATE TABLE` does. `dataclasses.fields(StoredRun)` names them, as `COLUMNS` above does, and `dataclasses.asdict(stored)` gives them by name, as `open_ticket` inserts them. A model of your own, such as an ORM class with the ten as attributes beside yours, is filled with `Ticket(**dataclasses.asdict(stored), requested_by=user)`, and read back into the row the worker takes like this:

```python
def stored_run(ticket: object) -> StoredRun:
    """The StoredRun of any object of yours that has the ten columns as attributes, such as an ORM row."""
    return StoredRun(**{field.name: getattr(ticket, field.name) for field in dataclasses.fields(StoredRun)})
```

### When a write misses

A write misses when no row is at its `rev`: another writer, such as the worker saving a checkpoint, moved the row on after you read it. Read the row again and call the same method on what you read, so a change made meanwhile, such as a cancel, is never written over:

```python
from collections.abc import Callable


def answer_ticket(path: str, run_id: str, answers: dict[str, object], allows: Callable[[dict[str, str]], bool]) -> bool:
    """Answer the run in a transaction of its own; False when there was nothing to write."""
    with closing(sqlite3.connect(path, isolation_level=None)) as connection:
        while True:
            connection.execute("BEGIN IMMEDIATE")
            row = read_run(connection, run_id)
            if row is None or not allows(json.loads(row.metadata)):  # no such run, or not one this request may see
                connection.execute("ROLLBACK")
                raise LookupError(run_id)  # yours: your 404
            write = worker.writes.answer(row, answers)
            if write is None or apply_run_write(connection, run_id, write):
                connection.execute("COMMIT")
                return write is not None
            connection.execute("ROLLBACK")  # the row moved on: read it again
```

This loop is the one way to write a run in a transaction of yours, in an async host too: read the row, work the write out, apply it, and start again when it misses. An async host does the same with its own session, and calls `worker.writes` on a thread (`asyncio.to_thread`), since `create`, `again`, `answer` and `decline` may compile the graph.

Under `SERIALIZABLE` isolation, as on Postgres, a row that changed after your transaction began makes the `UPDATE` fail with a serialization error rather than miss. Retry the whole transaction then, as you retry any. A `SELECT ... FOR UPDATE` on the row first keeps the worker from writing it until you commit, which you may do, but nothing needs it. Keep the worker's own store [out of a `SERIALIZABLE` transaction](#writing-a-store).

Test your applier once, as you test your store. `check_run_writes` takes the store over the same table and a function that applies one write in a transaction of its own. A sync one is fine:

```python
from conductor_providers.testing import check_run_writes


async def test_run_writes(tmp_path: Path) -> None:
    store = TicketStore(str(tmp_path / "check.db"))

    def apply(run_id: str, write: RunWrite) -> bool:
        with closing(store.connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            written = apply_run_write(connection, run_id, write)
            connection.execute("COMMIT")
            return written

    assert await check_run_writes(store, apply) == []
```

### After the commit

Nothing goes on with a run you wrote until a worker takes it. Leave it to the sweep of a serving worker, or call `worker.resume` with the run's id once the transaction has committed, and the run goes on at once:

```python
from conductor_providers import RunView


async def answer_and_go_on(
    path: str, run_id: str, answers: dict[str, object], allows: Callable[[dict[str, str]], bool]
) -> RunView:
    written = await asyncio.to_thread(answer_ticket, path, run_id, answers, allows)  # your transaction, committed
    if not written:
        return await worker.read(run_id, allows=allows)
    return await worker.resume(run_id, allows=allows)
```

Call it only after the commit. Then a transaction that is rolled back, or tried again, never resumes a run twice, nor on an answer that was never stored. A sweep of another worker may take the run between your commit and the `resume`. That is no error: `resume` returns a run that is running, waits, or has ended for good as it is.

A cancel and a decline go the same way. One whose `RunWrite` has an `event`, the run's `run_end`, has ended the run, and `resume` returns it so. One with no `event` is queued, and `resume` tells the worker that holds the run at once.

After a cancel, a `resume` never makes a call again: a run that failed, stopped or timed out ends `cancelled` as any other, and `writes.cancel` returns `None` only for a run that has ended for good.

**When `writes.answer` or `writes.admit` returns `None`, call `worker.read`, not `resume`.** There were no answers, or the run isn't held, so nothing was written and there is nothing to go on with. If that run failed, a `resume` would make its failed call again.

**A run that failed before your `resume` is tried again.** `resume` goes on with any run that ended early, whether a sweep took it after your commit, or another worker held it while your write was queued. So the node call that failed is made once more, with all its retries. If a failed call must not be made again on its own, leave the run to the sweep and call no `resume`.

### Starting runs when you choose

Make the worker with `hold_runs=True`, and you decide when each run starts: `Worker(store, nodes_for=..., hold_runs=True)`. Every run that would start is then stored held, whichever way it came: by a route of `run_router`, by the worker's own methods, or by a write of `worker.writes`, as `open_ticket` makes one. That covers a new run, a waiting run that takes an answer, and a run that ended early and is resumed. Give every worker on one store the same setting, since each holds only the runs that are started through it.

A held run is `running`, with no lease at all (`lease_until` `None`). No sweep takes it, and a `resume` returns it as it is, on any worker. Its view says `admitted: false`, so you can show it as queued. No worker holds a held run, so it takes an answer or a decline at once, as a waiting run does: an answer leaves it held, and a decline ends it. A cancel ends it `cancelled` at once, with its `run_end`, as it ends a waiting run. A run you have admitted stays admitted until it stops: an answer it takes while it runs doesn't hold it again.

To hold only runs your own code inserts, leave `hold_runs` off. Insert the row from `writes.create` or `writes.again` as `dataclasses.replace(row, owner=None, lease_until=None)`, the row that `hold_runs=True` gives. You admit it in the same way, and every other run starts by itself.

`admit` lets a held run go. `worker.admit` starts the run here, and `writes.admit` writes its lease as already run out, so the next sweep of any worker, or a `resume`, takes it. Admitting a run that isn't held changes nothing. Which runs to admit, and when, is yours: here at most `per_user` runs of one person run at once, and the most urgent go first:

```python
def admit_tickets(path: str, per_user: int) -> list[str]:
    admitted = []
    with closing(sqlite3.connect(path, isolation_level=None)) as connection:
        connection.execute("BEGIN IMMEDIATE")  # one admitter at a time, so the counts hold
        held = connection.execute(
            "SELECT id, requested_by FROM runs WHERE status = 'running' AND lease_until IS NULL ORDER BY priority DESC"
        ).fetchall()
        for run_id, user in held:
            (running,) = connection.execute(
                "SELECT COUNT(*) FROM runs WHERE requested_by = ? AND status = 'running' AND lease_until IS NOT NULL",
                (user,),
            ).fetchone()
            row = read_run(connection, run_id)
            write = None if row is None or running >= per_user else worker.writes.admit(row)
            if write is not None and apply_run_write(connection, run_id, write):
                admitted.append(run_id)
        connection.execute("COMMIT")
    return admitted  # yours: `await worker.resume(run_id, ...)` for each after the commit, or leave them to the sweep
```

An admit writes the same to every held run: `changes` of `{"owner": None, "lease_until": 0.0}`, the lease of a run any worker may take, and no `event`, and it moves `rev` on. That write, and what makes a run held, a `status` of `running` with a `lease_until` of null, are part of the store's contract. So one `UPDATE` can admit many runs at once:

```python
def admit_every_held(path: str) -> int:
    with closing(sqlite3.connect(path, isolation_level=None)) as connection:
        return connection.execute(
            "UPDATE runs SET owner = NULL, lease_until = 0.0, rev = rev + 1 WHERE status = 'running' AND lease_until IS NULL"
        ).rowcount
```

Test it against `worker.writes.admit`, row for row, on runs of every kind: held, waiting, and running once admitted. Each row your `UPDATE` admits must be the row `writes.admit` writes, and each row it returns `None` for must be left as it was, so your test fails if your `UPDATE` or what an admit writes ever drifts:

```python
def test_admit_every_held(path: str, run_ids: list[str]) -> None:
    with closing(sqlite3.connect(path)) as connection:
        rows = [row for row in (read_run(connection, run_id) for run_id in run_ids) if row is not None]
    assert len(rows) == len(run_ids)
    writes = [worker.writes.admit(row) for row in rows]
    assert all(write is None or write.event is None for write in writes)
    expected = [
        row if write is None else dataclasses.replace(row, **write.changes, rev=write.rev + 1)
        for row, write in zip(rows, writes, strict=True)
    ]
    admit_every_held(path)
    with closing(sqlite3.connect(path)) as connection:
        assert [read_run(connection, row.id) for row in rows] == expected
```

A held run is `running`, so a cleanup of old runs must leave it alone, as it leaves every running run.

### Starting a run at once

Under `hold_runs`, a run your own code starts or answers is held like any other. To start it at once, let it go in the write itself:

```python
def let_go(stored: StoredRun) -> StoredRun:
    """The row of a new run, to insert so that a worker may take it."""
    admit = worker.writes.admit(stored)
    return stored if admit is None else dataclasses.replace(stored, **admit.changes)


def answer_and_let_go(row: StoredRun, answers: dict[str, object]) -> RunWrite | None:
    """An answer that lets the run go too, as one write. A run that was held before stays held."""
    write = worker.writes.answer(row, answers)
    was_held = worker.writes.admit(row) is not None
    if write is None or was_held:
        return write
    admit = worker.writes.admit(dataclasses.replace(row, **write.changes))
    return write if admit is None else dataclasses.replace(write, changes={**write.changes, **admit.changes})
```

Insert the row `let_go` gives, or apply the write `answer_and_let_go` gives, then commit, then call `worker.resume`. If your process dies after the commit, the next sweep of any worker starts the run.

Don't call `worker.create` or `worker.answer` and then `worker.admit` for this. They are two writes, and a process that dies between them leaves the run held, where no sweep takes it: it waits until you admit it. A run that was held before your answer waits for its turn under your limit, so leave it to `admit_tickets`, or it passes the limit.

A run that ended early has no such write. `worker.resume` holds it, and `worker.admit` then starts it. If the process dies between the two, the run shows `admitted: false` until you admit it.

### Reading a run from your table

`RunView.of_row(row)` is the run's view, made from a row you read, with no I/O: what `worker.read` and every route answer with, its `cause`, `progress` and `admitted` included. So a sync route of yours says why a run failed, or whether it waits to be admitted, from your own table:

```python
def read_ticket(path: str, run_id: str) -> RunView:
    with closing(sqlite3.connect(path)) as connection:
        row = read_run(connection, run_id)
    if row is None:
        raise LookupError(run_id)  # yours: your 404
    return RunView.of_row(row)
```

A list of runs needn't load each run's `graph` and `run`, which can be megabytes. The view is made from `id`, `metadata`, `state`, `outcome` and `lease_until` alone, so select an empty text for those two:

```python
def list_tickets(path: str, user: str) -> list[RunView]:
    """The user's runs, each with its status, what waits in it and its progress."""
    columns = "id, '', metadata, '', status, state, outcome, rev, owner, lease_until"  # no graph and no run
    with closing(sqlite3.connect(path)) as connection:
        rows = connection.execute(f"SELECT {columns} FROM runs WHERE requested_by = ?", (user,)).fetchall()
    return [RunView.of_row(StoredRun(*row)) for row in rows]
```

Your queries can name the statuses by conductor's three groups of `RunStatus`, so none of them restates which status is which: `RUN_GOING_ON`, a run that hasn't ended; `RUN_ENDED_EARLY`, a run a `resume` goes on from; and `RUN_ENDED_FOR_GOOD`, a run nothing resumes, whose `run` you may move to other storage. `python -m conductor.about serving-runs` says which statuses a stored run can have. Each group is a tuple of statuses, so it binds as the parameters of an `IN`:

```python
from conductor import RUN_GOING_ON


def open_tickets(path: str, user: str) -> list[str]:
    """The ids of the user's runs that haven't ended."""
    marks = ", ".join("?" for _ in RUN_GOING_ON)
    with closing(sqlite3.connect(path)) as connection:
        found = connection.execute(
            f"SELECT id FROM runs WHERE requested_by = ? AND status IN ({marks})", (user, *RUN_GOING_ON)
        ).fetchall()
    return [run_id for (run_id,) in found]
```
