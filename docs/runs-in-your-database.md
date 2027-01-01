# Runs in your own database

Do you already have a database, such as Postgres? You can keep your [runs](glossary.md#run) there too, by writing a [store](glossary.md#store): a small class with six methods.

It's worth it when you want one of these:

- The runs in the same database as everything else.
- Columns of your own beside a run, such as who asked for it and how urgent it is.
- To create or answer a run in the same transaction as your own rows.

If you need none of that, and run on one machine, use `SqliteRunStore`. It does the job, and you can skip this page.

## Writing a store

The [worker](glossary.md#worker) keeps each run as one row. Your store reads and writes rows, and has these methods:

| Method | What it does |
|---|---|
| `create(run)` | Inserts a row |
| `get(run_id)` | Reads a row |
| `update(run_id, rev, changes, event)` | Changes a row, but only if nobody else did first |
| `expired(now)` | Lists the rows whose lease has run out |
| `add_event(run_id, owner, body)` | Adds an event to a run |
| `events(run_id, after)` | Reads a run's events |

Here is one on SQLite, for a table you make yourself. One on Postgres looks the same:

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

### The ten columns

A row is a `StoredRun`, a dataclass with ten fields. Conductor reads and writes those ten, and the table is yours. It can have other columns too.

| Column | What it's for |
|---|---|
| `id` | The run's id |
| `rev` | A number that goes up by one each time the row is written |
| `owner` | Which worker has the run. It's a new id, 32 hex digits, each time a worker takes it |
| `lease_until` | When the worker's hold on the run ends |
| `status`, `metadata` | For your own queries, such as the runs that wait for one person |
| `graph`, `run`, `state`, `outcome` | JSON that the worker writes and reads |

Your store only has to understand the first four. Keep the JSON as text or as `jsonb`, or in any other form that reads back as the same JSON value.

!!! tip
    `metadata` is written once, by `create`. You may keep it as typed columns of your own, and put it together in a `SELECT` or a view. `get` and `expired` must then give back the same JSON value that `create` got.

### The one rule

Look at the `WHERE` in `update`. It writes only if the row is still at the `rev` it was given, and then `rev` goes up by one.

That's what lets many workers share one run safely. If two of them read the same row and both write, the second one loses. It gets a `False`, reads the row again, and decides what to do from there.

### An event that comes with an update

Sometimes `update` gets an `event` too. That's the run's `run_end`, and it has to land together with the row that says how the run stopped. So write both in one transaction, and add the event only if the row was written.

Number it as `add_event` does. But don't check the owner for it: the `rev` has already decided who wins.

!!! info
    A store whose `update` has no `event` parameter is refused with a `TypeError` when you make the worker.

### Test your store

You can test it all with one line. `check_run_store` gives you one message for each mistake it finds, such as `"update: wrote at rev 1 while the run was at rev 2; write only while the run is at the rev given"`:

```python
from pathlib import Path

from conductor_providers.testing import check_run_store


async def test_run_store(tmp_path: Path) -> None:
    assert await check_run_store(OwnRunStore(str(tmp_path / "check.db"))) == []
```

Run it on an empty database of the test's own, and on a store set up the way you serve with it.

!!! note "If your `id` is a UUID column"
    The worker's ids are UUIDs written as 32 hex digits, such as `"9b2c6f1e4d3a4f0e8c7b6a5d4e3f2a1b"`. Give each one back in that form: `UUID(value).hex` in Python, or `replace(id::text, '-', '')` in SQL. `str(UUID)` and `uuid::text` put hyphens in, and then the worker can't find the run.

!!! note "If your metadata is in typed columns"
    The check creates runs with the metadata `{"user": "Zoë"}`. If your store can't keep that, give the check some it can: `check_run_store(store, metadata=Member(user="anna", team="a"))`.

### What the worker expects

- **It calls your store from several tasks at once.** So use a pool of connections, or one connection behind a lock.
- **An exception means the database is down.** So raise only when it is. For "the row moved on", return `False`.
- **A `running` run is never deleted.** When to delete old runs is up to you.
- **Each method is one statement**, and an `update` with an event is one transaction. READ COMMITTED is enough, and so is the default of a database that has no such level, such as SQLite.

!!! warning
    Never run the worker's store inside a `SERIALIZABLE` transaction of yours. When two workers race for a run there, the database raises an error for the one that loses. The worker takes it for an outage, and the run waits until its lease has run out. `check_run_store` can't see your isolation level, but it does send calls at the same time, and tells you about any that raises.

!!! tip
    A store on one connection, inside a savepoint that is never committed, is fine for [`resume_here`](serving-runs.md#testing) in a test. It isn't for `check_run_store`.

### Move large runs away

The `run` column can be megabytes. Once a run is `complete`, `cancelled` or `declined`, nothing goes on with it, and you may move its `run` somewhere cheaper, such as object storage.

`get` must still give it back, because `worker.again` and `create(..., previous=)` load it. They fail with `saved_run_unreadable` if `get` gives anything else.

`worker.read` and what the routes give never need it. Leave `run` in place for a run that may still be answered or resumed.

### Reading what waits

Your store may read one of the JSON columns: `outcome`. Use it to send a reminder, or to list what waits for a person:

```text
outcome = RunOutcome.model_validate_json(changes["outcome"])
```

It has:

- `waiting`: the [questions](glossary.md#question) that wait, each a `Waiting` with the `id` to answer it by.
- `outputs`: the graph's outputs by name, once the run is complete. Before that, `None`.
- `failed_calls`: the problems of the calls the run went on without.

!!! warning
    `changes` has an `outcome` only when it may have changed. When it isn't there, leave the column as it is. That goes for every column: write those that `changes` has, and never `NULL` for one it doesn't have. `check_run_store` tests it.

Here is a store that notes when each question started waiting, so you can find those that have waited too long:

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

`overdue` also looks at the run's `outcome` as it is now. So a question that was answered, or whose run has ended, isn't in the list any more, and you never have to delete a note.

Why is the note kept by the part of the id before the `~`? The part after it changes when you deploy a change to the node's code. The part before it is the call, and a call that was answered never asks again in its run. So the question keeps its waiting time across a deploy.

!!! note
    Each `Waiting` carries the inputs of the call that asks, so `outcome` can be large. That's why it's written only when:

    - the run stops
    - the run takes an answer while no worker has it
    - a worker has taken the run, and saves it for the first time
    - another call has asked, or has failed and been skipped

    How far the run is changes all the time, so it isn't in `outcome`. Get it with `RunView.of_row(row).progress`, as in [Reading a run from your table](#reading-a-run-from-your-table).

    Leave `state` alone. It's the worker's own, and can change in any release.

## One table, written in your own transactions

Say your app has tickets, and each ticket is a run. You want to save the ticket and its run together: both, or neither.

Then put them in one row. It's your table, with your columns beside conductor's ten:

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

Here `requested_by` and `priority` are yours. The store names the ten columns in every statement, so it leaves yours alone.

Now there are two kinds of writes to a row:

- **Yours.** You create a run, answer it, decline, cancel or admit it. These go in your own transaction. `worker.writes` works out what to write, and you write it.
- **The worker's.** It takes a run, saves it, renews its lease, ends it and adds events. These go through your store, and you don't have to think about them.

### Your writes

`worker.writes` has the same actions as the worker, but it does no I/O. Two of them give you a new row to insert, as a `StoredRun`:

- `create(graph, inputs, metadata, run_id=..., previous=None)`
- `again(row, inputs, metadata, run_id=..., forget=())`

You choose the `run_id`. `previous` is the row of the earlier run, not its id.

The others take a row you have read, and give you a `RunWrite`, with `rev`, `changes` and `event`:

- `answer(row, answers)`
- `decline(row, waiting_id, reason=None)`
- `cancel(row, reason=None)`
- `admit(row)`

They return `None` when there is nothing to write, such as a cancel of a run that is over for good.

!!! warning "Check access yourself"
    `worker.writes` takes no `allows`. It works on the row you give it. So check the metadata of each row you read, that of a `previous` run too, as your `run_filter` does.

If the run refuses what you ask, such as a wrong answer, you get an `InvalidCallError`, and there is nothing to write.

To apply a `RunWrite`, do what your store's `update` does: write `changes` only if the row is still at `rev`, move `rev` on by one, and insert the `event`, all in one transaction:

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

And this saves a new ticket and its run in one row, in one transaction with whatever else the request writes:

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

!!! info
    `create` and `again` check the graph against your [nodes](glossary.md#node). That takes a few milliseconds for a graph of ten nodes.

    If your transaction is tried again, call the method again. The same arguments give the same write, but for the time in its `event`.

### With an ORM

`StoredRun` is a plain dataclass. So you never have to list the ten columns, except in your `CREATE TABLE`.

Say you have an ORM class `Ticket`, with the ten as attributes beside yours. You fill one with `Ticket(**dataclasses.asdict(stored), requested_by=user)`. And this takes you back to the row that `worker.writes` wants:

```python
def stored_run(ticket: object) -> StoredRun:
    """The StoredRun of any object of yours that has the ten columns as attributes, such as an ORM row."""
    return StoredRun(**{field.name: getattr(ticket, field.name) for field in dataclasses.fields(StoredRun)})
```

### When a write misses

Between your read and your write, someone else may have written the row, such as the worker saving the run. Then your write changes no row.

Read the row again, and call the method again on what you read. That way, a cancel that came in between is never written over:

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

This loop is how you do every write of your own: read, work it out, apply, and start over if it missed.

In an async app, do the same with your own session. Call `worker.writes` on a thread, with `asyncio.to_thread`, since most of its methods may compile the graph.

!!! note "On Postgres"
    Under `SERIALIZABLE`, the `UPDATE` fails with a serialization error instead of missing. Try the whole transaction again, as you would for any other.

    You may lock the row first with `SELECT ... FOR UPDATE`. Then the worker can't write it until you commit. But you don't need to.

    Keep the worker's own store [out of a `SERIALIZABLE` transaction](#what-the-worker-expects).

Test what you wrote with `check_run_writes`. Give it your store, and a function that applies one write in a transaction of its own. It may be a plain `def`:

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

You have written the run, but that doesn't start it. The next sweep of a serving worker does, within 10 seconds by default.

If you don't want to wait, call `worker.resume` once the transaction has committed:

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

Always commit first. Then a transaction that is rolled back never starts a run.

Another worker may get to the run before your `resume` does. That's fine: you get the run back as it is.

It's the same for a cancel and a decline. If the `RunWrite` had an `event`, the run has ended, and `resume` gives it back so. If it had none, it's queued. If this worker has the run, `resume` tells it at once. Another worker hears it the next time it saves the run or renews its hold on it, so within 10 seconds by default.

!!! warning "When there was nothing to write"
    If `writes.answer` or `writes.admit` returns `None`, call `worker.read`, not `worker.resume`. Otherwise, if the run had failed, `resume` would make its failed call again.

!!! warning "A run that failed is tried again"
    `resume` goes on with any run that ended early. Say a worker takes your run right after the commit, and it fails before your `resume` gets there. Then the call that failed is made once more, with all its retries. If that must not happen, don't call `resume`, and leave the run to the sweep.

    After a cancel you needn't worry: a `resume` then never makes a call again.

### Starting runs when you choose

Maybe each person should have two runs going at a time, and the urgent ones should go first. Then make the worker with `hold_runs=True`:

```text
worker = Worker(store, nodes_for=..., hold_runs=True)
```

Now no run starts before you say so. Every run that would start is **held** instead: a new one, one that was waiting and got its answer, and one that failed and is resumed. It doesn't matter if it came from a route, from the worker's methods or from `worker.writes`.

!!! warning
    Give every worker on the store the same setting. A worker holds only the runs that are started through it.

To let a held run go, admit it:

- `worker.admit(run_id, allows=...)` starts it at once.
- `worker.writes.admit(row)` gives you the write, for a transaction of yours. The next sweep, or a `resume`, then starts it.

Which runs to admit, and when, is up to you. Here each person has at most `per_user` runs going, and the most urgent go first:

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

What a held run is like:

- It's `running`, and its `lease_until` is null. No sweep takes it, and a `resume` gives it back as it is.
- Its view says `admitted: false`, so you can show it as queued.
- It takes an answer at once, and is still held after. A decline or a cancel ends it at once.
- Once you have admitted it, it stays admitted until it stops. An answer it gets while it runs doesn't hold it again.

!!! tip
    If you clean up old runs, remember that a held run is `running`. Leave it alone, like the others.

### Admit many at once

An admit writes the same to every held run: `owner` is null, `lease_until` is `0.0`, and `rev` goes up by one. There is no event. You can rely on that, and on what makes a run held: `status` is `running` and `lease_until` is null.

So one `UPDATE` can admit them all:

```python
def admit_every_held(path: str) -> int:
    with closing(sqlite3.connect(path, isolation_level=None)) as connection:
        return connection.execute(
            "UPDATE runs SET owner = NULL, lease_until = 0.0, rev = rev + 1 WHERE status = 'running' AND lease_until IS NULL"
        ).rowcount
```

Test it against `worker.writes.admit`, on runs that are held, that wait, and that were admitted already. Then your test fails if the two ever come apart:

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

### Hold only some runs

If you only want to hold some of the runs your own code inserts, leave `hold_runs` off. Insert the row from `writes.create` or `writes.again` like this:

```text
dataclasses.replace(row, owner=None, lease_until=None)
```

That's the same row `hold_runs=True` gives. You admit it in the same way, and every other run starts by itself.

### Starting a run at once

With `hold_runs=True`, the runs your own code starts are held too. To start one at once, admit it in the same write:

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

Insert the row `let_go` gives, or apply the write `answer_and_let_go` gives. Then commit, and call `worker.resume`. If your process dies after the commit, the next sweep starts the run.

!!! warning
    Don't call `worker.create` or `worker.answer`, and then `worker.admit`. Those are two writes. If the process dies between them, the run stays held until you admit it.

A run that was held before the answer stays held here. It's waiting for its turn, so let `admit_tickets` take it. Otherwise it gets past your limit.

For a run that ended early there is no such write. Call `worker.resume`, which holds it, and then `worker.admit`. If the process dies between the two, the run says `admitted: false` until you admit it.

### Reading a run from your table

To show a run, you don't need to ask the worker. `RunView.of_row(row)` makes the same view from a row you have read, with its `cause`, `progress` and `admitted`. It does no I/O, so it works in a sync route too:

```python
def read_ticket(path: str, run_id: str) -> RunView:
    with closing(sqlite3.connect(path)) as connection:
        row = read_run(connection, run_id)
    if row is None:
        raise LookupError(run_id)  # yours: your 404
    return RunView.of_row(row)
```

For a list of runs, leave out the two large columns. The view doesn't need `graph` or `run`, so select an empty text for each:

```python
def list_tickets(path: str, user: str) -> list[RunView]:
    """The user's runs, each with its status, what waits in it and its progress."""
    columns = "id, '', metadata, '', status, state, outcome, rev, owner, lease_until"  # no graph and no run
    with closing(sqlite3.connect(path)) as connection:
        rows = connection.execute(f"SELECT {columns} FROM runs WHERE requested_by = ?", (user,)).fetchall()
    return [RunView.of_row(StoredRun(*row)) for row in rows]
```

Conductor has three groups of statuses, so you don't have to write them out in your queries:

| Group | The run |
|---|---|
| `RUN_GOING_ON` | hasn't ended |
| `RUN_ENDED_EARLY` | ended, and a `resume` can go on with it |
| `RUN_ENDED_FOR_GOOD` | is over, and you may move its `run` to other storage |

Each is a tuple, so you can use it in an `IN`:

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

`python -m conductor.about serving-runs` says which statuses a stored run can have.

## Recap

- A store is six methods over one row per run. `update` writes only if `rev` is what you read.
- Test it with `check_run_store`.
- For a transaction of your own: work the write out with `worker.writes`, apply it, commit, then call `worker.resume`.
- With `hold_runs=True`, you decide when each run starts.
- `RunView.of_row` shows a run from a row in your table.
