"""``SqliteRunStore``: a ``RunStore`` in one SQLite file, for a host whose processes run on one machine.

It is written with the standard library alone. Each call opens a connection of its own, on a thread, so any number of
tasks, workers and processes use one file at once. The file is in SQLite's WAL mode, so a reader never waits for a
writer, and a writer waits for its turn.

A host that wants columns of its own beside a run's, or writes runs in transactions of its own, writes a store of its
own, as https://syv-ai.github.io/conductor/runs-in-your-database/ shows.
"""

from __future__ import annotations

import asyncio
import dataclasses
import os
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from os import PathLike
from sqlite3 import Connection, OperationalError

from conductor_providers.store import RunChanges, StoredRun

#: The ten columns of a run's row, in the order of ``StoredRun``'s fields.
_COLUMNS = ", ".join(field.name for field in dataclasses.fields(StoredRun))

#: The seconds a call waits for the calls of other tasks and processes that write to the file.
_WAIT = 30.0

#: The index keeps ``expired`` from reading every run ever stored, each past its megabytes of ``run``.
_TABLES = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, graph TEXT, metadata TEXT, run TEXT, status TEXT, state TEXT, outcome TEXT, rev INTEGER,
    owner TEXT, lease_until REAL
);
CREATE INDEX IF NOT EXISTS runs_lease_until ON runs (lease_until) WHERE lease_until IS NOT NULL;
CREATE TABLE IF NOT EXISTS events (run_id TEXT, seq INTEGER, body TEXT, PRIMARY KEY (run_id, seq));
"""

#: Appends an event to a run, numbered one past the run's last, the first ``0``.
_APPEND = (
    "INSERT INTO events SELECT :run_id, "
    "COALESCE((SELECT MAX(seq) + 1 FROM events WHERE run_id = :run_id), 0), :body"
)


def _switched_to_wal(connection: Connection) -> str:
    """The journal mode of the file once it is asked to be ``wal``, which it keeps for every later connection.

    When several processes open a new file at once, SQLite refuses the switch to all but one of them, and doesn't wait
    as it does for a write. So the switch is tried again until ``_WAIT`` has passed.

    Raises:
        sqlite3.OperationalError: The file can't be opened or written, or was busy all that time.
    """
    until = time.monotonic() + _WAIT
    while True:
        try:
            (mode,) = connection.execute("PRAGMA journal_mode = WAL").fetchone()
            return str(mode)
        except OperationalError as error:
            if error.sqlite_errorcode != sqlite3.SQLITE_BUSY or time.monotonic() > until:
                raise
        time.sleep(0.01)


class SqliteRunStore:
    """A ``RunStore`` in one SQLite file, which several processes on one machine may share.

    ``Worker(SqliteRunStore("runs.db"), nodes_for=...)`` keeps its runs in ``runs.db``. The file and its tables are
    made if they aren't there. It has to be on a local disk: SQLite can't share a file over a network.

    The table ``runs`` has a column for each field of ``StoredRun``, and ``events`` has ``run_id``, ``seq`` and
    ``body``. A host may read both with SQL of its own, such as to list the runs of one user, and delete runs that
    aren't ``running``, each with its events in one transaction. Every other write goes through a ``Worker``.

    For columns of your own beside a run's, writes in your own transactions, or another database, write a ``RunStore``
    of your own.

    Args:
        path: The file.

    Raises:
        ValueError: SQLite can't share the database between connections, such as one in memory (``":memory:"``).
        sqlite3.OperationalError: The file can't be opened or written.
    """

    def __init__(self, path: str | PathLike[str]) -> None:
        self._path: str | PathLike[str] = path
        with closing(self._connection()) as connection:
            if _switched_to_wal(connection) != "wal":
                raise ValueError(
                    f"SQLite can't share the database {str(path)!r} between connections; give SqliteRunStore the path "
                    "of a file on a local disk"
                )
            connection.executescript(_TABLES)
        # a later os.chdir leaves the store on the file it opened
        self._path = os.path.abspath(path)

    def _connection(self) -> Connection:
        """A new connection, on which each statement is a transaction of its own but after a ``BEGIN``."""
        return sqlite3.connect(self._path, timeout=_WAIT, isolation_level=None)

    async def _on_a_thread[T](self, act: Callable[[Connection], T]) -> T:
        """What ``act`` gives, called off the event loop on a connection of its own."""

        def acted() -> T:
            with closing(self._connection()) as connection:
                return act(connection)

        return await asyncio.to_thread(acted)

    async def create(self, run: StoredRun) -> None:
        """``RunStore.create``."""
        values = dataclasses.astuple(run)
        marks = ", ".join("?" for _ in values)
        await self._on_a_thread(
            lambda connection: connection.execute(
                f"INSERT INTO runs ({_COLUMNS}) VALUES ({marks})", values
            )
        )

    async def get(self, run_id: str) -> StoredRun | None:
        """``RunStore.get``."""
        found = await self._on_a_thread(
            lambda connection: connection.execute(
                f"SELECT {_COLUMNS} FROM runs WHERE id = ?", (run_id,)
            ).fetchone()
        )
        return None if found is None else StoredRun(*found)

    async def update(
        self, run_id: str, rev: int, changes: RunChanges, event: str | None = None
    ) -> bool:
        """``RunStore.update``. The row and the event are written in one transaction."""
        assignments = "".join(f"{name} = ?, " for name in changes)

        def write(connection: Connection) -> bool:
            connection.execute("BEGIN IMMEDIATE")
            written = connection.execute(
                f"UPDATE runs SET {assignments}rev = rev + 1 WHERE id = ? AND rev = ?",
                (*changes.values(), run_id, rev),
            ).rowcount
            if written and event is not None:
                connection.execute(_APPEND, {"run_id": run_id, "body": event})
            connection.execute("COMMIT")
            return bool(written)

        return await self._on_a_thread(write)

    async def expired(self, now: float) -> list[StoredRun]:
        """``RunStore.expired``."""
        found = await self._on_a_thread(
            lambda connection: connection.execute(
                f"SELECT {_COLUMNS} FROM runs WHERE lease_until < ?", (now,)
            ).fetchall()
        )
        return [StoredRun(*values) for values in found]

    async def add_event(self, run_id: str, owner: str, body: str) -> bool:
        """``RunStore.add_event``. The owner is checked in the statement that appends the event."""
        added = await self._on_a_thread(
            lambda connection: (
                connection.execute(
                    f"{_APPEND} WHERE EXISTS (SELECT 1 FROM runs WHERE id = :run_id AND owner = :owner)",
                    {"run_id": run_id, "owner": owner, "body": body},
                ).rowcount
            )
        )
        return bool(added)

    async def events(self, run_id: str, after: int) -> list[tuple[int, str]]:
        """``RunStore.events``."""
        return await self._on_a_thread(
            lambda connection: connection.execute(
                "SELECT seq, body FROM events WHERE run_id = ? AND seq > ? ORDER BY seq",
                (run_id, after),
            ).fetchall()
        )
