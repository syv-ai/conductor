"""Tests of ``SqliteRunStore``: what a worker needs of a store, on one file that several processes share.

``test_serving_runs.py`` serves runs on it from two uvicorn processes, one of them killed.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from sqlite3 import Connection
from subprocess import PIPE, Popen
from typing import Any

import pytest
from conductor import NodeRegistry, make_graph
from conductor_providers import RunStore, RunView, SqliteRunStore, StoredRun, Worker
from conductor_providers.testing import check_run_store
from pytest import MonkeyPatch

from tests.test_providers.in_memory import EVERY_RUN

PAGE = Path(__file__).parents[2] / "docs" / "serving-runs.md"

#: Opens the file when every process has said it is ready, then moves the run on ``10`` times, each with an event, and
#: adds an event of its own after each. A write that loses to another process's is worked out again.
_WRITER = """
import asyncio, sys
from conductor_providers import SqliteRunStore

print("ready", flush=True)
sys.stdin.readline()
store = SqliteRunStore(sys.argv[1])


async def write():
    for _ in range(10):
        while True:
            row = await store.get("run")
            if await store.update("run", row.rev, {"state": '{"by": "%s"}' % sys.argv[2]}, '"update"'):
                break
        assert await store.add_event("run", "owner", '"add_event"')


if sys.argv[2] != "opens":
    asyncio.run(write())
"""


def _row(run_id: str, *, owner: str | None = None, lease_until: float | None = None) -> StoredRun:
    return StoredRun(run_id, "{}", "{}", "{}", "running", "{}", "{}", 0, owner, lease_until)


def _together(path: Path, names: list[str]) -> list[str]:
    """Runs ``_WRITER`` in a process for each name, all started at one moment, and returns what each wrote as an
    error."""
    processes = [
        Popen(
            [sys.executable, "-c", _WRITER, str(path), name],
            stdin=PIPE,
            stdout=PIPE,
            stderr=PIPE,
            text=True,
        )
        for name in names
    ]
    for process in processes:
        assert process.stdout is not None and process.stdout.readline() == "ready\n"
    for process in processes:
        assert process.stdin is not None
        process.stdin.write("\n")
        process.stdin.flush()
    return [process.communicate(timeout=60)[1] for process in processes]


async def test_it_does_what_the_worker_relies_on(tmp_path: Path) -> None:
    store: RunStore = SqliteRunStore(tmp_path / "runs.db")

    assert await check_run_store(store) == []


def test_processes_that_open_a_new_file_at_once_all_get_it(tmp_path: Path) -> None:
    for attempt in range(5):
        assert _together(tmp_path / f"{attempt}.db", ["opens"] * 6) == [""] * 6


async def test_writes_of_several_processes_to_one_run_each_land_once(tmp_path: Path) -> None:
    store = SqliteRunStore(tmp_path / "runs.db")
    await store.create(_row("run", owner="owner", lease_until=0.0))

    assert (
        await asyncio.to_thread(_together, tmp_path / "runs.db", ["a", "b", "c", "d"]) == [""] * 4
    )

    row = await store.get("run")
    assert row is not None and row.rev == 40
    events = await store.events("run", -1)
    assert [number for number, _ in events] == list(range(80))
    assert sorted(body for _, body in events) == ['"add_event"'] * 40 + ['"update"'] * 40


async def test_a_run_goes_on_in_a_store_opened_again_and_a_host_reads_its_row(
    tmp_path: Path,
) -> None:
    registry = NodeRegistry()

    @registry.node("shout", title="Shout", description="For a test.")
    def shout(text: str) -> str:
        return text.upper()

    path = tmp_path / "runs.db"
    never_served: Worker[Any, Any] = Worker(SqliteRunStore(path), nodes_for=lambda _: registry)
    stored = never_served.writes.create(
        make_graph(shout), {"text": "a"}, {"user": "anna"}, run_id="r1"
    )
    await SqliteRunStore(path).create(stored)

    worker: Worker[Any, Any] = Worker(SqliteRunStore(path), nodes_for=lambda _: registry)
    async with worker.serving():
        async for _ in await worker.events("r1", allows=EVERY_RUN):
            pass

    with closing(sqlite3.connect(path)) as connection:
        (row,) = connection.execute(
            "SELECT * FROM runs WHERE json_extract(metadata, '$.user') = 'anna'"
        ).fetchall()
    view = RunView.of_row(StoredRun(*row))
    assert (view.status, view.outputs) == ("complete", {"result": "A"})


@pytest.mark.parametrize("path", [":memory:", ""])
def test_a_database_its_connections_cant_share_is_refused(path: str) -> None:
    """Each call opens a connection of its own, so each would find an empty database."""
    with pytest.raises(ValueError, match="give SqliteRunStore the path of a file"):
        SqliteRunStore(path)


async def test_the_store_stays_on_its_file_when_the_process_changes_directory(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    store = SqliteRunStore("runs.db")
    await store.create(_row("run"))
    (tmp_path / "elsewhere").mkdir()

    monkeypatch.chdir(tmp_path / "elsewhere")

    assert await store.get("run") == _row("run")
    assert list(Path.cwd().iterdir()) == []


async def test_the_sweep_finds_the_runs_due_by_an_index(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Without one, each sweep reads past every run ever stored. The plan is asked of the statement the store runs."""
    path, connect, ran = tmp_path / "runs.db", sqlite3.connect, list[str]()
    store = SqliteRunStore(path)

    def traced(*args: Any, **kwargs: Any) -> Connection:
        connection = connect(*args, **kwargs)
        connection.set_trace_callback(ran.append)
        return connection

    monkeypatch.setattr(sqlite3, "connect", traced)
    assert await store.expired(0.0) == []
    monkeypatch.undo()

    (statement,) = ran
    with closing(connect(path)) as connection:
        plan = connection.execute(f"EXPLAIN QUERY PLAN {statement}").fetchall()
    assert [step for *_, step in plan] == [
        "SEARCH runs USING INDEX runs_lease_until (lease_until<?)"
    ]


async def test_the_pages_sql_lists_a_users_runs_and_deletes_a_stopped_one_with_its_events(
    tmp_path: Path,
) -> None:
    blocks = re.findall(r"```python\n(.*?)```", PAGE.read_text(), re.S)
    page: dict[str, Any] = {}
    for block in blocks:
        if "def runs_of(" in block or "def delete_run(" in block:
            exec(compile(block, "serving runs: SQL", "exec"), page)  # noqa: S102
    path = str(tmp_path / "runs.db")
    store = SqliteRunStore(path)
    for run_id, user in (("r1", "anna"), ("r2", "bo")):
        row = dataclasses.replace(_row(run_id, owner="w"), metadata=json.dumps({"user": user}))
        await store.create(row)
        assert await store.add_event(run_id, "w", '"old"')

    assert page["runs_of"](path, "anna") == [("r1", "running")]
    assert page["delete_run"](path, "r1") is False
    assert await store.update("r1", 0, {"status": "complete"})
    assert page["delete_run"](path, "r1") is True
    assert page["delete_run"](path, "r1") is False
    assert page["runs_of"](path, "anna") == []

    await store.create(_row("r1"))
    assert (await store.events("r1", -1), len(await store.events("r2", -1))) == ([], 1)
