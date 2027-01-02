"""Runs the app from ``docs/serving-runs.md`` as written, on real uvicorn workers that share one SQLite file.

Each worker is its own process. It runs the page's Python blocks in order, as one module, with the test nodes added
and a shorter lease and checkpoint. Killing a worker sends ``SIGKILL``, so its lease runs out the way a crashed
process's would. A deploy sends ``SIGTERM``, so uvicorn shuts the app down cleanly.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import socket
import sqlite3
import sys
import time
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager, closing
from datetime import datetime, timedelta
from pathlib import Path
from signal import Signals
from subprocess import PIPE, Popen
from types import ModuleType
from typing import Any

import pytest
from conductor import Graph, Run, make_graph
from fastapi.testclient import TestClient
from pytest import MonkeyPatch

from tests.test_providers.served_nodes import served as served_nodes

httpx = pytest.importorskip("httpx")
pytest.importorskip("uvicorn")

PAGE = Path(__file__).parents[2] / "docs" / "serving-runs.md"
HERE = Path(__file__).parent

#: Code added to the end of the page's app for the tests: the test nodes, a node ``who`` that returns the user in the
#: run's context, and the user taken from the ``x-user`` header. ``_app_source`` also shortens the lease and the
#: checkpoint.
_TEST_SETTINGS = """
from conductor import Context
from fastapi import Header

from served_nodes import served

registry.add_subregistry(served)


@registry.node("who", title="Who", description="For a test.")
def who(ctx: Context[HostContext]) -> str:
    return ctx.user


def header_user(x_user: Annotated[str, Header()] = "anna") -> str:
    return x_user


app.dependency_overrides[current_user] = header_user
"""


def _app_source() -> str:
    blocks = re.findall(r"```python\n(.*?)```", PAGE.read_text(), re.S)
    source = "\n".join(blocks)
    settings = (
        'lease=0.6, checkpoint_every=0.05, timeout=float(os.environ.get("RESUME_TIMEOUT", "300")),'
    )
    worker = '\nworker = Worker(\n    SqliteRunStore("runs.db"),\n'
    assert source.count(worker) == 1
    return "import os\n" + source.replace(worker, f"{worker}    {settings}\n", 1) + _TEST_SETTINGS


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class Worker:
    """One uvicorn process that serves the page's app."""

    def __init__(self, directory: Path, **environment: str) -> None:
        self.port = _free_port()
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(directory), str(HERE)]),
            **environment,
        }
        self.process = Popen(
            [
                sys.executable,
                "-m",
                "uvicorn_for_a_test",
                "served_app:app",
                "--port",
                str(self.port),
                "--log-level",
                "warning",
            ],
            cwd=directory,
            env=env,
            # open for as long as this process is there
            stdin=PIPE,
        )
        self.client = httpx.AsyncClient(base_url=f"http://127.0.0.1:{self.port}", timeout=30)

    def wait_until_serving(self) -> None:
        for _ in range(500):
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=0.1):
                    return
            except OSError:
                assert self.process.poll() is None, "the worker exited"
                time.sleep(0.02)
        raise AssertionError("the worker never served")

    def stop(self, how: Signals) -> None:
        if self.process.poll() is None:
            self.process.send_signal(how)
        self.process.wait(30)

    async def start(self, graph: dict[str, Any], inputs: dict[str, Any] | None = None) -> str:
        created = await self.client.post("/runs", json={"graph": graph, "inputs": inputs or {}})
        assert created.status_code == 202, created.text
        return str(created.json()["id"])

    async def read(self, run_id: str) -> dict[str, Any]:
        found: dict[str, Any] = (await self.client.get(f"/runs/{run_id}")).json()
        return found

    async def until_status(self, run_id: str, *statuses: str) -> dict[str, Any]:
        for _ in range(3000):
            row = await self.read(run_id)
            if row["status"] in statuses:
                return row
            await asyncio.sleep(0.01)
        raise AssertionError(f"never {statuses}: {row}")

    async def until_refused(self, run_id: str) -> dict[str, Any]:
        """Waits until the run has a refused answer, then returns the run.

        A refused answer is written just after the resume call's own last write, so waiting on the status alone could
        read the run too early.
        """
        for _ in range(3000):
            row = await self.read(run_id)
            if row["refused"]:
                return row
            await asyncio.sleep(0.01)
        raise AssertionError(f"never refused: {row}")

    async def frames(self, run_id: str) -> list[dict[str, Any]]:
        response = await self.client.get(f"/runs/{run_id}/events")
        assert response.status_code == 200
        return [
            json.loads(line[len("data: ") :])
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]


class Served:
    """The directory the workers share.

    It holds the app's source, the SQLite database, the gate file and the file of counted calls.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        (directory / "served_app.py").write_text(_app_source())

    def worker(self, **environment: str) -> Worker:
        started = Worker(self.directory, **environment)
        started.wait_until_serving()
        return started

    def open_the_gate(self) -> None:
        (self.directory / "open").touch()

    @property
    def calls(self) -> list[str]:
        path = self.directory / "calls"
        return path.read_text().splitlines() if path.exists() else []

    def row(self, run_id: str) -> tuple[str, str]:
        """The run's ``run`` and ``owner`` columns, as the store has them now."""
        with closing(sqlite3.connect(self.directory / "runs.db")) as connection:
            saved, owner = connection.execute(
                "SELECT run, owner FROM runs WHERE id = ?", (run_id,)
            ).fetchone()
        return str(saved), str(owner)

    async def until_calls(self, count: int) -> None:
        """Waits until the workers have made ``count`` calls, for as long as ``until_status`` waits on a run."""
        for _ in range(3000):
            if len(self.calls) >= count:
                return
            await asyncio.sleep(0.01)
        raise AssertionError(f"never {count} calls: {self.calls}")


@asynccontextmanager
async def _workers(
    served: Served, count: int = 2, **environment: str
) -> AsyncIterator[list[Worker]]:
    workers = [served.worker(**environment) for _ in range(count)]
    try:
        yield workers
    finally:
        served.open_the_gate()
        for worker in workers:
            await worker.client.aclose()
            worker.stop(signal.SIGTERM)


def _run(scenario: Callable[[], Coroutine[Any, Any, None]]) -> None:
    asyncio.run(scenario())


def _source(node_id: str) -> dict[str, Any]:
    """Returns an input entry that reads the output ``result`` of the node ``node_id``."""
    return {"sources": [{"node": node_id, "output": "result"}]}


def _graph(
    nodes: dict[str, dict[str, Any]], *, takes: tuple[str, ...] = (), returns: str | None = None
) -> dict[str, Any]:
    """Builds a graph record from ``nodes``, a mapping from node id to inputs.

    Each node's id is also the id of its definition. ``takes`` are the graph inputs it declares, each with no
    default. With ``returns``, the graph returns that node's ``result`` as its own output ``result``.
    """
    record: dict[str, Any] = {
        "inputs": {name: {} for name in takes},
        "nodes": {
            node_id: {"node": node_id, "inputs": inputs} for node_id, inputs in nodes.items()
        },
    }
    if returns is not None:
        record["outputs"] = {"result": {"node": returns, "output": "result"}}
    return record


_GATE_ASK = _graph({"gate": {}, "ask": {"value": _source("gate")}}, returns="ask")
_WORK = _graph(
    {"numbers": {"n": {"graph_input": "n"}}, "work": {"i": _source("numbers")}},
    takes=("n",),
    returns="work",
)
_APPROVE = _graph(
    {
        "numbers": {"n": {"graph_input": "n"}},
        "approve_each": {"i": _source("numbers")},
        "after": {"approved": _source("approve_each")},
    },
    takes=("n",),
    returns="after",
)


@pytest.fixture
def served(tmp_path: Path) -> Served:
    return Served(tmp_path)


def test_a_server_ends_when_the_test_run_that_started_it_is_gone(served: Served) -> None:
    worker = served.worker()
    assert worker.process.stdin is not None

    # as the system does for a process that is killed
    worker.process.stdin.close()

    assert worker.process.wait(10) == 1


def test_the_pages_curl_steps_take_its_node_to_a_complete_run(served: Served) -> None:
    """Each body is the one the page shows, the waiting id in it included, so a reader can paste every step."""
    steps = PAGE.read_text().partition("RUN=")
    (start,) = re.findall(r"localhost:8000/runs -H .* -d '(.*)'", steps[0])
    (answer,) = re.findall(r"/runs/\$RUN/answers -H .* -d '(.*)'", steps[2])

    async def scenario() -> None:
        async with _workers(served, count=1) as (a,):
            as_json = {"content-type": "application/json"}
            started = await a.client.post("/runs", content=start, headers=as_json)
            assert (started.status_code, started.json()["status"]) == (202, "running")
            run_id = started.json()["id"]
            waiting = await a.until_status(run_id, "waiting")
            assert waiting["waiting"][0]["prompt"] == "Approve A-17?"
            answered = await a.client.post(
                f"/runs/{run_id}/answers", content=answer, headers=as_json
            )
            assert answered.status_code == 202, answered.text
            assert (await a.until_status(run_id, "complete"))["outputs"] == {"result": True}

    _run(scenario)


def test_a_run_started_on_one_worker_is_followed_read_and_answered_on_the_other(
    served: Served,
) -> None:
    async def scenario() -> None:
        async with _workers(served) as (a, b):
            run_id = await a.start(_GATE_ASK)
            following = asyncio.create_task(b.frames(run_id))
            await asyncio.sleep(0.1)
            served.open_the_gate()
            seen = await following

            # each frame says when it happened, as text in UTC
            assert all(
                datetime.fromisoformat(frame["at"]).utcoffset() == timedelta(0) for frame in seen
            )
            assert seen[0]["type"] == "run_start" and seen[-1] == {
                "at": seen[-1]["at"],
                "type": "run_end",
                "status": "waiting",
                "cause": None,
            }
            completed = next(frame for frame in seen if frame["type"] == "node_complete")
            assert completed["seconds"] > 0
            assert completed == {
                "at": completed["at"],
                "seconds": completed["seconds"],
                "type": "node_complete",
                "loc": ["gate"],
                "count": {
                    "finished": 1,
                    "waiting": 0,
                    "skipped": 0,
                    "left_out": 0,
                    "known": 1,
                    "total": 1,
                },
                "reused": 0,
            }
            assert await a.frames(run_id) == seen  # a follower that comes late gets every event

            (waiting_call,) = (await b.read(run_id))["waiting"]
            answered = await b.client.post(
                f"/runs/{run_id}/answers", json={"answers": {waiting_call["id"]: True}}
            )
            # the other worker may have taken the run and completed it by now
            assert answered.json()["status"] in ("running", "complete")
            done = await a.until_status(run_id, "complete")
            assert done["outputs"] == {"result": True}
            assert served.calls == ["gate"]  # the gate node that already ran isn't called again

    _run(scenario)


def test_two_workers_answering_one_run_at_once_start_one_resume_call(served: Served) -> None:
    async def scenario() -> None:
        async with _workers(served) as (a, b):
            served.open_the_gate()
            run_id = await a.start(_APPROVE, {"n": 1})
            (waiting_call,) = (await a.until_status(run_id, "waiting"))["waiting"]

            first, second = await asyncio.gather(
                a.client.post(
                    f"/runs/{run_id}/answers", json={"answers": {waiting_call["id"]: True}}
                ),
                b.client.post(
                    f"/runs/{run_id}/answers", json={"answers": {waiting_call["id"]: False}}
                ),
            )
            # The worker whose answer lost reads the run again. If the run is still running, the answer is queued and
            # refused when the run stops. If the run has already completed, the answer is refused at once.
            lost = second if first.json().get("status") == "running" else first
            await a.until_status(run_id, "complete")
            assert served.calls == ["after"]
            if lost.status_code == 202:
                refused = (await a.until_refused(run_id))["refused"][waiting_call["id"]]
            else:
                refused = lost.json()["detail"]
            assert [problem["type"] for problem in refused] == ["not_waiting"]

    _run(scenario)


def test_a_run_whose_worker_is_killed_is_finished_by_the_other_from_its_last_checkpoint(
    served: Served,
) -> None:
    async def scenario() -> None:
        async with _workers(served) as (a, b):
            run_id = await a.start(_WORK, {"n": 40})
            await served.until_calls(15)
            _, holder = served.row(run_id)
            a.stop(signal.SIGKILL)
            made_by_a = len([call for call in served.calls if call.startswith("work")])
            checkpoint, owner = served.row(run_id)
            # the lease is still a's, so the row's run is a's last checkpoint, which b goes on from
            assert owner == holder
            kept = Run.from_json(checkpoint, Graph.compile(_WORK, served_nodes))
            done = kept.progress.nodes["work"].finished

            await b.until_status(run_id, "complete")
            work_calls = [call for call in served.calls if call.startswith("work")]
            assert sorted(set(work_calls)) == sorted(f"work {i}" for i in range(40))
            # b makes again exactly the calls the last checkpoint doesn't keep, and none it does
            assert len(work_calls) - made_by_a == 40 - done, (done, made_by_a, work_calls)

    _run(scenario)


def test_a_deploy_hands_its_runs_to_another_worker_and_no_call_is_made_twice(
    served: Served,
) -> None:
    async def scenario() -> None:
        async with _workers(served) as (a, b):
            run_id = await a.start(_WORK, {"n": 30})
            await served.until_calls(10)
            a.stop(signal.SIGTERM)

            await b.until_status(run_id, "complete")
            assert sorted(served.calls) == sorted(f"work {i}" for i in range(30))

    _run(scenario)


def test_a_cancel_sent_to_either_worker_stops_the_run_for_good_and_a_new_run_reuses_its_calls(
    served: Served,
) -> None:
    async def scenario() -> None:
        async with _workers(served) as (a, b):
            run_id = await a.start(_GATE_ASK)
            await served.until_calls(1)
            assert (await b.client.post(f"/runs/{run_id}/cancel")).json()["status"] == "running"
            # the worker resuming the run sees the cancel at its next lease renewal
            await asyncio.sleep(0.6)
            served.open_the_gate()  # a cancel waits for the node call already started, and keeps its outcome
            await a.until_status(run_id, "cancelled")

            resumed = await b.client.post(f"/runs/{run_id}/resume", json={})
            assert (resumed.status_code, resumed.json()["status"]) == (202, "cancelled")
            again = await b.client.post(f"/runs/{run_id}/again", json={})
            await b.until_status(again.json()["id"], "waiting")
            assert served.calls == ["gate"]

    _run(scenario)


def test_a_cancel_sent_to_one_worker_while_the_other_answers_the_run_ends_it_cancelled(
    served: Served,
) -> None:
    """A cancel answered ``running`` ends the run ``cancelled``, however it races an answer.

    The test sends an answer to one worker and a cancel to the other at the same moment, for fifteen runs. A cancel
    that comes first ends the run, and the answer is refused. Whenever the cancel's answer says ``running`` or
    ``cancelled``, the cancel was taken, so the run must end ``cancelled``.
    """

    async def scenario() -> None:
        async with _workers(served) as (a, b):
            served.open_the_gate()
            for _ in range(15):
                run_id = await a.start(_GATE_ASK)
                waiting = await a.until_status(run_id, "waiting")
                answered, cancelled = await asyncio.gather(
                    a.client.post(
                        f"/runs/{run_id}/answers",
                        json={"answers": {waiting["waiting"][0]["id"]: True}},
                    ),
                    b.client.post(f"/runs/{run_id}/cancel"),
                )
                assert answered.status_code in (202, 422), answered.text
                ended = await a.until_status(run_id, "complete", "cancelled")
                if cancelled.json()["status"] != "complete":
                    assert ended["status"] == "cancelled"
                if answered.status_code == 422:
                    assert cancelled.json()["status"] == ended["status"] == "cancelled"

    _run(scenario)


def test_a_run_that_timed_out_is_resumed_by_its_route_until_it_completes(served: Served) -> None:
    async def scenario() -> None:
        async with _workers(served, count=1, RESUME_TIMEOUT="0.1") as (a,):
            run_id = await a.start(_WORK, {"n": 30})
            await a.until_status(run_id, "timed_out")
            while (await a.client.post(f"/runs/{run_id}/resume", json={})).status_code == 202:
                await a.until_status(run_id, "timed_out", "complete")
                if (await a.read(run_id))["status"] == "complete":
                    break
            assert sorted(served.calls) == sorted(
                f"work {i}" for i in range(30)
            )  # a resume call that timed out keeps the calls it made
            assert (await a.client.post(f"/runs/{run_id}/resume", json={})).status_code == 202

    _run(scenario)


def test_answers_sent_while_a_resume_call_runs_are_applied_when_it_ends(served: Served) -> None:
    async def scenario() -> None:
        async with _workers(served) as (a, b):
            run_id = await a.start(_APPROVE, {"n": 2})
            first, second = (await a.until_status(run_id, "waiting"))["waiting"]
            assert (
                await a.client.post(
                    f"/runs/{run_id}/answers", json={"answers": {first["id"]: True}}
                )
            ).json()["status"] == "running"
            await served.until_calls(1)
            assert (
                await b.client.post(
                    f"/runs/{run_id}/answers", json={"answers": {second["id"]: False}}
                )
            ).json()["status"] == "running"
            served.open_the_gate()
            done = await b.until_status(run_id, "complete")
            assert done["outputs"] == {"result": [True, False]}

    _run(scenario)


def test_a_wrong_answer_sent_while_a_resume_call_runs_is_refused_alone_and_the_others_are_applied(
    served: Served,
) -> None:
    async def scenario() -> None:
        async with _workers(served) as (a, b):
            run_id = await a.start(_APPROVE, {"n": 3})
            first, second, third = (await a.until_status(run_id, "waiting"))["waiting"]
            assert (
                await a.client.post(
                    f"/runs/{run_id}/answers", json={"answers": {first["id"]: True}}
                )
            ).json()["status"] == "running"
            await served.until_calls(1)
            queued = await b.client.post(
                f"/runs/{run_id}/answers",
                json={"answers": {second["id"]: False, third["id"]: "not a yes or no"}},
            )
            assert queued.json()["status"] == "running"
            served.open_the_gate()
            # the first resume call ends, the queued answers are applied, and the next one ends
            for _ in range(1000):
                row = await b.read(run_id)
                if row["status"] == "waiting" and len(row["waiting"]) == 1:
                    break
                await asyncio.sleep(0.01)
            assert [waiting_call["id"] for waiting_call in row["waiting"]] == [third["id"]]
            assert [problem["type"] for problem in row["refused"][third["id"]]] == [
                "invalid_answer"
            ]

    _run(scenario)


def test_an_answer_sent_while_a_resume_call_runs_to_an_id_nothing_waits_on_is_refused_when_it_ends(
    served: Served,
) -> None:
    async def scenario() -> None:
        async with _workers(served) as (a, b):
            run_id = await a.start(_APPROVE, {"n": 2})
            first, second = (await a.until_status(run_id, "waiting"))["waiting"]
            assert (
                await a.client.post(
                    f"/runs/{run_id}/answers", json={"answers": {first["id"]: True}}
                )
            ).json()["status"] == "running"
            await served.until_calls(1)
            assert (
                await b.client.post(f"/runs/{run_id}/answers", json={"answers": {"nobody": True}})
            ).json()["status"] == "running"
            served.open_the_gate()
            row = await b.until_refused(run_id)
            assert row["status"] == "waiting" and [
                waiting_call["id"] for waiting_call in row["waiting"]
            ] == [second["id"]]
            assert [problem["type"] for problem in row["refused"]["nobody"]] == ["not_waiting"]

    _run(scenario)


def test_a_second_answer_to_a_call_answered_while_a_resume_call_runs_is_refused_when_it_ends(
    served: Served,
) -> None:
    async def scenario() -> None:
        async with _workers(served) as (a, b):
            run_id = await a.start(_APPROVE, {"n": 2})
            first, second = (await a.until_status(run_id, "waiting"))["waiting"]
            assert (
                await a.client.post(
                    f"/runs/{run_id}/answers", json={"answers": {first["id"]: True}}
                )
            ).json()["status"] == "running"
            await served.until_calls(1)
            for worker, answer in ((a, False), (b, True)):
                assert (
                    await worker.client.post(
                        f"/runs/{run_id}/answers", json={"answers": {second["id"]: answer}}
                    )
                ).json()["status"] == "running"
            served.open_the_gate()
            assert (await b.until_status(run_id, "complete"))["outputs"] == {
                "result": [True, False]
            }
            refused = (await b.until_refused(run_id))["refused"]
            assert [problem["type"] for problem in refused[second["id"]]] == ["not_waiting"]

    _run(scenario)


def test_an_answer_sent_while_the_last_resume_call_runs_is_refused_when_the_run_completes(
    served: Served,
) -> None:
    async def scenario() -> None:
        async with _workers(served) as (a, b):
            run_id = await a.start(_graph({"gate": {}}))
            await served.until_calls(1)
            assert (
                await b.client.post(f"/runs/{run_id}/answers", json={"answers": {"nobody": True}})
            ).json()["status"] == "running"
            served.open_the_gate()
            row = await a.until_refused(run_id)
            assert row["status"] == "complete"
            assert [problem["type"] for problem in row["refused"]["nobody"]] == ["not_waiting"]

    _run(scenario)


def test_a_node_the_run_context_does_not_fit_is_shown_at_compile_and_its_run_is_refused_before_it_starts(
    served: Served,
) -> None:
    async def scenario() -> None:
        async with _workers(served, count=1) as (a,):
            compiled = (await a.client.post("/compile", json=_graph({"needs_missing": {}}))).json()
            assert [(p["type"], p["loc"]) for p in compiled["problems"]] == [
                ("context_does_not_fit", ["nodes", "needs_missing"])
            ]
            created = await a.client.post(
                "/runs", json={"graph": _graph({"needs_missing": {}}), "inputs": {}}
            )
            assert created.status_code == 422
            assert [(p["type"], p["loc"]) for p in created.json()["detail"]] == [
                ("context_does_not_fit", ["body", "graph", "nodes", "needs_missing"])
            ]

    _run(scenario)


def test_a_node_connects_to_the_database_itself_and_gets_the_user_who_started_the_run(
    served: Served,
) -> None:
    async def scenario() -> None:
        async with _workers(served, count=1) as (a,):
            counted = await a.start(
                _graph({"count_runs": {"status": {"constant": "running"}}}, returns="count_runs")
            )
            assert (await a.until_status(counted, "complete"))["outputs"] == {"result": 1}

            a.client.headers["X-User"] = "bo"
            asked = await a.start(_graph({"who": {}}, returns="who"))
            assert (await a.until_status(asked, "complete"))["outputs"] == {"result": "bo"}

    _run(scenario)


def test_a_run_is_seen_only_by_the_user_who_started_it(served: Served) -> None:
    async def scenario() -> None:
        async with _workers(served, count=1) as (a,):
            run_id = await a.start(
                _graph({"greet": {"name": {"graph_input": "name"}}}, takes=("name",)),
                {"name": "ida"},
            )
            await a.until_status(run_id, "complete")
            for route in ("", "/events"):
                assert (
                    await a.client.get(f"/runs/{run_id}{route}", headers={"X-User": "bo"})
                ).status_code == 404
            assert (
                await a.client.post(
                    f"/runs/{run_id}/answers", json={"answers": {}}, headers={"X-User": "bo"}
                )
            ).status_code == 404

    _run(scenario)


def test_a_graph_that_cannot_run_is_a_422_before_anything_is_saved_and_compile_says_where(
    served: Served,
) -> None:
    async def scenario() -> None:
        async with _workers(served, count=1) as (a,):
            broken = {"nodes": {"x": {"node": "nonesuch"}}}
            refused = await a.client.post("/runs", json={"graph": broken})
            assert refused.status_code == 422 and [p["type"] for p in refused.json()["detail"]] == [
                "unknown_node"
            ]
            described = (await a.client.post("/compile", json=broken)).json()
            assert [p["type"] for p in described["problems"]] == ["unknown_node"]
            assert not described["nodes"]["x"]["found"]
            assert "greet" in (await a.client.get("/nodes")).json()["nodes"]

    _run(scenario)


def test_an_edited_input_runs_again_calling_only_the_items_that_changed(served: Served) -> None:
    async def scenario() -> None:
        async with _workers(served, count=1) as (a,):
            run_id = await a.start(_WORK, {"n": 3})
            await a.until_status(run_id, "complete")
            again = await a.client.post(f"/runs/{run_id}/again", json={"inputs": {"n": 4}})
            assert again.status_code == 202
            assert (await a.until_status(again.json()["id"], "complete"))["outputs"] == {
                "result": [0, 1, 2, 3]
            }
            assert served.calls == ["work 0", "work 1", "work 2", "work 3"]

    _run(scenario)


def test_a_stream_says_not_to_cache_it_and_the_schema_lists_what_a_waiting_call_requires(
    served: Served,
) -> None:
    async def scenario() -> None:
        async with _workers(served, count=1) as (a,):
            served.open_the_gate()
            run_id = await a.start(_graph({"gate": {}}))
            response = await a.client.get(f"/runs/{run_id}/events")
            assert response.headers["cache-control"] == "no-cache"
            assert response.headers["content-type"].startswith("text/event-stream")
            assert (await a.client.get("/runs/nope/events")).status_code == 404

            # RunView's fields are pinned in test_router_in_process: this app mounts the same router
            schemas = (await a.client.get("/openapi.json")).json()["components"]["schemas"]
            assert {"id", "loc", "prompt", "questions", "inputs"} <= set(
                schemas["Waiting"]["required"]
            )

    _run(scenario)


def test_the_pages_own_route_starts_a_saved_graph_that_either_worker_then_serves(
    served: Served,
) -> None:
    (served.directory / "served_app.py").write_text(
        _app_source() + f"\nsaved_graphs['approve'] = GraphRecord.model_validate({_APPROVE!r})\n"
        "saved_graphs['broken'] = GraphRecord.model_validate({'nodes': {'s': {'node': 'gone'}}})\n"
    )

    async def scenario() -> None:
        async with _workers(served) as (a, b):
            served.open_the_gate()
            started = await a.client.post("/saved/approve/runs", json={"inputs": {"n": 1}})
            assert started.status_code == 202, started.text
            run_id = started.json()["id"]

            (waiting_call,) = (await b.until_status(run_id, "waiting"))["waiting"]
            assert (
                await b.client.get(f"/runs/{run_id}", headers={"x-user": "bob"})
            ).status_code == 404
            answered = await b.client.post(
                f"/runs/{run_id}/answers", json={"answers": {waiting_call["id"]: True}}
            )
            # the other worker may have taken the run and completed it by now
            assert answered.json()["status"] in ("running", "complete")
            assert (await a.until_status(run_id, "complete"))["outputs"] == {"result": [True]}
            assert served.calls == ["after"]
            assert (await a.client.post("/saved/nope/runs", json={"inputs": {}})).status_code == 404
            refused = [
                await a.client.post(f"/saved/{name}/runs", json={"inputs": {}})
                for name in ("approve", "broken")
            ]
            assert [
                (problem["type"], problem["loc"])
                for answer in refused
                for problem in answer.json()["detail"]
            ] == [
                ("missing_input", ["body", "inputs", "n"]),
                ("unknown_node", ["path", "graph", "nodes", "s"]),
            ]

    _run(scenario)


def test_a_run_started_from_the_work_of_a_previous_one_calls_only_what_changed(
    served: Served,
) -> None:
    async def scenario() -> None:
        async with _workers(served) as (a, b):
            first = await a.start(_WORK, {"n": 3})
            await b.until_status(first, "complete")
            again = await b.client.post(
                "/runs", json={"graph": _WORK, "inputs": {"n": 4}, "previous": first}
            )
            assert again.status_code == 202, again.text
            assert (await a.until_status(again.json()["id"], "complete"))["outputs"] == {
                "result": [0, 1, 2, 3]
            }
            assert served.calls == ["work 0", "work 1", "work 2", "work 3"]
            # a run the caller may not see can't be used as the previous run
            hidden = await a.client.post(
                "/runs",
                json={"graph": _WORK, "inputs": {"n": 4}, "previous": first},
                headers={"x-user": "bob"},
            )
            assert hidden.status_code == 404

    _run(scenario)


def _page(directory: Path, monkeypatch: MonkeyPatch) -> ModuleType:
    """The page's Python, run as one module, with the files it makes in ``directory``."""
    monkeypatch.chdir(directory)
    page = ModuleType("serving_runs")
    monkeypatch.setitem(sys.modules, page.__name__, page)
    source = "\n".join(re.findall(r"```python\n(.*?)```", PAGE.read_text(), re.S))
    exec(compile(source, "serving runs", "exec"), page.__dict__)  # noqa: S102
    return page


@pytest.mark.parametrize(("may_steer", "changes"), [(False, [403, 403]), (True, [404, 202])])
def test_the_pages_guard_lets_a_member_read_a_run_and_steers_only_one_who_may(
    may_steer: bool, changes: list[int], tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """The run ``gone`` is not there, so a request the guard lets through is a 404. The host's own route is guarded as
    the router's are."""
    page = _page(tmp_path, monkeypatch)
    page.saved_graphs["approve"] = page.make_graph(page.approve)
    app = page.FastAPI()
    guard = [page.Depends(page.only_reads_or_steers)]
    router = page.run_router(page.worker, metadata=page.run_metadata, run_filter=page.own_runs)
    app.include_router(router, dependencies=guard)
    app.include_router(page.own_routes)
    someone = page.Colleague(user="bo", team="sales", may_steer=may_steer)
    app.dependency_overrides[page.current_colleague] = lambda: someone

    with TestClient(app) as client:
        assert client.get("/runs/gone").status_code == 404
        assert [
            client.post("/runs/gone/cancel").status_code,
            client.post("/saved/approve/runs", json={"inputs": {"invoice": "A-17"}}).status_code,
        ] == changes


def test_the_pages_client_for_a_run_is_open_while_its_node_uses_it_and_closed_after(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    page = _page(tmp_path, monkeypatch)
    users: list[str] = []
    clients: list[httpx.AsyncClient] = []

    def answered(request: httpx.Request) -> httpx.Response:
        users.append(request.headers["X-User"])
        return httpx.Response(200, text="a page")

    class Offline(httpx.AsyncClient):
        """A client that reaches no network."""

        def __init__(self, **settings: Any) -> None:
            super().__init__(transport=httpx.MockTransport(answered), **settings)
            clients.append(self)

    monkeypatch.setattr(page.httpx, "AsyncClient", Offline)
    app = page.FastAPI()
    app.include_router(
        page.run_router(page.fetching_worker, metadata=page.run_metadata, run_filter=page.own_runs)
    )
    body = {
        "graph": make_graph(page.fetch).model_dump(mode="json"),
        "inputs": {"url": "http://example.com"},
    }
    with TestClient(app) as client:
        run_id = client.post("/runs", json=body).json()["id"]
        for _ in range(500):
            view = client.get(f"/runs/{run_id}").json()
            if view["status"] != "running":
                break
            time.sleep(0.02)
    assert view["outputs"] == {"result": "a page"}, view
    assert users == ["anna"]
    assert [used.is_closed for used in clients] == [True]
