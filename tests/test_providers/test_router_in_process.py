"""Tests of what ``run_router``'s routes add on top of the worker they call.

The app is served in this process, over a store in memory. The tests cover who the caller is and which runs they may
see, the HTTP status and body of each answer and refusal, the event stream a follower reads, and the OpenAPI schema.
What the worker itself does is tested in ``test_worker.py``.
"""

from __future__ import annotations

import dataclasses
import json
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, nullcontext
from typing import Annotated, Any

import pytest

httpx = pytest.importorskip("httpx")

from conductor import (  # noqa: E402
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
    make_graph,
    subgraph,
)
from conductor_providers import RunView, SqliteRunStore, StoredRun, Worker  # noqa: E402
from conductor_providers.fastapi import RefusalRoute, run_router  # noqa: E402
from fastapi import APIRouter, Depends, FastAPI, Header, Request  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from fastapi.routing import APIRoute  # noqa: E402
from pydantic import BaseModel, Field, ValidationError  # noqa: E402

from tests.test_providers.in_memory import (  # noqa: E402
    MemoryStore,
    asking,
    left_running,
)


def _metadata(x_user: Annotated[str, Header()] = "anna") -> dict[str, str]:
    return {"user": x_user}


def _own_runs(x_user: Annotated[str, Header()] = "anna") -> Callable[[dict[str, str]], bool]:
    return lambda metadata: metadata["user"] == x_user


def _every_run() -> Callable[[Any], bool]:
    return lambda metadata: True


def _app(
    *,
    registry: Any,
    metadata: Any = _metadata,
    run_filter: Any = _own_runs,
    **settings: Any,
) -> FastAPI:
    """Builds an app with the run routes, over a worker made from ``settings``.

    ``settings`` must include the worker's ``store``. By default, each run keeps the user named by the ``x-user``
    header as its metadata, and only that user may see it. ``metadata`` and ``run_filter`` change that.
    """
    worker: Worker[Any, Any] = Worker(settings.pop("store"), nodes_for=registry, **settings)
    app = FastAPI()
    app.include_router(run_router(worker, metadata=metadata, run_filter=run_filter))
    return app


@asynccontextmanager
async def _serving(app: FastAPI) -> AsyncIterator[Any]:
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client,
    ):
        yield client


def _frames(response: Any) -> list[dict[str, Any]]:
    return [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


def _doubling() -> tuple[NodeRegistry, NodeRegistry, dict[str, Any]]:
    """Returns a registry with the node ``double``, a registry without it, and a graph that uses it."""
    full, bare = NodeRegistry(), NodeRegistry()

    @full.node("double", title="Double", description="For a test.")
    def double(x: int) -> int:
        return 2 * x

    return (
        full,
        bare,
        GraphRecord.model_validate(
            {
                "inputs": {"x": {}},
                "nodes": {"d": {"node": "double", "inputs": {"x": {"graph_input": "x"}}}},
                "outputs": {"result": {"node": "d", "output": "result"}},
            }
        ).model_dump(mode="json"),
    )


# -- metadata and the run filter -----------------------------------------------------------------


async def test_again_by_another_user_who_may_see_the_run_is_checked_on_that_users_own_nodes() -> (
    None
):
    full, bare, graph = _doubling()
    store = MemoryStore()
    app = _app(
        store=store,
        registry=lambda metadata: full if metadata["user"] == "anna" else bare,
        run_filter=_every_run,
    )

    async with _serving(app) as client:
        run_id = (await client.post("/runs", json={"graph": graph, "inputs": {"x": 1}})).json()[
            "id"
        ]
        assert (await store.ended(run_id)).status == "complete"
        again = await client.post(
            f"/runs/{run_id}/again", json={"inputs": {"x": 2}}, headers={"x-user": "bo"}
        )
        assert again.status_code == 422
        assert [problem["type"] for problem in again.json()["detail"]] == ["unknown_node"]
        mine = await client.post(f"/runs/{run_id}/again", json={"inputs": {"x": 2}})
        assert mine.status_code == 202
        assert (await store.ended(mine.json()["id"])).outputs == {"result": 4}


async def test_a_previous_run_whose_saved_form_conductor_refuses_is_refused_with_conductors_own_problems() -> (
    None
):
    """A run named as ``previous`` is refused as ``Run.from_json`` refuses the same saved run, at ``previous``."""
    full, _, graph = _doubling()
    store = MemoryStore()

    async with _serving(_app(store=store, registry=lambda _: full)) as client:
        first = (await client.post("/runs", json={"graph": graph, "inputs": {"x": 2}})).json()["id"]
        assert (await store.ended(first)).status == "complete"
        edited = json.loads(store.rows[first].run)
        edited["outcomes"]["d"]["outputs"]["result"] = ["four"]
        store.rows[first] = dataclasses.replace(store.rows[first], run=json.dumps(edited))
        answer = await client.post(
            "/runs", json={"graph": graph, "inputs": {"x": 3}, "previous": first}
        )

    with pytest.raises(InvalidCallError) as in_python:
        Run.from_json(json.dumps(edited), Graph.compile(graph, full))
    assert answer.status_code == 422
    assert answer.json()["detail"] == [
        problem.model_dump(mode="json") | {"loc": ["body", "previous", *problem.loc]}
        for problem in in_python.value.problems
    ]
    (problem,) = answer.json()["detail"]
    assert (problem["type"], problem["loc"], problem["ctx"]["where"]) == (
        "saved_run_unreadable",
        ["body", "previous", "saved_run"],
        "outcomes.d.outputs.result.0",
    )
    assert list(store.rows) == [first]


class _Member(BaseModel):
    """A run's metadata as a typed model: who started the run, and in which team."""

    user: str
    team: str


def _member(
    x_user: Annotated[str, Header()] = "anna", x_team: Annotated[str, Header()] = "a"
) -> _Member:
    return _Member(user=x_user, team=x_team)


def _team_runs(x_team: Annotated[str, Header()] = "a") -> Callable[[_Member], bool]:
    return lambda member: member.team == x_team


async def test_a_run_posted_to_an_app_that_never_started_is_refused_with_how_to_start_it() -> None:
    """A run posted before the app started is refused, and the error says to use the app's TestClient in ``with``.

    The router's worker serves while the app's lifespan runs. A ``TestClient`` used without ``with`` never runs it,
    and that is how a developer most often meets this error.
    """
    registry, _, graph = _doubling()
    app = _app(store=MemoryStore(), registry=lambda _: registry)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://t"
    ) as client:
        with pytest.raises(RuntimeError, match=r"`with TestClient\(app\) as client:`"):
            await client.post("/runs", json={"graph": graph, "inputs": {"x": 1}})


@pytest.mark.parametrize(
    ("metadata", "run_filter", "lets_in"),
    [
        (_metadata, _own_runs, {("anna", "a"), ("anna", "b")}),
        (_member, _team_runs, {("anna", "a"), ("bo", "a")}),
        (_metadata, _every_run, {("anna", "a"), ("anna", "b"), ("bo", "a"), ("bo", "b")}),
    ],
    ids=["own_runs", "a_team", "everyone"],
)
async def test_the_run_filter_lets_in_the_requests_it_says_and_turns_the_rest_away_as_an_id_that_isnt_there(
    metadata: Any, run_filter: Any, lets_in: set[tuple[str, str]]
) -> None:
    registry, _, graph = _doubling()
    store = MemoryStore()
    app = _app(
        store=store,
        registry=lambda _: registry,
        metadata=metadata,
        run_filter=run_filter,
        metadata_type=_Member if metadata is _member else dict[str, str],
    )

    async with _serving(app) as client:
        run_id = (await client.post("/runs", json={"graph": graph, "inputs": {"x": 1}})).json()[
            "id"
        ]
        await store.ended(run_id)
        seen = set()
        for user in ("anna", "bo"):
            for team in ("a", "b"):
                headers = {"x-user": user, "x-team": team}
                read = await client.get(f"/runs/{run_id}", headers=headers)
                if read.status_code == 200:
                    seen.add((user, team))
                else:
                    unknown = await client.get("/runs/nonesuch", headers=headers)
                    assert (read.status_code, read.json()) == (404, unknown.json())

    assert seen == lets_in


async def test_a_typed_metadata_model_is_what_nodes_for_and_context_get_on_every_resume_and_on_another_worker() -> (
    None
):
    registry, seen = NodeRegistry(context_type=_Member), []

    @registry.node("whoami", title="Whoami", description="For a test.")
    def whoami(who: Context[_Member], text: str) -> str:
        seen.append(who)
        return who.user

    picked: list[object] = []

    def nodes_of(member: _Member) -> NodeRegistry[_Member]:
        picked.append(member)
        return registry

    store = MemoryStore()
    graph = make_graph(whoami)
    left = dataclasses.replace(
        left_running(
            "left", graph, Graph.compile(graph, registry).with_inputs({"text": "hi"}), owner=None
        ),
        metadata=_Member(user="bo", team="b").model_dump_json(),
    )
    await store.create(left)
    worker: Worker[_Member, _Member] = Worker(
        store,
        metadata_type=_Member,
        nodes_for=nodes_of,
        context=lambda run_id, member, stop: nullcontext(member),
    )
    async with worker.serving():  # takes over the run a dead worker left
        assert (await store.ended("left")).outputs == {"result": "bo"}

    assert seen == picked == [_Member(user="bo", team="b")]


def _no_metadata() -> dict[str, str]:
    return {}


async def test_a_router_with_no_logins_lets_every_request_see_every_run() -> None:
    registry, _, graph = _doubling()
    store = MemoryStore()
    app = FastAPI()
    app.include_router(
        run_router(
            Worker(store, nodes_for=lambda _: registry),
            metadata=_no_metadata,
            run_filter=_every_run,
        )
    )

    async with _serving(app) as client:
        run_id = (await client.post("/runs", json={"graph": graph, "inputs": {"x": 2}})).json()[
            "id"
        ]
        assert (await store.ended(run_id)).outputs == {"result": 4}
        assert (await client.get(f"/runs/{run_id}", headers={"x-user": "bo"})).status_code == 200


async def test_the_access_check_reads_only_the_runs_metadata() -> None:
    """A follower can read a run whose ``outcome`` column isn't valid JSON.

    The access check reads only the run's metadata, so no route parses the outcome just to check access.
    """
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    store = MemoryStore()

    async with _serving(_app(store=store, registry=lambda _: registry, poll=0.01)) as client:
        run_id = (
            await client.post(
                "/runs", json={"graph": graph.model_dump(mode="json"), "inputs": inputs}
            )
        ).json()["id"]
        await store.ended(run_id)
        store.rows[run_id] = dataclasses.replace(store.rows[run_id], outcome="not JSON")

        followed = await client.get(f"/runs/{run_id}/events")
        turned_away = await client.get(f"/runs/{run_id}/events", headers={"x-user": "bo"})

    assert followed.status_code == 200 and _frames(followed)[-1]["type"] == "run_end"
    assert turned_away.status_code == 404


async def test_the_registry_is_asked_for_the_requests_nodes_once_for_each_request_and_once_for_each_resume() -> (
    None
):
    full, _, graph = _doubling()
    asked: list[str] = []

    def nodes_of(metadata: dict[str, str]) -> NodeRegistry:
        asked.append(metadata["user"])
        return full

    store = MemoryStore()
    async with _serving(_app(store=store, registry=nodes_of)) as client:
        assert (
            await client.post("/compile", json=graph, headers={"x-user": "bo"})
        ).status_code == 200
        assert asked == ["bo"]
        run_id = (await client.post("/runs", json={"graph": graph, "inputs": {"x": 1}})).json()[
            "id"
        ]
        assert (await store.ended(run_id)).status == "complete"
        assert asked == ["bo", "anna", "anna"]  # the start, then the worker's resume call


async def test_nodes_and_compile_ask_the_registry_on_a_thread_so_it_may_read_a_database() -> None:
    full, _, graph = _doubling()
    loop_thread, asked_on = threading.get_ident(), []

    def nodes_of(metadata: dict[str, str]) -> NodeRegistry:
        asked_on.append(threading.get_ident())
        return full

    async with _serving(_app(store=MemoryStore(), registry=nodes_of)) as client:
        assert (await client.get("/nodes")).status_code == 200
        assert (await client.post("/compile", json=graph)).status_code == 200
    assert len(asked_on) == 2 and loop_thread not in asked_on


async def test_one_registry_for_every_request_serves_its_nodes() -> None:
    registry, _, _ = _doubling()

    async with _serving(_app(store=MemoryStore(), registry=lambda _: registry)) as client:
        assert list((await client.get("/nodes")).json()["nodes"]) == ["double"]


# -- what each route answers ----------------------------------------------------------------------


def _status(response: Any) -> tuple[int, str]:
    """Returns a route's answer as a pair: its HTTP status, and the status of the run in its body."""
    return response.status_code, response.json()["status"]


async def test_every_action_answers_with_the_run_as_it_wrote_it() -> None:
    registry, graph, gate, inputs, waiting_id = asking()
    store = MemoryStore()

    async with _serving(_app(store=store, registry=lambda _: registry)) as client:
        started = await client.post(
            "/runs", json={"graph": graph.model_dump(mode="json"), "inputs": inputs}
        )
        run_id = started.json()["id"]
        view = started.json()
        progress = view.pop("progress")
        assert (started.status_code, view) == (
            202,
            {
                "id": run_id,
                "metadata": {"user": "anna"},
                "status": "running",
                "cause": None,
                "waiting": [],
                "outputs": None,
                "failed_calls": [],
                "refused": {},
                "admitted": True,
            },
        )
        assert (progress["finished"], progress["waiting"]) == (
            0,
            0,
        )  # the run as it was stored, before any call
        assert _status(await client.post(f"/runs/{run_id}/cancel")) == (202, "running")
        gate.set()
        assert (await store.ended(run_id)).status == "cancelled"
        assert _status(await client.post(f"/runs/{run_id}/cancel")) == (202, "cancelled")

        # ended for good, so a resume gives it as it is; a new run made from it goes on from its calls
        assert _status(await client.post(f"/runs/{run_id}/resume")) == (202, "cancelled")
        again = await client.post(f"/runs/{run_id}/again", json={})
        assert _status(again) == (202, "running")
        run_id = again.json()["id"]
        waiting = await store.ended(run_id)
        assert (await client.get(f"/runs/{run_id}")).json() == waiting.model_dump(mode="json")
        # a waiting run ends at once: the cancel answers with it cancelled, its cause keeping the reason
        timed_out = {"reason": "The run's time ran out"}
        assert _status(await client.post(f"/runs/{run_id}/cancel", json=timed_out)) == (
            202,
            "cancelled",
        )
        view = (await client.get(f"/runs/{run_id}")).json()
        assert (view["status"], view["cause"]["type"], view["cause"]["ctx"], view["waiting"]) == (
            "cancelled",
            "run_cancelled",
            timed_out,
            [],
        )
        nothing = await client.post(
            f"/runs/{run_id}/answers", json={"answers": {}}
        )  # changes nothing
        assert _status(nothing) == (202, "cancelled")


async def test_a_resume_takes_an_item_limit_or_null_for_none_and_refuses_any_other_value() -> None:
    registry, graph, gate, inputs, _ = asking(items=True)
    gate.set()
    store = MemoryStore()
    worker: Worker[Any, Any] = Worker(store, nodes_for=lambda metadata: registry, max_items=1)
    app = FastAPI()
    app.include_router(run_router(worker, metadata=_metadata, run_filter=_own_runs))

    async with _serving(app) as client:
        started = await client.post(
            "/runs", json={"graph": graph.model_dump(mode="json"), "inputs": inputs}
        )
        run_id = started.json()["id"]
        assert (await store.ended(run_id)).status == "stopped"

        below_one = await client.post(f"/runs/{run_id}/resume", json={"max_items": 0})
        assert below_one.status_code == 422
        assert [
            (problem["type"], problem["loc"], problem["ctx"])
            for problem in below_one.json()["detail"]
        ] == [
            (
                "invalid_limit",
                ["body", "max_items"],
                {
                    "limit": "max_items",
                    "expected": "int >= 1",
                    "errors": [
                        {
                            "type": "greater_than_equal",
                            "loc": [],
                            "msg": "Input should be greater than or equal to 1",
                            "ctx": {"ge": 1},
                        }
                    ],
                },
            ),
        ]
        for not_a_whole_number in (True, 2.5, "5"):
            refused = await client.post(
                f"/runs/{run_id}/resume", json={"max_items": not_a_whole_number}
            )
            assert (
                refused.status_code,
                [problem["type"] for problem in refused.json()["detail"]],
            ) == (422, ["int_type"])
        assert (await client.get(f"/runs/{run_id}")).json()["status"] == "stopped"

        # left out, the run keeps its limit and stops there again, and null removes it
        for body, ends in (({}, "stopped"), ({"max_items": None}, "waiting")):
            resumed = await client.post(f"/runs/{run_id}/resume", json=body)
            assert _status(resumed) == (202, "running")
            assert (await store.ended(run_id)).status == ends


async def test_a_cancel_reads_its_body_as_strictly_as_a_resume_and_takes_none_at_all() -> None:
    """Both bodies may be left out, and both routes refuse any other body alike: JSON ``null``, a value that isn't an
    object, a key the body doesn't have, and text that isn't JSON or doesn't say it is. A refused cancel leaves the run
    as it was."""
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    store = MemoryStore()
    worker: Worker[Any, Any] = Worker(store, nodes_for=lambda metadata: registry, hold_runs=True)
    app = FastAPI()
    app.include_router(run_router(worker, metadata=_metadata, run_filter=_own_runs))
    as_json = {"content-type": "application/json"}

    async def held() -> str:
        return (await worker.create(graph, inputs, {"user": "anna"}, allows=_every_run())).id

    def refusal(answer: Any) -> tuple[int, list[tuple[str, list[str | int]]]]:
        return answer.status_code, [(p["type"], p["loc"]) for p in answer.json()["detail"]]

    refused: list[tuple[dict[str, Any], str, list[str | int]]] = [
        ({"content": b"null", "headers": as_json}, "model_attributes_type", ["body"]),
        ({"json": ["x"]}, "model_attributes_type", ["body"]),
        ({"json": "stop"}, "model_attributes_type", ["body"]),
        ({"json": {"other": 1}}, "extra_forbidden", ["body", "other"]),
        ({"content": b"{not json", "headers": as_json}, "json_invalid", ["body"]),
        (
            {"content": b"stop", "headers": {"content-type": "text/plain"}},
            "model_attributes_type",
            ["body"],
        ),
    ]
    async with _serving(app) as client:
        for request, code, loc in refused:
            run_id = await held()
            for route in ("cancel", "resume"):
                answer = await client.post(f"/runs/{run_id}/{route}", **request)
                assert refusal(answer) == (422, [(code, loc)]), (route, request)
            assert (await worker.read(run_id, allows=_every_run())).status == "running"

        for body, code, loc in (
            (b'{"reason": 3}', "string_type", ["body", "reason"]),
            (b'{"reason": ["x"]}', "string_type", ["body", "reason"]),
            # text, but none JSON can write: the worker refuses it
            (b'{"reason": "\\ud800"}', "invalid_argument", ["body", "reason"]),
        ):
            run_id = await held()
            answer = await client.post(f"/runs/{run_id}/cancel", content=body, headers=as_json)
            assert refusal(answer) == (422, [(code, loc)])
            assert (await worker.read(run_id, allows=_every_run())).status == "running"

        for request in ({}, {"json": {}}, {"json": {"reason": None}}):
            cancelled = await client.post(f"/runs/{await held()}/cancel", **request)
            assert _status(cancelled) == (202, "cancelled"), request
            assert cancelled.json()["cause"]["ctx"] == {}, request


async def test_a_view_shows_no_queued_answer_nor_a_cancel_asked() -> None:
    registry, graph, gate, inputs, waiting_id = asking()
    store = MemoryStore()
    app = _app(store=store, registry=lambda _: registry)

    async with _serving(app) as client:
        run_id = (
            await client.post(
                "/runs", json={"graph": graph.model_dump(mode="json"), "inputs": inputs}
            )
        ).json()["id"]
        queued = (
            await client.post(f"/runs/{run_id}/answers", json={"answers": {waiting_id: True}})
        ).json()
        cancelled = (await client.post(f"/runs/{run_id}/cancel")).json()
        gate.set()
        await store.ended(run_id)

    fields = {
        "id",
        "metadata",
        "status",
        "cause",
        "waiting",
        "outputs",
        "failed_calls",
        "progress",
        "refused",
        "admitted",
    }
    assert set(queued) == set(cancelled) == fields
    assert set(app.openapi()["components"]["schemas"]["RunView"]["properties"]) == fields


async def test_an_answer_or_a_reason_json_cant_write_is_the_same_422_whether_or_not_the_run_runs() -> (
    None
):
    registry, graph, gate, inputs, waiting_id = asking()
    store = MemoryStore()
    app = _app(store=store, registry=lambda _: registry)
    # Valid JSON for a str with a lone surrogate, which no JSON writer can write back.
    answer, decline = (
        '{"answers": {"%s": "\\ud800"}}' % waiting_id,
        '{"waiting_id": "%s", "reason": "\\ud800"}' % waiting_id,
    )

    async def refusals(run_id: str) -> list[tuple[int, Any]]:
        sent = [
            await client.post(
                f"/runs/{run_id}/{route}",
                content=body,
                headers={"content-type": "application/json"},
            )
            for route, body in (("answers", answer), ("declines", decline))
        ]
        return [(response.status_code, response.json()) for response in sent]

    async with _serving(app) as client:
        run_id = (
            await client.post(
                "/runs", json={"graph": graph.model_dump(mode="json"), "inputs": inputs}
            )
        ).json()["id"]
        while_running = await refusals(run_id)
        gate.set()
        await store.ended(run_id)
        stopped = await refusals(run_id)

    assert while_running == stopped
    assert [(status, body["detail"][0]["type"]) for status, body in stopped] == [
        (422, "invalid_answer"),
        (422, "invalid_argument"),
    ]


async def test_a_decline_body_is_the_waiting_id_and_the_reason_and_nothing_else() -> None:
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    app = _app(store=store, registry=lambda _: registry)

    assert set(app.openapi()["components"]["schemas"]["Decline"]["properties"]) == {
        "waiting_id",
        "reason",
    }
    async with _serving(app) as client:
        run_id = (
            await client.post(
                "/runs", json={"graph": graph.model_dump(mode="json"), "inputs": inputs}
            )
        ).json()["id"]
        await store.ended(run_id)
        refused = await client.post(
            f"/runs/{run_id}/declines", json={"waiting_id": waiting_id, "kind": "decline"}
        )

    assert refused.status_code == 422
    assert [(error["type"], error["loc"]) for error in refused.json()["detail"]] == [
        ("extra_forbidden", ["body", "kind"])
    ]
    assert (await store.view(run_id)).status == "waiting"


@pytest.mark.parametrize(
    ("end", "status"),
    [("cancel", "cancelled"), ("declines", "declined")],
)
async def test_the_routes_refuse_a_reply_to_a_run_cancelled_or_declined_and_a_resume_gives_it_as_it_is(
    end: str, status: str
) -> None:
    """A run that was cancelled and one a person declined have both ended for good, and the routes treat them alike.

    A reply is a 422, ``not_waiting``. A resume is a 202 with the run as it is, and with a new item limit a 409. To a
    request the run filter turns away, the run isn't there."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()
    async with _serving(_app(store=store, registry=lambda _: registry)) as client:
        started = await client.post(
            "/runs", json={"graph": graph.model_dump(mode="json"), "inputs": inputs}
        )
        run_id = started.json()["id"]
        await store.ended(run_id)
        body = {"waiting_id": waiting_id} if end == "declines" else {}
        ended = await client.post(f"/runs/{run_id}/{end}", json=body)
        assert (ended.json()["status"], ended.json()["waiting"]) == (status, [])

        refused = [
            await client.post(f"/runs/{run_id}/{route}", json=body)
            for route, body in (
                ("answers", {"answers": {waiting_id: True}}),
                ("declines", {"waiting_id": waiting_id}),
                ("resume", {"max_items": 5}),
            )
        ]
        resumed = await client.post(f"/runs/{run_id}/resume")
        hidden = await client.post(f"/runs/{run_id}/resume", headers={"x-user": "bo"})
    assert (resumed.status_code, resumed.json()) == (202, ended.json())
    assert (hidden.status_code, [p["type"] for p in hidden.json()["detail"]]) == (
        404,
        ["unknown_run"],
    )
    assert [
        (answer.status_code, [(p["type"], p["ctx"]["status"]) for p in answer.json()["detail"]])
        for answer in refused
    ] == [
        (422, [("not_waiting", status)]),
        (422, [("not_waiting", status)]),
        (409, [("new_item_limit_not_taken", status)]),
    ]


async def test_every_refusal_is_a_list_of_problems_with_the_status_of_its_code() -> None:
    registry, graph, gate, inputs, waiting_id = asking()
    store = MemoryStore()
    app = _app(store=store, registry=lambda _: registry)

    def refusal(response: Any) -> tuple[int, list[tuple[str, dict[str, Any]]]]:
        problems = [Problem.model_validate(problem) for problem in response.json()["detail"]]
        assert all(problem.msg for problem in problems)
        return response.status_code, [(problem.type, dict(problem.ctx)) for problem in problems]

    async with _serving(app) as client:
        assert refusal(await client.get("/runs/nonesuch")) == (404, [("unknown_run", {})])
        run_id = (
            await client.post(
                "/runs", json={"graph": graph.model_dump(mode="json"), "inputs": inputs}
            )
        ).json()["id"]
        assert refusal(await client.get(f"/runs/{run_id}", headers={"x-user": "bo"})) == (
            404,
            [("unknown_run", {})],
        )
        for answer in (True, False):  # the second is queued too, and refused once the run stops
            queued = await client.post(
                f"/runs/{run_id}/answers", json={"answers": {waiting_id: answer}}
            )
            assert _status(queued) == (202, "running")
        assert _status(await client.post(f"/runs/{run_id}/resume")) == (202, "running")
        raised = await client.post(f"/runs/{run_id}/resume", json={"max_items": 5})
        assert refusal(raised) == (409, [("new_item_limit_not_taken", {"status": "running"})])
        gate.set()
        assert (await store.ended(run_id)).status == "complete"
        late = await client.post(f"/runs/{run_id}/answers", json={"answers": {waiting_id: True}})
        assert refusal(late) == (
            422,
            [("not_waiting", {"waiting_id": waiting_id, "status": "complete"})],
        )
        assert _status(await client.post(f"/runs/{run_id}/resume")) == (202, "complete")
        assert refusal(await client.post(f"/runs/{run_id}/resume", json={"max_items": 5})) == (
            409,
            [("new_item_limit_not_taken", {"status": "complete"})],
        )
        waits = (
            await client.post(
                "/runs", json={"graph": graph.model_dump(mode="json"), "inputs": inputs}
            )
        ).json()["id"]
        assert (await store.ended(waits)).status == "waiting"
        wrong = await client.post(
            f"/runs/{waits}/answers", json={"answers": {waiting_id: "not a bool", "nonesuch": True}}
        )
        assert wrong.status_code == 422 and len(wrong.json()["detail"]) == 2
        declined = await client.post(
            f"/runs/{waits}/declines", json={"waiting_id": waiting_id, "reason": "No"}
        )
        assert _status(declined) == (202, "declined")
        assert declined.json()["cause"]["type"] == "answer_declined"
        assert refusal(
            await client.post(f"/runs/{waits}/declines", json={"waiting_id": waiting_id})
        ) == (422, [("not_waiting", {"waiting_id": waiting_id, "status": "declined"})])
        assert _status(await client.post(f"/runs/{waits}/resume")) == (202, "declined")
        assert refusal(await client.post("/runs/nonesuch/resume")) == (404, [("unknown_run", {})])


async def test_a_hosts_own_routes_on_the_route_class_refuse_as_the_routers_do() -> None:
    """A run the filter hides is a 404 on the host's route as on the router's, whether the route or its dependency
    asks the worker, and a header FastAPI refuses is a 422 that doesn't quote it."""
    registry, graph, gate, inputs, _ = asking()
    worker: Worker[Any, Any] = Worker(MemoryStore(), nodes_for=lambda _: registry)
    own_routes = APIRouter(prefix="/mine", route_class=RefusalRoute)

    async def run_of(
        run_id: str, allows: Annotated[Callable[[Any], bool], Depends(_own_runs)]
    ) -> RunView:
        return await worker.read(run_id, allows=allows)

    @own_routes.get("/{run_id}")
    async def read_mine(
        run_id: str, allows: Annotated[Callable[[Any], bool], Depends(_own_runs)]
    ) -> RunView:
        return await worker.read(run_id, allows=allows)

    # a default, not ``Annotated``: under ``from __future__ import annotations`` FastAPI can't resolve a local name
    @own_routes.get("/{run_id}/through-a-dependency")
    async def read_mine_through_a_dependency(run: RunView = Depends(run_of)) -> RunView:
        return run

    @own_routes.get("/{run_id}/counted")
    async def read_counted(run_id: str, count: Annotated[int, Header()]) -> int:
        return count

    app = FastAPI()
    app.include_router(run_router(worker, metadata=_metadata, run_filter=_own_runs))
    app.include_router(own_routes)

    async with _serving(app) as client:
        started = await client.post(
            "/runs", json={"graph": graph.model_dump(mode="json"), "inputs": inputs}
        )
        run_id = started.json()["id"]
        for path in (f"/runs/{run_id}", f"/mine/{run_id}", f"/mine/{run_id}/through-a-dependency"):
            assert (await client.get(path)).status_code == 200, path
            hidden = await client.get(path, headers={"x-user": "bo"})
            assert hidden.status_code == 404, path
            assert [(problem["type"], problem["loc"]) for problem in hidden.json()["detail"]] == [
                ("unknown_run", ["path", "run_id"])
            ]
        refused = await client.get(f"/mine/{run_id}/counted", headers={"count": "secret-123"})
        assert refused.status_code == 422
        assert "secret-123" not in refused.text
        gate.set()


async def test_an_invalid_call_error_from_a_guard_given_to_include_router_is_answered_as_a_refusal() -> (
    None
):
    """A host guards the routes that take any graph with ``include_router(router, dependencies=[...])``, and a guard
    that refuses with conductor's error is answered with its problems, not a 500."""

    def is_author() -> None:
        raise InvalidCallError([Problem(type="not_an_author", msg="Only an author may do that.")])

    worker: Worker[Any, Any] = Worker(MemoryStore(), nodes_for=lambda _: NodeRegistry())
    app = FastAPI()
    app.include_router(
        run_router(worker, metadata=_metadata, run_filter=_own_runs),
        dependencies=[Depends(is_author)],
    )

    async with _serving(app) as client:
        refused = await client.get("/nodes")

    assert refused.status_code == 422
    assert [problem["type"] for problem in refused.json()["detail"]] == ["not_an_author"]


@pytest.mark.parametrize("route_class", [APIRoute, RefusalRoute])
async def test_what_a_run_cant_give_in_a_hosts_own_route_is_a_500_and_a_wrong_input_a_422(
    route_class: type[APIRoute],
) -> None:
    """The host answers pydantic's ``ValidationError`` with a 422, as many do. A node that raises, or returns what JSON
    can't write, isn't one, and nothing of its exception reaches the client."""
    registry = NodeRegistry()

    @registry.node("double", title="Double", description="For a test.")
    def double(n: int) -> Any:
        if n == 13:
            raise ValueError("private")
        return object() if n == 14 else 2 * n

    graph = Graph.compile(make_graph(double), registry)
    routes = APIRouter(route_class=route_class)

    @routes.post("/double")
    async def run_double(inputs: dict[str, Any]) -> Any:
        return json.loads(graph.run_sync(inputs).outputs_to_json())

    app = FastAPI()
    app.include_router(routes)

    @app.exception_handler(ValidationError)
    async def refused(request: Request, error: ValidationError) -> JSONResponse:
        return JSONResponse({"detail": error.errors()}, status_code=422)

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        doubled = await client.post("/double", json={"n": 2})
        wrong = await client.post("/double", json={"n": "x"})
        failed = [await client.post("/double", json={"n": n}) for n in (13, 14)]

    assert doubled.json() == {"result": 4}
    assert wrong.status_code == 422
    assert [error["type"] for error in wrong.json()["detail"]] == ["invalid_input"]
    assert [(answer.status_code, answer.text) for answer in failed] == [
        (500, "Internal Server Error")
    ] * 2


@pytest.mark.parametrize("fault", ["raises", "returns what JSON can't write"])
async def test_a_run_that_failed_is_read_with_its_cause_and_nothing_of_the_nodes_exception(
    fault: str,
) -> None:
    """The router's routes answer with the failed run, not with an error: its ``cause`` says why, and it has no
    outputs. A run that can't be written fails the same way."""
    registry, store = NodeRegistry(), MemoryStore()

    @registry.node("fail", title="Fail", description="For a test.")
    def fail(text: str) -> Any:
        if fault == "raises":
            raise ValueError("private")
        return object()

    graph = make_graph(fail).model_dump(mode="json")
    async with _serving(_app(store=store, registry=lambda _: registry)) as client:
        started = await client.post("/runs", json={"graph": graph, "inputs": {"text": "a"}})
        run_id = started.json()["id"]
        await store.ended(run_id)
        read = await client.get(f"/runs/{run_id}")
        events = await client.get(f"/runs/{run_id}/events")

    assert started.status_code == 202 and read.status_code == 200
    run = read.json()
    assert (run["status"], run["outputs"], run["cause"]["type"], run["cause"]["loc"]) == (
        ("failed", None, "execution_failed", ["fail"])
        if fault == "raises"
        else ("failed", None, "run_unwritable", ["saved_run", "fail.result"])
    )
    assert "private" not in read.text + events.text and "run_end" in events.text


@pytest.mark.parametrize("dependencies", ["read a header", "read nothing"])
def test_each_route_declares_the_refusals_it_can_answer_with_in_one_shape(
    dependencies: str,
) -> None:
    """Every 404, 409 and 422 is JSON with a list of ``Problem``, also on the route that streams, and whether or not
    the host's dependencies read a parameter."""
    content = {"application/json": {"schema": {"$ref": "#/components/schemas/Refusal"}}}
    no_run, limit_not_taken, refused = (
        {"description": description, "content": content}
        for description in ("Not Found", "Conflict", "Validation Error")
    )
    reads_a_header = dependencies == "read a header"
    app = _app(
        store=MemoryStore(),
        registry=lambda _: NodeRegistry(),
        **({} if reads_a_header else {"metadata": lambda: {}, "run_filter": _every_run}),
    )
    schema = app.openapi()
    declared = {
        (verb, path): {
            code: response
            for code, response in operation["responses"].items()
            if code in ("404", "409", "422")
        }
        for path, verbs in schema["paths"].items()
        for verb, operation in verbs.items()
    }

    on_a_run = {"404": no_run, "422": refused}
    assert declared == {
        ("get", "/nodes"): {"422": refused},
        ("post", "/compile"): {"422": refused},
        ("post", "/runs"): on_a_run,
        ("post", "/estimate"): on_a_run,
        ("get", "/runs/{run_id}"): on_a_run,
        ("get", "/runs/{run_id}/events"): on_a_run,
        ("post", "/runs/{run_id}/answers"): on_a_run,
        ("post", "/runs/{run_id}/declines"): on_a_run,
        ("post", "/runs/{run_id}/resume"): {**on_a_run, "409": limit_not_taken},
        ("post", "/runs/{run_id}/again"): on_a_run,
        ("post", "/runs/{run_id}/cancel"): on_a_run,
    }
    components = schema["components"]["schemas"]
    assert components["Refusal"]["properties"]["detail"]["items"] == {
        "$ref": "#/components/schemas/Problem"
    }
    assert components["Problem"]["properties"]["ctx"]["additionalProperties"] == {
        "$ref": "#/components/schemas/JsonValue"
    }
    assert "HTTPValidationError" not in components


# -- a follower -----------------------------------------------------------------------------------


async def test_a_follower_gets_each_event_as_a_frame_with_its_number_and_last_event_id_goes_on_after_it() -> (
    None
):
    registry, graph, gate, inputs, _ = asking()
    gate.set()
    store = MemoryStore()

    async with _serving(_app(store=store, registry=lambda _: registry, poll=0.01)) as client:
        run_id = (
            await client.post(
                "/runs", json={"graph": graph.model_dump(mode="json"), "inputs": inputs}
            )
        ).json()["id"]
        await store.ended(run_id)
        whole = await client.get(f"/runs/{run_id}/events")
        frames = _frames(whole)
        assert frames == await store.stored_events(run_id) and (
            frames[-1]["type"],
            frames[-1]["status"],
        ) == ("run_end", "waiting")
        assert [line for line in whole.text.splitlines() if line.startswith("id: ")] == [
            f"id: {number}" for number in range(len(frames))
        ]
        rest = await client.get(
            f"/runs/{run_id}/events", headers={"Last-Event-ID": str(len(frames) - 3)}
        )
        assert _frames(rest) == frames[-2:]


async def test_a_follower_is_told_not_to_come_back_once_the_run_ended_for_good() -> None:
    """A browser opens a stream that ended again every few seconds, until it is a 204.

    A run that waits or ended early may go on, so whoever follows it keeps coming back and gets what comes then, also
    when someone else answered. One that is complete, cancelled or declined never goes on.
    """
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    failing = {"broken": True}

    @registry.node("mend", title="Mend", description="For a test.")
    def mend() -> str:
        if failing["broken"]:
            raise ValueError("private")
        return "mended"

    store = MemoryStore()
    asks = {"graph": graph.model_dump(mode="json"), "inputs": inputs}
    fails = {"graph": {"nodes": {"m": {"node": "mend"}}}}

    async with _serving(_app(store=store, registry=lambda _: registry, poll=0.01)) as client:

        async def started(body: dict[str, Any]) -> str:
            run_id: str = (await client.post("/runs", json=body)).json()["id"]
            await store.ended(run_id)
            return run_id

        async def after_the_last(run_id: str) -> Any:
            last = len(await store.stored_events(run_id)) - 1
            return await client.get(f"/runs/{run_id}/events", headers={"Last-Event-ID": str(last)})

        async def goes_on(run_id: str, route: str, body: dict[str, Any], ends: str) -> None:
            """Checks that a follower with every event is kept, and gets what comes once the run goes on."""
            seen = len(await store.stored_events(run_id))
            kept = await after_the_last(run_id)
            assert (kept.status_code, _frames(kept)) == (200, [])
            assert (await client.post(f"/runs/{run_id}/{route}", json=body)).status_code == 202
            assert (await store.ended(run_id)).status == ends
            rest = await client.get(
                f"/runs/{run_id}/events", headers={"Last-Event-ID": str(seen - 1)}
            )
            assert (rest.status_code, _frames(rest)[-1]["type"]) == (200, "run_end")

        answered, declined, cancelled = [await started(asks) for _ in range(3)]
        failed = await started(fails)
        failing["broken"] = False
        await goes_on(answered, "answers", {"answers": {waiting_id: True}}, "complete")
        await goes_on(declined, "declines", {"waiting_id": waiting_id}, "declined")
        await goes_on(cancelled, "cancel", {}, "cancelled")
        await goes_on(failed, "resume", {}, "complete")

        for run_id in (answered, declined, cancelled, failed):
            over = await after_the_last(run_id)
            assert (over.status_code, over.content) == (204, b"")
            # a page opened now still gets the whole run
            whole = await client.get(f"/runs/{run_id}/events")
            assert _frames(whole) == await store.stored_events(run_id)


def test_the_page_lists_each_event_by_its_name_told_apart_by_its_type() -> None:
    schema = _app(store=MemoryStore(), registry=lambda _: NodeRegistry()).openapi()
    followed = schema["paths"]["/runs/{run_id}/events"]["get"]["responses"]
    data = followed["200"]["content"]["text/event-stream"]["itemSchema"]["properties"]["data"]
    event = schema["components"]["schemas"]["Event"]

    assert data["contentSchema"] == {"$ref": "#/components/schemas/Event"}
    assert event["discriminator"]["propertyName"] == "type"
    assert {
        type_: ref.removeprefix("#/components/schemas/")
        for type_, ref in event["discriminator"]["mapping"].items()
    } == {
        "run_start": "RunStart",
        "node_start": "NodeStart",
        "node_emitted": "NodeEmitted",
        "node_progress": "NodeProgress",
        "node_complete": "NodeComplete",
        "node_failed": "NodeFailed",
        "node_retry": "NodeRetry",
        "node_waiting": "NodeWaiting",
        "run_checkpoint": "RunCheckpoint",
        "run_end": "RunEnd",
    }
    assert "content" not in followed["204"]


# -- progress -------------------------------------------------------------------------------------


def _uploads() -> tuple[NodeRegistry, dict[str, Any], list[str]]:
    """Builds a graph whose first node, ``upload``, costs nothing and hands on the files it is given.

    Then ``review`` is called once for each file.

    Returns:
        The registry, the graph, and ``calls``, the nodes called, in order.
    """
    registry, calls = NodeRegistry(), []

    @registry.node(
        "upload", title="Upload", description="For a test.", policy=Policy(costs_nothing=True)
    )
    def upload(files: list[str]) -> Series[str]:
        calls.append("upload")
        return files

    @registry.node("review", title="Review", description="For a test.")
    def review(file: str) -> str:
        calls.append("review")
        return file

    return registry, make_graph(upload, review).model_dump(mode="json"), calls


async def test_estimate_calls_only_the_nodes_that_cost_nothing_and_stores_nothing() -> None:
    registry, graph, calls = _uploads()
    store = MemoryStore()

    async with _serving(_app(store=store, registry=lambda _: registry)) as client:
        estimated = await client.post(
            "/estimate", json={"graph": graph, "inputs": {"files": ["a", "b", "c"]}}
        )

    assert estimated.status_code == 200
    assert estimated.json()["nodes"]["review"] == {
        "finished": 0,
        "waiting": 0,
        "skipped": 0,
        "none_input": 0,
        "known": 3,
        "total": 3,
    }
    assert calls == ["upload"] and store.rows == {}


async def test_estimate_refuses_inputs_the_graph_refuses() -> None:
    registry, graph, _ = _uploads()

    async with _serving(_app(store=MemoryStore(), registry=lambda _: registry)) as client:
        refused = await client.post("/estimate", json={"graph": graph, "inputs": {}})

    assert refused.status_code == 422 and [
        problem["type"] for problem in refused.json()["detail"]
    ] == ["missing_input"]


async def test_a_graph_that_writes_one_node_id_twice_is_refused_by_every_route_that_reads_a_graph() -> (
    None
):
    registry, _, _ = _uploads()
    store = MemoryStore()
    node = '{"node": "review", "inputs": {"file": {"graph_input": "file"}}}'
    graph = f'{{"nodes": {{"review": {node}, "review": {node}}}}}'
    as_json = {"content-type": "application/json"}

    async with _serving(_app(store=store, registry=lambda _: registry)) as client:
        answers = [
            await client.post("/compile", content=graph, headers=as_json),
            await client.post(
                "/runs", content=f'{{"graph": {graph}, "inputs": {{"file": "a"}}}}', headers=as_json
            ),
            await client.post(
                "/estimate",
                content=f'{{"graph": {graph}, "inputs": {{"file": "a"}}}}',
                headers=as_json,
            ),
        ]

    for answer in answers:
        assert answer.status_code == 422, answer.text
        assert [problem["type"] for problem in answer.json()["detail"]] == ["repeated_key"]
        assert [problem["loc"][0] for problem in answer.json()["detail"]] == ["body"]
    assert store.rows == {}


async def test_a_run_body_that_writes_graph_twice_is_refused_and_nothing_is_stored() -> None:
    registry, good, _ = _uploads()
    store = MemoryStore()
    bad = '{"nodes": {"review": {"inputs": {}}}}'
    body = f'{{"graph": {bad}, "graph": {json.dumps(good)}, "inputs": {{"files": ["a"]}}}}'

    async with _serving(_app(store=store, registry=lambda _: registry)) as client:
        answer = await client.post(
            "/runs", content=body, headers={"content-type": "application/json"}
        )

    assert answer.status_code == 422, answer.text
    assert [problem["type"] for problem in answer.json()["detail"]] == ["repeated_key"]
    assert store.rows == {}


@pytest.mark.parametrize(
    ("graph", "error"),
    [
        ('{"nodes": {"review": {"inputs": {"file": {"graph_input": "file"}}}}}', "missing"),
    ],
    ids=["a_node_with_no_node"],
)
async def test_a_run_of_a_graph_record_of_the_wrong_shape_is_refused_at_the_place_in_the_graph(
    graph: str, error: str
) -> None:
    registry, _, _ = _uploads()
    store = MemoryStore()

    async with _serving(_app(store=store, registry=lambda _: registry)) as client:
        answer = await client.post(
            "/runs",
            content=f'{{"graph": {graph}, "inputs": {{}}}}',
            headers={"content-type": "application/json"},
        )

    assert answer.status_code == 422, answer.text
    detail = answer.json()["detail"]
    assert [(problem["type"], problem["loc"]) for problem in detail] == [
        (error, ["body", "graph", "nodes", "review", "node"])
    ]
    assert store.rows == {}


async def test_a_run_read_once_it_stopped_has_its_progress() -> None:
    registry, graph, _ = _uploads()
    store = MemoryStore()

    async with _serving(_app(store=store, registry=lambda _: registry)) as client:
        run_id = (
            await client.post("/runs", json={"graph": graph, "inputs": {"files": ["a", "b"]}})
        ).json()["id"]
        await store.ended(run_id)
        view = (await client.get(f"/runs/{run_id}")).json()

    assert (view["progress"]["finished"], view["progress"]["total"]) == (3, 3)
    assert view["progress"]["nodes"]["review"] == {
        "finished": 2,
        "waiting": 0,
        "skipped": 0,
        "none_input": 0,
        "known": 2,
        "total": 2,
    }


# -- the schema, the surface, the page ------------------------------------------------------------


def test_an_operations_id_is_its_route_functions_name_without_fastapis_path_and_verb() -> None:
    schema = _app(store=MemoryStore(), registry=lambda _: NodeRegistry()).openapi()

    assert schema["paths"]["/nodes"]["get"]["operationId"] == "list_nodes"
    assert schema["paths"]["/runs/{run_id}/answers"]["post"]["operationId"] == "answer_run"


def test_the_schema_names_each_operation_and_body_as_a_generated_client_reads_them() -> None:
    schema = _app(store=MemoryStore(), registry=lambda _: NodeRegistry()).openapi()
    operations = {
        (verb, path): operation
        for path, verbs in schema["paths"].items()
        for verb, operation in verbs.items()
    }

    assert {key: operation["summary"] for key, operation in operations.items()} == {
        ("get", "/nodes"): "List Nodes",
        ("post", "/compile"): "Compile Graph",
        ("post", "/runs"): "Start Run",
        ("post", "/estimate"): "Estimate Run",
        ("get", "/runs/{run_id}"): "Read Run",
        ("get", "/runs/{run_id}/events"): "Follow Run",
        ("post", "/runs/{run_id}/answers"): "Answer Run",
        ("post", "/runs/{run_id}/declines"): "Decline Run",
        ("post", "/runs/{run_id}/resume"): "Resume Run",
        ("post", "/runs/{run_id}/again"): "Run Again",
        ("post", "/runs/{run_id}/cancel"): "Cancel Run",
    }
    assert all(operation.get("description") for operation in operations.values())
    assert "Resume" in schema["components"]["schemas"] and not [
        name for name in schema["components"]["schemas"] if name.startswith("Body_")
    ]
    for route, body in (("resume", "Resume"), ("cancel", "Cancel")):
        declared = operations["post", f"/runs/{{run_id}}/{route}"]["requestBody"]
        assert declared["content"]["application/json"]["schema"] == {
            "$ref": f"#/components/schemas/{body}",
            "default": {},
        }
    for route, body in (("answers", "Answers"), ("again", "Again"), ("declines", "Decline")):
        declared = operations["post", f"/runs/{{run_id}}/{route}"]["requestBody"]
        assert declared["required"] and declared["content"]["application/json"]["schema"] == {
            "$ref": f"#/components/schemas/{body}"
        }


def _refs(value: Any) -> list[str]:
    """Returns every ``$ref`` in a JSON schema, at any depth."""
    if isinstance(value, dict):
        own = [value["$ref"]] if "$ref" in value else []
        return own + [ref for item in value.values() for ref in _refs(item)]
    if isinstance(value, list):
        return [ref for item in value for ref in _refs(item)]
    return []


def test_every_ref_in_the_schema_resolves_and_a_graph_record_is_one_named_model() -> None:
    schema = _app(store=MemoryStore(), registry=lambda _: NodeRegistry()).openapi()

    def resolves(ref: str) -> bool:
        found: Any = schema
        for step in ref.removeprefix("#/").split("/"):
            if step not in found:
                return False
            found = found[step]
        return True

    assert [ref for ref in _refs(schema) if not resolves(ref)] == []
    for path, model in (
        ("/runs", "StartRun"),
        ("/estimate", "StartRun"),
        ("/compile", "GraphRecord"),
    ):
        body = schema["paths"][path]["post"]["requestBody"]
        assert body["required"] and body["content"]["application/json"]["schema"] == {
            "$ref": f"#/components/schemas/{model}"
        }, path
    components = schema["components"]["schemas"]
    assert (
        components["StartRun"]["properties"]["graph"]["$ref"] == "#/components/schemas/GraphRecord"
    )
    assert components["GraphRecord"]["properties"]["nodes"]["additionalProperties"] == {
        "$ref": "#/components/schemas/NodeRecord"
    }


async def test_a_body_whose_inputs_are_not_an_object_is_refused_as_fastapi_refuses_a_body() -> None:
    registry, graph, _ = _uploads()

    async with _serving(_app(store=MemoryStore(), registry=lambda _: registry)) as client:
        for path in ("/runs", "/estimate"):
            refused = await client.post(path, json={"graph": graph, "inputs": 3})

            assert refused.status_code == 422, path
            assert [(problem["type"], problem["loc"]) for problem in refused.json()["detail"]] == [
                ("dict_type", ["body", "inputs"])
            ]


async def test_a_request_fastapi_refuses_is_answered_without_quoting_what_it_sent() -> None:
    """Pydantic keeps the refused value in each error's ``input``, and a refusal never quotes a value."""
    registry, graph, _ = _uploads()
    secret = "secret-123"
    refusals = [
        ("post", "/runs", {"json": {"inputs": {"x": secret}}}),
        ("post", "/estimate", {"json": {"graph": graph, "inputs": [secret]}}),
        ("post", "/runs/r/resume", {"json": {"max_items": secret}}),
        ("post", "/runs/r/answers", {"json": [secret]}),
        ("post", "/runs/r/answers", {"json": {"answers": secret}}),
        ("post", "/runs/r/again", {"json": {"inputs": {}, "forget": secret}}),
        ("post", "/runs/r/declines", {"json": {"waiting_id": "w", "reason": [secret]}}),
        ("post", "/runs/r/again", {"json": secret}),
        ("get", "/runs/r/events", {"headers": {"last-event-id": secret}}),
    ]

    async with _serving(_app(store=MemoryStore(), registry=lambda _: registry)) as client:
        for method, path, request in refusals:
            refused = await client.request(method, path, **request)

            assert refused.status_code == 422, path
            assert secret not in refused.text, path
            assert all("input" not in error for error in refused.json()["detail"]), path


@pytest.mark.parametrize(
    ("body", "code"),
    [
        (b'{"graph": ', "json_invalid"),
        (b'{"graph": "\xff"}', "json_invalid"),
        (b'{"reason": "a", "reason": "b"}', "repeated_key"),
        (b'{"reason": ' + b"[" * 200_000 + b"]" * 200_000 + b"}", "json_invalid"),
    ],
    ids=["half", "not-utf-8", "a-key-twice", "nested-too-deep"],
)
async def test_every_route_reads_its_body_with_conductors_reader(body: bytes, code: str) -> None:
    """Text that isn't JSON, or that writes a key twice, is one problem at the body, on a host's own route too."""
    own = APIRouter(route_class=RefusalRoute)

    @own.post("/own")
    def own_route(body: dict[str, Any]) -> None:
        raise NotImplementedError

    app = _app(store=MemoryStore(), registry=lambda _: NodeRegistry())
    app.include_router(own)
    routes = [
        path.replace("{run_id}", "r")
        for path, verbs in app.openapi()["paths"].items()
        if "post" in verbs
    ]
    assert len(routes) == 9

    async with _serving(app) as client:
        for path in routes:
            refused = await client.post(
                path, content=body, headers={"content-type": "application/json"}
            )

            assert refused.status_code == 422, path
            (problem,) = refused.json()["detail"]
            assert (problem["type"], problem["loc"]) == (code, ["body"]), path


@dataclasses.dataclass
class Booking:
    """An answer of two questions."""

    room: str
    seats: int


async def test_a_host_route_that_reads_the_json_itself_reads_it_once_and_refuses_as_the_others() -> (
    None
):
    """``request.json()`` gives the one value each time, as on any FastAPI route, and a body it can't read is the
    422 of every route, not an error for the route to catch."""
    own = APIRouter(route_class=RefusalRoute)

    @own.post("/own")
    async def own_route(request: Request) -> bool:
        try:
            return await request.json() is await request.json()
        except ValueError:
            return False

    app = FastAPI()
    app.include_router(own)
    async with _serving(app) as client:
        read = await client.post("/own", json={"a": 1})
        refused = await client.post("/own", content=b"{nope")

    assert (read.status_code, read.json()) == (200, True)
    assert refused.status_code == 422
    assert [(problem["type"], problem["loc"]) for problem in refused.json()["detail"]] == [
        ("json_invalid", ["body"])
    ]


async def test_a_yes_or_no_for_a_nodes_version_has_the_type_it_has_in_python() -> None:
    own = APIRouter(route_class=RefusalRoute)

    @own.post("/own")
    def own_route(record: GraphRecord) -> None:
        raise NotImplementedError

    app = _app(store=MemoryStore(), registry=lambda _: NodeRegistry())
    app.include_router(own)
    graph = {"nodes": {"a": {"node": "x", "version": True}}}
    place = ["nodes", "a", "version"]
    async with _serving(app) as client:
        for path, body, loc in (
            ("/compile", graph, ["body", *place]),
            ("/runs", {"graph": graph}, ["body", "graph", *place]),
            ("/estimate", {"graph": graph}, ["body", "graph", *place]),
            ("/own", graph, ["body", *place]),
        ):
            (problem,) = (await client.post(path, json=body)).json()["detail"]
            assert (problem["type"], problem["loc"]) == ("bool_is_not_a_number", loc), path


@pytest.mark.parametrize("number", [2**31, 2**63, -2, -(2**64)])
async def test_a_last_event_id_no_event_can_have_is_refused_before_the_store_is_asked(
    number: int, tmp_path: Any
) -> None:
    app = _app(store=SqliteRunStore(tmp_path / "runs.db"), registry=lambda _: NodeRegistry())
    async with _serving(app) as client:
        refused = await client.get("/runs/r/events", headers={"Last-Event-ID": str(number)})

    assert refused.status_code == 422
    assert [problem["loc"] for problem in refused.json()["detail"]] == [["header", "last-event-id"]]
    assert str(number) not in refused.text


async def test_a_refused_reply_or_a_refused_change_names_nothing_of_pythons() -> None:
    """Who sends a reply or asks for a new run over HTTP has no ``run`` and calls no ``make_graph``."""

    registry, store = NodeRegistry(), MemoryStore()

    @registry.node("book", title="Book", description="For a test.", asks=True)
    def book(meeting: str) -> Booking:
        raise Ask(f"Which room for {meeting}?")

    body = {"graph": make_graph(book).model_dump(mode="json"), "inputs": {"meeting": "a"}}
    answer = {"room": "A", "seats": 4}
    async with _serving(_app(store=store, registry=lambda _: registry)) as client:
        run_id = (await client.post("/runs", json=body)).json()["id"]
        await store.ended(run_id)
        waiting_id = (await client.get(f"/runs/{run_id}")).json()["waiting"][0]["id"]
        refused = {
            route: (await client.post(f"/runs/{run_id}/{route.split()[0]}", json=sent)).json()
            for route, sent in {
                "answers of no question": {"answers": {waiting_id: {**answer, "colour": "red"}}},
                "answers twice": {"answers": {waiting_id: answer, "book": answer}},
                "again": {"forget": ["nope"]},
            }.items()
        }

    assert {
        route: [(problem["type"], problem["msg"]) for problem in answer["detail"]]
        for route, answer in refused.items()
    } == {
        "answers of no question": [
            (
                "unknown_question",
                "The call asks no question 'colour'. Use the name of a question it asks, or remove 'colour' from the "
                "answer.",
            )
        ],
        "answers twice": [
            (
                "answer_given_twice",
                "The call 'book' names is answered twice. Give it one answer.",
            )
        ],
        "again": [
            (
                "node_not_in_graph",
                "'nope' isn't a node of this graph. Use the id of one of its nodes. Only a node to forget may be inside a "
                "subgraph, named by a path such as 'loud/shout'.",
            )
        ],
    }


async def test_a_run_started_from_a_previous_one_reuses_its_work_and_one_the_filter_hides_is_a_404() -> (
    None
):
    registry, graph, calls = _uploads()
    store = MemoryStore()

    async with _serving(_app(store=store, registry=lambda _: registry)) as client:
        first = (
            await client.post("/runs", json={"graph": graph, "inputs": {"files": ["a", "b"]}})
        ).json()["id"]
        await store.ended(first)
        body = {"graph": graph, "inputs": {"files": ["a", "b", "c"]}, "previous": first}
        estimated = await client.post("/estimate", json=body)
        hidden = await client.post("/runs", json=body, headers={"x-user": "bo"})
        unknown = await client.post("/runs", json={**body, "previous": "nope"})
        second = (await client.post("/runs", json=body)).json()["id"]
        ended = await store.ended(second)

    # an estimate checks the previous run just as a start does, and counts a reused call as finished
    counted = estimated.json()["nodes"]["review"]
    assert (counted["finished"], counted["total"]) == (2, 3)
    # the 404 names the body's field, so a client doesn't read it as a route that isn't there
    for refused in (hidden, unknown):
        assert (
            refused.status_code,
            [(problem["type"], problem["loc"]) for problem in refused.json()["detail"]],
        ) == (404, [("unknown_run", ["body", "previous"])])
    assert ended.outputs == {"result": ["a", "b", "c"]}
    assert calls.count("review") == 3  # two for the first run, one for the file the second added


def test_an_app_with_a_typed_router_and_a_route_of_its_own_has_one_runview_component() -> None:
    app = _app(
        store=MemoryStore(),
        registry=lambda _: NodeRegistry(),
        metadata=_member,
        run_filter=_team_runs,
        metadata_type=_Member,
    )

    @app.get("/mine/{run_id}")
    def mine(run_id: str) -> RunView:
        raise NotImplementedError

    schema = app.openapi()
    assert [name for name in schema["components"]["schemas"] if "RunView" in name] == ["RunView"]
    for path in ("/runs/{run_id}", "/mine/{run_id}"):
        answer = schema["paths"][path]["get"]["responses"]["200"]["content"]["application/json"]
        assert answer["schema"] == {"$ref": "#/components/schemas/RunView"}, path


class _Camel(BaseModel):
    """Metadata whose field has a camelCase alias."""

    user_id: str = Field(alias="userId")


async def test_metadata_with_an_alias_is_stored_so_it_reads_back_and_a_resume_gets_it() -> None:
    registry, _, graph = _doubling()
    store = MemoryStore()
    app = _app(
        store=store,
        registry=lambda _: registry,
        metadata=lambda: _Camel(userId="anna"),
        run_filter=lambda: lambda metadata: metadata.user_id == "anna",
        metadata_type=_Camel,
    )

    async with _serving(app) as client:
        started = await client.post("/runs", json={"graph": graph, "inputs": {"x": 1}})
        assert started.status_code == 202, started.text
        run_id = started.json()["id"]
        assert (await store.ended(run_id)).outputs == {"result": 2}
        assert (await client.get(f"/runs/{run_id}")).status_code == 200


async def test_metadata_not_of_the_workers_type_is_a_bug_of_the_host_that_raises_before_anything_is_stored() -> (
    None
):
    """Metadata of the wrong type is the host's bug, so it raises and nothing is stored.

    The metadata comes from the host's own dependency, not from the caller. So pydantic's error is raised as it is,
    the caller gets a 500, and no run is stored.
    """
    registry, _, graph = _doubling()
    store = MemoryStore()
    app = _app(
        store=store,
        registry=lambda _: registry,
        metadata=lambda: {"user": 7},
        run_filter=_every_run,
    )

    async with _serving(app) as client:
        for path in ("/runs", "/estimate"):
            with pytest.raises(ValidationError):
                await client.post(path, json={"graph": graph, "inputs": {"x": 1}})

    assert store.rows == {}


async def test_a_key_a_body_doesnt_know_is_refused_never_dropped() -> None:
    registry, graph, _ = _uploads()
    store = MemoryStore()

    async with _serving(_app(store=store, registry=lambda _: registry)) as client:
        typo = await client.post("/runs", json={"graph": graph, "previus": "x"})
        run_id = (
            await client.post("/runs", json={"graph": graph, "inputs": {"files": ["a"]}})
        ).json()["id"]
        await store.ended(run_id)
        resumed = await client.post(f"/runs/{run_id}/resume", json={"max_item": 5})

    for refused, loc in ((typo, ["body", "previus"]), (resumed, ["body", "max_item"])):
        assert refused.status_code == 422
        assert [(problem["type"], problem["loc"]) for problem in refused.json()["detail"]] == [
            ("extra_forbidden", loc)
        ]


async def test_answers_and_again_refuse_a_bare_body_and_anything_but_their_own_keys() -> None:
    """The bodies of an earlier release, the answers or the inputs with no key around them, are refused whole and
    never read as something else. Nothing is written."""
    registry, graph, gate, inputs, waiting_id = asking()
    gate.set()
    store = MemoryStore()

    async with _serving(_app(store=store, registry=lambda _: registry)) as client:
        started = await client.post(
            "/runs", json={"graph": graph.model_dump(mode="json"), "inputs": inputs}
        )
        run_id = started.json()["id"]
        await store.ended(run_id)
        rows = dict(store.rows)
        for route, sent, expected in (
            (
                "answers",
                {waiting_id: True},
                [("missing", "answers"), ("extra_forbidden", waiting_id)],
            ),
            ("answers", {}, [("missing", "answers")]),
            ("answers", {"answers": [True]}, [("dict_type", "answers")]),
            ("answers", {"answers": {}, "other": 1}, [("extra_forbidden", "other")]),
            ("again", {"text": "z"}, [("extra_forbidden", "text")]),
            ("again", {"inputs": "z"}, [("dict_type", "inputs")]),
            ("again", {"forget": "busy"}, [("list_type", "forget")]),
        ):
            refused = await client.post(f"/runs/{run_id}/{route}", json=sent)
            assert (
                refused.status_code,
                [(p["type"], p["loc"]) for p in refused.json()["detail"]],
            ) == (
                422,
                [(code, ["body", key]) for code, key in expected],
            ), (route, sent)
        unknown = await client.post(f"/runs/{run_id}/again", json={"forget": ["nope"]})
        assert store.rows == rows

    assert (unknown.status_code, [(p["type"], p["loc"]) for p in unknown.json()["detail"]]) == (
        422,
        [("node_not_in_graph", ["body", "forget", 0])],
    )


async def test_again_calls_a_forgotten_node_again_though_nothing_it_receives_changed() -> None:
    registry, calls = NodeRegistry(), []

    @registry.node("fetch", title="Fetch", description="For a test.")
    def fetch(url: str) -> str:
        calls.append(url)
        return url

    store = MemoryStore()
    async with _serving(_app(store=store, registry=lambda _: registry)) as client:
        started = await client.post(
            "/runs",
            json={"graph": make_graph(fetch).model_dump(mode="json"), "inputs": {"url": "a"}},
        )
        run_id = started.json()["id"]
        await store.ended(run_id)
        for body, made in (({}, ["a"]), ({"forget": ["fetch"]}, ["a", "a"])):
            again = await client.post(f"/runs/{run_id}/again", json=body)
            assert (await store.ended(again.json()["id"])).status == "complete"
            assert calls == made


async def test_again_forgets_one_node_inside_a_subgraph_by_its_path() -> None:
    registry, calls = NodeRegistry(), []

    @registry.node("fetch", title="Fetch", description="For a test.")
    def fetch(url: str) -> str:
        calls.append("fetch")
        return url

    @registry.node("read", title="Read", description="For a test.")
    def read(page: str) -> str:
        calls.append("read")
        return page

    pages = subgraph("pages", make_graph(fetch, read), title="Pages", description="For a test.")
    registry.add(pages)
    store = MemoryStore()
    async with _serving(_app(store=store, registry=lambda _: registry)) as client:
        started = await client.post(
            "/runs",
            json={"graph": make_graph(pages).model_dump(mode="json"), "inputs": {"url": "a"}},
        )
        run_id = started.json()["id"]
        await store.ended(run_id)
        calls.clear()
        again = await client.post(f"/runs/{run_id}/again", json={"forget": ["pages/fetch"]})
        assert (await store.ended(again.json()["id"])).status == "complete"
        assert calls == ["fetch"]
        unknown = await client.post(f"/runs/{run_id}/again", json={"forget": ["pages/gone"]})
        assert [(p["type"], p["loc"]) for p in unknown.json()["detail"]] == [
            ("node_not_in_graph", ["body", "forget", 0])
        ]


async def test_a_route_reads_the_run_once_to_check_the_filter_and_answer() -> None:
    registry, graph, gate, inputs, _ = asking()
    gate.set()

    class CountsReads(MemoryStore):
        reads = 0

        async def get(self, run_id: str) -> StoredRun | None:
            self.reads += 1
            return await super().get(run_id)

    store = CountsReads()
    async with _serving(_app(store=store, registry=lambda _: registry, poll=0.01)) as client:
        run_id = (
            await client.post(
                "/runs", json={"graph": graph.model_dump(mode="json"), "inputs": inputs}
            )
        ).json()["id"]
        await store.ended(run_id)
        reads = {}
        for name, call in (
            ("read", lambda: client.get(f"/runs/{run_id}")),
            ("events", lambda: client.get(f"/runs/{run_id}/events")),
            ("hidden", lambda: client.get(f"/runs/{run_id}", headers={"x-user": "bo"})),
        ):
            store.reads = 0
            assert (await call()).status_code in (200, 404)
            reads[name] = store.reads

    assert reads == {"read": 1, "events": 1, "hidden": 1}


#: Half of an emoji's pair, as a body writes it. Python reads it from JSON, and no JSON or UTF-8 can write it.
_HALF = "\\ud83d"
_UPPER = '"node": "upper", "inputs": {"text": {"constant": "a"}}'


@pytest.mark.parametrize("path", ["/compile", "/estimate", "/runs"])
@pytest.mark.parametrize(
    ("record", "code"),
    [
        (f'{{"nodes": {{"{_HALF}": {{{_UPPER}}}}}}}', "not_a_name"),
        (
            f'{{"nodes": {{"a": {{"node": "upper", "inputs": {{"{_HALF}": {{"constant": 1}}}}}}}}}}',
            "not_a_name",
        ),
        (
            f'{{"nodes": {{"a": {{"node": "upper", "inputs": {{"text": {{"sources": [{{"node": "{_HALF}", "output": "result"}}]}}}}}}}}}}',
            "not_a_name",
        ),
        (
            f'{{"nodes": {{"a": {{"node": "upper", "inputs": {{"text": {{"sources": [{{"node": "b", "output": "result", "field": "{_HALF}"}}]}}}}}}}}}}',
            "not_a_field",
        ),
        (
            f'{{"nodes": {{"a": {{"node": "upper", "inputs": {{"text": {{"graph_input": "{_HALF}"}}}}}}}}}}',
            "not_a_name",
        ),
        (f'{{"inputs": {{"{_HALF}": {{}}}}}}', "not_a_name"),
        (
            f'{{"nodes": {{"a": {{{_UPPER}}}}}, "outputs": {{"{_HALF}": {{"node": "a", "output": "result"}}}}}}',
            "not_a_name",
        ),
        (f'{{"outputs": {{"o": {{"node": "a", "output": "{_HALF}"}}}}}}', "not_a_name"),
        (f'{{"nodes": {{"a": {{"node": "{_HALF}"}}}}}}', "no_json_form"),
        (f'{{"nodes": {{"a": {{{_UPPER}, "display": {{"x": "{_HALF}"}}}}}}}}', "no_json_form"),
        (f'{{"nodes": {{"a": {{{_UPPER}, "display": {{"{_HALF}": 1}}}}}}}}', None),
        (f'{{"inputs": {{"t": {{"title": "{_HALF}"}}}}}}', "no_json_form"),
        (f'{{"inputs": {{"t": {{"description": "{_HALF}"}}}}}}', "no_json_form"),
        (f'{{"inputs": {{"t": {{"display": {{"x": "{_HALF}"}}}}}}}}', "no_json_form"),
    ],
    ids=[
        "node-id",
        "input-name",
        "edge-source",
        "edge-field",
        "graph-input-taken",
        "graph-input",
        "graph-output",
        "graph-output-source",
        "node-type",
        "display",
        "display-key",
        "title",
        "description",
        "graph-inputs-display",
    ],
)
async def test_a_graph_with_half_an_emoji_in_it_is_refused_where_it_is(
    path: str, record: str, code: str | None
) -> None:
    """A name with one was taken, and then no answer that named it could be written, a 500."""
    app = _app(registry=lambda metadata: asking(), store=MemoryStore())
    body = record if path == "/compile" else f'{{"graph": {record}}}'
    async with _serving(app) as client:
        answer = await client.post(path, content=body, headers={"content-type": "application/json"})

    assert answer.status_code == 422, answer.text
    (problem,) = answer.json()["detail"]
    if code is not None:  # pydantic names a key that isn't UTF-8 with a type of its own
        assert problem["type"] == code


@pytest.mark.parametrize(
    "raises", [NodeError("half \ud83d"), Ask("half \ud83d")], ids=["error", "ask"]
)
async def test_a_run_whose_node_says_half_an_emoji_fails_and_can_be_read(
    raises: BaseException,
) -> None:
    registry = NodeRegistry()

    @registry.node("say", title="Say", description="For a test.", asks=True)
    def say() -> str:
        raise raises

    store = MemoryStore()
    app = _app(registry=lambda metadata: registry, store=store)
    async with _serving(app) as client:
        started = await client.post("/runs", json={"graph": {"nodes": {"s": {"node": "say"}}}})
        assert started.status_code == 202, started.text
        await store.ended(started.json()["id"])
        read = await client.get(f"/runs/{started.json()['id']}")

    assert (read.status_code, read.json()["status"]) == (200, "failed")


_NO_LONGER_LOADED = {
    "a-node-that-is-gone": (
        lambda row: row,
        NodeRegistry,
        ("unknown_node", ["nodes", "approve"]),
    ),
    "a-declared-type-that-is-gone": (
        lambda row: dataclasses.replace(
            row, graph=row.graph.replace('"amount":{}', '"amount":{"type":"gone"}')
        ),
        None,
        ("unknown_type", ["inputs", "amount", "type"]),
    ),
    "a-saved-run-that-is-not-one": (
        lambda row: dataclasses.replace(row, run='{"x": 1}'),
        None,
        ("saved_run_unreadable", ["saved_run"]),
    ),
}


@pytest.mark.parametrize("why", _NO_LONGER_LOADED)
async def test_a_stored_run_that_no_longer_loads_is_refused_at_the_id_of_the_run(why: str) -> None:
    """The client sent the run's id and not its graph, so the place is in the run the id names.

    ``again`` takes ``inputs`` too, and the graph of the run has ``inputs`` of its own, which the client never sent.
    """
    edited, registry_now, (problem_type, place) = _NO_LONGER_LOADED[why]
    registry: NodeRegistry[Any] = NodeRegistry()

    @registry.node("approve", asks=True)
    def approve(amount: int) -> bool:
        raise Ask("Approve?")

    @registry.node("fails")
    def fails(amount: int) -> int:
        raise NodeError("No")

    now = {"registry": registry}
    store = MemoryStore()
    async with _serving(_app(store=store, registry=lambda _: now["registry"])) as client:
        ids = {}
        for node_id in ("approve", "fails"):
            graph = make_graph(("approve", registry[node_id])).model_dump(mode="json")
            started = await client.post("/runs", json={"graph": graph, "inputs": {"amount": 5}})
            ids[node_id] = started.json()["id"]
            await store.ended(ids[node_id])
            store.rows[ids[node_id]] = edited(store.rows[ids[node_id]])
        now["registry"] = registry_now() if registry_now else registry
        asked, failed = ids["approve"], ids["fails"]
        answers = {
            "answer": await client.post(
                f"/runs/{asked}/answers", json={"answers": {"approve": True}}
            ),
            "decline": await client.post(f"/runs/{asked}/declines", json={"waiting_id": "approve"}),
            "again": await client.post(f"/runs/{asked}/again", json={"inputs": {"amount": 6}}),
            "resume": await client.post(f"/runs/{failed}/resume", json={"max_items": 5}),
        }

    assert {
        call: [(problem["type"], problem["loc"]) for problem in answer.json()["detail"]]
        for call, answer in answers.items()
    } == dict.fromkeys(answers, [(problem_type, ["path", "run_id", *place])])


async def test_the_cause_of_a_run_that_could_not_be_resumed_is_as_a_refused_call_has_it() -> None:
    registry: NodeRegistry[Any] = NodeRegistry()

    @registry.node("fails")
    def fails(amount: int) -> int:
        raise NodeError("No")

    now = {"registry": registry}
    store = MemoryStore()
    graph = make_graph(fails).model_dump(mode="json")
    async with _serving(_app(store=store, registry=lambda _: now["registry"])) as client:
        started = await client.post("/runs", json={"graph": graph, "inputs": {"amount": 5}})
        run_id = started.json()["id"]
        assert (await store.ended(run_id)).status == "failed"
        now["registry"] = NodeRegistry()
        await client.post(f"/runs/{run_id}/resume")
        ended = await store.ended(run_id)

    assert ended.cause is not None
    assert (ended.cause.type, ended.cause.loc) == ("unknown_node", ("run_id", "nodes", "fails"))


async def test_a_refusal_says_which_part_of_the_request_has_the_argument() -> None:
    """A name is where the request has it: in its path, a prefix's included, else in its query, else in its body."""
    worker: Worker[Any, Any] = Worker(MemoryStore(), nodes_for=lambda metadata: NodeRegistry())
    own = APIRouter(route_class=RefusalRoute)

    async def may_see(run_id: str) -> None:
        await worker.read(run_id, allows=lambda metadata: True)

    @own.get("/notes")
    async def notes() -> str:
        return "none"

    @own.get("/found")
    async def found(run_id: str) -> RunView:
        return await worker.read(run_id, allows=lambda metadata: True)

    app = _app(store=MemoryStore(), registry=lambda _: NodeRegistry())
    app.include_router(own)
    app.include_router(own, prefix="/runs/{run_id}", dependencies=[Depends(may_see)])
    async with _serving(app) as client:
        answers = [
            await client.get("/runs/gone/notes"),
            await client.get("/found", params={"run_id": "gone"}),
            await client.post("/runs", json={"graph": {"nodes": {"s": {"node": "gone"}}}}),
        ]

    assert [answer.json()["detail"][0]["loc"] for answer in answers] == [
        ["path", "run_id"],
        ["query", "run_id"],
        ["body", "graph", "nodes", "s"],
    ]
