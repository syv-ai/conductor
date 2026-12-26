# Serving runs over HTTP

Some runs outlive a request. A node might ask a person to approve something, and the answer comes the next day. Or the server restarts halfway through a long run. For that, `syv-conductor-providers` gives you a FastAPI router that keeps runs in your database. You can start a run, follow its events, answer its questions, resume it and cancel it, with one server process or ten.

```bash
uv add "syv-conductor-providers[fastapi]"
```

`conductor_providers` has the worker and the store, and `conductor_providers.fastapi` the routes. Only the routes need FastAPI: leave out `[fastapi]` if you call the worker from another framework, or from none.

A worker keeps each run as a row in a store. `SqliteRunStore` is one that comes with the package, in a file that every process on the machine can share. For a database of your own, such as Postgres, or for columns of your own beside a run's, you [write a store](#writing-a-store): six small methods.

The test suite runs this page as written: two uvicorn workers on one SQLite file, one of them killed mid-run, one shut down mid-run, and two answers sent to one run at once.

**When to run your own instead.** The worker calls nodes on threads of its own process, so it can't stop a node that hangs, or cap the memory one takes. If you need that, run each run in a process of its own, which you can kill and limit. There, save `run.to_json()` before you start, so a kill before the first checkpoint loses no inputs. Then loop over `run.stream(checkpoint_every=5)`, save `event.run.to_json()` at each `run_checkpoint` and at the `run_end`, and after a kill go on in a new process with `Run.from_json(saved, graph)`. The reference has the loop, under `python -m conductor.about events`.

## The smallest app

You need three things: a store, which keeps the runs, a worker, which does the real work, and the router, which puts routes in front of it. Save this as `app.py`. It has one node, which asks a person to approve an invoice:

```python
from collections.abc import Callable
from dataclasses import dataclass
from threading import Event
from typing import Annotated

from conductor import Ask, NodeRegistry
from conductor_providers import SqliteRunStore, Worker
from conductor_providers.fastapi import run_router
from fastapi import Depends, FastAPI


@dataclass(frozen=True)
class HostContext:
    """What a run's nodes get from you: who started the run, whether it was asked to stop, and the run's id."""

    user: str
    stop: Event
    run_id: str  # in an estimate, a new id that no stored run has


def current_user() -> str:
    return "anna"  # yours: your login


def run_metadata(user: Annotated[str, Depends(current_user)]) -> dict[str, str]:
    return {"user": user}  # kept on every run this user starts


def own_runs(user: Annotated[str, Depends(current_user)]) -> Callable[[dict[str, str]], bool]:
    return lambda metadata: metadata["user"] == user  # a user sees only their own runs


registry = NodeRegistry(context_type=HostContext)  # yours: your nodes


@registry.node("approve", title="Approve", description="Asks a person to approve an invoice.", asks=True)
def approve(invoice: str) -> bool:
    raise Ask(f"Approve {invoice}?")


worker = Worker(
    SqliteRunStore("runs.db"),
    nodes_for=lambda metadata: registry,
    context=lambda run_id, metadata, stop: HostContext(metadata["user"], stop, run_id),
)
app = FastAPI()
app.include_router(run_router(worker, metadata=run_metadata, run_filter=own_runs))
```

A client starts a run by sending a graph. An editor would build one. Here, `make_graph` makes a graph of the one node, and this prints it as JSON, in a Python shell after `from app import approve`:

```python
from conductor import make_graph

print(make_graph(approve).model_dump_json())  # {"inputs":{"invoice":{}},"nodes":{"approve":{"node":"approve","inputs":{"invoice":{"graph_input":"invoice"}}}},"outputs":{"result":{"node":"approve","output":"result"}}}
```

Start the app with `uvicorn app:app`, and drive a run with `curl`:

```bash
curl -X POST localhost:8000/runs -H 'content-type: application/json' -d '{"graph": {"inputs":{"invoice":{}},"nodes":{"approve":{"node":"approve","inputs":{"invoice":{"graph_input":"invoice"}}}},"outputs":{"result":{"node":"approve","output":"result"}}}, "inputs": {"invoice": "A-17"}}'
# {"waiting": [], "outputs": null, ..., "id": "9b2c6f1e4d3a4f0e8c7b6a5d4e3f2a1b", ..., "status": "running", ...}
RUN=9b2c6f1e4d3a4f0e8c7b6a5d4e3f2a1b  # the id you got
curl localhost:8000/runs/$RUN
# {"waiting": [{"loc": ["approve"], "node": "approve", "version": 1, "prompt": "Approve A-17?", ..., "id": "approve~cf7f06c9"}], ..., "status": "waiting", ...}
curl -X POST localhost:8000/runs/$RUN/answers -H 'content-type: application/json' -d '{"answers": {"approve~cf7f06c9": true}}'
# {"waiting": [], ..., "status": "running", ...}
curl localhost:8000/runs/$RUN
# {"waiting": [], "outputs": {"result": true}, ..., "status": "complete", ...}
```

A waiting id names the call (`approve`) and, after the `~`, the question it asked. To answer later, such as from a link in an email, keep the id without its `~` part, which answers whatever question waits on that call, or read the id from the run again when the person comes back: every id a waiting run lists can be answered, also after a deploy. A whole id you kept may be out of date by then. A deploy that changes the node's code gives the question a new id, even when it reads the same, and the run lists that one once it goes on. An answer by the old one is then refused as `answer_stale`, with the new id in `ctx.current`.

### The SQLite store

`SqliteRunStore` makes the file and its tables if they aren't there. Keep the file on a local disk, since SQLite can't share one over a network. The table `runs` has a column for each field of a `StoredRun`, and `events` has `run_id`, `seq` and `body`. SQL of yours may read both, such as to list one user's runs by the `metadata` they keep:

```python
import sqlite3
from contextlib import closing


def runs_of(path: str, user: str) -> list[tuple[str, str]]:
    """The user's runs, each as its id and its status."""
    with closing(sqlite3.connect(path)) as connection:
        return connection.execute(
            "SELECT id, status FROM runs WHERE json_extract(metadata, '$.user') = ?", (user,)
        ).fetchall()
```

Your SQL may also delete a run that isn't `running`. Delete its events with it, in one transaction. If they stay, a new run under the same id begins with the old run's events:

```python
def delete_run(path: str, run_id: str) -> bool:
    """Deletes a run that has stopped, and its events; False for one that is running or isn't there."""
    with closing(sqlite3.connect(path, timeout=30, isolation_level=None)) as connection:
        connection.execute("BEGIN IMMEDIATE")
        deleted = connection.execute("DELETE FROM runs WHERE id = ? AND status != 'running'", (run_id,)).rowcount
        if deleted:
            connection.execute("DELETE FROM events WHERE run_id = ?", (run_id,))
        connection.execute("COMMIT")
    return bool(deleted)
```

Leave every other write to the worker.

## Who sees which run

Every run keeps some metadata: whatever you want to know about it later, such as who started it. The router asks your `metadata` dependency for it when a run starts, and writes it to the run once. Above, it is `{"user": "anna"}`.

Your `run_filter` dependency decides which runs a request may open. It gives back a test of a run's metadata, and the router asks it on every route under `/runs/{id}`, on the row it reads to answer anyway. A run it turns away answers 404, just like an id that doesn't exist. So nobody learns about runs they may not see.

The metadata can be a pydantic model of yours instead of a dict. Here a run is seen by everyone in the team it was started in:

```python
from pydantic import BaseModel


class Member(BaseModel):
    user: str
    team: str


def current_member() -> Member:
    return Member(user="anna", team="sales")  # yours: your login


def team_runs(member: Annotated[Member, Depends(current_member)]) -> Callable[[Member], bool]:
    return lambda started: started.team == member.team
```

Make the worker with `metadata_type=Member`, so it reads the metadata back as a `Member`, and pass `metadata=current_member, run_filter=team_runs` to the router. `nodes_for` and `context` then get a `Member` too, which is how you give each team its own nodes.

A host with no logins gives every run empty metadata and lets everyone in:

```python
def no_metadata() -> dict[str, str]:
    return {}


def every_run() -> Callable[[dict[str, str]], bool]:
    return lambda metadata: True
```

Neither dependency has a default, since no rule is safe for every host. The worker checks the metadata against its `metadata_type` before it stores a run. Since the metadata comes from your own code, a value of another type is a bug there, and pydantic's error is raised as a 500.

The routes that take any graph (`POST /runs`, `/estimate`, `/compile` and `/nodes`) run whatever nodes the graph names. Guard them the usual FastAPI way: `app.include_router(router, dependencies=[Depends(is_author)])`. On those routes, the metadata picks the nodes the request may use, through `nodes_for`.

## The routes

Every route under `/runs` but the events route answers with the run as it is after the call: its `id`, `metadata`, `status`, `cause`, `waiting`, `outputs`, `failed_calls`, `progress`, `refused` and `admitted`, which is `false` only for a run held [until you admit it](#starting-runs-when-you-choose). Its `metadata` is the JSON the run keeps, whatever type you gave the worker. If a node of yours has `Policy(on_failure="skip")`, show `failed_calls` beside the `outputs`: the run is `complete` though those calls failed.

| Route | What it does |
|---|---|
| `GET /nodes` | The nodes this request may use, as an editor's palette shows them. |
| `POST /compile` | Compiles a graph record and describes it, with every problem. Nothing runs. |
| `POST /runs` | Starts a run of `{"graph", "inputs"}`. With `"previous": run_id`, the run reuses that run's work. |
| `POST /estimate` | Says how many calls that run would make, calling only the nodes that cost nothing. A call that reuses the work of a `previous` run is counted as `finished`, and its question still waiting as `waiting`. Nothing is stored. |
| `GET /runs/{id}` | The run, as of when it last stopped, or as of its last checkpoint while it runs. Its outputs show once it is `complete`. |
| `GET /runs/{id}/events` | The run's events, as server-sent events, from whichever worker runs it. |
| `POST /runs/{id}/answers` | Answers what waits, as `{"answers": {waiting_id: value}}`, and goes on with the run. |
| `POST /runs/{id}/declines` | Declines one question, as `{"waiting_id": ..., "reason": ...}`. The run ends `declined` with `answer_declined`, for good: a later answer or decline is refused. |
| `POST /runs/{id}/resume` | Goes on with a run that ended early, or starts one that was stored and not started yet. A run already running is left as it is, and so is one [held until you admit it](#starting-runs-when-you-choose). So is one that waits, or that is `complete`, `cancelled` or `declined`. `{"max_items": n}` gives a run that ended early a new item limit, and `{"max_items": null}` removes the limit; any other run refuses both. Left out, the run keeps the limit it has. |
| `POST /runs/{id}/again` | A new run of the same graph with some inputs changed, as `{"inputs": {...}}`. What didn't change isn't called again, but for the nodes `"forget": ["fetch"]` names, one inside a subgraph as `"round/notes"`. |
| `POST /runs/{id}/cancel` | Asks the run to stop before its next node call. It ends `cancelled`, for good: nothing waits in it, and a later answer or decline is refused, as for a declined run. A run no worker holds, with nothing queued, ends `cancelled` here and now: a waiting run, one that failed, stopped or timed out, a held one, and a running one no worker has taken yet. No worker resumes it for the cancel. A run that answers `running` here ends `cancelled`, however its last calls go. A pending cancel wins: answers queued beside it, before or after it, are kept on the run if the run can be loaded, and it ends `cancelled` all the same. Of a cancel and a decline, the one sent first wins, also only if the run can be loaded: if it can't, it ends `cancelled`, with every queued reply in `refused`. Sent to another worker, a cancel is heard at the holding worker's next checkpoint or lease renewal, so calls may still be made until then. A run that completes before then still ends `cancelled`. Every call's outcome is kept, so `again` starts a new run that reuses them. `{"reason": ...}` says why: the run's `run_cancelled` keeps it in `ctx.reason`, in its cause and its `run_end`. The body may be left out; one with another key, or a `reason` that isn't text, is a 422. While a cancel is pending, a second one keeps the first one's reason. |

Each body with keys is read strictly: a key it doesn't have, or a value of another type, is a 422, and nothing is written. So the inputs or the answers sent bare, with no `inputs` or `answers` around them, are refused too.

The events route forwards each stored event's JSON as it is, the values your nodes `emit` included. Your nodes choose what they emit, so you own how large those values are and who may see them: if two readers of one run may see different things, follow `worker.events` in a [route of your own](#your-own-routes) and filter there.

Answers and declines sent while a worker is running a run are queued and given to the run when it stops, in the order they came, and so are those sent to a run a worker handed back with replies still queued. A running run no worker holds with nothing queued, such as one just stored, takes them at once. The route still answers 202, with the run `running`. Only an answer, or a reason, that can't be written as JSON is refused at once, with the same 422 a run that isn't running gives it. One the run turns down then shows up in the run's `refused`, by its waiting id. `python -m conductor.about answers-and-declines` has the rest of the queue's rules, such as which of two replies to one question is taken, and what a run whose resume call raised does with what it had queued.

A decline sent while a worker resumes the run is taken when the resume call stops. When its question waits, it also stops that call before its next node call, as a cancel does, so no more nodes are called for a run that will end `declined`. The worker that holds the run hears it at once, and one sent to another worker at the holder's next checkpoint or lease renewal. You don't need to send `POST /runs/{id}/cancel` beside it.

## When a call is refused

Every refusal has the shape of FastAPI's own 422: `{"detail": [{"type", "loc", "msg", ...}, ...]}`. None quotes what the request sent: a body or a header FastAPI refuses is answered without pydantic's `input`, the value it refused. Each route's OpenAPI entry declares the refusals it can answer with. A missing run, or one the filter hides, is a 404, `no_such_run`. When that run is the `previous` of `POST /runs` or `POST /estimate`, its `loc` is `["previous"]`, so a client can tell it from a route that isn't there. Giving a new item limit to a run that didn't end early is a 409. Everything else is a 422: a graph that doesn't compile, inputs it refuses, a wrong answer. Those problems are conductor's own, listed on the [problems page](problems.md). So is a `previous` run that can't be loaded on this request's nodes. Its problems are the ones `Run.from_json` gives for its saved run, as they are, such as `saved_run_unreadable` for a saved run someone edited.

The worker's own codes are in `SERVING_PROBLEMS`:

<!-- problems: conductor_providers.SERVING_PROBLEMS -->

To show people [your own words](OVERVIEW.md#in-your-own-words), give them to one catalogue of all the codes a run can have. A run's view and its events keep conductor's `msg`, so word a problem where you show it:

```python
import conductor_nodes
from conductor import PROBLEMS, ProblemCatalogue
from conductor_providers import SERVING_PROBLEMS, RunView

danish = ProblemCatalogue.joined(PROBLEMS, conductor_nodes.PROBLEMS, SERVING_PROBLEMS).with_sentences(
    {"run_cancelled": "Kørslen blev stoppet.", "no_such_run": "Kørslen findes ikke."}
)


def why_it_stopped(view: RunView) -> str | None:
    return None if view.cause is None else danish.words(view.cause)
```

## What a node gets

A node that takes the run's context as its first parameter gets what your `context` function returns. The worker calls it as `context(run_id, metadata, stop)`, with the run's id, its metadata and a stop event, each time it resumes the run, on whichever worker that is. A function that can't take those three is refused with a `TypeError` when the worker is made. It calls `context` and `nodes_for` on a thread, so either may read your database. That is a change from 2.0, where they ran on the event loop: one that needs the running loop, such as `asyncio.get_running_loop()` or an object bound to the loop, now fails, so capture your loop at startup and use it from there. Several calls can run at once, so a cache `nodes_for` keeps must be safe to use from several threads.

Each run's nodes are called on threads of their own. So give a node a way to connect, never an open connection, and let the node open its own:

```python
import sqlite3
from contextlib import closing

from conductor import Context


@registry.node("count_runs", title="Count runs", description="Counts how many runs have a given status.")
def count_runs(ctx: Context[HostContext], status: str) -> int:
    with closing(sqlite3.connect("runs.db")) as connection:
        count: int = connection.execute("SELECT COUNT(*) FROM runs WHERE status = ?", (status,)).fetchone()[0]
        return count
```

A cancel stops a run before its next node call, so a call that is already going on runs to its end. For a slow call that costs money, such as a language model streaming its reply, read the stop event. The worker sets it when the run is cancelled, when a decline of a question that waits is queued, or when another worker takes the run over.

```python
from collections.abc import Iterator

from conductor import NodeError


def reply_chunks(prompt: str) -> Iterator[str]:
    yield from prompt.split()  # yours: a model's reply as it streams


@registry.node("reply", title="Reply", description="Writes a reply chunk by chunk, and stops when the run is cancelled.")
def reply(ctx: Context[HostContext], prompt: str) -> str:
    chunks = []
    for chunk in reply_chunks(prompt):
        if ctx.stop.is_set():
            raise NodeError("The reply was stopped because the run was cancelled.", code="reply_stopped")
        chunks.append(chunk)
    return " ".join(chunks)
```

Raise when you stop, and never return what you have so far. A value a node returns is kept, so a resume wouldn't call the node again.

### The run's id

Tracing, a usage record per run and a failure log each need the run's id. Your `context` is given it, as `RunView.id` has it, and the smallest app above puts it in the context, so a node reads `ctx.run_id`. An estimate is no stored run: its `context` is given a new id, which no stored run has. While a worker resumes a run, `current_run_id()` gives the id too: in your `context`, in `nodes_for` called for that run, and in every node call, on whatever thread conductor makes it. Everywhere else, such as in `/estimate`, it is `None`.

To see it in your logs, add `run_id_filter` to your log handler. Every record the handler gets then carries `record.run_id`: the worker's, conductor's and your nodes' own, `None` outside a resume call.

```python
import logging

from conductor_providers import run_id_filter

handler = logging.StreamHandler()
handler.addFilter(run_id_filter)
handler.setFormatter(logging.Formatter("%(levelname)s %(name)s run=%(run_id)s %(message)s"))
logging.getLogger("my_app").addHandler(handler)  # yours: the root logger, to tag every record
```

## Many workers

Run as many workers on one store as you like. Each of them serves every run.

**A run takes the time it takes.** A worker sets no time limit of its own. Give it `timeout=`, in seconds, to end a run `timed_out` when one resume call of it takes longer. No new node call starts after that, and the calls going on are waited for. `POST /resume` goes on with such a run. A node that may hang needs an `attempt_timeout` in its `Policy`.

**One worker per web replica.** By default a worker takes every run that is due, so the first to sweep takes them all. Give each worker `max_runs`, the most runs it resumes at once, such as `Worker(..., max_runs=8)`, and the replicas share the load.

While a worker resumes `max_runs` runs, neither its sweep nor any of its methods takes another. A run it leaves stays due: another worker's sweep takes it, or this worker's own, which sweeps at once each time one of its runs stops. A sweep takes the run whose lease ran out longest ago first, so no run waits for ever. So `create` or `resume` on a full worker is no error. It returns the run running and held by no worker, and a run that had ended early is written that way. `resume_here`, the testing helper, isn't capped.

**A kill.** A running run is saved every few seconds (`checkpoint_every`) as its calls finish, so a call that finished is saved within that time, also while the next one runs. Its worker holds a lease on it and keeps renewing it. When a worker dies, its lease runs out (`lease`, 30 seconds), and another worker goes on from the last checkpoint, and logs one line with the run's id at `INFO` on the `conductor_providers` logger. Only the calls made since that checkpoint are made again, and the calls that were going on. If your calls cost money, pass `checkpoint_every=0`: a save follows every outcome recorded. Each save writes the whole run. While one is being written no other is made; once it lands, the next comes with the run as it is then. So a crash makes again the calls going on and those since the last save that landed. `0` suits a few calls that cost money; on a long series of cheap calls, a save every few seconds costs less.

**What a follower sees.** A run's stored events are a sequence of streams, each opened by `run_start`, one per resume call. So after a takeover a node whose call was going on gets a second `node_start`, and the values that call emitted may come again. A reader that shows the calls going on starts afresh at each `run_start`. A write of yours can add a `run_end` with no `run_start` before it: a decline of a run that isn't running, or a cancel of a run no worker holds, with nothing queued.

**When things happened.** Each stored event has `at`, the time it happened, such as `"2026-12-26T09:30:00.250000Z"`, by the clock of the process that made it. A `node_complete` has `seconds`, how long the node's calls took, added up without the waits between retries. It counts only the calls of its own resume call, so after a takeover, or after a person answered, the time spent before is missing. An event that 3.0 stored has neither key, and `TypeAdapter(Event)` reads both as `None`. Order events by their number, since the clocks of two workers may differ.

**A deploy.** When a worker shuts down, it stops starting nodes, waits for the calls already going on, saves the run and hands it back. Another worker picks it up within seconds, and no call is made twice.

**The upgrade from 3.0.** Workers of 3.0 and 4.0 can share a table, so deploy one replica at a time: [Upgrading from 3.0 to 4.0](upgrading-to-4.0.md#30-and-40-side-by-side) says what to mind.

**The upgrade from 2.x.** No 2.x process may share a table with a later one, so stop them all first: [Upgrading from 2.x to 3.0](upgrading-to-3.0.md) has the steps.

**A graph change.** A saved run reads back only into the graph record it was made on, so the store keeps that record in each run's row, under `graph`, and every worker reads the run back into it. Edit a graph while its runs wait, as in replacing an entry of `saved_graphs` in [your own routes](#your-own-routes), and the runs already stored go on with the record they started with, while each run `create` starts takes the edited one. `worker.again` keeps the record of the run it is made from. The nodes are not kept: `nodes_for` gives a waiting run the nodes of the day, so a node removed, a type changed so that a saved value or an edge no longer fits it, or a subgraph edited under the same version, stops a run made before the change from loading. Deploy such a change once the runs that use it are done, or as a new version of the node declared with `replaces=` the old one, since a record that names the old version runs that version.

To move a waiting run onto the edited record instead, create a run of the edited record with `previous=` the old run's id, then cancel the old run. `worker.load` gives the old run, whose `inputs` are the ones the caller gave. They leave out each input whose value is the graph's default, so there the new run gets the edited graph's default. If the edit made such an input required, `create` refuses the move as `missing_input` and the old run goes on waiting: give the input yourself, as `{**old.inputs, "mark": old.graph.inputs["mark"].default}` for the value it had.

```python
from conductor import GraphRecord


async def move_run(
    old_id: str,
    edited: GraphRecord,
    metadata: dict[str, str],
    allows: Callable[[dict[str, str]], bool],
) -> str:
    old = await worker.load(old_id, allows=allows)
    moved = await worker.create(edited, old.inputs, metadata, previous=old_id, allows=allows)
    await worker.cancel(old_id, allows=allows, reason="Moved to the edited graph")
    return moved.id  # yours: point the old run's links here
```

The new run makes no call that the edit left under the same node id with the same arguments, and those calls keep their answers. A question still waiting goes on waiting, at its item's new place if the edit moved it; an answer sent to its old id is then refused as `not_waiting`, with the new id in `ctx.moved_to`. A call whose arguments the edit changed, or whose node's code changed, asks again under a new id. It is a new run all the same: it has its own id, and it starts at the worker's `max_items`.

**A store outage.** If your store raises, the worker never fails the run for it. It stops the run and lets the lease run out. Once the store is back, a worker goes on from the last checkpoint.

**Two answers at once.** Of two workers that answer one run at the same moment, one goes on with the run. The other reads the run again. If a worker is running the run, the second answer is queued, and the run turns it down as `not_waiting` in its `refused` when it stops. If no worker holds the run yet, or it has already finished, the second answer is a 422 with the same code, at once. Either way, the question was answered once.

The worker's docstrings have the finer points, such as a cancel during a take-over, a run that can't be saved, or an answer that lands while a run's end is being written.

## Your own routes

The router is a thin layer over the `Worker`, and you can call the worker from routes of your own. Here is a route that offers a saved graph by name, so an end user fills in its inputs and never sends a graph:

```python
from conductor import GraphRecord
from conductor_providers import RunView
from conductor_providers.fastapi import RefusalRoute
from fastapi import APIRouter, Body, HTTPException

saved_graphs: dict[str, GraphRecord] = {}  # yours: the graphs you offer
own_routes = APIRouter(prefix="/saved", route_class=RefusalRoute)


@own_routes.post("/{name}/runs", status_code=202)
async def start_saved_graph(
    name: str,
    inputs: Annotated[dict[str, object], Body()],
    metadata: Annotated[dict[str, str], Depends(run_metadata)],
    allows: Annotated[Callable[[dict[str, str]], bool], Depends(own_runs)],
) -> RunView:
    if name not in saved_graphs:
        raise HTTPException(404, "There is no saved graph by that name.")
    return await worker.create(saved_graphs[name], inputs, metadata, allows=allows)


app.include_router(own_routes)
```

Every method that changes a run also goes on with it: `create` and `again` store a run and start it, and `answer`, `decline`, `cancel` and `admit` write the change and then resume the run, if it is to go on and no other worker has it. Each returns the run as it is then. Another worker's sweep may take the run between the write and the resume, and may even have finished it, so `create` can return a run that is `complete` already. If your store fails between the two, the call still returns the run, and a sweep takes it.

To write a run in a database transaction of your own, use [`worker.writes`](#one-table-the-hosts-writes-in-its-own-transaction), which only works the write out: apply it, commit, and then go on with the run. A process that never serves, such as a script that only queues runs, stores them the same way: `await store.create(worker.writes.create(...))`. The next sweep of any serving worker starts a run stored so, within a third of the `lease` (10 seconds by default).

The worker refuses a call with conductor's `InvalidCallError`. `RefusalRoute`, the route class of the router's own routes, answers it on your routes the same way, as [When a call is refused](#when-a-call-is-refused) says, so the route above has no `try`. An `HTTPException` of your own, such as the 404 for a name with no saved graph, passes through as you wrote it: its `detail` is your text, not a list of problems. An `InvalidCallError` is also pydantic's `ValidationError`, so a route that catches pydantic's errors itself catches `InvalidCallError` first. The run this route starts is read, answered and followed through the router's routes.

Every worker method that acts on a run takes the run's id, and returns the run as it is after the call. Each of them takes your run filter as `allows=`, as the router passes it, and turns away a run the request may not see. So do `create` and `estimate`, which test it on a `previous` run, if you give one. With no logins, pass `allows=lambda metadata: True`. Following a run's events takes two steps: awaiting `worker.events(...)` checks the run, so a run that isn't there is refused before you start, and then you iterate what it gives:

```python
async def print_events(run_id: str) -> None:
    async for number, body in await worker.events(run_id, allows=lambda metadata: True):
        print(number, body)
```

A view has the graph's outputs, and only once the run is complete. To see what each node gave, also in a run that waits or failed, load the run itself. It is a `Run`, compiled on the nodes of its metadata, and as of the last checkpoint while a worker resumes it:

```python
async def steps(run_id: str) -> dict[str, dict[str, object]]:
    run = await worker.load(run_id, allows=lambda metadata: True)
    return run.results  # by node id, then by output name
```

It reads the whole run, which can be megabytes, so use `worker.read` for a run's status, what waits in it and its outputs. What you load is a copy: `run.resume()` on it calls nodes and stores nothing.

Enter `worker.serving()` in your app's lifespan, as the router does for you. A worker that never served refuses to start or resume a run, since nothing of its own would ever pick the run up. In a test, that means FastAPI's `TestClient` goes in a `with` block: `with TestClient(app) as client:` starts the app, and a `TestClient` without `with` never does.

A test that runs inside a transaction it never commits, such as a savepoint per test, can't serve: a sweep or a background task on another connection would never see its rows. Write the run with `worker.writes` and your store, then call `resume_here(worker, run_id)` from `conductor_providers.testing`. It takes the run as a sweep would, once its lease has run out, and resumes it in the test's own task, on the worker's store, until it stops running. It starts no background task, no sweep and no lease renewal, and leaves the row and its events as a serving worker leaves them. It raises what the store raises, rather than logging it.

```python
from conductor_providers.testing import resume_here


async def approve_in_a_test(store: SqliteRunStore, graph: GraphRecord, inputs: dict[str, object]) -> RunView:
    await store.create(worker.writes.create(graph, inputs, {"user": "anna"}, run_id="r1"))
    waiting = await resume_here(worker, "r1")  # the run asks; nothing is committed
    row = await store.get("r1")
    assert row is not None
    write = worker.writes.answer(row, {waiting.waiting[0].id: True})
    assert write is not None and await store.update("r1", write.rev, write.changes, write.event)
    return await resume_here(worker, "r1")  # complete
```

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

A serving worker calls your store from several tasks at once, so the store must take calls at once: through a pool of connections, or one connection behind a lock. `check_run_store` can't see your isolation level, but it sends updates at one `rev`, and events, at once, and reports any call that raises. So run it on a store as you serve with it. A store on one connection inside a savepoint that never commits suits [`resume_here`](#your-own-routes), but not `check_run_store`.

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
class TicketStore(OwnRunStore):
    def __init__(self, path: str) -> None:
        with closing(sqlite3.connect(path)) as connection:  # your table: your columns beside conductor's ten
            connection.execute(
                "CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, requested_by TEXT, priority INTEGER, graph TEXT,"
                " metadata TEXT, run TEXT, status TEXT, state TEXT, outcome TEXT, rev INTEGER, owner TEXT, lease_until REAL)"
            )
        super().__init__(path)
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

Under `SERIALIZABLE` isolation, as on Postgres, a row that changed after your transaction began makes the `UPDATE` fail with a serialization error rather than miss. Retry the whole transaction then, as you retry any. A `SELECT ... FOR UPDATE` on the row first keeps the worker from writing it until you commit, which you may do, but nothing needs it. Keep the worker's own store out of a `SERIALIZABLE` transaction: its compare-and-set already settles a race, and a serialization error there reads as an outage.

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
from conductor_providers import RunView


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
