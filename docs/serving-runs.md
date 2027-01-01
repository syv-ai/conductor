# Serving runs over HTTP

Some runs outlive a request. A node might ask a person to approve something, and the answer comes the next day. Or the server restarts halfway through a long run. For that, `syv-conductor-providers` gives you a FastAPI router that keeps runs in your database. You can start a run, follow its events, answer its questions, resume it and cancel it, with one server process or ten.

[Many workers](many-workers.md) says what a kill, a deploy and a graph change do to the runs, and [Runs in your own database](runs-in-your-database.md) how to write a store.

```bash
uv add "syv-conductor-providers[fastapi]"
```

`conductor_providers` has the worker and the store, and `conductor_providers.fastapi` the routes. Only the routes need FastAPI: leave out `[fastapi]` if you call the worker from another framework, or from none.

A worker keeps each run as a row in a store. `SqliteRunStore` is one that comes with the package, in a file that every process on the machine can share. For a database of your own, such as Postgres, or for columns of your own beside a run's, you [write a store](runs-in-your-database.md#writing-a-store): six small methods.

The test suite runs this page as written: two uvicorn workers on one SQLite file, one of them killed mid-run, one shut down mid-run, and two answers sent to one run at once.

**When to run your own instead.** The worker calls nodes in its own process, so it can't stop a `def` node that hangs, or cap the memory one takes. If you need that, run each run in a process of its own, which you can kill and limit. There, save `run.to_json()` before you start, so a kill before the first checkpoint loses no inputs. Then loop over `run.stream(checkpoint_every=5)`, save `event.run.to_json()` at each `run_checkpoint` and at the `run_end`, and after a kill go on in a new process with `Run.from_json(saved, graph)`. The reference has the loop, under `python -m conductor.about events`.

## The smallest app

You need three things: a store, which keeps the runs, a worker, which does the real work, and the router, which puts routes in front of it. Save this as `app.py`. It has one node, which asks a person to approve an invoice:

```python
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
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
    run_id: str


def current_user() -> str:
    return "anna"  # yours: your login


def run_metadata(user: Annotated[str, Depends(current_user)]) -> dict[str, str]:
    return {"user": user}  # kept on every run this user starts


def own_runs(user: Annotated[str, Depends(current_user)]) -> Callable[[dict[str, str]], bool]:
    return lambda metadata: metadata["user"] == user  # a user sees only their own runs


registry = NodeRegistry(context_type=HostContext)  # yours: your nodes


@registry.node("approve", asks=True)
def approve(invoice: str) -> bool:
    """Asks a person to approve an invoice."""
    raise Ask(f"Approve {invoice}?")


@asynccontextmanager
async def run_context(run_id: str, metadata: dict[str, str], stop: Event) -> AsyncGenerator[HostContext]:
    yield HostContext(metadata["user"], stop, run_id)


worker = Worker(
    SqliteRunStore("runs.db"),
    nodes_for=lambda metadata: registry,
    context=run_context,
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

**Reading and steering.** The router asks `run_filter` the same question on each route, so it can't tell someone who may read a run from someone who may also answer, resume or cancel it. The request can: every route that starts or changes a run is a `POST`, and so are `/compile` and `/estimate`. With this guard, a member with no `may_steer` only reads:

```python
from fastapi import HTTPException, Request


class Colleague(Member):
    may_steer: bool


def current_colleague() -> Colleague:
    return Colleague(user="bo", team="sales", may_steer=True)  # yours: your login


def only_reads_or_steers(request: Request, colleague: Annotated[Colleague, Depends(current_colleague)]) -> None:
    if request.method == "POST" and not colleague.may_steer:
        raise HTTPException(403, "You may read these runs, not change them.")
```

Give it to the router, in place of the line in `app.py`:

```python
app.include_router(
    run_router(worker, metadata=run_metadata, run_filter=own_runs), dependencies=[Depends(only_reads_or_steers)]
)
```

It guards that router alone, so give it to each router of yours that starts or changes runs too, as [Your own routes](#your-own-routes) does. If it depends on the run, such as its owner alone may cancel it, let `run_filter` take the `Request` too, and turn a `POST` away there: that answers 404.

A host with no logins gives every run empty metadata and lets everyone in:

```python
def no_metadata() -> dict[str, str]:
    return {}


def every_run() -> Callable[[dict[str, str]], bool]:
    return lambda metadata: True
```

Neither dependency has a default, since no rule is safe for every host. The worker checks the metadata against its `metadata_type` before it stores a run. Since the metadata comes from your own code, a value of another type is a bug there, and pydantic's error is raised as a 500.

The routes that take any graph (`POST /runs`, `/estimate`, `/compile` and `/nodes`) run whatever nodes the graph names. Guard them the usual FastAPI way, with a dependency of yours in the same `dependencies=`. On those routes, the metadata picks the nodes the request may use, through `nodes_for`.

## The routes

Every route under `/runs` but the events route answers with the run as it is after the call: its `id`, `metadata`, `status`, `cause`, `waiting`, `outputs`, `failed_calls`, `progress`, `refused` and `admitted`, which is `false` only for a run held [until you admit it](runs-in-your-database.md#starting-runs-when-you-choose). Its `metadata` is the JSON the run keeps, whatever type you gave the worker. If a node of yours has `Policy(on_failure="skip")`, show `failed_calls` beside the `outputs`: the run is `complete` though those calls failed.

| Route | What it does |
|---|---|
| `GET /nodes` | The nodes this request may use, as an editor's palette shows them. |
| `POST /compile` | Compiles a graph record and describes it, with every problem. Nothing runs. |
| `POST /runs` | Starts a run of `{"graph", "inputs"}`. With `"previous": run_id`, the run reuses that run's work. |
| `POST /estimate` | Says how many calls that run would make, calling only the nodes that cost nothing. A call that reuses the work of a `previous` run is counted as `finished`, and its question still waiting as `waiting`. Nothing is stored. |
| `GET /runs/{id}` | The run, as of when it last stopped, or as of its last checkpoint while it runs. Its outputs show once it is `complete`. |
| `GET /runs/{id}/events` | The run's events, as server-sent events, from whichever worker runs it. See [Following a run](#following-a-run). |
| `POST /runs/{id}/answers` | Answers what waits, as `{"answers": {waiting_id: value}}`, and goes on with the run. |
| `POST /runs/{id}/declines` | Declines one question, as `{"waiting_id": ..., "reason": ...}`. The run ends `declined` with `answer_declined`, for good: a later answer or decline is refused. |
| `POST /runs/{id}/resume` | Goes on with a run that ended early, or starts one that was stored and not started yet. A run already running is left as it is, and so is one [held until you admit it](runs-in-your-database.md#starting-runs-when-you-choose). So is one that waits, or that is `complete`, `cancelled` or `declined`. `{"max_items": n}` gives a run that ended early a new item limit, and `{"max_items": null}` removes the limit; any other run refuses both. Left out, the run keeps the limit it has. |
| `POST /runs/{id}/again` | A new run of the same graph with some inputs changed, as `{"inputs": {...}}`. What didn't change isn't called again, but for the nodes `"forget": ["fetch"]` names, one inside a subgraph as `"round/notes"`. |
| `POST /runs/{id}/cancel` | Ends the run `cancelled`, for good. `{"reason": ...}` says why. See [Cancelling a run](#cancelling-a-run). |

Each body is JSON, sent with `content-type: application/json`, and is read strictly: a key it doesn't have, a key written twice, or a value of another type is a 422, and nothing is written. So the inputs or the answers sent bare, with no `inputs` or `answers` around them, are refused too.

Text that isn't JSON, or that writes a key twice, is refused before your own dependencies are called. So a caller who isn't logged in gets the 422 for such a body, and your 401 for any other.

The app's OpenAPI page names every body and answer. A client you generate from it has a type for the graph (`GraphRecord`), for a run (`RunView`), for what a refusal says (`Problem`), and for the events (`Event`, a union told apart by `type`).

With `openapi-typescript`, pass `--default-non-nullable=false`. Without it, a graph you write must have every key with a default, such as a node's `version` and `off`. With it, the few keys of an answer that have a default, such as a problem's `loc`, are typed as optional too, though they are always sent.

### Following a run

In a browser, an `EventSource` follows a run. Each message is one event, and its `data` is the event's JSON:

```js
const source = new EventSource(`/runs/${id}/events`);
source.onmessage = (message) => show(JSON.parse(message.data));  // yours: draw the event
```

The stream ends when the run stops running. The browser then opens it again by itself after a few seconds, and goes on after the last event it got. What it gets depends on the run:

| The run is | The browser gets | And then |
|---|---|---|
| `running` | the events as they come | stays connected |
| `waiting` | nothing new | asks again. Once someone has answered, it gets the events that follow |
| `failed`, `stopped` or `timed_out` | nothing new | asks again, since a resume may go on with the run |
| `complete`, `cancelled` or `declined` | a 204 | stops for good, since no more events will come |

So a page that answers a question does nothing more: it keeps the `EventSource` it has, and the run's next events come within seconds. So they do on every other page that follows the run. To show them at once, or if you closed the stream at its `run_end`, open a new `EventSource`. It begins again at the run's first event, so clear what you drew.

A client that reads the stream another way opens it again with the header `Last-Event-ID`, the `id` of the last event it got, and stops at a 204.

The events route forwards each stored event's JSON as it is, the values your nodes `emit` included. Your nodes choose what they emit, so you own how large those values are and who may see them: if two readers of one run may see different things, follow `worker.events` in a [route of your own](#your-own-routes) and filter there.

Answers and declines sent while a worker is running a run are queued and given to the run when it stops, in the order they came, and so are those sent to a run a worker handed back with replies still queued. A running run no worker holds with nothing queued, such as one just stored, takes them at once. The route still answers 202, with the run `running`. Only an answer, or a reason, that can't be written as JSON is refused at once, with the same 422 a run that isn't running gives it. One the run turns down then shows up in the run's `refused`, by its waiting id. `python -m conductor.about answers-and-declines` has the rest of the queue's rules, such as which of two replies to one question is taken, and what a run whose resume call raised does with what it had queued.

A decline sent while a worker resumes the run is taken when the resume call stops. When its question waits, it also stops that call before its next node call, as a cancel does, so no more nodes are called for a run that will end `declined`. The worker that holds the run hears it at once, and one sent to another worker at the holder's next checkpoint or lease renewal. You don't need to send `POST /runs/{id}/cancel` beside it.

### Cancelling a run

A cancel asks a running run to stop before its next node call. The run ends `cancelled`, for good: nothing waits in it, and a later answer or decline is refused, as for a declined run. Every call's outcome is kept, so `again` starts a new run that reuses them.

- **A run no worker holds, with nothing queued,** ends `cancelled` here and now: a waiting run, one that failed, stopped or timed out, a held one, and a running one no worker has taken yet. No worker resumes it for the cancel.
- **A run that answers `running` here** ends `cancelled`, however its last calls go, and also if it completes first. Sent to another worker, a cancel is heard at the holding worker's next checkpoint or lease renewal, so calls may still be made until then.
- **A pending cancel wins over answers.** Those queued beside it, before or after it, are kept on the run if the run can be loaded, and it ends `cancelled` all the same. Of a cancel and a decline, the one sent first wins, also only if the run can be loaded: if it can't, it ends `cancelled`, with every queued reply in `refused`.
- **The reason** is kept in `ctx.reason` of the run's `run_cancelled`, in its cause and its `run_end`. The body may be left out; one with another key, or a `reason` that isn't text, is a 422. While a cancel is pending, a second one keeps the first one's reason.

## When a call is refused

Every refusal has the shape of FastAPI's own 422: `{"detail": [{"type", "loc", "msg", "ctx"}, ...]}`, where an error of FastAPI's with nothing in its `ctx` leaves it out. None quotes what the request sent: a body or a header FastAPI refuses is answered without pydantic's `input`, the value it refused. Each route's OpenAPI entry declares the refusals it can answer with, as a list of `Problem`. A missing run, or one the filter hides, is a 404, `unknown_run`. When that run is the `previous` of `POST /runs` or `POST /estimate`, its `loc` is `["body", "previous"]`, and for the run of the route itself `["path", "run_id"]`. Giving a new item limit to a run that didn't end early is a 409. Everything else is a 422: a graph that doesn't compile, inputs it refuses, a wrong answer. Those problems are conductor's own, listed on the [problems page](problems.md). A body of the wrong shape is refused by FastAPI with pydantic's types, a graph record in it too, such as `extra_forbidden` at `["body", "graph", "nodes", "shout", "foo"]`. One that isn't JSON is `json_invalid`, and one that writes a key twice, such as two nodes with one id, is `repeated_key`, both at `["body"]`. So is a `previous` run that can't be loaded on this request's nodes. Its problems are the ones `Run.from_json` gives for its saved run, at `["body", "previous", ...]`, such as `saved_run_unreadable` for a saved run someone edited.

A refusal's `loc` is the path in the JSON you sent, with `body` in front as FastAPI writes it: `["body", "graph", "nodes", "shout", "inputs", "mark"]`, `["body", "inputs", "text"]`, or `["body", "answers", "approve~cf7f06c9"]`. A run you name by its id may no longer load, such as after a deploy that took out a node its graph has. The place in that run then comes after the id: `["path", "run_id", "nodes", "shout"]`, or `["body", "previous", "nodes", "shout"]`. The problems `POST /compile` answers with are the graph's own, so their `loc` is the path in the record, with no `body`.

The worker's own problems are in `SERVING_PROBLEMS`:

<!-- problems: conductor_providers.SERVING_PROBLEMS -->

To show people [your own words](OVERVIEW.md#in-your-own-words), give them to one catalogue of all the problems a run can have. A run's view and its events keep conductor's `msg`, so word a problem where you show it:

```python
import conductor_nodes
from conductor import PROBLEMS, ProblemCatalogue
from conductor_providers import SERVING_PROBLEMS, RunView

danish = ProblemCatalogue.joined(PROBLEMS, conductor_nodes.PROBLEMS, SERVING_PROBLEMS).with_sentences(
    {"run_cancelled": "Kørslen blev stoppet.", "unknown_run": "Kørslen findes ikke."}
)


def why_it_stopped(view: RunView) -> str | None:
    return None if view.cause is None else danish.words(view.cause)
```

## What a node gets

A node that takes the run's context as its first parameter gets what your `context` yields. It is an async context manager, as FastAPI's `lifespan` is. The worker enters it as `context(run_id, metadata, stop)`, with the run's id, its metadata and a stop event, each time it resumes the run, on whichever worker that is. It leaves it once the nodes are done. A function that can't take those three is refused with a `TypeError` when the worker is made.

So you can open a session for a run, on your app's event loop, and close it after:

```python
import httpx

from conductor import Context, Policy

fetching = NodeRegistry(context_type=httpx.AsyncClient)


@fetching.node("fetch", policy=Policy(concurrency=4))
async def fetch(client: Context[httpx.AsyncClient], url: str) -> str:
    """Fetches a page."""
    return (await client.get(url)).text


@asynccontextmanager
async def client_for_a_run(
    run_id: str, metadata: dict[str, str], stop: Event
) -> AsyncGenerator[httpx.AsyncClient]:
    async with httpx.AsyncClient(headers={"X-User": metadata["user"]}) as client:
        yield client


fetching_worker = Worker(
    SqliteRunStore("fetched.db"), nodes_for=lambda metadata: fetching, context=client_for_a_run
)
```

What `context` raises, as it opens or as it closes, ends the run `failed` with `raised_outside_a_node`, and a resume tries again. The calls it made are kept. It runs on the event loop, so await what it reads, or read it with `asyncio.to_thread`. `nodes_for` is a plain function the worker calls on a thread, so it may read your database. Several calls can run at once, so a cache it keeps must be safe to use from several threads.

A `def` node is called on a thread. Few connections may be used from another thread than the one that made them, so give such a node a way to connect, and let it open its own:

```python
import sqlite3
from contextlib import closing


@registry.node("count_runs")
def count_runs(ctx: Context[HostContext], status: str) -> int:
    """Counts how many runs have a given status."""
    with closing(sqlite3.connect("runs.db")) as connection:
        count: int = connection.execute("SELECT COUNT(*) FROM runs WHERE status = ?", (status,)).fetchone()[0]
        return count
```

A cancel stops a run before its next node call, and cancels the calls of `async def` nodes that are going on ([how a node is stopped](writing-nodes.md#calling-an-async-client)). A call of a `def` node runs to its end. For a slow one that costs money, such as a language model streaming its reply, read the stop event. The worker sets it when the run is cancelled, when a decline of a question that waits is queued, or when another worker takes the run over.

```python
from collections.abc import Iterator

from conductor import NodeError


def reply_chunks(prompt: str) -> Iterator[str]:
    yield from prompt.split()  # yours: a model's reply as it streams


@registry.node("reply")
def reply(ctx: Context[HostContext], prompt: str) -> str:
    """Writes a reply chunk by chunk, and stops when the run is cancelled."""
    chunks = []
    for chunk in reply_chunks(prompt):
        if ctx.stop.is_set():
            raise NodeError("The reply was stopped because the run was cancelled.", type="reply_stopped")
        chunks.append(chunk)
    return " ".join(chunks)
```

Raise when you stop, and never return what you have so far. A value a node returns is kept, so a resume wouldn't call the node again.

### The run's id

Tracing, a usage record per run and a failure log each need the run's id. Your `context` is given it, as `RunView.id` has it, and the smallest app above puts it in the context, so a node reads `ctx.run_id`. An estimate is no stored run, and calls no `context`. While a worker resumes a run, `current_run_id()` gives the id too: in your `context`, in `nodes_for` called for that run, and in every node call, on whatever thread conductor makes it. Everywhere else, such as in `/estimate`, it is `None`.

To see it in your logs, add `run_id_filter` to your log handler. Every record the handler gets then carries `record.run_id`: the worker's, conductor's and your nodes' own, `None` outside a resume call.

```python
import logging

from conductor_providers import run_id_filter

handler = logging.StreamHandler()
handler.addFilter(run_id_filter)
handler.setFormatter(logging.Formatter("%(levelname)s %(name)s run=%(run_id)s %(message)s"))
logging.getLogger("my_app").addHandler(handler)  # yours: the root logger, to tag every record
```

## Your own routes

The router is a thin layer over the `Worker`, and you can call the worker from routes of your own. Here is a route that offers a saved graph by name, so an end user fills in its inputs and never sends a graph:

```python
from conductor import GraphRecord
from conductor_providers import RunView
from conductor_providers.fastapi import RefusalRoute
from fastapi import APIRouter, Body, HTTPException

saved_graphs: dict[str, GraphRecord] = {}  # yours: the graphs you offer
own_routes = APIRouter(prefix="/saved", route_class=RefusalRoute, dependencies=[Depends(only_reads_or_steers)])


@own_routes.post("/{graph}/runs", status_code=202)
async def start_saved_graph(
    graph: str,
    inputs: Annotated[dict[str, object], Body(embed=True)],
    metadata: Annotated[dict[str, str], Depends(run_metadata)],
    allows: Annotated[Callable[[dict[str, str]], bool], Depends(own_runs)],
) -> RunView:
    if graph not in saved_graphs:
        raise HTTPException(404, "There is no saved graph by that name.")
    return await worker.create(saved_graphs[graph], inputs, metadata, allows=allows)


app.include_router(own_routes)
```

Its body is `{"inputs": {...}}`, as `embed=True` says. **A refusal names the argument, and says `path`, `query` or `body` by where the request has that name, in that order, so give each parameter the name of the argument you hand it to, and no parameter of a mount prefix the name of a key of the body.** Here a wrong value is at `["body", "inputs", "text"]`, and a saved graph that no longer compiles at `["path", "graph", "nodes", "shout"]`: the argument, then the place in what it names. With `Body()` alone, the body would be the inputs themselves, and no `inputs` would be in it. A route that reads a run by `{id}` and calls `worker.read(id, ...)` would answer `["body", "run_id"]`, so call it `{run_id}`.

Every method that changes a run also goes on with it: `create` and `again` store a run and start it, and `answer`, `decline`, `cancel` and `admit` write the change and then resume the run, if it is to go on and no other worker has it. Each returns the run as it is then. Another worker's sweep may take the run between the write and the resume, and may even have finished it, so `create` can return a run that is `complete` already. If your store fails between the two, the call still returns the run, and a sweep takes it.

To write a run in a database transaction of your own, use [`worker.writes`](runs-in-your-database.md#one-table-the-hosts-writes-in-its-own-transaction), which only works the write out: apply it, commit, and then go on with the run. A process that never serves, such as a script that only queues runs, stores them the same way: `await store.create(worker.writes.create(...))`. The next sweep of any serving worker starts a run stored so, within a third of the `lease` (10 seconds by default).

The worker refuses a call with conductor's `InvalidCallError`. `RefusalRoute`, the route class of the router's own routes, answers it on your routes the same way, as [When a call is refused](#when-a-call-is-refused) says, so the route above has no `try`. It reads a JSON body as the router does too, and declares the 422 on your OpenAPI page. So a route of yours may take a graph as a parameter, `record: GraphRecord`, and a key written twice in it is refused. A route that calls `await request.json()` itself gets the same: a body it can't read is the 422, not an error to catch. An `HTTPException` of your own, such as the 404 for a name with no saved graph, passes through as you wrote it: its `detail` is your text, not a list of problems. An `InvalidCallError` is also pydantic's `ValidationError`, so a route that catches pydantic's errors itself catches `InvalidCallError` first. A route that runs a graph itself and reads `run.outputs` gets conductor's `RunError` when a node fails. That is no refusal, so it is a 500, and the client sees nothing of the node's exception. The run this route starts is read, answered and followed through the router's routes.

Every worker method that acts on a run takes the run's id, and returns the run as it is after the call. Each of them takes your run filter as `allows=`, as the router passes it, and turns away a run the request may not see. So do `create` and `estimate`, which test it on a `previous` run, if you give one. With no logins, pass `allows=lambda metadata: True`. Following a run's events takes two steps: awaiting `worker.events(...)` checks the run, so a run that isn't there is refused before you start, and then you iterate what it gives. It gives `None` when you have the last event of a run that ended for good, which the router answers with a 204:

```python
async def print_events(run_id: str, after: int = -1) -> None:
    events = await worker.events(run_id, after, allows=lambda metadata: True)
    if events is None:
        return  # no more events will come
    async for number, body in events:
        print(number, body)
```

A view has the graph's outputs, and only once the run is complete. To see what each node gave, one [inside a subgraph](subgraphs.md#finding-what-happened-inside) too, also in a run that waits or failed, load the run itself. It is a `Run`, compiled on the nodes of its metadata, and as of the last checkpoint while a worker resumes it:

```python
async def steps(run_id: str) -> dict[str, dict[str, object]]:
    run = await worker.load(run_id, allows=lambda metadata: True)
    return run.results  # by node id, or a path such as "round/notes", then by output name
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
