# Serving runs over HTTP

With `syv-conductor-providers` you can serve your graphs from a FastAPI app, and keep every [run](glossary.md#run) in a database.

That's useful when a run takes longer than a request. Maybe a [node](glossary.md#node) asks a person to approve an invoice, and the answer comes the next day. Or your server restarts in the middle of a long run.

You get routes to start a run, follow its events, answer its questions, go on with it and cancel it. They work the same with one server process or ten.

```bash
uv add "syv-conductor-providers[fastapi]" uvicorn
```

!!! tip
    Only the routes need FastAPI. They are in `conductor_providers.fastapi`, and the rest is in `conductor_providers`. If you use another framework, or none, leave out `[fastapi]` and call the worker yourself.

## The smallest app

Save this as `app.py`. It has one node, and that node asks a person to approve an invoice:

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

There are three parts in it:

- **The [store](glossary.md#store)** keeps the runs. `SqliteRunStore("runs.db")` keeps them in a SQLite file.
- **The [worker](glossary.md#worker)** runs them. It gets its nodes from `nodes_for`.
- **The router** puts HTTP routes in front of the worker.

!!! warning
    One of the routes is `POST /runs`, and it runs any graph that is sent to it, made of the nodes you offer. That's what you want when your users make graphs in an editor. But then [guard it](#who-may-run-any-graph).

    Do you choose the graphs yourself? Then leave the router out, and write your own routes, as in [Approve invoices over HTTP](example-invoices.md).

The lines marked `yours` are where your own login and your own nodes go. We'll come back to `run_metadata`, `own_runs` and `run_context` further down.

### Start it

```bash
uv run uvicorn app:app
```

Open `http://localhost:8000/docs`, and you'll see all the routes in FastAPI's interactive docs.

### Start a run

A client starts a run by sending a [graph record](glossary.md#graph-record), which is a graph as JSON. Normally an editor makes it. Here, `make_graph` makes one of the single node. Run this in a Python shell, after `from app import approve`:

```python
from conductor import make_graph

print(make_graph(approve).model_dump_json())  # {"inputs":{"invoice":{}},"nodes":{"approve":{"node":"approve","inputs":{"invoice":{"graph_input":"invoice"}}}},"outputs":{"result":{"node":"approve","output":"result"}}}
```

Now send it, with a value for `invoice`:

```bash
curl -X POST localhost:8000/runs -H 'content-type: application/json' -d '{"graph": {"inputs":{"invoice":{}},"nodes":{"approve":{"node":"approve","inputs":{"invoice":{"graph_input":"invoice"}}}},"outputs":{"result":{"node":"approve","output":"result"}}}, "inputs": {"invoice": "A-17"}}'
# {"waiting": [], "outputs": null, ..., "id": "9b2c6f1e4d3a4f0e8c7b6a5d4e3f2a1b", ..., "status": "running", ...}
```

You get the answer at once, and the run goes on in the background. Keep its `id`, and read the run:

```bash
RUN=9b2c6f1e4d3a4f0e8c7b6a5d4e3f2a1b  # the id you got
curl localhost:8000/runs/$RUN
# {"waiting": [{"loc": ["approve"], "node": "approve", "version": 1, "prompt": "Approve A-17?", ..., "id": "approve~cf7f06c9"}], ..., "status": "waiting", ...}
```

It's waiting for a person. You can stop the server now and start it again tomorrow, and the run is still there.

### Answer it

Send the answer under the question's `id`:

```bash
curl -X POST localhost:8000/runs/$RUN/answers -H 'content-type: application/json' -d '{"answers": {"approve~cf7f06c9": true}}'
# {"waiting": [], ..., "status": "running", ...}
curl localhost:8000/runs/$RUN
# {"waiting": [], "outputs": {"result": true}, ..., "status": "complete", ...}
```

And the run is done. 🎉

### Answer it much later

The id of a question has two parts. `approve` is the [call](glossary.md#call) that asks. What comes after the `~` stands for the question it asked.

If you deploy a change to the node's code, the question gets a new id, even when it reads the same. Once the run goes on, it lists the new one. An answer under the old id is then refused as `answer_stale`, with the new id in `ctx.current`.

So if the answer may come days later, such as from a link in an email, do one of these:

- Keep the id without its `~` part, `approve`. It answers whatever question waits on that call.
- Read the run again when the person comes back, and use the id it lists. Every id a waiting run lists can be answered, also after a deploy.

## The SQLite store

`SqliteRunStore` makes the file and its tables if they aren't there. Every process on the machine can share the file.

!!! warning
    Keep the file on a local disk. SQLite can't share one over a network.

The runs are in a table called `runs`, with a column for each field of a `StoredRun`. The events are in `events`, with `run_id`, `seq` and `body`.

You can read both with SQL of your own. This lists one user's runs:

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

You can also delete a run that isn't `running`. Delete its events in the same transaction. If you leave them, a new run under the same id begins with the old run's events:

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

!!! tip
    Do you want your runs in Postgres, or beside columns of your own? Then you [write a store](runs-in-your-database.md#writing-a-store): a class with six small methods.

## Who sees which run

Every run keeps some **metadata**: whatever you want to know about it later, such as who started it.

In the app above, two dependencies take care of that:

- `metadata=run_metadata` gives the metadata of a new run. Here it's `{"user": "anna"}`. It's written once, when the run starts.
- `run_filter=own_runs` decides which runs a request may open. It returns a function that takes a run's metadata and says yes or no.

The router asks your filter on every route under `/runs/{id}`. A run it says no to is a 404, the same as an id that doesn't exist. So nobody finds out about runs they may not see.

Neither of them has a default, since no rule is safe for every app.

### Everyone in a team

The metadata can be a pydantic model instead of a dict. Here everyone in a team sees the runs that were started in it:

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

To use it:

- Make the worker with `metadata_type=Member`, so it reads the metadata back as a `Member`.
- Give the router `metadata=current_member, run_filter=team_runs`.

Your `nodes_for` and `context` then get a `Member` too. That's how you give each team its own nodes.

!!! note
    The worker checks the metadata against `metadata_type` before it stores a run. The metadata comes from your own code, so a value of another type is a bug there, and the request ends as a 500 with pydantic's error in your log.

### Some may only read

The router asks `run_filter` the same question on every route. So the filter can't tell a person who may read a run from one who may also answer it or cancel it.

But the request can. Every route that starts or changes a run is a `POST`, and so are `/compile` and `/estimate`. So with this dependency, a colleague without `may_steer` can only read:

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

Give it to the router, in place of the last line in `app.py`:

```python
app.include_router(
    run_router(worker, metadata=run_metadata, run_filter=own_runs), dependencies=[Depends(only_reads_or_steers)]
)
```

It guards that router alone. If you have [routes of your own](#your-own-routes) that start or change runs, give it to them too.

If the rule depends on the run, such as "only the owner may cancel it", let `run_filter` take the `Request` as well, and say no to a `POST` there. That's a 404.

### Who may run any graph

`POST /runs`, `/estimate`, `/compile` and `GET /nodes` aren't about a run that is there already, so your filter doesn't guard them. Whoever can reach `POST /runs` can run any graph made of the nodes you give them.

Guard them the usual FastAPI way, with a dependency in the same `dependencies=`. And choose which nodes a request may use with `nodes_for`, which gets the request's metadata.

### No logins

If your app has no logins, give every run empty metadata, and let everyone in:

```python
def no_metadata() -> dict[str, str]:
    return {}


def every_run() -> Callable[[dict[str, str]], bool]:
    return lambda metadata: True
```

## The routes

| Route | What it does |
|---|---|
| `GET /nodes` | The nodes this request may use, as an editor's palette shows them. |
| `POST /compile` | Checks a graph record and describes it, with every [problem](glossary.md#problem). Nothing runs. |
| `POST /estimate` | Says how many calls a run would make. See [Estimating a run](#estimating-a-run). |
| `POST /runs` | Starts a run of `{"graph", "inputs"}`. With `"previous": run_id`, it [reuses](glossary.md#reuse) that run's work. |
| `GET /runs/{id}` | The run as it is now. |
| `GET /runs/{id}/events` | The run's events, as they happen. See [Following a run](#following-a-run). |
| `POST /runs/{id}/answers` | Answers questions, as `{"answers": {waiting_id: value}}`, and goes on with the run. |
| `POST /runs/{id}/declines` | Declines one question, as `{"waiting_id": ..., "reason": ...}`. The run ends `declined`, for good, with the cause `answer_declined`. |
| `POST /runs/{id}/resume` | Goes on with a run that ended early. See [Going on with a run](#going-on-with-a-run). |
| `POST /runs/{id}/again` | Starts a new run of the same graph with some inputs changed. See [Running it again](#running-it-again). |
| `POST /runs/{id}/cancel` | Ends the run `cancelled`, for good. See [Cancelling a run](#cancelling-a-run). |

### What you get back

Every route under `/runs`, but the one for events, gives you the run as it is after the call. A `POST` gives it with a 202, since the run may go on after you have your answer:

- `id`, and `metadata` as the JSON the run keeps, whatever type you gave the worker.
- `status`, and `cause`, the problem that ended the run, if one did.
- `waiting`: the questions that wait for a person. Each one also has all the inputs of the node that asks, so give that node only what the person may see.
- `outputs`, once the run is `complete`.
- `failed_calls`: the calls that failed without ending the run.
- `progress`: how far it is.
- `refused`: answers that were sent while the run was running, and that it turned down.
- `admitted`, which is `false` only for a run that waits [until you let it start](runs-in-your-database.md#starting-runs-when-you-choose).

A running run is saved every few seconds, and you see it as of its last save.

!!! warning
    If one of your nodes has `Policy(on_failure="skip")`, show `failed_calls` beside the `outputs`. The run is `complete`, even though those calls failed.

### What you send

Each body is JSON, sent with `content-type: application/json`.

It's read strictly. An unknown key, a key written twice, or a value of the wrong type is a 422, and nothing is written. So if you send the answers bare, without `{"answers": ...}` around them, you are told.

!!! info
    Text that isn't JSON, or that writes a key twice, is refused before your own dependencies are called. So a caller who isn't logged in gets a 422 for such a body, and your 401 for any other.

### Estimating a run

`POST /estimate` takes the same body as `POST /runs`, and tells you how many calls that run would make. It calls only the nodes that cost nothing, and nothing is stored.

With a `previous` run, a call that reuses its work is counted as `finished`, and a question that still waits as `waiting`.

### Going on with a run

`POST /runs/{id}/resume` goes on with a run that `failed`, was `stopped` or has `timed_out`. Calls that are done aren't made again. It also starts a run that was stored and not started yet.

Any other run is left as it is, and you get it back: one that is running already, one that waits, one that is over for good, and one [held until you admit it](runs-in-your-database.md#starting-runs-when-you-choose).

A run that was `stopped` hit its limit on the number of items. You can change the limit in the body:

- `{"max_items": 500}` gives it a new limit.
- `{"max_items": null}` removes the limit.
- With no `max_items`, it keeps the one it has.

Only a run that ended early takes a new limit. Any other run refuses it with a 409.

### Running it again

`POST /runs/{id}/again` takes the inputs you want to change, as `{"inputs": {"invoice": "A-18"}}`, and starts a new run. What didn't change isn't called again.

If you want a node to be called again anyway, name it in `forget`, as `{"forget": ["fetch"]}`. A node inside a [subgraph](glossary.md#subgraph) is named by its path, `"round/notes"`.

### Following a run

In a browser, an `EventSource` follows a run. Each message is one [event](glossary.md#event), and its `data` is the event's JSON:

```js
const source = new EventSource(`/runs/${id}/events`);
source.onmessage = (message) => show(JSON.parse(message.data));  // yours: draw the event
```

It doesn't matter which worker runs the run.

The stream ends when the run stops running. The browser opens it again by itself after a few seconds, and goes on after the last event it got. What happens then depends on the run:

| The run is | The browser gets | And then |
|---|---|---|
| `running` | the events as they come | stays connected |
| `waiting` | nothing new | asks again. Once someone has answered, it gets the events that follow |
| `failed`, `stopped` or `timed_out` | nothing new | asks again, since a resume may go on with the run |
| `complete`, `cancelled` or `declined` | a 204 | stops for good, since no more events will come |

So when a person answers a question on your page, you don't have to do anything more. The page keeps its `EventSource`, and the next events come within seconds, there and on every other page that follows the run.

If you want them at once, call `source.close()` and open a new `EventSource`. Do that too if you closed the stream at its `run_end`. It begins at the run's first event, so clear what you drew.

!!! note
    A client that isn't a browser does the same by hand. It opens the stream again with the header `Last-Event-ID`, set to the `id` of the last event it got, and stops when it gets a 204.

!!! warning
    The events are sent as they were stored, with the values your nodes `emit`. You decide how large those values are and who may see them. If two people may see different things in one run, follow `worker.events` in [a route of your own](#your-own-routes), and filter there.

### Answering a run that is running

A run can ask one person while its other nodes are still working. So an answer may arrive while the run is running.

The answer is then queued, and you get the run back, still `running`. When the run stops, it gets everything in the queue, in the order it came.

If it turns an answer down, you find it in the run's `refused`, by its waiting id.

A decline is queued the same way. When its question waits, the decline also stops the run before its next node call, so no more nodes are called for a run that will end `declined`. You don't have to send a cancel too. If another worker has the run, it hears about the decline the next time it saves the run or renews its hold on it.

!!! info
    An answer that can't be written as JSON is a 422 at once, and so is such a reason. A running run that no worker has taken yet, such as one that was just stored, takes an answer at once if nothing is queued. `python -m conductor.about answers-and-declines` has the rest of the queue's rules, such as which of two replies to one question is taken.

### Cancelling a run

`POST /runs/{id}/cancel` ends a run for good. Nothing waits in it any more, and a later answer or decline is refused. You can say why, with `{"reason": "Wrong invoice"}`, or send no body. If the run is over for good already, nothing changes.

The calls it made are kept, so `again` can start a new run that reuses them.

- **If no worker is running it**, such as a run that waits or has failed, it ends `cancelled` here and now.
- **If a worker is running it**, you get it back as `running`. The worker stops it before its next node call, and then it ends `cancelled`, also if its last call fails, or if it gets done first.

The reason is in the `ctx.reason` of the run's `cause`, and in its `run_end` event.

??? note "The finer points"
    - If another worker has the run, it hears about the cancel the next time it saves the run or renews its hold on it. Calls may still be made until then.
    - A cancel wins over the answers in the queue, whether they came before or after it. They are kept on the run, and it ends `cancelled` all the same.
    - Of a cancel and a decline, the one sent first wins.
    - If the run can't be loaded, it ends `cancelled`, with everything queued in `refused`, also a decline that was sent first.
    - If you cancel twice, the first reason is kept.
    - A handed-back run with answers still in its queue is cancelled the way a running one is.

### A client made from the OpenAPI page

The app's OpenAPI page has every body and answer. So a client you generate from it has types for the graph (`GraphRecord`), a run (`RunView`), a refusal (`Problem`) and the events (`Event`, a union told apart by `type`).

!!! tip
    With `openapi-typescript`, pass `--default-non-nullable=false`. Without it, a graph you write must have every key that has a default, such as a node's `version` and `off`. With it, a few keys you read, such as a problem's `loc`, are typed as optional, though they are always sent.

## When a call is refused

A refusal looks like FastAPI's own 422:

```json
{"detail": [{"type": "...", "loc": ["..."], "msg": "...", "ctx": {}}]}
```

`type` is for your code, `msg` is for people, and `loc` says where the mistake is.

| Status | When |
|---|---|
| 404 | The run isn't there, or your filter says no to it: `unknown_run` |
| 409 | You gave a new item limit to a run that didn't end early: `new_item_limit_not_taken` |
| 422 | Everything else: a graph that doesn't compile, inputs it refuses, a wrong answer, a body of the wrong shape |

No refusal quotes the value you sent.

### Where the mistake is

`loc` is the path in the JSON you sent, with `body` in front, as FastAPI writes it:

- `["body", "graph", "nodes", "shout", "inputs", "mark"]`: the input `mark` of the node `shout`.
- `["body", "inputs", "text"]`: the value for the graph's input `text`.
- `["body", "answers", "approve~cf7f06c9"]`: an answer.
- `["path", "run_id"]`: the id in the address. For a `previous` run it's `["body", "previous"]`.

Sometimes a run you name by its id no longer loads, such as after a deploy that took out a node its graph has. The place in that run then comes after the id: `["path", "run_id", "nodes", "shout"]`, or `["body", "previous", "nodes", "shout"]`.

!!! note
    The problems in the answer of `POST /compile` aren't a refusal. They are about the graph itself, so their `loc` is the path in the graph record, with no `body`.

### What type it has

Most types are conductor's own, and the [problems page](problems.md) lists them.

A body of the wrong shape is refused by FastAPI, with pydantic's types. That goes for the graph in it too, such as `extra_forbidden` at `["body", "graph", "nodes", "shout", "foo"]`. FastAPI's own errors leave out `ctx` when there is nothing in it.

A body that isn't JSON is `json_invalid`. One that writes a key twice, such as two nodes with one id, is `repeated_key`. Both are at `["body"]`.

If a `previous` run can't be loaded with this request's nodes, you get the problems `Run.from_json` gives for it, such as `saved_run_unreadable` for a saved run someone has edited.

The worker has a few problems of its own, in `SERVING_PROBLEMS`:

<!-- problems: conductor_providers.SERVING_PROBLEMS -->

### Say it in your own words

To show people [your own words](OVERVIEW.md#in-your-own-words), join the catalogues of all the problems a run can have, and reword the ones you want.

A run and its events keep conductor's `msg`, so you word a problem where you show it:

```python
import conductor_nodes
from conductor import PROBLEMS, ProblemCatalogue
from conductor_providers import SERVING_PROBLEMS, RunView

danish = ProblemCatalogue.joined(PROBLEMS, conductor_nodes.PROBLEMS, SERVING_PROBLEMS).reword(
    {"run_cancelled": "Kørslen blev stoppet.", "unknown_run": "Kørslen findes ikke."}
)


def why_it_stopped(view: RunView) -> str | None:
    return None if view.cause is None else danish.words(view.cause)
```

## What a node gets

A node can ask for the run's [context](glossary.md#context): things it needs that don't belong in the graph. On a server, you make it in the worker's `context`.

It's an async context manager, like FastAPI's `lifespan`. The worker calls it each time it goes on with a run, with three things:

- `run_id`, the run's id.
- `metadata`, the run's metadata.
- `stop`, an event that is set when the run should stop.

What you `yield` is what your nodes get. What comes after the `yield` happens once the nodes are done.

So you can open an HTTP client for a run, and have it closed after:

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

If your `context` raises, the run ends `failed` with `raised_outside_a_node`. The calls it has made are kept, and a resume tries again.

!!! tip
    `context` runs on the event loop, so `await` what it reads, or read it with `asyncio.to_thread`.

    `nodes_for` is a plain function, and the worker calls it on a thread, so it may read your database directly. Several calls can run at once, so a cache in it must be safe to use from several threads.

!!! info
    A `context` that can't take those three arguments is refused with a `TypeError` when you make the worker.

### A database connection in a `def` node

A `def` node is called on a thread. Few connections may be used from another thread than the one that made them. So give the node a way to connect, and let it open its own:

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

### Stop a slow node

When a run is cancelled, no new calls are made, and the calls of `async def` nodes that are going on are cancelled ([how a node is stopped](nodes-context.md#calling-an-async-client)).

But a `def` node runs to its end. If it's slow and costs money, such as a language model that streams its reply, look at the stop event between the steps:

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

The event is also set when a question that waits is declined, and when this worker loses the run to another. It isn't set when your server shuts down: the worker waits for the calls going on, and keeps what they return.

!!! warning
    Raise when you stop. Never return what you have so far: a value a node returns is kept, so a resume wouldn't call the node again.

### The run's id

You need the run's id for tracing, for a usage record, or for a log of failures. The app above puts it in the context, so a node reads `ctx.run_id`. It's the same id the routes give.

Where nothing gives you the id, such as in `nodes_for` or a library your nodes call, `current_run_id()` does. It works in your `context`, in `nodes_for` and in every node call while a worker goes on with a run. Everywhere else it's `None`.

That includes `/estimate`. An estimate isn't a stored run, and it doesn't call your `context`.

To get the id in your logs, add `run_id_filter` to your log handler:

```python
import logging

from conductor_providers import run_id_filter

handler = logging.StreamHandler()
handler.addFilter(run_id_filter)
handler.setFormatter(logging.Formatter("%(levelname)s %(name)s run=%(run_id)s %(message)s"))
logging.getLogger("my_app").addHandler(handler)  # yours: the root logger, to tag every record
```

Every record the handler gets now has `record.run_id`: the worker's, conductor's and your nodes' own. It's `None` for what is logged while no worker is going on with a run, such as in a route of yours, also when the line is about a run. There, give it yourself: `extra={"run_id": run_id}`.

## Your own routes

The router is a thin layer over the `Worker`. You can call the worker from routes of your own.

Say you want to offer a few saved graphs by name. The user fills in the inputs, and never sends a graph:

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

The body is `{"inputs": {...}}`, because of `embed=True`. The run it starts is read, answered and followed through the router's routes.

There is no `try` in it. When the worker refuses a call, it raises conductor's `InvalidCallError`, and `RefusalRoute` turns that into [the same refusal](#when-a-call-is-refused) as the router's.

!!! tip
    If you have routes of your own and don't include the router, enter `worker.serving()` in your app's lifespan. The router does it for you. A worker that isn't serving refuses to start a run, since nothing would pick the run up later.

### Name parameters like the worker does

A refusal's `loc` begins with the name of the worker's argument. `RefusalRoute` looks for that name in your request, first in the path, then in the query, and else says `body`.

So give each parameter the name of the argument you hand it to. In the route above:

- A wrong value is at `["body", "inputs", "text"]`.
- A saved graph that no longer compiles is at `["path", "graph", "nodes", "shout"]`.

A route that reads a run by `{id}` would answer `["body", "run_id"]` for a run that isn't there. Call it `{run_id}`, and it's `["path", "run_id"]`.

For the same reason, don't give a parameter in a mount prefix the name of a key in a body.

!!! note "More about `RefusalRoute`"
    - It reads a JSON body as the router does. So a route can take `record: GraphRecord`, and a key written twice in it is refused. That also goes for a route that calls `await request.json()` itself.
    - It puts the 422 on your OpenAPI page.
    - An `HTTPException` of yours, such as the 404 above, goes through as you wrote it.
    - `InvalidCallError` is also pydantic's `ValidationError`. If you catch pydantic's errors yourself, catch `InvalidCallError` first.
    - If your route runs a graph itself and a node fails, `run.outputs` raises `RunError`. That's a 500, and the client sees nothing of the node's exception.

### What the worker's methods do

`create` and `again` store a new run and start it. `answer`, `decline`, `cancel` and `admit` write the change, and then go on with the run if there is more to do.

They don't wait for the run to get done. You get the run as it is then, and it goes on in the background. If another worker was quick to take it, it may even be `complete` already.

Each method that acts on a run takes the run's id, and your filter as `allows=`. It's required, so you can't forget it. `create` and `estimate` take it too, for a `previous` run. With no logins, pass `allows=lambda metadata: True`.

If your store fails after the write and before the start, you still get the run, and a worker picks it up later.

!!! tip
    Do you want to create a run in the same database transaction as your own rows? Don't call `worker.create` there, since it starts the run before you commit. Use [`worker.writes`](runs-in-your-database.md#your-writes).

    A script that only queues runs can do the same: `await store.create(worker.writes.create(...))`. A serving worker picks the run up within a third of its `lease`, so 10 seconds by default.

### Follow the events

This takes two steps. First you await `worker.events(...)`, which checks that the run is there and may be seen. Then you loop over what you get:

```python
async def print_events(run_id: str, after: int = -1) -> None:
    events = await worker.events(run_id, after, allows=lambda metadata: True)
    if events is None:
        return  # no more events will come
    async for number, body in events:
        print(number, body)
```

`None` means the run has ended for good and you have its last event. The router answers that with a 204.

### See what each node gave

What the routes give has the graph's outputs, and only once the run is complete. If you want what each node gave, also while the run waits or after it failed, load the run itself:

```python
async def steps(run_id: str) -> dict[str, dict[str, object]]:
    run = await worker.load(run_id, allows=lambda metadata: True)
    return run.results  # by node id, or a path such as "round/notes", then by output name
```

This works for a node [inside a subgraph](subgraphs.md#finding-what-happened-inside) too. While a worker is running the run, you get it as of its last save.

It reads the whole run, which can be megabytes. For the status, the questions and the outputs, use `worker.read`.

!!! note
    What you load is a copy. If you call `run.resume()` on it, nodes are called, and nothing is stored.

## Testing

In a test, use FastAPI's `TestClient` in a `with` block: `with TestClient(app) as client:`. That starts the app, and the worker with it. Without `with`, the worker never serves, and starting a run is an error that says so.

Some tests run inside a transaction that is never committed, such as a savepoint per test. A serving worker can't see those rows, since it uses another connection. So don't serve there. Write the run with `worker.writes` and your store, and take it on with `resume_here`:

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

`resume_here` runs the run in the test's own task, on the worker's store, until the run stops. It leaves the same row and the same events as a serving worker does. If the store raises, it raises too.

It takes a run only when a worker may take it, as when it's new or was just answered.

## When to run your own instead

The worker calls your nodes in its own process. So it can't stop a `def` node that hangs, and it can't limit how much memory one uses.

If you need that, run each run in a process of its own, which you can kill and limit:

1. Save `run.to_json()` before you start. Then a kill loses no inputs.
2. Loop over `run.stream(checkpoint_every=5)`, and save `event.run.to_json()` at each `run_checkpoint` and at the `run_end`.
3. After a kill, go on in a new process with `Run.from_json(saved, graph)`.

`python -m conductor.about events` has the loop, under "Saving a stream".

## Recap

- A store keeps the runs, a worker runs them, and `run_router` gives you the routes.
- Your `metadata` and `run_filter` decide who sees which run.
- A page follows a run with an `EventSource`, and sends answers with a `POST`.
- Your `context` gives the nodes what they need, for as long as the run is being worked on.
- The worker has the same methods for routes of your own.

Next, see what happens when you run [many workers](many-workers.md), or keep the [runs in your own database](runs-in-your-database.md).

!!! info
    The tests of conductor run the app on this page as it's written, with two workers on one SQLite file. One is killed in the middle of a run, one is shut down in the middle of a run, and two answers are sent to one run at once.
