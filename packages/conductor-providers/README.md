# syv-conductor-providers

Keep [conductor](https://github.com/syv-ai/conductor) runs in a database, and serve them over HTTP with FastAPI. Start a run, follow it, answer its questions, resume it or cancel it, on as many server processes as you like.

```bash
uv add "syv-conductor-providers[fastapi]"
```

`conductor_providers` has the worker, the store and the views. It needs no web framework: leave out `[fastapi]` if you serve runs another way. `conductor_providers.fastapi` has the routes.

Make a worker on a store, and mount the router over it. `SqliteRunStore` keeps the runs in one file, for processes on one machine:

```python
from collections.abc import Callable

from conductor import NodeRegistry
from conductor_providers import SqliteRunStore, Worker
from conductor_providers.fastapi import run_router
from fastapi import FastAPI


def run_metadata() -> dict[str, str]:
    return {"user": "anna"}  # yours: who is calling


def own_runs() -> Callable[[dict[str, str]], bool]:
    return lambda metadata: metadata["user"] == "anna"  # yours: which runs they may see


def mount(app: FastAPI, registry: NodeRegistry) -> None:
    worker = Worker(SqliteRunStore("runs.db"), nodes_for=lambda metadata: registry)
    app.include_router(run_router(worker, metadata=run_metadata, run_filter=own_runs))
```

Each run keeps its metadata, and the filter decides who sees it. For Postgres, or columns of your own beside a run's, write a store: a `RunStore` is six small methods, and `conductor_providers.testing.check_run_store` tests yours.

The app's OpenAPI page names each body and each answer, with the graph record, the events and the problems of a refusal among them, so a client generated from it has their types.

You can call the worker from routes of your own too, on `APIRouter(route_class=RefusalRoute)`, which answers a wrong call with a 422 as the router does. `await worker.create(...)` stores a run and starts it, and `answer`, `decline`, `cancel` and `again` go on with the run in the same way. To write a run in a database transaction of your own, `worker.writes` works the write out: apply it, commit, then `await worker.resume(run_id, ...)`. With `Worker(..., hold_runs=True)`, no run starts until you `admit` it.

The guide is three pages: [Serving runs over HTTP](https://github.com/syv-ai/conductor/blob/main/docs/serving-runs.md) has the routes and who may use them, [Many workers](https://github.com/syv-ai/conductor/blob/main/docs/many-workers.md) what happens when a worker dies, and [Runs in your own database](https://github.com/syv-ai/conductor/blob/main/docs/runs-in-your-database.md) how to write a store, and how runs share one table with columns of your own.
