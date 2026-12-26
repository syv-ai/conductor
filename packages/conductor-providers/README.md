# syv-conductor-providers

Keep [conductor](https://github.com/syv-ai/conductor) runs in your database, and serve them over HTTP with FastAPI. Start a run, follow it, answer its questions, resume it or cancel it, on as many server processes as you like.

```bash
uv add "syv-conductor-providers[fastapi]"
```

`conductor_providers` has the worker, the store and the views. It needs no web framework: leave out `[fastapi]` if you serve runs another way. `conductor_providers.fastapi` has the routes.

You write a small store over your database, then mount the router:

```python
from collections.abc import Callable

from conductor import NodeRegistry
from conductor_providers import RunStore, Worker
from conductor_providers.fastapi import run_router
from fastapi import FastAPI


def run_metadata() -> dict[str, str]:
    return {"user": "anna"}  # yours: who is calling


def own_runs() -> Callable[[dict[str, str]], bool]:
    return lambda metadata: metadata["user"] == "anna"  # yours: which runs they may see


def mount(app: FastAPI, store: RunStore, registry: NodeRegistry) -> None:
    worker = Worker(store, nodes_for=lambda metadata: registry)
    app.include_router(run_router(worker, metadata=run_metadata, run_filter=own_runs))
```

Each run keeps its metadata, and the filter decides who sees it.

You can call the worker from routes of your own too. `await worker.create(...)` stores a run and starts it, and `answer`, `decline`, `cancel` and `again` go on with the run in the same way. To write a run in a database transaction of your own, `worker.writes` works the write out: apply it, commit, then `await worker.resume(run_id, ...)`. With `Worker(..., hold_runs=True)`, no run starts until you `admit` it.

The guide, [serving runs over HTTP](https://github.com/syv-ai/conductor/blob/main/docs/serving-runs.md), has a store on SQLite, the routes, what happens when a worker dies, and how runs share one table with columns of your own.
