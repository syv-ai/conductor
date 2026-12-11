"""Conductor served over HTTP: ``run_router``, the ``Worker`` under it, and the ``RunStore`` they keep runs in.

Make a worker on your store, and mount the router over it. ``metadata`` gives what a new run keeps about itself, such
as who started it, and ``run_filter`` says which runs a request may see::

    worker = Worker(store, nodes_for=lambda metadata: registry)
    app = FastAPI()
    app.include_router(run_router(worker, metadata=run_metadata, run_filter=own_runs))

Or call the ``Worker`` from routes of your own, on ``APIRouter(route_class=RefusalRoute)``, so that they refuse a
call as the router's routes do. Any number of workers can serve runs against one store: each takes over the runs of a
worker that died, and a worker that shuts down hands its runs back. Your ``context`` is given the id of the run being
resumed, ``current_run_id`` gives it anywhere in the resume call, and ``run_id_filter`` puts it on your log handler's
records.

A host that reads a run's row from its own table makes the run's view from it with ``RunView.of_row``, with no I/O.

A host that keeps runs in a table of its own makes its writes to them in its own transaction: ``worker.writes``, a
``HostWrites``, works each one out with no I/O, as a ``StoredRun`` to insert or a ``RunWrite`` to apply.
"""

from conductor_providers.fastapi.log import current_run_id, run_id_filter
from conductor_providers.fastapi.problems import SERVING_PROBLEMS
from conductor_providers.fastapi.router import RefusalRoute, run_router
from conductor_providers.fastapi.state import RunOutcome, RunView
from conductor_providers.fastapi.store import (
    RunChanges,
    RunStore,
    RunWrite,
    StoredRun,
    StoreFailedError,
)
from conductor_providers.fastapi.worker import Worker
from conductor_providers.fastapi.writes import HostWrites

__all__ = [
    "run_router",
    "RefusalRoute",
    "Worker",
    "RunStore",
    "StoredRun",
    "RunChanges",
    "HostWrites",
    "RunWrite",
    "StoreFailedError",
    "RunView",
    "RunOutcome",
    "SERVING_PROBLEMS",
    "current_run_id",
    "run_id_filter",
]
