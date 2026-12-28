"""Conductor's runs kept in a database and resumed by a ``Worker``, on any number of processes.

A ``Worker`` starts, answers, declines, resumes and cancels the runs kept in one ``RunStore``. Any number of workers
can serve runs against one store: each takes over the runs of a worker that died, and a worker that shuts down hands
its runs back::

    worker = Worker(SqliteRunStore("runs.db"), nodes_for=lambda metadata: registry)
    async with worker.serving():
        run = await worker.create(graph, {"text": "hi"}, {"user": "anna"}, allows=lambda metadata: True)

``SqliteRunStore`` keeps the runs in one file, for processes on one machine. For another database, or for columns of
your own beside a run's, write a ``RunStore``.

Nothing here needs a web framework. ``conductor_providers.fastapi`` has the HTTP routes over a worker, and needs
``syv-conductor-providers[fastapi]``. ``conductor_providers.testing`` has the checks for a store of your own.

Your ``context`` is given the id of the run being resumed, ``current_run_id`` gives it anywhere in the resume call,
and ``run_id_filter`` puts it on your log handler's records.

A host that reads a run's row from its own table makes the run's view from it with ``RunView.of_row``, with no I/O.
One that keeps runs in a table of its own makes its writes to them in its own transaction: ``worker.writes``, a
``HostWrites``, works each one out with no I/O, as a ``StoredRun`` to insert or a ``RunWrite`` to apply.
"""

from conductor_providers.log import current_run_id, run_id_filter
from conductor_providers.problems import SERVING_PROBLEMS
from conductor_providers.sqlite import SqliteRunStore
from conductor_providers.state import RunOutcome, RunView
from conductor_providers.store import (
    RunChanges,
    RunStore,
    RunWrite,
    StoredRun,
    StoreFailedError,
)
from conductor_providers.worker import Worker
from conductor_providers.writes import HostWrites

__all__ = [
    "Worker",
    "RunStore",
    "SqliteRunStore",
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
