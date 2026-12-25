"""The worker's logger, and the id of the run a worker is resuming, which a host and log records read.

While a worker resumes a run, it keeps the run's id in a context variable. Conductor passes context variables on to
every thread it calls a node on, so the id is there in the run's node calls, in ``nodes_for`` and ``context`` called
for that resume call, and in anything they log. ``current_run_id`` reads it for the host, such as in ``nodes_for``
or a node's own log, and ``run_id_filter`` puts it on log records. ``context`` is given it as its first argument.

The worker's own records about one run carry its id as ``record.run_id``.
"""

import logging
from contextvars import ContextVar
from logging import LogRecord

#: The logger every module of the worker writes to.
log = logging.getLogger("conductor_providers.fastapi")

#: The id of the run being resumed. ``HeldRun`` sets it in the task that resumes the run, so only that task, and
#: what it starts, sees it.
RUN_ID: ContextVar[str | None] = ContextVar("conductor_providers_run_id", default=None)


def current_run_id() -> str | None:
    """The id of the run a worker is resuming here, or ``None`` outside a resume call.

    A worker sets it while it resumes a run: in ``nodes_for`` and ``context`` called for that resume call, and in the
    run's node calls, on whatever thread conductor makes them. Elsewhere, such as in ``estimate``, or in ``nodes_for``
    called by a route, it is ``None``. Your ``context`` is given the run's id as its first argument, so read this
    where nothing gives it, such as in ``nodes_for`` or a library your nodes call.

    Returns:
        The run's id, as ``RunView.id`` has it, or ``None``.
    """
    return RUN_ID.get()


def run_id_filter(record: LogRecord) -> bool:
    """A log filter that gives a record the id of the run being resumed, as ``record.run_id``.

    Add it to your log handler, ``handler.addFilter(run_id_filter)``, and every record the handler gets carries the
    id: the worker's, conductor's and your nodes' own. A record that names a ``run_id`` already keeps it, so the
    worker's records about a run it isn't resuming, such as one the sweep failed to take, keep that run's id. The id
    is ``current_run_id()``, ``None`` outside a resume call. It drops no record.

    Args:
        record: The log record.

    Returns:
        ``True``, so the record is handled.
    """
    if not hasattr(record, "run_id"):
        record.run_id = current_run_id()
    return True
