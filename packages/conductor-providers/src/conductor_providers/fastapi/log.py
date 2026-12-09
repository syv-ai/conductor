"""The worker's logger, and the id of the run a worker is resuming, which a host and log records read.

While a worker resumes a run, it keeps the run's id in a context variable. Conductor passes context variables on to
every thread it calls a node on, so the id is there in the run's node calls, in ``nodes_for`` and ``context`` called
for that resume call, and in anything they log. ``current_run_id`` reads it for the host, such as to put it in the
run's context for tracing.

Every record of the worker's logger, ``conductor_providers.fastapi``, and of conductor's own logger, ``conductor``,
carries it as ``record.run_id``: ``None`` outside a resume call.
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
    called by a route, it is ``None``. Read it in your ``context`` to give a run's nodes their run's id, for tracing
    or a usage record per run.

    Returns:
        The run's id, as ``RunView.id`` has it, or ``None``.
    """
    return RUN_ID.get()


def _with_run_id(record: LogRecord) -> bool:
    """Give a log record the id of the run being resumed, as ``record.run_id``, unless it names one itself.

    It drops no record.
    """
    if not hasattr(record, "run_id"):
        record.run_id = RUN_ID.get()
    return True


def tag_records_with_run_id() -> None:
    """Make every record of the worker's logger and of conductor's carry ``run_id``. Adding it again changes nothing."""
    for logger in (log, logging.getLogger("conductor")):
        logger.addFilter(_with_run_id)
