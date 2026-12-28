"""A ``Worker``'s runs served over HTTP with FastAPI: ``run_router``, and ``RefusalRoute`` for routes of your own.

It needs FastAPI, which ``syv-conductor-providers[fastapi]`` installs. Everything else is in ``conductor_providers``.

Mount the router over a worker. ``metadata`` gives what a new run keeps about itself, such as who started it, and
``run_filter`` says which runs a request may see::

    worker = Worker(store, nodes_for=lambda metadata: registry)
    app = FastAPI()
    app.include_router(run_router(worker, metadata=run_metadata, run_filter=own_runs))

Or call the ``Worker`` from routes of your own, on ``APIRouter(route_class=RefusalRoute)``, so that they refuse a
call as the router's routes do.
"""

try:
    import fastapi  # noqa: F401
except ModuleNotFoundError as missing:
    # FastAPI is there, but something it needs isn't: its own error says what
    if missing.name != "fastapi":
        raise
    raise ModuleNotFoundError(
        "conductor_providers.fastapi needs FastAPI, which isn't installed: install syv-conductor-providers[fastapi]. "
        "Everything but the routes is in conductor_providers, which needs no FastAPI",
        name="fastapi",
    ) from missing

from conductor_providers.fastapi.router import RefusalRoute, run_router

__all__ = ["run_router", "RefusalRoute"]
