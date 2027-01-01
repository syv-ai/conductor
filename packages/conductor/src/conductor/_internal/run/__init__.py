"""Running a graph: calling its nodes, storing what each call gave, and going on later.

A ``Run`` is one run of a compiled graph. It has the value of every graph input and an outcome for every call
made so far. ``run.resume()`` calls every node that is ready, and stops when the run is complete, waits for a
person, fails, or hits a limit. A run can be saved with ``run.to_json()`` and read back with ``Run.from_json``,
even in another process, and it goes on from there.

The files, roughly in the order a run uses them:

- ``type.py``: ``Run`` itself, and ``make_run``, which ``graph.with_inputs`` calls.
- ``blueprint.py``: the function nodes a run calls, with what each call reads. It is built once per graph.
- ``how_far.py``: how far a run is to go (``up_to=``), and what it asks for to get there.
- ``outcome.py``: the outcome of one call, such as ``Done`` or ``Unanswered``.
- ``outcomes.py``: ``RunOutcomes``, the outcome of every call so far, and the arguments of a call worked out from
  them.
- ``scheduler.py``: calls every node that is ready, for ``run.resume_sync()`` and ``run.stream()``.
- ``event_loop.py``: the event loop the calls of ``async def`` nodes run on.
- ``flags.py``: wakes a run once its host has set ``cancel`` or ``hand_back``, or its event loop has closed.
- ``call.py``: one call of a node's function.
- ``emitted.py``: ``emit``, which hands the host a value while a node's call runs, and the scope that says where it
  goes.
- ``stream.py``, ``events.py`` and ``node_events.py``: ``run.stream()`` and the events it yields.
- ``waiting.py``: ``Waiting``, a call that waits as a person is shown it, with the id to answer it by, and what it shares with ``Asked``.
- ``asked.py``: ``Asked``, a call a person answered or declined, with their reply, for ``run.asked``.
- ``results.py``: ``run.results`` and ``run.outputs``.
- ``progress.py``: ``run.progress``, how far a run is.
- ``state.py``: ``run.status``, and the three groups of its statuses.
- ``reuse.py``: reusing outcomes from a previous run, for ``run.again()``.
- ``validator.py``: ``EdgeValidator``, which checks a value an edge gives an input that is stricter than the
  output it is wired to; ``WaitingIdValidator``, which reads the id of a waiting call a host answers or declines;
  and ``NodeIdsValidator``, which checks the node ids a host gives as ``forget=`` or ``up_to=``.
- ``json/``: saving a run as JSON and reading it back.

Only ``type.py`` and ``json/`` read a ``Run``'s private fields. Every other module is given the run's
``RunOutcomes`` and the parts it reads, never the ``Run``.
"""

from .asked import Asked
from .blueprint import RunBlueprint
from .emitted import CALL_SCOPE, CallScope, emit
from .events import (
    Event,
    EventOf,
    NodeComplete,
    NodeEmitted,
    NodeFailed,
    NodeProgress,
    NodeRetry,
    NodeStart,
    NodeWaiting,
    RunCheckpoint,
    RunEnd,
    RunStart,
)
from .how_far import HowFar
from .json import RunCodec, codec_of
from .progress import CallCount, RunProgress
from .state import RUN_ENDED_EARLY, RUN_ENDED_FOR_GOOD, RUN_GOING_ON, RunStatus
from .type import (
    NoneInputCall,
    Run,
    make_run,
)
from .validator import NodeIdsValidator, WaitingIdValidator
from .waiting import Waiting

__all__ = [
    "RUN_ENDED_EARLY",
    "RUN_ENDED_FOR_GOOD",
    "RUN_GOING_ON",
    "CALL_SCOPE",
    "Asked",
    "CallCount",
    "CallScope",
    "Event",
    "EventOf",
    "HowFar",
    "NodeComplete",
    "NodeEmitted",
    "NodeFailed",
    "NodeIdsValidator",
    "NodeProgress",
    "NodeRetry",
    "NodeStart",
    "NodeWaiting",
    "NoneInputCall",
    "Run",
    "RunBlueprint",
    "RunCodec",
    "RunCheckpoint",
    "RunEnd",
    "RunProgress",
    "RunStart",
    "RunStatus",
    "Waiting",
    "WaitingIdValidator",
    "codec_of",
    "emit",
    "make_run",
]
