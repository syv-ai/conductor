"""The scheduler, which calls every node of a run that is ready, and writes down how each call went.

Each call of ``run.resume()`` or ``run.stream()`` makes one ``Scheduler`` and calls its ``run()``. That returns
when the run is complete, is waiting for a person, has failed, or was stopped.

Here is an example graph::

    lines(text: str) -> Series[str]          # called once; returns ["a", "b", "c"]
    shout(line: str, mark: str = "!") -> str # wired to lines.result: called once per line
    join(texts: Series[str]) -> str          # wired to shout.result: called once, with ["A!", "B!", "C!"]

A run of it has five calls. A call is a node plus its item indexes, which say which item of each loop it is for:
``lines ()``, ``shout (0,)``, ``shout (1,)``, ``shout (2,)`` and ``join ()``.

For each call, the scheduler asks ``outcomes.arguments_for(node, item_indexes)`` for its arguments. For
``shout (1,)`` the answer is ``NOT_READY`` until ``lines`` has an outcome, and ``{"line": "b", "mark": "!"}`` after
that. The scheduler then calls ``shout`` with those arguments, and writes what it returns as the call's outcome::

    outcomes.record(shout, (1,), Done({"result": "B!"}))

Outcomes are the only thing the scheduler writes, into the copy of the run's outcomes (``RunOutcomes``) it is given.
The one other thing it changes is the pool of outcomes from an earlier run that its calls may reuse. When a call
reuses an outcome of a node that may ask a person, that outcome is taken out of the pool, so no other call reuses it
too (job 3).

The scheduler has five jobs, described below. Its methods come in the same order.

1. **Choosing the next call.** ``run`` starts by putting every call that has no outcome on ``ready``
   (``_put_every_call_on_ready``). In the example that's ``lines ()`` and ``join ()``, since no call of ``shout``
   is known until ``lines`` has returned. The loop in ``run`` then takes calls off ``ready`` one at a time, the
   node that comes first in topological order first (``_start_if_ready``). From then on, each new outcome says what
   to try next: the downstream calls that read it go on ``ready`` (``_make_downstream_ready``).

   A call that collects a loop, as ``join ()`` does, isn't tried after every ``shout``. It is tried at the start,
   like every call. After that, ``_release_collectors`` puts it back on ``ready`` when no call upstream of it in its
   loop is running.

   With ``run.resume(up_to=...)`` or ``run.estimate()``, some nodes are never called (``not_called``). Their
   calls are tried like any other, so they reuse what holds and are skipped after a branch not taken. They are left
   untried where the function would be called, and inside a series over the item limit (job 4).

2. **Threads, retries and timeouts.** Every call is made as an ``_Attempt``. An attempt waits in
   ``waiting_to_start`` until fewer than ``most_at_once`` calls of its node are running (``_count_of``).

   Who counts the running calls depends on the node. A node that sets ``concurrency`` has its calls counted across
   the whole process, whatever run and whatever place in a graph they are for. Its definition does that counting
   (``RunningCalls``). Any other node has its calls counted by this run alone, separately for each place in the
   graph.

   While an attempt waits, the scheduler goes on calling other nodes. When a counted call ends, in this run or in
   another, ``None`` is put on the ``returned`` queue of every run waiting for that node. Each of those runs then
   tries again, and asks ``stop`` before each call it starts. The first to ask is the one that starts. A run that
   has just made a call on its call thread lets the runs it woke ask first, if they were parked (waiting in
   ``_wait`` with nothing on their call thread). It doesn't wait for a run that wasn't parked. A run it woke may
   first make a ready call of another node on its call thread, and is waited for meanwhile.

   An attempt runs on a pool thread when its node has ``concurrency`` above 1 or an ``attempt_timeout``. Every other
   attempt is made in turn, one at a time, on the *call thread*. In ``run.resume_sync()`` of a run that calls no
   ``async def`` node, that is the scheduler's own thread, the caller's. In a stream, which every other call is, it is
   one helper thread, the same for the whole stream. So the scheduler can send
   events and checkpoints while the call runs. It starts no other call for the call thread meanwhile, takes no call
   off ``ready``, and doesn't ask ``stop`` for the call's sake. So the calls come in the same order in both, and a
   run that is asked to stop ends the same way in both.

   An attempt on a pool thread or on the helper thread comes back through ``returned``. A call counts as running until
   its function returns, whatever thread it runs on.

   An attempt of an ``async def`` node is a task on an event loop instead of a call on a thread (``event_loop.py``).
   Nothing else about it differs. If its node would be called on pool threads, any number up to ``concurrency`` run at
   once. If not, it is made in turn, and no other such call starts until it is back. It comes back through
   ``returned`` too. Only here is ``stop`` also asked while a call made in turn is out, since a task can be cancelled.

   Every call sees the context variables the host set. The calls on the call thread share one context, so one sees
   what those before it set. An attempt on a pool thread or on the event loop runs in a copy of that context, as the
   last call to return on the call thread left it (``variables``).

   When an attempt fails and the policy retries the error, the attempt is made again after ``retry_delay`` seconds,
   doubled for each attempt before it, or after the ``retry_after`` of an ``ExternalError``. It doesn't count as
   running while it waits.

   An attempt that is still on its thread after ``attempt_timeout`` seconds is given up. The call is retried like any
   other that failed, and fails once its retries are used up (``_time_out``). A task on the event loop is cancelled.
   Python can't stop a thread, so a function there runs on. With ``concurrency`` set, it keeps its place in the count until it returns, so the retry may have
   to wait for it. Without it, there is no limit to keep, and it is counted out at once.

   When attempts past their ``attempt_timeout`` hold every place of a node, whichever runs made them, no call of it can
   start, and nobody knows for how long. So once a call has waited ``attempt_timeout`` seconds for a place while that is
   so, the run ends ``failed`` with ``timeout`` (``_end_if_waiting_too_long``). It does with ``on_failure="skip"`` too:
   the calls that wait have not failed at their work, and a later ``resume()`` makes them.

   What the given-up attempt still emits and returns counts until the next attempt begins or the call fails. If its
   function returns before that, the call has its outcome, and the retry is dropped. From then on it is ignored
   (``_ignore``), also while the run is ending.

   Only node functions run elsewhere. Outcomes are always read and written on the scheduler's thread. Between
   any two calls on the call thread, the scheduler takes in the attempts back from their threads and the timers that
   are due (``_take_news``), so a slot on a thread is filled and a deadline is kept. Without a helper thread it may see an
   attempt back only after its deadline, because it was busy with a call of its own. That attempt is timed out by when
   its function returned.

   A call for the call thread that couldn't be made when it was ready, or that is due again, waits its turn there
   (``_make_waiting_call``). One such call is made after each ready call made there, and one whenever no call is ready.
   The nodes with such calls take turns.

3. **Reusing in item order.** A run made with ``Run(graph, previous=run)`` reuses an outcome of the earlier
   run in place of a call with the same arguments (``run/reuse.py``). For a node that may ask a person, each of its
   outcomes, an answer or a return, is reused only once. It goes to the first call in item order that has those
   arguments.

   Calls on threads come back in any order. So a call that could reuse such an outcome is left untried until every
   call of its node before it has been tried (``_in_turn``). It goes back on ``ready``
   (``_put_every_call_on_ready``) once nothing is ready, nothing is running, and an outcome was recorded since it
   was left. If a call before it waits on a person's answer upstream, it waits for that answer too.

4. **Stopping, the item limit and checkpoints.** The first call that fails ends the run as ``failed``. There are two
   exceptions. The first is a run the host has asked to stop by the time the failure comes back. A run handed back
   stays handed back, and the call is made again when the run goes on. A cancelled run ends ``cancelled``. The second is
   a node whose ``Policy`` says ``on_failure="skip"``. Its failed call gets an outcome of its own, ``Failed``, and the
   run goes on without it (``_write_outcome``).

   ``stop`` reports a cancel, a hand back, or the run's ``timeout``. The first time it says to stop, the run ends
   with the state it gives, even if it says otherwise later. A series with more items than ``max_items`` ends the
   run as ``stopped``, if a node that may be called returned it or runs per item of it. Any other such series is
   kept, and no call for its items is tried, so the next ``resume()`` stops at it.

   A scheduler with nothing to do sleeps (``_wait``) until something comes on ``returned`` or is due: a timer, the
   run's ``timeout``, a checkpoint. Nothing tells it that the host set an event, or that the event loop closed. In a
   stream, the thread that reads those for every run wakes it (``flags.py``). Without one, it wakes by itself to read
   them (``longest_wait``).

   In each case ``end`` is called, and no more calls start. The attempts already on threads or on the event loop are
   waited for, and their outcomes are kept, so a later ``resume()`` never makes those calls again. One that runs past its
   ``attempt_timeout`` meanwhile has failed, and isn't waited for any longer.

   A cancel is the one exception: its tasks on the event loop are cancelled, however the run ends. So a run that is
   handed back as well, or had stopped for another reason before, waits only until they have cleaned up. A cancelled call
   has no outcome, and isn't a failure. The scheduler waits for it to clean up, for ``SECONDS_TO_CLEAN_UP`` at most. If
   the loop itself shuts down or closes, its calls are gone, and the run ends ``cancelled`` (``_look_after_tasks``).

   With ``checkpoint_every``, the host is handed a copy of the run at most that often. An outcome recorded owes the
   host a copy. The copy is made then, after an attempt that is made again, or as the scheduler waits for a call, once
   that many seconds have passed since the host took the last one (``_checkpoint_if_due``). Until the run stops, no
   copy is made while the last one waits for the host to take it.

5. **Telling a listener.** For ``run.stream()``, the scheduler tells a ``NodeEvents`` what happens: a call starts,
   an attempt took some time, an outcome is recorded, a call is retried or fails, a call is waited for, or nothing is
   ready. ``NodeEvents`` makes the events from that (``node_events.py``).

   When the registry names an ``event_type``, each attempt also gets a ``CallScope``, where the values
   its function hands to ``emit`` go (``emitted.py``). They go straight to the listener, from whatever thread the
   function runs on. The scope closes when the function returns or raises. The scheduler closes that of an attempt it
   gave up on when the next attempt begins, or before the call's ``NodeFailed`` when there is none, so the thread adds
   nothing after it.

   With or without a listener, a node with calls this scheduler didn't make because an input got ``None`` is
   logged as one line at ``INFO`` once ``run`` is over, for all those calls (``_log_none_inputs``). A ``NoneInput`` written
   by an earlier ``resume()`` isn't logged again. A node with calls that failed and were skipped is logged the same way,
   as a ``WARNING`` (``_log_failed_calls``).
"""

from __future__ import annotations

import contextvars
import functools
import heapq
import itertools
import logging
import math
import time
from asyncio import CancelledError, Task
from collections import Counter, defaultdict, deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from queue import Empty, SimpleQueue
from threading import Thread
from typing import Any, Literal

from conductor._internal.ask import Ask
from conductor._internal.base import ItemIndexes, Loc, NodePath, place_text
from conductor._internal.node import LONGEST_WAIT, RunningCalls, shared_running_calls
from conductor._internal.problem import (
    LOGGER,
    ExternalError,
    InvalidCallError,
    NodeError,
    Problem,
    RunError,
    author_code_problem,
    run_problems,
    seconds_to_wait,
)
from conductor._internal.utils import comma_separated, plural

from .blueprint import BlueprintFunctionNode, all_upstream, outcome_loc
from .call import async_call, call, jsonable
from .emitted import CallScope, DroppedEvents
from .event_loop import SECONDS_TO_CLEAN_UP, LoopCall, LoopCalls
from .events import NodeEmitted
from .flags import SECONDS_BETWEEN_READS
from .node_events import NodeEvents
from .outcome import Done, Failed, NoneInput, NotReady, Outcome, Unanswered
from .outcomes import RunOutcomes, length
from .reuse import ReusableOutcomes, call_fingerprint
from .state import EndedEarly, LastResume, StopCheck

#: The exceptions that are never retried, whatever the node's ``Policy.retry_on`` names. They are the node's own
#: failure and a question for a person. Calling again would only raise the same thing.
_NEVER_RETRIED = (NodeError, Ask)

#: How long the scheduler sleeps at most on the caller's own thread, when the host gave no event to read, in seconds.
_SECONDS_TO_AN_INTERRUPT = 1.0


def _each[T](items: list[T], action: Callable[[T], object]) -> None:
    """Calls ``action`` on each of ``items``, and finishes the rest even if one call raises.

    It is for clean-up. If an exception is raised on this thread partway through, a ``KeyboardInterrupt`` say,
    ``action`` is still called on the remaining items. Then the exception goes on up.
    """
    rest = iter(items)
    try:
        for item in rest:
            action(item)
    finally:
        for item in rest:
            action(item)


@dataclass(
    slots=True, eq=False
)  # compared and hashed by identity, since ``counted`` uses the attempt as a key
class _Attempt:
    """One attempt at one call: the first try, or a retry.

    For example, ``_Attempt(shout, (1,), {"line": "b", "mark": "!"}, fp_b, 0)`` is the first attempt at ``shout (1,)``.

    Attributes:
        node: The node to call.
        item_indexes: Which call of the node it is.
        arguments: The call's arguments.
        fingerprint: The call's fingerprint (``call_fingerprint``), which its ``Done`` or ``Unanswered`` keeps.
        number: 0 for the first attempt at the call, 1 for its first retry, and so on.
        future: The pool's handle on the attempt, once it is handed to a thread. It lets an attempt still in the
            pool's queue be cancelled. It is ``None`` before that, and for an attempt made on the call thread.
        deadline: The timer for its ``attempt_timeout``, for an attempt on a thread whose node has one. ``None``
            otherwise. It is taken off the timers when the attempt comes back.
        waiting_since: The ``time.monotonic()`` at which it began to wait for a place among its node's running calls.
        counted_to: The ``time.monotonic()`` up to which its time is counted (``_count_time``): when its function
            began, and later when it was given up. ``None`` before it begins.
        returned_at: The ``time.monotonic()`` at which its function returned or raised. The scheduler may see the
            attempt back later than that, while it makes a call of its own.
        scope: Where the values its function emits go, from when the attempt starts. ``None`` before that.
        after: For a retry that hasn't begun, the attempt before it, if that one was given up at its
            ``attempt_timeout`` and may still give the call its outcome. ``None`` otherwise.
        ignored: Whether what its function returns no longer counts. That is so once the next attempt has begun or the
            call has failed (``_ignore``).
        loop_call: The handle on the attempt as a task on the event loop, for an ``async def`` node. ``None`` otherwise.
        cancelled: Whether its task was cancelled, so it gave nothing: neither outputs nor a failure.
    """

    node: BlueprintFunctionNode
    item_indexes: ItemIndexes
    arguments: dict[str, Any]
    fingerprint: str | None
    number: int
    future: Future[None] | None = None
    deadline: _Timer | None = None
    waiting_since: float = 0.0
    counted_to: float | None = None
    returned_at: float | None = None
    scope: CallScope | DroppedEvents | None = None
    after: _Attempt | None = None
    ignored: bool = False
    loop_call: LoopCall | None = None
    cancelled: bool = False


@dataclass(slots=True, order=True)
class _Timer:
    """Something the scheduler does at a set time.

    Timers sort by ``when``, then by ``order``.

    Attributes:
        when: The ``time.monotonic()`` at which it is due.
        order: A counter, so two timers due at the same time go in the order they were set.
        kind: ``"retry"`` makes ``attempt`` when it is due. ``"deadline"`` means ``attempt`` is on a thread, and
            its ``attempt_timeout`` runs out when the timer is due.
        attempt: The attempt to make, or the attempt whose time runs out.
    """

    when: float
    order: int
    kind: Literal["retry", "deadline"] = field(compare=False)
    attempt: _Attempt = field(compare=False)


@dataclass(slots=True)
class _ItemOrder:
    """How far the calls of one node have been tried, in item order.

    It is kept for a node that may ask a person and reuses outcomes from an earlier run (job 3).

    Attributes:
        order: The item indexes of the node's calls, in item order.
        position: The position of each of them in ``order``.
        reached: How many calls have been tried, counting from the first in ``order``.
    """

    order: list[ItemIndexes]
    position: dict[ItemIndexes, int]
    reached: int = 0


@dataclass(slots=True)
class Checkpoints:
    """When the host is handed a copy of the run.

    A copy is due once an outcome was recorded since the last copy, and ``every`` seconds have passed since the host
    took that copy, or since the stream started. The seconds the host takes to save a copy don't count. If they did, a
    host slower than ``every`` would be handed the next copy at once. Work in Python on a copy, such as writing its JSON,
    holds back the calls, so the run would hardly go on.

    A copy costs the whole run, so none is due while the last one waits to be taken. That holds until the run stops.
    From then on the seconds count from when the last copy was made, if the host hasn't taken it. One more copy is made
    as the run stops with calls on pool threads, however short a time has passed.

    Attributes:
        save: Copies the run and hands the copy to the host. It is called with why the scheduler stopped, if it did.
        every: The fewest seconds from when the host took one checkpoint to the next, but for the one made as the run
            stops.
        taken_at: Returns the ``time.monotonic()`` at which the host took the last checkpoint, or at which the stream
            started if there was none yet. ``None`` while the last one waits to be taken.
        made_at: The ``time.monotonic()`` at which the last checkpoint was made. ``None`` before the first.
        owed: Whether an outcome was recorded since the last checkpoint.
    """

    save: Callable[[LastResume], None]
    every: float
    taken_at: Callable[[], float | None]
    made_at: float | None = None
    owed: bool = False


class Scheduler:
    """Makes the calls for one call of ``run.resume()`` or ``run.stream()``.

    ``Scheduler(...).run()`` calls every node that is ready, until nothing more can be called. The module docstring
    describes its five jobs. ``__init__`` sets up the attributes in the same groups, one group per job.
    """

    def __init__(
        self,
        *,
        outcomes: RunOutcomes,
        reusable: ReusableOutcomes,
        max_items: int | None,
        not_called: frozenset[BlueprintFunctionNode],
        node_events: NodeEvents | None,
        stop: StopCheck,
        context: Any,
        returned: SimpleQueue[Any],
        checkpoints: Checkpoints | None = None,
        loop_calls: LoopCalls | None = None,
    ) -> None:
        """Sets up the scheduler. Nothing is called until ``run()``.

        Args:
            outcomes: The run's outcomes, with the blueprint of its nodes. The scheduler records into them.
            reusable: The outcomes of the previous run that a call may reuse. Some can only be reused once, and the
                scheduler takes those out as it reuses them.
            max_items: The item limit: the most items a series that a loop runs over may have. ``None`` for no limit.
            not_called: The nodes never called: those outside ``up_to``, and in an estimate those that cost something. A call of
                theirs may still reuse an outcome or be skipped, and is left untried otherwise. Empty when every node
                may be called.
            node_events: Makes the events about each node, for the listener of a stream. ``None`` for
                ``run.resume_sync()`` of a run that calls no ``async def`` node, which has no listener. With a listener, the call thread is a helper thread. Without
                one, it is the scheduler's own.
            stop: Asked before each call, and whenever the scheduler wakes from a wait. It returns ``None`` to go
                on. To stop, it returns an ``EndedEarly`` (cancelled, or timed out), or ``"running"`` when the host
                takes the run back to go on with it somewhere else.
            context: The run's context, passed to each node that takes it. ``None`` when the host passed none.
            returned: The queue the scheduler waits on, empty. Whoever changes something it looks at, such as when the
                host took the last checkpoint, puts ``None`` there to wake it.
            checkpoints: When the host is handed a copy of the run. ``None`` when it asked for no checkpoints.
            loop_calls: Makes the calls of ``async def`` nodes on an event loop. ``None`` when no node this ``resume()``
                may call is one.
        """
        #: Every function node of the graph and of its subgraphs, in topological order.
        self.nodes = list(outcomes.blueprint.function_nodes.values())
        #: How many pool threads the graph needs (``RunBlueprint.threads``).
        self.threads = outcomes.blueprint.threads
        self.outcomes, self.max_items = outcomes, max_items
        self.not_called = not_called
        self.stop, self.context = stop, context

        # 1. Choosing the next call.
        #: Why ``run`` stopped before every ready call was made. It is ``None`` until ``end`` is called. Once it isn't
        #: ``None``, ``going`` is false and no more calls start.
        self.stopped: LastResume = None
        #: The calls to try, as a heap of (node position, item indexes), so the first node in topological order
        #: comes off first.
        self.ready: list[tuple[int, ItemIndexes]] = []
        #: Whether an outcome was recorded, or every call was put on ``ready`` again, since
        #: ``_when_nothing_is_ready`` last ran. When ``ready`` is empty, ``run`` only looks for more to try if this is
        #: set. If not, it waits for a thread or a timer. That way a wake-up that recorded nothing doesn't look
        #: through the collecting calls again for nothing.
        self.changed = True
        #: The collecting calls to try once no call upstream of them is running. Each is the node, and the item
        #: indexes that the calls it collects start with.
        self.collectors: set[tuple[BlueprintFunctionNode, ItemIndexes]] = set()
        #: The calls that are running, each with its current attempt. A call is running while its attempt is on a
        #: thread, waiting to start, or waiting to be retried. When an attempt comes back from its thread, or its
        #: deadline is due, it only counts if it is still the call's attempt here.
        self.running: dict[tuple[BlueprintFunctionNode, ItemIndexes], _Attempt] = {}

        # 2. Threads, retries and timeouts.
        #: The thread pool the attempts run on. It is only made when an attempt goes to a thread. An attempt that is
        #: given up keeps its thread, so the next one to start gets a new pool.
        self.pool: ThreadPoolExecutor | None = None
        #: Each node's attempts that wait to start until fewer than ``concurrency`` calls of the node run. First in,
        #: first out. A node is here only while it has one, and goes to the back each time one starts.
        self.waiting_to_start: dict[BlueprintFunctionNode, deque[_Attempt]] = {}
        #: Whether the last call made on the call thread was a ready one, so a waiting one is next.
        self.waiting_next = False
        #: Makes the calls of ``async def`` nodes on an event loop. ``None`` when this run has none to make.
        self.loop_calls = loop_calls
        #: The attempts on the event loop, given up or not. ``run`` waits for each of them, so when it is over no
        #: call of it still uses what the host gave it.
        self.on_loop: set[_Attempt] = set()
        #: What the helper thread that is a stream's call thread is given: each attempt to make, and ``None`` when
        #: there are no more. The queue and its thread are only made for the first such attempt.
        self.for_call_thread: SimpleQueue[_Attempt | None] | None = None
        #: Whether an attempt made in turn is out, on that helper thread or on the event loop. It is until the scheduler
        #: takes it off ``returned``.
        self.call_thread_busy = False
        #: The context variables an attempt on a pool thread gets a copy of: those of the run's thread, with what the
        #: calls on the call thread set.
        self.variables = contextvars.copy_context()
        #: What the threads hand back. Usually it's an attempt with what ``call`` returned for it: the node's
        #: outputs, and what the function raised or the problem a validator refused the call with. It can also be
        #: an exception that ``call`` itself raised. Any thread puts ``None`` here to wake the scheduler, as when a
        #: call ends of a node whose attempts wait here.
        self.returned: SimpleQueue[
            tuple[_Attempt, Any, BaseException | Problem | None] | BaseException | None
        ] = returned
        #: The longest the scheduler sleeps at once, in seconds. A stream's sleeps as long as a thread can: what it can't be
        #: told of, another thread reads for it (``flags.py``). Without a stream the scheduler runs on the caller's own
        #: thread, and reads the host's events itself. A Ctrl-C may be raised on that thread. On Windows, or when another
        #: thread gets the signal, a thread that sleeps hears of it only as it wakes.
        self.longest_wait = LONGEST_WAIT
        if node_events is None:
            self.longest_wait = SECONDS_BETWEEN_READS if stop.flags else _SECONDS_TO_AN_INTERRUPT
        #: Whether this run waits on ``returned`` right now, and could make a call on its call thread. A node's
        #: ``RunningCalls`` lets a parked run have the next turn.
        self.parked = False
        #: The attempts that count among their node's running calls, each with the ``RunningCalls`` that counts it.
        #: Three places can take an attempt out: ``_make_call``, ``_cancel_queued``, and an exception in
        #: ``_start_waiting_calls``. Whichever comes first counts it out (``_count_out``), so it is counted out only
        #: once.
        self.counted: dict[_Attempt, RunningCalls] = {}
        #: The running calls of each node that sets no ``concurrency``. This run counts them on its own, and lets
        #: one run at a time.
        self.counted_in_this_run: defaultdict[BlueprintFunctionNode, RunningCalls] = defaultdict(
            RunningCalls
        )
        #: The deadlines of the attempts on threads. A heap, so the one due first comes off first. There is one per
        #: running attempt at most, so taking one out is quick, however many retries wait.
        self.deadlines: list[_Timer] = []
        #: The retries to make, a heap too.
        self.retries: list[_Timer] = []
        #: The ``time.monotonic()`` before which no call can have waited too long for a place, and ``inf`` when none
        #: waits. ``_end_if_waiting_too_long`` looks then, and moves it on.
        self.wait_ends_at = math.inf
        #: The classes of ``ExternalError`` whose ``retry_after`` this run has logged as wrong, each once.
        self.wrong_retry_after: set[type[BaseException]] = set()
        #: Gives each timer its ``order``.
        self.timer_order = itertools.count()

        # 3. Reusing in item order.
        #: The outcomes of the previous run that a call may reuse.
        self.reusable = reusable
        #: How far each node that may ask, and reuses earlier outcomes, has been tried in item order.
        self.item_orders: dict[BlueprintFunctionNode, _ItemOrder] = {}
        #: Whether a call was left untried because an earlier call of its node hasn't been tried yet.
        self.out_of_turn = False
        #: Whether an outcome was recorded since ``_put_every_call_on_ready`` last ran.
        self.recorded_since_last_pass = False
        #: The calls of the nodes in ``not_called`` that found nothing to reuse. They have been tried, so the calls
        #: after them in item order are in turn.
        self.left_uncalled: set[tuple[BlueprintFunctionNode, ItemIndexes]] = set()

        # 4. Stopping, the item limit and checkpoints.
        #: The series that end the run when they are over the item limit, each as a node's path and its output, or as what
        #: gives it: those a loop runs over that a node this ``resume()`` may call returned, or runs per item of.
        self.limited_series: set[tuple[NodePath, str]] = set()
        for node in self.nodes:
            if node not in not_called:
                self.limited_series.update(
                    (node.node_path, output) for output in node.looped_outputs
                )
                self.limited_series.update(map(outcomes.blueprint.list_named, node.loops))
        self.limited_series &= outcomes.blueprint.lists_read_by_item
        #: When the host is handed a copy of the run. ``None`` when it asked for no checkpoints.
        self.checkpoints = checkpoints

        # 5. Telling a listener.
        #: Makes the events about each node. ``None`` when nobody listens.
        self.node_events = node_events
        #: Checks what a node emits, when the registry names an ``event_type``. ``None`` otherwise, and then each
        #: attempt gets ``dropped_events`` in place of a ``CallScope``.
        self.event_validator = outcomes.blueprint.event_validator
        #: The ``NodeEmitted`` of the registry's ``event_type``, so a value is written as its own type says. Pydantic
        #: makes the class once per type, and keeps it.
        self.emitted_as: type[NodeEmitted[Any]] | None = None
        if self.event_validator is not None:
            # a type known only at run time, which a type checker can't read as a type argument
            self.emitted_as = NodeEmitted[self.event_validator.event_type]  # type: ignore[name-defined]
        self.dropped_events = DroppedEvents()
        #: The ``NoneInput`` outcomes written by this scheduler: for each node, the input that got ``None`` in each
        #: call left out. ``_log_none_inputs`` logs them.
        self.none_inputs: defaultdict[BlueprintFunctionNode, list[str]] = defaultdict(list)
        #: How many ``Failed`` outcomes this scheduler wrote for each node. ``_log_failed_calls`` logs them.
        self.failed_calls: Counter[BlueprintFunctionNode] = Counter()

    def run(self) -> LastResume:
        """Calls every node that is ready, until nothing more can be called or ``end`` is called.

        Nothing more can be called when no call is ready and no attempt is on a thread. After ``end``, it still
        waits for the attempts on threads, and keeps their outcomes.

        Returns:
            ``None`` if it didn't stop early. Otherwise, how the run ended early, or ``"running"`` if the host took
            the run back.
        """
        try:
            self._check_item_limit()
            self._put_every_call_on_ready()
            while True:
                # Between two calls, so a call back from its thread or a timer that fell due is seen at once. It can
                # end the run, so stop is asked after it.
                self._take_news()
                if self.call_thread_busy and self.going:
                    self._wait_for_call_thread()
                    continue
                if self._stop_if_asked():
                    break
                # One step per turn, so stop is asked before each.
                if self.waiting_next:
                    self.waiting_next = False
                    self._make_waiting_call()
                elif self.ready:
                    position, item_indexes = heapq.heappop(self.ready)
                    self._start_if_ready(self.nodes[position], item_indexes)
                elif self._make_waiting_call():
                    pass
                elif self.changed:
                    self.changed = False
                    if not self._when_nothing_is_ready():
                        break
                else:
                    self._checkpoint_if_due()
                    self._wait(self.stop.timed_out_at)
            # Checkpoint now, since the process may die before the running attempts are back.
            if self.checkpoints is not None and self.running:
                self._checkpoint(self.checkpoints)
            # A call that returns within its ``attempt_timeout`` is never made again, so wait for its outcome. And wait
            # for a cancelled one to clean up.
            while self.running or self.on_loop:
                self._checkpoint_if_due()
                self._wait()
        finally:
            # Attempts are only left here when run ends by an exception. Each step runs even if another one raises.
            # A node's RunningCalls should only keep this run while an attempt of the node waits to start here.
            _each(list(self.running.values()), self._cancel_queued)
            _each(list(self.running.values()), self._close_scope)
            _each(list(self.waiting_to_start), lambda node: self._count_of(node).stop_waiting(self))
            if self.for_call_thread is not None:
                self.for_call_thread.put(None)
            if self.pool is not None:
                self.pool.shutdown(wait=False, cancel_futures=True)
        if self.node_events is not None:
            self.node_events.scheduler_ended()
        self._log_none_inputs()
        self._log_failed_calls()
        return self.stopped

    def end(self, stopped: EndedEarly | Literal["running"]) -> None:
        """Stops starting calls.

        The attempts that are waiting to start, or waiting to be retried, are dropped. ``run`` still waits for the
        attempts on threads and on the event loop, and keeps their outcomes. Those on the loop are cancelled when the
        run ends for good.

        Args:
            stopped: Why: how the run ends early, with its cause, or ``"running"`` when the host takes the run back.
        """
        self.stopped = stopped
        if stopped != "running" and stopped.for_good:
            self._cancel_tasks()
        for node, waiting in self.waiting_to_start.items():
            # This comes first. If it raises, the attempts are still waiting, so run's finally tells the node again.
            self._count_of(node).stop_waiting(self)
            for attempt in waiting:
                self._close_scope(attempt)
                self.running.pop((node, attempt.item_indexes), None)
            waiting.clear()
        self.waiting_to_start.clear()
        for timer in self.retries:
            self._close_scope(timer.attempt)
            self.running.pop((timer.attempt.node, timer.attempt.item_indexes), None)

    def _end_early(self, ending: EndedEarly) -> None:
        """Ends the run as ``ending``, for what a call did, unless the host asked the run to stop by then. Then it stops
        as the host asked, ``cancelled`` or handed back.

        So a run whose cancel is set never ends in a way a ``resume()`` goes on from. The run's own ``timeout`` doesn't
        count as asked: no node is told that it passed, so what a call did then stands.
        """
        self.end(self._host_asked() or ending)

    def _host_asked(self) -> EndedEarly | Literal["running"] | None:
        """Returns how the host has asked the run to stop: ``cancelled``, or ``"running"`` for a hand back.

        ``None`` when it hasn't, also once the run's own ``timeout`` has passed.
        """
        asked = self.stop()
        return asked if asked == "running" or (asked is not None and asked.for_good) else None

    @property
    def going(self) -> bool:
        """Whether calls are still being started, which is until ``end`` is called."""
        return self.stopped is None

    # -- 1. Choosing the next call --------------------------------------------------------------------------------

    def _put_every_call_on_ready(self) -> None:
        """Puts every call that has no outcome and isn't running on ``ready``.

        ``run`` does this once at the start. It is only done again for calls that were left untried because they
        were out of turn (job 3).
        """
        self.out_of_turn, self.recorded_since_last_pass = False, False
        for node in self.nodes:
            outcomes = self.outcomes.of(node.node_path)
            for item_indexes in self.outcomes.item_indexes(node.loops)[0]:
                if item_indexes not in outcomes and (node, item_indexes) not in self.running:
                    heapq.heappush(self.ready, (node.position, item_indexes))

    def _start_if_ready(self, node: BlueprintFunctionNode, item_indexes: ItemIndexes) -> None:
        """Tries one call: gets its arguments, and if it is ready, makes the call or records why it isn't made.

        For example, ``_start_if_ready(shout, (1,))`` does nothing while ``lines`` has no outcome. Once it has one,
        it calls ``shout(line="b", mark="!")`` and records ``Done({"result": "B!"})``.

        One of four things happens:

        - Nothing, if the call already has an outcome, is running, isn't ready, or is out of turn for an answer it
          could reuse.
        - If the call is skipped or left out, ``arguments_for`` returns that outcome, and it is recorded.
        - If an earlier run has an outcome for these arguments, that outcome is recorded, and the node isn't called.
          The call's fingerprint is taken here, once, to find that outcome, and the outcome the call gets keeps it.
        - Otherwise an ``_Attempt`` is made, and the outcome is recorded once the node has returned.

        A node this ``resume()`` never calls (``not_called``) goes the same way up to the last step, where the call is
        left untried instead. It is left untried in two more cases. A call that would fail before it is made would end
        the run. And a call for an item of a series over the item limit could make the run complete, by a reuse or a
        skip, where a plain ``resume()`` stops at the limit.

        Args:
            node: The node to call.
            item_indexes: Which call of the node.
        """
        if item_indexes in self.outcomes.of(node.node_path) or (node, item_indexes) in self.running:
            return
        may_call = node not in self.not_called
        if not may_call and self._in_series_over_item_limit(node, item_indexes):
            return
        try:
            arguments = self.outcomes.arguments_for(node, item_indexes)
        # An edge reads a field that the value it reads from doesn't have.
        except InvalidCallError as missing:
            if may_call:
                (problem,) = missing.problems
                self._write_outcome(node, item_indexes, self._failure(node, item_indexes, problem))
            return
        if arguments is NotReady.NOT_READY:
            return
        if not isinstance(arguments, dict):  # a Skipped or NoneInput outcome
            if isinstance(arguments, NoneInput):
                self.none_inputs[node].append(arguments.input)
            self._write_outcome(node, item_indexes, arguments)
            return
        # An estimate of a new run hashes no argument: the fingerprint is only for reusing here, and nothing can be.
        if not may_call and not self.reusable.any_for(node):
            return
        fingerprint = call_fingerprint(node, item_indexes, arguments, self.outcomes)
        if (
            previous := self.reusable.take(
                node, item_indexes, fingerprint, lambda: self._in_turn(node, item_indexes)
            )
        ) is not None:
            if previous is NotReady.NOT_ITS_TURN:
                self.out_of_turn = True
                return
            if self.node_events is not None:
                self.node_events.outcome_reused(node)
            self._write_outcome(node, item_indexes, previous)
        elif not may_call:
            self.left_uncalled.add((node, item_indexes))
        else:
            self._make_attempt(_Attempt(node, item_indexes, arguments, fingerprint, 0))

    def _write_outcome(
        self,
        node: BlueprintFunctionNode,
        item_indexes: ItemIndexes,
        outcome: Outcome | Problem,
        *,
        raised: BaseException | None = None,
    ) -> None:
        """One call is over. Writes its outcome into the run, and does what follows from it.

        For example, ``_write_outcome(lines, (), Done({"result": ["a", "b", "c"]}))`` writes the outcome of
        ``lines ()``, and puts ``shout (0,)``, ``shout (1,)`` and ``shout (2,)`` on ``ready``.

        What follows comes in this order: a checkpoint if one is due, the listener, the item limit check, and the
        downstream calls. The listener hears of every outcome written, so a reused one over the item limit still
        starts its node.

        A ``Problem`` instead of an outcome means the call failed. Then nothing is written, and the run ends as
        ``failed``. If the node's ``Policy`` says ``on_failure="skip"``, a ``Failed`` is written instead and the run goes
        on. But a failure once the run is ending, or once the host asked it to stop, is never written: the function may
        have raised because it was told to stop, so a later ``resume()`` makes the call again.

        Args:
            node: The node of the call.
            item_indexes: Which call of the node.
            outcome: The call's outcome, or the problem it failed with.
            raised: What the node's function raised, if it did. A run that fails with it keeps its traceback, as text.
        """
        # Only for speed: isinstance on a pydantic model costs four times as much, and no class derives from Problem.
        if type(outcome) is Problem:
            # asked once, so the run ends as the host asked by now, whatever it asks next
            asked = self._host_asked()
            if node.policy.on_failure == "fail" or not self.going or asked is not None:
                self._fail(node, outcome, raised, asked)
                return
            self.failed_calls[node] += 1
            cause = outcome.model_copy(update={"loc": ()})
            outcome = Failed(node.compiled_node.outputs_when_skipped, cause)
        self.outcomes.record(node, item_indexes, outcome)
        self.recorded_since_last_pass = self.changed = True
        if self.checkpoints is not None:
            self.checkpoints.owed = True
            self._checkpoint_if_due()
        if self.node_events is not None:
            self.node_events.outcome_recorded(node, item_indexes, outcome)
        if self._stop_if_over_item_limit(node, item_indexes, outcome):
            return
        if self.going and outcome.has_outputs:  # a call that reads a waiting outcome isn't ready
            self._make_downstream_ready(node, item_indexes)

    def _fail(
        self,
        node: BlueprintFunctionNode,
        cause: Problem,
        raised: BaseException | None,
        asked: EndedEarly | Literal["running"] | None,
    ) -> None:
        """A call of ``node`` failed, by raising or by running past its ``attempt_timeout``, and gets no outcome.

        The first failure ends the run as ``failed``, unless the host asked it to stop by then. Then it stops as the host
        asked, as ``_end_early`` says. How a run ended stands, so a failure after it changes nothing.

        The listener hears of the failure that ends the run, and of every one in a run being handed back, since nothing
        else says that those happened.

        Args:
            node: The node whose call failed.
            cause: The problem it failed with.
            raised: What its function raised, if it did.
            asked: How the host asked the run to stop by now, as ``_host_asked`` returns it.
        """
        if self.going:
            self.end(asked or EndedEarly.by_failure(cause, raised))
        elif self.stopped != "running":
            return
        if self.node_events is not None:
            self.node_events.call_failed(node, cause)

    def _make_downstream_ready(
        self, node: BlueprintFunctionNode, item_indexes: ItemIndexes
    ) -> None:
        """Puts the calls that read the outcome of ``node`` for ``item_indexes`` on ``ready``, or on ``collectors``.

        Some examples. After ``shout (1,)``, the downstream node ``join`` collects every call of ``shout``, so
        ``(join, ())`` goes on ``collectors``. After ``lines ()``, ``shout`` is one loop deeper, so every call of
        ``shout`` goes on ``ready``. A downstream node inside the same loops has one call with the same item
        indexes, and that call goes on ``ready``.
        """
        depth = len(item_indexes)
        for downstream, shared_indexes in node.downstream:
            if shared_indexes < depth:
                self.collectors.add((downstream, item_indexes[:shared_indexes]))
            else:
                for downstream_indexes in self.outcomes.item_indexes(
                    downstream.loops, item_indexes
                )[0]:
                    heapq.heappush(self.ready, (downstream.position, downstream_indexes))

    def _when_nothing_is_ready(self) -> bool:
        """Called when ``ready`` is empty and no waiting call can be made. Finds more to try.

        It says whether ``run`` goes on.

        It goes through these steps in order:

        1. Put on ``ready`` the collecting calls that no running call is upstream of. If there is one, go on.
        2. Tell the listener, which works out which nodes are complete.
        3. If a call is running, go on. ``run`` waits for it.
        4. If a call was left untried because it was out of turn (job 3), put every call on ``ready`` again and go
           on. This is only done if an outcome was recorded since the last time. Otherwise trying again would find
           the same.

        Returns:
            False when nothing more can be called in this ``resume()``.
        """
        if self.collectors and self._release_collectors():
            self.changed = True
            return True
        if self.node_events is not None:
            self.node_events.nothing_is_ready(self.running)
        if self.running:
            return True
        if self.out_of_turn and self.recorded_since_last_pass:
            self._put_every_call_on_ready()
            self.changed = True
            return True
        return False

    def _release_collectors(self) -> bool:
        """Puts on ``ready`` the collecting calls that no running call is upstream of.

        For example, ``(join, ())`` is in ``collectors`` after the first ``shout`` is recorded. It stays there while
        another call of ``shout`` is running. Once none is, ``join ()`` goes on ``ready``.

        Returns:
            Whether any call was put on ``ready``.
        """
        running = list(self.running)
        released = False
        for node, item_indexes in list(self.collectors):
            upstream, depth = all_upstream(node), len(item_indexes)
            if not any(
                running_node in upstream and running_indexes[:depth] == item_indexes
                for running_node, running_indexes in running
            ):
                self.collectors.discard((node, item_indexes))
                released = True
                for call_indexes in self.outcomes.item_indexes(node.loops, item_indexes)[0]:
                    heapq.heappush(self.ready, (node.position, call_indexes))
        return released

    # -- 2. Threads, retries and timeouts -------------------------------------------------------------------------

    def _make_attempt(self, attempt: _Attempt) -> None:
        """Makes the first attempt at a call that is ready.

        The attempt joins the node's attempts that wait to start. The first of them starts at once if fewer than
        ``most_at_once`` calls of the node are running.
        """
        self._add_to_waiting(attempt)
        self.waiting_next = self._start_waiting_calls(attempt.node)

    def _add_to_waiting(self, attempt: _Attempt) -> None:
        """Adds ``attempt`` to its node's attempts that wait to start, unless ``end`` was called.

        Every attempt joins here. ``end`` drops the attempts that wait, so nothing would start one that joined after
        it, and ``run`` would wait for it forever.
        """
        if self.going:
            attempt.waiting_since = time.monotonic()
            if attempt.node.policy.attempt_timeout is not None:
                self.wait_ends_at = min(
                    self.wait_ends_at, attempt.waiting_since + attempt.node.policy.attempt_timeout
                )
            self.running[(attempt.node, attempt.item_indexes)] = attempt
            self.waiting_to_start.setdefault(attempt.node, deque()).append(attempt)

    def _make_waiting_call(self) -> bool:
        """Makes one of the calls that wait for the call thread, if one can start now.

        Returns:
            Whether a call was made.
        """
        return any(
            self._start_waiting_calls(node)
            for node in list(self.waiting_to_start)
            if not node.threaded
        )

    def _start_waiting_calls(self, node: BlueprintFunctionNode) -> bool:
        """Starts the attempts of ``node`` that are waiting to start, while fewer than ``most_at_once`` calls of the
        node are running. First in, first out.

        ``stop`` is asked before each attempt, just as before each call, and the run ends if it says to stop.

        An attempt of an ``async def`` node goes to the event loop. Of the others, one of a node that is called on
        threads goes to a pool thread. If the node has an ``attempt_timeout``, the attempt gets its deadline timer here.
        Any other attempt goes to the call thread: in a stream it is handed to the helper thread, and otherwise it is
        made right here. Only one made in turn is started per call of this method, so the run loop takes in what came
        back and fell due before the next. If other runs are waiting
        for the node, the ones that were parked (waiting for news) get to ask before this run asks again. While no
        attempt can start, the node's ``RunningCalls`` keeps hold of this run, so it can ``wake`` it.

        Each attempt that ``try_start`` counted in is counted out exactly once (``counted``), however it ends:

        - by ``_make_call``, on whatever thread, or ``_task_over``, on the event loop, when the function returns or
          raises;
        - by whoever cancels it (``_cancel_queued``), if it is still queued for a thread when its deadline passes
          or ``run`` ends;
        - or here, if it can't be handed over.

        Returns:
            Whether an attempt made in turn was started.
        """
        waiting, policy, running_calls = (
            self.waiting_to_start.get(node),
            node.policy,
            self._count_of(node),
        )
        while waiting and not self._stop_if_asked():
            attempt = waiting[0]
            # The attempt given up before it has returned after all. ``_call_returned`` takes it, and comes back here.
            if attempt.after is not None and attempt.after.returned_at is not None:
                break
            if not running_calls.try_start(attempt, node.most_at_once, self):
                break
            # nothing is called between try_start and the try, so nothing can raise before it
            self.counted[attempt] = running_calls
            try:
                waiting.popleft()
                # to the back, or gone if no attempt is left
                del self.waiting_to_start[node]
                if waiting:
                    self.waiting_to_start[node] = waiting
                if attempt.after is not None:
                    self._ignore(attempt.after)
                    attempt.after = None
                if self.node_events is not None:
                    self.node_events.call_starts(node)
                attempt.scope = self._scope_of(attempt)
                if node.is_async:
                    self._start_on_loop(attempt)
                    if not node.threaded:
                        self.call_thread_busy = True
                        return True
                elif not node.threaded:
                    if self.node_events is not None:
                        self._hand_to_call_thread(attempt)
                    else:
                        self._call_returned(self._make_call(attempt))
                    return True
                else:
                    if self.pool is None:
                        self.pool = ThreadPoolExecutor(self.threads, "conductor")
                    # a copy for each attempt, since two threads can't run in one context at once
                    attempt.future = self.pool.submit(
                        self.variables.copy().run, self._on_thread, attempt
                    )
            except BaseException:
                self._count_out(attempt)
                raise
            if policy.attempt_timeout is not None:
                attempt.deadline = self._set_timer(policy.attempt_timeout, "deadline", attempt)
        return False

    def _scope_of(self, attempt: _Attempt) -> CallScope | DroppedEvents:
        """Returns where the values go that the function of ``attempt`` emits: each is checked, and then handed to the
        listener, if there is one."""
        if self.event_validator is None or self.emitted_as is None:
            return self.dropped_events
        if self.node_events is None:
            return CallScope(self.event_validator, lambda event: None)
        return CallScope(
            self.event_validator,
            functools.partial(
                self.node_events.call_emitted,
                self.emitted_as,
                attempt.node,
                outcome_loc(attempt.node, attempt.item_indexes),
            ),
        )

    def _end_if_waiting_too_long(self) -> None:
        """Ends the run as ``failed`` if a call has waited too long for a place (``_waits_until``).

        It does whatever the node's ``Policy`` says. The call never began, so it didn't fail at its work, and it isn't
        skipped. Nor is it, or any other that waits, lost: none has an outcome, so a later ``resume()`` makes them.

        The nodes with waiting calls may be many, so they are only looked at from ``wait_ends_at`` on.
        """
        now = time.monotonic()
        if now < self.wait_ends_at:
            return
        self.wait_ends_at = math.inf
        for node, waiting in self.waiting_to_start.items():
            waits_until = self._waits_until(node, now)
            if waits_until <= now:
                first = waiting[0]
                # the run ends for this call, so what its earlier attempt still returns is too late
                if first.after is not None:
                    self._ignore(first.after)
                self._fail(node, self._timeout(first), None, self._host_asked())
                return
            self.wait_ends_at = min(self.wait_ends_at, waits_until)

    def _waits_until(self, node: BlueprintFunctionNode, now: float) -> float:
        """Returns the earliest ``time.monotonic()`` at which the first call of ``node`` that waits for a place can have
        waited too long.

        That is ``attempt_timeout`` seconds after every attempt that holds a place has passed its own
        ``attempt_timeout``, or after the call began to wait, if that was later. Any attempt that starts or returns only
        makes it later, so a wait behind attempts that are still wanted never ends this way. While a place is free, it is
        at least ``attempt_timeout`` from ``now``. It is ``inf`` for a node that sets no ``attempt_timeout`` or no
        ``concurrency``.

        It goes by when the attempts started, not by whether their runs gave up on them. A run that ended, or is busy
        with a call of its own, gives up on nothing.
        """
        attempt_timeout, concurrency = node.policy.attempt_timeout, node.policy.concurrency
        if attempt_timeout is None or concurrency is None:
            return math.inf
        full_since = self._count_of(node).full_since(concurrency)
        if full_since is None:
            return now + attempt_timeout
        waiting_since = self.waiting_to_start[node][0].waiting_since
        return max(full_since + attempt_timeout, waiting_since) + attempt_timeout

    def _start_on_loop(self, attempt: _Attempt) -> None:
        """Starts ``attempt`` as a task on the event loop, in a copy of the context variables."""
        assert self.loop_calls is not None, "a run that may call an async def node has a loop"
        self.on_loop.add(attempt)
        attempt.loop_call = self.loop_calls.start(
            functools.partial(self._make_async_call, attempt),
            functools.partial(self._task_over, attempt),
            self.variables,
        )

    async def _make_async_call(
        self, attempt: _Attempt
    ) -> tuple[_Attempt, Any, BaseException | Problem | None] | BaseException:
        """Runs as a task on the event loop. Calls the node for ``attempt``, and returns what goes on ``returned``.

        That is what ``_make_call`` returns, or what it would raise: a ``SystemExit`` raised in a task would end the
        host's loop, so it is raised on the scheduler's thread instead.

        Raises:
            CancelledError: The task was cancelled (``async_call``).
        """
        attempt.counted_to = time.monotonic()
        # What came back isn't kept in a local, for the reason ``_on_thread`` gives.
        try:
            return (
                attempt,
                *await async_call(attempt.node, attempt.arguments, self.context, attempt.scope),
            )
        except (CancelledError, GeneratorExit):
            raise
        except BaseException as raised:  # noqa: BLE001  the scheduler raises it
            return raised

    def _task_over(self, attempt: _Attempt, task: Task[Any] | None) -> None:
        """Runs on the event loop. The task of ``attempt`` is done, or with ``None``, it was cancelled and takes too long
        to clean up. Puts what came back on ``returned``.

        A task given up on goes on counting towards its node's ``concurrency`` until it is done, as a call given up on a
        thread does.
        """
        if task is None:
            LOGGER.warning(
                "a call of %s was cancelled and still runs %s seconds later; the run goes on without it",
                place_text(attempt.node.node_path),
                SECONDS_TO_CLEAN_UP,
            )
        else:
            self._count_out(attempt)
        if attempt.returned_at is not None:  # told of already, as given up on
            return
        attempt.returned_at = time.monotonic()
        if task is None or task.cancelled():
            attempt.cancelled = True
            self.returned.put((attempt, None, CancelledError()))
        else:
            self.returned.put(task.result())

    def _cancel_tasks(self) -> None:
        """Cancels every call on the event loop. Each still comes back, once it has cleaned up."""
        for attempt in self.on_loop:
            self._cancel_task(attempt)

    def _cancel_task(self, attempt: _Attempt) -> None:
        """Cancels ``attempt`` if it runs on the event loop."""
        if attempt.loop_call is not None:
            attempt.loop_call.cancel()

    def _look_after_tasks(self) -> None:
        """Asks what a call on the event loop can't tell, while one is out: whether the host asked the run to stop, and
        whether the loop is still there.

        A cancel ends the calls on the loop, also in a run that is handed back, or has stopped already and only waits for
        them. A loop that closed takes its calls with it, and they never come back. So each is taken as cancelled here.
        """
        assert self.loop_calls is not None, "a call is on it"
        if self.going and (asked := self._host_asked()) is not None:
            self.end(asked)
        if self.stop.cancels_calls:
            self._cancel_tasks()
        if self.loop_calls.loop.is_closed():
            for attempt in list(self.on_loop):
                self._count_out(attempt)
                attempt.cancelled = True
                self._call_returned((attempt, None, CancelledError()))

    def _hand_to_call_thread(self, attempt: _Attempt) -> None:
        """Hands ``attempt`` to the helper thread that makes a stream's calls one at a time, and starts the thread for
        the first of them.

        It is a daemon thread, as the stream's own is: a process that exits doesn't wait for the call it is making.
        """
        if self.for_call_thread is None:
            self.for_call_thread = SimpleQueue()
            Thread(
                target=contextvars.copy_context().run,
                args=(self._make_calls, self.for_call_thread),
                name="conductor-calls",
                daemon=True,
            ).start()
        self.call_thread_busy = True
        self.for_call_thread.put(attempt)

    def _make_calls(self, attempts: SimpleQueue[_Attempt | None]) -> None:
        """Runs on the helper thread. Makes each of ``attempts`` as it comes, until it gets ``None``."""
        while (attempt := attempts.get()) is not None:
            self._on_thread(attempt)
            # so the call's arguments aren't kept until the next attempt comes
            del attempt

    def _cancel_queued(self, attempt: _Attempt) -> None:
        """Takes ``attempt`` off the pool's queue if no thread has started it yet, and counts it out, since it will
        never run."""
        if attempt.future is not None and attempt.future.cancel():
            self._count_out(attempt)

    def _close_scope(self, attempt: _Attempt) -> None:
        """Closes the scope of ``attempt``, if it has one, so nothing its function emits from now on counts. A retry
        that hasn't begun has none, and closes that of the attempt given up before it."""
        for each in (attempt, attempt.after):
            if each is not None and each.scope is not None:
                each.scope.close()

    def _ignore(self, attempt: _Attempt) -> None:
        """Drops what the function of ``attempt``, which was given up, emits and returns from now on.

        That is so once the call's next attempt begins, and once the call has failed.
        """
        attempt.ignored = True
        self._close_scope(attempt)

    def _count_out(self, attempt: _Attempt, give_parked_runs_a_turn: bool = False) -> None:
        """Counts ``attempt`` out of its node's running calls, unless that was done already.

        It is for an attempt that is over, or will never run. ``RunningCalls.finish`` says what
        ``give_parked_runs_a_turn`` does.
        """
        if (running_calls := self.counted.pop(attempt, None)) is not None:
            running_calls.finish(attempt, give_parked_runs_a_turn)

    def _stop_if_asked(self) -> bool:
        """Asks ``stop`` whether to stop starting calls, and if it says so, ends the run here.

        Once a stop is seen, it holds. ``cancel`` and ``hand_back`` are the host's events, and the host may clear
        them again. If the stop were taken back, an attempt that was left waiting to start would wait forever.

        ``stop`` isn't asked once the run has ended, so the first reason to stop is the one that counts. A cancel
        set after a call failed, or after a series went over the item limit, leaves the run ``failed`` or
        ``stopped``. But a call that fails, or goes over the item limit, while a cancel or a hand back is set ends the
        run as the host asked (``_end_early``).

        Returns:
            Whether the run has ended.
        """
        if self.going and (stopped := self.stop()) is not None:
            self.end(stopped)
        return not self.going

    def wake(self) -> None:
        """Puts ``None`` on ``returned``, to tell this run that a call ended of a node whose attempts wait here.

        The call may be in this run or another. The node's ``RunningCalls`` calls this, from any thread.
        """
        self.returned.put(None)

    def _start_on_threads(self) -> None:
        """Starts the waiting attempts that can start on a pool thread now. One for the call thread is made by the run
        loop, in its turn (``_make_waiting_call``)."""
        for node in list(self.waiting_to_start):
            if node.threaded:
                self._start_waiting_calls(node)

    def _count_of(self, node: BlueprintFunctionNode) -> RunningCalls:
        """Returns what counts the running calls of ``node``.

        If the node's policy sets ``concurrency``, that's its definition's ``RunningCalls``, shared by every run in
        the process. Otherwise it is this run's own count, for this place in the graph.
        """
        shared = shared_running_calls(node.compiled_node.definition)
        return self.counted_in_this_run[node] if shared is None else shared

    def _attempt_over(
        self, attempt: _Attempt, outputs: Any, error: BaseException | Problem | None
    ) -> None:
        """``attempt`` is over. Records its outcome, unless it is retried.

        A retried one records nothing, but a checkpoint may have fallen due while it ran.

        The attempt is still the call's attempt in ``running``.
        """
        node, item_indexes = attempt.node, attempt.item_indexes
        if self._retry(attempt, error):
            self._checkpoint_if_due()
        else:
            del self.running[(node, item_indexes)]
            raised = None if isinstance(error, Problem) else error
            self._write_outcome(
                node, item_indexes, self._outcome(attempt, outputs, error), raised=raised
            )

    def _make_call(self, attempt: _Attempt) -> tuple[_Attempt, Any, BaseException | Problem | None]:
        """Calls the node for ``attempt``, counts the call out, and returns the attempt with what ``call`` returned.

        It runs on whatever thread the call is made on. ``call`` returns a node's own exception. But ``call`` itself
        can raise, with a ``SystemExit`` say, or a bug in a type's own validation, and so does this.
        """
        attempt.counted_to = time.monotonic()
        try:
            return (attempt, *call(attempt.node, attempt.arguments, self.context, attempt.scope))
        except BaseException:
            # This ends the run, on a Ctrl-C say, so it doesn't wait for another run to take its turn.
            self._count_out(attempt)
            raise
        finally:
            attempt.returned_at = time.monotonic()
            if not attempt.node.threaded:
                self.variables = contextvars.copy_context()
            self._count_out(attempt, give_parked_runs_a_turn=not attempt.node.threaded)

    def _on_thread(self, attempt: _Attempt) -> None:
        """Runs on a pool thread or on a stream's helper thread. Makes the call, and puts what came back on
        ``returned``.

        What ``_make_call`` raises is put there as it is, and ``_returned`` raises it on the scheduler's thread, just
        as it would be raised for a call made there. Otherwise the scheduler would wait for the attempt forever.

        The call is counted out before anything is put on ``returned``. So when the scheduler reads what came back,
        the node's next waiting attempt can start.
        """
        # What came back isn't kept in a local. An exception in a local of this frame makes a reference cycle through
        # its traceback. That keeps the call's frames and their values alive until the garbage collector runs.
        try:
            self.returned.put(self._make_call(attempt))
        except BaseException as raised:  # noqa: BLE001  the scheduler raises it
            self.returned.put(raised)

    def _wait_for_call_thread(self) -> None:
        """Waits for the call on a stream's helper thread, after telling the host what it can hear by now.

        That's a checkpoint, if one is due, and the nodes that are complete. The run loop calls it again until the
        call is back.
        """
        assert self.node_events is not None, "only a stream has a call thread to wait for"
        self._checkpoint_if_due()
        self.node_events.call_waited_for(
            itertools.chain(
                self.running,
                self.collectors,
                ((self.nodes[position], indexes) for position, indexes in self.ready),
            )
        )
        self._wait(self.node_events.check_at)

    def _wait(self, until: float = math.inf) -> None:
        """Waits until something comes on ``returned``, such as an attempt back from its thread, or something is due.

        Due is a timer, a checkpoint, or what the caller does at ``until``, a ``time.monotonic()``. Then it takes in
        everything that came meanwhile (``_take_news``).
        """
        due = min(
            [
                until,
                self.wait_ends_at,
                self._checkpoint_due_at(),
                *(timers[0].when for timers in (self.deadlines, self.retries) if timers),
            ]
        )
        timeout = min(due - time.monotonic(), self.longest_wait)
        try:
            self.parked = not self.call_thread_busy
            try:
                try:
                    # A CPython 3.12 bug (every release; 3.13 rewrote the method in python/cpython#114161):
                    # get(timeout=) on an empty SimpleQueue that is new, or has just given an item, can wait
                    # forever. If the timeout runs out during its first look, its next look waits with no limit.
                    # So the first look is made here without waiting, and get(timeout=) after it returns in time.
                    returned = self.returned.get(block=False)
                except Empty:
                    if timeout <= 0:
                        raise
                    returned = self.returned.get(timeout=timeout)
            finally:
                self.parked = False
        except Empty:
            pass
        else:
            try:
                self._returned(returned)
            finally:
                del returned  # an exception raised there keeps this frame
        self._take_news()
        if self.on_loop:
            self._look_after_tasks()

    def _take_news(self) -> None:
        """Takes in, without waiting, every attempt that is back from its thread by now, then every timer that is due.

        It makes no call on the call thread, and leaves what comes back meanwhile for the next turn. So the
        run loop soon gets on to the ready calls.

        The attempts come first. One that came back before its deadline is then out of ``running``, so its deadline
        timer finds nothing to time out, however late the scheduler sees it. One that came back after its deadline
        is timed out by ``_call_returned``.
        """
        for _ in range(self.returned.qsize()):
            self._returned(self.returned.get(block=False))
        now = time.monotonic()
        for timers in (self.deadlines, self.retries):
            while timers and timers[0].when <= now:
                self._due(heapq.heappop(timers))
        self._end_if_waiting_too_long()

    def _returned(
        self, returned: tuple[_Attempt, Any, BaseException | Problem | None] | BaseException | None
    ) -> None:
        """Handles one thing from ``returned``: ``None`` for a call that ended of a node whose attempts wait here,
        an attempt that is back, or what ``call`` raised on a thread, which is raised here."""
        if returned is None:
            self._start_on_threads()
            return
        # busy with other news, so a run that woke it doesn't wait for its turn
        for node in list(self.waiting_to_start):
            self._count_of(node).turned_away(self)
        if isinstance(returned, BaseException):
            try:
                raise returned
            finally:
                del returned  # the exception keeps this frame
        self._call_returned(returned)

    def _call_returned(
        self, returned: tuple[_Attempt, Any, BaseException | Problem | None]
    ) -> None:
        """An attempt's function is over. Starts the node's next waiting attempt if the node is called on pool threads,
        then retries this one or records its outcome.

        Its deadline timer, if it has one, is taken off the timers, so the timer doesn't keep the attempt and its
        arguments until it falls due. An attempt that came back after its deadline, while the scheduler was busy
        with a call of its own, is timed out first, as its deadline timer would have done in time.

        An attempt that was given up still gives the call its outcome if its function returned without an error, its
        retry hasn't begun and the call hasn't failed. The retry is then dropped, unless ``end`` has dropped it already.
        Anything else a given-up attempt gives is ignored.

        An attempt that comes back cancelled gives its call no outcome. If nobody asked the run to stop, the event loop
        is shutting down, and the run ends ``cancelled``.
        """
        attempt, outputs, error = returned
        node, call = attempt.node, (attempt.node, attempt.item_indexes)
        self.on_loop.discard(attempt)
        if attempt.cancelled and self.running.get(call) is attempt:
            del self.running[call]
            self._count_time(attempt)
            if self.going:
                self._end_early(EndedEarly(status="cancelled", cause=run_problems.run_cancelled()))
        if (deadline := attempt.deadline) is not None:
            self._drop_timer(deadline)
            if (
                attempt.returned_at is not None
                and attempt.returned_at > deadline.when
                and self.running.get(call) is attempt
            ):
                self._time_out(attempt)
        retry = self.running.get(call)
        if retry is not None and retry.after is attempt:
            retry.after = None
            if error is None:
                self._drop_retry(retry)
                self.running[call] = attempt
        if node.threaded:
            self._start_waiting_calls(node)
        else:  # the run loop makes the next one, in its turn
            self.call_thread_busy = False
        if self.running.get(call) is attempt:
            self._count_time(attempt)
            self._attempt_over(attempt, outputs, error)
        elif error is None and not attempt.ignored:  # given up, and ``end`` dropped its retry
            self._count_time(attempt)
            self._write_outcome(node, attempt.item_indexes, self._outcome(attempt, outputs, None))

    def _count_time(self, attempt: _Attempt) -> None:
        """Tells the listener how long the function of ``attempt`` has run since it began, or since this was last
        called for it.

        It is called when the attempt is given up, and when what its function gave is used. So an attempt given up
        whose function still returns in time counts in full, and one that goes on for nothing counts until it was
        given up.
        """
        if self.node_events is None or attempt.counted_to is None:
            return
        until = time.monotonic() if attempt.returned_at is None else attempt.returned_at
        self.node_events.call_took(attempt.node, until - attempt.counted_to)
        attempt.counted_to = until

    def _retry(self, attempt: _Attempt, error: BaseException | Problem | None) -> bool:
        """Sets a timer to make the call again, if ``attempt`` failed and its node's ``Policy`` retries the error.

        The rules for which errors are retried are in the reference: ``python -m conductor.about
        retries-and-timeouts``.

        Returns:
            Whether the call will be made again. If not, the caller records the outcome of ``attempt``.
        """
        if error is None or isinstance(error, Problem):
            return False
        if not isinstance(error, ExternalError) and (
            isinstance(error, _NEVER_RETRIED) or not isinstance(error, attempt.node.policy.retry_on)
        ):
            return False
        return self._make_again(attempt, error)

    def _make_again(self, attempt: _Attempt, error: BaseException | Problem) -> bool:
        """Sets a timer to make the call of ``attempt`` again, if its node has retries left and the run goes on.

        The delay is ``retry_delay`` seconds, doubled for each attempt before this one, or the ``retry_after`` of an
        ``ExternalError`` that has one. It is never longer than ``LONGEST_WAIT``.

        Args:
            attempt: The attempt that failed.
            error: Why: what its function raised, or the problem ``timeout`` when it was given up.

        Returns:
            Whether the call will be made again.
        """
        node, item_indexes, policy = attempt.node, attempt.item_indexes, attempt.node.policy
        if attempt.number >= policy.retries or not self.going:
            return False
        delay = (
            None if isinstance(error, Problem) else seconds_to_wait(error, self.wrong_retry_after)
        )
        if delay is None:
            # 2.0 ** 1024 is past what a float holds. A product past it is inf, which the cap below brings down.
            delay = policy.retry_delay * 2.0 ** min(attempt.number, 1023)
        delay = min(delay, LONGEST_WAIT)
        retry = _Attempt(
            node, item_indexes, attempt.arguments, attempt.fingerprint, attempt.number + 1
        )
        if isinstance(error, Problem):  # given up, so its function may still return
            retry.after = attempt
        self.running[(node, item_indexes)] = retry
        self._set_timer(delay, "retry", retry)
        # Made with or without a listener, since making it logs the error.
        failure = self._failure(node, item_indexes, error, retry=(retry, delay))
        if self.node_events is not None:
            self.node_events.call_retries(node, attempt.number + 1, delay, failure)
        return True

    def _drop_retry(self, retry: _Attempt) -> None:
        """Takes ``retry``, which hasn't begun, off the timers or out of its node's attempts that wait to start."""
        for timer in self.retries:
            if timer.attempt is retry:
                self._drop_timer(timer)
                return
        waiting = self.waiting_to_start[retry.node]
        waiting.remove(retry)
        if not waiting:
            del self.waiting_to_start[retry.node]
            self._count_of(retry.node).stop_waiting(self)

    def _set_timer(
        self, seconds: float, kind: Literal["retry", "deadline"], attempt: _Attempt
    ) -> _Timer:
        """Sets a timer that is due ``seconds`` from now, and returns it.

        A ``"retry"`` timer makes ``attempt`` when it is due. A ``"deadline"`` timer is for the ``attempt_timeout``
        of ``attempt``, which starts on a thread now.
        """
        timer = _Timer(time.monotonic() + seconds, next(self.timer_order), kind, attempt)
        heapq.heappush(self._timers_of(timer), timer)
        return timer

    def _timers_of(self, timer: _Timer) -> list[_Timer]:
        """Returns the heap ``timer`` belongs in."""
        return self.deadlines if timer.kind == "deadline" else self.retries

    def _drop_timer(self, timer: _Timer) -> None:
        """Takes ``timer`` off the timers, if it is still there. Timers sort by ``when`` and ``order``, and no two
        have the same ``order``, so the one taken off is this one."""
        timers = self._timers_of(timer)
        if timer in timers:
            timers.remove(timer)
            heapq.heapify(timers)

    def _due(self, timer: _Timer) -> None:
        """Handles a timer that is due.

        For a retry, the attempt joins the node's attempts that wait to start. For a deadline, if the attempt is still
        on its thread, it is given up (``_time_out``). An attempt whose function returned by then is left alone: it is on
        its way back, and ``_call_returned`` takes it.
        """
        attempt = timer.attempt
        if timer.kind == "retry":
            self._add_to_waiting(attempt)
            if attempt.node.threaded:
                self._start_waiting_calls(attempt.node)
        elif attempt.returned_at is None or attempt.returned_at > timer.when:
            self._time_out(attempt)

    def _time_out(self, attempt: _Attempt) -> None:
        """The ``attempt_timeout`` of ``attempt`` has run out. If the attempt is still the call's, it is given up: the
        call is made again if its node has retries left, and fails with the problem ``timeout`` if not.

        A task on the event loop is cancelled. On a thread its function may run on, since nothing can stop it. So the
        pool is let go: what runs or is queued there
        goes on, and the next attempt to start makes a pool with every thread free. The attempt goes on counting
        towards its node's ``concurrency``. A node that sets none has no limit to keep, so there it is
        counted out, and the retry can start beside it.
        """
        node, item_indexes = attempt.node, attempt.item_indexes
        if self.running.get((node, item_indexes)) is not attempt:
            return
        self._cancel_queued(attempt)
        self._cancel_task(attempt)
        self._count_time(attempt)
        if node.policy.concurrency is None:
            self._count_out(attempt)
        if self.pool is not None and attempt.future is not None:
            self.pool.shutdown(wait=False)
            self.pool = None
        if self._make_again(attempt, self._timeout(attempt)):
            self._checkpoint_if_due()
            return
        del self.running[(node, item_indexes)]
        # before NodeFailed, so the thread given up on adds no event after it
        self._ignore(attempt)
        self._write_outcome(node, item_indexes, self._timeout(attempt))

    def _timeout(self, attempt: _Attempt) -> Problem:
        """Returns the problem ``timeout`` for the call of ``attempt``."""
        seconds = attempt.node.policy.attempt_timeout
        assert seconds is not None, "only a node with an attempt_timeout has a call that times out"
        return run_problems.timeout(
            *outcome_loc(attempt.node, attempt.item_indexes), seconds=seconds
        )

    def _outcome(
        self, attempt: _Attempt, outputs: Any, error: BaseException | Problem | None
    ) -> Outcome | Problem:
        """Returns a call's outcome, made from what ``call`` returned for ``attempt``.

        That's ``Done`` with the outputs, or ``Unanswered`` with what the ``Ask`` said if the function raised one,
        each with the call's fingerprint, or else the problem the call failed with.

        A person who is asked is shown the call's arguments, as JSON. So arguments that can't be turned into JSON
        are a problem. So is an ``Ask`` that doesn't fit the node's outputs.
        """
        node, item_indexes = attempt.node, attempt.item_indexes
        if error is None:
            return Done(outputs, fingerprint=attempt.fingerprint)
        if isinstance(error, Ask):
            try:
                # a person is shown the call's arguments with the question (run.waiting)
                jsonable(attempt.arguments, outcome_loc(node, item_indexes))
                said = node.compiled_node.ask_validator(error)
            # an Ask the validator refused, or arguments with no JSON form
            except (InvalidCallError, RunError) as refused:
                (problem,) = refused.problems
                return self._failure(node, item_indexes, problem)
            return Unanswered(error.prompt, *said, fingerprint=attempt.fingerprint)
        return self._failure(node, item_indexes, error)

    def _failure(
        self,
        node: BlueprintFunctionNode,
        item_indexes: ItemIndexes,
        error: BaseException | Problem,
        retry: tuple[_Attempt, float] | None = None,
    ) -> Problem:
        """Returns the problem a call failed with, with the call's loc.

        A validator's problem is kept as it is. An exception is reported by ``author_code_problem``: the problem a
        ``NodeError`` carries is kept, and any other exception is written to the log, with its traceback. That
        includes an ``InvalidCallError`` the function let escape. The problem then only names the exception's class.
        It is ``external_failed`` for a class in the node's ``retry_on``, and ``execution_failed`` for anything else.

        Args:
            node: The node whose call failed.
            item_indexes: The call's item indexes.
            error: What the call raised, or the problem it failed with.
            retry: For an attempt that is retried, the attempt made next and the seconds until it is due. The
                exception is then logged as a warning that counts the attempts, since the call may still succeed;
                else as an error. The warning says only what is known when it is written: the run may end before
                the next attempt is due.
        """
        loc = outcome_loc(node, item_indexes)
        if isinstance(error, Problem):
            return error.model_copy(update={"loc": loc})
        kind = (
            run_problems.external_failed
            if isinstance(error, node.policy.retry_on)
            else run_problems.execution_failed
        )
        where = place_text(loc)
        if retry is None:
            problem = author_code_problem(error, "node %r failed", where, raised=kind)
        else:
            next_attempt, due_in = retry
            problem = author_code_problem(
                error,
                "node %r failed on attempt %d of %d; the next attempt is due in %s seconds",
                where,
                next_attempt.number,
                node.policy.retries + 1,
                due_in,
                raised=kind,
                log_level=logging.WARNING,
            )
        return problem.model_copy(update={"loc": loc})

    # -- 3. Reusing in item order ---------------------------------------------------------------------------------

    def _in_turn(self, node: BlueprintFunctionNode, item_indexes: ItemIndexes) -> bool:
        """Whether every call of ``node`` that comes before ``item_indexes`` in item order has been tried.

        Say the earlier run has one answer for ``approve(line="a")``, and this run has the line ``"a"`` at ``(0,)``
        and at ``(2,)``. The answer belongs to ``approve (0,)``. If ``approve (2,)`` is tried first, because its
        upstream call came back from a thread first, it isn't in turn, and takes nothing.

        A call counts as tried when it has an outcome, is running, or found nothing to reuse and may not be called
        (``left_uncalled``). A call that isn't ready, because an upstream call waits for a person, isn't tried in this
        ``resume()``. So no call after it is in turn, and the run waits for that person too. Nor is a call for an item
        of a series over the item limit tried, so the calls after it leave it the answer it may reuse.

        No call is in turn either while a series the node loops over is still to come, since an earlier call may be
        inside it. With two pages, say, page 1's lines wait until page 0's lines are known.
        """
        turn = self.item_orders.get(node)
        if turn is None:
            order, every_call_known = self.outcomes.item_indexes(node.loops)
            if not every_call_known:
                return False
            turn = self.item_orders[node] = _ItemOrder(
                order, {indexes: position for position, indexes in enumerate(order)}
            )
        order, outcomes, reached = turn.order, self.outcomes.of(node.node_path), turn.reached
        while reached < len(order):
            next_indexes = order[reached]
            if not (
                next_indexes in outcomes
                or (node, next_indexes) in self.running
                or (node, next_indexes) in self.left_uncalled
            ):
                break
            reached += 1
        turn.reached = reached
        return turn.position[item_indexes] <= reached

    # -- 4. Stopping, the item limit and checkpoints --------------------------------------------------------------

    def _check_item_limit(self) -> None:
        """At the start, ends the run as ``stopped`` if a series in it is already over the item limit.

        So a run that stopped at the limit, and is resumed with the same limit, stops again here.
        ``_stop_if_over_item_limit`` says which series count.
        """
        if self.max_items is None:
            return
        for series, given in self.outcomes.lists_given.items():
            if series in self.limited_series and length(given) > self.max_items:
                path, name = series
                # no call made the list, so the problem is at the place that gave it, as a refusal's is
                loc = (*(step for node_id in path for step in ("nodes", node_id)), "inputs", name)
                self._end_over_item_limit(
                    loc, place_text(path, name), length(given), self.max_items
                )
                return
        for node in self.nodes:
            if not node.looped_outputs:
                continue
            for item_indexes, outcome in self.outcomes.of(node.node_path).items():
                if self._stop_if_over_item_limit(node, item_indexes, outcome):
                    return

    def _stop_if_over_item_limit(
        self, node: BlueprintFunctionNode, item_indexes: ItemIndexes, outcome: Outcome
    ) -> bool:
        """Ends the run as ``stopped`` if a series in ``outcome`` has more than ``max_items`` items.

        Only a series in ``limited_series`` counts. Nothing is called for the items of any other in this ``resume()``.

        The run ends with the problem ``item_limit``, unless the host asked it to stop by then (``_end_early``). If
        ``end`` was called before, the first cause stays.

        The problem names the series the way the graph that has the loop names it. ``node.looped_outputs[output]``
        gives that name. It's usually the node and output themselves. But if the loop is outside a subgraph the
        node is inside, it's the subgraph node and its output. The problem's loc is the call that returned the
        series, the loc a failure of that call would have.

        Returns:
            Whether a series that counts has too many items.
        """
        if self.max_items is None or not outcome.has_outputs:
            return False
        for output, series in node.looped_outputs.items():
            items = length(outcome.outputs[output])
            if items > self.max_items and (node.node_path, output) in self.limited_series:
                if self.going:
                    self._end_over_item_limit(
                        outcome_loc(node, item_indexes), str(series), items, self.max_items
                    )
                return True
        return False

    def _end_over_item_limit(self, loc: Loc, series: str, items: int, max_items: int) -> None:
        """Ends the run as ``stopped``, for the list ``series`` at ``loc``, which has more than ``max_items`` items."""
        cause = run_problems.item_limit(*loc, series=series, items=items, max_items=max_items)
        self._end_early(EndedEarly(status="stopped", cause=cause))

    def _in_series_over_item_limit(
        self, node: BlueprintFunctionNode, item_indexes: ItemIndexes
    ) -> bool:
        """Returns whether the call of ``node`` at ``item_indexes`` is for an item of a series over the item limit.

        Every loop around the call counts. With pages and their lines, say, a call for a line isn't tried when there
        are too many pages, or when its own page has too many lines.
        """
        return self.max_items is not None and any(
            length(self.outcomes.series(loop, item_indexes[:depth])) > self.max_items
            for depth, loop in enumerate(node.loops)
        )

    def _checkpoint_if_due(self) -> None:
        """Hands the host a copy of the run if one is owed and may be made by now.

        It is called at each outcome recorded, after an attempt that is retried, and each time before the scheduler
        waits.
        """
        if self.checkpoints is not None and time.monotonic() >= self._checkpoint_due_at():
            self._checkpoint(self.checkpoints)

    def _checkpoint_due_at(self) -> float:
        """Returns the ``time.monotonic()`` from which the host is owed a copy of the run.

        It is ``inf`` when none is owed, and while the host still has to take the last one. The stream wakes the
        scheduler once it has.
        """
        checkpoints = self.checkpoints
        if checkpoints is None or not checkpoints.owed:
            return math.inf
        since = checkpoints.taken_at()
        if since is None and not self.going:
            since = checkpoints.made_at
        return math.inf if since is None else since + checkpoints.every

    def _checkpoint(self, checkpoints: Checkpoints) -> None:
        """Hands the host a copy of the run now."""
        checkpoints.save(self.stopped)
        checkpoints.owed = False
        checkpoints.made_at = time.monotonic()

    def _log_none_inputs(self) -> None:
        """Logs one line for each node with calls this scheduler didn't make because an input got ``None``.

        A call left out is an outcome a graph is built for, kept in the run, so the line is ``INFO``, not a warning:
        a host that wants to hear of such calls turns it on. For ``shout`` inside a loop, two of whose calls got
        ``None`` for ``text``, the line is "shout wasn't called for 2
        items: its input 'text' got None, and its type doesn't take None. See run.left_out."
        """
        for node, inputs in self.none_inputs.items():
            names = dict.fromkeys(inputs)
            LOGGER.info(
                "%s wasn't called%s: %s %s got None, and %s take None. See run.left_out.",
                place_text(node.node_path),
                f" for {plural(len(inputs), 'item')}" if node.loops else "",
                "its input" if len(names) == 1 else "its inputs",
                comma_separated(map(repr, names)),
                "its type doesn't" if len(names) == 1 else "their types don't",
            )

    def _log_failed_calls(self) -> None:
        """Logs one line for each node with calls that failed and that the run went on without.

        The run may be ``complete`` all the same, so the line is a ``WARNING``. For two failed calls of ``fetch`` inside
        a loop, it is "fetch failed for 2 items, and the run went on without them. See run.failed_calls."
        """
        for node, calls in self.failed_calls.items():
            LOGGER.warning(
                "%s failed%s, and the run went on without %s. See run.failed_calls.",
                place_text(node.node_path),
                f" for {plural(calls, 'item')}" if node.loops else "",
                "it" if calls == 1 else "them",
            )
