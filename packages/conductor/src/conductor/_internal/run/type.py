"""``Run``, one run of a graph: its inputs and the outcome of every call so far.

Take the README's graph. ``graph.run({"text": "a\\nb"})`` calls ``lines`` once, ``shout`` once per line and ``join``
once. The run stores one outcome per call, such as ``Done`` when the call returned (``outcome.py`` has the five
kinds). A call with no outcome hasn't been made yet.

``resume()`` calls every node that is ready, until the run is complete or has to stop. It may stop to wait for a
person, after a failure, at the item limit or at a timeout. Wherever it stops, the run can be saved as JSON and
go on later, in another process too.

A node inside a subgraph is called like any other node: once per item its subgraph node is called for, and
inside that once per item of its own loops. The subgraph node itself is never called. What a run says about it
comes from the nodes inside. A call at any depth is named by one path of node ids and item indexes:
``("e", 0, "ask", 2)`` is the call of ``ask`` for its third item, inside the first call of ``e``.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import dataclasses
import functools
from asyncio import Event as AsyncioEvent
from collections.abc import AsyncGenerator, Callable, Collection, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache
from queue import SimpleQueue
from threading import Event as ThreadEvent
from types import MappingProxyType
from typing import Any, Generic, assert_never, overload

from pydantic import MISSING

from conductor._internal.ask import AnswerValidator, ReasonValidator
from conductor._internal.base import (
    ConductorModel,
    ItemIndexes,
    Loc,
    NodePath,
    write_waiting_id,
)
from conductor._internal.context import C
from conductor._internal.graph import (
    INPUTS_MAPPING,
    Graph,
    InstanceValidator,
    Limits,
    LimitsValidator,
)
from conductor._internal.problem import (
    InvalidCallError,
    NodeTracebackError,
    Problem,
    RunError,
    call_problems,
    reading_problems,
    run_problems,
)

from .asked import Asked, asked_of
from .blueprint import BlueprintFunctionNode, outcome_loc
from .event_loop import LoopCalls, run_on_own_loop
from .events import (
    Event,
    EventBase,
    RunCheckpoint,
    RunEnd,
    RunStart,
    with_run,
)
from .how_far import HowFar
from .json import (
    outcomes_as_json,
    outcomes_from_json,
    outputs_to_json,
    results_to_json,
    run_from_json,
    run_to_json,
)
from .node_events import NodeEvents
from .outcome import Done, Failed, NoneInput, Outcome, Skipped, Unanswered
from .outcomes import RunOutcomes
from .progress import RunProgress, call_count, is_complete, progress_of
from .results import outputs_of, results_of
from .reuse import ReusableOutcomes
from .scheduler import Checkpoints, Scheduler
from .state import (
    RUN_ENDED_FOR_GOOD,
    Declined,
    EndedEarly,
    LastResume,
    RunStatus,
    StopCheck,
    kept_by_an_answer,
    status_of,
)
from .stream import stream
from .validator import NodeIdsValidator, WaitingIdValidator
from .waiting import Waiting, question_fingerprint, waiting_of


class LeftOut(ConductorModel):
    """A call that was left out: one of its arguments was ``None``, and its input doesn't take ``None``.

    Say ``strip(line: str) -> str | None`` returns ``None`` for the line ``" "``, and ``shout(line: str)`` is wired
    to it. Then ``run.left_out`` lists ``LeftOut(loc=("shout", 1), input="line")``.

    Attributes:
        loc: Which call it was, written as a ``Problem``'s ``loc``: the node's id, then its item index in each loop
            it is inside. A call inside a subgraph starts with the subgraph node and its item.
        input: The input that got ``None``.
    """

    loc: Loc
    input: str


@dataclass(frozen=True, eq=False, repr=False, init=False)
class Run(Generic[C]):
    """One run of a graph: its inputs and the outcome of every call so far.

    A run never changes in place. Each method that goes on with one returns a new ``Run`` and leaves this one as it was,
    so keep what it returns: ``run = run.answer(waiting, True)``. ``answer``, ``decline`` and ``cancel`` call no node.
    ``resume`` goes on with the run, and ``again`` starts a new one that reuses its work. Those two are awaited, as in
    ``run = await run.resume()``, and ``resume_sync`` and ``again_sync`` are the same two called plainly. ``stream`` goes
    on too, and its last event has the new run. A run's attributes can't be set, and ``inputs`` can't be changed.
    ``to_json`` saves all of it.

    ``Run(graph, inputs)`` makes a run, and ``graph.run(inputs)`` makes one and runs it. The first checks the
    inputs, calls no node and is ``ready``: ``resume`` and ``stream`` start it. ``Run.from_json(saved, graph)`` reads a saved one back.

    ``C`` is the class of the run's context, the same as the graph's: a ``Graph[HostContext]`` makes
    ``Run[HostContext]``. The context is the object ``resume``, ``stream`` and ``again`` take as ``context=``. A run
    never saves it.

    Args:
        graph: The graph to run.
        inputs: The graph's inputs by name, as one mapping (see ``graph.inputs``).
        max_items: The most items any one ``Series`` that a node loops over may have. Past that, the run stops.
            ``None`` means no limit. Left out, it is the limit of ``previous``, and without one there is no limit.
        previous: An earlier run of this graph, or of an older version of it, to reuse work from, as ``again`` does.
            Its inputs aren't taken over: give them too, as ``previous.inputs``. A node isn't called again where it
            gets the same arguments it got there, as long as its id, version, code, ports and loops are the same. So
            after an edit, only the nodes the edit changed, and what they feed, run again.
        forget: The ids of the nodes whose outcomes in ``previous`` aren't reused, as a list, a tuple or a set. They are
            called again though nothing changed, such as to check access again. A subgraph node's id means every node
            inside it, and ``"round/notes"``, a path as in ``run.progress.nodes``, only the node ``notes`` inside
            ``round``. A node downstream that then gets the same arguments as before is still reused. Without
            ``previous`` there is nothing to forget, and only the ids are checked.
        up_to: The ids of the nodes the run is to go up to now, as ``resume`` takes them. Only what those need is asked
            for, so the graph may have problems elsewhere, and an input that only other nodes take may be missing. The
            run doesn't keep it: say it again where the run goes on, as in ``run.resume(up_to=["answer"])``. ``None``
            means all of the graph, which must then have no problems and a value for every required input.

    Raises:
        InvalidCallError: The graph has problems, or with ``up_to``, those nodes or the ones they read do. Or
            ``max_items`` isn't a whole number of at least 1 (``invalid_limit``). Or ``graph`` isn't a ``Graph``,
            ``inputs`` a mapping, ``previous`` a ``Run``, or ``forget`` or ``up_to`` a list of ids
            (``invalid_argument``). Or ``forget`` or ``up_to`` names a node this graph doesn't have
            (``node_not_in_graph``). Or an input is missing, unknown or not of its type. Every fault in the inputs is
            listed.

    Attributes:
        graph: The graph the run runs.
        inputs: The graph inputs whose value isn't the graph's default, after they were checked, by name
            (``"text"``). It is read-only. The value of one that has no type now, in a graph with problems, is as JSON
            data.
        max_items: The item limit: the most items a series a node is called per item of may have. Past it, the
            run stops as ``stopped``. ``None`` means no limit. It is saved with the run, and ``resume``, ``stream`` and
            ``again`` take another.
    """

    graph: Graph[C]
    max_items: int | None
    #: The outcome of every call so far.
    _outcomes: RunOutcomes
    #: The outcomes of the previous run that this run's calls may still reuse.
    _reusable: ReusableOutcomes
    #: How the last ``resume()`` left the run (see ``LastResume``).
    _last_resume: LastResume = None
    #: The nodes that were complete when the last ``resume()`` ended. A later stream doesn't report them complete
    #: again, and their reusable outcomes from the previous run are dropped.
    _complete_nodes: frozenset[NodePath] = frozenset()

    def __init__(
        self,
        graph: Graph[C],
        inputs: Mapping[str, object] = MappingProxyType({}),
        *,
        max_items: int | None | MISSING = MISSING,
        previous: Run[Any] | None = None,
        forget: Collection[str] = (),
        up_to: Collection[str] | None = None,
    ) -> None:
        InstanceValidator(Graph, named="Graph", function="Run", argument="graph")(graph)
        if previous is not None:
            InstanceValidator(Run, named="Run", function="Run", argument="previous")(previous)
        if max_items is MISSING:
            max_items = None if previous is None else previous.max_items
        how_far = HowFar(graph, up_to, function="Run")
        how_far.check_problems()
        limits = LimitsValidator()({"max_items": max_items})
        blueprint = graph._blueprint
        forgotten = NodeIdsValidator(blueprint.nodes, function="Run", argument="forget")(forget)
        given = graph._inputs_validator(inputs, needs=how_far.needs)
        reusable = ReusableOutcomes()
        if previous is not None:
            reusable = ReusableOutcomes.from_previous(
                previous._outcomes,
                previous._reusable,
                into=blueprint,
                write=functools.partial(outcomes_as_json, previous.graph),
                read=functools.partial(outcomes_from_json, graph),
            )
            reusable.forget(forgotten)
        # the class is frozen, so its fields are set in its __dict__, here and in _with
        vars(self).update(
            graph=graph,
            max_items=limits["max_items"],
            _outcomes=RunOutcomes(blueprint, given),
            _reusable=reusable,
        )

    def _with(self, **changes: object) -> Run[C]:
        """Returns a copy of this run with these fields changed. Nothing is checked."""
        run = copy.copy(self)
        vars(run).update(changes)
        return run

    @property
    def inputs(self) -> Mapping[str, object]:
        """The graph inputs the caller gave, by name. One whose value is the graph's default isn't here.

        So a run moves to an edited graph with ``Run(edited, old.inputs, previous=old)``, and an input the caller left
        out gets the edited graph's default.

        An input the caller gave the default's own value isn't here either, since a saved run doesn't say who gave a
        value. Moved to a graph with another default, the run gets that one. To keep the old value, give it in the
        call: ``Run(edited, {**old.inputs, "mark": "!"}, ...)``. Two values are the same when a saved run
        writes them as the same JSON, so ``1`` isn't ``1.0`` or ``True``.

        An input the edit made required is ``missing_input`` when the caller left it out, or gave the default's own
        value. The old value to give is ``old.graph.inputs["mark"].default``.

        For the value of every graph input, look up the defaults too: ``{**{name: port.default for name, port in
        run.graph.inputs.items() if not port.required}, **run.inputs}``. A default there is JSON, as in
        ``graph.describe()``.

        The mapping is read-only.
        """
        return MappingProxyType(self.graph._without_defaults(self._outcomes.graph_inputs))

    def __repr__(self) -> str:
        outcomes = sum(
            len(self._outcomes.of(path)) for path in self.graph._blueprint.function_nodes
        )
        return f"<Run {self.status}: {outcomes} outcomes>"

    @property
    def status(self) -> RunStatus:
        """How the run stands, such as ``ready``, ``waiting`` or ``complete``.

        ``ready`` means a call is left to make, ``waiting`` that a call waits for a person, and ``complete`` that
        every call has an outcome. A run that a ``resume()`` ended early says how: ``failed``, ``stopped`` or
        ``timed_out``. A run ended for good before it was complete is ``cancelled``, or ``declined`` when a person ended
        it with ``decline``. A copy made while a ``resume()`` is still going is ``running`` until every call is done. ``state.py`` has the
        whole rule.
        """
        return status_of(self._outcomes, self._last_resume)[0]

    @property
    def cause(self) -> Problem | None:
        """The problem that ended the run before it was complete, with its ``loc`` and type. ``None`` otherwise.

        A ``complete`` run has none, also when calls failed that the run went on without (``failed_calls``).
        """
        return status_of(self._outcomes, self._last_resume)[1]

    # -- running ----------------------------------------------------------------

    async def resume(
        self,
        *,
        context: C | None = None,
        max_items: int | None | MISSING = MISSING,
        timeout: float | None = None,
        cancel: AsyncioEvent | ThreadEvent | None = None,
        up_to: Collection[str] | None = None,
    ) -> Run[C]:
        """Calls every node that is ready, and returns a new run once it has to stop.

        It is awaited: ``run = await run.resume(context=...)``. In plain code, such as a script or a test, ``resume_sync``
        does the same.

        It stops when the run is complete, waits for a person, fails, reaches its item limit or its ``timeout``, or
        once ``cancel`` is set. A ``cancelled`` or ``declined`` run has ended for good: it calls no node, and stays as it
        is.

        The context isn't saved with a run, so pass it again on every call. Once ``timeout`` has passed, no new call
        starts. The calls already running on threads are waited for, up to their ``attempt_timeout``, and their
        outcomes are kept. So ``resume`` may return later than ``timeout``, but a call that returned
        within its ``attempt_timeout`` is never made again.

        A run stops as ``stopped`` when a series that a node is called per item of has more items than the run's limit.
        Say a run started with ``max_items=30`` met 40 items. ``await run.resume(max_items=100)`` goes on from there, and
        calls nothing again. The new limit is the run's from then on, and is saved with it.

        It is ``stream``, read to its end. An ``async def`` node is called on the event loop that awaits ``resume``, so the
        context may hold a client that was made there. Any other node is called on a thread, so none of them blocks the loop.
        When the task that awaits ``resume`` is cancelled, so are the calls of ``async def`` nodes, and no new call starts.

        ``up_to=["answer"]`` goes no further than the node ``answer``: it calls that node and every node it needs, and
        no other. A call that has an outcome, or may reuse one, isn't made again. An editor uses it to run one node.
        A node outside is never called, whatever its ``Policy``. It keeps the outcomes it has, and reuses those of an
        earlier run that still hold. So once the named nodes are done, the run is ``ready`` when a node outside has
        calls left to make, ``waiting`` when one still waits for a person, and else ``complete``. A later ``resume()``
        goes on as if ``up_to`` had never been said. ``up_to`` isn't saved with the run.

        It asks only for what those nodes need, so the graph may have problems elsewhere, and an input that only other
        nodes take may be missing. Such a run is never ``complete``. Without ``up_to``, ``resume`` asks for all of it.

        Args:
            context: The run's context, given to every node that takes ``Context[...]``.
            max_items: A new item limit for the run, and ``None`` removes it. Left out, the run keeps the one it has.
            timeout: The seconds after which no new call starts. ``None`` means no limit.
            cancel: An ``asyncio.Event`` or a ``threading.Event``. Once it is set, no new call starts, the calls of
                ``async def`` nodes are cancelled, and the run ends ``cancelled``, for good. To stop a run and go on with it later, use
                ``stream(hand_back=)``.
            up_to: The ids of the nodes to go up to, as a list, a tuple or a set. A subgraph node's id means every node
                inside it, and a node inside it can't be named alone. ``None`` goes on as far as the run can, and an
                empty list calls nothing.

        Returns:
            A new run, after those calls. The run you called it on is left as it was, so keep this one.

        Raises:
            InvalidCallError: ``invalid_limit`` if ``max_items`` isn't a whole number of at least 1, or ``None``,
                ``timeout`` isn't a number of seconds above 0, or ``cancel`` isn't an event. ``invalid_argument`` if ``up_to`` isn't a list of ids,
                and ``node_not_in_graph`` for an id in ``up_to`` that the graph
                has no node for. ``invalid_context`` if ``context`` isn't an instance of the registry's
                ``context_type``, and ``context_missing`` if it is ``None`` while a node takes it. The graph's
                problems, or with ``up_to``, those of the nodes named and of the ones they read. ``missing_input`` for
                a graph input that those nodes take and the run has no value for.
            RunError: As ``run.waiting`` raises it.
        """
        limits = self._limits(max_items, {"timeout": timeout, "cancel": cancel})
        not_called = self._not_called("run.resume", up_to)
        context = self.graph._context_validator(context)
        return await self._resume(not_called, context, limits)

    def resume_sync(
        self,
        *,
        context: C | None = None,
        max_items: int | None | MISSING = MISSING,
        timeout: float | None = None,
        cancel: AsyncioEvent | ThreadEvent | None = None,
        up_to: Collection[str] | None = None,
    ) -> Run[C]:
        """Does what ``resume`` does, called plainly: ``run = run.resume_sync(context=...)``.

        It is for a script, a test or a notebook. It takes what ``resume`` takes and raises what it raises. In a run
        with no ``async def`` node, a node called one item at a time is called on the thread that called ``resume_sync``.

        A run with an ``async def`` node is awaited, as ``resume`` is, on an event loop conductor makes for this one call. So what the context holds can't
        be tied to another loop, as a client is that was made on a loop of your own, or used in an earlier ``resume_sync``.
        Code that runs on a loop awaits ``resume`` instead: ``resume_sync`` works there too, but holds up the loop until it
        returns.
        """
        limits = self._limits(max_items, {"timeout": timeout, "cancel": cancel})
        not_called = self._not_called("run.resume_sync", up_to)
        context = self.graph._context_validator(context)
        return self._resume_sync(not_called, context, limits)

    def stream(
        self,
        *,
        context: C | None = None,
        max_items: int | None | MISSING = MISSING,
        timeout: float | None = None,
        cancel: AsyncioEvent | ThreadEvent | None = None,
        up_to: Collection[str] | None = None,
        hand_back: AsyncioEvent | ThreadEvent | None = None,
        checkpoint_every: float | None = None,
    ) -> AsyncGenerator[Event]:
        """Does what ``resume`` does, and yields an event for each thing that happens.

        Use it as ``async for event in run.stream(context=...): ...``. It takes ``context``,
        ``max_items``, ``timeout``, ``cancel`` and ``up_to`` as ``resume`` does. An ``async def`` node is called on the
        event loop that iterates the stream. Any other is called on a thread of the stream's own, so a slow one never blocks
        the loop, and events and checkpoints come while it runs. The last event is a ``RunEnd``, whose ``run`` is the run as it ends.

        A value a node hands to ``emit`` comes as a ``NodeEmitted``, whose ``event`` is that value, of the registry's
        ``event_type``. The stream is typed ``Event``, so a type checker sees ``event`` as an ``object``: narrow it with
        ``isinstance(event.event, PageRead)``.

        It can also stop in three ways a host controls:

        - Set ``cancel`` to end the run before the next call, for good. The calls of ``async def`` nodes are cancelled.
          Those on threads finish, and the ``RunEnd`` carries them, so read on to it.

          A ``break`` out of ``async for event in run.stream():`` stops the calls at once too: those of ``async def``
          nodes are cancelled, those on threads finish, and none starts. That is so because nothing else holds the
          stream. One you keep in a variable, ``events = run.stream()``, runs on after a ``break``, so end it with
          ``await events.aclose()``, which also waits for the cancelled calls to clean up. A closed stream hands back
          no run, so a call that finishes after the close is lost, and resuming the last run you have makes
          it again. A ``threading.Event`` can go in the context too, so a slow node can check it from any thread.
        - Set ``hand_back`` to stop the same way but leave the run running, to go on with it later, here or in another
          process. A host that shuts down does this. The calls going on are waited for and kept. The last event is
          then a ``RunCheckpoint`` whose run is ``running``, and there is no ``RunEnd``, unless every call is done by then. A
          run that finds ``cancel`` set as well is handed back all the same, and the calls of ``async def`` nodes are
          cancelled, so it comes back sooner. Set ``hand_back`` first then. The run doesn't save ``up_to``, so whoever goes on with it says it again.
        - Pass ``checkpoint_every`` (seconds) to get a ``RunCheckpoint`` at most that often. One comes once an outcome
          was recorded since the last and the seconds have passed, also while a long call runs. They count from when
          you ask for the event after the last one, so a slow save gives fewer checkpoints. Pass
          the seconds of finished calls you can afford to make again. One more comes when the
          stream stops with calls still going on. If the process dies, a host that saves each checkpoint loses
          the calls in flight, and the outcomes recorded since the last checkpoint. ``0`` gives a checkpoint after every
          outcome recorded, reused ones included. Each is a copy of the whole run, so ``0`` suits a few calls that cost
          money. For many quick calls, pass a number above 0. While the run goes on, no checkpoint
          is made until you ask for the event after the last one, so one you save in your loop is the newest.

        Raises:
            InvalidCallError: Whatever ``resume`` raises, ``invalid_limit`` if ``checkpoint_every`` isn't a
                number of seconds of 0 or more, or ``hand_back`` isn't an ``asyncio.Event``
                or a ``threading.Event``. All are raised at this call, before any event.
            RunError: As ``run.waiting`` raises it. It is raised once the first event is asked for, and in its place.
        """
        limits = self._limits(
            max_items,
            {
                "timeout": timeout,
                "cancel": cancel,
                "hand_back": hand_back,
                "checkpoint_every": checkpoint_every,
            },
        )
        not_called = self._not_called("run.stream", up_to)
        return self._stream(not_called, self.graph._context_validator(context), limits)

    async def estimate(
        self, *, timeout: float | None = None, up_to: Collection[str] | None = None
    ) -> RunProgress:
        """Says how many calls each node will have, by calling only the nodes that cost nothing.

        It is awaited: ``progress = await run.estimate()``. In plain code, ``estimate_sync`` does the same.

        Those are the nodes whose ``Policy`` says ``costs_nothing``. Say only ``files`` costs nothing in
        ``files -> summarize``, and the run has ``{"names": ["a.pdf", "b.pdf"]}``. Then it calls only ``files``, and
        ``nodes["summarize"].total`` is 2. ``graph.estimate(inputs)`` says the same of a run not made yet.

        What it gives is ``run.progress`` as it is after those calls. A call this run has an outcome for, or may reuse one
        for, counts as finished, so the calls left are ``total - finished - waiting``. A node behind one that costs
        something has the total ``None``, and so may one behind a call that failed. It doesn't say why it stopped, such as at
        a call that failed or at the ``timeout``. For that, go up to the same nodes with ``run.resume(up_to=[...])``, and
        read the run's ``status`` and ``cause``.

        No context is given, since a node that takes one can't cost nothing. This run is left as it was, and what the
        calls returned isn't kept, so ``resume`` makes them again.

        Args:
            timeout: The seconds after which no new call starts. ``None`` means no limit.
            up_to: The ids of the nodes to go up to, as ``resume`` takes them. A node is called only if it costs nothing
                and one of these needs it.

        Raises:
            InvalidCallError: As ``resume`` raises it, but for the context.
        """
        not_called, limits = self._estimated("run.estimate", timeout, up_to)
        run = await self._resume(not_called, None, limits)
        # counting takes a while in a run with many calls, and isn't work for the event loop
        return await asyncio.to_thread(lambda: run.progress)

    def estimate_sync(
        self, *, timeout: float | None = None, up_to: Collection[str] | None = None
    ) -> RunProgress:
        """Does what ``estimate`` does, called plainly: ``run.estimate_sync().nodes["summarize"].total``."""
        not_called, limits = self._estimated("run.estimate_sync", timeout, up_to)
        return self._resume_sync(not_called, None, limits).progress

    def _estimated(
        self, function: str, timeout: float | None, up_to: Collection[str] | None
    ) -> tuple[frozenset[BlueprintFunctionNode], Limits]:
        """Returns the nodes an estimate never calls, and its checked limits.

        Args:
            function: As ``_not_called`` takes it.
            timeout: As ``estimate`` takes it.
            up_to: As ``resume`` takes it.

        Raises:
            InvalidCallError: See ``estimate``.
        """
        limits = self._limits(MISSING, {"timeout": timeout})
        costly = {
            node
            for node in self.graph._blueprint.function_nodes.values()
            if not node.policy.costs_nothing
        }
        return self._not_called(function, up_to) | costly, limits

    def _limits(self, max_items: int | None | MISSING, others: Limits) -> Limits:
        """Returns the checked limits of one ``resume()``: ``others``, and ``max_items`` or else the run's own.

        Raises:
            InvalidCallError: One ``invalid_limit`` for each limit refused.
        """
        limit = self.max_items if max_items is MISSING else max_items
        return LimitsValidator()({**others, "max_items": limit})

    async def _resume(
        self, not_called: frozenset[BlueprintFunctionNode], context: C | None, limits: Limits
    ) -> Run[C]:
        """Reads ``_stream`` to its end, and returns the run it ends with."""
        async with contextlib.aclosing(self._stream(not_called, context, limits)) as events:
            async for event in events:
                if isinstance(event, RunEnd):
                    return event.run
        raise RuntimeError("a stream that isn't handed back ends with a RunEnd")

    def _resume_sync(
        self,
        not_called: frozenset[BlueprintFunctionNode],
        context: C | None,
        limits: Limits,
    ) -> Run[C]:
        """Runs the scheduler on this thread. A run that may call an ``async def`` node is awaited on a loop of its own
        instead, so it is stopped as any awaited run is."""
        if self.graph._blueprint.async_nodes <= not_called:
            stop = StopCheck(limits["timeout"], limits["cancel"])
            run = self._with_limit(limits)
            return run._run_scheduler(not_called, context, None, stop, None, SimpleQueue())
        return run_on_own_loop(lambda: self._resume(not_called, context, limits))

    def _stream(
        self,
        not_called: frozenset[BlueprintFunctionNode],
        context: C | None,
        limits: Limits,
    ) -> AsyncGenerator[Event]:
        """Returns the stream of a run whose arguments are checked: every awaited or iterated call is one."""
        run_scheduler = functools.partial(
            self._with_limit(limits)._run_scheduler,
            not_called,
            context,
            checkpoint_every=limits["checkpoint_every"],
        )
        return stream(run_scheduler, limits["timeout"], limits["cancel"], limits["hand_back"])

    def _with_limit(self, limits: Limits) -> Run[C]:
        """Returns this run under the item limit in ``limits``, which the run it goes on as keeps."""
        return self._with(max_items=limits["max_items"])

    @property
    def _ended_for_good(self) -> bool:
        """Whether the run was cancelled or declined, so no node is called any more."""
        return isinstance(self._last_resume, EndedEarly) and self._last_resume.for_good

    def _not_called(
        self, function: str, up_to: Collection[str] | None
    ) -> frozenset[BlueprintFunctionNode]:
        """Returns the function nodes that ``up_to`` keeps from being called: those it doesn't name and that no named
        one needs (``HowFar``).

        Args:
            function: The function it is given to, for a refusal's message.
            up_to: As ``resume`` takes it.

        Raises:
            InvalidCallError: See ``resume``.
        """
        how_far = HowFar(self.graph, up_to, function=function)
        # a run that ended for good calls nothing, so it needs nothing
        if not self._ended_for_good:
            how_far.check_problems()
            how_far.check_inputs(self._outcomes.missing_inputs)
        if how_far.nodes is None:
            return frozenset()
        return frozenset(self.graph._blueprint.function_nodes.values()) - how_far.nodes

    def _run_scheduler(
        self,
        not_called: frozenset[BlueprintFunctionNode],
        context: C | None,
        emit: Callable[[EventBase], None] | None,
        stop: StopCheck,
        loop_calls: LoopCalls | None,
        news: SimpleQueue[Any],
        checkpoint_taken_at: Callable[[], float | None] | None = None,
        checkpoint_every: float | None = None,
    ) -> Run[C]:
        """Runs the scheduler on a copy of this run's outcomes, and returns a new run with them.

        The new run has the outcomes the scheduler recorded and says how the scheduler stopped. The scheduler sends the
        events about each node. The events about the run itself (that it started, a checkpoint, how it ended) are sent
        here, since they carry the run.

        Args:
            not_called: The nodes this ``resume()`` never calls (``_not_called``).
            context: The run's context, given to each node that takes it.
            emit: Called with each event, for ``stream``. ``None`` for ``resume``.
            stop: Called before each call. It says whether the run must stop now, and why.
            loop_calls: Makes the calls of ``async def`` nodes. ``None`` when the run has none to make.
            news: What the scheduler waits on. A ``None`` put there wakes it.
            checkpoint_taken_at: Says when the host took the last checkpoint, for ``stream`` (``Checkpoints``).
            checkpoint_every: The fewest seconds from when the host took one checkpoint to the next; ``0`` for one after
                every outcome recorded. ``None`` means no checkpoints.

        Returns:
            The new run, with the outcomes as the scheduler left them.

        Raises:
            RuntimeError: The scheduler wasn't stopped, yet it left a call untried that was ready. That is a bug in the
                scheduler.
        """
        # The scheduler records outcomes into copies of this run's outcomes and of what it may reuse. The run
        # returned at the end is made from them, with how the scheduler stopped and which nodes are complete.
        outcomes, reusable = self._outcomes.copy(), self._reusable.copy()
        nodes = self.graph._blueprint.function_nodes
        complete_before = self._complete_nodes
        node_events: NodeEvents | None = None
        checkpoints: Checkpoints | None = None
        if emit is not None:
            emit(RunStart(at=datetime.now(UTC), waiting=tuple(self.waiting)))
            node_events = NodeEvents(emit, outcomes, complete_before)
            if checkpoint_every is not None and checkpoint_taken_at is not None:
                listener, announced = emit, node_events.complete

                # A checkpoint lists the nodes announced complete so far, so a run read back from it doesn't
                # announce them again.
                def checkpoint(stopped: LastResume) -> None:
                    saved = self._with(
                        _outcomes=_left_by(stopped, outcomes),
                        _reusable=reusable.copy(),
                        _last_resume="running" if stopped is None else stopped,
                        _complete_nodes=frozenset(
                            path for path, node in nodes.items() if node in announced
                        ),
                    )
                    listener(with_run(RunCheckpoint(at=datetime.now(UTC)), saved))

                checkpoints = Checkpoints(checkpoint, checkpoint_every, checkpoint_taken_at)

        stopped: LastResume
        if self._ended_for_good:
            stopped = self._last_resume
        else:
            stopped = Scheduler(
                outcomes=outcomes,
                reusable=reusable,
                max_items=self.max_items,
                not_called=not_called,
                node_events=node_events,
                stop=stop,
                context=context,
                checkpoints=checkpoints,
                loop_calls=loop_calls,
                returned=news,
            ).run()
        complete = frozenset(
            path
            for path, node in nodes.items()
            if path in complete_before or is_complete(call_count(outcomes, node))
        )
        # A complete node has no call left to reuse an outcome of the previous run.
        reusable.drop(complete)
        run = self._with(
            _outcomes=_left_by(stopped, outcomes),
            _reusable=reusable,
            _last_resume=stopped,
            _complete_nodes=complete,
        )
        # With nothing waiting, a node it may call is complete once every node it reads is.
        lacking = [
            path
            for path, node in nodes.items()
            if path not in complete
            and node not in not_called
            and all(upstream.node_path in complete for upstream in node.upstream)
        ]
        if stopped is None and lacking and run.status == "ready":
            raise RuntimeError(
                f"the scheduler has nothing to try, and no outcome for every call of {lacking}"
            )
        # A run handed back is still running. It didn't end, and the host saves it to go on elsewhere.
        if emit is not None:
            status, cause = status_of(run._outcomes, run._last_resume)
            if status == "running":
                emit(with_run(RunCheckpoint(at=datetime.now(UTC)), run))
            else:
                emit(with_run(RunEnd(at=datetime.now(UTC), status=status, cause=cause), run))
        return run

    @overload
    def answer(self, waiting: Waiting | str, value: object, /) -> Run[C]: ...

    @overload
    def answer(self, answers: Mapping[str, object], /) -> Run[C]: ...

    def answer(self, waiting: Waiting | str | Mapping[str, object], /, *value: object) -> Run[C]:
        """Returns a new run with these answers given to the calls waiting for them. No node is called.

        ``run.answer(waiting, value)`` answers one call, and ``run.answer({waiting_id: value, ...})``
        answers several. Each answer is checked against the questions its call asked (``AnswerValidator`` has the
        rules). An answer becomes the call's outputs, and the call's outcome becomes ``Done``. The next ``resume``
        then calls the nodes that read those outputs. A run that ended early takes answers the same way. A
        ``cancelled`` or ``declined`` run waits on nothing, so every answer to it is ``not_waiting``. An empty mapping
        answers no call, so it changes nothing: the run is returned as it is.

        Args:
            waiting: The call to answer, as ``run.waiting`` lists it or by its id. Or a mapping of answers by waiting
                id.
            value: The answer, when ``waiting`` names one call. Give nothing here with a mapping.

        Returns:
            A new run with the answers in it. The run you called it on is left as it was, so keep this one:
            ``run = run.answer(waiting, True)``.

        Raises:
            TypeError: A call is named without its answer, or a mapping is given with one.
            InvalidCallError: ``invalid_argument`` first, if a waiting id isn't text, with every such id in
                ``ctx.errors``. Else every fault at once, and the run is left as it was. ``answer_given_twice`` for a call
                answered twice in one ``answer``. ``invalid_answer`` for an answer its question refuses, or
                ``invalid_answer_to_question`` for each question refused of a node that asks several, with
                ``missing_answer`` for one left out and ``unknown_question`` for a name that is none of them.
                ``not_waiting`` for an id that names no waiting call. ``answer_stale`` for an id whose call now asks
                another question, with ``ctx.moved_to`` when that question now waits on another call.
        """
        match waiting, value:
            case Mapping(), ():
                given: Mapping[str, object] = waiting
                parts = WaitingIdValidator(function="run.answer", argument="answers", keyed=True)(
                    waiting
                )
            case _, (one,) if not isinstance(waiting, Mapping):
                waiting_id = waiting.id if isinstance(waiting, Waiting) else waiting
                parts = WaitingIdValidator(function="run.answer", argument="waiting", keyed=False)(
                    waiting_id
                )
                given = {waiting_id: one}
            case _:
                raise TypeError(
                    "run.answer takes a waiting call and its answer, or a mapping of waiting ids to answers"
                )
        problems: list[Problem] = []
        answered: dict[tuple[BlueprintFunctionNode, ItemIndexes], Outcome] = {}
        # Working out the status looks at every outcome, so it is only done when a refusal needs it.
        status = cache(lambda: self.status)
        moved = cache(self._waiting_by_fingerprint)
        for waiting_id, one in given.items():
            try:
                node, item_indexes, found = self._waiting_call(
                    waiting_id, parts[waiting_id], status, moved, "answers", waiting_id
                )
            except InvalidCallError as refused:
                problems.extend(refused.problems)
                continue
            if (node, item_indexes) in answered:
                problems.append(
                    call_problems.answer_given_twice("answers", waiting_id, waiting_id=waiting_id)
                )
                continue
            try:
                read = AnswerValidator(
                    node.compiled_node.outputs,
                    found.choices,
                    found.defaults,
                    waiting_id=waiting_id,
                )(one)
            except InvalidCallError as refused:
                problems.extend(refused.problems)
                answered[(node, item_indexes)] = found
                continue
            answered[(node, item_indexes)] = Done(read, fingerprint=found.fingerprint, asked=found)
        if problems:
            raise InvalidCallError(problems)
        # A timeout is dropped only once a call is answered after it.
        if not answered:
            return self
        return self._with(
            _outcomes=self._outcomes.replacing(answered),
            _last_resume=kept_by_an_answer(self._last_resume),
        )

    def decline(self, waiting_id: Waiting | str, /, *, reason: str | None = None) -> Run[C]:
        """Returns a new run in which a person declined to answer a waiting call, and so ended the run for good.

        The run is ``declined``, with ``answer_declined`` as its ``cause``. Every call made before keeps its
        outcome, so ``run.results`` still shows what ran. But no call is made any more: nothing waits, ``resume``
        and ``stream`` call no node, and a later ``answer`` or ``decline`` is refused as ``not_waiting``,
        as on a complete run. To try again, start a new run with ``again``, which reuses what this one ran and asks
        again. Say ``approve`` waits under ``"approve@1~3fa2c0d1"``. Then
        ``run.decline("approve@1~3fa2c0d1", reason="Over budget")`` is ``declined``, and its
        ``cause.ctx["reason"]`` is ``"Over budget"``.

        Args:
            waiting_id: The call to decline, as ``run.waiting`` lists it or by its id.
            reason: Why the person declined, for the host to show. It goes in the problem's ``ctx``, and the
                message doesn't quote it.

        Returns:
            A new run, ``declined``. The run you called it on is left as it was, so keep this one.

        Raises:
            InvalidCallError: ``invalid_argument`` for an id that isn't text. ``not_waiting`` for an id that names
                no waiting call, and ``answer_stale`` for an id whose call now asks another question, as
                ``answer`` refuses them. ``invalid_argument`` at ``("reason",)``, with ``ctx.waiting_id``,
                for a reason that isn't text JSON can write, or ``None``. It is checked as its JSON text
                would be, so ``bytes`` are taken as their base64 text and a ``str`` enum member as its text, and ``1.5`` and a ``str``
                with a lone surrogate are refused. The run is left as it was.
        """
        if isinstance(waiting_id, Waiting):
            waiting_id = waiting_id.id
        parts = WaitingIdValidator(function="run.decline", argument="waiting_id", keyed=False)(
            waiting_id
        )
        node, item_indexes, declined = self._waiting_call(
            waiting_id,
            parts[waiting_id],
            lambda: self.status,
            self._waiting_by_fingerprint,
            "waiting_id",
        )
        reason = ReasonValidator(function="run.decline", waiting_id=waiting_id)(reason)
        # The declined question loses its outcome like every other one that waits. It is kept where the run says how it
        # ended, for run.asked.
        return self._with(
            _outcomes=self._outcomes.without_waiting(),
            _last_resume=EndedEarly(
                status="declined",
                declined=Declined(
                    node.node_path,
                    item_indexes,
                    dataclasses.replace(declined, fingerprint=None),
                    reason,
                ),
            ),
        )

    def cancel(self, *, reason: str | None = None) -> Run[C]:
        """Returns a new run that the host cancelled, and so ended for good. No node is called.

        The run is ``cancelled``, with ``run_cancelled`` as its ``cause``, as one a ``resume(cancel=)`` ended. It is for
        a run no ``resume()`` is going on with, such as one that waits for a person. Every call made before keeps its
        outcome, and nothing waits any more, as in a run ``decline`` ended. A run that has already ended for good,
        ``complete``, ``cancelled`` or ``declined``, has nothing to cancel, and is returned as it is.

        ``run.cancel(reason="Moved to another graph")`` says why, in the ``ctx["reason"]`` of the run's ``cause``.

        Args:
            reason: Why the run is cancelled, for the host to show. It goes in the problem's ``ctx``, and the message
                doesn't quote it.

        Returns:
            A new run, ``cancelled``. The run you called it on is left as it was, so keep this one.

        Raises:
            InvalidCallError: ``invalid_argument`` at ``("reason",)`` for a reason that isn't text JSON can write, or
                ``None``, whatever the run's status. It is checked as ``decline`` checks its reason.
        """
        reason = ReasonValidator(function="run.cancel")(reason)
        if self.status in RUN_ENDED_FOR_GOOD:
            return self
        return self._with(
            _outcomes=self._outcomes.without_waiting(),
            _last_resume=EndedEarly(
                status="cancelled", cause=run_problems.run_cancelled(reason=reason)
            ),
        )

    def _waiting_call(
        self,
        waiting_id: str,
        parts: tuple[Loc, NodePath, ItemIndexes, str | None],
        status: Callable[[], RunStatus],
        moved: Callable[[NodePath], Mapping[str, str]],
        *place: str,
    ) -> tuple[BlueprintFunctionNode, ItemIndexes, Unanswered]:
        """Finds the call that ``waiting_id`` names, still waiting on the question the id was written for.

        ``answer`` and ``decline`` name a call this way. Only the exact text ``write_waiting_id`` would
        write names a call: ``"approve@01"`` names none, since the index would be written ``1``.

        Args:
            waiting_id: The id, as a host gave it.
            parts: The id split by ``WaitingIdValidator``: its loc, node path, item indexes and fingerprint.
            status: Returns the run's status, for a refusal's message. It is only called when the id is refused.
            moved: Returns the questions waiting on a node (``_waiting_by_fingerprint``), for a refusal's ``moved_to``.
                It looks at every call of the node, so a caller with many ids keeps what it returns.
            place: Where the id was given, the argument first, for a refusal's ``loc``.

        Returns:
            The call's node, its item indexes, and its outcome.

        Raises:
            InvalidCallError: ``not_waiting`` for an id that names no waiting call. ``answer_stale`` for an id whose
                call now asks another question, with ``ctx.moved_to`` when that question now waits on another call.
        """
        loc, nodes, item_indexes, fingerprint = parts
        if write_waiting_id(loc, fingerprint) != waiting_id:
            raise InvalidCallError(
                [call_problems.not_waiting(*place, waiting_id=waiting_id, status=status())]
            )
        # None when the id names a subgraph, a node the graph doesn't have, or no node at all ("" reads as ())
        node = self.graph._blueprint.function_nodes.get(nodes)
        outcome = self._outcomes.of(nodes).get(item_indexes) if node is not None else None
        match node, outcome:
            case BlueprintFunctionNode(), Unanswered() as found if (
                outcome_loc(node, item_indexes) == loc
            ):  # each item index in the id comes right after the node whose loop it counts
                pass
            case _, Unanswered() | Done() | Skipped() | NoneInput() | Failed() | None:
                moved_to = moved(nodes).get(fingerprint) if fingerprint is not None else None
                raise InvalidCallError(
                    [
                        call_problems.not_waiting(
                            *place, waiting_id=waiting_id, status=status(), moved_to=moved_to
                        )
                    ]
                )
            case _:
                assert_never(outcome)
        asked = question_fingerprint(node, found)
        if fingerprint is not None and asked != fingerprint:
            raise InvalidCallError(
                [
                    call_problems.answer_stale(
                        *place,
                        waiting_id=waiting_id,
                        current=write_waiting_id(outcome_loc(node, item_indexes), asked),
                        moved_to=moved(nodes).get(fingerprint),
                    )
                ]
            )
        return node, item_indexes, found

    def _waiting_by_fingerprint(self, nodes: NodePath) -> dict[str, str]:
        """Returns the waiting id of each question waiting on the node at ``nodes``, by the question's fingerprint.

        A waiting id names a call and the question it asked. After an edit, the same question may be waiting on another
        call of the node, and its fingerprint finds it. Of two calls with one fingerprint, the first is given.
        """
        # None when the id names a subgraph, a node the graph doesn't have, or no node at all ("" reads as ())
        node = self.graph._blueprint.function_nodes.get(nodes)
        found: dict[str, str] = {}
        if node is None:
            return found
        for item_indexes, outcome in self._outcomes.of(nodes).items():
            if not isinstance(outcome, Unanswered):
                continue
            if (fingerprint := question_fingerprint(node, outcome)) is not None:
                found.setdefault(
                    fingerprint, write_waiting_id(outcome_loc(node, item_indexes), fingerprint)
                )
        return found

    async def again(
        self,
        inputs: Mapping[str, object] = MappingProxyType({}),
        *,
        forget: Collection[str] = (),
        context: C | None = None,
        max_items: int | None | MISSING = MISSING,
        timeout: float | None = None,
        cancel: AsyncioEvent | ThreadEvent | None = None,
        up_to: Collection[str] | None = None,
    ) -> Run[C]:
        """Runs again with some inputs changed and the rest as before, and returns the new run.

        The new run may reuse this run's outcomes. A call that gets the same arguments as a call of its node did before
        takes that call's outcome, and the node isn't called for it, whatever the context is. That includes a person's
        answer, and a question still waiting. ``python -m conductor.about running-again`` has the rules for what is reused.

        It is ``graph.run({**run.inputs, **inputs}, previous=run, ...)`` on the run's graph, and takes the arguments
        ``graph.run`` takes. Left out, ``max_items`` is this run's. For a stream, or a run that isn't started, give
        ``graph.stream`` or ``Run`` the same. In plain code, ``again_sync`` does what this does.

        ``forget=["fetch"]`` calls the node ``fetch`` again though nothing changed. A host forgets a node when it has to
        check the node's access again, for example. ``forget=["round/notes"]`` calls the node ``notes`` inside the subgraph
        node ``round`` again, and no other inside it unless its arguments change.
        """
        return await self.graph.run(
            self._inputs_with(inputs),
            max_items=max_items,
            previous=self,
            forget=forget,
            context=context,
            timeout=timeout,
            cancel=cancel,
            up_to=up_to,
        )

    def again_sync(
        self,
        inputs: Mapping[str, object] = MappingProxyType({}),
        *,
        forget: Collection[str] = (),
        context: C | None = None,
        max_items: int | None | MISSING = MISSING,
        timeout: float | None = None,
        cancel: AsyncioEvent | ThreadEvent | None = None,
        up_to: Collection[str] | None = None,
    ) -> Run[C]:
        """Does what ``again`` does, called plainly: ``run = run.again_sync({"text": "b"})``."""
        return self.graph.run_sync(
            self._inputs_with(inputs),
            max_items=max_items,
            previous=self,
            forget=forget,
            context=context,
            timeout=timeout,
            cancel=cancel,
            up_to=up_to,
        )

    def _inputs_with(self, changed: Mapping[str, object]) -> dict[str, object]:
        """Returns the value this run has of every graph input, with those in ``changed`` in their place.

        ``inputs`` isn't enough: it leaves out a dict that differs from the graph's default in the order of its keys,
        and a node can tell those two apart.

        Raises:
            InvalidCallError: ``invalid_argument`` if ``changed`` isn't a mapping.
        """
        return {**self._outcomes.graph_inputs, **INPUTS_MAPPING(changed)}

    # -- what a host reads ------------------------------------------------------

    @property
    def waiting(self) -> list[Waiting]:
        """Every call waiting for a person.

        They come in the graph's node order, the order a run tries its nodes, each after the nodes upstream of it,
        then in item order; not in the order the calls asked.

        A call inside a subgraph is listed where its subgraph node is.

        Raises:
            RunError: ``question_unwritable`` at the call, if a node put a value JSON can't write into one that a waiting
                call was given.
        """
        return [
            waiting_of(node, item_indexes, outcome, self._outcomes)
            for node, item_indexes, outcome in self._outcomes.calls(Unanswered)
        ]

    @property
    def asked(self) -> list[Asked]:
        """Every call a person answered or declined: what they were shown, and what they replied.

        A host that keeps runs as a record reads it, whether the run is in memory or read back with
        ``Run.from_json``. An answer this run reused from a previous one is listed with the question it was given
        for. The answered calls come in the graph's node order, the order a run tries its nodes, each after the
        nodes upstream of it, then in item order; not in the order the answers came. A declined one comes last, since
        it ended the run. A call the function returned for isn't listed, nor one still waiting (``run.waiting`` lists
        those). An ``Asked`` has no id, since it is never an answer's target.

        Raises:
            RunError: ``question_unwritable`` or ``run_unwritable`` at the call, if a node put a value JSON can't write
                into what the person was shown or answered.
        """
        return asked_of(self._outcomes, self._last_resume, self.graph._codec)

    @property
    def progress(self) -> RunProgress:
        """How far the run is: for the run and for each node, how many calls are finished, waiting and expected.

        ``progress.py`` explains the numbers. They are worked out from the outcomes each time, so a run read back with
        ``Run.from_json`` has the same progress.

        The total of a node is ``None`` while the series that decides it doesn't exist yet. In the README graph, before
        any call, ``run.progress.nodes["approve"].total`` is ``None``: how many invoices there are is only known once
        ``read`` has returned. If ``read``'s ``Policy`` says ``costs_nothing``, ``run.estimate()`` calls it and gives the
        total.
        """
        return progress_of(self._outcomes)

    @property
    def left_out(self) -> list[LeftOut]:
        """The calls left out because an input that doesn't take ``None`` got it: which node, which item, which input.

        A call inside a subgraph is listed where its subgraph node is.
        """
        return [
            LeftOut(loc=outcome_loc(node, item_indexes), input=outcome.input)
            for node, item_indexes, outcome in self._outcomes.calls(NoneInput)
        ]

    @property
    def failed_calls(self) -> list[Problem]:
        """Why each call failed that the run went on without, since its node's ``Policy`` says ``on_failure="skip"``.

        Such a run may be ``complete`` with ``cause`` ``None``, even if every call of the node failed, so a host that
        uses the policy reads this after a run. Each problem's ``loc`` says which call it was: ``("fetch", 2)`` is the
        call of ``fetch`` for the third item. They come in the graph's node order, then in item order. ``again`` tries
        these calls again and reuses the rest.

        A call that ended the run as ``failed`` isn't here. It is the run's ``cause``, and ``resume()`` tries it again.
        """
        return [
            outcome.cause_at(outcome_loc(node, item_indexes))
            for node, item_indexes, outcome in self._outcomes.calls(Failed)
        ]

    @property
    def results(self) -> dict[str, dict[str, object]]:
        """Every node's outputs so far, by node id and output name. It works whatever the run's status.

        A node inside a subgraph is here by its path, as in ``run.progress.nodes``: ``results["round/notes"]`` is what
        ``notes`` inside the subgraph node ``round`` gave, and ``results["round"]`` has the subgraph's own outputs. The
        nodes come in the same order as there.

        A node called once shows what it returned. A node called per item shows a list with one entry per item, and
        ``None`` for an item with no value yet. A node called per item of a list that is itself made per item shows a
        list of lists. Say three documents are split into lines, and the second document is ``None``, so it is never
        split. Then the lines show as ``[["A", "B"], None, ["C"]]``. An empty second document shows ``[]`` there.
        ``None`` in place of a list means the list being looped over was never made, or no item of it could have a
        value.
        """
        return results_of(self._outcomes)

    @property
    def outputs(self) -> dict[str, object]:
        """The graph's outputs by name, once the run is complete.

        ``results`` works on a run that isn't complete.

        Raises:
            RunError: The run isn't complete. Its problem is the run's ``cause``, or ``run_not_complete`` for
                a run that hasn't ended. When the run failed in this process, it is raised from the node's traceback, as
                text.
        """
        status, cause = status_of(self._outcomes, self._last_resume)
        if status != "complete":
            ended = self._last_resume
            traceback = ended.traceback if isinstance(ended, EndedEarly) else None
            raise RunError(
                cause or reading_problems.run_not_complete("outputs", status=status)
            ) from (None if traceback is None else NodeTracebackError(traceback))
        return outputs_of(self.graph, self._outcomes)

    def outputs_to_json(self) -> str:
        """Returns ``run.outputs`` as JSON text, such as ``{"result":"A!+B!+C!"}`` for the README graph.

        Each value is written by its output's type, the same way a saved run writes it. A table is written as its
        columns, ``inf`` and ``nan`` as text, and a host's own type by its own schema.

        Raises:
            RunError: The run isn't complete, as for ``outputs``. Or ``run_unwritable``, naming the output, if a value
                can't be written as JSON.
        """
        return outputs_to_json(self)

    def results_to_json(self) -> str:
        """Returns ``run.results`` as JSON text, by node id and output name, whatever the run's status.

        A node inside a subgraph is there by its path too, such as ``"round/notes"``.

        Each value is written by its output's type, as ``outputs_to_json`` writes a graph output: a table as its
        columns, bytes as base64 text, and a node called per item as a list with one entry per item. A value
        ``run.results`` shows as ``None`` is ``null``: a call not made yet, waiting, failed, skipped or left
        out.

        Raises:
            RunError: ``run_unwritable``, naming the node and output, if a value can't be written as JSON.
        """
        return results_to_json(self)

    # -- JSON -------------------------------------------------------------------

    @classmethod
    def from_json[R](
        cls, saved: str | bytes, graph: Graph[R], *, max_items: int | None | MISSING = MISSING
    ) -> Run[R]:
        """Returns the run that ``run.to_json()`` saved as ``saved``, on the same ``graph``.

        ``Run.from_json(run.to_json(), graph)`` has the inputs, the outcomes and the status of ``run``, in another
        process too. Each value is converted back by its type, so a date comes back from its text, for example.
        What the saved run could still reuse is dropped for a node whose ``Policy`` in ``graph`` doesn't say
        ``reuse_when_inputs_match``.

        A graph with problems reads a run that was made on it with ``up_to=``. Any other run is refused with those
        problems.

        Args:
            saved: The JSON text.
            graph: The graph the run was made on.
            max_items: A new item limit for the run, and ``None`` removes it. Left out, the run keeps the one it has.

        Raises:
            InvalidCallError: The graph's own problems, if it has any and ``saved`` isn't a run of an unfinished graph.
                ``saved_run_of_another_graph`` if ``saved`` was written for another graph. ``saved_run_unreadable`` if
                ``saved`` isn't a saved run of this graph. Its ``where`` names the key, node, output and call number,
                and it quotes no value. ``invalid_argument`` if ``graph`` isn't a ``Graph``.
                ``invalid_limit`` if ``max_items`` isn't a whole number of at least 1, or ``None``.
        """
        InstanceValidator(Graph, named="Graph", function="Run.from_json", argument="graph")(graph)
        no_fields_yet: Run[R] = object.__new__(Run)
        run = run_from_json(no_fields_yet._with, saved, graph)
        return run._with_limit(run._limits(max_items, {}))

    def to_json(self) -> str:
        """Returns the whole run as JSON text.

        It has the inputs, how the last ``resume()`` left the run, every node's outcomes, and the outcomes it may still
        reuse from a previous run. ``json/type.py`` shows the JSON.

        Raises:
            RunError: ``run_unwritable``, naming the input or output, if a value can't be written as JSON.
                ``run_unwritable_message`` if they all can, but an ``Ask`` can't.
        """
        return run_to_json(self)


def _left_by(stopped: LastResume, outcomes: RunOutcomes) -> RunOutcomes:
    """Returns a copy of ``outcomes`` as a run that stopped so keeps them: nothing waits in one that ended for good."""
    if isinstance(stopped, EndedEarly) and stopped.for_good:
        return outcomes.without_waiting()
    return outcomes.copy()
