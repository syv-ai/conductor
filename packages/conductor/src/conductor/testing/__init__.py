"""``check_registry``, one test for every node in a registry, and ``emitted``, which collects what a node emits.

``@node`` checks a node when it is declared, but some faults only show when the node is used. A hook may fail on
the node's own defaults. An older version may not upgrade cleanly to the newest. A node may change a list it was
given, which other calls of the run also see. ``check_registry`` looks for all of these, so a node package or a
host adds one test to its suite::

    from conductor.testing import check_registry

    def test_nodes():
        assert check_registry(registry, examples={"upper": [{"text": "hi"}]}) == []

A node's function is only called for a node you give an example for, since a node might send mail or charge a card.
Each example runs through the engine, as a graph of that one node with the example's values typed in.

Each problem it finds is a ``Problem``, and its ``loc`` is ``(node_id, version)``. Where a check fails because of a
problem conductor reports, such as a graph that doesn't compile, it gives one problem for each problem behind it, with
that problem's message in ``ctx.reason``, its type in ``ctx.problem`` and its ``loc`` in ``ctx.loc``. Here is each of its own, by type:

- ``hook_failed``: a ``compute_added_inputs`` or ``compute_outputs`` hook fails when it is called with the node's
  defaults and made-up values. ``example_hook_failed``: it fails on an example.
- ``context_does_not_fit``: the node asks for a ``Context[X]`` that the registry's ``context_type`` isn't.
  ``context_does_not_fit_missing_member``: ``X`` is a ``Protocol``, and the class lacks some of its members. No graph
  on the registry can use the node. A registry that names no ``context_type`` isn't checked for this, since it may be
  meant for another one that names it, as a package of nodes is. To check such nodes, add them to a registry that
  names a class.
- ``needs_example``: a check that needs no example, of the node's hooks or of an older version's upgrade, can't
  make up a value for a required input that takes only a constant.
- ``subgraph_broken``: a subgraph's own graph doesn't compile on the registry's nodes, so ``registry.describe()``
  leaves it out.
- ``upgrade_broken``: ``registry.upgrade`` refuses to move a graph saved with an older version of the node to the
  newest, or the graph it returns doesn't compile. A newest version that no graph can use is told at that version
  alone, by ``subgraph_broken`` or the two about the context.
- ``changed_its_inputs``: the node changed a value it was given.
- ``example_run_failed``: an example didn't run to the end, or to a pause for a person. ``example_not_compiled``: its graph
  of one node doesn't compile. ``example_refused``: running it is refused, as for a missing context.
- ``example_for_no_node``: an example names a node or a version that isn't in the registry. Its ``loc`` is
  ``(node_id,)`` when the example gives no version.

The two about the context are the problems a graph with such a node gets, in ``PROBLEMS``. The others are
``check_registry``'s own, in ``REGISTRY_CHECK_PROBLEMS``, and aren't in ``PROBLEMS``. A developer sees them when a test
fails, and a host never meets them. Each one, with an example, is on the problems page: ``python -m conductor.about problems``.

A node that calls ``emit`` hands its values to a stream. Called directly, as in a unit test, it has no stream, so
``emit`` drops them. ``emitted(registry)`` collects them instead::

    with emitted(registry) as events:
        read(Document(pages=["a", "b"]))
    assert events == [PageRead(page=1, of=2), PageRead(page=2, of=2)]
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import typing
from collections.abc import Iterable, Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import Any, Literal

import polars as pl
from pydantic import BaseModel, ValidationError
from typing_extensions import is_typeddict, sentinel

from conductor._internal.base import GraphInputEntry
from conductor._internal.context import ContextParameter
from conductor._internal.graph import Graph, InstanceValidator
from conductor._internal.node import (
    EventValidator,
    FunctionDefinition,
    Hook,
    NodeDefinition,
    SubgraphDefinition,
    context_parameter,
    hooks_of,
    input_ports,
    is_async,
    required_constants,
    required_inputs,
)
from conductor._internal.port import Port
from conductor._internal.problem import InvalidCallError, Problem
from conductor._internal.record import (
    ConstantEntry,
    GraphInputRecord,
    GraphRecord,
    InputEntry,
    NodeRecord,
    WrittenValuesValidator,
)
from conductor._internal.registry import NodeRegistry
from conductor._internal.run import CALL_SCOPE, CallScope
from conductor._internal.table import own_copy
from conductor._internal.types import Param, type_fields

from . import problems
from .problems import REGISTRY_CHECK_PROBLEMS

#: What ``_made_up`` returns for a port it can't make up a value for.
_CANNOT = sentinel("_CANNOT")


def check_registry[C](
    registry: NodeRegistry[C],
    /,
    *,
    examples: Mapping[str | tuple[str, int], Sequence[Mapping[str, object]]] = MappingProxyType({}),
    context: C | None = None,
) -> list[Problem]:
    """Checks every node of a registry, and returns every problem it finds.

    It doesn't stop at the first problem, so one test run shows them all. It returns ``[]`` when every node is
    fine. Every version of every node is checked, the older ones too.

    Args:
        registry: The registry to check.
        examples: Calls to make, by node id. Each call is a mapping from input name to value, such as
            ``{"upper": [{"text": "hi"}]}``. For an older version of a node, use ``(id, version)`` as the key. A
            node with no example has its hooks checked, but its function is never called.
        context: The run's context, passed to each example's run the way ``graph.run_sync(context=...)`` takes it.
            It is needed when the registry's nodes take ``Context[X]``.

    Returns:
        The problems found. Those about ``examples`` come first, then each node's, in the registry's order.

    Raises:
        InvalidCallError: ``invalid_argument`` if ``registry`` isn't a ``NodeRegistry``.
    """
    _require_a_registry(registry, "check_registry")
    found: list[Problem] = []
    by_version: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for key, calls in examples.items():
        if isinstance(key, str):  # a key with only an id is for the newest version
            if key not in registry:
                found.append(problems.example_for_no_node(key, named=repr(key)))
                continue
            place = (key, registry[key].version)
        elif key[0] not in registry or key[1] not in registry[key[0]].versions:
            found.append(problems.example_for_no_node(*key, named=repr(key)))
            continue
        else:
            place = key
        by_version.setdefault(place, []).extend(calls)
    for definition in registry.values():
        found += _problems_of(definition, registry, by_version, context)
    return found


@contextlib.contextmanager
def emitted(registry: NodeRegistry[Any], /) -> Iterator[list[Any]]:
    """Collects the values a node hands to ``emit`` while it is called directly, as in a unit test.

    Inside the ``with`` block, each value is checked against the registry's ``event_type`` as a stream checks it,
    and goes on the list in the order emitted::

        with emitted(registry) as events:
            read(Document(pages=["a", "b"]))
        assert events == [PageRead(page=1, of=2), PageRead(page=2, of=2)]

    Called inside the block, ``emit`` raises ``InvalidCallError`` with ``invalid_event`` for a value the type
    refuses, so the test sees it. A node that catches that error still fails in a stream, so if the block ends
    without it, the ``with`` raises it again as it ends. So a test of a refusal puts ``pytest.raises`` around the
    whole block::

        with pytest.raises(InvalidCallError), emitted(registry):
            read(Document(pages=["a"]))

    With a registry that names no ``event_type``, a stream drops what a node emits, and so does this: the list stays
    empty. A graph run inside the block sets its own scope for each call, as it always does, so ``run.resume_sync()``
    there still drops what its nodes emit.

    Args:
        registry: The registry whose ``event_type`` the values are checked against.

    Yields:
        The list the values go on. It is filled as the node runs, so read it after the call.

    Raises:
        InvalidCallError: ``invalid_event``, as the block ends, for the first value the type refused, if the block
            didn't raise it itself. ``invalid_argument`` if ``registry`` isn't a ``NodeRegistry``.
    """
    _require_a_registry(registry, "emitted")
    events: list[Any] = []
    event_type = registry.event_type
    scope = CallScope(EventValidator(event_type), events.append) if event_type is not None else None
    token = CALL_SCOPE.set(scope)
    try:
        yield events
    finally:
        CALL_SCOPE.reset(token)
        if scope is not None:
            scope.close()
    if scope is not None and scope.refused is not None:
        raise InvalidCallError([scope.refused])


def _require_a_registry(given: Any, function: str) -> None:
    """Refuses what ``function`` was given if it isn't a registry.

    Raises:
        InvalidCallError: ``invalid_argument``.
    """
    InstanceValidator(NodeRegistry, named="NodeRegistry", function=function, argument="registry")(
        given
    )


def _problems_of(
    definition: NodeDefinition,
    registry: NodeRegistry[Any],
    examples: Mapping[tuple[str, int], Sequence[Mapping[str, Any]]],
    context: Any,
) -> list[Problem]:
    """Checks one node: its newest version, then each older one and its upgrade to the newest.

    An older version with no example is upgraded with made-up values. When a required input that takes only a
    constant gets none, the version is ``needs_example``, and neither its upgrade nor its hooks are checked, since
    both need that value.
    """
    found = _version_problems(
        definition, registry, examples.get((definition.id, definition.version), ()), context
    )
    for older in list(definition.versions.values())[1:]:
        given = examples.get((older.id, older.version), ())
        if given:
            values = dict(given[0])
        else:
            match older:
                case FunctionDefinition():
                    made = _made_up_values(input_ports(older))
                case SubgraphDefinition():  # its inputs' types aren't known until a graph that uses it is compiled
                    made = {}
            if isinstance(made, list):
                found.append(problems.needs_example(older.id, older.version, inputs=made))
                continue
            values = made
        found += _upgrade_problems(older, registry, values)
        found += _version_problems(older, registry, given, context)
    return found


def _version_problems(
    version: NodeDefinition,
    registry: NodeRegistry[Any],
    given: Sequence[Mapping[str, Any]],
    context: Any,
) -> list[Problem]:
    """Checks one version of a node.

    A subgraph's own graph is compiled first (``_own_graph_problems``). One with problems is ``subgraph_broken``, and
    its examples aren't run, since each would fail on the same problems. Nor are those of a node whose ``Context``
    doesn't fit (``_context_problem``). Then, with no examples, only a function's hooks are checked. With examples,
    each one is run.
    """
    if isinstance(version, SubgraphDefinition):
        if graph_problems := _own_graph_problems(version, registry):
            return [
                problems.subgraph_broken(
                    version.id, version.version, reason=_reason(p), problem=p.type, loc=list(p.loc)
                )
                for p in graph_problems
            ]
    elif (unfit := _context_problem(version, registry)) is not None:
        return [unfit, *([] if given else _hook_problems(version, registry))]
    if not given:
        return _hook_problems(version, registry)
    return [
        problem
        for example in given
        for problem in _run_problems(version, registry, example, context)
    ]


def _own_graph_problems(version: NodeDefinition, registry: NodeRegistry[Any]) -> list[Problem]:
    """Returns the problems of a subgraph's own graph on the registry's nodes.

    With any, no graph can use the subgraph. A function has no graph of its own, so it has none.
    """
    match version:
        case SubgraphDefinition():
            return Graph.compile(version.graph, registry).problems
        case FunctionDefinition():
            return []


def _context_problem(
    version: FunctionDefinition[..., Any], registry: NodeRegistry[Any]
) -> Problem | None:
    """Checks that a node's ``Context[X]`` fits the registry's ``context_type``, as compiling a graph with it does.

    A registry that names no class is let be: nothing says whether its nodes are meant for another registry, which
    names one.

    Returns:
        ``None`` when it fits. Otherwise the problem a graph would get, at the node and its version.
    """
    context = context_parameter(version)
    if context is None or registry.context_type is None:
        return None
    unfit = context.fit(version.id, registry.context_type)
    if unfit is None:
        return None
    return unfit.model_copy(update={"loc": (version.id, version.version)})


def _one_node_graph(
    version: NodeDefinition, constants: Mapping[str, Any], graph_inputs: Iterable[str] = ()
) -> GraphRecord:
    """Writes a graph record with just this node in it, under its own id and at its version.

    Args:
        version: The node, at the version to use.
        constants: The values to type into its inputs, by input name.
        graph_inputs: The inputs to make graph inputs, each under the input's own name, unless ``constants`` gives
            it a value.

    Raises:
        InvalidCallError: ``invalid_value`` at the node and input, for a value with no JSON form.
    """
    taken = [name for name in graph_inputs if name not in constants]
    inputs: dict[str, InputEntry] = {name: GraphInputEntry(graph_input=name) for name in taken}
    inputs.update(
        (name, ConstantEntry(constant=value))
        for name, value in WrittenValuesValidator(version.id)(constants).items()
    )
    return GraphRecord(
        inputs={name: GraphInputRecord() for name in taken},
        nodes={version.id: NodeRecord(node=version.id, version=version.version, inputs=inputs)},
    )


def _hook_problems(version: NodeDefinition, registry: NodeRegistry[Any]) -> list[Problem]:
    """Checks a node's hooks without an example.

    The node is compiled in a graph of its own, which calls its hooks. Its inputs keep their defaults. Each
    required input that takes only a constant gets a made-up value, so the hooks have a value to read.
    """
    if isinstance(version, SubgraphDefinition) or not hooks_of(version):
        return []
    values = _made_up_values(
        {name: input_ports(version)[name] for name in required_constants(version)}
    )
    if isinstance(values, list):
        return [problems.needs_example(version.id, version.version, inputs=values)]
    failed = [
        p
        for p in Graph.compile(_one_node_graph(version, values), registry).problems
        if p.type in Hook.failure_types
    ]
    return [
        problems.hook_failed(
            version.id, version.version, reason=_reason(p), problem=p.type, loc=list(p.loc)
        )
        for p in failed
    ]


def _upgrade_problems(
    older: NodeDefinition, registry: NodeRegistry[Any], values: Mapping[str, Any]
) -> list[Problem]:
    """Checks that an older version of a node upgrades cleanly to the newest.

    The node is put in a graph at the older version, with ``values``, an example's or made-up ones, as constants.
    Each required input that gets no value, such as one of type ``T`` that no value can be made up for, is a graph
    input. Then ``registry.upgrade`` moves it to the newest version, and the result is compiled.

    A newest version that no graph can use is no fault of the upgrade, and ``_version_problems`` tells it. So the
    result isn't compiled when the newest is a subgraph whose own graph has problems, and a ``Context`` that doesn't
    fit is left out.
    """
    newest = registry[older.id]
    try:
        record = _one_node_graph(older, values, required_inputs(older))
    except InvalidCallError:
        return []  # the example's own run reports the values that can't be typed in
    try:
        upgraded = registry.upgrade(record, older.id)
    except InvalidCallError as refused:
        behind = refused.problems
    else:
        if _own_graph_problems(newest, registry):
            return []
        behind = Graph.compile(upgraded, registry).problems
    return [
        problems.upgrade_broken(
            older.id,
            older.version,
            newest=newest.version,
            reason=_reason(p),
            problem=p.type,
            loc=list(p.loc),
        )
        for p in behind
        if p.type not in ContextParameter.unfit_types
    ]


def _run_problems(
    version: NodeDefinition, registry: NodeRegistry[Any], example: Mapping[str, Any], context: Any
) -> list[Problem]:
    """Runs one example of a node through the engine, and returns what went wrong.

    The example's graph names the version, so a subgraph runs on the registry itself. Its graph may use any node there,
    at any version, a newer one of the subgraph itself too.
    """
    match version:
        case SubgraphDefinition():
            definitions, changed = registry, list[str]()
        case FunctionDefinition():
            watched, changed = _watched(version)
            definitions = registry.filter(lambda held: held.id == version.id)
            definitions.replace(watched)
    try:
        record = _one_node_graph(version, dict(example))
    except InvalidCallError as refused:
        return _not_compiled(version, refused.problems)
    graph = Graph.compile(record, definitions)
    if graph.problems:
        return _not_compiled(version, graph.problems)
    try:
        run = graph.run_sync(context=context)
    except InvalidCallError as refused:
        return [
            problems.example_refused(
                version.id, version.version, reason=_reason(p), problem=p.type, loc=list(p.loc)
            )
            for p in refused.problems
        ]
    found = [
        problems.changed_its_inputs(version.id, version.version, input=name) for name in changed
    ]
    if (cause := run.cause) is not None:
        found.append(
            problems.example_run_failed(
                version.id,
                version.version,
                status=run.status,
                reason=_reason(cause),
                problem=cause.type,
                loc=list(cause.loc),
            )
        )
    return found


def _not_compiled(version: NodeDefinition, graph_problems: Sequence[Problem]) -> list[Problem]:
    """Returns one problem for each reason an example doesn't compile.

    It is ``example_hook_failed`` for a hook that failed, and ``example_not_compiled`` for anything else.
    """
    return [
        (
            problems.example_hook_failed
            if p.type in Hook.failure_types
            else problems.example_not_compiled
        )(version.id, version.version, reason=_reason(p), problem=p.type, loc=list(p.loc))
        for p in graph_problems
    ]


def _reason(problem: Problem) -> str:
    """Returns the ``reason`` of a ``check_registry`` problem: the message of the problem behind it.

    An exception the node raised is an ``execution_failed`` problem, whose message doesn't say which exception it
    was. So its class name is the reason instead, as in ``"the node raised ZeroDivisionError"``.
    """
    if problem.type == "execution_failed":
        return f"the node raised {problem.ctx['error']}"
    return problem.msg


def _watched(
    version: FunctionDefinition[..., Any],
) -> tuple[FunctionDefinition[..., Any], list[str]]:
    """Wraps a node's function to notice when a call changes an input in place.

    Before each call, each argument is copied as a run copies its constants (``own_copy``), and after it the
    argument is compared with its copy (``_same``). The wrapped node is called just as before, but it is never
    retried. The run's context, which a node that takes it gets first, is passed on and isn't watched.

    Returns:
        The wrapped node, and the list it adds the name of each changed input to.
    """
    function = version.function
    changed: list[str] = []

    @contextlib.contextmanager
    def watching(kwargs: Mapping[str, Any]) -> Iterator[None]:
        before: dict[str, object] = {}
        for name, value in kwargs.items():
            try:
                kept = own_copy(value)
            except Exception:  # noqa: BLE001, S112  a value that can't be copied can't be checked
                continue
            if _same(
                kept, value
            ):  # a value that isn't equal to its own copy, like NaN or an object without __eq__, can't be checked
                before[name] = kept
        try:
            yield
        finally:
            changed.extend(
                name
                for name, value in before.items()
                if name not in changed and not _same(value, kwargs[name])
            )

    def watched(*context: Any, **kwargs: Any) -> Any:
        with watching(kwargs):
            return function(*context, **kwargs)

    async def watched_async(*context: Any, **kwargs: Any) -> Any:
        with watching(kwargs):
            return await function(*context, **kwargs)

    return dataclasses.replace(
        version,
        function=watched_async if is_async(version) else watched,
        policy=dataclasses.replace(version.policy, retries=0),
    ), changed


def _made_up_values(ports: Mapping[str, Port]) -> dict[str, Any] | list[str]:
    """Makes up a value for each port that one can be made up for.

    A list or a ``TypedDict`` is made up only where a constant has to give it. Any other such input may be a graph
    input, so a hook or an ``Upgrade`` that wants certain items or values isn't failed for not getting them.

    Returns:
        The values, by name. Or, when a required port that takes only a constant gets none, the names of every
        such port, sorted: only a constant can give it a value, so the node needs an example.
    """
    values = {
        name: made
        for name, port in ports.items()
        if (port.needs_a_constant or not _has_parts(port))
        and (made := _made_up(port)) is not _CANNOT
    }
    missing = sorted(
        name for name, port in ports.items() if name not in values and port.needs_a_constant
    )
    if missing:
        return missing
    return values


def _has_parts(port: Port) -> bool:
    """Whether a port's type is ``list[X]`` or a ``TypedDict``, or one of them ``| None``."""
    options = port.type.options
    return len(options) == 1 and (typing.get_origin(options[0]) is list or is_typeddict(options[0]))


def _made_up(port: Port, within: tuple[Any, ...] = ()) -> Any:
    """Makes up a value for a port, within its limits.

    Args:
        port: The port, or one part of a port's type.
        within: Each ``TypedDict`` around this port that a value is being made up for. None can be made up for one that
            requires itself, since the value would never end.

    Returns:
        The value, as the port's type reads it, or ``_CANNOT`` when no value can be made up.
    """
    read = port.whole.argument_validator.validate_python
    for item in _candidates(
        port.type.options[0] if len(port.type.options) == 1 else None, port.param, within
    ):
        try:
            return read([item, item] if port.is_series else item)
        # the value is outside a limit, or doesn't match a pattern, so try the next one
        except ValidationError:
            continue
    return _CANNOT


def _candidates(hint: Any, param: Param, within: tuple[Any, ...]) -> list[Any]:
    """Returns values a port of type ``hint`` might take, to be tried in order.

    The port's own type checks each one, and the first it accepts is used. A list gets as few items as its limits
    allow, and at least one, since a hook that reads an empty list may have nothing to do. A ``TypedDict`` gets the keys
    it can't leave out, and nothing when it is one of ``within``.
    """
    origin = typing.get_origin(hint)
    if origin is Literal:
        return [typing.get_args(hint)[0]]
    if origin is list:
        item = _made_up(Port("item", *typing.get_args(hint), is_output=False), within)
        return [] if item is _CANNOT else [[item] * (param.min_length or 1)]
    if is_typeddict(hint):
        if hint in within:
            return []
        fields = type_fields(hint)
        given = {
            name: _made_up(Port(name, fields[name], is_output=False), (*within, hint))
            for name in hint.__required_keys__
        }
        return [] if any(value is _CANNOT for value in given.values()) else [given]
    if not isinstance(hint, type):
        return []
    if issubclass(hint, bool):
        return [True]
    if issubclass(hint, (int, float)):
        # the limits are numbers here, since a Param with other limits on a number is refused
        low: Any = param.ge if param.ge is not None else param.gt
        high: Any = param.le if param.le is not None else param.lt
        middle: list[Any] = []
        if low is not None and high is not None:
            middle = [(low + high) // 2] if issubclass(hint, int) else [(low + high) / 2]
        near = [
            *(() if low is None else (low, low + 1)),
            *(() if high is None else (high, high - 1)),
        ]
        return [*middle, *near, 1, 0, -1]
    if issubclass(hint, str):
        return ["x" * max(1, param.min_length or 1)]
    if issubclass(hint, datetime.datetime):
        return [datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)]
    if issubclass(hint, datetime.date):
        return [datetime.date(2026, 1, 1)]
    return []


def _same(one: Any, other: Any) -> bool:
    """Whether two values are equal, comparing dicts, lists, tuples and the fields of a dataclass or a pydantic model
    one by one, and frames cell by cell.

    A frame is the same only as another frame with equal cells. A list of dicts with the frame's rows is not the
    same: a node that swaps one for the other has changed what the next call of the run gets. ``==`` can't be used
    on a frame, since it returns a frame of results, or raises when the other side is not a frame. So a model or a
    dataclass, whose ``==`` compares its fields with ``==``, is compared field by field here, and a frame in one of
    its fields is compared cell by cell. For any other value where ``==`` raises, the two are equal only when they
    are the same object.
    """
    if one is other:
        return True
    if isinstance(one, Mapping) and isinstance(other, Mapping):
        return one.keys() == other.keys() and all(_same(one[key], other[key]) for key in one)
    if isinstance(one, (list, tuple)) and isinstance(other, (list, tuple)):
        return (
            type(one) is type(other)
            and len(one) == len(other)
            and all(_same(a, b) for a, b in zip(one, other, strict=True))
        )
    if (fields := _fields(one)) is not None:
        return type(one) is type(other) and _same(fields, _fields(other))
    if isinstance(one, pl.DataFrame) or isinstance(other, pl.DataFrame):
        return (
            isinstance(one, pl.DataFrame) and isinstance(other, pl.DataFrame) and one.equals(other)
        )
    try:
        return bool(one == other)
    except (ValueError, TypeError):
        return one is other


def _fields(value: Any) -> dict[str, Any] | None:
    """Returns the fields of a dataclass or a pydantic model by name, or ``None`` for any other value.

    A model's extra fields and private attributes are among them, and a ``functools.cached_property`` it worked out
    isn't, since reading one changes no value.
    """
    if isinstance(value, BaseModel):
        extra, private = value.model_extra or {}, value.__pydantic_private__ or {}
        own = {name: given for name, given in value if name in type(value).model_fields}
        return {**own, **extra, **private}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
    return None


__all__ = ["check_registry", "emitted", "REGISTRY_CHECK_PROBLEMS"]
