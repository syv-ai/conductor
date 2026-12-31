"""The validators for what a graph is given.

There are four:

- ``InputsValidator`` checks the graph inputs a caller gives to start a run.
- ``LimitsValidator`` checks a run's limits, and ``check_limits`` is how a host calls it with no run.
- ``ConstantValidator`` checks a constant, or a graph input's default, written in the graph record.
- ``InstanceValidator`` checks an argument that is an object of one class, such as the registry a graph is compiled
  against, or the mapping the graph inputs are given in (``INPUTS_MAPPING``).

Inputs. Take ``make_graph(shout, defaults={"shout.mark": "!"})``, a graph of one node. It has the graph inputs
``line``, which is required, and ``mark``, which defaults to ``"!"``. ``graph.run({"line": "b"})`` gives the validator ``{"line": "b"}``, and it returns
``{"line": "b", "mark": "!"}``. That's every graph input, with its default where the caller gave none. Given
``{"line": 3, "colour": "red"}``, it raises ``InvalidCallError`` with both faults at once: ``unknown_graph_input`` for
``colour``, then ``invalid_input`` for ``line``.

Limits. These are ``max_items``, ``timeout``, ``checkpoint_every``, and the events that stop a run, ``cancel`` and
``hand_back``. They're the same for every graph, so ``LimitsValidator`` is built with no arguments. A yes or no isn't
a number, so ``max_items=True`` is refused, and so is ``max_items=2.5``. Nor is it an event: ``cancel=True`` is
refused.

Constants. These are checked by their input's type when the graph is compiled. Take ``shout(line: str, mark: str =
"!")`` with ``{"node": "shout", "inputs": {"mark": {"constant": "?"}}}``. It gets ``"?"`` on every call. The
constant ``3`` is refused with ``invalid_value`` at ``("shout", "mark")``. The problem says what the type refused,
without quoting the value. A record stores JSON, so a value is read strictly, as a caller's graph input is:
``"2026-01-02"`` is a ``date`` for an input that takes one, and ``"3"`` is no ``int``.
"""

from __future__ import annotations

from asyncio import Event as AsyncioEvent
from collections.abc import Callable, Collection, Mapping
from threading import Event as ThreadEvent
from types import MappingProxyType
from typing import Any, TypedDict, cast

from pydantic import JsonValue, ValidationError
from pydantic_core import PydanticKnownError, SchemaValidator, core_schema

from conductor._internal.base import REQUIRED, Validator
from conductor._internal.port import Port
from conductor._internal.problem import (
    InvalidCallError,
    Problem,
    RunError,
    call_problems,
    compile_problems,
    reading_problems,
    shape_error,
)
from conductor._internal.table import own_copy, untyped_as_json
from conductor._internal.types import UNTYPED, Type, read_as_argument
from conductor._internal.utils import comma_separated


class InputsValidator(Validator[Mapping[Any, Any], dict[str, Any]]):
    """The validator for the graph inputs a caller gives, by name.

    It returns the value of every graph input. An input with no default must be given, and nothing else may be. Only a
    run that goes up to some nodes may lack an input, one that those nodes don't need.

    Each value is read by its input's type strictly, the way its JSON text would be, as a person's answer is
    (``read_as_argument``). So a value given from Python and the same value sent over HTTP read the same, and so does
    the value a saved run reads back. ``3`` is an ``int``, but ``"3"`` and ``3.0`` are refused. ``True`` is a
    ``bool``, but ``"yes"`` and ``1`` are refused. A ``date`` may be given as a ``date`` or as its ISO text, and a
    model as its class or as a mapping of its fields. A value JSON can't write, such as an object held in memory,
    is refused: what a node needs from the host that isn't data goes in the run's context. So is a set, which has
    no order and so no one JSON text: give a list.

    A frame is read as it is where the type has a table, and is refused anywhere else, as the reader says.

    Raises (when called):
        InvalidCallError: ``invalid_argument`` for anything but a mapping. Else every fault, in this order. First, each name the caller gave that the graph doesn't
            offer (``unknown_graph_input``), in the order given. Then each graph input, in the graph's order, that's
            missing (``missing_input``) or whose value its type refuses (``invalid_input``), or
            ``invalid_input_list_for_one_value`` for a list given to an input whose type takes no list.
    """

    def __init__(
        self,
        inputs: Mapping[str, Port],
        *,
        untyped: Collection[str] = (),
    ) -> None:
        """Builds the validator for a graph's inputs.

        Args:
            inputs: Each graph input that has a type, by name, as its port. The port's default is used when the caller
                gives none, and is ``REQUIRED`` when there is none.
            untyped: The graph inputs that have no type now (``Unfinished.untyped_inputs``). A value given for one is
                returned as its JSON data, to be checked once the input has a type.
        """
        self._inputs, self._untyped = dict(inputs), dict.fromkeys(untyped)  # keeps their order

    def __call__(
        self,
        given: Mapping[Any, Any],
        needs: Callable[[str], bool] = lambda _: True,
        *,
        kept: Mapping[str, Any] = MappingProxyType({}),
    ) -> dict[str, Any]:
        """Checks ``given`` and returns the value of every graph input that has one, by name, in the graph's order.

        Each value is the caller's, read by the input's type, or else the one kept, read the same way, or else a copy of
        the input's default. Those of inputs with no type come last.

        Args:
            given: What the caller gave, each value under its input's name.
            needs: Whether the graph input of a name must have a value (``HowFar.needs``). It is asked about one that is
                missing, and one that needs none is left out of what is returned. By default, every one must.
            kept: The values an earlier run has, for the inputs the caller gives none for. A node may have changed one
                since it was given.

        Raises:
            InvalidCallError: See the class.
            RunError: ``run_input_refused``, if nothing the caller gave is refused, and a value kept is.
        """
        INPUTS_MAPPING(given)
        problems = [
            call_problems.unknown_graph_input("inputs", name, name=str(name))
            for name in given
            if name not in self._inputs and name not in self._untyped
        ]
        kept_problems: list[Problem] = []
        values: dict[str, Any] = {}
        for name, port in self._inputs.items():
            if name in given:
                try:
                    values[name] = read_as_argument(port.whole, given[name])
                except ValidationError as error:
                    problems.append(_refused(port, given[name], error))
            elif name in kept:
                try:
                    values[name] = read_as_argument(port.whole, kept[name])
                except ValidationError as error:
                    kept_problems.append(_kept_refused(name, port.whole, error))
            elif port.default is REQUIRED:
                if needs(name):
                    problems.append(call_problems.missing_input("inputs", name, name=name))
            else:
                # the run's own copy, so a node that changes it can't change a later run
                values[name] = own_copy(port.default)
        for name in self._untyped:
            if name in given:
                try:
                    # read as JSON data, so a number that isn't finite is refused, as every type refuses it
                    values[name] = read_as_argument(UNTYPED, untyped_as_json(given[name]))
                except ValidationError as error:
                    problems.append(
                        call_problems.invalid_input(
                            "inputs", name, name=name, **UNTYPED.refusal(error)
                        )
                    )
            elif name in kept:
                try:
                    values[name] = read_as_argument(UNTYPED, untyped_as_json(kept[name]))
                except ValidationError as error:
                    kept_problems.append(_kept_refused(name, UNTYPED, error))
        if problems:
            raise InvalidCallError(problems)
        if kept_problems:
            raise RunError(kept_problems[0])
        return values


def _kept_refused(name: str, whole: Type, error: ValidationError) -> Problem:
    """Returns the problem of a graph input whose value an earlier run has, and its type refuses now."""
    return reading_problems.run_input_refused("inputs", name, name=name, **whole.refusal(error))


def _refused(port: Port, value: Any, error: ValidationError) -> Problem:
    """Returns the problem of a graph input whose value its type refuses."""
    if type(value) is list and not port.is_series and port.whole.refuses_as_a_list(value):
        return call_problems.invalid_input_list_for_one_value(
            "inputs", port.name, name=port.name, expected=port.whole.id, length=len(value)
        )  # the one mistake whose fix is in the graph, not in the value
    return call_problems.invalid_input(
        "inputs", port.name, name=port.name, **port.whole.refusal(error)
    )


class InstanceValidator(Validator[Any, Any]):
    """The validator for an argument that is an object of one class, such as a ``Graph`` or a mapping.

    Raises (when called):
        InvalidCallError: One ``invalid_argument``, with pydantic's ``is_instance_of`` in ``ctx.errors``.
    """

    def __init__(self, cls: type[Any], *, named: str, function: str, argument: str) -> None:
        """Builds the validator for one argument.

        Args:
            cls: The class the argument is an instance of, or a protocol it follows.
            named: The class as the refusal names it.
            function: The function that takes the argument, such as ``Graph.compile``.
            argument: The argument, as the function's signature names it.
        """
        self._cls, self._named, self._function, self._argument = cls, named, function, argument

    def __call__(self, given: Any) -> Any:
        """Returns ``given`` as it is.

        Raises:
            InvalidCallError: See the class.
        """
        if isinstance(given, self._cls):
            return given
        error = shape_error(PydanticKnownError("is_instance_of", {"class": self._named}))
        raise InvalidCallError(
            [
                call_problems.invalid_argument(
                    self._argument, function=self._function, reason=error["msg"], errors=[error]
                )
            ]
        )


#: Checks what the graph inputs are given in, before any name in it is read.
INPUTS_MAPPING = InstanceValidator(
    Mapping, named="Mapping", function="graph.with_inputs", argument="inputs"
)


class Limits(TypedDict, total=False):
    """A run's limits, by name.

    This is what a caller gives ``LimitsValidator``, and what it returns. A limit left out, or given as ``None``, is
    one the caller didn't set. What the validator returns has every limit, with ``None`` for each one not set.
    """

    max_items: int | None
    timeout: float | None
    checkpoint_every: float | None
    cancel: AsyncioEvent | ThreadEvent | None
    hand_back: AsyncioEvent | ThreadEvent | None


def _event_schema(named: str, *classes: type) -> core_schema.CoreSchema:
    """An instance of one of ``classes``, refused as pydantic's ``is_instance_of`` with ``named`` as its class."""
    return core_schema.nullable_schema(
        core_schema.union_schema(
            [core_schema.is_instance_schema(cls) for cls in classes],
            custom_error_type="is_instance_of",
            custom_error_context={"class": named},
        )
    )


#: What each limit takes, written as code, for the problem that refuses it. A host shows it as it is in any language.
_EXPECTED = {
    "max_items": "int >= 1",
    "timeout": "0 < float < inf",
    "checkpoint_every": "0 <= float < inf",
    "cancel": "asyncio.Event | threading.Event",
    "hand_back": "asyncio.Event | threading.Event",
}

#: Checks the limits a caller gives a run. A limit left out is ``None``, which isn't checked.
_LIMITS = SchemaValidator(
    core_schema.typed_dict_schema(
        {
            "max_items": core_schema.typed_dict_field(
                core_schema.nullable_schema(core_schema.int_schema(strict=True, ge=1))
            ),
            "timeout": core_schema.typed_dict_field(
                core_schema.nullable_schema(
                    core_schema.float_schema(strict=True, gt=0, allow_inf_nan=False)
                )
            ),
            # 0 is a checkpoint after every call, so it is the one limit in seconds that takes 0
            "checkpoint_every": core_schema.typed_dict_field(
                core_schema.nullable_schema(
                    core_schema.float_schema(strict=True, ge=0, allow_inf_nan=False)
                )
            ),
            "cancel": core_schema.typed_dict_field(
                _event_schema("asyncio.Event or threading.Event", AsyncioEvent, ThreadEvent)
            ),
            "hand_back": core_schema.typed_dict_field(
                _event_schema("asyncio.Event or threading.Event", AsyncioEvent, ThreadEvent)
            ),
        }
    )
)


class LimitsValidator(Validator[Limits, Limits]):
    """The validator for the limits a caller gives a run.

    ``max_items`` must be a whole number of at least 1. ``timeout`` is seconds, finite and above 0.
    ``checkpoint_every`` is seconds, finite and 0 or more: 0 asks for a checkpoint after every outcome recorded.
    ``cancel`` and ``hand_back`` are each an ``asyncio.Event`` or a ``threading.Event``. A yes or no is none of
    these. So ``LimitsValidator()({"max_items": 0})`` raises.

    It returns ``timeout`` and ``checkpoint_every`` as a ``float``, so ``timeout=Decimal("1.5")`` becomes ``1.5``.

    Raises (when called):
        InvalidCallError: One ``invalid_limit`` for each limit refused, in the order above, with pydantic's errors
            and not the value.
    """

    def __call__(self, limits: Limits) -> Limits:
        """Checks ``limits`` and returns them, by name. A limit left out, or ``None``, isn't set.

        Raises:
            InvalidCallError: See the class.
            TypeError: ``limits`` names a limit that doesn't exist, such as ``max_item``. That's a bug in
                conductor's own call, which mypy catches too.
        """
        if unknown := sorted(limits.keys() - Limits.__annotations__.keys()):
            raise TypeError(
                f"a run has no limit {unknown[0]!r}; its limits are "
                f"{comma_separated(Limits.__annotations__)}"
            )
        given = {name: limits.get(name) for name in Limits.__annotations__}
        try:
            return cast(Limits, _LIMITS.validate_python(given))
        except ValidationError as error:
            refused = dict.fromkeys(str(e["loc"][0]) for e in error.errors())
            raise InvalidCallError([_refusal(name, error) for name in refused]) from None


def check_limits(
    *,
    max_items: int | None = None,
    timeout: float | None = None,
    checkpoint_every: float | None = None,
) -> None:
    """Checks a run's limits as a run checks them, before there is any run to give them to.

    A host that keeps limits in its own settings, and gives them to every run it starts, calls it once at startup.
    So a wrong setting fails there, rather than in every run. A limit left out, or ``None``, isn't checked. The
    rules are a run's own: ``max_items`` is a whole number of 1 or more, ``timeout`` seconds above 0, and
    ``checkpoint_every`` seconds of 0 or more. So ``check_limits(timeout=0)`` raises, and
    ``check_limits(checkpoint_every=0)`` doesn't.

    Raises:
        InvalidCallError: One ``invalid_limit`` for each limit refused, as ``graph.run`` and ``run.stream``
            refuse it.
    """
    LimitsValidator()(
        {"max_items": max_items, "timeout": timeout, "checkpoint_every": checkpoint_every}
    )


def _refusal(limit: str, error: ValidationError) -> Problem:
    """The ``invalid_limit`` problem for one limit that ``error`` refused."""
    errors = UNTYPED.refusal(error, (limit,))["errors"]
    return call_problems.invalid_limit(limit, expected=_EXPECTED[limit], errors=errors)


class ConstantValidator(Validator[JsonValue, Any]):
    """The validator for a value the graph record gives one input of a node.

    The value is a constant, or a graph input's default. The record stores it as JSON, and this validator reads it
    by the input's type strictly, as a caller's graph input is read (``read_as_argument``). So ``"3"`` is refused for an
    ``int``, as ``graph.run({"n": "3"})`` is, and ``"2026-01-02"`` is a ``date``.

    Raises (when called):
        InvalidCallError: The type refuses the value: one ``invalid_value`` problem at ``(node_id, input)``.
    """

    def __init__(self, node_id: str, port: Port) -> None:
        """Builds the validator for the input ``port`` of the node ``node_id``."""
        self._node_id = node_id
        self._port = port

    def __call__(self, value: JsonValue) -> Any:
        """Checks ``value`` and returns it read by the input's type.

        Raises:
            InvalidCallError: See the class.
        """
        whole, name = self._port.whole, self._port.name
        try:
            return read_as_argument(whole, value)
        except ValidationError as error:
            found = compile_problems.invalid_value(self._node_id, name, **whole.refusal(error))
        raise InvalidCallError([found])
