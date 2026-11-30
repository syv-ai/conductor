"""Checking the default a node author writes for an input or an output.

A default is checked against the port's type, so a node with a bad default fails early. Say a node declares
``times: Annotated[int, Param(ge=0)] = -1``. The default ``-1`` is below the limit, so importing the module that
declares the node raises ``NodeDeclarationError`` with the code ``default_invalid``.

A type variable makes this happen twice. In ``first(one: T, other: T = 0)``, the default ``0`` is fine for ``T`` on
its own. Once a graph wires ``one`` from an output of type ``str``, ``T`` is ``str``, and ``0`` no longer fits. So
the default is checked again when the graph is compiled, and the graph gets an ``invalid_value`` problem.

A default is read strictly, as its JSON text would be (``read_as_argument``), the way a caller's graph input and a
graph record's constant are read. A default is written into a graph record and read back from it, so it must read
the same from either. So ``"3"`` and ``5.0`` are refused for an ``int``, ``1`` for a ``bool`` and a ``datetime``
for a ``date``, and ``1`` for a ``float`` becomes ``1.0``.

Which types a node may declare is the type's own rule (``Type.check_declared``), which ``Port`` asks. Only what
differs between an input and an output is checked here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, TypeVar, get_origin

from annotated_types import Not, Predicate
from pydantic import ValidationError

from conductor._internal.base import REQUIRED, SKIPPED, Validator
from conductor._internal.problem import (
    InvalidCallError,
    NodeDeclarationError,
    compile_problems,
    declaration_problems,
)
from conductor._internal.types import Type, hint_parts, read_as_argument, split_hint, union_members

from .type import Port

#: annotated-types' named predicates that ask for a number that isn't finite: ``IsNan``, ``IsInfinite`` and
#: ``IsNotFinite``, which may also be written ``Not(math.isfinite)``. A number given to a graph from outside is
#: finite, so no input passes them; a run's own values may be ``inf`` or ``nan``, so an output may declare them.
_NOT_FINITE = (
    Predicate(math.isnan),
    Predicate(math.isinf),
    Predicate(Not(math.isfinite)),
    Not(math.isfinite),
)


def _declared_port(name: str, hint: Any, default: Any, *, is_output: bool) -> Port:
    """Builds the port a node declares, with its default checked against its type.

    Args:
        name: The parameter's name, or the output's.
        hint: The type hint, as the author wrote it.
        default: The default, as the author wrote it. ``REQUIRED`` means there is none. ``SKIPPED`` makes an
            output a branch.
        is_output: Whether the port is an output.

    Raises:
        NodeDeclarationError: The hint is one ``Port`` refuses, its type is one a node may not declare
            (``Type.check_declared``), an input asks for a number that isn't finite
            (``predicate_refuses_every_number``), or the type refuses the default read as its JSON
            (``default_invalid``). It names the port.
    """
    whole = Port(name, hint, is_output=is_output).whole
    try:
        _refuse_series_beside_another_type(hint)
        whole.check_declared()
        for part in () if is_output else hint_parts(hint):
            if any(part == never for never in _NOT_FINITE):
                raise NodeDeclarationError(
                    declaration_problems.predicate_refuses_every_number(predicate=repr(part))
                )
    except NodeDeclarationError as error:
        raise error.within(name) from None
    try:
        return Port(name, hint, _read_default(whole, default), is_output=is_output)
    except ValidationError as error:
        refused = (
            declaration_problems.default_none_not_taken()
            if default is None
            else declaration_problems.default_invalid(
                default=repr(default), type=whole.id, **whole.refusal(error)
            )
        )
        raise NodeDeclarationError(refused, name) from None


def _refuse_series_beside_another_type(hint: Any) -> None:
    """Refuses a union that holds a ``Series`` beside a member other than ``None``.

    A ``Series`` says how many values a port deals with, so a union holds it only beside ``None``. Beside another
    type it would mean nothing: ``Series[int] | int`` fed a series would be called once per item instead of
    collecting it.

    Raises:
        NodeDeclarationError: ``series_beside_another_type``.
    """
    members = [member for member in union_members(split_hint(hint)[0]) if member is not type(None)]
    if len(members) > 1 and any(
        (isinstance(member, type) or get_origin(member) is not None)
        and Type(member).item is not None
        for member in members
    ):
        raise NodeDeclarationError(declaration_problems.series_beside_another_type())


class DeclaredInputValidator(Validator[Any, Port]):
    """A validator for one input a node declares, called with the input's default.

    It checks the default against the input's type and returns the input as a ``Port``. It also refuses what only
    an output may have. An input is never a branch, so its default can't be ``SKIPPED``.

    ``@node`` uses it for each parameter of the function. ``HookValidator`` uses it for each input a
    ``compute_added_inputs`` hook adds. So ``text: str = SKIPPED`` is refused in both.

    Raises (when called):
        NodeDeclarationError: Naming the input. The default is wrong for the type (``default_invalid``), or it is
            ``SKIPPED`` (``default_skipped_on_input``).
    """

    def __init__(self, name: str, hint: Any) -> None:
        """Builds the validator for one input.

        Args:
            name: The input's name.
            hint: The input's type hint.
        """
        self._name = name
        self._hint = hint

    def __call__(self, default: Any) -> Port:
        """Checks ``default`` and returns the input. ``REQUIRED`` means the input has no default.

        Raises:
            NodeDeclarationError: See the class.
        """
        if default is SKIPPED:
            raise NodeDeclarationError(declaration_problems.default_skipped_on_input(), self._name)
        return _declared_port(self._name, self._hint, default, is_output=False)


class DeclaredOutputValidator(Validator[Any, Port]):
    """A validator for one output a node declares, called with the output's default.

    It checks the default against the output's type and returns the output as a ``Port``. It also refuses what an
    output may not have: ``constant_only`` is for inputs only.

    ``@node`` uses it for each field of a returned dataclass. ``HookValidator`` uses it for each output a
    ``compute_outputs`` hook gives. So ``keep: Annotated[str, Param(constant_only=True)]`` is refused in both.

    Raises (when called):
        NodeDeclarationError: Naming the output. The default is wrong for the type (``default_invalid``), or the
            output is ``constant_only`` (``constant_only_on_output``).
    """

    def __init__(self, name: str, hint: Any) -> None:
        """Builds the validator for one output.

        Args:
            name: The output's name.
            hint: The output's type hint.
        """
        self._name = name
        self._hint = hint

    def __call__(self, default: Any) -> Port:
        """Checks ``default`` and returns the output.

        ``REQUIRED`` means the output has no default. ``SKIPPED`` makes it a branch.

        Raises:
            NodeDeclarationError: See the class.
        """
        port = _declared_port(self._name, self._hint, default, is_output=True)
        if port.param.constant_only:
            raise NodeDeclarationError(declaration_problems.constant_only_on_output(), self._name)
        return port


class BoundDefaultValidator(Validator[Port, Port]):
    """A validator that checks a port's default again, once a graph has fixed its type variables.

    A node can use a type variable, as in ``same(value: T = "-")``. When a graph is compiled, the edges into the
    node decide what ``T`` is. Wired from an output of type ``str``, ``T`` is ``str``, and the default ``"-"`` still
    fits. Wired from an ``int``, it doesn't. A variable no edge decides becomes its bound, or ``Any`` if it has none.

    The compiler builds one for each node and calls it with each of the node's ports.

    Raises (when called):
        InvalidCallError: The type refuses the default, ``None`` included. It carries one ``invalid_value_bound_default``
            problem on the node and an input, or ``output_default_bound_invalid`` on an output.
    """

    def __init__(self, node_id: str, bound: Mapping[TypeVar, Any]) -> None:
        """Builds the validator for one node.

        Args:
            node_id: The node's id. The problem names it.
            bound: What the edges into the node fix each type variable to.
        """
        self._node_id = node_id
        self._bound = bound

    def __call__(self, port: Port) -> Port:
        """Checks the default of ``port`` by its fixed type, and returns the port with that type.

        A port whose type has no type variable is returned as it is.

        Raises:
            InvalidCallError: See the class.
        """
        if not port.whole.variables:
            return port
        hint = Type(port.hint).bind(self._bound).hint
        whole = Port(port.name, hint, is_output=port.is_output).whole
        try:
            return Port(
                port.name, hint, _read_default(whole, port.default), is_output=port.is_output
            )
        except ValidationError as error:
            kind = (
                compile_problems.output_default_bound_invalid
                if port.is_output
                else compile_problems.invalid_value_bound_default
            )
            raise InvalidCallError(
                [kind(self._node_id, port.name, type=whole.id, **whole.refusal(error))]
            ) from None


def _read_default(whole: Type, default: Any) -> Any:
    """Reads a default by a port's type strictly, as its JSON text would be read, and returns what it reads.

    ``REQUIRED`` and ``SKIPPED`` aren't values, so they are returned as they are. Any other default, ``None``
    included, is read as a caller's graph input is (``read_as_argument``): an editor shows it and a saved graph stores
    it as JSON, and the graph reads it back from there.

    Args:
        whole: The type of the port's whole value. For a ``Series[int]``, that is the ``Series``, not ``int``.
        default: The default to read.

    Raises:
        ValidationError: The type refuses the default, the default can't be written as JSON (``no_json_form``), or
            a number in it isn't finite (``finite_number``).
    """
    if default is REQUIRED or default is SKIPPED:
        return default
    return read_as_argument(whole, default)
