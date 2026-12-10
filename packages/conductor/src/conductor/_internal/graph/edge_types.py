"""The types an edge carries and expects, and the problem that says why an edge doesn't fit its input.

``types/fit.py`` says whether one type may be passed to another. This module works out, for an input of a compiled
node and the edges wired into it:

- the type each edge must carry: the input's own type, or one item or row of it when the input collects
  (``collects_and_expected_type``);
- the type an edge reads from one field of an output (``field_type``);
- what the edges bind the node's type variables to (``bound_by_edges``, ``bind_ports``), and the union of the types
  several edges carry (``union``), and the problem for a variable bound to a union JSON can't tell apart
  (``alike_unions``);
- the ``type_mismatch`` problem for an edge that doesn't fit, which names the fix where one mistake explains it
  (``first_mismatch``).

Every function here is given what it judges and returns its answer. None of them keeps state.
"""

from __future__ import annotations

import dataclasses
import functools
import operator
import typing
from collections.abc import Iterable, Mapping
from enum import Enum
from typing import Any, Literal, TypeVar

from conductor._internal.base import REQUIRED
from conductor._internal.port import BoundDefaultValidator, Port
from conductor._internal.problem import (
    InvalidCallError,
    NodeDeclarationError,
    Problem,
    compile_problems,
)
from conductor._internal.types import UNTYPED, Type, choices_in_message

from .input import Edge


def collects_and_expected_type(port: Port, sources: list[Edge]) -> tuple[bool, Type]:
    """Returns whether ``port`` collects what ``sources`` carry, and the type each source must fit.

    The type is the input's whole type when it takes one value. When it collects, it's the type of one item of the
    ``Series``, or of one row of the table.

    A ``Table`` input takes a whole table when every edge carries one, either as one value or as each item of a
    ``Series`` of tables. An edge declared ``Any`` could carry a table or a row, so it doesn't decide. A ``Table``
    input whose edges are all ``Any`` (``only_any``) collects rows from a loop it is outside, and takes a whole
    table where they give each call one value (``node_loops``).
    """
    row = port.whole.row
    typed = [s for s in sources if s.type.bare is not Any]
    collects = port.is_series or (
        row is not None
        and (only_any(sources) or not all(port.whole.fits(s.type) is not None for s in typed))
    )
    if not collects:
        return False, port.whole
    if row is None:
        return True, port.type
    return True, row


def only_any(sources: list[Edge]) -> bool:
    """Returns whether every edge into an input is declared ``Any``, so none says whether it carries a table or a row.

    Into a ``Table`` input, such edges are rows where the input collects a loop, and a whole table where they
    give each call one value.
    """
    return all(source.type.bare is Any for source in sources)


def first_mismatch(node_id: str, port: Port, expected: Type, sources: list[Edge]) -> Problem | None:
    """Returns the problem of the first edge into ``port`` that doesn't carry a value of the type ``expected``.

    ``expected`` is the input's type when it takes one value. When the input collects, it's the type of one item
    of the ``Series``, or the row type of the ``Table`` (see ``collects_and_expected_type``).

    Returns:
        The problem (``_mismatch``), or ``None`` when every edge fits.
    """
    for source in sources:
        # the identity check first, since most edges carry exactly the input's type
        if expected is not source.type and expected.fits(source.type) is None:
            return _mismatch(node_id, port, source)
    return None


def bound_by_edges(
    ports: Mapping[str, Port], sources: Mapping[str, list[Edge] | None]
) -> dict[TypeVar, Any]:
    """Returns the type each type variable of a node's inputs gets from the edges into them.

    If the edges into two inputs that share a variable carry ``int`` and ``str``, the variable gets ``int | str``.

    Only an edge binds a variable. A constant, a default or a graph input binds nothing. A variable that no edge
    binds becomes its bound, or else ``Any``, when the ports are bound.
    """
    arriving: dict[TypeVar, list[Any]] = {}
    for name, port in ports.items():
        edge_sources = sources.get(name)
        if not port.whole.variables or not edge_sources:
            continue
        expected = collects_and_expected_type(port, edge_sources)[1]
        for source in edge_sources:
            for variable, hint in (expected.fits(source.type) or {}).items():
                arriving.setdefault(variable, []).append(hint)
    return {variable: union(hints) for variable, hints in arriving.items()}


def union(hints: Iterable[Any]) -> Any:
    """Returns the union of ``hints``, in order, such as ``int | str`` for ``int`` and ``str``, or the one hint when
    there is one. It's the type a value has when it may come from any of several edges."""
    return functools.reduce(operator.or_, hints)


def alike_unions(node_id: str, bound: Mapping[TypeVar, Any]) -> list[Problem]:
    """Returns a ``union_members_alike_bound`` for each type variable of ``node_id`` that its edges bind to a union
    whose members JSON writes alike, such as ``str | date``.

    ``@node`` refuses such a union where it is declared (``union_members_alike``). Its members were each declared on
    their own, so only the union the edges make is checked here.
    """
    found: list[Problem] = []
    for variable, hint in bound.items():
        joined = Type(hint)
        if len(joined.options) < 2:
            continue
        try:
            joined.check_members_apart()
        except NodeDeclarationError as error:
            (problem,) = error.problems
            # check_members_apart refuses only alike members, so anything else is conductor's own fault
            if problem.type != "union_members_alike" or problem.ctx is None:
                raise
            found.append(
                compile_problems.union_members_alike_bound(
                    node_id,
                    variable=variable.__name__,
                    type=str(problem.ctx["type"]),
                    member=str(problem.ctx["member"]),
                    alike=str(problem.ctx["alike"]),
                )
            )
    return found


def bind_ports(
    node_id: str, ports: Mapping[str, Port], variables: Mapping[TypeVar, Any]
) -> tuple[dict[str, Port], dict[str, list[Problem]]]:
    """Returns ``ports``, the inputs or outputs of ``node_id``, with their type variables bound as ``variables`` says.

    ``BoundDefaultValidator`` does the binding. It also checks each port's declared default against the bound
    type. A port whose default is refused keeps no default, and its problems are returned too, by name.
    """
    check = BoundDefaultValidator(node_id, variables)
    bound_ports: dict[str, Port] = {}
    refused: dict[str, list[Problem]] = {}
    for name, port in ports.items():
        try:
            bound_ports[name] = check(port)
        except InvalidCallError as error:
            bound_ports[name] = dataclasses.replace(
                port, hint=Type(port.hint).bind(variables).hint, default=REQUIRED
            )
            refused[name] = error.problems
    return bound_ports, refused


def field_type(value_type: Type, name: str) -> Type | None:
    """Returns the type of the field ``name`` of a value of type ``value_type``.

    Returns:
        For a ``TypedDict``, dataclass or pydantic model, the field's declared type. For a mapping, its value type.
        ``Any`` for a bare ``dict``, and for a value of any type. ``None`` when the type declares no such field,
        or declares no fields.
    """
    one = value_type.options[0] if len(value_type.options) == 1 else None
    if one is Any or one is dict:
        return UNTYPED
    if typing.get_origin(one) in (dict, Mapping):
        return Type(typing.get_args(one)[1])
    return Type(value_type.fields[name]) if name in value_type.fields else None


def taken_apart(whole: Type) -> tuple[Literal["table", "list"], list[str]] | None:
    """Returns what a value of ``whole`` gives when a node takes it apart into a ``Series`` of its rows or items.

    A problem uses this to suggest such a node.

    Returns:
        ``"table"`` or ``"list"``, and the fields of each row or item it gives. There are none for a table whose
        columns aren't known, or for a list whose items declare no fields. ``None`` for a type that's neither a table
        nor a list.
    """
    if whole.row is not None:
        return "table", list(whole.fields)
    item = _list_item(whole)
    return None if item is None else ("list", list(item.fields))


def type_in_message(value_type: Type, text: str) -> str:
    """Names a type in a ``type_mismatch`` message, or a ``type_mismatch_...`` one: by its values when it names them, else as ``text``.

    A ``Literal``, or a plain class with ``Param(choices=)``, is named by its values: ``Literal["ida", "bo"]`` is
    ``"ida" or "bo"``, where its id, ``str``, would say nothing of which values it takes. An enum, and a ``Literal``
    of an enum's members, keep their id, since the class is what an edge must give. Past five values the rest are
    counted: ``"a", "b", "c", "d", "e" or 295 more``.

    A type ``@node`` never read the choices of, like a host model's field, which is the host's own to check, is named
    as ``text`` when its choices can't be read, since a message never raises.
    """
    if any(issubclass(named, Enum) for named in value_type.classes):
        return text
    try:
        choices = value_type.choices
    except NodeDeclarationError:
        return text
    return text if choices is None else choices_in_message(choices)


def _list_item(whole: Type) -> Type | None:
    """Returns the item type of ``whole`` when it is a list and nothing else, such as ``str`` for ``list[str]``.

    A bare ``list`` gives ``Any``. ``None`` for any other type, a union with a list in it too.
    """
    one = whole.options[0] if len(whole.options) == 1 else None
    if one is list or typing.get_origin(one) is list:
        return Type(next(iter(typing.get_args(one)), Any))
    return None


def _mismatch(node_id: str, port: Port, edge: Edge) -> Problem:
    """Returns the ``type_mismatch`` problem for ``edge`` into ``port``.

    Where one mistake explains it, the problem says the fix. A whole table or list wired to an input that takes one
    value needs a node first that takes it apart into a ``Series``. A table input wired to rows that lack one of
    its columns needs that column added. A ``Series`` wired to an input that takes a list of its items needs the
    input declared a ``Series``.
    """
    written, expected = str(edge.wired_to), type_in_message(port.whole, port.whole.id)
    got_one = type_in_message(edge.type, edge.type.text)
    got = f"Series[{got_one}]" if edge.per_item else got_one
    if got == expected:
        # two types that read alike differ below the top, like tables whose columns differ only in their choices
        expected = f"{expected} with other choices or limits"
    parts = taken_apart(edge.type)
    if port.whole.row is not None:
        has = (edge.type.row or edge.type).fields
        missing = [column for column in port.whole.fields if column not in has]
        if has and missing:
            column_type = Type(port.whole.fields[missing[0]]).id
            return compile_problems.type_mismatch_missing_column(
                node_id,
                port.name,
                source=written,
                got=got,
                expected=expected,
                column=missing[0],
                column_type=column_type,
                has=list(has),
            )
    elif parts and not port.is_series and port.whole.refuses_as_a_list([]):
        return compile_problems.type_mismatch_whole_table_or_list(
            node_id,
            port.name,
            source=written,
            got=got,
            expected=expected,
            kind=parts[0],
            fields=parts[1],
        )
    item = _list_item(port.whole) if edge.per_item else None
    if item is not None and item.fits(edge.type) is not None:
        return compile_problems.type_mismatch_series_into_list(
            node_id, port.name, source=written, got=got, expected=expected, item=item.text
        )
    return compile_problems.type_mismatch(
        node_id, port.name, source=written, got=got, expected=expected
    )
