"""The exceptions conductor raises, and how it keeps a run's values out of what it reports.

Every ``ConductorError`` has a list of ``Problem``, just like a graph's problems. So a host has one type to
translate. Conductor can also raise Python's own exceptions, such as a ``TypeError`` or a ``KeyError``, and
pydantic's ``ValidationError``. Here is who meets what, and when:

    who                       what                                        when
    a node's developer        NodeDeclarationError (raised)               the module that declares the node is imported
    a graph's author          a Problem in graph.problems (not raised)    the graph is compiled
    a caller                  InvalidCallError (raised)                   graph.run, run.resume, ... is given a wrong value
    whoever reads a run       a Problem as run.cause (not raised)         a run ended early
                              RunError (raised)                           the run can't give what is read of it

A graph with problems is data, so an editor can show the problems while the graph is being drawn. A run that ends
early doesn't raise either: ``run.resume()`` returns the run, and ``run.cause`` says why it stopped. Only its outputs
can't be read.

The two exceptions a caller meets are told apart by whose fault it is. What the caller gave is refused with an
``InvalidCallError``. What the run can't give is a ``RunError``.

    ConductorError
    ├── NodeDeclarationError    a node was declared wrong; also a TypeError
    ├── InvalidCallError        a call on a graph or a run was given a value it can't use; also pydantic's
    │                           ValidationError, and so a ValueError
    ├── RunError                a run can't give what was read of it: it isn't complete, or a node spoiled a value in it
    └── NodeError               a node failed, with a message for people; not retried
        └── ExternalError         the outside world failed; retried

**What is retried.** A node can fail because of a bug or bad data. It can also fail because the outside world did,
with a network error, a rate limit or a server error. Only the second is worth trying again. A node says that a
failure is of this sort by raising ``ExternalError``, or by naming the client's exception classes in
``Policy(retry_on=...)``. Any other exception fails the call with ``execution_failed``, and is not retried.

**What a person is told.** A problem may be shown to anyone, since a host may stream problems to a browser. So a
problem never quotes a value a graph carries: a graph input or its default, a constant, an output, an answer or a
value in a saved run. Where a fault is inside such a value, the problem says where by list indexes, declared fields and
positions, never by the value's own dict keys. A problem never quotes the text of an exception other than a
``NodeError`` either, since it might quote a value. Such an exception from a node, a hook or an ``Upgrade``'s rewrite
goes to the ``conductor`` logger with its traceback, and the problem names only the exception's class:
``author_code_problem`` is that rule. ``value_free_errors`` does the same for pydantic's errors.

A problem may name what a developer or a host wrote: node ids, input, output and field names, places, waiting ids,
the limits a type declares and where a JSON text stops being JSON. A port name a ``compute_...`` hook returns is
among them, even one it builds from a constant: it is in every ``loc``, in ``describe()`` and on edges. A
``NodeError`` keeps its message and its ``ctx``, since the node's developer wrote them for people.

Asking a person isn't an error. A node raises ``Ask``, its call waits, and the run's status is ``waiting``.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import Annotated, Any, NamedTuple, Self, cast

from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError
from pydantic import Field as PydanticField
from pydantic_core import ErrorDetails, InitErrorDetails, PydanticCustomError, PydanticKnownError
from pydantic_core.core_schema import ErrorType

from conductor._internal.base import place_text, plain_json, writable_text
from conductor._internal.utils import comma_separated

from .error_types import OWN_ERRORS, QUOTING_KEYS, ConstantMessage
from .run_problems import external_failed, node_error
from .type import Problem

#: The ``conductor`` logger, where conductor logs what code a developer wrote raised, and what a host may want to
#: know about a run. Every module of conductor logs through it.
LOGGER = logging.getLogger("conductor")

#: The message that replaces one that might quote the value. Like pydantic's own, it has no final period, since a
#: problem's message quotes it as its reason.
_VALIDATOR_PREFIX = "The value did not pass its type's own check"


class OwnText(str):
    """A text conductor wrote into the ``ctx`` of a pydantic error it raised.

    Pydantic hands an error on as its type, its message and its ``ctx``, and doesn't say who raised it. A host's own
    check may raise any type, one of conductor's too, with a message that quotes the value. So conductor tells its own
    errors by the class of the texts in their ``ctx``, which pydantic keeps. A problem never holds one: its errors are
    written as plain JSON (``_written_error``), and what it names is read from there.
    """

    __slots__ = ()


def conductor_error(
    error_type: str, message: str, ctx: Mapping[str, Any] | None = None
) -> PydanticCustomError:
    """Makes a pydantic error whose message conductor wrote.

    Every fault conductor finds itself is made here, whether it refuses a value, a graph record or what a node returned.
    Conductor writes ``message`` to name only what a developer or a host wrote, such as a column of a row type, and
    never a value. So ``value_free_errors`` keeps it, where it replaces the message of an error a host's validator
    raised.

    Args:
        error_type: The error's type, one of ``OWN_ERRORS``, like ``"column_missing"``.
        message: The message, a template with ``{key}`` for each key of ``ctx``. With no ``ctx``, a ``ConstantMessage``
            where the error refuses a value: any other text is replaced, as a host's is.
        ctx: The values the message is made from.

    Returns:
        The error to raise.

    Raises:
        LookupError: ``OWN_ERRORS`` doesn't declare the type, or ``ctx`` lacks a key it says the type has.
    """
    given = ctx or {}
    if missing := set(OWN_ERRORS[error_type]) - given.keys():
        raise LookupError(f"the ctx of '{error_type}' lacks {comma_separated(sorted(missing))}")
    return in_conductors_words(error_type, message, given)


def in_conductors_words(
    error_type: str, message: str, ctx: Mapping[str, Any] = MappingProxyType({})
) -> PydanticCustomError:
    """Makes a pydantic error whose message conductor wrote for a fault someone else named, by that fault's type.

    It is for a fault pydantic or ``@node`` found, whose message quotes a value or lacks something. Conductor's own
    faults are made by ``conductor_error``.
    """
    return PydanticCustomError(
        error_type, str(message), {key: _as_own(value) for key, value in ctx.items()} or None
    )


def _as_own(value: Any) -> Any:
    """Returns a value of a ``ctx`` conductor wrote with each text, alone or in a list of names, as an ``OwnText``."""
    if isinstance(value, str):
        return OwnText(value)
    return [_as_own(name) for name in value] if isinstance(value, list) else value


def is_conductor_error(fault: ErrorDetails) -> bool:
    """Says whether conductor raised one of pydantic's errors, with ``conductor_error`` or ``in_conductors_words``.

    Only such an error's message and ``ctx`` are conductor's own words, so only they are read as conductor wrote
    them: its message is kept, and a ``column`` in its ``ctx`` names a table's column.

    The type alone doesn't say it, since a host's own check may raise ``not_a_choice`` too. An error of conductor's
    has an ``OwnText`` in its ``ctx``. One that names nothing has no ``ctx``, and a ``ConstantMessage``.
    """
    ctx = fault.get("ctx")
    if not ctx:
        return fault["msg"] in ConstantMessage
    return any(
        isinstance(text, OwnText)
        for value in ctx.values()
        for text in (value if isinstance(value, list) else [value])
    )


def raised_again(fault: ErrorDetails, loc: tuple[int | str, ...] | None = None) -> InitErrorDetails:
    """Returns one of pydantic's errors as it can be raised again, beside an error of conductor's own or at another
    place.

    Pydantic raises again only an error whose type it knows, so each is given as the custom error of its own type,
    message and ``ctx``.

    Args:
        fault: The error, as pydantic gave it.
        loc: Where the error is, when not where pydantic found it. A ``Series`` checked without its ``SKIPPED`` items
            puts each error back at its item's own index.
    """
    error = PydanticCustomError(fault["type"], fault["msg"], fault.get("ctx"))
    return {"type": error, "loc": fault["loc"] if loc is None else loc, "input": fault["input"]}


def no_json_form(reason: ConstantMessage = ConstantMessage.NO_JSON_FORM) -> PydanticCustomError:
    """The refusal of a value that can't be written as JSON, such as a ``str`` with a lone surrogate, or an object
    held in memory that pydantic only checks with ``isinstance``.

    Args:
        reason: The message. A frame given where the type is no table says how to give it instead, and a list of
            choices says that one of them can't be written.
    """
    return conductor_error("no_json_form", reason)


def saved_lists_disagree(fault: str) -> PydanticCustomError:
    """The refusal of a saved run whose lists don't agree with each other or with the graph.

    Args:
        fault: What disagrees, naming only outputs, call numbers and counts. The message is this text alone.
    """
    return conductor_error("saved_lists_disagree", "{fault}", {"fault": fault})


class CellFault(NamedTuple):
    """Why a table can't keep a column.

    Attributes:
        type: The type of the error that says so, such as ``"cell_nested_too_deep"``.
        reason: The fault in words, a template with ``{key}`` for each key of ``ctx``.
        ctx: What a sentence of a host's may name beside the column and the type, such as the key a value may leave out.
    """

    type: str
    reason: str
    ctx: Mapping[str, str] = MappingProxyType({})


def cell_not_kept(
    column: str, cell: str, fault: CellFault, fix: str = "Give the column a type a table keeps"
) -> PydanticCustomError:
    """The refusal of a table's column of a type a table doesn't keep, or with a cell that wouldn't stay equal.

    Args:
        column: The column's name.
        cell: The type, in the column's type, that a table doesn't keep, such as ``Any``.
        fault: Why a table doesn't keep it. Its type is the error's.
        fix: What to do about it, before the advice every such error ends with: pass the rows as a ``Series``.
    """
    return conductor_error(
        fault.type,
        f"column '{{column}}' holds {{cell}}, which a table doesn't keep as it is: {fault.reason}. {fix}"
        ", or pass the rows as a Series, a list that keeps each value as it is",
        {"column": column, "cell": cell, **fault.ctx},
    )


def cell_type_not_kept(column: str, cell: str, fault: CellFault) -> PydanticCustomError:
    """The error of a ``table_cell_not_kept`` problem, for a column of a type a table doesn't keep.

    It has the type and the ``ctx`` a run's refusal of the column has (``cell_not_kept``), and says the fault alone,
    since the problem's message says the rest.
    """
    return conductor_error(fault.type, fault.reason, {"column": column, "cell": cell, **fault.ctx})


def cell_of_another_type(column: str, cell: str, given: str) -> PydanticCustomError:
    """The refusal of a column of a table someone gives, with a value its type would read as another one.

    Args:
        column: The column's name.
        cell: The column's type, such as ``str``.
        given: The class of the value, such as ``date``.
    """
    return conductor_error(
        "cell_of_another_type",
        "column '{column}' of type {cell} has a value of type {given}, which isn't what that type takes there. Give a"
        " value the type takes, or give the value as text",
        {"column": column, "cell": cell, "given": given},
    )


def cell_became_text(column: str, given: str) -> PydanticCustomError:
    """The refusal of a column of a table inside another value, with a value that is text in that value's JSON.

    Args:
        column: The column's name.
        given: The class of the value, such as ``date``.
    """
    return conductor_error(
        "cell_became_text",
        "column '{column}' has a value of type {given}, which became text, since a table inside another value is given"
        " as JSON. Name that type in the table's row type, give the table to an input or an output of its own, or give"
        " the value as text",
        {"column": column, "given": given},
    )


def bool_is_not_a_number() -> PydanticCustomError:
    """The refusal of ``True`` or ``False`` where a number is due, as an ``int``, a ``float``, or a ``Literal``
    or an enum that names a number.

    Pydantic takes ``True`` as the number 1 when it reads laxly, so the rules a type's check is built with raise
    this for a ``bool`` (``with_rules``). Read strictly, pydantic refuses a ``bool`` for an ``int`` or a ``float``
    itself, with ``int_type`` or ``float_type``, and every error of a problem's ``ctx.errors`` is written with this
    one in its place (``_as_conductor_names_it``). So a problem names the fault with one type, whichever check found
    it. A pydantic error conductor doesn't write into a problem keeps pydantic's type, such as the one
    ``Policy(retries=True)`` raises.
    """
    return conductor_error("bool_is_not_a_number", ConstantMessage.A_BOOL_IS_NOT_A_NUMBER)


def number_is_not_a_date() -> PydanticCustomError:
    """The refusal of a number written as text, such as ``"20260102"``, where a ``date`` or a ``datetime`` is due.

    Pydantic takes such a text as a count of seconds or milliseconds since 1970, so ``"20260102"`` would be
    1970-08-23. The rules a type's check is built with refuse it (``with_rules``).
    """
    return conductor_error("number_is_not_a_date", ConstantMessage.A_NUMBER_IS_NOT_A_DATE)


def set_has_no_order() -> PydanticCustomError:
    """The refusal of a set where a value is read from its JSON form, written into a graph record, or given for a
    ``Series``.

    A set's order changes from one process to the next, so its items would come in a different order each time,
    and the same set would be written as a different JSON text.
    """
    return conductor_error("set_has_no_order", ConstantMessage.SET_HAS_NO_ORDER)


def value_free_errors(faults: Iterable[ErrorDetails]) -> list[dict[str, Any]]:
    """Returns pydantic's errors with nothing of the refused value left in them.

    A problem's ``ctx.errors`` is made from this. Each error keeps its ``type``. Its ``loc`` is emptied, since
    pydantic's ``loc`` may contain a key of the value. A caller that knows the type puts back the steps the type
    declares (``Type.refusal``). Its ``msg`` and its ``ctx`` are kept when conductor wrote them, or when pydantic
    wrote them about the type, as a limit's are: ``{"ge": 3}`` is the type's, and lets a host write its own message
    by the type. Of pydantic's ``ctx`` only the keys its message reads are kept (``_ctx_its_message_reads``). Any
    other message is replaced and its ``ctx`` dropped: one a host's validator raised, whatever type it gives, and one
    of pydantic's that quotes the value or an exception's text, like ``value_error``'s. Pydantic's strict refusal of
    a ``bool`` for a number, ``int_type`` or ``float_type``, is written as ``bool_is_not_a_number``
    (``_as_conductor_names_it``).

    For example, an ``Annotated[int, Param(ge=3)]`` refusing ``1`` gives::

        [{"type": "greater_than_equal", "loc": [], "msg": "Input should be greater than or equal to 3", "ctx": {"ge": 3}}]

    Args:
        faults: The errors, as ``ValidationError.errors()`` gives them.

    Returns:
        One dict per error, with the keys ``type``, ``loc`` and ``msg``, and ``ctx`` when it is kept and not empty.
    """
    return [_value_free(fault) for fault in faults]


def _value_free(fault: ErrorDetails) -> dict[str, Any]:
    """Returns one of pydantic's errors with nothing of the refused value left in it, as ``value_free_errors`` says."""
    if (own := _as_conductor_names_it(fault)) is not None:
        return shape_error(own)
    if _message_holds_no_value(fault):
        return _written_error(fault["type"], [], fault["msg"], _ctx_its_message_reads(fault))
    return _written_error(fault["type"], [], _VALIDATOR_PREFIX, {})


def shape_error(
    fault: ErrorDetails | PydanticCustomError | PydanticKnownError, loc: Iterable[str | int] = ()
) -> dict[str, Any]:
    """Returns one error of a problem's ``ctx.errors`` for a fault in the shape of what a host or a developer wrote.

    Such a fault is in a graph record, in what a ``compute_...`` hook or an ``Upgrade``'s rewrite returned, in what a
    node returned, or in a saved run's lists. So its message and ``ctx`` are kept as pydantic or conductor wrote them:
    they name what was written, such as a node id, and never a value. A record's fault inside a constant is the one
    that could quote a value, and ``NodeRecord`` frees it of the value where it reads the constant (``_CARRIED``,
    ``_one_fault`` in ``record/node.py``), so it reaches here without one. Its ``loc`` is ``loc``,
    the steps from where the problem's own ``loc`` points, often none. A fault found outside a pydantic schema, such as
    a key written twice in a record's text, is given as the error pydantic or conductor would raise for it.
    Pydantic's strict refusal of a ``bool`` for a number is named ``bool_is_not_a_number``
    (``_as_conductor_names_it``), as ``value_free_errors`` names it.

    For example, ``shape_error(conductor_error("repeated_key", "a key is written twice in one object"))`` is
    ``{"type": "repeated_key", "loc": [], "msg": "a key is written twice in one object"}``.
    """
    if not isinstance(fault, (PydanticCustomError, PydanticKnownError)):
        own = _as_conductor_names_it(fault)
        if own is None:
            return _written_error(fault["type"], list(loc), fault["msg"], fault.get("ctx", {}))
        fault = own
    return _written_error(fault.type, list(loc), fault.message(), fault.context or {})


def shape_problem(
    fault: ErrorDetails | PydanticCustomError | PydanticKnownError, *loc: str | int
) -> Problem:
    """Returns the problem for a fault in the shape of a graph record a host sent: the fault itself, at ``loc``.

    Its ``type``, ``msg`` and ``ctx`` are the error's, as ``shape_error`` writes it, so the problem reads as pydantic's
    own error for the record does. Say a node has the key ``vaules``. The problem is ``extra_forbidden`` at
    ``("nodes", "a", "vaules")``. No ``ProblemKind`` makes it, since a kind is one of conductor's own sentences.
    """
    error = shape_error(fault)
    return Problem(type=error["type"], loc=loc, msg=error["msg"], ctx=error.get("ctx", {}))


def _as_conductor_names_it(fault: ErrorDetails) -> PydanticCustomError | None:
    """Returns the error conductor names one of pydantic's errors with, or ``None`` when it keeps pydantic's own.

    Pydantic's strict check refuses ``True`` or ``False`` for an ``int`` or a ``float`` as ``int_type`` or
    ``float_type``, and conductor names that fault ``bool_is_not_a_number``, the type its own rule raises where
    pydantic would take the ``bool`` as a number. Only the error's type and its input are read, not who raised it,
    so a host's own validator that raises ``int_type`` for a ``bool`` is named so too.
    """
    if fault["type"] in ("int_type", "float_type") and type(fault.get("input")) is bool:
        return bool_is_not_a_number()
    return None


def argument_errors(
    error: ValidationError, arguments: Mapping[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    """Returns the faults pydantic found in the arguments a developer gave one of conductor's own functions, by
    argument, each as ``shape_error`` writes it, its ``loc`` the steps inside the argument.

    ``make_graph``, ``@node``, ``subgraph`` and ``NodeRegistry`` check their arguments this way. A key of a mapping
    that isn't text is part of what was given, and pydantic writes it into a ``loc`` as text, its ``repr`` for an
    object, at any depth. So the key's own fault stops at it, ``[..., "[key]"]``, and a fault in the value under such
    a key is left out (``_steps_given``).

    Args:
        error: What pydantic raised, for a schema whose fields are the arguments.
        arguments: The arguments, by name.
    """
    faults: dict[str, list[dict[str, Any]]] = {}
    for fault in error.errors():
        argument, *steps = fault["loc"]
        given = _steps_given(arguments[str(argument)], steps)
        if given is not None:
            faults.setdefault(str(argument), []).append(shape_error(fault, given))
    return faults


def arguments_reason(faults: list[dict[str, Any]]) -> str:
    """Returns every fault in the arguments of a declaration as one text, each after the argument it is in.

    For a bad id and ``tags="ab"`` it is ``"id: 'a.b' isn't a valid name. ...; tags: 'str' instances are not
    allowed as a Sequence value"``.

    Args:
        faults: The faults, each as ``shape_error`` writes it, its ``loc`` starting with the argument.
    """
    return "; ".join(f"{fault['loc'][0]}: {fault['msg']}" for fault in faults)


def _steps_given(given: Any, steps: list[str | int]) -> list[str | int] | None:
    """Returns the steps of a fault's ``loc`` that name a place in ``given``, walking ``given`` along them.

    A step is a field of a dataclass or a model, by its name, a key of a mapping, as text, or an index of a sequence.
    Pydantic's label of a union's member, ``"dict"`` or ``"list"`` in a ``JsonValue``, names no place and is left
    out, so ``{"a": [1, (2,)]}`` is refused at ``["a", 1]``. A step that is neither is a key that isn't text: its own
    fault ends at ``"[key]"``, and a fault under it gives ``None``. So ``Upgrade(renamed_inputs={1: "x"})`` is
    refused at ``["renamed_inputs", "[key]"]``. A step into anything else is kept as pydantic wrote it.
    """
    kept: list[str | int] = []
    for at, step in enumerate(steps):
        if step == "[key]":
            return [*kept, "[key]"]
        if isinstance(given, BaseModel) or (
            dataclasses.is_dataclass(given) and not isinstance(given, type)
        ):
            if not (isinstance(step, str) and hasattr(given, step)):
                return [*kept, *steps[at:]]
            kept.append(step)
            given = getattr(given, step)
        elif isinstance(given, Mapping):
            if isinstance(step, str) and step in given:
                kept.append(step)
                given = given[step]
            elif step != "dict":
                return [*kept, "[key]"] if steps[at + 1 :] == ["[key]"] else None
        elif isinstance(given, Sequence) and not isinstance(given, (str, bytes)):
            if isinstance(step, int):
                kept.append(step)
                given = given[step]
            elif step != "list":
                return [*kept, *steps[at:]]
        else:
            return [*kept, *steps[at:]]
    return kept


def _ctx_its_message_reads(fault: ErrorDetails) -> Mapping[str, Any]:
    """Returns the ``ctx`` of an error whose message is kept, with only the keys its message is made from.

    A message that matches pydantic's own proves only the keys it reads. A host's validator may raise
    ``PydanticCustomError("greater_than", "Input should be greater than {gt}", {"gt": 0, "seen": value})``: the
    message is pydantic's, and ``seen`` holds the value. So for one of pydantic's errors a key is kept only when
    pydantic's message for the error's type changes, or can't be written, without it. A ``ctx`` conductor wrote is
    kept whole: conductor names in it only what a developer wrote.
    """
    ctx = fault.get("ctx", {})
    if is_conductor_error(fault):
        return ctx

    def message(given: Mapping[str, Any]) -> str | None:
        try:
            return PydanticKnownError(cast(ErrorType, fault["type"]), dict(given) or None).message()
        except (KeyError, TypeError):
            return None

    whole = message(ctx)
    return {
        key: value
        for key, value in ctx.items()
        if message({other: kept for other, kept in ctx.items() if other != key}) != whole
    }


def _written_error(
    error_type: str, loc: list[str | int], msg: str, ctx: Mapping[str, Any]
) -> dict[str, Any]:
    """Returns one error of a problem's ``ctx.errors``, with ``ctx`` as plain JSON, and left out when it is empty."""
    written: dict[str, Any] = {"type": error_type, "loc": loc, "msg": msg}
    if ctx:
        written["ctx"] = plain_json(dict(ctx))
    return written


def _message_holds_no_value(fault: ErrorDetails) -> bool:
    """Says whether one error's message was written by conductor, or by pydantic about the type, so it quotes no value.

    A message is pydantic's only when pydantic writes that same text for the error's type and ``ctx``, for a value
    read from Python or from JSON. The type alone proves nothing, since a host's validator may raise
    ``PydanticCustomError("value_error", f"{value} is bad")``.

    A host that puts its value in the ``ctx`` of one of pydantic's own errors on purpose, as
    ``PydanticKnownError("greater_than", {"gt": value})``, gets pydantic's own text back, value included.
    """
    if is_conductor_error(fault):
        return True
    ctx = fault.get("ctx", {})
    if QUOTING_KEYS & ctx.keys():
        return False
    known: InitErrorDetails = {"type": cast(ErrorType, fault["type"]), "loc": (), "input": None}
    if ctx:
        known["ctx"] = ctx
    try:
        # pydantic words some errors one way for a Python value and another for JSON: a list is an array there
        return fault["msg"] in {
            ValidationError.from_exception_data("", [known], input_type=read_from).errors()[0][
                "msg"
            ]
            for read_from in ("python", "json")
        }
    # the type is any text a validator gave: one pydantic doesn't know (KeyError), or a ctx without the keys its
    # message needs (TypeError)
    except (KeyError, TypeError):
        return False


#: Checks the ``ctx`` a node gives its ``NodeError``. It may only have JSON values, since a problem is saved and
#: sent as JSON.
_CTX = TypeAdapter(dict[str, JsonValue])

#: Reads the ``retry_after`` of an ``ExternalError`` where the error is made.
_RETRY_AFTER: TypeAdapter[float | None] = TypeAdapter(
    Annotated[float | None, PydanticField(ge=0, allow_inf_nan=False, strict=True)]
)


class ConductorError(Exception):
    """The base class of every exception conductor raises.

    Each one says what went wrong as a list of ``Problem``. So a host translates an exception the same way
    it translates a graph's problems.

    Attributes:
        problems: What went wrong, in the order it was found.
    """

    def __init__(self, problems: Iterable[Problem], text: str) -> None:
        """Makes the exception from its problems.

        Args:
            problems: What went wrong.
            text: The exception's text, made from the problems, for whoever reads a traceback.
        """
        self.problems = list(problems)
        super().__init__(text)

    def __reduce__(self) -> tuple[Any, ...]:
        """Pickles the exception as its class, its text and its problems, so a worker process can send it back.

        Python's own pickling calls the class again with the exception's text, which a subclass's ``__init__``
        doesn't take. So the exception is made again without calling ``__init__``, and its problems are put back.
        """
        return type(self).__new__, (type(self), *self.args), self.__dict__


class NodeDeclarationError(ConductorError, TypeError):
    """A node or a type was declared wrong. It is raised as soon as the module that declares it is imported.

    Here the parameter of ``fetch`` has no type::

        @node("fetch", title="Fetch", description="Fetches a page.")
        def fetch(url) -> str: ...
        # NodeDeclarationError: fetch (version 1).url: the input has no type hint. ...

    ``@node``, ``subgraph``, ``Param``, ``@host_type`` and ``NodeRegistry`` raise it. Only the node's developer can
    fix it, in code, so it is an exception rather than one of a graph's problems. Its type, like ``input_without_type``, is
    ``error.problems[0].type``, and it stays the same between versions.

    The problem's ``loc`` says where the fault is: ``("fetch",)`` for the node, and ``("fetch", "url")`` for one of its
    inputs or outputs. It is ``()`` for a fault that is about no one node, such as
    a ``@host_type`` or two registries that disagree. The error's text is the ``loc``, written as a place is, with
    the node's version after its id, like ``fetch (version 2).url``, and then the message. So two versions of one node
    read apart.

    ``loc[0]`` is the node definition's id, such as ``"upper"``. The version is in the text only. The text doesn't name
    the function; the traceback's decorator line shows it.

    Attributes:
        problems: One problem, whose ``type`` is like ``input_without_type`` above. Every type is in
            ``DECLARATION_PROBLEMS``, but for ``ask_not_declared``, which a run can stop on too, so it is in
            ``PROBLEMS``. ``python -m conductor.about problems`` has each with an example.
    """

    def __init__(self, problem: Problem, *place: str, version: int | None = None) -> None:
        """Makes the error from its problem, with ``place`` in front of the problem's ``loc``.

        A fault found in one input is raised first with the input's name, like ``("url",)``. The code that checks the
        whole node then raises it again from the same problem, with the node's id in front and its version:
        ``("fetch", "url")``, written ``fetch (version 1).url``.

        Args:
            problem: The fault, as its kind makes it.
            place: Where it is, outermost first, when the code that finds it knows: a node's id, a port's name.
            version: The node's version, given with the node's id. ``None`` while the fault is placed only in a
                port, before the code that checks the whole node puts the node in front.
        """
        located = problem.model_copy(update={"loc": (*place, *problem.loc)})
        text = located.msg
        if located.loc:
            # a declaration's loc is a node's id, then maybe one of its ports
            node, *inside = located.loc
            named = str(node) if version is None else f"{node} (version {version})"
            text = f"{place_text((named,), *map(str, inside))}: {located.msg}"
        super().__init__([located], text)


class InvalidCallError(ValidationError, ConductorError):
    """A value given to conductor was refused, and nothing was done with it.

    Say a graph's input ``n`` is an ``int``. Then ``graph.run({"n": "many"})`` raises it, with one ``invalid_input``
    problem. It is raised before anything runs, and the run the caller has stays as it was. A call's arguments are
    checked in stages, and the first stage that finds a fault raises with every problem of that stage. So
    ``graph.run({"n": "many"}, max_items=0)`` raises only ``invalid_limit``.

    It is also pydantic's ``ValidationError``, and so a ``ValueError``. ``except ValidationError`` catches it, and
    ``errors()`` gives one of pydantic's errors per problem, with the problem's ``type``, ``loc`` and ``msg``. Each
    error's ``ctx`` is the problem's ``ctx`` with the message added under ``msg``, since pydantic makes an error's
    message from its ``ctx``; no kind of problem has a ``ctx`` key of that name. Nothing it carries quotes a refused
    value, and its ``input`` is always ``None``. Neither ``NodeDeclarationError`` nor ``NodeError`` is a
    ``ValidationError``: one is a developer's fault and the other a node's failure, not a refused value.

    What it carries can always be written as JSON. A name or an id a caller gives may have half of an emoji's pair in
    it, a lone surrogate, which JSON can't write. The problem that names it has it as its escape: ``"a\\ud83d"``, a
    backslash and five characters after the ``a``.

    Most calls a host makes can raise it: ``graph.run``, ``graph.with_inputs``, ``run.resume``, ``run.stream``,
    ``run.with_answers``, ``run.with_inputs``, ``run.again``, ``Run.from_json``, ``Graph.compile``
    (for JSON that isn't a graph record), ``read_json``, ``registry.upgrade`` and ``make_graph``.

    Every validator raises it when it refuses a value from outside. A value that came from a graph or a run, not
    from a caller, isn't raised. Compiling puts its problems in ``graph.problems``, and a run keeps the problem as
    the outcome of the call it belongs to.

    Attributes:
        problems: What is wrong, in the order it was found.
    """

    def __new__(cls, *args: Any) -> Self:
        """Makes the exception from its problems: ``InvalidCallError(problems)``.

        Pydantic makes it too, with its own four arguments, when it copies or unpickles one. Those are passed on.
        """
        if len(args) != 1:
            return super().__new__(cls, *args)
        (problems,) = args
        return cls.from_exception_data(
            cls.__name__,
            [
                {
                    # pydantic fills an error's message in from its ctx, so a message with braces in it is
                    # kept only as the last ctx value, filled into a template that reads nothing else
                    "type": PydanticCustomError(
                        _writable(problem.type),
                        "{msg}",
                        _writable({**problem.ctx, "msg": problem.msg}),
                    ),
                    "loc": tuple(_writable(step) for step in problem.loc),
                    "input": None,
                }
                for problem in problems
            ],
            hide_input=True,
        )

    def __init__(self, *args: Any) -> None:
        """Does nothing: ``__new__`` made the exception, and its problems are read from pydantic's errors."""

    # ConductorError's __init__ stores its problems, but pydantic's errors are what this class pickles and copies,
    # so the problems are read from them
    @property
    def problems(self) -> list[Problem]:  # type: ignore[override]
        """What is wrong, in the order it was found: each of pydantic's errors, without the ``msg`` in its ``ctx``."""
        return [
            Problem.model_construct(
                type=error["type"],
                loc=error["loc"],
                msg=error["msg"],
                ctx={key: value for key, value in error["ctx"].items() if key != "msg"},
            )
            for error in self.errors(include_url=False, include_input=False)
        ]

    def __str__(self) -> str:
        """The problems, one per line, each with its ``loc``, its type and its message."""
        problems = self.problems
        return "\n".join(
            [
                f"{len(problems)} problem(s):",
                *(
                    f"  {_loc_text(problem)} — {problem.type}: {problem.msg}"
                    if problem.loc
                    else f"  {problem.type}: {problem.msg}"
                    for problem in problems
                ),
            ]
        )


def _loc_text(problem: Problem) -> str:
    """Returns a problem's ``loc`` as an error's text writes it, such as ``"inputs.n"`` or ``"fetch.1"``."""
    return ".".join(map(str, problem.loc))


def _writable(value: Any) -> Any:
    """Returns a part of a problem with each lone surrogate in its texts written as its escape, such as ``\\ud83d``.

    Neither JSON nor pydantic's errors can hold a lone surrogate. Any other value is returned as it is.
    """
    if isinstance(value, str):
        return writable_text(value)
    if isinstance(value, Mapping):
        return {_writable(key): _writable(part) for key, part in value.items()}
    if isinstance(value, list):
        return [_writable(part) for part in value]
    return value


class RunError(ConductorError):
    """A run can't give what was read of it: it isn't complete, or a node spoiled a value in it.

    ``run.outputs`` and ``run.outputs_to_json()`` raise it for a run that isn't complete, whatever its status. Say the
    node ``fetch`` raised a ``KeyError``. The run is ``failed``, and reading its outputs raises ``RunError: fetch: The
    node raised KeyError. ...``. ``run.to_json()``, ``run.outputs_to_json()`` and
    ``run.results_to_json()`` raise it for a value JSON can't write, which a node has put there. So do ``run.waiting`` and
    ``run.asked`` for one in what a person is shown.

    It isn't pydantic's ``ValidationError``, as ``InvalidCallError`` is, since nothing the caller gave was refused. So a
    web host that answers a ``ValidationError`` with a 422 answers this one as any other error of the server.

    Its text begins with the problem's ``loc`` (``fetch.1`` is the call for the second item), and quotes no text of the
    node's exception, as a problem never does. When the node's function raised in this process, the error is raised from
    the node's traceback, as text, so whoever reads this error's traceback sees both. A run read back with
    ``Run.from_json`` has none.

    To read a run that may not be complete, look at ``run.status`` first. ``run.results`` has the outputs so far.

    Attributes:
        problems: One problem. For the outputs of a run that ended early or was ended, it is ``run.cause``. For one that
            is ``ready``, ``waiting`` or ``running``, it is ``run_not_complete``. For a value a node spoiled, it is
            ``run_unwritable``, ``run_unwritable_message`` or ``question_unwritable``.
    """

    def __init__(self, problem: Problem) -> None:
        """Makes the error from why the run can't give what was read."""
        text = f"{_loc_text(problem)}: {problem.msg}" if problem.loc else problem.msg
        super().__init__([problem], text)


class NodeTracebackError(Exception):
    """The traceback of what a node raised, as text. A ``RunError`` is raised from it, so Python shows it above.

    A run keeps the text and not the exception, whose frames hold every variable of the call and of the code that ran the
    graph. ``concurrent.futures`` shows the traceback of another process the same way.
    """

    def __str__(self) -> str:
        """The traceback, on lines of its own."""
        (text,) = self.args
        return f"\n{text}"


class NodeError(ConductorError):
    """Raised by a node when it fails, with a message for people.

    For example::

        raise NodeError("The document could not be read.", type="unreadable", ctx={"pages": 0})

    The error carries one problem, made when it is raised: ``Problem(type="unreadable", loc=(), msg="The document
    could not be read.", ctx={"pages": 0})``. The call fails with that problem, and conductor fills in its ``loc``
    with the node and the item indexes. Without a ``type``, it is ``node_error``. For a kind of problem a package
    declares on a ``ProblemCatalogue``, ``NodeError.from_problem(kind(...))`` makes the error from the problem.

    A ``NodeError`` is never retried. For a failure of the outside world, raise ``ExternalError``.

    A run is saved with the problem, so all of it can be written as JSON. Half of an emoji's pair in a text, a lone
    surrogate, is kept as its escape: a backslash and ``ud83d``, for example.

    Attributes:
        problems: The one problem, with an empty ``loc``. Its ``type``, its ``msg`` and its ``ctx`` are what the
            error was given, with the values, as JSON, that a host can make its own message from.

    Raises:
        pydantic.ValidationError: ``ctx`` has a value that isn't JSON, such as an object, a set or a tuple. It is
            raised from the node's own ``raise``, so the call fails with ``execution_failed``.
    """

    def __init__(
        self,
        message: str,
        *,
        type: str = node_error.type,
        ctx: Mapping[str, JsonValue] = MappingProxyType({}),
    ) -> None:
        problem = Problem.model_construct(
            type=_writable(type),
            loc=(),
            msg=_writable(message),
            ctx=_writable(_CTX.validate_python(ctx)),
        )
        super().__init__([problem], problem.msg)

    @classmethod
    def from_problem(cls, problem: Problem) -> Self:
        """Makes the error from a problem of a kind a package declares, with its type, its message and its ``ctx``.

        A node package that declares the types its nodes fail with on a ``ProblemCatalogue`` raises each from its
        kind, so the type, the message and the ``ctx`` are written once::

            raise NodeError.from_problem(not_a_whole_number(text=text))

        ``ExternalError.from_problem`` makes an ``ExternalError`` the same way, for a failure that is retried. A
        subclass whose ``__init__`` takes other parameters overrides it, since it calls the class with
        ``NodeError``'s.

        Args:
            problem: The problem, made by calling a kind of problem.

        Raises:
            TypeError: The problem has a ``loc``: its kind was called with a part of ``loc``, which conductor fills in
                from the call.
            pydantic.ValidationError: Its ``ctx`` has a value that isn't JSON, as for ``NodeError(ctx=...)``.
        """
        if problem.loc:
            raise TypeError(
                f"{problem.type}: a node's problem has no loc, since conductor fills in the call's; declare the kind "
                "with keyword-only parameters alone"
            )
        return cls(problem.msg, type=problem.type, ctx=problem.ctx)


class ExternalError(NodeError):
    """Raised by a node when the outside world failed, such as a network error, a rate limit or a server error.

    It is retried, as the node's ``Policy`` says. Without a ``type``, it is ``external_failed``. An exception
    whose class is named in the policy's ``retry_on`` is retried the same way, and fails with ``external_failed``
    and a general message.

    A service that says how long to wait, as with a ``Retry-After`` header, is given that long::

        raise ExternalError("The service asked for a pause.", retry_after=30.0)

    The next attempt then waits 30 seconds, whatever the policy's ``retry_delay`` says. It is one of the policy's
    ``retries`` like any other, so with none left the call fails at once.

    Don't raise it for a bug in the node or for a value it can't use. Trying again would only fail the same way.

    A subclass may set ``retry_after`` itself, or have it as a property. One that isn't a number of seconds of 0 or more
    is logged as a warning, and the policy's own delay holds.

    Attributes:
        retry_after: How many seconds the next attempt waits. ``None`` for the policy's own delay.

    Raises:
        pydantic.ValidationError: ``retry_after`` isn't a number of seconds of 0 or more, or ``ctx`` has a value that
            isn't JSON. It is raised from the node's own ``raise``, so the call fails with ``execution_failed``.
    """

    retry_after: float | None = None

    def __init__(
        self,
        message: str,
        *,
        type: str = external_failed.type,
        ctx: Mapping[str, JsonValue] = MappingProxyType({}),
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message, type=type, ctx=ctx)
        # set only when it is given, so what a subclass set or declares itself stands
        if retry_after is not None:
            self.retry_after = _RETRY_AFTER.validate_python(retry_after)

    @classmethod
    def from_problem(cls, problem: Problem, *, retry_after: float | None = None) -> Self:
        """Makes the error from a problem of a kind a package declares, as ``NodeError.from_problem`` does.

        Args:
            problem: The problem, made by calling a kind of problem.
            retry_after: How many seconds the next attempt waits. ``None`` for the policy's own delay.

        Raises:
            TypeError: The problem has a ``loc``.
            pydantic.ValidationError: ``retry_after`` isn't a number of seconds of 0 or more, or the problem's ``ctx``
                has a value that isn't JSON.
        """
        error = super().from_problem(problem)
        if retry_after is not None:
            error.retry_after = _RETRY_AFTER.validate_python(retry_after)
        return error


def seconds_to_wait(error: BaseException, logged: set[type[BaseException]]) -> float | None:
    """Returns how many seconds the next attempt waits after ``error``, or ``None`` for the policy's own delay.

    That is the ``retry_after`` of an ``ExternalError``. A subclass may have set it to anything, or read it from
    somewhere that raises. That is no reason to fail a call that can be tried again, so it is logged as a warning, and
    the result is ``None``.

    Args:
        error: What an attempt raised.
        logged: The classes a warning was logged for. Each is logged once, and added.
    """
    if not isinstance(error, ExternalError):
        return None
    raised: Exception | None = None
    try:
        return _RETRY_AFTER.validate_python(error.retry_after)
    except ValidationError:
        pass
    # reading it is the host's own code, so its traceback helps
    except Exception as reading:
        raised = reading
    if type(error) not in logged:
        logged.add(type(error))
        LOGGER.warning(
            "the retry_after of %s isn't a number of seconds of 0 or more, so the policy's delay holds",
            type(error).__name__,
            exc_info=raised,
        )
    return None


def author_code_problem(
    error: BaseException,
    log_message: str,
    *log_args: object,
    raised: Callable[..., Problem],
    failed: Callable[..., Problem] | None = None,
    log_level: int = logging.ERROR,
) -> Problem:
    """Returns the problem for an exception that code a developer wrote raised, and logs it if it isn't a ``NodeError``.

    Conductor calls code it didn't write: a node's function, a ``compute_...`` hook, the ``rewrite`` of an
    ``Upgrade``, and a type's own JSON writing. That code may raise anything, and conductor reports it by one rule.

    A ``NodeError`` keeps its type, message and ``ctx``, since its developer wrote them for people. With ``failed``,
    they go into that kind's ``ctx``: ``failed`` is called with ``reason`` (the message), ``error`` (the type) and
    ``error_ctx`` (the ``ctx``, or ``None`` when it is empty). Without it, the ``NodeError``'s own problem is the
    problem, as when a node's call fails.

    Any other exception might quote a value in its text. So it goes to the ``conductor`` logger with its traceback,
    and ``raised`` is called with ``error``, the exception's class name, and nothing else of it.

    Args:
        error: What the code raised.
        log_message: The log line for an exception that isn't a ``NodeError``, a ``%`` template as ``logging`` takes.
        log_args: The values for ``log_message``.
        raised: The kind of problem for an exception that isn't a ``NodeError``, with its other ``ctx`` given.
        failed: The kind of problem a ``NodeError`` is reported as, with its other ``ctx`` given.
        log_level: The level of the log line.

    Returns:
        The problem. Its ``loc`` is the one ``raised`` or ``failed`` gives it, and empty for a ``NodeError``'s own.
    """
    if isinstance(error, NodeError):
        (problem,) = error.problems
        if failed is None:
            return problem
        return failed(reason=problem.msg, error=problem.type, error_ctx=dict(problem.ctx) or None)
    LOGGER.log(log_level, log_message, *log_args, exc_info=error)
    return raised(error=type(error).__name__)
