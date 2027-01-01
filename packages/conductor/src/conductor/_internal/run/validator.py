"""The validators of what a run is given: the values an edge brings, the id of a waiting call, and which nodes to
forget or go up to.

``EdgeValidator`` checks a value an edge brings to an input when the graph's types can't vouch for it.
``WaitingIdValidator`` reads the id a host names a waiting call by, in ``run.with_answers``, ``run.with_decline`` and
``graph.answers_as_json``.
``NodeIdsValidator`` checks the node ids a host gives as ``forget=`` or ``up_to=``.
``YesOrNoValidator`` checks ``only_costs_nothing=``.

When a graph is compiled, each edge is checked: the output's type must fit the input's type. Often that's enough
to know every value will be fine. Sometimes it isn't, and then the value is checked at run time, before the call.

Say ``letters(text: str) -> int`` is wired to ``small(n: Annotated[int, Param(le=3)])``. Compiling knows an
``int`` reaches ``small.n``, but not whether it is at most 3. So before each call of ``small``, the edge validator
checks ``n`` against its type. If ``letters`` returns 12, that call of ``small`` fails with ``invalid_edge_value``.

An edge from ``shout.result: str`` into ``join.texts: Series[str]`` needs no such check. A node none of whose inputs
needs one has no edge validator at all.

A ``Table[R]`` input that collects rows is the one input always read by the edge validator, since the rows are made
into a table there. Its rows are checked against ``R`` only where an output wired to it declares less than ``R``,
as an item is for a ``Series`` input. Rows from ``-> Series[R]`` aren't checked again, as a list or as a frame with
exactly the polars types ``R``'s own frame has; the table's own checks still hold: its limits, and that a saved run
keeps each cell (``with_rows_checked``).

Compiling checks that each edge's types fit. Which inputs still need a check at run time is worked out once, when
the run blueprint is built, by ``ValueCheck.of``. The validator is built then, and called before each call of the
node. An edge from a graph input follows the same rule, so an ``int`` a caller gives reaches a ``float`` input as a
``float``.
"""

from __future__ import annotations

import functools
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, final

from pydantic import StrictBool, StrictStr, TypeAdapter, ValidationError

from conductor._internal.base import (
    READ_BY_NAME,
    SKIPPED,
    ItemIndexes,
    Loc,
    NodePath,
    Validator,
    parse_node_path,
    parse_waiting_id,
)
from conductor._internal.graph import CollectingInput, EdgeInput
from conductor._internal.problem import (
    InvalidCallError,
    argument_errors,
    call_problems,
    run_problems,
)
from conductor._internal.table import is_bare_table_row, with_rows_checked
from conductor._internal.types import Type

if TYPE_CHECKING:
    from .blueprint import BlueprintInput


@final
@dataclass(frozen=True, slots=True)
class ValueCheck:
    """What one input checks each value by, where the graph's types can't vouch that it is one of the input's already.

    Attributes:
        type: The type of the value, which says what is wrong with one it refuses.
        read_by: The type that checks and converts the value. It is ``type``, but for a table of rows that its sources
            checked already.
    """

    type: Type
    read_by: Type

    @classmethod
    def of(cls, node_input: EdgeInput | CollectingInput) -> ValueCheck | None:
        """Returns the check of an input, or ``None`` when every value that arrives is a value of its type already.

        Every ``str`` is already a valid ``str | None``, so an edge from ``-> str`` into ``line: str | None`` needs no
        check. An edge from ``-> int`` into ``Annotated[int, Param(le=3)]`` or into ``float`` does, and so does an edge
        from ``-> Any``.

        An input that collects a loop gets one item of its value from each edge, not the whole value. Then each output
        is compared with the input's item type, which for a table is its row type. A table input that collects rows
        always has a check, since its rows are made into a table there. Where its row type names columns and every
        output wired to it declares that row type, it is read by its type for rows already that row type's values
        (``with_rows_checked``), so the cells aren't checked again. A bare table's rows are read as they come, since
        their keys must be text.
        """
        port, whole = node_input.port, node_input.port.whole
        collected_row = whole.row if isinstance(node_input, CollectingInput) else None
        expected = whole
        if isinstance(node_input, CollectingInput):
            expected = port.type if collected_row is None else collected_row
        if not all(expected.holds(edge.type) for edge in node_input.sources):
            return cls(whole, whole)
        if collected_row is None:
            return None
        if is_bare_table_row(collected_row.hint):
            return cls(whole, whole)
        return cls(whole, Type(with_rows_checked(whole.hint)))

    def of_item(self) -> ValueCheck:
        """Returns the check of one item, for the check of a ``Series``."""
        assert self.type.item is not None and self.read_by.item is not None, "a Series has items"
        return ValueCheck(self.type.item, self.read_by.item)


class EdgeValidator(Validator[dict[str, Any], dict[str, Any]]):
    """A validator for the arguments of a node's call, for the inputs the graph's types can't vouch for and the
    table inputs that collect rows.

    It checks each of those inputs by its checks (``BlueprintInput.checks``), and returns the arguments with the checked
    values. An input inside a subgraph may have several: the subgraph node's input reads the value first, and then its
    own type does. A value whose class is exactly one of the type's plain classes is kept as it is, and so is
    ``SKIPPED``.

    ``EdgeValidator.of`` builds one for each node that needs it. That happens once, with the run blueprint.

    Raises (when called):
        InvalidCallError: ``invalid_edge_value`` for the first input whose type refuses its value. The problem
            names the input, and quotes nothing of the value.
    """

    @classmethod
    def of(cls, inputs: Mapping[str, BlueprintInput]) -> EdgeValidator | None:
        """Returns the edge validator for a node, or ``None`` if none of its inputs has a check.

        Args:
            inputs: What each of the node's inputs reads, by name.
        """
        checks = [(name, check) for name, each in inputs.items() for check in each.checks]
        return cls(checks) if checks else None

    def __init__(self, checks: Iterable[tuple[str, ValueCheck]]) -> None:
        """Builds the validator for ``checks``: each with the input it is for, in the order they are made."""
        self._checks = tuple(
            (
                name,
                check.type,
                check.type.exact_classes,
                functools.partial(check.read_by.argument_validator.validate_python, **READ_BY_NAME),
            )
            for name, check in checks
        )

    def __call__(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Returns a copy of ``arguments``, with each of the validator's inputs checked by its checks.

        Raises:
            InvalidCallError: See the class.
        """
        read = dict(arguments)
        for name, whole, exact, validate in self._checks:
            value = read[name]
            if value is SKIPPED or type(value) in exact:
                continue
            try:
                read[name] = validate(value, strict=False)
            except ValidationError as error:
                raise InvalidCallError(
                    [run_problems.invalid_edge_value(input=name, **whole.refusal(error))]
                ) from None
        return read


def _read_argument[T](
    adapter: TypeAdapter[dict[str, T]], function: str, argument: str, given: Any
) -> T:
    """Returns ``given``, the argument ``argument`` of ``function``, as ``adapter`` reads it.

    ``adapter`` reads a mapping of the argument by its name, so that every fault's place starts with the argument.

    Raises:
        InvalidCallError: One ``invalid_argument``, with every fault in the argument in ``ctx.errors``.
    """
    arguments = {argument: given}
    try:
        return adapter.validate_python(arguments)[argument]
    except ValidationError as error:
        errors = argument_errors(error, arguments)[argument]
    raise InvalidCallError(
        [
            call_problems.invalid_argument(
                argument, function=function, reason=errors[0]["msg"], errors=errors
            )
        ]
    )


#: The argument that holds the waiting ids, by its name: one id given alone, or a mapping keyed by them. An id is
#: text, a ``str`` or a subclass of it, never a number.
_ONE_ID = TypeAdapter(dict[str, StrictStr])
_KEYED_BY_IDS = TypeAdapter(dict[str, dict[StrictStr, Any]])


class WaitingIdValidator(Validator[Any, dict[str, tuple[Loc, NodePath, ItemIndexes, str | None]]]):
    """A validator for the ids a host names waiting calls by: in ``run.with_answers``, ``run.with_decline``
    and ``graph.answers_as_json``.

    It is called with the argument that holds them: one id given alone, or a mapping keyed by ids. Each id must be
    text. Then it is split as ``write_waiting_id`` wrote it: ``"review@0/approve@1~3fa2c0d1"`` gives the loc
    ``("review", 0, "approve", 1)``, the node path ``("review", "approve")``, the item indexes ``(0, 1)`` and the
    fingerprint ``"3fa2c0d1"``. An id with no ``~`` part names just the call, and its fingerprint is ``None``. Text
    that isn't such an id, such as ``"approve@01"`` or ``""``, is split as far as ``parse_waiting_id`` reads it; the
    run finds no call waiting under it (``not_waiting``).

    Raises (when called):
        InvalidCallError: One ``invalid_argument``, as ``make_graph`` refuses an argument, when an id isn't text,
            with every such fault in ``ctx.errors``: at ``[]`` for an id given alone, and at ``["[key]"]`` for a key
            of a mapping, which isn't quoted.
    """

    def __init__(self, *, function: str, argument: str, keyed: bool) -> None:
        """Builds the validator for the ids one function is given.

        Args:
            function: The function, such as ``run.with_decline``, for the refusal's message.
            argument: The argument the ids are given in, as the function's signature names it.
            keyed: Whether the argument is a mapping keyed by ids, rather than one id.
        """
        self._function, self._argument, self._keyed = function, argument, keyed

    def __call__(self, given: Any) -> dict[str, tuple[Loc, NodePath, ItemIndexes, str | None]]:
        """Returns each id given, split into its parts.

        Raises:
            InvalidCallError: See the class.
        """
        waiting_ids: Iterable[str]
        if self._keyed:
            waiting_ids = _read_argument(_KEYED_BY_IDS, self._function, self._argument, dict(given))
        else:
            waiting_ids = [_read_argument(_ONE_ID, self._function, self._argument, given)]
        return {waiting_id: parse_waiting_id(waiting_id) for waiting_id in waiting_ids}


#: The argument that holds the node ids, by its name. Text is no list of ids, though each character of it is text.
_NODE_IDS = TypeAdapter(dict[str, list[StrictStr]])


class NodeIdsValidator(Validator[Any, frozenset[NodePath]]):
    """A validator for the nodes a host gives as ``forget=`` or ``up_to=``: the nodes to call again, or the nodes
    to go up to.

    They are given as a list, a tuple or a set. One text is refused, since ``forget="ab"`` would read as the nodes
    ``a`` and ``b``. Each must be one of the nodes the argument takes. ``forget=`` takes a node inside a subgraph too,
    by its path as ``run.progress.nodes`` names it, ``"loud/shout"``. ``up_to=`` takes the graph's own nodes only.

    Raises (when called):
        InvalidCallError: One ``invalid_argument`` when they aren't given that way. Else ``node_not_in_graph`` for
            each text that names none of the nodes, in the order given, with the argument first in its ``loc``.
    """

    def __init__(self, nodes: Collection[NodePath], *, function: str, argument: str) -> None:
        """Builds the validator for one argument.

        Args:
            nodes: The path of each node the argument takes.
            function: The function the ids are given to, such as ``run.resume``, for the refusal's message.
            argument: The argument they are given in, as the function's signature names it.
        """
        self._nodes, self._function, self._argument = nodes, function, argument

    def __call__(self, given: Any) -> frozenset[NodePath]:
        """Returns the paths of the nodes given.

        Raises:
            InvalidCallError: See the class.
        """
        named = _read_argument(_NODE_IDS, self._function, self._argument, given)
        paths = {node_id: parse_node_path(node_id) for node_id in named}
        unknown = [node_id for node_id, path in paths.items() if path not in self._nodes]
        if unknown:
            raise InvalidCallError(
                [
                    call_problems.node_not_in_graph(self._argument, node_id, node_id=node_id)
                    for node_id in unknown
                ]
            )
        return frozenset(paths.values())


#: The argument that is a yes or no, by its name.
_YES_OR_NO = TypeAdapter(dict[str, StrictBool])


class YesOrNoValidator(Validator[Any, bool]):
    """A validator for an argument that is ``True`` or ``False``: ``only_costs_nothing=``.

    Anything else is refused, ``"no"``, ``1`` and ``None`` included.

    Raises (when called):
        InvalidCallError: One ``invalid_argument``.
    """

    def __init__(self, *, function: str, argument: str) -> None:
        """Builds the validator for the argument ``argument`` of ``function``, for the refusal's message."""
        self._function, self._argument = function, argument

    def __call__(self, given: Any) -> bool:
        """Returns ``given``, a ``bool``.

        Raises:
            InvalidCallError: See the class.
        """
        return _read_argument(_YES_OR_NO, self._function, self._argument, given)
