"""Checking a graph record a host hands in, and the values Python code writes into one.

A host hands conductor a record as JSON text, as plain data or as a ``GraphRecord``. ``RecordValidator`` checks
that it has a record's shape and returns a ``GraphRecord``. Say a host compiles the text
``'{"nodes": {"shout": {}}}'``. The node doesn't say which node it uses, so the record is refused with one
``missing`` problem at ``("nodes", "shout", "node")``.

``WrittenValuesValidator`` checks the Python values that ``make_graph`` and ``registry.upgrade`` write into a
record, and converts them to JSON, as a caller's value for an ``Any`` input is. A date becomes its ISO text. A set
is refused, since it has no order and the record could list it differently in another process, and so is a frame:
a record holds a table as a list of rows.

Only the shape is checked here. A record can have the right shape and still be wrong as a graph, for example with
an edge from a node it doesn't have. That isn't refused: compiling lists it in ``graph.problems``, so an editor can
still show a graph while a person is drawing it.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

from pydantic import JsonValue, ValidationError
from pydantic_core import ErrorDetails, PydanticCustomError, PydanticKnownError

from conductor._internal.base import Validator, plain_json
from conductor._internal.problem import (
    ConstantMessage,
    InvalidCallError,
    Problem,
    compile_problems,
    conductor_error,
    shape_error,
    shape_problem,
)
from conductor._internal.types import UNTYPED, read_as_output

from .graph import GraphRecord


def _each_key_once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Builds one JSON object from its keys and values, and refuses a key written twice.

    ``json.loads`` calls this for each object, with the pairs in the order the text has them. A plain ``dict``
    would quietly keep only the last value of a repeated key. In a record, that would lose a node with the same id.

    Raises:
        InvalidCallError: One ``repeated_key`` problem, if a key is written twice.
    """
    read: dict[str, Any] = {}
    for key, value in pairs:
        if key in read:
            # The object may be a constant's value, so the problem doesn't quote the key.
            raise InvalidCallError(
                [shape_problem(conductor_error("repeated_key", ConstantMessage.KEY_TWICE))]
            )
        read[key] = value
    return read


def read_json(text: str | bytes) -> JsonValue:
    """Parses JSON text into plain data, and refuses a key written twice in one object.

    This is how conductor parses a graph record's text. Plain ``json.loads`` would keep only the last of two equal
    keys. So ``read_json('{"nodes": {"a": {"node": "upper"}, "a": {"node": "count"}}}')`` is refused, where
    ``json.loads`` would drop the first node ``a`` without a word.

    A host whose route takes a graph record in its body can parse the body with it,
    ``body = read_json(await request.body())``, and hand the data on to ``Graph.compile``.

    Raises:
        InvalidCallError: One problem with an empty ``loc``: ``json_invalid`` if the text isn't JSON (bytes that
            aren't UTF-8 included), or ``repeated_key`` if a key is written twice.
    """
    try:
        return json.loads(text, object_pairs_hook=_each_key_once)
    except InvalidCallError:  # a repeated key; also a ValueError, so let through first
        raise
    except ValueError as not_json:
        raise InvalidCallError(
            [shape_problem(PydanticKnownError("json_invalid", {"error": str(not_json)}))]
        ) from None


def refused_record(
    fault: ErrorDetails | PydanticCustomError | PydanticKnownError,
    *where: str | int,
    kind: Callable[..., Problem],
) -> Problem:
    """Returns the problem for one fault in a graph record that Python code wrote, for ``make_graph`` and an
    ``Upgrade``. The fix is in that code, so the kind says so, and the fault is its reason.

    Args:
        fault: What is wrong.
        where: The steps inside the record to the fault.
        kind: The kind of problem it is, by what wrote the record: ``invalid_record_from_make_graph``, or
            ``invalid_record_from_upgrade`` with its step.
    """
    error = shape_error(fault)
    return kind(
        *where,
        where=".".join(map(str, where)),
        reason=error["msg"],
        errors=[error],
    )


#: What a host may give as a graph record: a ``GraphRecord``, its JSON text, or that JSON as plain data.
GivenRecord = GraphRecord | str | bytes | Mapping[str, object]


class RecordValidator(Validator[GivenRecord, GraphRecord]):
    """A validator for a graph record a host hands in.

    It returns a ``GraphRecord`` of its own. A ``GraphRecord`` is copied whole, since its maps are plain dicts the
    caller may change later, and a graph or a subgraph that kept the caller's record would change with them. JSON
    text is parsed with ``read_json``. Plain data, like what ``make_graph`` and ``registry.upgrade`` write, is
    checked as it is.

    Raises (when called):
        InvalidCallError: One problem per fault, each at its path in the record. The faults include text that isn't
            JSON, a key written twice, a key a record doesn't have, an id that isn't a name, and an input given more
            than one kind of entry.
    """

    def __init__(self, problem_for: Callable[..., Problem] = shape_problem) -> None:
        """Builds the validator.

        Args:
            problem_for: Returns the problem for one of pydantic's errors and the steps of its path. By default it is
                the error itself (``shape_problem``), for a record a host sent. ``make_graph`` and an ``Upgrade``,
                which write a record themselves, each give a ``refused_record`` with a kind of their own.
        """
        self._problem_for = problem_for

    def __call__(self, record: GivenRecord) -> GraphRecord:
        """Checks ``record`` and returns it as a ``GraphRecord``.

        Raises:
            InvalidCallError: See the class.
        """
        if isinstance(record, GraphRecord):
            return record.model_copy(deep=True)
        data = read_json(record) if isinstance(record, (str, bytes)) else record
        try:
            return GraphRecord.model_validate(data)
        except ValidationError as invalid:
            raise InvalidCallError(
                self._problem_for(error, *error["loc"]) for error in invalid.errors()
            ) from None


class WrittenValuesValidator(Validator[Mapping[str, Any], dict[str, JsonValue]]):
    """A validator for the constants or defaults Python code writes into a graph record for one node.

    It writes each value as the JSON the record stores, as a caller's value is written for an ``Any`` input
    (``read_as_output``). ``{"day": date(2026, 1, 2)}`` becomes ``{"day": "2026-01-02"}``, a host's object is written
    by its own class's schema. The input's type reads it when the graph is compiled.

    Raises (when called):
        InvalidCallError: One ``invalid_value`` problem at the node's input for each value that can't be written
            as JSON (``no_json_form``), a frame among them, that has a set in it (``set_has_no_order``), or that
            holds a number that isn't finite (``finite_number``).
    """

    def __init__(self, node_id: str) -> None:
        """Builds the validator for the values written for one node.

        Args:
            node_id: The node's id. The problems name it.
        """
        self._node_id = node_id

    def __call__(self, values: Mapping[str, Any]) -> dict[str, JsonValue]:
        """Checks ``values`` and returns them as JSON, by input name.

        Raises:
            InvalidCallError: See the class.
        """
        written: dict[str, JsonValue] = {}
        problems = []
        for name, value in values.items():
            try:
                written[name] = plain_json(read_as_output(UNTYPED, value))
            except ValidationError as error:
                problems.append(
                    compile_problems.invalid_value(
                        "nodes",
                        self._node_id,
                        "inputs",
                        name,
                        input=name,
                        **UNTYPED.refusal(error),
                    )
                )
        if problems:
            raise InvalidCallError(problems)
        return written
