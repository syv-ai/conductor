"""The types of the errors in a problem's ``ctx.errors``, and the keys each error's ``ctx`` has.

An error there is one of pydantic's, with pydantic's type, or one conductor raises itself, with a type of
``OWN_ERRORS``. A check of a host's own may raise any other. A host that words errors in its own language names them by
type (``ProblemCatalogue.with_sentences``), and ``error_keys`` says which values its words may use.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Any, cast

from pydantic import ValidationError
from pydantic_core import InitErrorDetails
from pydantic_core.core_schema import ErrorType

from conductor._internal.base import NOT_A_FIELD, NOT_A_NAME, pydantic_error_keys

from .sentences import filled

#: Every type conductor raises an error under itself, with the keys every error of the type has in
#: its ``ctx``, also where pydantic raises it too. ``conductor_error`` refuses a type that isn't here, and one without
#: its keys.
OWN_ERRORS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "added_input_exists": ("name",),
        "blank_text": (),
        "bool_is_not_a_number": (),
        "cell_became_text": ("column", "given"),
        "cell_changed": ("column", "cell", "given", "became"),
        "cell_duration_too_long": ("column", "cell"),
        "cell_key_not_text": ("column", "cell"),
        "cell_keys_differ": ("column", "cell"),
        "cell_nested_too_deep": ("column", "cell"),
        "cell_not_its_own_class": ("column", "cell"),
        "cell_of_another_type": ("column", "cell", "given"),
        "cell_time_with_zone": ("column", "cell"),
        "cell_type_extra_keys": ("column", "cell"),
        "cell_type_items_differ": ("column", "cell"),
        "cell_type_key_left_out": ("column", "cell", "key"),
        "cell_type_not_in_tables": ("column", "cell"),
        "cell_type_root_may_be_none": ("column", "cell"),
        "cell_type_union": ("column", "cell"),
        "cell_type_values_differ": ("column", "cell"),
        "cell_unreadable": ("column", "cell"),
        "cells_without_one_type": ("column", "cell"),
        "choice_twice": (),
        "column_blank": ("column",),
        "column_missing": ("column",),
        "column_not_saved": ("column",),
        "columns_without_a_table": (),
        "conductors_own_type": ("cls",),
        "conductors_own_type_id": ("text",),
        "limit_value_invalid": (),
        "loops_without_series": (),
        "no_json_form": (),
        "no_sources": (),
        "none_required": (),
        "not_a_choice": ("expected",),
        "not_a_field": ("text",),
        "not_a_limit": (),
        "not_a_mapping": ("names", "got"),
        "not_a_name": ("text", "separators"),
        "not_a_node": (),
        "not_a_table": (),
        "not_a_type": ("text",),
        "not_awaited": (),
        "not_in_registry": ("key",),
        "not_the_class": ("cls", "got"),
        "number_is_not_a_date": (),
        "one_of_constant_graph_input_sources": (),
        "output_has_field": (),
        "picked_twice": (),
        "repeated_column": ("column",),
        "repeated_key": (),
        "repeated_source": ("source",),
        "saved_lists_disagree": ("fault",),
        "set_has_no_order": (),
        "several_branches_given": ("given",),
        "skipped_not_a_branch": ("name",),
        "type_id_not_one_word": ("text",),
    }
)


class ConstantMessage(StrEnum):
    """The message of each error of conductor's that refuses a value or a record and names nothing.

    Such an error has no ``ctx``, so it is known as conductor's by its whole message (``is_conductor_error``). The
    message is the same for every value, so it quotes none, whoever raises it. A message that names something is written
    where its error is made, with what it names in the ``ctx``.
    """

    A_BOOL_IS_NOT_A_NUMBER = "a yes or no is not a number"
    A_NUMBER_IS_NOT_A_DATE = "a number written as text is not a date"
    BLANK_TEXT = "the text is empty or only whitespace, so a person reads nothing"
    CHOICE_TWICE = "a choice is given twice"
    COLUMNS_MAKE_NO_TABLE = "the columns don't make a table: a name may be used twice, or the columns may differ in length"
    COLUMNS_WITHOUT_A_TABLE = "columns are those of a Table, and the graph input's type names none"
    FRAME_NOT_TAKEN_HERE = (
        "a frame is read as it is only where a run is given it for a table, or a union with one, and inside another"
        " value only if its type has no validator outside its tables; anywhere else, such as a constant or a choice,"
        " give its rows as a list with one object per row"
    )
    JSON_WOULD_CHANGE = "a check made the table of a value that is neither its rows nor its JSON, and that JSON would change"
    KEY_TWICE = "a key is written twice in one object"
    LOOPS_WITHOUT_SERIES = (
        "a port with loops must be a list (is_series), with one level of list per loop"
    )
    NO_JSON_FORM = "the value can't be written as JSON"
    NO_SOURCES = "an input's sources must list at least one output"
    NOT_A_TABLE = (
        'a table must be a list with one object per row, or an object with its columns, as {"columns": [{"name", "type",'
        ' "values"}]}; in Python it may be a polars.DataFrame too'
    )
    NOT_ONE_KIND_OF_ENTRY = "an input must get exactly one of a constant, a graph input or sources"
    NOT_WHAT_TO_USE_INSTEAD = (
        "it takes a text that says what to use instead, such as 'Use version 2'"
    )
    OUTPUT_HAS_FIELD = "a graph output names a field, and a graph output can only be a whole output"
    PICKED_TWICE = "a choice is picked twice"
    SET_HAS_NO_ORDER = "a set has no order, so its items could come in a different order each time"


#: The sentence of each error in the shape of a graph record that names what it is about, by the error's type. Any other
#: fault conductor finds there has a ``ConstantMessage``.
RECORD_SENTENCES: Mapping[str, str] = MappingProxyType(
    {
        "not_a_field": NOT_A_FIELD,
        "not_a_name": NOT_A_NAME,
        "not_a_type": "'{text}' isn't written as a type is: a type's id, such as int, or list[...] or Series[...] of a "
        "type, with | None after one that may be None",
        "repeated_column": "the column '{column}' is listed twice",
        "repeated_source": "{source} is listed twice",
    }
)


#: The message that replaces one that might quote the value, whatever the error's type. Like pydantic's own, it has no
#: final period, since a problem's message quotes it as its reason.
REFUSED_BY_ITS_TYPE = "The value did not pass its type's own check"


#: The ``ctx`` keys by which some of pydantic's own messages quote the value or an exception's text: ``error`` (a
#: validator's exception in ``value_error``, a parser's in ``uuid_parsing`` or ``date_parsing``), ``tag`` (a union's
#: tag, read from the value), ``encoding_error`` (the byte that isn't base64) and ``tz_actual`` (a datetime's offset).
#: An error with one of them has no ``ctx`` in a problem about a value.
QUOTING_KEYS = frozenset({"error", "tag", "encoding_error", "tz_actual"})


def known_error_types() -> frozenset[str]:
    """Returns the type of every error pydantic or conductor raises."""
    return frozenset((*OWN_ERRORS, *pydantic_error_keys()))


def error_keys(error_type: str) -> tuple[str, ...] | None:
    """Returns the keys the ``ctx`` of an error of this type has, or ``None`` for one that a host's own check raises.

    ``greater_than_equal`` has ``ge``, and ``date_parsing`` none, since pydantic's one key for it quotes an exception.
    """
    if error_type in OWN_ERRORS:
        return OWN_ERRORS[error_type]
    keys = pydantic_error_keys().get(error_type)
    return () if keys is not None and QUOTING_KEYS.intersection(keys) else keys


def pydantic_messages(error_type: str, ctx: Mapping[str, Any]) -> set[str]:
    """Returns the texts pydantic writes for an error of this type with this ``ctx``, or none for a type it doesn't know
    or a ``ctx`` without the keys its message needs.

    There may be two: pydantic words some errors one way for a Python value and another for JSON, where a list is an
    array.
    """
    known: InitErrorDetails = {"type": cast(ErrorType, error_type), "loc": (), "input": None}
    if ctx:
        known["ctx"] = dict(ctx)
    try:
        return {
            ValidationError.from_exception_data("", [known], input_type=read_from).errors()[0][
                "msg"
            ]
            for read_from in ("python", "json")
        }
    except (KeyError, TypeError):  # the type, and a missing or wrong key
        return set()


def record_fault_messages(error_type: str, ctx: Mapping[str, Any]) -> set[str]:
    """Returns the texts a fault of this type in the shape of a graph record may have with this ``ctx``.

    A problem with another text is no such fault, though its type is the same: a node may give its own failure any type.
    """
    if error_type in RECORD_SENTENCES:
        sentence = filled(RECORD_SENTENCES[error_type], ctx)
        return set() if sentence is None else {sentence}
    if error_type in OWN_ERRORS:
        return set(ConstantMessage)
    # a fault in a value a record carries has a message that quotes none of it
    return pydantic_messages(error_type, ctx) | {REFUSED_BY_ITS_TYPE}


def is_of_a_types_own_check(error_type: str, keys: Collection[str]) -> bool:
    """Whether an error of this type, with these keys in its ``ctx``, was found by a check that a type of values has of its own.

    Such an error comes without the ``ctx`` it was raised with, which may quote the value, and with the ``column`` alone
    if it is in a table. So its type is one of a host's, or it lacks a key that pydantic or conductor gives each error of
    the type: ``value_error`` and ``date_parsing`` lack ``error``.
    """
    declared = OWN_ERRORS.get(error_type, pydantic_error_keys().get(error_type))
    if declared is None:
        return set(keys) <= {"column"}
    return not set(declared) <= set(keys)
