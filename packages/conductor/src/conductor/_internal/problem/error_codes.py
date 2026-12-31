"""The codes of the errors in a problem's ``ctx.errors``, and the keys each error's ``ctx`` has.

An error there is one of pydantic's, with pydantic's code, or one conductor raises itself, with a code of
``OWN_ERRORS``. A host's own type may raise any other code. A host that words errors in its own language names them by
code (``ProblemCatalogue.with_sentences``), and ``error_keys`` says which values its words may use.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from types import MappingProxyType

from conductor._internal.base import pydantic_error_keys

#: Every code conductor raises an error under itself, with the keys every error of the code has in
#: its ``ctx``, also where pydantic raises it too. ``conductor_error`` refuses a code that isn't here, and one without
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
        "not_a_choice": (),
        "not_a_field": ("text",),
        "not_a_limit": (),
        "not_a_mapping": ("names", "got"),
        "not_a_name": ("text", "separators"),
        "not_a_node": (),
        "not_a_table": (),
        "not_a_type": ("text", "names"),
        "not_in_registry": ("key",),
        "not_the_class": ("cls", "got"),
        "number_is_not_a_date": (),
        "one_of_constant_graph_input_sources": (),
        "output_has_field": (),
        "picked_twice": (),
        "repeated_column": ("column",),
        "repeated_key": (),
        "repeated_source": ("source",),
        "saved_lists_disagree": (),
        "set_has_no_order": (),
        "several_branches_given": ("given",),
        "skipped_not_a_branch": ("name",),
        "type_id_not_one_word": ("text",),
        "type_not_frozen": ("cls",),
    }
)

#: The ``ctx`` keys by which some of pydantic's own messages quote the value or an exception's text: ``error`` (a
#: validator's exception in ``value_error``, a parser's in ``uuid_parsing`` or ``date_parsing``), ``tag`` (a union's
#: tag, read from the value), ``encoding_error`` (the byte that isn't base64) and ``tz_actual`` (a datetime's offset).
#: An error with one of them has no ``ctx`` in a problem about a value.
QUOTING_KEYS = frozenset({"error", "tag", "encoding_error", "tz_actual"})


def known_error_codes() -> frozenset[str]:
    """Returns the code of every error pydantic or conductor raises."""
    return frozenset((*OWN_ERRORS, *pydantic_error_keys()))


def error_keys(code: str) -> tuple[str, ...] | None:
    """Returns the keys the ``ctx`` of an error of this code has, or ``None`` for a code of a host's own type.

    ``greater_than_equal`` has ``ge``, and ``date_parsing`` none, since pydantic's one key for it quotes an exception.
    """
    if code in OWN_ERRORS:
        return OWN_ERRORS[code]
    keys = pydantic_error_keys().get(code)
    return () if keys is not None and QUOTING_KEYS.intersection(keys) else keys


def is_of_a_types_own_check(code: str, keys: Collection[str]) -> bool:
    """Whether an error of this code, with these keys in its ``ctx``, was found by a check a type has of its own.

    Such an error comes without the ``ctx`` it was raised with, which may quote the value, and with the ``column`` alone
    if it is in a table. So its code is one of a host's, or it lacks a key that pydantic or conductor gives each error of
    the code: ``value_error`` and ``date_parsing`` lack ``error``.
    """
    declared = OWN_ERRORS.get(code, pydantic_error_keys().get(code))
    if declared is None:
        return set(keys) <= {"column"}
    return not set(declared) <= set(keys)
