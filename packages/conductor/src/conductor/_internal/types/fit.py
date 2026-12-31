"""Whether an edge may join two types.

When a graph is compiled, each edge is checked: can a value of the output's type be passed to the input's
type? An ``int`` output may go to a ``float`` input, but a ``str`` output may not go to an ``int`` input.
Pydantic checks values, not pairs of types, so this check is written here.

A type with a limit, choices or another check, at any depth, follows one rule. A value of the right class may go
to it, and each value is checked on its call.

One more rule holds where a side names its values: a ``Literal`` source, or a target with choices. A ``Literal``
source lands when the target's own check takes one of its values and their classes fit the target. So
``Literal["x"]`` doesn't land on ``Literal["ida", "bo"]``, and ``Literal[1]`` doesn't land on ``Literal[True]``,
though pydantic takes ``1`` as ``True``.

Any other source is refused on a target with choices only where every call would fail for sure. That is not the
check each call gives a value; it is a refusal made only where the answer is certain. A value is one of the choices
when its JSON text is one of theirs, so a source whose every value is written as a kind of JSON (text, a number, a
yes or no) that none of the choices is can never be one. So ``int`` doesn't land on ``int | Annotated[str,
Param(choices=["a"])]``, whose one value is text. Both sides must be Python's own plain types: text, a number, a yes
or no, a date or time, bytes, an enum or a ``Literal``, each with no check but a ``Param``'s. A type variable or
``Any`` on the target keeps a value as it is given. A host's type, a model, a type with a schema or a check of its
own, an ``Any`` or ``object`` source, or an alias is left to the check on each call.
"""

from __future__ import annotations

import datetime
from enum import Enum
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypeVar, get_args, get_origin

from conductor._internal.base import annotated, union_of

from .hint import (
    a_number,
    aliased,
    allows_extra,
    field_hints,
    has_own_config,
    is_alias,
    is_typed_dict,
    literal_classes,
    revalidates_instances,
    types_and_left_out,
    union_members,
)
from .host_type import accepted_classes
from .param import Param, split_hint

if TYPE_CHECKING:
    from .choice import Choice


#: How well a type fits another, each word asking more than the one before:
#:
#: - ``may``: a value of it may be taken, and each is checked on its call. ``int`` may fit ``Param(ge=0)``.
#: - ``always``: every value of it is taken, though one may be converted. ``int`` always fits ``float``.
#: - ``as_it_is``: every value of it is a value of the other already. ``int`` fits ``int | str`` as it is.
Fit = Literal["may", "always", "as_it_is"]

#: The pairs of types ``_fit`` has met that hold so far, in the order it met them: a target, a source and how well it
#: asks them to fit. Only types that may hold themselves are kept, an alias or a ``TypedDict``.
_Met = list[tuple[Any, Any, Fit]]


def fit(target: Any, source: Any, bound: dict[TypeVar, Any], how: Fit) -> bool:
    """Says whether a value of type ``source`` may be passed where ``target`` is expected.

    Along the way it binds the type variables in ``target``. For ``target`` ``list[T]`` and ``source``
    ``list[int]``, it returns ``True`` and binds ``T`` to ``int``.

    A ``None`` that is the whole value never reaches an input that doesn't take ``None``: the node isn't
    called for it, and a loop's ``None`` items are left out of the list an input collects. So ``source`` is
    compared without that ``None``, and ``int | None`` fits ``int``. Inside a value, ``None`` is a value like any
    other, which ``target`` must take: ``list[int | None]`` doesn't fit ``list[int]``. The one place the whole
    value's ``None`` still counts is a ``Literal`` source, which lands when the target takes one of its values:
    ``Literal["x"] | None`` lands on a target that takes ``None`` beside its choices.

    A type may hold itself, as ``type Tree = dict[str, Tree]`` does. Two such types fit when everything on the way
    down to the same two again does.

    Args:
        target: The type expected, which may have type variables.
        source: The type arriving, which has none.
        bound: What each type variable is bound to so far. New bindings are added to it. When a variable appears
            in two places, it is bound to the union of what arrives at each.
        how: How well it has to fit (``Fit``). For ``always`` and ``as_it_is``, a limit, choices or a check of the
            target's fits a source with the same ones, and no other but a ``Literal`` whose values it takes. A
            ``TypedDict`` read by a pydantic config of its own fits no other type, since the config may change or refuse
            a value; so does a model or pydantic dataclass that revalidates instances (``revalidate_instances``).
    """
    if target == source:
        return True
    whole, may_be_none = _split_off_none(source)
    if how != "may" and get_origin(source) is Annotated:
        # the source's own limits, which the target may have too
        whole = annotated(whole, *get_args(source)[1:])
    return _fit(target, whole, bound, how, [], may_be_none=may_be_none)


def _split_off_none(hint: Any) -> tuple[Any, bool]:
    """Returns ``hint`` without the ``None`` its whole value may be, and whether it may be ``None``.

    ``int | None`` gives ``int``, and ``Literal["a", None]`` gives ``Literal["a"]``, both with ``True``.
    ``list[int | None]`` is given back as it is, with ``False``, and ``None`` itself as it is, with ``True``.
    """
    members, may_be_none = [], False
    for member in union_members(split_hint(hint)[0]):
        if is_alias(member):
            member, alias_may_be_none = _split_off_none(aliased(member))
            may_be_none |= alias_may_be_none
        if get_origin(member) is Literal:
            values = tuple(value for value in get_args(member) if value is not None)
            may_be_none |= len(values) < len(get_args(member))
            member = Literal[values] if values else type(None)
        if member is type(None):
            may_be_none = True
        else:
            members.append(member)
    return (union_of(members) if members else hint), may_be_none


def _fit(
    target: Any,
    source: Any,
    bound: dict[TypeVar, Any],
    how: Fit,
    met: _Met,
    *,
    may_be_none: bool = False,
) -> bool:
    """Says what ``fit`` says, for a ``source`` as it reaches ``target``.

    Args:
        target: As for ``fit``.
        source: As for ``fit``.
        bound: As for ``fit``.
        how: As for ``fit``.
        met: The pairs met so far. One met again counts as fitting: it is being compared further out, or it was
            compared already.
        may_be_none: Whether the whole value may be a ``None`` that was taken off ``source``, which only a ``Literal``
            source asks.
    """
    if target == source:
        return True
    may_hold_itself = (
        is_alias(target) or is_alias(source) or (is_typed_dict(target) and is_typed_dict(source))
    )
    # a type variable holds nothing, and has to be bound each time it is met
    if isinstance(target, TypeVar) or not may_hold_itself:
        return _parts_fit(target, source, bound, how, met, may_be_none=may_be_none)
    # compared, not hashed: a hint's metadata may have no hash
    if (target, source, how) in met:
        return True
    before = len(met)
    met.append((target, source, how))
    fits = _parts_fit(target, source, bound, how, met, may_be_none=may_be_none)
    has_type_variables = bool(getattr(target, "__parameters__", None))
    # What was found on the way holds only if this pair does. A type with variables is compared each time, to bind them.
    if not fits or has_type_variables:
        del met[before:]
    return fits


def _parts_fit(
    target: Any,
    source: Any,
    bound: dict[TypeVar, Any],
    how: Fit,
    met: _Met,
    *,
    may_be_none: bool,
) -> bool:
    """Says what ``_fit`` says, by comparing what ``target`` and ``source`` are made of. They aren't equal."""
    whole = source
    (bare, param, others), (source, source_param, source_others) = (
        split_hint(target),
        split_hint(source),
    )
    checked = bool(param.limits or param.choices is not None or others)
    # the values a Literal source names, or a union of them, maybe with None; a str beside them may be any text
    members = union_members(source)
    names_its_values = any(get_origin(member) is Literal for member in members) and all(
        member is type(None) or get_origin(member) is Literal for member in members
    )
    # a target with a bare type variable among its members binds what arrives, member by member, below
    binds = any(isinstance(member, TypeVar) for member in union_members(bare))
    from .type import Type  # Type is built on fit, so it is imported here

    if names_its_values and not binds and (bare is not Any or checked):
        # A source that names its values lands when the target's own check, the one the run gives each value
        # (Type.takes_value), takes one of them, and their classes fit the target: Literal[1] lands on float, but
        # not on Literal[True], which pydantic takes as equal. It needs no check on its call when the target's check
        # takes each value as it is, of the same class, since no other value can come.
        values = [value for member in members for value in (get_args(member) or (None,))]
        checks, classes = Type(target), literal_classes(source)
        landing = [*values, None] if may_be_none else values
        if not any(checks.takes_value(value) for value in landing):
            return False
        if not _fit(target, classes, bound, "may", met):
            return False
        return how == "may" or all(
            checks.takes_value(value, as_it_is=how == "as_it_is") for value in values
        )
    if checked:
        # a limit, a choice or a validator may refuse a value of the right class, so it is checked on each call,
        # unless the target's choices are of a kind of JSON the source never gives, and every call would fail
        if (
            param.choices is not None
            and (choices := Type(target).choices) is not None
            and _gives_none_of(source, bare, choices)
        ):
            return False
        if how == "may":
            return _fit(bare, source, bound, "may", met)
        same_checks = (param.limits, param.choices, others) == (
            source_param.limits,
            source_param.choices,
            source_others,
        )
        # a limit written before a validator checks another value than one after it
        same_order = get_args(target)[1:] == get_args(whole)[1:]
        # a check of the host's own may refuse the value a conversion makes
        own_checks = "as_it_is" if others else how
        return same_checks and same_order and _fit(bare, source, bound, own_checks, met)
    target = bare
    if target == source:
        return True
    if is_alias(target) or is_alias(source):  # an alias stands for another type, so compare that
        return _fit(
            aliased(target) if is_alias(target) else target,
            aliased(source) if is_alias(source) else source,
            bound,
            how,
            met,
        )
    if isinstance(target, TypeVar):
        if target.__bound__ is not None and not _fit(target.__bound__, source, {}, how, met):
            return False
        bound[target] = bound[target] | source if target in bound else source
        return True
    if target is Any:
        return True
    if source is Any:
        return how == "may"
    targets, sources = union_members(target), union_members(source)
    if len(targets) > 1 or len(sources) > 1:
        # Each arriving member goes to a member that takes it as it is, else to a bare type variable, else to any
        # member that may take it. So a type variable binds only what no other member holds: fed int | None,
        # T | None binds T to int, and fed int, T | float binds T to int, since float takes an int only by converting.
        variables = [option for option in targets if isinstance(option, TypeVar)]
        plain = [option for option in targets if not isinstance(option, TypeVar)]
        # a member with a limit holds a source with the same limit, which its members don't have
        if (
            how != "may"
            and len(targets) > 1
            and get_origin(whole) is Annotated
            and any(_fit(option, whole, {}, how, met) for option in plain)
        ):
            return True
        tries: list[tuple[Any, Fit]] = [(option, "as_it_is") for option in plain]
        tries += [(option, how) for option in (*variables, *plain)]
        for one in sources:
            for option, one_fits in tries:
                if _fit(option, one, trial := dict(bound), one_fits, met):
                    bound.update(trial)
                    break
            else:
                return False
        return True
    if get_origin(target) is Literal:
        # a value of the right class may be one of them, so it is checked on each call
        return how == "may" and _fit(literal_classes(target), source, bound, "may", met)
    target_class, source_class = get_origin(target) or target, get_origin(source) or source
    if is_typed_dict(source):
        given = types_and_left_out(field_hints(source))
        # a key the source doesn't name may hold anything, where the source keeps one
        more_keys = allows_extra(source_class)
        # a TypedDict fits by its keys: every key the target requires must be there for sure, and every key both
        # name must have a type that fits; a key the target may do without may be missing
        if is_typed_dict(target):
            if how != "may" and has_own_config(target_class):
                # a row read by a config of its own, such as str_to_lower, may change a value of another type
                return False
            expected = types_and_left_out(field_hints(target))
            # a check drops the keys the target doesn't name, so the value isn't the same as it was
            if how == "as_it_is" and (expected.keys() != given.keys() or more_keys):
                return False
            # a key the source doesn't name may still be there, with a value of any type
            return all(
                left_out and how == "may"
                if key not in given
                else (left_out or not given[key][1]) and _fit(hint, given[key][0], bound, how, met)
                for key, (hint, left_out) in expected.items()
            )
        if target_class is not dict:
            return False
        key, value = get_args(target) or (Any, Any)
        # what the other keys hold isn't known, so it binds no type variable
        return (
            _fit(key, str, bound, how, met)
            and all(_fit(value, hint, bound, how, met) for hint, _ in given.values())
            and (not more_keys or _fit(value, Any, {}, how, met))
        )
    if is_typed_dict(target) or not (
        isinstance(target_class, type) and isinstance(source_class, type)
    ):
        return False
    if issubclass(source_class, bool) and a_number(target_class):
        return False
    # what makes a host's class of an accepted one may refuse a value
    widened = (how != "as_it_is" and target_class is float and issubclass(source_class, int)) or (
        how == "may" and issubclass(source_class, accepted_classes(target_class))
    )
    if not (issubclass(source_class, target_class) or widened):
        return False
    if (
        how != "may"
        and not widened
        and source_class is not target_class
        and not _keeps(target_class, source_class)
    ):
        return False
    if target_class is tuple:
        return _tuple_fits(target, source, bound, how, met)
    expected_args, given_args = get_args(target), get_args(source)
    if how != "may" and source_class is tuple and given_args:
        # another collection has one type for its items, which each of the tuple's has to fit. As for ``may``, a
        # tuple binds no variable there.
        items = [item for item in given_args if item is not Ellipsis]
        return all(_fit(expected, one, {}, how, met) for expected in expected_args for one in items)
    # a bare generic like ``list`` says nothing about its items
    if len(expected_args) != len(given_args):
        return how == "may" or not expected_args
    return all(_fit(a, b, bound, how, met) for a, b in zip(expected_args, given_args, strict=True))


def _keeps(target_class: type, source_class: type) -> bool:
    """Says whether ``target_class`` takes an instance of its subclass ``source_class`` as it is.

    It doesn't where pydantic reads the instance again by a config of the target's own, which may change it. Nor does
    a ``date`` take a ``datetime``, though Python makes one a subclass of the other: it takes only one at midnight, and
    makes a ``date`` of it.
    """
    if target_class is datetime.date and issubclass(source_class, datetime.datetime):
        return False
    return not revalidates_instances(target_class)


def _tuple_fits(target: Any, source: Any, bound: dict[TypeVar, Any], how: Fit, met: _Met) -> bool:
    """Says whether a tuple type ``source`` fits the tuple type ``target``, as ``_fit`` does.

    ``tuple[X, ...]`` holds any number of ``X``, and any other tuple exactly its items, ``tuple[()]`` none. So a
    tuple of any length whose every item fits ``X`` fits ``tuple[X, ...]``, and a fixed tuple fits another only with
    as many items, each fitting the one in its place. A tuple of any length may go to a fixed one when its item fits
    each of theirs, with its length checked on each call, so never as it is. A bare ``tuple`` names no items: it
    takes any tuple, and as a source it fits wherever its length is checked on each call.
    """
    if get_origin(target) is None:  # a bare ``tuple``
        return True
    expected = get_args(target)
    if get_origin(source) is None:
        return how == "may"
    given = get_args(source)
    if expected[-1:] == (Ellipsis,):
        items = given[:1] if given[-1:] == (Ellipsis,) else given
        return all(_fit(expected[0], item, bound, how, met) for item in items)
    if given[-1:] == (Ellipsis,):
        return how == "may" and all(_fit(item, given[0], bound, "may", met) for item in expected)
    return len(expected) == len(given) and all(
        _fit(a, b, bound, how, met) for a, b in zip(expected, given, strict=True)
    )


# Python's own plain classes, each with the kind of JSON its values are written as; a subclass, such as a host's
# type, may be written another way, so only these classes themselves are known
_JSON_KINDS: dict[type, str] = {
    bool: "yes or no",
    int: "number",
    float: "number",
    str: "text",
    bytes: "text",
    datetime.date: "text",
    datetime.datetime: "text",
    datetime.time: "text",
}


def _gives_none_of(source: Any, target: Any, choices: tuple[Choice, ...]) -> bool:
    """Says for sure that no value of ``source`` can be one of ``choices`` once ``target`` has read it.

    A value is one of the choices when its JSON text is one of theirs, and ``target``'s plain classes keep the kind
    of JSON a value is written as: an ``int`` read as a ``float`` is still a number. A type variable or ``Any`` on
    the target keeps a value as it is. So when every kind ``source`` is written as differs from every choice's, every
    call fails: ``int`` into ``int | Annotated[str, Param(choices=["a"])]`` gives none of them. Anything this can't
    be sure of says ``False``, and is left to the check on each call.

    Args:
        source: The type arriving, without the ``None`` its whole value may be.
        target: The type expected, without its ``Param``.
        choices: The target's choices, each id in its JSON form, as the target read them.
    """
    given = _json_kinds(source)
    if given is None:
        return False
    # a type variable, or the Any an unbound one becomes, keeps a value as it is given
    kept = [m for m in union_members(target) if m is not Any and not isinstance(m, TypeVar)]
    if any(_json_kinds(member) is None for member in kept):
        return False
    return not any(_json_kind(choice.id) in given for choice in choices)


def _json_kinds(hint: Any) -> set[str] | None:
    """The kinds of JSON a value of ``hint`` is written as, or ``None`` when ``hint`` isn't made of plain types.

    ``int | str`` is written as a number or text, an enum as its members' values are, and a ``Literal`` as its own
    values. A limit on a member, as ``Annotated[str, Param(max_length=3)]``, changes no kind; any other check
    might, so a member with one isn't plain.
    """
    kinds: set[str] = set()
    for member in union_members(hint):
        if get_origin(member) is Annotated:
            member, *metadata = get_args(member)
            if not all(isinstance(one, Param) for one in metadata):
                return None
        if get_origin(member) is Literal:
            kinds |= {_json_kind(value) for value in get_args(member)}
        elif (
            isinstance(member, type)
            and issubclass(member, Enum)
            and not hasattr(member, "__get_pydantic_core_schema__")
        ):
            kinds |= {_json_kind(one.value) for one in member}
        elif member in _JSON_KINDS:
            kinds.add(_JSON_KINDS[member])
        else:
            return None
    return kinds


def _json_kind(value: Any) -> str:
    """The kind of JSON ``value`` is written as: ``True`` is a yes or no, ``1`` a number, ``"a"`` text."""
    if isinstance(value, bool):
        return "yes or no"
    return _JSON_KINDS.get(type(value), "other")
