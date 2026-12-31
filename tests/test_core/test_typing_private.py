"""``typing`` still builds a hint as conductor relies on where Python doesn't document it.

Conductor uses a few undocumented parts of ``typing``, all in ``base/typing_private.py``. A new
Python may change either without notice. These tests call each helper there on the running Python, so the one that
fails names what changed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, Generic, Literal, NotRequired, Optional, TypeVar, Union, get_args

import pytest
from annotated_types import Ge

# a test that reaches inside: it calls the helpers it guards, so a change in Python fails here first
from conductor._internal.base import (  # noqa: TID251, PLC2701
    AliasAskedAgain,
    annotated,
    forget_built_hints,
    union_of,
    with_arguments,
)

from tests.test_core.nodes import printed_in_processes

T, U = TypeVar("T"), TypeVar("U")


class Box[T]:
    """A generic class, whose hints ``typing`` keeps."""


_ORDERS = [(int, str), (str, int)]


def test_annotated_is_python_s_own_and_keeps_the_order_of_a_union_in_it() -> None:
    """``annotated`` gives what ``Annotated[...]`` does, with the members of its type in the order given."""
    made = [annotated(union_of(order), Ge(0)) for order in _ORDERS]

    assert made == [Annotated[int | str, Ge(0)], Annotated[str | int, Ge(0)]]
    assert [get_args(get_args(hint)[0]) for hint in made] == _ORDERS
    assert annotated(Annotated[int, Ge(0)], Ge(1)) == Annotated[int, Ge(0), Ge(1)]
    assert annotated(int) is int


def test_a_union_is_python_s_own_and_keeps_the_order_of_a_union_inside_a_member() -> None:
    """``union_of`` gives what ``|`` does, flat and each member once, with every member as it was given."""
    boxes = [with_arguments(Box, (union_of(order),)) for order in _ORDERS]
    made = [union_of((box, type(None))) for box in boxes]

    assert made == [Box[int | str] | None, Box[str | int] | None]
    assert [get_args(get_args(hint)[0])[0] for hint in made] == [int | str, str | int]
    assert [get_args(get_args(get_args(hint)[0])[0]) for hint in made] == _ORDERS
    assert get_args(union_of((Box[int] | None, str, Box[int]))) == (Box[int], type(None), str)
    assert union_of((int, str, int)) == Union[int, str]  # noqa: UP007
    assert union_of((Literal["a"], None)) == Optional[Literal["a"]]  # noqa: UP045
    assert union_of((int,)) is int


@pytest.mark.parametrize("order", _ORDERS)
@pytest.mark.parametrize(
    "generic",
    [list, list[bool], tuple[bool], Box, Box[bool], NotRequired[bool]],
    ids=str,
)
def test_a_generic_gets_its_arguments_in_the_order_given(
    generic: Any, order: tuple[type, type]
) -> None:
    """``with_arguments`` gives a class or a hint its arguments, whichever equal hint was made before."""
    made = with_arguments(generic, (union_of(order),))

    assert get_args(get_args(made)[0]) == order


def test_an_annotated_gets_another_type_and_keeps_its_metadata() -> None:
    """``with_arguments`` on an ``Annotated`` replaces the type it annotates."""
    assert with_arguments(Annotated[bool, Ge(0)], (int,)) == Annotated[int, Ge(0)]


class Asked(Generic[T]):
    """A generic class that gives another hint once its argument is known."""

    def __class_getitem__(cls, argument: Any) -> Any:
        return AliasAskedAgain(cls, (argument,)) if argument in (T, U) else dict[argument, argument]


def test_an_alias_asked_again_asks_its_class_wherever_its_variable_is_filled_in() -> None:
    """``with_arguments`` and ``typing``'s own subscript both ask the class."""
    hint: Any = list[Asked[T]]

    assert get_args(hint) == (Asked[T],) and hint.__parameters__ == (T,)
    assert with_arguments(Asked[T], (int,)) == dict[int, int]
    assert hint[int] == list[dict[int, int]]
    assert hint[U].__parameters__ == (U,)


def test_a_union_takes_a_member_that_has_no_hash_once() -> None:
    """A member's metadata may be an instance of a plain dataclass, which has no hash."""

    @dataclass
    class Note:
        text: str

    noted = [Annotated[int, Note("a")], Annotated[int, Note("a")]]

    assert get_args(union_of((noted[0], str, noted[1]))) == (noted[0], str)


def test_after_the_caches_are_emptied_a_hint_is_built_as_it_is_written() -> None:
    """Every form ``typing`` builds comes in the order written, and a hint kept from before is still equal to it."""

    def built(both: Any) -> list[Any]:
        return [Box[both], Annotated[both, Ge(0)], Optional[Box[both]], NotRequired[both]]  # noqa: UP045

    before = built(int | str)
    kept = {hint: index for index, hint in enumerate(before)}
    forget_built_hints()
    after = built(str | int)

    assert ["str | int" in repr(hint) for hint in after] == [True] * 4
    assert ["int | str" in repr(hint) for hint in before] == [True] * 4
    assert [kept[hint] for hint in after] == [0, 1, 2, 3]


def test_importing_conductor_on_a_python_without_copy_with_names_the_cause() -> None:
    code = """
import typing

import polars
import pydantic

del typing._GenericAlias.copy_with
try:
    import conductor
except ImportError as error:
    print(error)
"""

    (printed,) = printed_in_processes(code, ("1",))

    assert printed.startswith("conductor can't build type hints on this Python")
