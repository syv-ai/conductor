"""Type hints built with their arguments in the order given.

``typing`` keeps the hints it has built, and hands back an earlier one where the arguments compare equal. Python
counts ``int | str`` and ``str | int`` as equal. So ``Series[str | int]`` may come back as the ``Series[int | str]`` some
other graph was compiled with, and a graph's types would depend on what the process did before.

Conductor builds a hint of its own from others only with ``annotated``, ``union_of`` and ``with_arguments``. They make
each one anew, so its members are in the order its caller gave.

Other hints are built by ``typing`` itself while conductor runs: those a node's hook returns, those written as text,
as every hint of a module with ``from __future__ import annotations`` is, and what a ``type X = ...`` alias stands for.
``forget_built_hints`` empties ``typing``'s caches just before each of these is built.

``AliasAskedAgain`` is a hint whose class decides what it becomes once its type variables are filled in.

For that this module uses four things ``typing`` doesn't document: an alias's ``copy_with``, the constructor of the
class an ``Annotated`` and a ``Union`` are made of, ``_GenericAlias``, the class of a generic class's hint, and
``_cleanups``, the list of what empties each cache.
``tests/test_core/test_typing_private.py`` checks each against the running Python, and fails naming the one that
changed. Importing conductor on a Python without them raises an ``ImportError`` that says so.
"""

from __future__ import annotations

import functools
import operator
import typing
from collections.abc import Iterable
from types import GenericAlias, UnionType
from typing import Annotated, Any, NotRequired, Union, cast, get_args, get_origin

#: The class of every ``Annotated[...]`` hint.
_AnnotatedAlias: Any = type(Annotated[int, None])

#: ``typing``, whose private names a type checker doesn't know.
_typing: Any = typing


def annotated(hint: Any, *metadata: Any) -> Any:
    """Returns ``Annotated[hint, *metadata]``, or ``hint`` itself when there is no metadata."""
    return _AnnotatedAlias(hint, metadata) if metadata else hint


def union_of(options: Iterable[Any]) -> Any:
    """Returns the union of ``options``, in order, such as ``int | str`` for ``int`` and ``str``.

    An option that is a union itself gives its members, and one given twice counts once, where it came first. A
    single option is returned as it is.
    """
    options = tuple(options)
    union = functools.reduce(operator.or_, options)
    # a union of plain classes is always made anew, and from Python 3.14 every union is
    if get_origin(union) is not Union or isinstance(union, UnionType):
        return union
    # compared, not hashed: a member's metadata may have no hash
    members: list[Any] = []
    for option in options:
        for member in get_args(option) if get_origin(option) in (Union, UnionType) else (option,):
            member = type(None) if member is None else member
            if member not in members:
                members.append(member)
    return type(union)(Union, tuple(members))


def with_arguments(generic: Any, arguments: tuple[Any, ...]) -> Any:
    """Returns ``generic`` with ``arguments`` as its arguments: ``list[int]`` for ``list`` and ``(int,)``.

    ``generic`` is a class or a hint that has arguments already, which are replaced: ``list[str]`` and ``(int,)`` give
    ``list[int]`` too. The one argument of an ``Annotated`` is the type it annotates, and its metadata is kept.
    """
    alias: Any = generic
    if isinstance(generic, type):
        alias = cast(Any, generic)[arguments]
    if isinstance(alias, GenericAlias):
        return GenericAlias(get_origin(alias), arguments)
    return alias.copy_with(arguments)


def forget_built_hints() -> None:
    """Empties the caches ``typing`` keeps the hints it has built in, so the next one is built as it is written.

    A hint something else keeps stays as it is. One built again is a new object, equal to the old one and with the same
    hash, so what is looked up by it is still found.

    The caches are the whole process's. So another thread can fill them again between this call and the moment a hint is
    built. The hint then still gets the other order, if that thread builds one of the same members in that order just
    then. No lock guards against it: a lock around a hook would hold every other compile back behind a slow hook, and
    could deadlock with a lock of the host's own.

    Of two hints built after one call that are equal but for their order, such as the two a hook returns, the second
    gets the order of the first. That is the same in every process.
    """
    for empty in _typing._cleanups:
        empty()


try:

    class AliasAskedAgain(_typing._GenericAlias, _root=True):  # type: ignore[misc, call-arg]  # typing's own
        """A class with its one argument, like ``Column[R]``, that asks the class again when it is filled in.

        ``Table[R]`` with ``R`` filled in is ``Table`` with another argument, and ``Table`` isn't asked. This one
        calls the class's own ``__class_getitem__``, so ``Column[R]`` with ``R`` filled in as ``Sale`` is whatever
        ``Column[Sale]`` gives. That holds whoever fills it in: conductor, pydantic, or ``typing`` as it reads a hint
        written as text.
        """

        def copy_with(self, args: tuple[Any, ...]) -> Any:
            """Returns what the class gives for the one argument in ``args``."""
            (argument,) = args
            return cast(Any, get_origin(self))[argument]

    annotated(int, None)
    forget_built_hints()
    union_of((with_arguments(NotRequired[int], (str,)), None))
except (AttributeError, TypeError) as error:
    raise ImportError(
        "conductor can't build type hints on this Python: its typing module lacks what conductor/_internal/base/"
        f"typing_private.py uses ({error}). Use a Python version conductor supports."
    ) from error
