"""``awaited``, for an ``async def`` that has a plain twin, such as ``graph.run`` and ``graph.run_sync``.

Python says of ``graph.run(inputs).outputs`` only that a coroutine has no ``outputs``. That doesn't tell someone who
writes a script what to write instead, so the coroutine these calls give says it.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Coroutine, Generator
from types import TracebackType
from typing import Any, NoReturn


class _Awaited[T](Coroutine[Any, Any, T]):
    """A coroutine that says what to write when its value is used and it wasn't awaited."""

    def __init__(self, coroutine: Coroutine[Any, Any, T], plain: str) -> None:
        self._coroutine, self._plain = coroutine, plain

    def __await__(self) -> Generator[Any, Any, T]:
        return self._coroutine.__await__()

    def send(self, value: Any, /) -> Any:
        return self._coroutine.send(value)

    def throw(
        self,
        typ: Any,
        val: BaseException | object = None,
        tb: TracebackType | None = None,
        /,
    ) -> Any:
        return self._coroutine.throw(typ) if val is None else self._coroutine.throw(typ, val, tb)

    def close(self) -> None:
        self._coroutine.close()

    def __getattr__(self, name: str) -> NoReturn:
        call = self._plain.removesuffix("_sync")
        raise AttributeError(
            f"{call}(...) is awaited, and gives no {name!r} before that. Write (await {call}(...)).{name}, or in plain code "
            f"{self._plain}(...).{name}",
            name=name,
        )


def awaited[**P, T](
    *, plain: str
) -> Callable[[Callable[P, Coroutine[Any, Any, T]]], Callable[P, Coroutine[Any, Any, T]]]:
    """Makes the coroutines of an ``async def`` name its plain twin when one is used without ``await``.

    Args:
        plain: The plain call, as a host writes it, such as ``"graph.run_sync"``. The awaited one has the same name
            without ``_sync``.
    """

    def decorate(
        function: Callable[P, Coroutine[Any, Any, T]],
    ) -> Callable[P, Coroutine[Any, Any, T]]:
        @functools.wraps(function)
        def call(*args: P.args, **kwargs: P.kwargs) -> Coroutine[Any, Any, T]:
            return _Awaited(function(*args, **kwargs), plain)

        return inspect.markcoroutinefunction(call)

    return decorate
