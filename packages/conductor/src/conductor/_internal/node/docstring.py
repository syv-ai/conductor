"""Reads what a function's docstring tells a person about its node: what it does, and what each input is for.

The first paragraph describes the node, and the ``Args:`` section of a Google-style docstring its inputs::

    Keeps the first letters of a text.

    Args:
        text: The text to cut.
        n: How many letters to keep.

Everything else in it is for a developer. ``@node`` reads it only for a node that writes no description in its code.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Iterable, Iterator
from itertools import pairwise, takewhile

#: The line an ``Args:`` section starts with. It isn't indented.
_ARGS = "Args:"

#: The first line of what a section says of one name: the name, perhaps its type in brackets, a colon and the text.
_OF_A_NAME = re.compile(r"(\w+)\s*(?:\(.*?\))?\s*:(.*)")


def read_docstring(function: Callable[..., object]) -> tuple[str | None, dict[str, str]]:
    """Returns the texts of a function's docstring: the first paragraph, and the text of each name under ``Args:``.

    Each is one paragraph with its lines joined to one text, so what comes after a blank line isn't in it. The first
    is ``None`` when there is none, and a name with no text is left out. A method that overrides another doesn't take
    the other's docstring.
    """
    lines = inspect.cleandoc(function.__doc__ or "").split("\n")
    before = list(takewhile(lambda line: line.rstrip() != _ARGS, lines))
    under_args = takewhile(lambda line: not line or line[0].isspace(), lines[len(before) + 1 :])
    of_names = {name: _first_paragraph(text) for name, text in _by_name(list(under_args))}
    return _first_paragraph(before), {name: text for name, text in of_names.items() if text}


def _by_name(section: list[str]) -> Iterator[tuple[str, list[str]]]:
    """Yields each name of an ``Args:`` section with the lines of its text, which are indented deeper than the first
    name."""
    indents = [
        (at, len(line) - len(line.lstrip())) for at, line in enumerate(section) if line.strip()
    ]
    starts = [at for at, indent in indents if indent <= indents[0][1]]
    for start, end in pairwise([*starts, len(section)]):
        if (named := _OF_A_NAME.fullmatch(section[start].strip())) is not None:
            name, text = named.groups()
            yield name, [text, *section[start + 1 : end]]


def _first_paragraph(lines: Iterable[str]) -> str | None:
    """Returns the lines up to the first blank one as one text, or ``None`` if there is none."""
    text = "\n".join(lines).strip()
    return " ".join(takewhile(bool, map(str.strip, text.split("\n")))) or None
