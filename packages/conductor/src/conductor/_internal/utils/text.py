"""Small helpers for the text conductor writes, such as ``"a, b"``, ``"3 nodes"`` or the title "Split lines"."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from itertools import pairwise

#: What stands between two words of an id.
_BETWEEN_WORDS = re.compile(r"[-_\s]+")


def comma_separated(items: Iterable[object], empty: str = "none") -> str:
    """Joins the items with commas, for use in a sentence.

    ``comma_separated(["a", "b"])`` returns ``"a, b"``. With no items it returns ``empty`` instead, so a message
    reads "the outputs are none" rather than "the outputs are ".
    """
    return ", ".join(str(item) for item in items) or empty


def plural(count: int, word: str) -> str:
    """Returns the count and the word, adding an ``s`` unless the count is 1.

    ``plural(1, "node")`` returns ``"1 node"``, and ``plural(0, "node")`` returns ``"0 nodes"``.
    """
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def qualified_name(named: type | Callable[..., object]) -> str:
    """Returns the full name of a class or function: its module, a dot, and its name inside the module.

    For a function ``shout`` in ``my_nodes/text.py``, that is ``"my_nodes.text.shout"``. A method's name includes
    its class, as in ``"my_nodes.text.Shouter.shout"``.
    """
    return f"{named.__module__}.{named.__qualname__}"


def written_out(name: str) -> str:
    """Returns a name from code as a title a person reads: its words with spaces, the first with a capital.

    ``"split-lines"``, ``"split_lines"`` and ``"splitLines"`` are all "Split lines". A word in capitals, such as the
    acronym in ``"IPAddress"``, keeps them: "IP address". So does one with a plural s: "Parse URLs". A name with no words in it, such as ``"--"``, is returned as
    it is.
    """
    words = [
        run[start:end]
        for run in _BETWEEN_WORDS.split(name)
        for start, end in pairwise([0, *_inner_starts(run), len(run)])
        if run
    ]
    if not words:
        return name
    first, *rest = words
    return " ".join(
        [
            first[0].upper() + first[1:],
            *(word if _in_capitals(word) else word.lower() for word in rest),
        ]
    )


def _inner_starts(run: str) -> list[int]:
    """Returns where a word starts inside ``run``, text with no space, ``-`` or ``_`` in it.

    That is at a capital after a small letter, as at the ``L`` of ``splitLines``, or before one, as at the ``A`` of
    ``IPAddress``. The plural s of ``URLs`` is no such small letter.
    """
    return [
        at
        for at in range(1, len(run))
        if run[at].isupper()
        and (run[at - 1].islower() or (run[at + 1 : at + 2].islower() and not _is_plural(run, at)))
    ]


def _is_plural(run: str, at: int) -> bool:
    """Whether the capital at ``at`` is the last of an acronym with a plural s after it, as the ``L`` of ``URLs``."""
    return run[at + 1] == "s" and not run[at + 2 : at + 3].islower()


def _in_capitals(word: str) -> bool:
    """Whether ``word`` is written in capitals, as ``A`` and ``IP`` are, and ``URLs`` with its plural s."""
    return word.isupper() or (len(word) > 2 and word[-1] == "s" and word[:-1].isupper())
