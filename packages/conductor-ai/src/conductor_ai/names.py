"""The name a model knows a node or an input by.

Conductor's names are wider than what the model providers take: an id may have a colon, a space or an ``é`` in it, and
be of any length. OpenAI, Anthropic and Google all take a tool's name of letters, digits, ``_`` and ``-``, of at most
64 characters, that starts with a letter or ``_``. Anthropic holds an input's name to those characters and that length
too.
"""

from __future__ import annotations

import re

_LONGEST = 64

#: A character the providers refuse, or the empty place before a first one that no name may start with.
_NOT_TAKEN = re.compile(r"[^A-Za-z0-9_-]|^(?=[0-9-])")


def tool_name(name: str) -> str:
    """Returns ``name`` as every model provider takes it.

    Each character that isn't an ASCII letter, a digit, ``_`` or ``-`` is written ``_``, a name that would start with a
    digit or ``-`` gets a ``_`` in front, and the whole is cut at 64 characters. ``"cut-text"`` is itself, and
    ``"prénom usuel"`` is ``"pr_nom_usuel"``. The name follows from the text alone, so it is the same in every process.
    """
    return _NOT_TAKEN.sub("_", name)[:_LONGEST]
