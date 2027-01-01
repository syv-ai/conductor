"""Filling a sentence from a ``ctx``, and checking one a host gives.

A sentence is text with a field such as ``{input}`` where a value goes. A kind of problem has one, and a host gives its
own for a kind or for an error in ``ctx.errors`` (``ProblemCatalogue.with_sentences``). All are filled by the one rule
the reference states ("How a sentence is filled").
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from re import Match

from conductor._internal.utils import comma_separated

#: A field of a sentence, such as ``{node_id}``.
_FIELD = re.compile(r"\{(\w+)\}")

#: What stands in a sentence of a host's for an empty list, or for a value that isn't there. It reads in any language.
NOTHING = "–"


def fields(sentence: str) -> set[str]:
    """Returns the names of the fields of a sentence."""
    return set(_FIELD.findall(sentence))


def filled(sentence: str, ctx: Mapping[str, object], nothing: str = "none") -> str | None:
    """Fills a sentence from ``ctx``, or returns ``None`` when ``ctx`` lacks a key it names.

    A value is written as ``str`` writes it, and a list as its items joined by ``", "``. A text with a full stop or a
    comma right after its field drops the full stops it ends with, so they don't double.

    Args:
        sentence: The sentence.
        ctx: The values, by key.
        nothing: What stands for an empty list, or for ``None``.
    """
    if not fields(sentence) <= ctx.keys():
        return None

    def value(field: Match[str]) -> str:
        found = ctx[field[1]]
        if found is None:
            return nothing
        if isinstance(found, list):
            return comma_separated(found, empty=nothing)
        if isinstance(found, str) and sentence[field.end() : field.end() + 1] in (".", ","):
            return found.rstrip(".")
        return str(found)

    return _FIELD.sub(value, sentence)


def sentence_faults(worded: str, sentence: object, keys: Collection[str]) -> list[str]:
    """Returns what is wrong with a host's sentence for ``worded``, one text per fault.

    Args:
        worded: What the sentence is for, the type of a problem or of an error.
        sentence: The host's sentence. It may come from a file of translations, so it may be anything.
        keys: The keys its fields may name.
    """
    if not isinstance(sentence, str):
        return [f"the sentence for '{worded}' is a {type(sentence).__name__}, not text"]
    faults = []
    if re.search(r"[{}]", _FIELD.sub("", sentence)):
        faults.append(f"the sentence for '{worded}' has a brace that is no field such as {{name}}")
    faults += [
        f"the sentence for '{worded}' has {{{name}}}, and the ctx of '{worded}' has {comma_separated(keys, empty='no keys')}"
        for name in dict.fromkeys(_FIELD.findall(sentence))
        if name not in keys
    ]
    return faults
