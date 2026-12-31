"""Small helpers that know nothing about graphs, nodes or runs.

Every other package may use them, so this one imports nothing from the rest of conductor. ``text.py`` has the
bits of English that conductor's messages are written with, and writes a name in code out as a title.
"""

from .text import comma_separated, plural, qualified_name, written_out

__all__ = ["comma_separated", "plural", "qualified_name", "written_out"]
