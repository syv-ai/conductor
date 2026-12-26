"""Which public members of conductor's classes the reference leaves out. The tests of each package use it."""

import inspect
import re
from collections.abc import Iterable
from types import ModuleType

from conductor.about import get_content
from conductor.widgets import Widget

_CODE = re.compile(r"```.*?```|`[^`\n]+`", re.DOTALL)
#: A text in the code. A word in one names nothing.
_TEXT = re.compile(r""""(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'""")
#: A name written as a member is: ``run.waiting``, ``Policy(retries=3)``, or first in a piece of code of its own.
_MEMBER = re.compile(r"(?<=\.)\w+|\w+(?==)|(?<=^`)\w+")


def members_not_in_the_reference(modules: Iterable[ModuleType]) -> set[str]:
    """Returns each public member of a class ``modules`` export that no code of the reference writes as a member.

    The reference doesn't always say whose member it is, so a name counts for every class. A member is returned as
    ``Class.member``. One that a class from outside conductor has too, such as a hook of
    pydantic's, is that class's to document. A widget's settings are described in its docstring.
    """
    code = [_TEXT.sub('""', piece) for piece in _CODE.findall(get_content())]
    named = {name for piece in code for name in _MEMBER.findall(piece)}
    exported = [getattr(module, name) for module in modules for name in module.__all__]
    left_out = set()
    for cls in filter(inspect.isclass, exported):
        if issubclass(cls, Widget):
            continue
        own = [base for base in cls.__mro__ if base.__module__.startswith("conductor")]
        others = {name for base in cls.__mro__ if base not in own for name in vars(base)}
        members = {name for base in own for name in (*vars(base), *inspect.get_annotations(base))}
        left_out |= {
            f"{cls.__name__}.{name}"
            for name in members - others - named
            if not name.startswith("_")
        }
    return left_out
