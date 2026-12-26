"""Which public members of conductor's classes the reference leaves out. The tests of each package use it."""

import inspect
import re
from collections.abc import Iterable
from types import ModuleType

from conductor.about import get_content
from conductor.widgets import Widget

_CODE = re.compile(r"```.*?```|`[^`\n]+`", re.DOTALL)


def members_not_in_the_reference(modules: Iterable[ModuleType]) -> set[str]:
    """Returns each public member of a class ``modules`` export whose name is in no code of the reference.

    A member is written ``Class.member``. One that a class from outside conductor has too, such as a hook of
    pydantic's, is that class's to document. A widget's settings are described in its docstring.
    """
    named = set(re.findall(r"\w+", " ".join(_CODE.findall(get_content()))))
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
