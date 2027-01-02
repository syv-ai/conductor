"""A name is imported from a module of conductor only if the module's ``__all__`` lists it.

A package's ``__init__.py`` is its surface, and its ``__all__`` says what is on it. This test reads every
``from conductor... import name`` in ``packages/``, ``tests/`` and ``scripts/docs/`` and checks each name against that list. A submodule
imported by name is a module, not a name on the surface, and is allowed. A relative import stays inside its own
package, so it is not checked.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
from ast import ImportFrom
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _is_conductors(module_name: str) -> bool:
    """Says whether ``module_name`` is conductor or a module inside it."""
    return module_name == "conductor" or module_name.startswith("conductor.")


def _unlisted(path: Path) -> list[str]:
    """Returns each ``from conductor... import name`` in ``path`` whose module doesn't list the name."""
    found = []
    for statement in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if (
            not isinstance(statement, ImportFrom)
            or statement.level
            or not _is_conductors(statement.module or "")
        ):
            continue
        module_name = statement.module or ""
        module = importlib.import_module(module_name)
        listed = getattr(module, "__all__", ())
        for alias in statement.names:
            submodule = hasattr(module, "__path__") and importlib.util.find_spec(
                f"{module_name}.{alias.name}"
            )
            if alias.name not in listed and not submodule:
                found.append(
                    f"{path.relative_to(ROOT)}:{statement.lineno}: {alias.name} from {module_name}"
                )
    return found


def test_every_name_imported_from_conductor_is_one_its_module_lists() -> None:
    files = sorted(
        path
        for folder in ("packages", "tests", "scripts/docs")
        for path in (ROOT / folder).rglob("*.py")
        if "__pycache__" not in path.parts
    )
    assert [line for path in files for line in _unlisted(path)] == []
