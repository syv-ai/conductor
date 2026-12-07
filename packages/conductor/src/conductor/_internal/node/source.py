"""A node function's source, as ``@node`` reads it.

``@node`` reads the source of the function under it once, with ``read_code``, and gets two things from it. One is
the code as text, which a compiled node hashes into its code fingerprint: the function's own code, and the source of
what it uses from its own package (``_used_text``). The other is whether its own body has a ``raise Ask(...)``, so
a node that asks a person without ``asks=True`` is refused where it is declared.
"""

from __future__ import annotations

import ast
import functools
import inspect
import linecache
import sys
import sysconfig
from ast import (
    AST,
    AnnAssign,
    Assign,
    AsyncFunctionDef,
    Attribute,
    AugAssign,
    Call,
    ClassDef,
    FunctionDef,
    If,
    Import,
    ImportFrom,
    Lambda,
    Load,
    Module,
    Name,
    Pass,
    Raise,
    Try,
    TryStar,
    TypeAlias,
    With,
)
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from importlib.machinery import ModuleSpec, PathFinder
from importlib.util import resolve_name
from io import StringIO
from pathlib import Path
from tokenize import TokenError
from types import CodeType, MappingProxyType
from typing import Any

from conductor._internal.ask import Ask


def read_code(function: Callable[..., Any]) -> tuple[str, bool]:
    """Returns a function's code as text, and whether it raises ``Ask``, from one reading of its source.

    The text is the function's own code (``_code_text``), then the source of what it uses from its own package
    (``_used_text``), when it uses anything. It is the same in every process. A function whose source can't be read
    (see ``_own_definition``) is written from its own bytecode alone, which changes with each Python version and
    keeps docstrings. Its ``Ask`` can't be seen, so it counts as raising none.
    """
    function = inspect.unwrap(function)
    definition = _own_definition(function)
    if definition is None:
        return _bytecode_text(function.__code__), False
    # Before the text is written, since writing it strips the definition's name and docstrings.
    raises = _raises_ask(function, definition)
    own = _code_text(definition)
    # After, so the names in the ``@node`` line, such as a description's, aren't taken as used.
    used = _used_text(function, definition)
    return (f"{own}\n{used}" if used else own), raises


def _code_text(definition: FunctionDef | AsyncFunctionDef) -> str:
    """Returns a function's own code as text, as ``_written`` writes it, without its name or its ``@node`` line.

    The ``@node`` line is the first decorator, when it is ``@node(...)`` or ``@registry.node(...)``. Another
    decorator stays, with its arguments. So the function's name or its ``@node`` line can change, and the text stays
    the same. It changes ``definition`` in place.
    """
    definition.name = ""
    if definition.decorator_list and _is_node_line(definition.decorator_list[0]):
        definition.decorator_list = definition.decorator_list[1:]
    return _written(definition)


def _written(definition: ast.stmt) -> str:
    """Returns a definition as text that's the same on every Python version, leaving out docstrings.

    The text is the parsed definition, written out again by ``ast.unparse``, without the docstrings of the
    definition and of every function and class inside it. So a comment, a blank line, the layout or a docstring can
    change, and the text stays the same. A docstring that's all of a body is written as ``pass``. It changes
    ``definition`` in place.
    """
    for part in ast.walk(definition):
        if (
            isinstance(part, FunctionDef | AsyncFunctionDef | ClassDef)
            and ast.get_docstring(part, clean=False) is not None
        ):
            part.body = part.body[1:] or [Pass()]
    return ast.unparse(definition)


def _is_node_line(decorator: ast.expr) -> bool:
    """Whether a decorator is a node's ``@node`` line: ``@node(...)``, or ``@registry.node(...)``."""
    called = decorator.func if isinstance(decorator, Call) else decorator
    return (isinstance(called, Name) and called.id == "node") or (
        isinstance(called, Attribute) and called.attr == "node"
    )


def _used_text(function: Callable[..., Any], definition: FunctionDef | AsyncFunctionDef) -> str:
    """Returns the source of the definitions of its own package a function uses, as text, or ``""`` if it uses none.

    ``definition`` is the function's ``def`` as ``_code_text`` left it, so its ``@node`` line is gone.

    A definition is a ``def``, a ``class`` or an assignment at the top level of a module, or inside an ``if``, a
    ``try`` or a ``with`` there. The function uses one when its code names it: ``PROMPT``, ``helper(...)``, or
    ``prompts.SUMMARY`` after ``from . import prompts``. A name is looked up in the source of the module that uses
    it, through the imports inside the code that names it, then that module's own imports, a ``from m import *``
    among them. So a definition below the function counts as much as one above it. What a definition uses counts
    by the same rule, its decorators' names too, and each one is read once, so a helper's helper counts and a cycle
    ends. The own package is told by ``_OwnPackage``.

    Each definition counts by its code, as ``_written`` writes it with its name and decorators, never by its value.
    So ``STARTED = str(uuid4())`` is the same text in every process, swapping the bodies of two helpers changes the
    text, and a comment or a docstring doesn't. The texts are sorted.
    """
    home = _function_module(function)
    own_package = _OwnPackage.of(function)
    seen: set[tuple[str, tuple[str, ...], int]] = set()
    if function.__qualname__ == function.__code__.co_name:
        # A function at the top level: its own def is its own code, not a use.
        seen.add((home.name, (function.__code__.co_name,), id(_NO_IMPORTS)))
    texts: set[str] = set()
    inside = _imports_inside(definition)
    waiting = [(home, chain, inside) for chain in _names_in(definition)]
    while waiting:
        module, chain, imports = waiting.pop()
        if (module.name, chain, id(imports)) in seen:
            continue
        seen.add((module.name, chain, id(imports)))
        name, rest = chain[0], chain[1:]
        # An import inside a nested function binds the name there only, so the module's binding counts too.
        bindings = (*imports.get(name, ()), *module.source.bindings.get(name, ())) or (
            module.source.star_imports
        )
        for binding in bindings:
            if isinstance(binding, _Definition):
                texts.add(module.source.text_of(binding))
                waiting.extend((module, used, binding.imports) for used in binding.names)
                continue
            try:
                imported_name = resolve_name("." * binding.level + binding.module, module.package)
            # A relative import that can't run, as one under ``try`` or in a module run as a script.
            except ImportError:
                continue
            imported = _read_module(imported_name) if own_package.holds(imported_name) else None
            if imported is None:
                continue
            if binding.name == "*":
                if imported.source.exports(name):
                    waiting.append((imported, chain, _NO_IMPORTS))
            elif binding.name is not None:
                waiting.append((imported, (binding.name, *rest), _NO_IMPORTS))
            elif rest:
                waiting.append((imported, rest, _NO_IMPORTS))
        if name not in module.source.bindings and rest and module.is_package:
            # ``from . import prompts``: a module of the package, which its ``__init__.py`` doesn't name.
            submodule = _read_module(f"{module.name}.{name}")
            if submodule is not None:
                waiting.append((submodule, rest, _NO_IMPORTS))
    return "\n".join(sorted(texts))


@dataclass(frozen=True)
class _Import:
    """An import of one name, at the top level of a module or inside a definition.

    ``from .helpers import frame`` is ``_Import("helpers", 1, "frame")``, and ``from .helpers import *`` is
    ``_Import("helpers", 1, "*")``. ``import myapp.prompts as prompts`` imports a module, so its ``name`` is ``None``:
    ``_Import("myapp.prompts", 0, None)``.
    """

    module: str
    level: int
    name: str | None


#: The imports of code that has none inside it.
_NO_IMPORTS: Mapping[str, tuple[_Import, ...]] = MappingProxyType({})


@dataclass(frozen=True)
class _Definition:
    """A ``def``, ``class`` or assignment at the top level of a module, as ``_used_text`` reads it.

    ``start`` and ``end`` are where its source is in the module, as line and column, with its decorators. ``names``
    are the names it reads, each a dotted chain such as ``("prompts", "SUMMARY")``. ``imports`` are the imports
    inside it, by the name each binds.
    """

    start: tuple[int, int]
    end: tuple[int, int]
    names: frozenset[tuple[str, ...]]
    imports: Mapping[str, tuple[_Import, ...]]


@dataclass(frozen=True)
class _Source:
    """A module's source, with the definitions and imports of each name at its top level.

    ``lines`` are split where ``ast`` counts lines, at ``\\n``, ``\\r\\n`` and ``\\r`` only. ``star_imports`` are its
    ``from m import *`` lines. ``all_names`` is its ``__all__`` when that is a literal, else ``None``.
    """

    lines: tuple[str, ...]
    bindings: Mapping[str, tuple[_Definition | _Import, ...]]
    star_imports: tuple[_Import, ...]
    all_names: frozenset[str] | None

    def exports(self, name: str) -> bool:
        """Whether ``from`` this module ``import *`` takes a name: one in its literal ``__all__``, else a public name.

        A public name may come from the module's own ``from m import *``, which ``_used_text`` follows in turn.
        """
        return name in self.all_names if self.all_names is not None else not name.startswith("_")

    def text_of(self, definition: _Definition) -> str:
        """Returns a definition's code, as ``_written`` writes it.

        A definition too deep for ``ast.unparse`` to write, such as a sum of thousands of strings, is its exact
        source instead.
        """
        (first, column), (last, end) = definition.start, definition.end
        start = self.lines[first - 1].encode()
        if first == last:
            cut = start[column:end].decode()
        else:
            cut = "".join(
                (
                    start[column:].decode(),
                    *self.lines[first : last - 1],
                    self.lines[last - 1].encode()[:end].decode(),
                )
            )
        indent = start[:column].decode()
        try:
            # A definition inside an ``if`` or a ``try`` is indented, so it is parsed inside an "if".
            if indent and not indent.strip():
                parsed = ast.parse(f"if True:\n{indent}{cut}").body[0]
                assert isinstance(parsed, If)
                return _written(parsed.body[0])
            return _written(ast.parse(cut).body[0])
        except RecursionError:
            return cut


@dataclass(frozen=True)
class _Module:
    """A module ``_used_text`` reads: its full name, the package its relative imports start from, and its source."""

    name: str
    package: str
    is_package: bool
    source: _Source


#: The folders whose modules are installed or of the standard library, never a script's own. In a virtual
#: environment, ``purelib`` and ``platlib`` are its ``site-packages``.
_INSTALLED = frozenset(
    Path(sysconfig.get_paths()[key]).resolve()
    for key in ("stdlib", "platstdlib", "purelib", "platlib")
)


@dataclass(frozen=True)
class _OwnPackage:
    """The modules whose definitions count in a function's code: those of its own package.

    That is its top-level package, ``myapp`` for ``myapp.nodes``. A namespace package that several distributions
    share is one package. A function of a module in no package, as a script or a flat layout has, has the modules
    and packages beside its file instead, unless its folder is the standard library's or an installed one, such as
    ``site-packages``: then it has only its own module. Other packages, the standard library and conductor among
    them, are left out.
    """

    #: The top-level package's name, or ``""`` for a module in no package.
    top: str
    #: The folder of a module in no package, or ``None``.
    folder: Path | None

    @staticmethod
    def of(function: Callable[..., Any]) -> _OwnPackage:
        """Returns the own package of a function."""
        package = function.__globals__.get("__package__")
        if package:
            return _OwnPackage(package.partition(".")[0], None)
        folder = Path(inspect.getfile(function)).resolve().parent
        return _OwnPackage("", None if folder in _INSTALLED else folder)

    def holds(self, module: str) -> bool:
        """Whether a module, by its full name, is of this package."""
        top = module.partition(".")[0]
        if self.top:
            return top == self.top
        spec = _spec(top) if self.folder is not None else None
        if spec is None:
            return False
        if spec.submodule_search_locations:
            return Path(next(iter(spec.submodule_search_locations))).resolve().parent == self.folder
        return spec.origin is not None and Path(spec.origin).resolve().parent == self.folder


def _function_module(function: Callable[..., Any]) -> _Module:
    """Returns the module a function is defined in, read from the source its own source was read from."""
    path = inspect.getsourcefile(function) or ""
    text = "".join(linecache.getlines(path, function.__globals__))
    package = function.__globals__.get("__package__") or ""
    return _Module(function.__module__, package, Path(path).name == "__init__.py", _parsed(text))


def _read_module(name: str) -> _Module | None:
    """Returns a module by its full name, read through its loader, or ``None`` if it can't be found.

    It is found without being imported, so reading it runs none of its code. A module whose loader has no source,
    such as one installed as ``.pyc`` files alone, has no definitions.
    """
    spec = _spec(name)
    if spec is None:
        return None
    is_package = spec.submodule_search_locations is not None
    package = name if is_package else name.rpartition(".")[0]
    get_source = getattr(spec.loader, "get_source", None)
    try:
        text = (get_source(name) if get_source else None) or ""
    # The loader found no source for the module.
    except ImportError:
        text = ""
    return _Module(name, package, is_package, _parsed(text))


def _spec(name: str) -> ModuleSpec | None:
    """Returns how a module by its full name is loaded, or ``None`` if it can't be found, without importing it.

    A module already imported gives its own. Another is looked for in its package's folders, or on ``sys.path`` for a
    top-level one, so no package's ``__init__.py`` runs to find it.
    """
    if name in sys.modules:
        return getattr(sys.modules[name], "__spec__", None)
    parent, _, last = name.rpartition(".")
    if not parent:
        return PathFinder.find_spec(name)
    parent_spec = _spec(parent)
    if parent_spec is None or parent_spec.submodule_search_locations is None:
        return None
    return PathFinder.find_spec(name, list(parent_spec.submodule_search_locations))


#: How many module sources ``_parsed`` keeps.
_KEPT_MODULES = 256


# An exception to "Readability over speed", for work conductor's last release didn't do: parsing a module and
# finding its names costs about 15 to 22 ms per 1,500 lines, so it is paid once per module, not once per node.
@functools.lru_cache(maxsize=_KEPT_MODULES)
def _parsed(text: str) -> _Source:
    """Returns a module's source, parsed. A source that isn't Python, as one an import under ``try`` skips, has none."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        tree = Module(body=[], type_ignores=[])
    bindings: dict[str, list[_Definition | _Import]] = {}
    for name, binding in _bound_in(tree.body):
        bindings.setdefault(name, []).append(binding)
    stars = tuple(binding for binding in bindings.pop("*", ()) if isinstance(binding, _Import))
    return _Source(
        # Not str.splitlines, which also splits at characters such as U+2028 that ast doesn't count as line ends.
        tuple(StringIO(text, newline="").readlines()),
        {name: tuple(found) for name, found in bindings.items()},
        stars,
        _exported(tree),
    )


def _exported(tree: Module) -> frozenset[str] | None:
    """Returns a module's ``__all__`` when its top level gives it as a literal list or tuple of text, else ``None``."""
    for statement in tree.body:
        if isinstance(statement, Assign) and any(
            isinstance(target, Name) and target.id == "__all__" for target in statement.targets
        ):
            try:
                names = ast.literal_eval(statement.value)
            except ValueError:
                return None
            if isinstance(names, list | tuple) and all(isinstance(name, str) for name in names):
                return frozenset(names)
    return None


def _bound_in(statements: list[ast.stmt]) -> Iterator[tuple[str, _Definition | _Import]]:
    """Yields each name the statements of a module's top level bind, with its definition or import.

    A ``from m import *`` is yielded under ``"*"``.
    """
    for statement in statements:
        match statement:
            case FunctionDef() | AsyncFunctionDef() | ClassDef():
                yield statement.name, _definition(statement)
            case Assign(targets=targets):
                yield from ((name, _definition(statement)) for name in _target_names(targets))
            case AnnAssign(target=target) | AugAssign(target=target) | TypeAlias(name=target):
                yield from ((name, _definition(statement)) for name in _target_names([target]))
            case Import() | ImportFrom():
                yield from _imported_by(statement)
            case If():
                yield from _bound_in([*statement.body, *statement.orelse])
            case With():
                yield from _bound_in(statement.body)
            case Try() | TryStar():
                for block in (statement.body, statement.orelse, statement.finalbody):
                    yield from _bound_in(block)
                for handler in statement.handlers:
                    yield from _bound_in(handler.body)


def _definition(statement: ast.stmt) -> _Definition:
    """Returns a top-level ``def``, ``class`` or assignment as ``_used_text`` reads it, its decorators included."""
    decorators = getattr(statement, "decorator_list", [])
    # A decorator's position is after its "@", which stands where the definition starts on its own line.
    start = (decorators[0].lineno if decorators else statement.lineno, statement.col_offset)
    end = (statement.end_lineno or statement.lineno, statement.end_col_offset or 0)
    return _Definition(start, end, _names_in(statement), _imports_inside(statement))


def _target_names(targets: list[ast.expr]) -> Iterator[str]:
    """Yields each name an assignment binds, as ``A`` and ``B`` in ``A, B = 1, 2``."""
    for target in targets:
        for part in ast.walk(target):
            if isinstance(part, Name):
                yield part.id


def _imported_by(statement: Import | ImportFrom) -> Iterator[tuple[str, _Import]]:
    """Yields each name an import binds, with what it imports."""
    for alias in statement.names:
        if isinstance(statement, ImportFrom):
            yield (
                alias.asname or alias.name,
                _Import(statement.module or "", statement.level, alias.name),
            )
        elif alias.asname:
            yield alias.asname, _Import(alias.name, 0, None)
        else:
            top = alias.name.partition(".")[0]
            yield top, _Import(top, 0, None)


def _imports_inside(tree: AST) -> Mapping[str, tuple[_Import, ...]]:
    """Returns the imports inside a definition, such as one in a function's body, by the name each binds."""
    imports: dict[str, list[_Import]] = {}
    for part in ast.walk(tree):
        if isinstance(part, Import | ImportFrom):
            for name, imported in _imported_by(part):
                imports.setdefault(name, []).append(imported)
    if not imports:
        return _NO_IMPORTS
    return MappingProxyType({name: tuple(found) for name, found in imports.items()})


def _names_in(tree: AST) -> frozenset[tuple[str, ...]]:
    """Returns the names code reads, each as a dotted chain: ``prompts.SUMMARY`` is ``("prompts", "SUMMARY")``.

    A chain's shorter starts are in it too, as ``("prompts",)``. Names the code binds itself are in it when it reads
    them, as a local variable, which can only make it look up more than it uses.
    """
    chains = set()
    for part in ast.walk(tree):
        chain: list[str] = []
        while isinstance(part, Attribute):
            chain.append(part.attr)
            part = part.value
        if isinstance(part, Name) and isinstance(part.ctx, Load):
            chains.add((part.id, *reversed(chain)))
    return frozenset(chains)


def _raises_ask(function: Callable[..., Any], definition: FunctionDef | AsyncFunctionDef) -> bool:
    """Whether a function's own body has a ``raise`` of conductor's ``Ask``, or of a subclass of it.

    It reads the function's own body only. A function, lambda or class defined inside has names of its own, and may
    never be called, so what it raises is left to the run. The name raised is looked up where the function looks it
    up when it runs: in its closure, then its module. So ``raise A(...)`` after ``from conductor import Ask as A`` at
    the top of the module counts, and so does ``raise conductor.Ask(...)``. A ``raise`` counts wherever it is in the
    body, even under ``if False:``.

    It sees only what the source says. An ``Ask`` raised by a function this one calls, by a function defined inside
    it, or kept in a variable first, and a name the function binds itself, such as an import inside its body, all
    give ``False``. The run refuses such an ``Ask`` when it is raised (``ask_not_declared``).
    """
    code = function.__code__
    closure = dict(zip(code.co_freevars, function.__closure__ or (), strict=True))
    own = {*code.co_varnames, *code.co_cellvars}

    def named(expression: ast.expr) -> object:
        """The value a name or a dotted name in the source stands for, or ``None`` if it can't be told."""
        if isinstance(expression, Attribute):
            return inspect.getattr_static(named(expression.value), expression.attr, None)
        if not isinstance(expression, Name) or expression.id in own:
            return None
        if expression.id in closure:
            try:
                return closure[expression.id].cell_contents
            # A cell that is empty until the enclosing function sets it.
            except ValueError:
                return None
        return function.__globals__.get(expression.id)

    parts: list[AST] = list(definition.body)
    while parts:
        part = parts.pop()
        if isinstance(part, Raise) and part.exc is not None:
            raised = named(part.exc.func if isinstance(part.exc, Call) else part.exc)
            if isinstance(raised, type) and issubclass(raised, Ask):
                return True
        # A scope of its own, whose names the function's own names don't say.
        if not isinstance(part, FunctionDef | AsyncFunctionDef | ClassDef | Lambda):
            parts.extend(ast.iter_child_nodes(part))
    return False


def _own_definition(function: Callable[..., Any]) -> FunctionDef | AsyncFunctionDef | None:
    """Returns the ``def`` of a function, parsed from its source, or ``None`` if its source can't be read.

    That is any function whose source ``inspect.getsource`` can't read: one made by ``exec`` with no file, one typed
    into ``python -c`` or a REPL that keeps no source, or one from a package installed without its ``.py`` files. It
    is also a lambda, whose source is the whole line it's on, which may hold other code. And it is a function whose
    lines at its place aren't Python, hold no def, or start with a def of another name than the one its code was
    compiled with, as when ``exec`` compiles a text under a real file's name. A def of the same name at the same
    place is taken as the function's own.
    """
    # The name the code was compiled with, which a factory that sets ``__name__`` after the def doesn't change.
    name = function.__code__.co_name
    if name == "<lambda>":
        return None
    try:
        source = inspect.getsource(function)
        # A function defined inside another is indented, and a string in it may start at column 0, so the source is
        # parsed inside an "if" rather than dedented.
        tree = ast.parse(f"if True:\n{source}" if source[0].isspace() else source)
    # OSError: no file. TokenError and SyntaxError: the lines read aren't Python, so they aren't this function.
    except (OSError, TokenError, SyntaxError):
        return None
    definition = next(
        (part for part in ast.walk(tree) if isinstance(part, FunctionDef | AsyncFunctionDef)),
        None,
    )
    if definition is None or definition.name != name:
        return None
    return definition


def _bytecode_text(code: CodeType) -> str:
    """Returns a function's bytecode, constants and names as text that's the same in every process.

    A function or class defined inside is written out from its own code.
    """
    return f"{code.co_code.hex()}:{[_constant_text(c) for c in code.co_consts]}:{code.co_names}"


def _constant_text(constant: Any) -> str:
    """Returns a constant as text that's the same in every process.

    A set's members are sorted, since a set's order depends on the process's hash seed.
    """
    if isinstance(constant, CodeType):
        return _bytecode_text(constant)
    if isinstance(constant, frozenset):
        return f"frozenset({sorted(_constant_text(c) for c in constant)})"
    if isinstance(constant, tuple):
        return f"({', '.join(_constant_text(c) for c in constant)},)"
    return repr(constant)
