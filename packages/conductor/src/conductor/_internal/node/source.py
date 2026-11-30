"""A node function's source, as ``@node`` reads it.

``@node`` reads the source of the function under it once, with ``read_code``, and gets two things from it. One is
the code as text, which a compiled node hashes into its code fingerprint. It holds the function's own code and what
the function reads from outside it: the constants it reads, and the code of the functions of its own package it
calls (``_outside_text``). The other is whether its own body has a ``raise Ask(...)``, so a node that asks a person
without ``asks=True`` is refused where it is declared.
"""

from __future__ import annotations

import ast
import inspect
from ast import (
    AST,
    AsyncFunctionDef,
    Attribute,
    Call,
    ClassDef,
    FunctionDef,
    Lambda,
    Name,
    Pass,
    Raise,
)
from collections.abc import Callable
from tokenize import TokenError
from types import CodeType, FunctionType, ModuleType
from typing import Any, Final

from conductor._internal.ask import Ask
from conductor._internal.base import canonical_json, plain_json


def read_code(function: Callable[..., Any]) -> tuple[str, bool]:
    """Returns a function's code as text, and whether it raises ``Ask``, from one reading of its source.

    The text is the function's own code (``_own_text``), followed by what it reads from outside it
    (``_outside_text``) when it reads anything. A function that reads nothing from outside keeps the text it had
    before conductor looked outside, so its fingerprint stays the same. The text is the same on every Python version
    (see ``_code_text``). A function whose source can't be read (see ``_own_definition``) is written from its
    bytecode instead, which changes with each Python version and keeps docstrings. Its ``Ask`` can't be seen, so it
    counts as raising none.

    What the function reads is read now, when ``@node`` declares it. So a constant changed later in the same process
    doesn't change the text; a constant changed in the code does, once the process that declares the node again
    reads it, as after a deploy.
    """
    function = inspect.unwrap(function)
    definition = _own_definition(function)
    if definition is None:
        own, raises = _bytecode_text(function.__code__), False
    else:
        # Before the text is written, since writing it strips the definition's name and docstrings.
        raises = _raises_ask(function, definition)
        own = _code_text(definition)
    # Always a function once unwrapped, since ``@node`` reads its signature first; the check is for the type checker.
    outside = _outside_text(function) if isinstance(function, FunctionType) else ""
    return (f"{own}\n{outside}" if outside else own), raises


def _own_text(function: FunctionType) -> str:
    """Returns a function's own code as text, as ``read_code`` writes it, without what it reads from outside."""
    definition = _own_definition(function)
    return _bytecode_text(function.__code__) if definition is None else _code_text(definition)


#: What ``_json_form`` returns for a value that has no JSON form.
_NO_JSON_FORM: Final = object()

#: The types of the constants ``_json_form`` walks into, besides ``dict``. A subclass of one is left out.
_CONTAINERS: Final = (list, tuple, set, frozenset)


def _outside_text(function: FunctionType) -> str:
    """Returns what a function reads from outside itself as text that's the same in every process, or ``""``.

    It reads each name the function's code uses, in its body and in every function, lambda or comprehension inside
    it, from the function's module and from its closure, and takes three kinds of value:

    - A constant: ``None``, a ``bool``, ``int``, ``float``, ``str`` or ``bytes``, or a ``list``, ``tuple``, ``set``,
      ``frozenset`` or ``dict`` with ``str`` keys that holds only constants. The types must be exactly these, so an
      enum or a subclass of ``str`` is left out. It is written as its JSON, with a set's members sorted.
    - A function of the node's own top-level package, the first part of its ``__module__``: its own code as
      ``read_code`` writes it, and then what it reads, by the same rules. A function is read once, so a function
      that calls itself, or two that call each other, end.
    - A module of the node's own top-level package, as in ``prompts.SUMMARY``: each of its attributes that the
      function's code names, by the same rules.

    Everything else is left out: a module or function of another package (the standard library, ``openai``,
    conductor), a class, and an object such as a client, or a constant that holds one. A name the function reads as
    an attribute of something else, as ``upper`` in ``text.upper()``, is looked up in its module too, and taken if
    the module has a constant or a function of that name.

    The text lists each function read, the node's own first with no code, since ``read_code`` writes that, and
    each other one with its code, by its ``__qualname__``. Each one's reads are written by the name it reads them
    under, sorted.
    """
    package = _top_package(function.__module__)
    entries: list[str] = []
    walked = {id(function)}
    waiting = [function]
    while waiting:
        current = waiting.pop()
        names = sorted(_names_in(current.__code__))
        reads: dict[str, Any] = {}

        def read(name: str, value: object, modules: frozenset[int]) -> None:
            if isinstance(value, ModuleType):
                if _top_package(value.__name__) == package and id(value) not in modules:
                    attributes = vars(value)
                    for attribute in names:
                        if attribute in attributes:
                            read(
                                f"{name}.{attribute}", attributes[attribute], modules | {id(value)}
                            )
                return
            helper = _function_of(value)
            if helper is not None:
                if _top_package(helper.__module__) == package:
                    reads[name] = {"function": helper.__qualname__}
                    if id(helper) not in walked:
                        walked.add(id(helper))
                        waiting.append(helper)
                return
            form = _json_form(value, frozenset())
            if form is not _NO_JSON_FORM:
                reads[name] = {"constant": form}

        for name in names:
            if name in current.__globals__:
                read(name, current.__globals__[name], frozenset())
        for name, cell in zip(current.__code__.co_freevars, current.__closure__ or (), strict=True):
            try:
                contents = cell.cell_contents
            # A cell that is empty until the enclosing function sets it.
            except ValueError:
                continue
            read(name, contents, frozenset())
        if current is function:
            if not reads:
                return ""
            entries.append(canonical_json(["", None, reads]))
        else:
            entries.append(canonical_json([current.__qualname__, _own_text(current), reads]))
    return "\n".join(sorted(entries))


def _top_package(module: object) -> str:
    """Returns the top-level package of a module's name, such as ``"openai"`` for ``"openai.types"``."""
    return str(module).split(".")[0]


def _names_in(code: CodeType) -> set[str]:
    """Returns the names a function's code reads from outside its own variables, with those of the functions,
    lambdas, classes and comprehensions inside it.

    A name like ``__doc__`` is left out. A class body reads its module's ``__name__`` and writes its ``__doc__``, and
    a module's ``__file__`` says where it was loaded from, none of which is the node's code.
    """
    names = {name for name in code.co_names if not (name.startswith("__") and name.endswith("__"))}
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            names |= _names_in(constant)
    return names


def _function_of(value: object) -> FunctionType | None:
    """Returns the Python function a value is, unwrapped from its decorators, or ``None`` if it is no function.

    ``__wrapped__`` is looked for without calling the value's own ``__getattr__``, so an object such as a client or
    a mock is never asked for it.
    """
    if not callable(value):
        return None
    if (
        not isinstance(value, FunctionType)
        and inspect.getattr_static(value, "__wrapped__", None) is None
    ):
        return None
    try:
        unwrapped = inspect.unwrap(value)
    # A chain of __wrapped__ that loops.
    except ValueError:
        return None
    return unwrapped if isinstance(unwrapped, FunctionType) else None


def _json_form(value: object, holding: frozenset[int]) -> Any:
    """Returns a constant as plain JSON data, or ``_NO_JSON_FORM`` if it isn't one (see ``_outside_text``).

    ``holding`` is the ids of the lists, sets and dicts around the value, so a list that holds itself has no form.
    """
    if value is None or type(value) in (bool, int, float, str):
        return value
    if type(value) is bytes:
        return plain_json(value)
    if id(value) in holding:
        return _NO_JSON_FORM
    holding |= {id(value)}
    if type(value) is dict:
        if not all(type(key) is str for key in value):
            return _NO_JSON_FORM
        form = {key: _json_form(item, holding) for key, item in value.items()}
        return _NO_JSON_FORM if any(item is _NO_JSON_FORM for item in form.values()) else form
    # Both checks: the first tells the type checker the value can be walked, the second leaves out a subclass.
    if isinstance(value, list | tuple | set | frozenset) and type(value) in _CONTAINERS:
        items = [_json_form(item, holding) for item in value]
        if any(item is _NO_JSON_FORM for item in items):
            return _NO_JSON_FORM
        # A set's order depends on the process's hash seed.
        return sorted(items, key=canonical_json) if type(value) in (set, frozenset) else items
    return _NO_JSON_FORM


def _code_text(definition: FunctionDef | AsyncFunctionDef) -> str:
    """Returns a function's code as text that's the same on every Python version, leaving out docstrings.

    The text is the parsed ``def``, written out again by ``ast.unparse``. It leaves out the function's name and
    decorators, and the docstrings of the function and of every function and class inside it. So a comment, a blank
    line, a docstring, the function's name or its ``@node`` line can change, and the text stays the same. A
    docstring that's all of a body is written as ``pass``. It changes ``definition`` in place.
    """
    definition.name, definition.decorator_list = "", []
    for part in ast.walk(definition):
        if (
            isinstance(part, FunctionDef | AsyncFunctionDef | ClassDef)
            and ast.get_docstring(part, clean=False) is not None
        ):
            part.body = part.body[1:] or [Pass()]
    return ast.unparse(definition)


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
