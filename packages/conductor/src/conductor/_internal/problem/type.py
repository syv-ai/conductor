"""``Problem``, one thing that is wrong, and how a package declares its kinds of problem.

A problem looks like one of pydantic's errors. It has the same four fields: ``type`` (which kind of problem it is), ``loc`` (where),
``msg`` (the message) and ``ctx`` (the values the message was made from).

A package declares each kind of problem it reports as a function. The function's name is the problem's ``type``, its parameters
are the ``loc`` and the ``ctx``, and it returns the message. The package keeps its kinds in a ``ProblemCatalogue``,
and calling a kind makes a ``Problem``::

    PROBLEMS = ProblemCatalogue()

    @PROBLEMS.problem
    def input_has_no_value(node_id: Annotated[str, "nodes"], input: Annotated[str, "inputs"], /) -> str:
        return f"'{input}' gets no value. Wire an edge into it."

    input_has_no_value("shout", "mark")
    # Problem(type="input_has_no_value", loc=("nodes", "shout", "inputs", "mark"),
    #         msg="'mark' gets no value. Wire an edge into it.", ctx={"node_id": "shout", "input": "mark"})

Since each kind is a plain function, a type checker checks every call to it. A host that shows people its own words
gives them to the catalogue (``with_sentences``), which then writes each problem in them (``words``).
"""

from __future__ import annotations

import inspect
import typing
from collections.abc import Callable, Iterable, Iterator, Mapping
from difflib import get_close_matches
from inspect import Parameter
from types import MappingProxyType
from typing import Annotated, Any, NotRequired, TypedDict, Union, final

from pydantic import Field, JsonValue

from conductor._internal.base import ConductorModel
from conductor._internal.utils import comma_separated

from .error_types import (
    error_keys,
    is_of_a_types_own_check,
    known_error_types,
    record_fault_messages,
)
from .sentences import NOTHING, fields, filled, sentence_faults

#: The ``ctx`` keys a sentence names an input by: ``graph_input`` for a graph input, and ``input`` for a node's. No kind of
#: conductor's has both in its sentence. A title given to ``ProblemCatalogue.words`` stands in place of either.
_INPUT_NAMES = ("graph_input", "input")


@final
class Problem(ConductorModel):
    """One thing that is wrong: which kind of problem it is, where it is, a message and the values the message was made from.

    It has the same four fields as a pydantic error. Here is one::

        Problem(type="input_has_no_value", loc=("nodes", "shout", "inputs", "mark"),
                msg="'mark' gets no value. Wire an edge into it.", ctx={"node_id": "shout", "input": "mark"})

    ``loc`` says where the problem is. It is one of two things, by where the problem was found. Most are a path in what
    was given: a graph record, or the arguments of a call. A run has no such document, so its problem names one call:

    ==========================  ==============================================================================
    ``loc`` is a path           ``("nodes", "shout", "inputs", "mark")``
    ==========================  ==============================================================================
    a problem of a graph        the path in the graph record: ``("nodes", node_id)``, ``("nodes", node_id,
                                "inputs", input)``, ``("inputs", name)`` or ``("outputs", name)``. A problem
                                inside a subgraph is in the subgraph's own graph, and its path is in that record
    a refused call              the argument, and then the steps inside it: ``("inputs", name)`` for a graph
                                input, ``("answers", waiting_id)`` for an answer, ``("timeout",)``,
                                ``("saved_run", *steps)``. A call that is refused for its graph's problems has
                                them as the graph does
    ==========================  ==============================================================================

    ==========================  ==============================================================================
    ``loc`` names a call        ``("shout", 1)``
    ==========================  ==============================================================================
    a call that failed          the node's id, then its item indexes: ``("shout", 1)`` is the call of ``shout``
                                for the second item. Inside a subgraph, the subgraph node and its item indexes
                                come first: ``("loud", 1, "shout")``. An event and a ``Waiting`` name a call
                                the same way
    a run that stopped          ``()``, when no one call stopped it (a timeout, a cancel)
    a run that couldn't go on   the place a refused call has it, in the first table: ``("inputs", name)`` for a list a
                                caller gave that is over the item limit, or ``("run_id", "nodes", node_id)`` for a
                                worker's run whose graph no longer compiles
    ==========================  ==============================================================================

    An input the record leaves out has the path it would have. A problem of a node's own output is at the node, since
    the record has no entry for the output, and ``ctx`` names it.

    Attributes:
        type: Which kind of problem it is, such as ``"input_has_no_value"``. It stays the same between versions, so a host can translate by
            it.
        loc: Where the problem is.
        msg: What is wrong and how to fix it, in English, for whoever builds the graph. Don't parse it. For the people
            who use what is built, or in another language, a host gives its own sentences
            (``ProblemCatalogue.with_sentences``).
        ctx: The values the message was made from, by name.
    """

    type: str
    loc: tuple[str | int, ...] = ()
    msg: str
    ctx: Mapping[str, JsonValue] = Field(default_factory=dict)


@final
class ProblemKind[**Params]:
    """One kind of problem, such as ``input_has_no_value``.

    It wraps the function that writes the message, and calling it makes a ``Problem``. ``@catalogue.problem``
    builds one from a function, and works out a few things from the function's signature. For ``input_has_no_value``
    above, ``type`` is ``"input_has_no_value"``, ``sentence`` is ``"'{input}' gets no value. Wire an edge into it."``,
    and ``ctx_type`` is a ``TypedDict`` with the keys ``node_id`` and ``input``.

    Attributes:
        type: The problem's ``type``: the function's name.
        sentence: The message with a field such as ``{node_id}`` where each ``ctx`` value goes. Filled from the ``ctx`` of a
            problem the kind made, as the reference says ("Problem and error types"), it is the problem's message. It is
            conductor's own in a catalogue with a host's sentences too.
        ctx_type: The keys of ``ctx`` and their types, as a ``TypedDict``. A key that may be left out is not
            required.
        section: The title of the catalogue the kind was declared on, or empty if it has none.
    """

    def __init__(self, write_message: Callable[Params, str], section: str) -> None:
        self.type, self.section = write_message.__name__, section
        self.__doc__ = write_message.__doc__
        self._message = write_message
        signature = inspect.signature(write_message, eval_str=True)
        parameters = list(signature.parameters.values())
        for parameter in parameters:
            _check_parameter(write_message.__name__, parameter)
        if signature.return_annotation is not str:
            raise TypeError(
                f"{write_message.__name__}: 'return' is the message a person reads; annotate it -> str"
            )
        #: The steps in front of each named part of ``loc``, by the parameter's name.
        self._steps_before: dict[str, tuple[str, ...]] = {
            p.name: _annotated(p)[1] for p in parameters if p.kind is p.POSITIONAL_ONLY
        }
        self._has_optional_ctx = any(p.default is None for p in parameters)
        keys = [p for p in parameters if p.kind is not p.VAR_POSITIONAL]
        self._ctx_keys = tuple(p.name for p in keys)
        # Build the sentence by calling the function with a placeholder "{key}" for each ctx value. A key that may be
        # left out isn't passed, since no message depends on one.
        replacement_fields = {
            p.name: ["{" + p.name + "}"]
            if typing.get_origin(p.annotation) is list
            else "{" + p.name + "}"
            for p in keys
            if p.default is not None
        }
        loc_replacement_fields = [replacement_fields.pop(name) for name in self._steps_before]
        self.sentence = typing.cast("Callable[..., str]", write_message)(
            *loc_replacement_fields, **replacement_fields
        )
        self.ctx_type: Any = typing.cast("Any", TypedDict)(
            self.type,
            {  # the fields come from the signature, which a type checker can't follow
                p.name: NotRequired[_without_none(p.annotation)]
                if p.default is None
                else _annotated(p)[0]
                for p in keys
            },
        )

    def __call__(self, *loc: Params.args, **ctx: Params.kwargs) -> Problem:
        """Makes the problem, with its ``loc`` and ``ctx`` taken from the arguments.

        The ``ctx`` keys come in the order the function declares its parameters, however the caller orders its
        keywords. The values aren't validated here. A type checker already checks each call against the function's
        signature.
        """
        named = dict(zip(self._steps_before, loc))
        values = {**named, **ctx}
        given = {
            key: values[key]
            for key in self._ctx_keys
            if key in values and not (self._has_optional_ctx and values[key] is None)
        }
        return Problem.model_construct(
            type=self.type,
            loc=(
                *(step for key, part in named.items() for step in (*self._steps_before[key], part)),
                *loc[len(named) :],
            ),
            msg=self._message(*loc, **ctx),
            ctx=given,
        )


def _check_parameter(function: str, parameter: Parameter) -> None:
    """Checks that one parameter of a kind's function is of a sort ``ProblemCatalogue.problem`` allows.

    There are three sorts: a part of ``loc``, the rest of ``loc`` as ``*loc``, and a ``ctx`` key.
    ``ProblemCatalogue.problem`` explains each one.

    Args:
        function: The function's name, for the message.
        parameter: One of its parameters.

    Raises:
        TypeError: The parameter is none of the three, its type or default is wrong for its sort, or it is a
            ``ctx`` key named ``msg``.
    """
    prefix = f"{function}: parameter '{parameter.name}'"
    if parameter.name == "msg" and parameter.kind is not parameter.VAR_POSITIONAL:
        raise TypeError(
            f"{prefix} is a ctx key named msg, the key an InvalidCallError's errors() keep each message under; "
            "give it another name"
        )
    match parameter.kind:
        case parameter.POSITIONAL_OR_KEYWORD:
            raise TypeError(
                f"{prefix} can be given by name; a part of loc is positional-only, so put a / after it"
            )
        case parameter.VAR_KEYWORD:
            raise TypeError(
                f"{prefix} is **{parameter.name}; a ctx key is a keyword-only parameter of its own, with its type"
            )
        case parameter.VAR_POSITIONAL:
            if parameter.annotation != str | int:
                raise TypeError(
                    f"{prefix} is the parts of loc; annotate it *{parameter.name}: str | int"
                )
        case parameter.POSITIONAL_ONLY:
            if _annotated(parameter)[0] not in (str, int):
                raise TypeError(
                    f"{prefix} is a part of loc, which is a str or an int; annotate it so, or make it keyword-only for a ctx key"
                )
            if parameter.default is not parameter.empty:
                raise TypeError(
                    f"{prefix} is a part of loc and has a default; remove the default, since a part of loc is always given"
                )
        case parameter.KEYWORD_ONLY:
            if parameter.annotation is parameter.empty:
                raise TypeError(f"{prefix} is a ctx key without a type; annotate it")
            if parameter.default is not parameter.empty and parameter.default is not None:
                raise TypeError(
                    f"{prefix} defaults to {parameter.default!r}; a ctx key is always given, or defaults to None and may be left out"
                )


def _annotated(parameter: Parameter) -> tuple[Any, tuple[str, ...]]:
    """Returns the type of a kind's parameter, and the steps its ``Annotated`` puts in front of it in ``loc``.

    ``Annotated[str, "nodes"]`` gives ``str`` and ``("nodes",)``, and ``str`` gives ``str`` and ``()``.
    """
    if typing.get_origin(parameter.annotation) is not Annotated:
        return parameter.annotation, ()
    of_type, *steps = typing.get_args(parameter.annotation)
    return of_type, tuple(steps)


def _closest(given: object, known: Iterable[str]) -> str:
    """Names the ``known`` types that look like ``given``, for the end of a fault that says there is no such type."""
    near = get_close_matches(str(given), known)
    return f"; the closest are {comma_separated(near)}" if near else ""


def _without_none(annotation: Any) -> Any:
    """Turns ``X | None`` into ``X``.

    A ``ctx`` key that may be left out is missing from ``ctx`` when it isn't given. It is never ``None``, so its type
    in ``ctx_type`` leaves ``None`` out.
    """
    return Union[
        tuple(option for option in typing.get_args(annotation) if option is not type(None))
    ]


@final
class ProblemCatalogue:
    """The kinds of problem one package reports, in the order they were declared, and the words for them.

    Each kind has its ``type``, its ``sentence`` and its ``ctx_type``. A host gives its own sentences for the kinds it
    wants with ``with_sentences``, and ``words`` writes a problem in them.

    A catalogue can have a title. Then it is a section of the problems page: the page prints the title as a heading,
    then the section's text, then the kinds. ``ProblemCatalogue.joined`` makes one catalogue from several sections.

    Attributes:
        sections: The text of each section, by title, in the order of the kinds. Empty for a catalogue with no
            title.
    """

    def __init__(self, title: str = "", text: str = "") -> None:
        """Makes an empty catalogue.

        Args:
            title: The heading of its section on the problems page. Leave it empty for a catalogue the page prints
                under a heading of its own.
            text: What the kinds have in common: where a host meets them, and what their ``loc`` is.
        """
        self._title = title
        self._kinds: dict[str, ProblemKind[...]] = {}
        self.sections: dict[str, str] = {title: text} if title else {}
        self._sentences: dict[str, str] = {}
        self._error_words: dict[str, str] = {}

    @classmethod
    def joined(cls, *sections: ProblemCatalogue) -> ProblemCatalogue:
        """Makes one catalogue from several sections.

        The kinds keep their order, and each stays in the section it was declared in. A host's sentences come along.

        Raises:
            TypeError: Two sections declare a kind with the same type, or have different words for one error.
        """
        catalogue = cls()
        for section in sections:
            catalogue.sections |= section.sections
            for kind in section:
                catalogue._add(kind)
            catalogue._sentences |= section._sentences
            for error_type, words in section._error_words.items():
                if catalogue._error_words.setdefault(error_type, words) != words:
                    raise TypeError(
                        f"{error_type}: two of the catalogues have different words for this error; give it to with_sentences "
                        "of the joined catalogue"
                    )
        return catalogue

    def with_sentences(
        self,
        sentences: Mapping[str, str] = MappingProxyType({}),
        /,
        *,
        errors: Mapping[str, str] = MappingProxyType({}),
    ) -> ProblemCatalogue:
        """Returns a new catalogue with the host's own sentences, as in another language.

        A host gives a sentence for each type it wants, and words for each error that may be a problem's ``{reason}``::

            danish = PROBLEMS.with_sentences(
                {"invalid_input": "'{graph_input}' kan ikke bruges: {reason}."},
                errors={"greater_than_equal": "mindst {ge}, tak"},
            )
            danish.words(problem)  # 'age' kan ikke bruges: mindst 18, tak.

        A type left out keeps conductor's sentence, and an error left out conductor's or pydantic's message. A ``{key}``
        is one of the keys of the problem's ``ctx``, or of the error's. Any error may be in a table's column, so the
        words for each may have ``{column}``. Where they don't, ``words`` writes the column before them.

        This catalogue is left as it is, so one server can have one for each language. Sentences given again go on top
        of earlier ones. Each kind's own ``sentence`` stays conductor's.

        Args:
            sentences: A sentence for each kind, by its type.
            errors: Words for each error in a problem's ``ctx.errors``, by the error's ``type``: one of pydantic's,
                one of conductor's or one a check of the host's raises. They are part of a sentence, so they need
                no final full stop. They also stand alone, for a fault in the shape of a graph record, which is a problem
                of the error's own type. The words for ``value_error`` also stand for a fault that a type's own check found
                and that has no words here.

        Raises:
            TypeError: A type names no kind of this catalogue, a ``{key}`` is none its ``ctx`` always has, or a sentence
                isn't text or has another brace. It lists every such fault. A type in ``errors`` that neither pydantic
                nor conductor has is taken for one of the host's own, so a misspelt one is found only if its words have
                a ``{key}``: an error of a type's own check comes without its ``ctx``.
        """
        faults = []
        for problem_type, sentence in sentences.items():
            if problem_type in self._kinds:
                faults += sentence_faults(
                    problem_type, sentence, self._kinds[problem_type].ctx_type.__annotations__
                )
                continue
            faults.append(
                f"'{problem_type}' is the type of no problem in this catalogue{_closest(problem_type, self._kinds)}"
            )
        for error_type, words in errors.items():
            keys = error_keys(error_type)
            found = sentence_faults(error_type, words, (*(keys or ()), "column"))
            if found and keys is None:
                found.append(
                    f"'{error_type}' is the type of no error of pydantic's or conductor's{_closest(error_type, known_error_types())}"
                )
            faults += found
        if faults:
            raise TypeError(f"with_sentences can't take what it was given: {'; '.join(faults)}")
        worded = ProblemCatalogue.joined(self)
        worded._title = self._title
        worded._sentences |= sentences
        worded._error_words |= errors
        return worded

    def words(self, problem: Problem, *, name: str | None = None) -> str:
        """Writes a problem in the catalogue's words: the host's sentences where it gave them, and else conductor's.

        A ``{reason}`` is the words for the first error in ``ctx.errors``. An empty list, and a key that may be left out
        and is, are ``–`` in a host's sentence. The words for an error in a table's column come after the column's name,
        ``'age': mindst 18``, unless they or the sentence name it.

        A fault in the shape of a graph record, such as ``extra_forbidden``, is worded by the words for that error.

        Any problem can be given. It is ``problem.msg`` where no sentence here says the same: for a type of no kind here,
        a message a node wrote itself, and a problem that an earlier version saved with another message or ``ctx``.

        A sentence has the graph's name for an input. A host that shows its own title for it gives that as ``name``::

            danish.words(problem, name="Alder")  # 'Alder' kan ikke bruges: mindst 18, tak.

        Args:
            problem: The problem. It is left as it is.
            name: What stands in place of ``{graph_input}`` or ``{input}``, whichever the sentence has. A sentence with neither
                has no place for it, nor has a ``problem.msg``, and a ``{reason}`` is written without it. ``None`` keeps
                the graph's name.
        """
        kind = self._kinds.get(problem.type)
        # a fault in a record's shape is an error itself, and no kind made it
        messages = (
            record_fault_messages(problem.type, problem.ctx)
            if kind is None
            else {filled(kind.sentence, problem.ctx)}
        )
        # a message a node wrote itself, or an earlier version did, is shown as it is
        if problem.msg not in messages:
            return problem.msg
        if kind is None:
            worded = self._error_in_words(problem.type, problem.ctx, names_column=False)
            return problem.msg if worded is None else worded
        own = self._sentences.get(problem.type)
        sentence = kind.sentence if own is None else own
        ctx = dict(problem.ctx)
        if name is not None:
            ctx |= {key: name for key in _INPUT_NAMES if key in ctx}
        if "reason" in ctx:
            reason = self._first_error_in_words(ctx, names_column="column" in fields(sentence))
            ctx["reason"] = ctx["reason"] if reason is None else reason
        if own is None:
            words = filled(sentence, ctx)
        else:
            words = filled(
                sentence, {**dict.fromkeys(kind.ctx_type.__optional_keys__), **ctx}, NOTHING
            )
        return problem.msg if words is None else words

    def _first_error_in_words(
        self, of_problem: Mapping[str, JsonValue], *, names_column: bool
    ) -> str | None:
        """Returns the host's words for the first error of a problem's ``ctx.errors``, or ``None`` when it has none.

        An error in a table's column has the column's name before the words, ``'age': mindst 18``, unless they name it.
        A problem may have been read from any JSON, so ``errors`` may be anything.

        Args:
            of_problem: The problem's ``ctx``, with its ``errors``.
            names_column: Whether the sentence the words go into names the column itself.
        """
        match of_problem.get("errors"):
            case [{"type": str(error_type), **error}, *_]:
                given = error.get("ctx")
                ctx = {**given} if isinstance(given, Mapping) else {}
                column, loc = of_problem.get("column"), error.get("loc")
            case _:
                return None
        # conductor 3 saved the column of such an error in the problem's ctx alone
        if "column" not in ctx and isinstance(loc, list) and column in loc:
            ctx["column"] = column
        own_check = is_of_a_types_own_check(error_type, ctx)
        for worded in [error_type, "value_error"] if own_check else [error_type]:
            words = self._error_in_words(worded, ctx, names_column=names_column)
            if words is not None:
                return words
        return None

    def _error_in_words(
        self, error_type: str, ctx: Mapping[str, Any], *, names_column: bool
    ) -> str | None:
        """Returns the host's words for an error of this type, filled from its ``ctx``, or ``None`` when it has none or
        ``ctx`` lacks a key they name.

        Args:
            error_type: The error's type.
            ctx: The error's ``ctx``, with its ``column`` if it is in one.
            names_column: Whether the sentence the words go into names the column itself.
        """
        sentence = self._error_words.get(error_type, "")
        words = filled(sentence, {"column": None, **ctx}, NOTHING)
        if not sentence or words is None:
            return None
        column = ctx.get("column")
        if isinstance(column, str) and not names_column and "column" not in fields(sentence):
            return f"'{column}': {words}"
        return words

    def problem[**Params](self, write_message: Callable[Params, str]) -> ProblemKind[Params]:
        """Turns the function under it into a kind of problem, whose type is the function's name.

        Use it as a decorator. It returns a ``ProblemKind``, and calling that makes a ``Problem``.

        The function returns the message, made from its parameters and nothing else. It has one wording: a value goes
        into the message as it is, and none picks another wording, so the kind's ``sentence`` filled from ``ctx`` is
        the message. Each parameter is one of three things:

        - **A keyword-only parameter is a key of** ``ctx``, with its type. If it defaults to ``None``, it may be left
          out, and is then missing from ``ctx``, so the message doesn't use it. No other default is allowed::

              def timeout(*loc: str | int, seconds: float) -> str: ...
              timeout("fetch", 2, seconds=30.0)                    # ctx == {"seconds": 30.0}

        - **A positional-only parameter is a part of** ``loc`` **and also a key of** ``ctx``. It is a ``str`` or an
          ``int``. It can't be given by name, so ``loc`` and ``ctx`` always agree::

              def no_such_page(page: int, /) -> str: ...
              no_such_page(3)                                      # loc == (3,), ctx == {"page": 3}

          ``Annotated[str, "nodes"]`` puts ``"nodes"`` in front of the part, for a ``loc`` that is a path in JSON::

              def unknown_node(node_id: Annotated[str, "nodes"], /, *, node: str) -> str: ...
              unknown_node("m", node="send-mail")                  # loc == ("nodes", "m")

        - ``*loc: str | int`` **is the rest of** ``loc``, the parts the message doesn't use. They are in ``loc``
          only::

              def cycle(*loc: str | int) -> str: ...
              cycle("a")                                           # loc == ("a",), ctx == {}

        Each mistake a host may want to tell apart is a kind of its own, with its own type. Kinds that belong
        together share the start of their type, like ``type_mismatch`` and ``type_mismatch_whole_table_or_list``.

        Raises:
            TypeError: When the function is declared, if a parameter is none of the three or is a ``ctx`` key named
                ``msg``, if the return type isn't ``str``, or if the catalogue already has a kind with the function's
                name.
        """
        kind = ProblemKind(write_message, self._title)
        self._add(kind)
        return kind

    def _add(self, kind: ProblemKind[...]) -> None:
        """Adds one kind to the catalogue.

        Raises:
            TypeError: The catalogue already has a kind with this type.
        """
        if kind.type in self._kinds:
            raise TypeError(
                f"{kind.type}: a kind with this type is declared before it; give the function another name"
            )
        self._kinds[kind.type] = kind

    def __iter__(self) -> Iterator[ProblemKind[...]]:
        """Goes through the kinds in the order they were declared."""
        return iter(self._kinds.values())

    @property
    def types(self) -> frozenset[str]:
        """The ``type`` of every problem in the catalogue."""
        return frozenset(self._kinds)
