"""The checks on asking a person: one on the ``Ask`` a node raises, one on the answer a person gives, and one on
the reason a person gives when they decline to answer.

``AskValidator`` runs when a node raises ``Ask``. It makes sure the choices and the default fit the node's outputs.
Say ``assign(ticket: str) -> str`` raises ``Ask("Who?", choices=[1, 2])``. The answer has to be a ``str``, so no
one could ever pick ``1`` or ``2``. The ``Ask`` is refused with ``invalid_ask``.

``AnswerValidator`` runs when a person answers. It turns the answer into the node's outputs. Say
``approve(line: str) -> bool`` is waiting. The answer ``True`` gives the outputs ``{"result": True}``. The answer
``"yes"`` is refused with ``invalid_answer``, since a yes or no is ``True`` or ``False``, not a word that means one.

``AnswerAsJsonValidator`` turns an answer into the JSON data it is read from. A host that keeps an answer to give a
run later keeps that data.

``ReasonValidator`` checks the reason a host gives with a decline or a cancel: text, or ``None`` for none. So
``run.with_decline(waiting, reason=123)`` is refused with ``invalid_argument``.

The answer and the ``Ask``'s choices and default are each checked by one pydantic schema, built from conductor's
own readers, so every fault is found in one pass. An answer is read strictly, the way its JSON text would be read.
That way an answer given from Python and the same answer sent over HTTP are read the same. It is read by the same
rules as a value the node returns, since the answer stands in for that value.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Collection, Mapping
from typing import Any, cast

from pydantic import MISSING, ConfigDict, JsonValue, TypeAdapter, ValidationError
from pydantic_core import (
    CoreSchema,
    ErrorDetails,
    InitErrorDetails,
    PydanticCustomError,
    SchemaValidator,
    core_schema,
)
from pydantic_core.core_schema import TypedDictField

from conductor._internal.base import (
    REQUIRED,
    SKIPPED,
    WRITE_BY_NAME,
    Validator,
    is_json_data,
)
from conductor._internal.port import Port, answer_by_output, outputs_schema, without_skipped
from conductor._internal.problem import (
    ConstantMessage,
    InvalidCallError,
    call_problems,
    conductor_error,
    raised_again,
    run_problems,
)
from conductor._internal.table import untyped_as_json
from conductor._internal.types import (
    UNTYPED,
    Choice,
    NotBlank,
    Type,
    TypeRefusal,
    choices_schema,
    one_of,
    output_as_json,
    pick_texts,
    read_as_argument,
    read_as_output,
)

from .question import as_asked
from .type import Ask

#: Checks an ``Ask``'s prompt, the text a person reads: a ``str``, strictly, and not blank.
_PROMPT = TypeAdapter(NotBlank, config=ConfigDict(strict=True))


class AskValidator(
    Validator[
        Ask,
        tuple[dict[str, tuple[Choice, ...]], dict[str, JsonValue], dict[str, tuple[Choice, ...]]],
    ]
):
    """A validator for the ``Ask`` a node raises.

    The prompt is text a person reads, so it is a ``str`` and isn't blank. The answer to an ``Ask`` fills the node's
    outputs, so the ``Ask``'s choices and default must fit them. Its choices are read by each output's type, as a
    person's answer is. Its default is read as an answer would be, by the schema ``AnswerValidator`` reads by, so it
    must be an answer a person could give, one of the ``Ask``'s choices included. So must each of its suggestions, which
    are written as the choices are. The validator also turns them into the form the waiting call keeps.

    One validator is built for each node. If the node doesn't say ``asks=True``, it refuses every ``Ask``.

    Raises (when called):
        InvalidCallError: ``ask_not_declared`` if the node doesn't say it asks. One ``invalid_ask`` with every fault
            of the prompt, the choices, the suggestions and the default in ``ctx.errors``, each ``loc`` starting with
            ``prompt``, ``choices``, ``suggestions`` or ``default``, then the output's name, then the index of a
            choice or a suggestion. Its ``reason`` says which part
            is wrong first, without quoting the value.
    """

    def __init__(self, outputs: Mapping[str, Port], *, asks: bool) -> None:
        """Builds the validator for one node.

        Args:
            outputs: The node's outputs, by name.
            asks: Whether the node says it may ask, with ``asks=True``.
        """
        self._outputs = outputs
        self._asks = asks

    @functools.cached_property
    def _choices(self) -> SchemaValidator:
        """The check of an ``Ask``'s choices (``_listed``). Built when the node first asks."""
        return self._listed({}, at_least=1)

    def _listed(
        self, offered: Mapping[str, tuple[Choice, ...]], *, at_least: int
    ) -> SchemaValidator:
        """Returns the check of an ``Ask``'s choices, or of its suggestions, by output name.

        They have the answer's shape (``answer_by_output``): a node of one output is given its list alone, a node
        of several a mapping by output name, or a dataclass or a model of the outputs. On a ``Series`` output they are
        for its items, so each id is read as one item. A bare id has the words the output, or the ``Ask``'s own choice,
        gives that value.

        Args:
            offered: The choices the ``Ask`` offers, by output name, which a suggestion is one of. Empty for the check
                of the choices themselves.
            at_least: How many there are at least for each output: 1 for choices, 0 for suggestions.
        """
        return SchemaValidator(
            core_schema.no_info_before_validator_function(
                functools.partial(answer_by_output, self._outputs),
                core_schema.typed_dict_schema(
                    {
                        name: core_schema.typed_dict_field(
                            choices_schema(
                                _pick_reader(port, offered.get(name)),
                                port.type.to_json,
                                known=(*port.named_values, *offered.get(name, ())),
                                at_least=at_least,
                            ),
                            required=False,
                        )
                        for name, port in self._outputs.items()
                    },
                    extra_behavior="forbid",
                ),
            )
        )

    def __call__(
        self, ask: Ask
    ) -> tuple[dict[str, tuple[Choice, ...]], dict[str, JsonValue], dict[str, tuple[Choice, ...]]]:
        """Checks ``ask`` and returns what it sets on each question.

        Args:
            ask: The ``Ask`` the node raised.

        Returns:
            Three mappings by output name. The first holds the choices the ``Ask`` offers, each id read by the
            output's type and kept in its JSON form. The second holds the default it proposes, in its JSON form, and
            the third its suggestions, kept as the choices are. An output the ``Ask`` sets nothing for is left out.

        Raises:
            InvalidCallError: See the class.
        """
        if not self._asks:
            raise InvalidCallError([run_problems.ask_not_declared()])
        outputs = self._outputs
        choices: dict[str, tuple[Choice, ...]] = {}
        suggestions: dict[str, tuple[Choice, ...]] = {}
        defaults: dict[str, JsonValue] = {}
        faults: list[dict[str, Any]] = []
        try:
            _PROMPT.validate_python(ask.prompt)
        except ValidationError as error:
            faults += _ask_faults("prompt", error, outputs)
        if ask.choices is not None:
            try:
                choices = self._choices.validate_python(ask.choices)
            except ValidationError as error:
                faults += _ask_faults("choices", error, outputs, items=True)
        if ask.suggestions is not None:
            try:
                suggestions = self._listed(choices, at_least=0).validate_python(ask.suggestions)
            except ValidationError as error:
                faults += _ask_faults("suggestions", error, outputs, items=True)
        if ask.default is not REQUIRED:
            # A default is a ready-made answer, so it is read as an answer, against this Ask's own choices. It
            # proposes answers to some questions, so every question may be left out, and none has a default.
            schemas = {
                name: core_schema.typed_dict_field(
                    _question(port, choices.get(name)), required=False
                )
                for name, port in outputs.items()
            }
            proposed = SchemaValidator(outputs_schema(outputs, schemas, "answer"))
            try:
                read: dict[str, Any] = proposed.validate_python(ask.default)
            except ValidationError as error:
                faults += _ask_faults("default", error, outputs)
            else:
                defaults = {
                    name: outputs[name].whole.to_json(value)
                    for name, value in read.items()
                    if value is not SKIPPED
                }
        if faults:
            # each fault's loc is the argument, then the output it is for, if it is about one
            argument, *inside = faults[0]["loc"]
            for_output = f" for '{inside[0]}'" if inside and inside[0] in outputs else ""
            wrong = "are wrong" if argument in ("choices", "suggestions") else "is wrong"
            raise InvalidCallError(
                [
                    run_problems.invalid_ask(
                        reason=f"the {argument}{for_output} {wrong} ({faults[0]['msg']})",
                        errors=faults,
                    )
                ]
            )
        return choices, defaults, suggestions


def _pick_reader(port: Port, offered: tuple[Choice, ...] | None) -> Callable[[Any], Any]:
    """Returns how one value a person may pick for ``port`` is read: as an answer, and one of ``offered`` if given."""
    read = functools.partial(read_as_output, port.type)
    if offered is None:
        return read
    check = one_of(offered)

    def read_offered(value: Any) -> Any:
        pick = read(value)
        check(pick_texts(port.type.to_json(pick), several=False))
        return pick

    return read_offered


def _ask_faults(
    argument: str, error: ValidationError, outputs: Mapping[str, Port], *, items: bool = False
) -> list[dict[str, Any]]:
    """Returns the faults in one argument of an ``Ask``, as ``ctx.errors`` holds them, each ``loc`` written from the
    argument down: ``["choices", "result", 1]``.

    A key of a mapping that isn't one of the node's outputs may be built from data, so it is never quoted: its fault
    is at ``"[key]"``, ``["choices", "[key]"]``, as a key that isn't text is named wherever conductor reads a mapping.

    Args:
        argument: ``"prompt"``, ``"choices"``, ``"suggestions"`` or ``"default"``.
        error: What the argument's schema raised.
        outputs: The node's outputs, by name.
        items: Whether the argument is the choices or the suggestions, a list per output.
    """
    faults: list[dict[str, Any]] = []
    for place, at_place in _by_place(error, outputs, items=items).items():
        refusal = _refusal_at(place, at_place, outputs, items=items)
        named = place if not place or str(place[0]) in outputs else ("[key]",)
        faults += [
            {**fault, "loc": [argument, *named, *fault["loc"]]} for fault in refusal["errors"]
        ]
    return faults


class AnswerValidator(Validator[Any, dict[str, Any]]):
    """A validator for a person's answer to a node that raised ``Ask``.

    It checks the answer and turns it into the node's outputs. A node with one output is answered with a plain
    value. A node with several is answered with a mapping by output name, one entry per question, or with a
    dataclass or a model of them. An entry may be left out when its question has a default, or when it is a branch,
    which is then skipped. The reference has the rules, under "Asking a person"
    (``python -m conductor.about asking-a-person``).

    One validator is built for each answer, from the questions the call asked.

    Raises (when called):
        InvalidCallError: Every fault at once. For a node of several questions, one
            ``invalid_answer_to_question`` per question whose answer is wrong, one ``missing_answer`` per question left
            out that has to be answered, and one ``unknown_question`` per name that isn't a question. For a node of one
            question, and for an answer that is wrong as a whole (no mapping where there are several questions, or
            more than one branch answered), ``invalid_answer``. A wrong answer has ``ctx.errors``, with pydantic's
            types and no part of the answer.
    """

    def __init__(
        self,
        outputs: Mapping[str, Port],
        choices: Mapping[str, tuple[Choice, ...]],
        defaults: Mapping[str, JsonValue],
        *,
        waiting_id: str,
    ) -> None:
        """Builds the validator for an answer to one waiting call.

        Args:
            outputs: The node's outputs, by name. The answer fills them.
            choices: The choices the call's ``Ask`` offered, by output name.
            defaults: The defaults the call's ``Ask`` proposed, by output name.
            waiting_id: The id the answer is given for. The problems are at it.
        """
        self._outputs = outputs
        schemas = _answer_schemas(outputs, choices, defaults)
        self._required = [name for name, schema in schemas.items() if schema["required"]]
        self._schema = SchemaValidator(outputs_schema(outputs, schemas, "answer"))
        self._waiting_id = waiting_id

    def __call__(self, answer: Any) -> dict[str, Any]:
        """Checks ``answer`` and returns the outputs it fills.

        Args:
            answer: A plain value for a node with one question, or a mapping by question name for several.

        Returns:
            The node's outputs, by name, in the form the run keeps.

        Raises:
            InvalidCallError: See the class.
        """
        try:
            read: dict[str, Any] = self._schema.validate_python(answer)
        except ValidationError as error:
            given = answer_by_output(self._outputs, answer)
            raise _refused_answer(
                error,
                self._outputs,
                self._waiting_id,
                # an answer that is no mapping names no question, and is refused as a whole
                left_out={name for name in self._required if name not in given}
                if isinstance(given, Mapping)
                else (),
            ) from None
        return read


def _refused_answer(
    error: ValidationError,
    outputs: Mapping[str, Port],
    waiting_id: str,
    *,
    left_out: Collection[str] = (),
) -> InvalidCallError:
    """Turns what an answer's schema refused into one problem per place, as ``AnswerValidator`` raises it.

    Which questions are left out is known from the names in the answer. An error doesn't say it: a type's own check
    may raise ``missing`` of a value that was given. A place that starts with no output's name is a name in the
    answer that is no question, since every fault in a value is under its question.

    Args:
        error: What the schema raised, each ``loc`` starting with an output's name.
        outputs: The node's outputs, by name.
        waiting_id: The id of the waiting call being answered.
        left_out: The questions that have to be answered and aren't in the answer.
    """
    problems = []
    for place, faults in _by_place(error, outputs).items():
        # a node of one question is answered with its value, so a fault in it is one of the whole answer
        in_a_question = place and (place[0] not in outputs or len(outputs) > 1)
        loc = ("answers", waiting_id, *(place[:1] if in_a_question else ()))
        if place and place[0] not in outputs:
            problems.append(
                call_problems.unknown_question(*loc, waiting_id=waiting_id, question=str(place[0]))
            )
            continue
        if place and place[0] in left_out:
            problems.append(
                call_problems.missing_answer(*loc, waiting_id=waiting_id, question=str(place[0]))
            )
            continue
        refusal = _refusal_at(place, faults, outputs)
        if not place or len(outputs) == 1:
            problems.append(call_problems.invalid_answer(*loc, waiting_id=waiting_id, **refusal))
        else:
            problems.append(
                call_problems.invalid_answer_to_question(
                    *loc, waiting_id=waiting_id, question=str(place[0]), **refusal
                )
            )
    return InvalidCallError(problems)


def _answer_schemas(
    outputs: Mapping[str, Port],
    choices: Mapping[str, tuple[Choice, ...]],
    defaults: Mapping[str, JsonValue],
) -> dict[str, TypedDictField]:
    """Returns how a person's answer to each question of one call is read, by output name.

    Each question is read by ``_question``. A question is required as the host is shown it (``as_asked``). One left
    out of the answer gets its default, and one with no default that isn't required, a branch, is ``SKIPPED``.

    Args:
        outputs: The node's outputs, by name.
        choices: The choices the ``Ask`` offered, by output name.
        defaults: The defaults the ``Ask`` proposed, by output name.
    """
    # a suggestion changes nothing an answer is read by
    questions = as_asked(outputs, choices, defaults, {})
    schemas: dict[str, TypedDictField] = {}
    for name, port in outputs.items():
        # a question saved before a deploy is answered only with the choices the output's type takes now
        schema = _question(port, port.taken(choices.get(name)))
        default, required = questions[name].default, questions[name].required
        # a required question's default is only what a host starts the answer with, as on a node of one output
        if not required and default is not MISSING:
            schema = core_schema.with_default_schema(
                schema,
                default_factory=functools.partial(read_as_output, port.whole, default),
            )
        schemas[name] = core_schema.typed_dict_field(schema, required=required)
    return schemas


def _question(port: Port, choices: tuple[Choice, ...] | None) -> CoreSchema:
    """Builds the schema of one question: a person's answer read as the value of its output.

    The answer is read strictly, the way its JSON text would be (``read_as_output``). So ``True`` is a ``bool``, but
    ``"yes"`` is refused. A ``date`` may be given as a ``date`` or as its ISO text, like ``"2026-11-15"``. The
    output's type checks any choices written on it. Then ``_check_picks`` checks what the type can't.

    Say the question is about a ``str`` output, and the ``Ask`` offered ``Choice("ida", "Ida B.")`` and
    ``Choice("bo", "Bo K.")``. The answer ``"bo"`` is read as ``"bo"``. The answer ``"al"`` is refused, since it
    isn't one of the choices.

    Args:
        port: The output the question is about.
        choices: The choices the ``Ask`` offered, each id in its JSON form, or ``None`` if it offered none.

    Returns:
        A schema whose value is the answer in the form the run keeps. A ``Series`` answer is kept the way the run
        keeps a ``Series`` that a node returned.
    """
    whole = port.whole

    def read(value: Any) -> Any:
        answer = read_as_output(whole, value)
        _check_picks(port, answer, choices)
        return answer

    return core_schema.no_info_plain_validator_function(read)


def _check_picks(port: Port, answer: Any, choices: tuple[Choice, ...] | None) -> None:
    """Checks the picks in an answer that the output's type can't check by itself.

    There are two such checks. If the ``Ask`` offered choices, each pick must be one of them. And an answer to a
    ``Series`` whose items have choices must not pick the same choice twice. Only a person's answer is held to
    that: a node may return a ``Series`` that has a value twice.

    Picks are compared by their JSON text, the same rule a ``Param``'s choices hold an input or a return to. So
    ``1`` picks a ``float`` choice ``1.0``. ``None`` counts as no pick.

    Args:
        port: The output the answer is for.
        answer: The answer after the output's type has read it.
        choices: The choices the ``Ask`` offered, or ``None``.

    Raises:
        PydanticCustomError: ``not_a_choice`` if a pick isn't one of the ``Ask``'s choices, else ``picked_twice``
            if a choice is picked twice. The message doesn't quote the answer.
    """
    if choices is None and not (port.is_series and port.type.choices is not None):
        return
    picks = pick_texts(
        port.whole.serializer.to_python(answer, mode="json", **WRITE_BY_NAME),
        several=port.is_series,
    )
    if choices is not None:
        one_of(choices)(picks)
    if len(set(picks)) != len(picks):
        raise conductor_error("picked_twice", ConstantMessage.PICKED_TWICE)


def _by_place(
    error: ValidationError, outputs: Mapping[str, Port], *, items: bool = False
) -> dict[tuple[str | int, ...], list[ErrorDetails]]:
    """Groups what a schema of this module refused by the place each fault is at.

    A place is an output's name, and for an ``Ask``'s choices a choice's index after it. A fault inside a value is at
    the value's place. Any other fault is at its own: one of the whole (``()``), one at a name that isn't an output,
    and one of a list of choices as a whole.

    Args:
        error: What the schema raised, each ``loc`` starting with an output's name.
        outputs: The node's outputs, by name.
        items: Whether the schema read an ``Ask``'s choices, a list per output.

    Returns:
        The faults at each place, the places in the order of their first fault.
    """
    by_place: dict[tuple[str | int, ...], list[ErrorDetails]] = {}
    for fault in error.errors():
        place = fault["loc"]
        if place and str(place[0]) in outputs:
            if not items:
                place = place[:1]
            elif len(place) > 1 and isinstance(place[1], int):
                place = place[:2]
        by_place.setdefault(place, []).append(fault)
    return by_place


def _refusal_at(
    place: tuple[str | int, ...],
    faults: list[ErrorDetails],
    outputs: Mapping[str, Port],
    *,
    items: bool = False,
) -> TypeRefusal:
    """Says why the value at a place ``_by_place`` gave was refused, without the value.

    The faults of a value are explained by its output's type (``Type.refusal_of``), which keeps only the steps inside
    the value its type declares. Those at any other place are explained as they are.
    """
    port = outputs.get(str(place[0])) if place else None
    if port is None or (items and len(place) == 1):
        value_type = UNTYPED
    else:
        value_type = port.type if items else port.whole
    return value_type.refusal_of(faults, len(place))


class AnswerAsJsonValidator(Validator[Any, Any]):
    """A validator that turns a person's answer into the JSON data it is read from.

    An answer is read from its JSON form. A host that keeps an answer to give a run later keeps what this returns
    (``graph.answers_as_json``): a ``date`` becomes ``"2026-11-15"``, a dataclass or a pydantic model a mapping of its
    fields, and a table its columns, each with the type of its cells. Its JSON as rows wouldn't say that a cell is a
    date, so a table is checked by its question's type here. A frame in an answer whose question isn't known is written
    as its columns too (``untyped_as_json``). ``SKIPPED`` on an output is read by the rule a run reads it by (``without_skipped``): a branch
    not chosen is left out, and on an output that isn't a branch it is refused. So a kept answer reads as the answer
    itself. ``inf`` stays a float, so the answer is refused where the run reads it
    (``finite_number``), as the answer itself is.

    Raises (when called):
        InvalidCallError: ``SKIPPED`` is on an output that isn't a branch, refused as ``run.with_answers`` refuses
            it, by the rule of ``AnswerValidator``. One ``invalid_answer`` for the whole answer when it can't be
            written as JSON, such as a ``str`` with a lone surrogate, or has a set in it (``set_has_no_order``). Its
            question isn't read here, so it names none. A table its question's type refuses is refused at the question,
            as ``run.with_answers`` refuses it.
    """

    def __init__(self, outputs: Mapping[str, Port] | None, *, waiting_id: str) -> None:
        """Builds the validator for an answer to one waiting call.

        Args:
            outputs: The outputs of the node the waiting id names, by name, or ``None`` when the graph has no such
                node. Then the run refuses the answer as ``not_waiting``, and it is only written as JSON here.
            waiting_id: The id the answer was given for. The problem is at it.
        """
        self._outputs = outputs
        self._waiting_id = waiting_id

    def __call__(self, answer: Any) -> Any:
        """Returns ``answer`` as the JSON data it is read from.

        Raises:
            InvalidCallError: See the class.
        """
        if self._outputs is not None:
            answer = self._by_the_outputs(self._outputs, answer)
        try:
            return untyped_as_json(answer)
        except ValidationError as error:
            raise InvalidCallError(
                [
                    call_problems.invalid_answer(
                        "answers",
                        self._waiting_id,
                        waiting_id=self._waiting_id,
                        **UNTYPED.refusal(error, exactly=True),
                    )
                ]
            ) from None

    def _by_the_outputs(self, outputs: Mapping[str, Port], answer: Any) -> Any:
        """Returns the answer with each branch that is ``SKIPPED`` left out, by the rule the run reads it by, and with
        a table in its own JSON, which names the type of each column (``_tables_as_json``).

        Raises:
            InvalidCallError: One problem for each output that is ``SKIPPED`` but isn't a branch, or for a
                table the output's type refuses.
        """
        given = answer_by_output(outputs, answer)
        if not isinstance(given, Mapping):
            return answer
        kept, refused = without_skipped(outputs, given)
        if refused:
            raise _refused_answer(
                ValidationError.from_exception_data("answer", refused),
                outputs,
                self._waiting_id,
            )
        written = {**kept, **self._tables_as_json(outputs, kept)}
        # a node of one output is answered with its value, and a node of none with None
        return next(iter(written.values()), answer) if len(outputs) < 2 else written

    def _tables_as_json(
        self, outputs: Mapping[str, Port], given: Mapping[Any, Any]
    ) -> dict[str, Any]:
        """Returns each output of an answer with a table that isn't JSON data as JSON data, by name.

        A date in a table is text in JSON, and the run couldn't tell it from a text. So each output is read here as the
        run will read it, to be refused as the run would refuse it, and a table is written with the type of each column
        (``output_as_json``).

        Raises:
            InvalidCallError: Every fault of the answer, at its question.
        """
        named = {name: value for name, value in given.items() if name in outputs}
        if all(
            is_json_data(value) or not outputs[name].whole.holds_a_table
            for name, value in named.items()
        ):
            return {}
        written: dict[str, Any] = {}
        faults: list[InitErrorDetails] = []
        for name, value in named.items():
            try:
                written[name] = output_as_json(outputs[name].whole, value)
            except PydanticCustomError as refused:
                faults.append({"type": refused, "loc": (name,), "input": value})
            except ValidationError as error:
                faults += (raised_again(fault, (name, *fault["loc"])) for fault in error.errors())
        if faults:
            raise _refused_answer(
                ValidationError.from_exception_data("answer", faults),
                outputs,
                self._waiting_id,
            )
        return written


#: The type of a host's reason, for a decline or a cancel: a ``str``, or ``None``.
_REASON = Type(str | None)


class ReasonValidator(Validator[Any, str | None]):
    """A validator for the reason a host gives with a decline or a cancel: text JSON can write, or ``None``.

    A reason goes in the ``ctx`` of the problem that ends the run (``answer_declined`` or ``run_cancelled``), which
    is written as JSON, so it is checked as its JSON text would be, as an answer is. ``"Over budget"`` is taken,
    ``bytes`` are taken as their URL-safe base64 text, and a ``str`` enum member as its text. ``123`` is refused, and
    so is a ``str`` JSON can't write, such as one with a lone surrogate.

    Raises (when called):
        InvalidCallError: One ``invalid_argument`` at ``("reason",)``, naming the function the reason was given to,
            with pydantic's errors, which don't quote the reason.
    """

    def __init__(self, *, function: str, waiting_id: str | None = None) -> None:
        """Builds the validator for the reasons one function is given.

        Args:
            function: The function, such as ``run.with_decline``, for the refusal's message.
            waiting_id: The id a decline was given for, or ``None`` for a reason given for no waiting call.
        """
        self._function = function
        self._waiting_id = waiting_id

    def __call__(self, reason: Any) -> str | None:
        """Checks ``reason`` and returns it.

        Raises:
            InvalidCallError: See the class.
        """
        try:
            return cast(str | None, read_as_argument(_REASON, reason))
        except ValidationError as error:
            errors = _REASON.refusal(error)["errors"]
        raise InvalidCallError(
            [
                call_problems.invalid_argument(
                    "reason",
                    function=self._function,
                    reason=errors[0]["msg"],
                    errors=errors,
                    waiting_id=self._waiting_id,
                )
            ]
        )
