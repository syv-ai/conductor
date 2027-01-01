"""The faults a node's or a type's declaration can have, in ``DECLARATION_PROBLEMS``.

These are the mistakes a node's developer can make in code: a parameter with no type, an async generator, a
limit that doesn't fit its type. They are found as soon as the module that declares the node or the type is
imported. ``@node``, ``subgraph``, ``@host_type``, ``Param`` and ``NodeRegistry`` raise them as a
``NodeDeclarationError``, so only the developer meets them::

    @node("fetch", title="Fetch", description="Fetches a page.")
    def fetch(url) -> str: ...
    # NodeDeclarationError: fetch (version 1).url: the input has no type hint. ...
    # error.problems[0] is input_without_type() at the loc ("fetch", "url")

A kind is declared the same way as the other kinds of problem (see ``ProblemCatalogue.problem``), with no part of
``loc`` among its parameters: the code that finds the fault knows where it is, and puts it in the ``loc`` as it
raises (``NodeDeclarationError(problem, *place)``). The ``loc`` is the node, then the parameter or output the fault
is in, if it is in one. A fault that is about no one node, such as a ``@host_type``, has no ``loc``.

Each kind's docstring is its entry on the problems page (``python -m conductor.about problems``). Its example runs
after the setup at the top of that page. The example's last line, ``declaration_refused(lambda: ...)``, returns the
problem the declaration raises, and a test checks that it is of this kind.
"""

from __future__ import annotations

from typing import Any

from conductor._internal.utils import comma_separated

from .type import ProblemCatalogue

#: Every kind of problem a declaration can have.
DECLARATION_PROBLEMS = ProblemCatalogue(
    "Declaring a node",
    "These are raised as `NodeDeclarationError` when the module that declares the node or the type is imported. "
    "`error.problems` has the one problem. Its `type` says which mistake it is, and its message is written for the node's "
    "developer. `loc` is `(node_id,)` for a fault in the node, or `(node_id, name)` for one in a parameter or an "
    "output, and the error's text puts it in front of the message, with the node's version: "
    "`adds (version 1).value: ...`. It is `()` for a fault "
    "that is about no one node: an id that isn't a valid name, an argument of the wrong type, two registries that "
    "disagree, or a type's own declaration. One more problem is raised here: a function whose own body raises `Ask` "
    'without `asks=True` is `ask_not_declared`, which a run can stop on too, so it is under "Why a run stopped".',
)


@DECLARATION_PROBLEMS.problem
def arriving_on_compute_added_inputs(*, parameter: str) -> str:
    """A ``compute_added_inputs`` hook asks for the type arriving on an input.

    A hook parameter annotated ``type`` gets the type on the edge into that input. But the inputs a node adds are worked
    out before any edge is read, so nothing has arrived yet.

    To fix it, read the arriving type in ``compute_outputs`` instead.

    Args:
        parameter: The hook's parameter.

    Example:
        def added(value: type) -> dict[str, type]:
            return {"extra": value}


        def adds(value: str, **extra: str) -> str:
            return value


        declaration_refused(lambda: node("adds", title="Adds", description="Passes the text on as it is.", compute_added_inputs=added)(adds))
    """
    return (
        f"the compute_added_inputs parameter '{parameter}' asks for the type arriving on an input, but added inputs are worked out "
        "before any edge is read. Read the arriving type in compute_outputs instead."
    )


@DECLARATION_PROBLEMS.problem
def async_generator() -> str:
    """A node's function is an async generator: an ``async def`` with a ``yield`` in it.

    A call of a node gives its outputs once, when the function returns.

    To fix it, collect the items in a list and return it. To show items as they come, hand each to ``emit``.

    Example:
        async def words_one_by_one(text: str) -> AsyncGenerator[str]:
            for word in text.split():
                yield word


        declaration_refused(lambda: node("words_one_by_one", title="Words", description="Splits a text into its words.")(words_one_by_one))
    """
    return "a node returns its outputs, and an async generator yields them. Collect the items in a list and return it."


@DECLARATION_PROBLEMS.problem
def param_limit_not_supported(*, unknown_limits: list[str], type: str) -> str:
    """A ``Param``, or a check of pydantic's such as ``MaxLen(3)`` or ``Field(max_digits=2)``, sets a limit that pydantic
    has no rule for on the input's type.

    Pydantic would build the type, then fail on every value it is given, or take ``True`` as a number. An
    annotated-types limit is read as the ``Param`` limit of the same name (``Ge(0)`` and ``Field(ge=0)`` as ``ge=0``, ``Len(1, 3)`` as
    ``min_length=1, max_length=3``, ``StringConstraints(min_length=1, pattern="x")`` and ``constr(...)`` as
    ``min_length=1, pattern="x"``), so the rule is the same for both. Pydantic's other checks are held to it too:
    ``to_lower`` of a ``StringConstraints``, and ``max_digits``, ``decimal_places`` and ``allow_inf_nan=False`` of a
    ``Field``, or written alone as ``AllowInfNan(False)``. One pydantic itself refuses to build, such as ``FailFast()`` on
    an ``int`` or a discriminator the models don't have, is ``type_not_supported`` with pydantic's reason.

    A type takes a limit where pydantic has a rule for it: ``ge`` on a number, a date or a duration, ``min_length``
    on a text, a list or a table, ``pattern`` on a text. A host's own type takes it when its schema converts a value
    with a function of its own, since only the host knows whether its values compare. Any other type takes none: a
    ``bool``, a union of two types, ``Any``, a ``Literal``, an enum or a model. A validator beside the limit doesn't
    change that, and a ``PlainValidator`` replaces the check the limit is in, so a limit beside it is refused. The
    same goes for a ``Param`` on a field of a model that a node takes. A host's type takes a limit only when its own
    schema is a function, which pydantic's comparison then wraps: one whose schema is a ``json_or_python_schema``,
    a ``lax_or_strict_schema`` or a ``chain_schema`` is refused, and one that converts text to text takes a number
    limit that only the host can know is meaningful.

    To fix it, use only limits pydantic knows for the type.

    Args:
        unknown_limits: The limits pydantic has no rule for.
        type: The type, as its developer wrote it.

    Example:
        def short(text: Annotated[str, Param(ge=0)]) -> str:
            return text


        declaration_refused(lambda: node("short", title="Short", description="Passes the text on as it is.")(short))
    """
    return f"pydantic has no rule for {comma_separated(unknown_limits)} on {type}. Remove it from the hint, or check the value in the node instead."


@DECLARATION_PROBLEMS.problem
def param_limit_value_invalid(
    *, limits: str, type: str, reason: str, errors: list[dict[str, Any]]
) -> str:
    """A ``Param`` sets a limit to a value that doesn't fit the type, such as ``ge=1.5`` on an ``int``.

    To fix it, give each limit a value of the input's type, such as a number for ``ge`` on an ``int``.

    Args:
        limits: The limits, as written.
        type: The type's id.
        reason: pydantic's reason why it can't build the type with those limits.
        errors: The one fault, with its ``type``, ``limit_value_invalid``, its ``loc`` and ``msg``.

    Example:
        def narrow(number: Annotated[int, Param(ge=1.5)]) -> int:
            return number


        declaration_refused(lambda: node("narrow", title="Narrow", description="Passes the number on as it is.")(narrow))
    """
    return f"the limits {limits} don't fit {type}: {reason.rstrip('.')}. Give each limit a value that fits the type."


@DECLARATION_PROBLEMS.problem
def choices_invalid(*, type: str, reason: str, errors: list[dict[str, Any]]) -> str:
    """A ``Param``'s choices can't be used: a choice isn't a value of the input's type, can't be written as JSON or is
    given twice, or there are none.

    An editor gets the choices as JSON to show them, and a saved graph stores them as JSON, so each choice is read from
    its JSON form, as an answer is, and a number in one must be finite. Choices that a check on the same hint changes
    are ``choices_invalid_changed_by_a_check``.

    ``ctx.errors`` has the fault of each choice that doesn't read, at the choice's index: the type's own error, such as
    ``int_type`` or ``finite_number``, or ``no_json_form``. Only when every choice reads are repeats looked for, so
    ``choice_twice`` comes alone, as does pydantic's ``too_short`` for no choices, each with ``loc`` ``[]``.

    To fix it, give at least one choice, and each once, as a value of the type that can be written as JSON.

    Args:
        type: The type the ``Param`` is on, as pydantic hands it over: the hint under its metadata, like ``int`` for
            ``Annotated[int, Param(choices=[1, 2])]``, wherever that hint sits.
        reason: The first fault.
        errors: Every fault, each with its ``type``, ``loc``, ``msg`` and maybe ``ctx``.

    Example:
        def pick_size(size: Annotated[int, Param(choices=["small", "large"])]) -> int:
            return size


        declaration_refused(lambda: node("pick-size", title="Pick size", description="Hands back the chosen size.")(pick_size))
    """
    return (
        f"the choices in {type} can't be used: {reason.rstrip('.')}. "
        f"Give at least one choice, and each once, as a value of {type} that can be written as JSON."
    )


@DECLARATION_PROBLEMS.problem
def choices_invalid_changed_by_a_check(
    *, type: str, reason: str, errors: list[dict[str, Any]]
) -> str:
    """A check on the same hint as a ``Param``'s choices changes them, so no value could ever be one of them.

    Each choice is read by every check on its hint, wherever the ``Param`` sits: on the port, a list's item, a dict's
    value or a field of a host's own model. A check that changes a value, like an ``AfterValidator`` that adds
    ``"!"``, moves a choice off itself. Every value would then fail on its call.

    ``ctx.errors`` has ``not_a_choice`` at the index of each choice a check changes.

    To fix it, give choices that every check on the hint keeps as they are, or make the change in the node.

    Args:
        type: The type the ``Param`` is on, as pydantic hands it over: the hint under its metadata, like ``str`` for
            ``Annotated[str, AfterValidator(f), Param(choices=["a"])]``, wherever that hint sits.
        reason: The first fault.
        errors: Every fault, each with its ``type``, ``loc``, ``msg`` and maybe ``ctx``.

    Example:
        from pydantic import AfterValidator


        def exclaimed(text: str) -> str:
            return text + "!"


        def pick_moods(moods: list[Annotated[str, AfterValidator(exclaimed), Param(choices=["calm", "glad"])]]) -> int:
            return len(moods)


        declaration_refused(lambda: node("pick-moods", title="Pick moods", description="Counts the moods picked.")(pick_moods))
    """
    return (
        f"the choices in {type} can't be used: {reason.rstrip('.')}. "
        "Give choices that every check on the value keeps as they are, or change the value in the node instead."
    )


@DECLARATION_PROBLEMS.problem
def suggestions_invalid(*, type: str, reason: str, errors: list[dict[str, Any]]) -> str:
    """A ``Param``'s suggestions can't be used: one isn't a value of the type, can't be written as JSON or is given
    twice.

    A suggestion is a value a person may pick, so it has to be one the type takes, by its limits and choices too. They
    are read as a ``Param``'s choices are (``choices_invalid``), and ``ctx.errors`` has the same faults at the same
    places.

    To fix it, give each suggestion once, as a value of the type that can be written as JSON.

    Args:
        type: The type the ``Param`` is on, as for ``choices_invalid``.
        reason: The first fault.
        errors: Every fault, each with its ``type``, ``loc``, ``msg`` and maybe ``ctx``.

    Example:
        def set_port(port: Annotated[int, Param(suggestions=["http", "https"])]) -> int:
            return port


        declaration_refused(lambda: node("set-port", title="Set port", description="Hands back the port.")(set_port))
    """
    return (
        f"the suggestions in {type} can't be used: {reason.rstrip('.')}. "
        f"Give each suggestion once, as a value of {type} that can be written as JSON."
    )


@DECLARATION_PROBLEMS.problem
def choices_on_a_literal(*, type: str) -> str:
    """A ``Param`` gives choices for a ``Literal``.

    A ``Literal``'s values are its choices already. Choices on it would write each value a second time, and the two
    lists would have to agree.

    To fix it, write the values' plain type in place of the ``Literal`` and keep the ``Param``, so each value is
    written once: ``Annotated[str, Param(choices=[Choice("s", "Small"), Choice("m", "Medium")])]``, or
    ``Annotated[str, Param(choices=["s", "m"])]`` without titles. In a ``Series`` or a list, the ``Literal`` is the
    item, and the plain type takes its place there.

    Args:
        type: The plain type of the ``Literal``'s values, such as ``str``, written in place of the ``Literal``.

    Example:
        from typing import Literal

        from conductor import Choice


        def size(pick: Annotated[Literal["s", "m"], Param(choices=[Choice("s", "Small"), Choice("m", "Medium")])]) -> str:
            return pick


        declaration_refused(lambda: node("size", title="Size", description="Hands back the chosen size.")(size))
    """
    return (
        f"a Literal's values are its choices already, so it takes no Param(choices=). Write {type} in place of the"
        " Literal and keep the Param(choices=[...]), each choice a value or a Choice(value, title)."
    )


@DECLARATION_PROBLEMS.problem
def choices_on_a_literal_beside_another_type() -> str:
    """A ``Param`` gives choices for a union of a ``Literal`` with another type, such as ``Literal["auto"] | int``.

    Such a port has no choices: it takes the ``Literal``'s values and any value of the other type. Choices on it
    would limit it to the choices, so the other type would take nothing more, and a ``Literal``'s values can't be
    given titles any other way.

    To fix it, remove the ``Param(choices=)``. The port then takes what its type says, untitled.

    Example:
        from typing import Literal

        from conductor import Choice


        def auto_or_count(count: Annotated[Literal["auto"] | int, Param(choices=[Choice("auto", "Automatic")])]) -> str:
            return str(count)


        declaration_refused(lambda: node("auto_or_count", title="Auto or count", description="Hands back the count.")(auto_or_count))
    """
    return (
        "a Literal beside another type takes no Param(choices=), since choices would limit the port to them. Remove"
        " the Param(choices=)."
    )


@DECLARATION_PROBLEMS.problem
def named_value_invalid(*, value: str, type: str) -> str:
    """A ``Literal``'s value doesn't read back from its own JSON as itself.

    A type's named values, a ``Literal``'s values and an enum's members, are its choices, and a saved run, a person's
    answer and a description hold each as its JSON. So each must read back from that JSON as itself, or a run of it
    couldn't be saved, described or asked. Text, numbers, yes or no and ``None`` do, and so does the member of an
    enum that is also ``str`` or ``int``, like an ``IntEnum``'s or a ``StrEnum``'s. A plain enum's member, ``bytes``,
    a tuple, a date and ``nan`` don't. This holds at any depth: on the port, a list's or a ``Series``'s item, a
    ``TypedDict``'s field and a table's column.

    A member of an enum that couldn't be a type itself is refused as the enum is: ``named_value_invalid_enum`` or
    ``named_value_invalid_alike``.

    To fix it, take the value's type, for a member the enum itself, as the type, with ``Param(choices=[...])`` for some
    of its values.

    Args:
        value: The value, as Python writes it.
        type: The name of the value's type, to take in place of the ``Literal``: ``bytes``, or the enum's.

    Example:
        import enum
        from typing import Literal


        @host_type("cup", title="Cup")
        class Cup(enum.Enum):
            SMALL = "s"
            LARGE = "l"


        def cup_size(pick: Literal[Cup.SMALL]) -> str:
            return str(pick)


        declaration_refused(lambda: node("cup_size", title="Cup size", description="Hands back the chosen size.")(cup_size))
    """
    return (
        f"the Literal's value {value} doesn't read back from its own JSON as itself, so a run of it couldn't be saved,"
        f" described or asked. Take {type} as the type, with Param(choices=[...]) for some of its values."
    )


@DECLARATION_PROBLEMS.problem
def named_value_invalid_enum(*, enum: str, member: str) -> str:
    """An enum's member doesn't read back from its own JSON as itself, so the enum can't be a type.

    An enum's members are its choices, and the enum reads a member back from its value's JSON. An enum whose values
    are tuples, ``bytes`` or dates reads no member back, so a run of it couldn't be saved, described or asked. This
    holds at any depth.

    To fix it, give the enum's members values that are text, numbers or yes or no. Or take the values' type, such
    as ``str``, with ``Param(choices=[Choice(value, title), ...])``.

    Args:
        enum: The enum's name.
        member: The member, as Python writes it.

    Example:
        import enum


        @host_type("span", title="Span")
        class Span(enum.Enum):
            LOW = (0, 1)


        def pick_span(span: Span) -> str:
            return str(span)


        declaration_refused(lambda: node("pick_span", title="Span", description="Hands back the chosen span.")(pick_span))
    """
    return (
        f"the enum {enum}'s member {member} doesn't read back from its own JSON as itself, so a run of it couldn't be"
        " saved, described or asked. Give its members values that are text, numbers or yes or no, or take the"
        " values' type, such as str, with Param(choices=[...])."
    )


@DECLARATION_PROBLEMS.problem
def named_value_invalid_alike(*, values: list[Any]) -> str:
    """Two values of a ``Literal``, or two members of an enum, are written as the same JSON, like ``inf`` and the text
    ``"Infinity"``.

    A saved run, a person's answer and a graph record hold a value as its JSON. Two values with one JSON form can't be
    told apart there, so one would come back as the other.

    To fix it, give values whose JSON differs.

    Args:
        values: The values of the ``Literal``, or the enum's members.

    Example:
        from typing import Literal


        def cap(limit: Literal[float("inf"), "Infinity"]) -> str:  # type: ignore[valid-type]
            return str(limit)


        declaration_refused(lambda: node("cap", title="Cap", description="Hands back the cap.")(cap))
    """
    return (
        f"two of the values {comma_separated(values)} are written as the same JSON, so a saved run or an answer"
        " can't tell them apart. Give values whose JSON differs."
    )


@DECLARATION_PROBLEMS.problem
def compute_added_inputs_without_var_keyword() -> str:
    """A node has a ``compute_added_inputs`` hook, but no ``**`` parameter to take the inputs it adds.

    To fix it, take the added inputs with a ``**`` parameter, like ``**values: float``.

    Example:
        def operands(count: int) -> dict[str, type]:
            return {f"value_{i}": float for i in range(count)}


        def sum_of(count: int) -> float:
            return 0.0


        declaration_refused(lambda: node("sum_of", title="Sum of", description="Adds up numbers.", compute_added_inputs=operands)(sum_of))
    """
    return "the node has compute_added_inputs, but no ** parameter to take the inputs it adds. Add one, like **values: float."


@DECLARATION_PROBLEMS.problem
def context_misplaced() -> str:
    """A ``Context[...]`` is written somewhere other than as the whole of a node's first parameter.

    The host passes the context on every run, so a node can trust it. Anywhere else, it would be an input that a caller
    fills in. So it can't be a later parameter, a keyword-only one, or be inside ``| None``, a list or a return type.

    To fix it, make the context the node's first parameter, like ``def maybe(ctx: Context[HostContext], text: str)``.

    Example:
        def later(text: str, ctx: Context[HostContext]) -> str:
            return text


        declaration_refused(lambda: node("later", title="Later", description="Passes the text on as it is.")(later))
    """
    return "Context[...] must be the whole of the node's first parameter, like def sign(ctx: Context[HostContext], text: str). Anywhere else, a caller would have to give its value."


@DECLARATION_PROBLEMS.problem
def context_not_a_class() -> str:
    """A ``Context[...]`` names something that isn't a class.

    To fix it, name a class: the registry's ``context_type``, a base class of it, or a ``Protocol`` it satisfies.

    Example:
        def listed(ctx: Context[list[str]]) -> str:
            return ""


        declaration_refused(lambda: node("listed", title="Listed", description="Hands back an empty text.")(listed))
    """
    return "Context[...] names the class of the object the host passes. Write a class, like Context[HostContext]."


@DECLARATION_PROBLEMS.problem
def context_type_differs(*, subregistry_type: str, registry_type: str) -> str:
    """A registry added to another names a different ``context_type``.

    A registry and each registry added to it must agree on the class of the context. A registry of nodes that don't
    know about any host names no class, and that is fine too.

    To fix it, name the same class on both, or none on the registry being added.

    Args:
        subregistry_type: The class the added registry names.
        registry_type: The class this registry names.

    Example:
        @dataclass(frozen=True)
        class OtherContext:
            caller: Caller


        declaration_refused(lambda: registry.add_subregistry(NodeRegistry(context_type=OtherContext)))  # type: ignore[arg-type]
    """
    return (
        f"the registry being added names context_type={subregistry_type}, but this registry names context_type={registry_type}. "
        "Name the same class on both, or none on the one being added."
    )


@DECLARATION_PROBLEMS.problem
def context_type_on_subregistry_only(*, subregistry_type: str) -> str:
    """A registry that names no ``context_type`` is given a registry that names one.

    A registry that names no class is a ``NodeRegistry[None]`` to a type checker. If it took on the added registry's
    class, every ``graph.run(context=...)`` on it would be a type error.

    To fix it, name the class on this registry too.

    Args:
        subregistry_type: The class the added registry names.

    Example:
        @dataclass(frozen=True)
        class ThirdContext:
            caller: Caller


        declaration_refused(lambda: NodeRegistry().add_subregistry(NodeRegistry(context_type=ThirdContext)))  # type: ignore[arg-type]
    """
    return (
        f"the registry being added names context_type={subregistry_type}, but this registry names none. "
        "Name the same class on this registry too."
    )


@DECLARATION_PROBLEMS.problem
def event_type_differs() -> str:
    """A registry added to another names an ``event_type`` the other doesn't name.

    A registry checks what its nodes emit against its own ``event_type``, so a node added from another registry
    must emit what this one takes. A registry of nodes that emit nothing names no type, and that is fine too.

    To fix it, name the same type on both, or none on the registry being added.

    Example:
        @dataclass
        class StepDone:
            step: str


        declaration_refused(lambda: NodeRegistry().add_subregistry(NodeRegistry(event_type=StepDone)))
    """
    return (
        "the registry being added names an event_type this registry doesn't name. "
        "Name the same type on both, or none on the one being added."
    )


@DECLARATION_PROBLEMS.problem
def costs_nothing_takes_context() -> str:
    """A node whose ``Policy`` says ``costs_nothing`` takes the run's context.

    ``Policy(costs_nothing=True)`` is for a node whose call costs nothing and touches nothing outside the run.
    ``run.estimate()`` calls only such nodes. A node that needs the host's objects isn't one of
    them.

    To fix it, drop ``costs_nothing``. Or give the node what it needs as an input.

    Example:
        def stamp(ctx: Context[HostContext], text: str) -> str:
            return text


        declaration_refused(
            lambda: node("stamp", title="Stamp", description="Passes the text on as it is.", policy=Policy(costs_nothing=True))(stamp)
        )
    """
    return (
        "the node takes the run's context, so it uses the host's objects and its call isn't free. "
        "Drop costs_nothing from its Policy, or give the node what it needs as an input."
    )


@DECLARATION_PROBLEMS.problem
def default_invalid(
    *,
    default: str,
    type: str,
    reason: str,
    errors: list[dict[str, Any]],
    column: str | None = None,
) -> str:
    """An input's default isn't a value of its type, or can't be written as JSON.

    An editor shows the default, and a saved graph stores it, both as JSON. ``ctx.reason`` and ``ctx.errors`` say what
    the type refused, as they do for ``invalid_value``.

    To fix it, give a default of the input's type that can be written as JSON.

    Args:
        default: The default, as Python writes it.
        type: The input's type.
        reason: Why the type refuses it, or why it can't be written as JSON.
        errors: pydantic's list of what it refused, each with its ``type``, ``loc``, ``msg`` and maybe ``ctx``.
        column: For a table, the column of the first value refused.

    Example:
        def counted(number: int = "many") -> int:  # type: ignore[assignment]
            return number


        declaration_refused(lambda: node("counted", title="Counted", description="Passes the number on as it is.")(counted))
    """
    return f"the default {default} isn't a value of {type} that can be written as JSON: {reason.rstrip('.')}. Give a default that is."


@DECLARATION_PROBLEMS.problem
def default_none_not_taken() -> str:
    """An input's default is ``None``, and its type doesn't take ``None``.

    To fix it, write the type with ``| None``, like ``text: str | None = None``.

    Example:
        def maybe(text: str = None) -> str:  # type: ignore[assignment]
            return text


        declaration_refused(lambda: node("maybe", title="Maybe", description="Passes the text on as it is.")(maybe))
    """
    return "the default is None, but the type doesn't take None. Write the type with | None, like str | None."


@DECLARATION_PROBLEMS.problem
def default_not_a_value(*, default: str) -> str:
    """An input or output has a ``Field(...)`` or a ``Param(...)`` as its default, as in ``n: int = Field(gt=0)``.

    It says what values the input takes, and is no value itself. A node is still a function, so calling it without the
    input, as a test does, would hand it the ``Field``.

    To fix it, write it in the hint, and the default after it: ``n: Annotated[int, Field(gt=0)] = 3``.

    Args:
        default: What was written as the default, ``Field(...)`` or the ``Param``.

    Example:
        from pydantic import Field


        def repeat_by_default(text: str, times: int = Field(default=1, gt=0)) -> str:
            return text * times


        declaration_refused(lambda: node("repeat")(repeat_by_default))
    """
    return f"the default is {default}, which says what values there may be and is no value. Write it in the hint, and a default after it, as in n: Annotated[int, Field(gt=0)] = 3."


@DECLARATION_PROBLEMS.problem
def default_skipped_on_input() -> str:
    """An input's default is ``SKIPPED``.

    ``SKIPPED`` is the value of an output that was skipped. So only an output can have it as its default.

    To fix it, give the input a value of its type as its default, or no default.

    Example:
        def carried(text: str = SKIPPED) -> str:
            return text


        declaration_refused(lambda: node("carried", title="Carried", description="Passes the text on as it is.")(carried))
    """
    return "an input can't default to SKIPPED, since SKIPPED is only ever the value of a skipped output. Give the input a value of its type as its default, or none."


@DECLARATION_PROBLEMS.problem
def duplicate_node_id(*, id: str, first: str, second: str) -> str:
    """Two nodes added to one registry have the same id.

    To fix it, give the new node an id of its own. If it is a newer version of the other, write ``replaces=`` with the
    older one on it, and add only the newer. The older versions are plain ``@node`` definitions that are never added:
    the newest brings them along, so graphs saved with them still run.

    To swap a node the registry already has for another, use ``registry.replace(newer)``.

    Args:
        id: The id.
        first: Where the node the registry already has was declared.
        second: Where the node being added was declared.

    Example:
        def upper_again(text: str) -> str:
            return text


        twice = NodeRegistry()
        twice.add(upper)
        declaration_refused(lambda: twice.node("upper", title="Uppercase", description="Turns a text into capital letters.")(upper_again))
    """
    return f"two nodes have the id '{id}': {first} and {second}. Add a newer version alone, with replaces= naming the older one. Swap one node for another with registry.replace(...). Give any other node an id of its own."


@DECLARATION_PROBLEMS.problem
def duplicate_type_id(*, id: str, first: str, second: str) -> str:
    """Two classes given to one registry have the same type id.

    A class has the id its ``@host_type`` gives, or else its own name. So two models called ``Person``, in two
    modules, have one id.

    To fix it, give one of the classes another id with ``@host_type``.

    Args:
        id: The type id.
        first: The class declared first, by its module and name.
        second: The other class.

    Example:
        @dataclass
        class Amount:
            kroner: int


        @host_type("Amount", title="Price")
        @dataclass
        class Price:
            kroner: float


        declaration_refused(lambda: NodeRegistry(types=[Amount, Price]))
    """
    return f"the type id '{id}' is that of both {first} and {second}. Give one of them another id with @host_type."


@DECLARATION_PROBLEMS.problem
def constant_only_on_output() -> str:
    """An output's ``Param`` says ``constant_only``.

    ``constant_only`` says that an input only takes a constant, never an edge or a graph input. An output gives a value
    rather than taking one, so it means nothing there.

    To fix it, put it on the input.

    Example:
        def loud(text: str) -> Annotated[str, Param(constant_only=True)]:
            return text.upper()


        declaration_refused(lambda: node("loud", title="Loud", description="Shouts the text.")(loud))
    """
    return "constant_only is for inputs, not outputs. Put it on an input's Param."


@DECLARATION_PROBLEMS.problem
def hook_parameter_unknown(*, hook: str, parameter: str, inputs: list[str]) -> str:
    """A hook's parameter doesn't match any input of the node.

    Each parameter of a hook gets the constant or default of the input with the same name, or, annotated ``type``,
    the type arriving on it. The one exception is ``**added: type``, which gets the types of the inputs a node adds.

    To fix it, name each parameter after an input of the node.

    Args:
        hook: ``compute_added_inputs`` or ``compute_outputs``.
        parameter: The parameter.
        inputs: The node's inputs.

    Example:
        def from_names(names: str) -> dict[str, type]:
            return {name: str for name in names.split(",")}


        def named(labels: str) -> dict[str, str]:
            return {}


        declaration_refused(lambda: node("named", title="Named", description="Gives one answer per label.", compute_outputs=from_names)(named))
    """
    return f"the {hook} parameter '{parameter}' isn't an input of the node. Its inputs are {comma_separated(inputs)}."


@DECLARATION_PROBLEMS.problem
def hook_async(*, hook: str) -> str:
    """A hook is an ``async def``.

    A hook works out inputs or outputs when a graph is compiled, and compiling awaits nothing.

    To fix it, write the hook as a plain ``def``. Look up what it needs before the node is declared.

    Args:
        hook: ``compute_added_inputs`` or ``compute_outputs``.

    Example:
        async def looked_up(names: list[str]) -> dict[str, type]:
            return {name: str for name in names}


        def read_form(names: list[str]) -> dict[str, str]:
            return {}


        declaration_refused(lambda: node("read_form", title="Read form", description="Gives one answer per name.", compute_outputs=looked_up)(read_form))  # type: ignore[arg-type]
    """
    return f"{hook} is an async def, and a graph is compiled without awaiting anything. Write the hook as a plain def."


@DECLARATION_PROBLEMS.problem
def hook_parameter_not_by_name(*, hook: str, parameter: str) -> str:
    """A hook's parameter is ``*args`` or positional-only.

    A hook is called with each input's value passed by the input's name.

    To fix it, name each parameter after an input of the node, and let it be passed by name.

    Args:
        hook: ``compute_added_inputs`` or ``compute_outputs``.
        parameter: The parameter.

    Example:
        def from_any(*names: str) -> dict[str, type]:
            return {}


        def starred(labels: str) -> dict[str, str]:
            return {}


        declaration_refused(lambda: node("starred", title="Starred", description="Gives one answer per label.", compute_outputs=from_any)(starred))
    """
    return f"the {hook} parameter '{parameter}' can't be passed by name, and a hook gets each input by name. Make it a plain parameter named after an input."


@DECLARATION_PROBLEMS.problem
def hook_parameter_var_keyword(*, hook: str, parameter: str) -> str:
    """A hook takes a ``**`` parameter where it can't.

    A hook may take ``**`` in one case only: ``**name: type`` on the ``compute_outputs`` of a node that also has
    ``compute_added_inputs``. That ``**`` gets the type arriving on each input ``compute_added_inputs`` added.

    To fix it, annotate the ``**`` parameter ``type`` and give the node a ``compute_added_inputs`` hook. Or name each
    parameter after an input instead.

    Args:
        hook: ``compute_added_inputs`` or ``compute_outputs``.
        parameter: The ``**`` parameter, without its stars.

    Example:
        def from_keywords(**names: str) -> dict[str, type]:
            return {}


        def keyed(labels: str) -> dict[str, str]:
            return {}


        declaration_refused(lambda: node("keyed", title="Keyed", description="Gives one answer per label.", compute_outputs=from_keywords)(keyed))
    """
    return (
        f"the {hook} parameter **{parameter} isn't allowed here. A hook only takes **{parameter}: type on compute_outputs, for the types "
        "arriving on the inputs compute_added_inputs adds. Annotate it type and add that hook, or name each parameter after an input."
    )


@DECLARATION_PROBLEMS.problem
def input_without_type() -> str:
    """An input has no type hint.

    The hint is the input's interface. It says what an edge may bring, and what a caller must give.

    To fix it, give the input a type hint.

    Example:
        def untyped(text) -> str:  # type: ignore[no-untyped-def]
            return str(text)


        declaration_refused(lambda: node("untyped", title="Untyped", description="Passes the text on as it is.")(untyped))
    """
    return "the input has no type hint. Give it one, since the hint says what the input takes."


@DECLARATION_PROBLEMS.problem
def invalid_declaration_argument(
    *, declared_with: str, reason: str, errors: list[dict[str, Any]]
) -> str:
    """``@node``, ``subgraph``, ``NodeRegistry`` or a method of it, ``@host_type`` or ``Param`` is given an argument it
    can't take, such as ``tags="text"``, ``version=True``, an id with a ``.`` or a blank title.

    ``registry.add`` and ``registry.replace`` take nodes, and ``registry.add_subregistry`` a ``NodeRegistry``.
    ``@node(...)`` goes above a function or a method, never above a node that is made already.

    Each argument is held to its annotation, strictly: text is a ``str``, ``version`` a whole number of 1 or more and
    never ``True``, ``tags`` a list or tuple of text and never one text, ``asks`` a ``bool``, ``deprecated`` a text that
    says what to use instead and never ``True``, and ``policy``, ``replaces`` and ``upgrade`` an instance of their class. ``extra`` is JSON a host is shown, so it
    is a mapping keyed by text whose values are JSON values: a tuple, a date or another object is refused
    (``invalid-json-value``), and so is ``inf`` or ``nan`` (``finite_number``), as any number that enters is. A type
    checker finds most of these faults too.

    Some text has a rule of its own. A node's id is a name, as a node's id in a graph record is: not empty, and none of
    ``.``, ``/``, ``@`` or ``~``, since sources, node paths and waiting ids are written with them (``not_a_name``). A type's id, given to ``@host_type``, is one word of letters, digits, ``_``, ``.`` or ``-`` that starts with a letter
    or ``_``, since it is written inside other ids such as ``list[money]`` (``type_id_not_one_word``). It isn't the id
    of one of conductor's own types, such as ``str`` (``conductors_own_type_id``). A key of what
    ``registry.with_titles`` is given names something in the registry (``not_in_registry``): under ``nodes`` a node, a
    port that node declares or a hook of it may give, or one choice of a port it declares, under ``types`` a type, and under ``categories`` the category
    of a node. A title, a description and ``deprecated`` are what a person reads in a palette, so none is empty or only
    whitespace (``blank_text``), and neither is a ``Param``'s. ``@host_type`` put above a class conductor names itself, such as ``HttpUrl``, is refused too
    (``conductors_own_type``, at ``loc`` ``["cls"]``, the class): declare a subclass of it to give it an id of your
    own.

    ``ctx.errors`` has every fault of the arguments, and ``ctx.reason``, which the message quotes, names each after
    its argument, so one run finds them all. Each fault has pydantic's type, one of the types above, or ``not_a_node``
    for a node that isn't one, such as a function with no ``@node`` above it, and its ``loc``: the argument, then where in it, such as
    ``["tags", 1]``. A key of ``extra`` that isn't text is not quoted, at any depth: the ``loc`` stops at
    ``"[key]"``, and a fault in the value under it is left out. ``JsonValue``'s own labels, ``dict`` and ``list``, are
    left out of a ``loc``, so it names only keys and indexes. The problem's own ``loc`` is the node's id, and ``()``
    when the id itself is refused, for a registry, and for ``@host_type``. Its text names the node's version after
    the id, unless the version itself is refused.

    To fix it, give each argument the type the signature says, or as its fault says.

    Args:
        declared_with: What was given the argument, such as ``@node``, ``registry.add`` or ``Param``.
        reason: Every fault, each after the argument it is in, with ``; `` between them.
        errors: Every fault, each with its ``type``, ``loc``, ``msg`` and maybe ``ctx``.

    Example:
        def counted_lines(text: str) -> int:
            return len(text.splitlines())


        declaration_refused(lambda: node("counted.lines")(counted_lines))
    """
    return f"{declared_with} can't take its arguments: {reason.rstrip('.')}. Fix each argument as its fault says."


@DECLARATION_PROBLEMS.problem
def nested_series() -> str:
    """An input or output is a ``Series`` of ``Series``.

    A ``Series`` has one level of items. The next level comes from the next node: a node that is called once per item
    and returns a ``Series`` of its own.

    To fix it, return one ``Series``.

    Example:
        def nested(text: str) -> Series[Series[str]]:
            return [[text]]


        declaration_refused(lambda: node("nested", title="Nested", description="Wraps a text in lists.")(nested))
    """
    return "a Series of Series isn't allowed, since a Series has one level of items. Use one Series, and let the next node make the next level."


@DECLARATION_PROBLEMS.problem
def output_without_type() -> str:
    """A node's function has no return type.

    To fix it, write the return type. ``-> None`` means the node has no outputs.

    Example:
        def silent(text: str):  # type: ignore[no-untyped-def]
            return text


        declaration_refused(lambda: node("silent", title="Silent", description="Passes the text on as it is.")(silent))
    """
    return "the node has no return type. Write one, or -> None for no outputs."


@DECLARATION_PROBLEMS.problem
def outputs_not_a_mapping(*, returns: str) -> str:
    """A node whose ``compute_outputs`` hook gives its outputs declares a return type that can't be a mapping.

    The hook says what the outputs are, so the function returns them as a mapping from each output's name to its
    value. A return type like ``str`` says it returns one value, and every call would fail. The return type is held
    to the rule an edge is checked by: a ``dict[str, Any]`` must fit it, as it fits ``Mapping[str, Any]``,
    ``object`` or ``Any``. A ``TypedDict`` is refused, since a mapping of any keys doesn't fit it.

    To fix it, write ``-> dict[str, Any]``.

    Args:
        returns: The return type, written as conductor writes a type, like ``int | None``.

    Example:
        def text_outputs() -> dict[str, type]:
            return {"result": str}


        def one(text: str) -> str:
            return text


        declaration_refused(lambda: node("one", title="One", description="Passes the text on as it is.", compute_outputs=text_outputs)(one))
    """
    return (
        f"the node's compute_outputs hook gives its outputs, so it returns them as a mapping by name, not as {returns}. "
        "Write -> dict[str, Any]."
    )


@DECLARATION_PROBLEMS.problem
def parameter_not_by_name() -> str:
    """A node's function takes an input by position only, before a ``/``, or as ``*args``.

    Conductor passes every input by its name.

    To fix it, drop the ``/`` and the ``*args``.

    Example:
        def positional(text: str, /) -> str:
            return text


        declaration_refused(lambda: node("positional", title="Positional", description="Passes the text on as it is.")(positional))
    """
    return "the node takes an input by position only. Conductor passes every input by name, so drop the / and *args."


@DECLARATION_PROBLEMS.problem
def field_argument_not_supported(*, arguments: list[str]) -> str:
    """Pydantic's ``Field(...)`` on an input or output has an argument an input or output doesn't take.

    ``Annotated[int, Field(title="Times", ge=0)]`` is read as ``Annotated[int, Param(title="Times", ge=0)]``, and what
    else a ``Field`` checks, such as ``max_digits`` or ``discriminator``, is checked as in pydantic. The rest is refused,
    at any depth of the hint. An alias, a default, ``exclude``, ``frozen`` and the like are about a field of a model.
    ``examples``, ``json_schema_extra`` and ``deprecated`` would only be written into the JSON schema. That schema is part
    of the type, so two inputs with different examples couldn't take one graph input. A ``Field(...)`` on a field of
    your own model or dataclass takes everything, since it belongs to that class.

    To fix it, take the argument off. An input or output is named by its parameter or field, so it has no alias. A
    default is written after the type, as in ``times: Annotated[int, Field(ge=0)] = 1``. An example goes in the
    ``description``, and what the host's editor reads goes in the ``@node``'s ``extra``.

    Args:
        arguments: The arguments, by name.

    Example:
        from pydantic import Field


        def repeat_by_alias(text: str, times: Annotated[int, Field(alias="n", ge=0)] = 1) -> str:
            return text * times


        declaration_refused(lambda: node("repeat")(repeat_by_alias))
    """
    return (
        f"the hint's Field is given {comma_separated(arguments)}, which an input or output doesn't take. Take it off. An input or "
        "output is named by its parameter or field, a default is written after the type, as in "
        "n: Annotated[int, Field(gt=0)] = 3, and an example goes in the description."
    )


@DECLARATION_PROBLEMS.problem
def timezone_in_hint() -> str:
    """An input's or output's hint has annotated-types' ``Timezone`` in it, such as
    ``Annotated[datetime, Timezone(...)]``.

    Pydantic builds the type and never checks it, so a datetime without a timezone would pass.

    To fix it, take pydantic's ``AwareDatetime`` for a datetime with a timezone, and ``NaiveDatetime`` for one
    without.

    Example:
        from datetime import datetime

        from annotated_types import Timezone


        def meeting(starts: Annotated[datetime, Timezone(...)]) -> datetime:
            return starts


        declaration_refused(lambda: node("meeting", title="Meeting", description="Passes a time on.")(meeting))
    """
    return "pydantic never checks a Timezone. Take pydantic's AwareDatetime, or NaiveDatetime for no timezone."


@DECLARATION_PROBLEMS.problem
def unit_in_hint() -> str:
    """An input's or output's hint has annotated-types' ``Unit`` in it, such as ``Annotated[float, Unit("m")]``.

    A unit is a label, not a rule: pydantic ignores it, so it checks nothing, and a person is never shown it.

    To fix it, put the unit in the port's title or description, like ``Param(title="Distance (m)")``.

    Example:
        from annotated_types import Unit


        def distance(metres: Annotated[float, Unit("m")]) -> float:
            return metres


        declaration_refused(lambda: node("distance", title="Distance", description="Passes a distance on.")(distance))
    """
    return "pydantic ignores a Unit, so it checks nothing and no one sees it. Put the unit in the port's title instead."


@DECLARATION_PROBLEMS.problem
def lax_reading_in_hint(*, argument: str) -> str:
    """An input's or output's hint asks pydantic to convert a value of another type, with ``strict=False`` or
    ``coerce_numbers_to_str=True``.

    What a caller, a graph record or a person gives, and what a node returns, is read strictly: ``"3"`` is no ``int``,
    and ``3`` is no text. So the argument would do nothing.

    To fix it, take it off. To take a number or a text, write ``int | str``, and convert it in the node.

    Args:
        argument: The argument, as Python writes it.

    Example:
        from pydantic import Field


        def any_label(text: Annotated[str, Field(coerce_numbers_to_str=True)]) -> str:
            return text


        declaration_refused(lambda: node("any-label")(any_label))
    """
    return f"the hint has {argument}, which asks for a value to be converted, and values are read strictly. Take it off."


@DECLARATION_PROBLEMS.problem
def predicate_alias_in_hint(*, predicate: str) -> str:
    """An input's or output's hint has one of annotated-types' named predicates written as metadata, such as
    ``Annotated[str, LowerCase]``.

    ``LowerCase``, ``IsDigit`` and the others are aliases of a whole type, written with the type in brackets. Written
    as metadata, pydantic ignores them, so every value would pass.

    To fix it, write the alias as the type, like ``LowerCase[str]``.

    Args:
        predicate: The check inside the alias, such as ``Predicate(str.islower)``.

    Example:
        from annotated_types import LowerCase


        def initials(text: Annotated[str, LowerCase]) -> str:
            return text


        declaration_refused(lambda: node("initials", title="Initials", description="Passes the text on.")(initials))
    """
    return f"{predicate} is written as metadata, where pydantic ignores it. Write the alias with its type, like LowerCase[str]."


@DECLARATION_PROBLEMS.problem
def predicate_refuses_every_number(*, predicate: str) -> str:
    """An input's hint asks for a number that isn't finite: ``IsNan``, ``IsInfinite`` or ``IsNotFinite``.

    A number given to a graph from outside is finite, so an input can never be given a value that passes. An output
    may declare one, since a run's own values may be ``inf`` or ``nan``.

    To fix it, remove the predicate from the input, and take ``float | None`` where ``None`` stands for no number.

    Args:
        predicate: The check, such as ``Predicate(math.isnan)``.

    Example:
        from annotated_types import IsNan


        def odd_ratio(ratio: IsNan[float]) -> float:
            return ratio


        declaration_refused(lambda: node("odd_ratio", title="Odd ratio", description="Passes a ratio on.")(odd_ratio))
    """
    return f"{predicate} asks for a number that isn't finite, and an input can never be given one. Remove it."


@DECLARATION_PROBLEMS.problem
def replaces_another_node(*, declared_with: str, id: str, replaces: str) -> str:
    """A node's ``replaces=`` names a node with a different id.

    A new version replaces an earlier ``@node`` with the same id. A different node gets no ``replaces=``.

    To fix it, name the earlier version of this node, or drop ``replaces=``.

    Args:
        declared_with: ``@node`` or ``subgraph``.
        id: The node's id.
        replaces: The node it names, as Python writes it.

    Example:
        def lower(text: str) -> str:
            return text.lower()


        declaration_refused(lambda: node("lower", title="Lower", description="Turns a text into small letters.", replaces=upper)(lower))
    """
    return f"{declared_with}('{id}') replaces {replaces}, which is another node. A node only replaces an earlier version of itself, with the same id."


@DECLARATION_PROBLEMS.problem
def type_declaration_not_on_a_class(*, id: str, given: str) -> str:
    """``@host_type`` is put above something that isn't a class it can name, such as a function or a ``TypedDict``.

    Conductor reads a ``TypedDict`` by its fields, so it needs no declaration.

    To fix it, put ``@host_type`` above a class.

    Args:
        id: The id given.
        given: What it was put above, as Python writes it.

    Example:
        class Address(TypedDict):
            street: str


        declaration_refused(lambda: host_type("address", title="Address")(Address))
    """
    return f"@host_type('{id}') goes above a class, and {given} isn't one it can name. A TypedDict is read by its fields, and needs no declaration."


@DECLARATION_PROBLEMS.problem
def type_declaration_not_writable(*, id: str, cls: str) -> str:
    """``@host_type`` is put above a class that Python doesn't let anyone change, such as ``int``.

    To fix it, put the value in a class of your own, and declare that class.

    Args:
        id: The id given.
        cls: The class.

    Example:
        from collections import OrderedDict


        declaration_refused(lambda: host_type("ordered", title="Ordered mapping")(OrderedDict))
    """
    return f"@host_type('{id}') can't declare {cls}, since Python doesn't let anyone change that class. Put the value in a class of your own, and declare that."


@DECLARATION_PROBLEMS.problem
def table_row_not_a_typed_dict(*, row: str) -> str:
    """A ``Table``'s row type is neither a ``TypedDict`` nor a type any row fills, such as a dataclass or ``int``.

    A ``TypedDict`` names a table's columns, and a table read for it keeps only those. Any other row type names none,
    so the table would keep every column it was given and check none of them. A bare ``Table`` takes any columns,
    and is written ``Table``, ``Table[Any]`` or ``Table[dict[str, Any]]``. A type variable, as in ``Table[T]``,
    is filled in by a graph.

    To fix it, write the row as a ``TypedDict`` with one field per column, or take a bare ``Table``.

    Args:
        row: The row type, as its developer wrote it.

    Example:
        @host_type("spot", title="Spot")
        @dataclass
        class Spot:
            x: float
            y: float


        def spots(text: str) -> Table[Spot]:
            return pl.DataFrame({"x": [0.0], "y": [0.0]})


        declaration_refused(lambda: node("spots", title="Spots", description="Reads the spots in a text.")(spots))
    """
    return f"a table's row type names its columns as a TypedDict, and {row} isn't one. Write the row as a TypedDict, or take a bare Table."


@DECLARATION_PROBLEMS.problem
def table_cell_not_kept(
    *, row: str, column: str, cell: str, reason: str, errors: list[dict[str, Any]]
) -> str:
    """A column of a ``Table``'s row type has a type a table doesn't keep as it is.

    A table keeps its cells in polars, which has a column type for Python's own classes like ``int``, ``str`` and
    ``date``, and for lists and structs of them. So a column may be, at any depth: one of those classes; a
    ``Literal`` or an enum whose values are all of one of them; ``list[C]`` or a tuple whose items are all ``C``; a
    model, a dataclass or a ``TypedDict`` of such fields that declares every key a value has; ``C | None``; or
    ``Any``, which a hook gives for a type it doesn't know yet. Any other type would come back from polars changed: a
    union of two types, a dict, a tuple of different items, a ``NotRequired`` field or a config with
    ``extra="allow"``. A type with more than 20 lists and objects inside one another is refused too, since polars takes
    very long to make a column of it. A ``Series`` of the same rows is a list, and keeps each value as it is.

    A column of ``Any`` is let through here, since its type says nothing of its values. Polars picks one type for
    them when the table is made. A cell may change its type then only when its value stays equal, as ``1`` does beside
    ``1.5``. If one wouldn't, like ``1`` beside ``"x"``, the run fails there, with ``cell_changed`` in its
    ``ctx.errors``. A column of any type fails the same way when polars can't hold its cells, such as a ``datetime``
    with a time zone beside one without, or a ``time`` with a time zone, and when a cell is nested deeper than that.
    The reference lists the types a column can have (``python -m conductor.about types``).

    ``ctx.errors`` has the one fault. Its ``type`` is ``cell_type_union``, ``cell_type_key_left_out``,
    ``cell_type_extra_keys``, ``cell_type_items_differ``, ``cell_type_values_differ`` for a ``Literal`` or an enum of
    several classes, ``cell_type_root_may_be_none`` for a pydantic ``RootModel``, ``cell_nested_too_deep``, or
    ``cell_type_not_in_tables`` for any other type.

    To fix it, give the column a type a table keeps, such as a model whose fields are all required.

    Args:
        row: The row type's name.
        column: The column whose type a table doesn't keep.
        cell: The type, in the column's type, that a table doesn't keep, such as ``dict[str, int]``.
        reason: Why a table doesn't keep it.
        errors: The one fault, with its ``type``, ``loc``, ``msg`` and ``ctx``: the ``column``, the ``cell`` and, for
            ``cell_type_key_left_out``, the ``key``.

    Example:
        class Scores(TypedDict):
            name: str
            points: dict[str, int]


        def scores(text: str) -> Table[Scores]:
            return pl.DataFrame({"name": ["Ann"], "points": [{"math": 3}]})


        declaration_refused(lambda: node("scores", title="Scores", description="Reads the scores in a text.")(scores))
    """
    return f"in column '{column}' of the row type {row}, a table doesn't keep {cell} as it is: {reason.rstrip('.')}. Give the column a type a table keeps, such as a model whose fields are all required."


@DECLARATION_PROBLEMS.problem
def row_field_optional(*, row: str, field: str) -> str:
    """The row type of a ``Table``, or of a ``Series`` of rows, lets a field be left out.

    That is a ``NotRequired`` field, or any field of a ``TypedDict`` declared ``total=False``. But every row of a table
    has every column, so every field of its row type is required. A table with a column that some rows leave out isn't
    supported.

    To fix it, declare a field a row may have no value for as ``X | None``. Its column then has ``None`` for that row.

    Args:
        row: The row type's name.
        field: The first field it lets be left out.

    Example:
        from typing import NotRequired


        class Signup(TypedDict):
            email: str
            name: NotRequired[str]


        def signups(text: str) -> Series[Signup]:
            return []


        declaration_refused(lambda: node("signups", title="Signups", description="Reads the signups in a text.")(signups))
    """
    return f"the row type {row} lets '{field}' be left out, but every row of a table has every column. Declare it '{field}: X | None' instead."


@DECLARATION_PROBLEMS.problem
def series_beside_another_type() -> str:
    """An input's or output's type is a union with a ``Series`` beside another type than ``None``.

    A ``Series`` says how many values a port deals with, so a union holds it only beside ``None``:
    ``Series[int] | None``. Beside another type it would mean nothing: ``Series[int] | int`` fed a series would be
    called once per item instead of collecting it. A ``Series`` inside a list, a dict or a ``TypedDict`` is a list
    there.

    To fix it, take the ``Series`` alone, maybe with ``| None``, or two inputs.

    Example:
        def count_up(numbers: Series[int] | int) -> int:
            return 0


        declaration_refused(lambda: node("count_up", title="Count up", description="Adds the numbers up.")(count_up))
    """
    return "a Series is in a union only beside None, since it says how many values the port deals with. Take the Series alone, or use two inputs."


@DECLARATION_PROBLEMS.problem
def type_not_supported(*, type: str, reason: str) -> str:
    """An input's or output's type is one pydantic can't validate or write as JSON, such as a hint that is no type at all,
    like ``-> 5`` or ``-> [int]``, or one with a field written as text that is no type.

    To fix it, mend what ``reason`` names, or use a type pydantic can validate and write as JSON: a pydantic model, a dataclass, or a
    subclass of a builtin such as ``class Text(str)``. A class that needs a way of its own can give its own
    ``__get_pydantic_core_schema__``.

    Args:
        type: The type's id.
        reason: Why pydantic can't.

    Example:
        def handles() -> [int]:  # type: ignore[valid-type]
            return []


        declaration_refused(lambda: node("handles", title="Handles", description="Lists the open handles.")(handles))
    """
    return (
        f"conductor can't check {type} or write it as JSON: {reason.rstrip('.')}. Mend the type where it is declared. A class can say "
        "how it is checked and written with a __get_pydantic_core_schema__ of its own."
    )


@DECLARATION_PROBLEMS.problem
def type_not_supported_name_not_defined(*, type: str, name: str) -> str:
    """An input's or output's type has a part that names what isn't defined, such as a field written as the text
    ``"Adress"``.

    Python reads such a part once the type is used, in the module of the class or the type alias it is in. A name in
    the node function's own signature that isn't defined is Python's ``NameError`` instead.

    To fix it, spell the name as it is defined. If it is spelt right, import it, or define it above the node that uses
    the type.

    Args:
        type: The type that holds the name: the class or the type alias it is in, or the id of a type around it.
        name: The name that isn't defined.

    Example:
        from pydantic import BaseModel


        @host_type("letter", title="Letter")
        class Letter(BaseModel):
            to: "Adress"  # type: ignore[name-defined]


        def weigh(letter: Letter) -> float:
            return 1.0


        declaration_refused(lambda: node("weigh", title="Weigh", description="Weighs a letter.")(weigh))
    """
    return f"{type} names '{name}', which isn't defined there. Spell it as it is defined, or define or import it above the node."


@DECLARATION_PROBLEMS.problem
def type_not_supported_set(*, type: str) -> str:
    """An input's or output's type is a set, or holds one anywhere inside it, like ``set[str]``, ``frozenset[int]``,
    ``list[set[str]]`` or a field of a host's own model or dataclass typed ``set[str]``.

    A set has no order, so its items could come in a different order each time, and the same set would be written
    as a different JSON text. Every value that enters a graph is read from its JSON form, a node's own default
    included, and a set has none that keeps it the same. A set a node returns would hash differently in each
    process, so a later run could never reuse the call. So conductor doesn't take a set anywhere in a declared type,
    even where a host's serializer writes it as a sorted list.

    To fix it, declare a ``list`` or a ``tuple`` in the set's place, in the field of your own class too, and make a
    set of it inside the node where you need one.

    Args:
        type: Where the set is: the field of a model, dataclass or ``TypedDict`` that holds it, as ``LabelSet.labels``,
            a table's row's included, or else the set itself, as its developer wrote it, like ``set[str]`` inside
            ``list[set[str]]``.

    Example:
        from pydantic import BaseModel


        @host_type("label-set", title="Label set")
        class LabelSet(BaseModel):
            labels: set[str]


        def label_count(given: LabelSet) -> int:
            return len(given.labels)


        declaration_refused(lambda: node("label-count", title="Label count", description="Counts the labels.")(label_count))
    """
    return f"a set has no order, so conductor doesn't take one in a declared type, and {type} is or holds one. Declare a list or a tuple in its place."


@DECLARATION_PROBLEMS.problem
def union_members_alike(*, type: str, member: str, alike: str) -> str:
    """An input's or output's type is or holds a union with two members JSON can't tell apart by their class, like
    ``Heron | Egret``, two models, or ``str | date``.

    A run keeps every value as JSON, which says nothing of a value's class, and pydantic reads a union back as the
    member that takes the value best, the first where two take it as well. So an ``Egret`` a node returned could come
    back as a ``Heron`` from a saved run, or across an edge that reads it again, and a ``date`` as a ``str``. Two
    members are written alike when:

    - pydantic's JSON schema of each says it is written as the same JSON kind, a string, a number, a yes or no, an
      array or an object, and they are of different classes: two models, a model and a dict, ``str | date``,
      ``date | time``, ``str | Path``, ``list[int] | tuple[int, ...]``. ``int | float`` is taken, since JSON writes
      a float with its point, which an ``int`` never reads;
    - one is an enum or a ``Literal`` and the other reads one of its values as a value of another class, from its
      JSON or as Python reads an equal value: ``int | IntEnum``, ``Literal[1] | float``, ``Literal[True] | int``,
      ``str | StrEnum``. ``Literal["auto"] | date`` is taken, since a date reads no ``"auto"``;
    - two lists, two tuples or two dicts hold alike members at the same place: a list's items, a tuple's position,
      a dict's keys or values, like ``list[Heron] | list[Egret]``;
    - one is a table and the other a list or a tuple of objects, which the table reads as its rows.

    Such a union is refused even where pydantic might tell its members apart, by their fields or their types.
    ``X | None``, members of different JSON kinds, like ``int | str`` or ``float | str``, and a ``Literal`` beside
    the type of its values, like ``Literal["auto"] | str``, are taken. A float that isn't finite is written as
    text, so under ``float | str`` it reads back as its text.

    To fix it, give each model a field of its own ``Literal`` and name it with pydantic's ``Discriminator``, as
    ``Annotated[Heron | Egret, Discriminator("kind")]``. For other members, declare one type, or types JSON writes
    as different kinds, like a model holding the value; for an enum, give it values the other member doesn't take.

    Args:
        type: Where the union is: the field of a model, dataclass or ``TypedDict`` that holds it, as
            ``Sighting.bird``, or else the union, as ``Heron | Egret``.
        member: One of the two members, such as ``Heron``.
        alike: The other, such as ``Egret``.

    Example:
        from pydantic import BaseModel


        @host_type("heron", title="Heron")
        class Heron(BaseModel):
            name: str


        @host_type("egret", title="Egret")
        class Egret(BaseModel):
            name: str


        def spot_bird(text: str) -> Heron | Egret:
            return Egret(name=text)


        declaration_refused(lambda: node("spot-bird", title="Spot bird", description="Names the bird in a text.")(spot_bird))
    """
    return f"{member} and {alike} in {type} are written alike as JSON, so a saved value may read back as the other one; such a union is refused even where pydantic might tell them apart. For two models, give each a field of its own Literal and write Annotated[{member} | {alike}, Discriminator('kind')]; else declare one type, or types JSON writes differently, or, for an enum, give it values the other member doesn't take."


@DECLARATION_PROBLEMS.problem
def type_not_supported_secret(*, type: str) -> str:
    """An input's or output's type is one of pydantic's secrets, or holds one, like ``SecretStr``, ``SecretBytes``
    or ``Secret[int]``.

    A secret's JSON form is a mask, ``"**********"``. A run saves its values as JSON and matches a call by its
    arguments' JSON, so a saved run would keep only the mask, and every secret would match every other: a call given
    a new password would reuse what the old one gave.

    To fix it, give the secret to the run in its context (``context=``), which is never saved or matched, and take it
    in the node with ``ctx: Context[X]``.

    Args:
        type: The secret type, as its developer wrote it.

    Example:
        from pydantic import SecretStr


        def log_in(password: SecretStr) -> bool:
            return bool(password.get_secret_value())


        declaration_refused(lambda: node("log-in", title="Log in", description="Logs in.")(log_in))
    """
    return f"a run saves and matches {type} by its JSON, which is a mask. Give the secret to the run in its context."


@DECLARATION_PROBLEMS.problem
def type_not_supported_import_string(*, type: str) -> str:
    """An input's or output's type is pydantic's ``ImportString``, or holds one, like ``ImportString[Callable]``.

    An ``ImportString`` imports the module its value names, and importing a module runs its code. A graph record is
    data that an editor writes, and a run's inputs come from its caller, so either could make the node run any code
    at all. Data must never run code.

    To fix it, take the name as a ``str``, or a ``Literal`` of the names you allow, and look up what it names inside
    the node.

    Args:
        type: The type, as its developer wrote it.

    Example:
        from pydantic import ImportString


        def plugin(entry: ImportString[float]) -> float:
            return entry


        declaration_refused(lambda: node("plugin", title="Plugin", description="Loads a plugin.")(plugin))
    """
    return f"{type} imports what its value names, and importing runs code. Take the name as a str instead."


@DECLARATION_PROBLEMS.problem
def type_not_supported_decoding(*, type: str) -> str:
    """An input's or output's type decodes its value, like pydantic's ``Json[int]``, ``Base64Bytes`` or
    ``Base64Str``, or holds one.

    ``Json[int]`` reads JSON text into an ``int``, and ``Base64Bytes`` reads base64 text into ``bytes``. Conductor
    checks a value by its type wherever it enters or leaves a node, and reads a saved run back by it, so a value that
    was decoded once is decoded again, and the second time it fails.

    To fix it, declare the type the text decodes to: ``int`` for ``Json[int]``, ``bytes`` for ``Base64Bytes`` and
    ``str`` for ``Base64Str``.

    Args:
        type: The type, as its developer wrote it.

    Example:
        from pydantic import Json


        def payload(body: Json[int]) -> int:
            return body


        declaration_refused(lambda: node("payload", title="Payload", description="Reads a payload.")(payload))
    """
    return f"{type} decodes its value, so a value it decoded fails it the next time. Declare the type it decodes to."


@DECLARATION_PROBLEMS.problem
def type_not_supported_bytes_as_text(*, cls: str, field: str) -> str:
    """An input's or output's type holds a pydantic model or a pydantic dataclass of the host's with a ``bytes``
    field, and the class's config reads and writes bytes as text, as pydantic's default config does.

    JSON has no bytes, so conductor writes them as base64 text and reads them back from it. A pydantic model reads
    and writes its own fields by its own config, whatever conductor's says. So bytes given in a mapping for the
    model, such as ``{"data": b"hello"}`` as a run's input or a record's constant, would be written as base64 and
    then read by the model as text: the node would get ``b"aGVsbG8="``.

    A ``TypedDict`` or a plain dataclass given a config with pydantic's ``with_config`` reads its fields by that
    config too, so it is refused the same way.

    To fix it, build the class's config from ``conductor.JSON_CONFIG``, as ``ConfigDict(**JSON_CONFIG, ...)``, or give a
    ``TypedDict`` or dataclass ``with_config(JSON_CONFIG)``. For a class from a library, declare a subclass of it with
    that config, and build the subclass: an instance of the library's class is written by its own config. A library's
    class nested inside it needs a subclass of its own.

    Args:
        cls: The model or pydantic dataclass, by its name.
        field: Its field that holds the bytes.

    Example:
        from pydantic import BaseModel


        @host_type("attachment", title="Attachment")
        class Attachment(BaseModel):
            name: str
            data: bytes


        def attachment_size(file: Attachment) -> int:
            return len(file.data)


        declaration_refused(lambda: node("attachment-size", title="Attachment size", description="Measures a file.")(attachment_size))
    """
    return (
        f"{cls} reads and writes its field '{field}' as text, and conductor carries bytes as base64 text. "
        f"Build the config of {cls} from conductor.JSON_CONFIG, as ConfigDict(**JSON_CONFIG, ...)."
    )


@DECLARATION_PROBLEMS.problem
def type_not_supported_by_pydantic(*, cls: str) -> str:
    """An input's or output's type, what is under an ``@host_type``, or a field of either is a class pydantic can't check.

    Pydantic knows a model, a dataclass, an enum and the standard library's common classes. Of any other class it can't
    tell what a value is, or how to write one as JSON. ``@host_type`` gives a class a name, and doesn't say that either.

    To fix it for a class of your own, make it a pydantic model or a dataclass, with any ``@host_type`` above
    ``@dataclass``. A class from a library can't be changed. Put it in a pydantic model of your own, on a field that
    says how a value is checked and written, and use the model as the type::

        class Link(BaseModel):
            url: Annotated[
                httpx.URL,
                PlainValidator(httpx.URL, json_schema_input_type=str),
                PlainSerializer(str, return_type=str),
            ]

    The function in ``PlainValidator`` gets a value of the class as well as its JSON, and returns one of the class.
    ``json_schema_input_type`` says what the JSON is, so an editor can show a field for it. The function in
    ``PlainSerializer`` returns the JSON.

    Args:
        cls: The class, by its module and name.

    Example:
        class Plain:
            def __init__(self, path: str) -> None:
                self.path = path


        def opened(file: Plain) -> str:
            return file.path


        declaration_refused(lambda: node("opened")(opened))
    """
    return (
        f"pydantic can't check {cls} or write it as JSON. If the class is yours, make it a pydantic model or a dataclass, "
        "with any @host_type above @dataclass. If it is a library's, put it in a pydantic model of your own, on a field that "
        f"says how: Annotated[{cls}, PlainValidator(...), PlainSerializer(...)]."
    )


@DECLARATION_PROBLEMS.problem
def type_not_named(*, cls: str, suggested_id: str, suggested_title: str) -> str:
    """An input's or output's type is a class of the host's that needs an ``@host_type`` and has none.

    A pydantic model, a dataclass and an enum are types by their names, since each says itself what its
    values are, by its fields or its members. A model or a dataclass with no fields says nothing, as
    ``pydantic.BaseModel`` itself, and a value of a subclass would be saved as ``{}``. Conductor can't see it of any other class, such as a subclass of ``str``, a ``NamedTuple`` or a class
    with a ``__get_pydantic_core_schema__`` of its own. A subclass doesn't inherit its parent's ``@host_type``.

    To fix it, name a class with fields where the value has some. Otherwise write ``@host_type`` above the class. The message suggests an id and a title made from the class's
    name, such as ``@host_type("InvoiceNumber", title="Invoice number")``. Any other id and title are as good.

    Args:
        cls: The class, by its module and name.
        suggested_id: An id made from the class's name, such as ``"InvoiceNumber"``.
        suggested_title: A title made from the class's name, such as ``"Invoice number"``.

    Example:
        class Unnamed(str):
            pass


        def unnamed_type(values: list[Unnamed]) -> str:
            return ""


        declaration_refused(lambda: node("unnamed-type")(unnamed_type))
    """
    return (
        f"{cls} is the type of a port, and it has no @host_type of its own. "
        f'Write @host_type("{suggested_id}", title="{suggested_title}") above the class, also where a parent class '
        "has one, since a subclass doesn't inherit it. A model or a dataclass that has a field needs none."
    )


@DECLARATION_PROBLEMS.problem
def type_name_not_an_id(
    *,
    cls: str,
    reason: str,
    errors: list[dict[str, Any]],
    suggested_id: str,
    suggested_title: str,
) -> str:
    """An input's or output's type is a class with no ``@host_type``, whose name can't be a type's id.

    A pydantic model, a dataclass or an enum has its class's name as its id. The name can't be one when it
    is the id of one of conductor's own types, such as ``Table`` or ``Path``, or when it isn't one word, as a class made
    at run time may be named.

    To fix it, give the class an id with ``@host_type``. The message suggests one. Or give the class another name.

    Args:
        cls: The class, by its module and name.
        reason: Why its name can't be the id.
        errors: pydantic's list of what it refused, each with its ``type``, ``loc``, ``msg`` and maybe ``ctx``:
            ``conductors_own_type_id`` or ``type_id_not_one_word``.
        suggested_id: An id made from the class's name, such as ``"Path-type"``.
        suggested_title: A title made from the class's name, such as ``"Path"``.

    Example:
        @dataclass
        class Path:
            steps: list[str]


        def walked(path: Path) -> int:
            return len(path.steps)


        declaration_refused(lambda: node("walked")(walked))
    """
    return (
        f"{cls} is the type of a port, and its name can't be its id: {reason.rstrip('.')}. "
        f'Write @host_type("{suggested_id}", title="{suggested_title}") above the class.'
    )


@DECLARATION_PROBLEMS.problem
def type_declared_too_late(*, id: str, cls: str) -> str:
    """``@host_type`` gives a class another id, title or ``accepts`` than a node or a type was already built with.

    A pydantic model, a dataclass or an enum with no ``@host_type`` goes by its name, and a dataclass as a return type
    lists the outputs. Another declaration after that would hold for the nodes declared later alone, so it would depend
    on which module is imported first. The same declaration again, as when a module is loaded again, is fine.

    To fix it, declare the class once, before the first node or type that uses it. Write ``@host_type`` right above the
    class. For a library's class, call ``host_type(...)(TheClass)`` in one module, and import the class from there. In a
    notebook, run the cell with the class again, which makes a new class, and then the cells of its nodes. A node that
    was refused counts too.

    Args:
        id: The id given to ``@host_type``.
        cls: The class.

    Example:
        @dataclass
        class Shoe:
            size: int


        def polished(shoe: Shoe) -> int:
            return shoe.size


        node("polished")(polished)
        declaration_refused(lambda: host_type("shoe", title="Shoe")(Shoe))
    """
    return (
        f"@host_type('{id}') comes too late for {cls}: a node or a type was already built with the class, and it says "
        "something else about it. Declare the class once, before the first node or type that uses it. In a notebook, "
        "run the cell with the class again first."
    )


@DECLARATION_PROBLEMS.problem
def type_variable_constrained(*, variable: str) -> str:
    """A type variable is constrained to a few types, like ``T: (int, str)``.

    A bound says what may arrive, and the variable is then whatever type does arrive.

    To fix it, give the variable a bound, like ``T: int | str``. Or write the union in the signature.

    Args:
        variable: The type variable.

    Example:
        def hand_on[T: (int, str)](value: T) -> T:
            return value


        declaration_refused(lambda: node("hand-on", title="Hand on", description="Hands a value on.")(hand_on))
    """
    return f"the type variable {variable} is constrained to a few types. Give it a bound instead, like T: int | str, or write the union."


@DECLARATION_PROBLEMS.problem
def type_variable_only_in_return(*, variable: str) -> str:
    """A type variable is in the return type and on no input.

    A type variable stands for the type that arrives on an edge, so it has to be on an input. An output whose type
    depends on a constant, not on an edge, gets its type from a ``compute_outputs`` hook.

    To fix it, put the type variable on an input, or use ``compute_outputs``.

    Args:
        variable: The type variable.

    Example:
        def make[T](text: str) -> list[T]:
            return []


        declaration_refused(lambda: node("make", title="Make", description="Makes an empty list.")(make))
    """
    return f"the type variable {variable} is on no input, so no edge can say what it is. Put it on an input, or use compute_outputs."


@DECLARATION_PROBLEMS.problem
def upgrade_missing(*, gone: list[str]) -> str:
    """A node's new version drops an input or output of the version it replaces, and its ``Upgrade`` doesn't say where it
    went.

    A port that is gone on purpose is named in ``dropped_inputs`` or ``dropped_outputs``, so a port left out by
    accident is still caught here.

    To fix it, say where each one went. For an input, use ``upgrade=Upgrade(renamed_inputs={"name": "first"})`` or a
    ``rewrite=``. For an output, use ``renamed_outputs=``, since a rewrite only reads the node's constants and
    defaults. For a port that goes with nothing in its place, use ``dropped_inputs=`` or ``dropped_outputs=``.

    Args:
        gone: The inputs and outputs that are gone.

    Example:
        @node("hello", title="Hello v1", description="Says hello to a person.")
        def hello_v1(name: str) -> str:
            return name


        def hello(first: str) -> str:
            return first


        declaration_refused(lambda: node("hello", title="Hello", description="Says hello to a person.", replaces=hello_v1)(hello))
    """
    return f"the new version drops {comma_separated(gone)}, which the version it replaces has. Say where they went in its Upgrade."


@DECLARATION_PROBLEMS.problem
def upgrade_renames_unknown(*, old: list[str], new: list[str]) -> str:
    """A node's ``Upgrade`` renames or drops a port that the version it replaces doesn't declare, or renames one to a
    port that the new version doesn't declare.

    A rename names an old input or output and its new name, and a drop names an old one. A name that isn't a port,
    such as a typo, moves nothing, so a graph upgraded by it would lose what that port got.

    Only declared ports are checked. A ``compute_added_inputs`` hook adds inputs when a graph is compiled, and a
    ``compute_outputs`` hook gives the outputs then. So a version with one of those hooks has its renames and drops
    of that kind of port left unchecked.

    To fix it, spell each old name as the version it replaces declares it, and each new name as the new version does.

    Args:
        old: The old names in ``renamed_inputs``, ``renamed_outputs``, ``dropped_inputs`` and ``dropped_outputs``
            that the version it replaces doesn't declare.
        new: The new names that the new version doesn't declare.

    Example:
        @node("salute", title="Salute v1", description="Salutes a person.")
        def salute_v1(name: str) -> str:
            return name


        def salute(first: str) -> str:
            return first


        declaration_refused(lambda: node("salute", title="Salute", description="Salutes a person.", replaces=salute_v1, upgrade=Upgrade(renamed_inputs={"nmae": "first"}))(salute))
    """
    return (
        f"the Upgrade names ports that aren't declared: {comma_separated(old)} in the version it replaces, "
        f"{comma_separated(new)} in the new version. Spell each name as its version declares it."
    )


@DECLARATION_PROBLEMS.problem
def upgrade_renames_collide(*, onto: str, old: list[str]) -> str:
    """A node's ``Upgrade`` gives one input of the new version the values of two inputs of the version it replaces.

    Each input of the new version takes what at most one old input got. Say version 1 takes ``a`` and ``b``.
    Renaming ``a`` to ``b`` while ``b`` stays ``b``, or ``a`` and ``b`` both to ``c``, would give that input two
    values, a constant, a graph input or edges from each, so a graph upgraded by it would lose one. Two inputs may
    swap names, since then neither keeps its own. Outputs may be renamed onto one name, since that only moves the
    edges out of each onto it.

    To fix it, rename one of them elsewhere, or rename one and say in ``rewrite`` how the others join it.

    Args:
        onto: The input of the new version.
        old: The inputs of the version it replaces that would all end at ``onto``, sorted: each renamed onto it,
            and ``onto`` itself where the old version has it and the ``Upgrade`` doesn't rename it.

    Example:
        @node("glue", title="Glue v1", description="Glues two texts.")
        def glue_v1(a: str, b: str) -> str:
            return a + b


        def glue(b: str, c: str = "") -> str:
            return b + c


        declaration_refused(lambda: node("glue", title="Glue", description="Glues two texts.", replaces=glue_v1, upgrade=Upgrade(renamed_inputs={"a": "b"}))(glue))
    """
    return (
        f"the Upgrade gives the input '{onto}' what each of the old inputs {comma_separated(old)} got, so a graph "
        "upgraded by it would lose all but one. Rename one of them elsewhere, or join them in a rewrite."
    )


@DECLARATION_PROBLEMS.problem
def upgrade_drops_kept(*, kept: list[str]) -> str:
    """A node's ``Upgrade`` drops a port that the new version keeps, under its own name or a rename.

    A drop says a port of the version it replaces is gone, with nothing in its place, so an upgrade removes what it
    got. A port the ``Upgrade`` also renames isn't gone, and neither is one the new version still declares under
    the same name, unless a rename lands on that name. Dropping one of them would remove its values from a graph for
    no reason. ``Upgrade(renamed_inputs={"a": "b"}, dropped_inputs=("b",))`` is taken: the old ``b`` is gone, and
    ``a`` takes its name.

    To fix it, take each of these names out of ``dropped_inputs`` or ``dropped_outputs``.

    Args:
        kept: The dropped names that the new version declares or the ``Upgrade`` renames.

    Example:
        @node("beckon", title="Beckon v1", description="Beckons a person.")
        def beckon_v1(name: str, hand: str = "left") -> str:
            return name


        def beckon(name: str) -> str:
            return name


        declaration_refused(lambda: node("beckon", title="Beckon", description="Beckons a person.", replaces=beckon_v1, upgrade=Upgrade(dropped_inputs=("name", "hand")))(beckon))
    """
    return f"the Upgrade drops {comma_separated(kept)}, which the new version keeps. Take them out of dropped_inputs and dropped_outputs."


@DECLARATION_PROBLEMS.problem
def upgrade_without_replaces(*, declared_with: str, id: str) -> str:
    """A node has an ``upgrade=`` but no ``replaces=``.

    To fix it, name the version it upgrades from with ``replaces=``.

    Args:
        declared_with: ``@node`` or ``subgraph``.
        id: The node's id.

    Example:
        def hi(first: str) -> str:
            return first


        declaration_refused(lambda: node("hi", title="Hi", description="Says hi to a person.", upgrade=Upgrade(renamed_inputs={"name": "first"}))(hi))
    """
    return f"{declared_with}('{id}') has an upgrade= but no replaces=. Name the version it upgrades from with replaces=."


@DECLARATION_PROBLEMS.problem
def var_keyword_without_hook() -> str:
    """A node takes a ``**`` parameter, and has no ``compute_added_inputs`` hook.

    The ``**`` parameter is where a node takes the inputs that hook adds.

    To fix it, remove the ``**`` parameter, or add the hook with ``compute_added_inputs=``.

    Example:
        def loose(**values: str) -> str:
            return ""


        declaration_refused(lambda: node("loose", title="Loose", description="Hands back an empty text.")(loose))
    """
    return "the node takes a ** parameter, but has no compute_added_inputs hook to fill it. Remove the ** parameter, or add compute_added_inputs=."


@DECLARATION_PROBLEMS.problem
def version_not_after(*, declared_with: str, id: str, version: int, replaced: int) -> str:
    """A node's ``version=`` isn't higher than the version it replaces.

    To fix it, leave ``version=`` out, which makes it one more than the version replaced. Or give a higher number.

    Args:
        declared_with: ``@node`` or ``subgraph``.
        id: The node's id.
        version: The version given.
        replaced: The version it replaces.

    Example:
        @node("greeting", title="Greeting v1", description="Says hello to a person.")
        def greeting_v1(name: str) -> str:
            return name


        def greeting_again(name: str) -> str:
            return name


        declaration_refused(lambda: node("greeting", title="Greeting", description="Says hello to a person.", replaces=greeting_v1, version=1)(greeting_again))
    """
    return f"{declared_with}('{id}') is version {version}, which isn't after version {replaced}, the one it replaces. Leave version= out, or give a number above {replaced}."


@DECLARATION_PROBLEMS.problem
def widget_outside_param() -> str:
    """A widget is written in ``Annotated`` next to the type, instead of on ``Param``.

    Other metadata in ``Annotated`` belongs to pydantic, and is read the way pydantic reads it. A widget there would be
    ignored, and the input would show no control.

    To fix it, put the widget on the input's ``Param``, like ``Annotated[str, Param(widget=Textarea())]``.

    Example:
        from conductor.widgets import Textarea


        def note(text: Annotated[str, Textarea()]) -> str:
            return text


        declaration_refused(lambda: node("note", title="Note", description="Hands a note on.")(note))
    """
    return "the widget is written in Annotated next to the type, where it is ignored. Put it on Param: Annotated[..., Param(widget=...)]."


@DECLARATION_PROBLEMS.problem
def widget_without_json_form(*, widget: str) -> str:
    """A port's widget has a value that can't be written as JSON, so it can't be sent to an editor.

    A widget is sent to an editor as JSON. A widget field typed ``Any`` takes any value, including one pydantic can't
    write as JSON, such as an object of a class of your own. That is caught here, when the node is declared.

    To fix it, give the widget's fields values that can be written as JSON, such as the id of what the control shows.

    Args:
        widget: The widget's class.

    Example:
        from typing import Any, Literal

        from conductor.widgets import Widget


        class Shelf:
            pass


        class ShelfPicker(Widget):
            type: Literal["shelf-picker"] = "shelf-picker"
            shelf: Any = None


        def pick_from_shelf(book: Annotated[str, Param(widget=ShelfPicker(shelf=Shelf()))]) -> str:
            return book


        declaration_refused(lambda: node("pick_from_shelf", title="Pick a book", description="Picks a book from a shelf.")(pick_from_shelf))
    """
    return f"the widget {widget} has a value that can't be written as JSON. Give its fields values that can be."
