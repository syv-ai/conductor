"""Nodes that send a value one way or another: ``control-if``, ``control-switch``, ``control-choose`` and
``control-default``.

``control-if`` and ``control-switch`` send their value down one of several outputs, as ``if`` and ``match`` do in
Python. Their ``cases``, written in the graph, say which outputs there are: one per case, and one more called
``else``. Each output is a branch: its default is ``SKIPPED``. One branch gets the value and the others are skipped,
so the nodes after them are skipped for that call. You can wire several branches into one input. That node then takes
the value from whichever branch has it, so you don't need a node to join the branches again.

``control-if`` has a yes or no per case, and takes the first case whose answer is yes. It doesn't parse a condition.
Another node works out the yes or no, and you wire it in: ``logic-compare``, joined by ``logic-all`` or ``logic-any``
where there are several, or ``logic-not``. ``control-switch`` takes the case that matches the text it gets.

``control-choose`` is no branch. It takes two values and gives one of them, by a yes or no. Wire the same yes or no
into it and into a ``control-if``, and each way gets a value of its own, such as a fixed text per way. To both, a
``None`` isn't yes.

``control-if``, ``control-switch`` and ``control-default`` pass ``value`` on, so it can be anything.
``control-default`` only checks whether it is ``None``. Its type is a type variable, and the outputs take the type of
what arrives at it. Wire in an ``int`` from ``text-length`` and the outputs are ``int`` too.
"""

from collections import Counter
from collections.abc import Sequence
from typing import Annotated, Any, NotRequired, TypedDict

from conductor import SKIPPED, Name, NodeError, NodeRegistry, Param, Policy, ProblemCatalogue
from pydantic import ConfigDict, TypeAdapter, ValidationError, with_config

registry = NodeRegistry(category="control")

#: The kinds of problem the nodes that send a value one way or another fail with.
PROBLEMS = ProblemCatalogue()

#: The output that gets the value when no case does.
_ELSE = "else"

#: Checks a name as conductor checks every name in a graph record.
_NAME: TypeAdapter[str] = TypeAdapter(Name)

#: Where a text that can't be a case's name goes, for the messages that refuse one. It holds for both nodes with cases.
_WHERE_TEXT_GOES = "The text a person reads goes in its 'title', and the text a case of 'control-switch' matches in its 'equals'."


@PROBLEMS.problem
def case_name_invalid(*, case: str, separators: str) -> str:
    """A case of ``control-if`` or ``control-switch`` has a name no port can have.

    A case's name is the name of its output, and on ``control-if`` of its input too. Edges are written with that name,
    so it isn't empty and has no ``.``, ``/``, ``@`` or ``~``.

    It is found when the graph is compiled, as a ``compute_hook_failed`` with this type as its ``ctx.error`` and its
    ``ctx`` as ``ctx.error_ctx``.

    To fix it, give the case a name such as ``large``, and put the text a person reads, such as "More than 1.5 million", in
    its ``title``. On ``control-switch``, put the text the case matches, such as ``3.5``, in its ``equals``.

    Args:
        case: The name.
        separators: The characters no name can have, as a text for a message.
    """
    return (
        f"A case can't be named '{case}'. A name can't be empty, and can't contain any of {separators}. Give the "
        f"case a short name. {_WHERE_TEXT_GOES}"
    )


@PROBLEMS.problem
def case_name_taken(*, case: str) -> str:
    """A case of ``control-if`` or ``control-switch`` has a name the node uses itself.

    A case's name is the name of its output, and on ``control-if`` of its input too. So no case can be called
    ``else``, the output for a value no case takes. On ``control-if`` none can be called ``value`` or ``cases``
    either, since those are inputs of the node.

    It is found when the graph is compiled, as a ``compute_hook_failed`` with this type as its ``ctx.error`` and its
    ``ctx`` as ``ctx.error_ctx``.

    To fix it, give the case another name. Its ``title`` can be any text, and so can its ``equals`` on
    ``control-switch``.

    Args:
        case: The name.
    """
    return (
        f"A case can't be named '{case}', since the node uses that name itself. Give the case another name. "
        f"{_WHERE_TEXT_GOES}"
    )


@PROBLEMS.problem
def case_given_twice(*, case: str) -> str:
    """Two of the ``cases`` of ``control-if`` or ``control-switch`` have one name, and each case is one output.

    It is found when the graph is compiled, as a ``compute_hook_failed`` with this type as its ``ctx.error`` and its
    ``ctx`` as ``ctx.error_ctx``.

    To fix it, give each case a name of its own.

    Args:
        case: The first name, in the order of ``cases``, that is given twice.
    """
    return f"Two cases are named '{case}'. Give each case a name of its own."


@PROBLEMS.problem
def case_text_given_twice(*, text: str) -> str:
    """Two of the ``cases`` of ``control-switch`` match one text, so the second would never be taken.

    A case matches its ``equals``, or its ``name`` when it has none. So the ``equals`` of one case can't be the name
    of another that has none.

    It is found when the graph is compiled, as a ``compute_hook_failed`` with this type as its ``ctx.error`` and its
    ``ctx`` as ``ctx.error_ctx``.

    To fix it, give each case a text of its own to match.

    Args:
        text: The first text, in the order of ``cases``, that two of them match.
    """
    return (
        f"Two cases match the text '{text}'. A case matches its 'equals', or its name when it has none. Give each "
        "case a text of its own."
    )


#: A character Python doesn't strip, since conductor takes a title that strips to nothing for blank. ``\S`` alone lets
#: through the four separators that Python strips and a pattern doesn't count as space.
_NOT_BLANK = r"[^\s\x1c-\x1f]"


@with_config(ConfigDict(extra="forbid"))
class Case(TypedDict):
    """One case of ``control-if``, such as ``{"name": "large", "title": "More than 1.5 million"}``.

    Its ``name`` is a key, like a node's id, that edges are wired to. Its ``title`` is what a person sees, and what you
    reword.

    Attributes:
        name: The name of the case's input and output. A graph whose case is renamed has to be wired again. Like any name in a
            graph record, it isn't empty and has no ``.``, ``/``, ``@`` or ``~``.
        title: The title of each port the case names. It can be any text that isn't blank, and rewording it breaks no
            edge.
    """

    name: str
    title: NotRequired[Annotated[str, Param(pattern=_NOT_BLANK)]]


@with_config(ConfigDict(extra="forbid"))
class SwitchCase(Case):
    """One case of ``control-switch``, such as ``{"name": "v3_5", "equals": "3.5"}``.

    Its ``name`` is a key, like a node's id, that edges are wired to. Its ``title`` is what a person sees, and what you
    reword. Its ``equals`` is the text it matches.

    Attributes:
        name: The name of the case's output. Like any name in a graph record, it isn't empty and has no ``.``, ``/``,
            ``@`` or ``~``.
        title: The title of that output. It can be any text that isn't blank.
        equals: The text that takes this case. It can be any text, also one that can't be a name, such as ``3.5`` or
            ``else``. Without it, the case matches its ``name``.
    """

    equals: NotRequired[str]


def _by_name(cases: Sequence[Case], *taken: str) -> dict[str, Param]:
    """Returns the ``Param`` with the title of each of ``cases``, by the case's name.

    This is the one rule for the names of cases, for both nodes that have them.

    Args:
        cases: The cases, as the graph gives them.
        taken: The names the node uses itself beside ``else``, which no case can have.

    Raises:
        NodeError: ``case_name_invalid`` if a case's name is no name a port can have. ``case_name_taken`` if a case is
            called ``else`` or one of ``taken``. ``case_given_twice`` if two cases have one name.
    """
    for name, count in Counter(case["name"] for case in cases).items():
        try:
            _NAME.validate_python(name)
        except ValidationError as invalid:
            said = invalid.errors()[0]["ctx"]
            raise NodeError.from_problem(
                case_name_invalid(case=said["text"], separators=said["separators"])
            ) from None
        if name in (_ELSE, *taken):
            raise NodeError.from_problem(case_name_taken(case=name))
        if count > 1:
            raise NodeError.from_problem(case_given_twice(case=name))
    return {case["name"]: Param(title=case.get("title")) for case in cases}


def _conditions(cases: list[Case]) -> dict[str, Any]:
    """Works out the inputs ``control-if`` gets beside ``value`` and ``cases``: a yes or no for each case, by its name.

    Each takes ``None`` too, so a missing answer doesn't keep the node from being called.

    Raises:
        NodeError: As ``_by_name`` does. ``value`` and ``cases`` are taken, since the node has those inputs already.
    """
    return {
        name: Annotated[
            bool | None,
            param,
            Param(
                description="Yes sends the value this way, unless an earlier case is yes. A missing answer counts as no."
            ),
        ]
        for name, param in _by_name(cases, "value", "cases").items()
    }


def _ways(value: type, cases: Sequence[Case]) -> dict[str, Any]:
    """Works out the outputs of ``control-if`` and ``control-switch``: one for each case, and one more called ``else``.

    Conductor calls this when the graph is compiled. With the cases ``invoice`` and ``receipt``, the outputs are
    ``invoice``, ``receipt`` and ``else``. Each has the type of what is wired to ``value``, and the default
    ``SKIPPED``, which makes it a branch. Only one of them gets the value on a call.

    Raises:
        NodeError: As ``_by_name`` does.
    """
    ways = {name: (Annotated[value, param], SKIPPED) for name, param in _by_name(cases).items()}
    return {**ways, _ELSE: (value, SKIPPED)}


def _text(case: SwitchCase) -> str:
    """Returns the text ``case`` matches: its ``equals``, or its ``name`` when it has none."""
    return case.get("equals", case["name"])


def _switch_ways(value: type, cases: list[SwitchCase]) -> dict[str, Any]:
    """Works out the outputs of ``control-switch``, as ``_ways`` does, and checks that no two cases match one text.

    Raises:
        NodeError: As ``_by_name`` does, and ``case_text_given_twice`` if two cases match one text.
    """
    ways = _ways(value, cases)
    for text, count in Counter(_text(case) for case in cases).items():
        if count > 1:
            raise NodeError.from_problem(case_text_given_twice(text=text))
    return ways


def _sent(value: object, taken: str, cases: Sequence[Case]) -> dict[str, Any]:
    """Returns the outputs of a call that sends ``value`` down ``taken``: ``value`` there, and ``SKIPPED`` elsewhere."""
    names = [*(case["name"] for case in cases), _ELSE]
    return {name: value if name == taken else SKIPPED for name in names}


@registry.node(
    "control-if",
    title="If / else if / else",
    description="Sends the value down the way of the first case that is yes, or down 'else' when none is.",
    compute_added_inputs=_conditions,
    compute_outputs=_ways,
    policy=Policy(costs_nothing=True),
)
def if_[T](
    value: Annotated[T, Param(description="What to send on. It can be anything.")],
    cases: Annotated[
        list[Case],
        Param(
            min_length=1,
            description="The ways the value can go, tried in this order. The name of a case adds a yes-or-no input and an output, and its title is what people see. Left out, there is one case, 'then'.",
        ),
    ] = [{"name": "then"}],
    **conditions: bool | None,
) -> dict[str, Any]:
    """Sends ``value`` to the output of the first of ``cases`` whose condition is true, or to ``else`` when none is.

    ``cases`` decides which ports the node has, so it must be a constant written in the graph. Each case is a yes-or-no
    input and an output, both by the case's name. With nothing said there is one case, ``then``, so the node is a plain
    if/else: the input ``then``, and the outputs ``then`` and ``else``.

    A case's name is a key, like a node's id, that edges are wired to. Its title is what a person sees, and what you
    reword.

    No condition has a default, so a graph must wire each one or give it a value. One that doesn't is
    ``input_has_no_value`` when it is compiled.

    A condition that is ``None`` isn't yes, so the next case is tried, and ``else`` gets ``value`` when none is yes.
    ``logic-not``, ``logic-all`` and ``logic-any`` give ``None`` when they get one, so that goes to ``else`` too. A
    condition from a branch not taken skips the node, as it skips any node.
    """
    holds = (case["name"] for case in cases if conditions[case["name"]])
    return _sent(value, next(holds, _ELSE), cases)


@registry.node(
    "control-switch",
    title="Switch",
    description="Sends the value down the way of the case that matches, or down 'else' when none does.",
    compute_outputs=_switch_ways,
    policy=Policy(costs_nothing=True),
)
def switch[T](
    value: Annotated[T, Param(description="What to send on. It can be anything.")],
    case: Annotated[
        str,
        Param(
            description="The text that says which way to go. It must match a case exactly, capital letters and spaces too."
        ),
    ],
    cases: Annotated[
        list[SwitchCase],
        Param(
            min_length=1,
            description="The ways the value can go. The name of a case adds an output, and is the text it matches unless you give another as 'equals'. Its title is what people see.",
        ),
    ],
) -> dict[str, Any]:
    """Sends ``value`` to the output of the one of ``cases`` that matches ``case``, or to ``else`` when none does.

    ``cases`` decides which outputs the node has, so it must be a constant written in the graph. Each case matches its
    ``name``, or its ``equals`` when it has one: ``{"name": "v3_5", "equals": "3.5"}`` takes the text ``3.5`` and not
    ``v3_5``. The match is exact, and a case's title is never matched. To ignore upper and lower case, put
    ``text-lowercase`` in front.
    """
    names = {_text(known): known["name"] for known in cases}
    return _sent(value, names.get(case, _ELSE), cases)


@registry.node(
    "control-choose",
    title="Choose",
    description="Gives the first value when the switch is on, and the second when it is off.",
    policy=Policy(costs_nothing=True),
)
def choose[T](
    when: Annotated[bool | None, Param(description="The switch. A missing answer counts as off.")],
    then: Annotated[T, Param(description="The value to give when the switch is on.")],
    otherwise: Annotated[T, Param(description="The value to give when the switch is off.")],
) -> Annotated[T, Param(title="Chosen")]:
    """Returns ``then`` when ``when`` is true, and ``otherwise`` when it is false or ``None``.

    Both values are inputs, and both must have a value, so a branch not taken on either one skips the node. That
    makes it no branch: wire the outputs of a ``control-if`` into it and it is always skipped. Give it values from
    before the ``control-if`` instead, such as a fixed text for each way.

    A ``None`` isn't yes, as for ``control-if``. So wired from one answer, this node gives ``otherwise`` whenever a
    plain ``control-if`` takes ``else``. When ``when`` is from a branch not taken, the node is skipped.
    """
    return then if when else otherwise


@registry.node(
    "control-default",
    title="Default",
    description="Gives the value, or the fallback when the value is missing.",
    policy=Policy(costs_nothing=True),
)
def default[T](
    value: Annotated[
        T | None,
        Param(
            description="The value to give when there is one. An empty text and 0 are values too."
        ),
    ],
    fallback: Annotated[T, Param(description="What to give when the value is missing.")],
) -> T:
    """Returns ``value``, or ``fallback`` when ``value`` is ``None``.

    When ``value`` is ``None``, the nodes after it get ``fallback``. If ``value`` comes from a skipped branch, this
    node is skipped like any other, and so are the nodes after it. ``fallback`` can be a constant. Wire
    it from another node instead, and you get the first of two values that isn't ``None``.
    """
    return fallback if value is None else value
