"""The problems a refused call raises, in its ``InvalidCallError``.

This is the "Refused calls" section of the problems page. A call such as ``graph.run`` or ``run.with_answers`` checks
what it is given before it does anything. If something is wrong, it raises ``InvalidCallError`` with these problems,
and nothing changes.

Code that reports one imports this module and calls the kind, like
``call_problems.missing_input("inputs", name, name=name)``.
"""

from __future__ import annotations

from typing import Any

from conductor._internal.base import SEPARATORS
from conductor._internal.utils import comma_separated

from .type import ProblemCatalogue

#: This module's section of the problems page, with its kinds.
CALL_PROBLEMS = ProblemCatalogue(
    "Refused calls",
    "A call raises these as `InvalidCallError` when it is given something it can't act on. That is `graph.run`, "
    "`run.with_answers`, `Run.from_json`, `make_graph` and the like, and `error.problems` lists them. `loc` says what "
    'in the call is wrong. It can be an argument (`("timeout",)`), a name inside one (`("inputs", "text")`), the '
    'steps to the fault in a graph record or a saved run (`("record", "nodes", "u", "node")`), or the node the '
    'problem is about, with the parameter that is wrong (`("approve",)`, `("who", "ctx")`).',
)


@CALL_PROBLEMS.problem
def answer_given_twice(*loc: str | int, waiting_id: str) -> str:
    """One ``run.with_answers`` answers the same call twice, under two waiting ids that name it.

    A call can be named by its whole waiting id or by the id without its ``~`` part, so a mapping of answers can
    name one call twice. Neither answer is taken, since it isn't clear which one is meant.

    To fix it, give the call one answer.

    Args:
        loc: The node and the item indexes of the call.
        waiting_id: The second waiting id that names the call.

    Example:
        waiting = Graph.compile(make_graph(approve), registry).run({"amount": 5000})
        refused(lambda: waiting.with_answers({waiting.waiting[0].id: True, "approve": False}))
    """
    return f"The call '{waiting_id}' names is answered twice in one run.with_answers. Give it one answer."


@CALL_PROBLEMS.problem
def answer_stale(
    *loc: str | int, waiting_id: str, current: str, moved_to: str | None = None
) -> str:
    """An answer, or a decline with ``run.with_decline``, gives a waiting id that is out of date.

    A waiting id ends in a fingerprint of the call's inputs and of the node's code. So the call waits under a new id
    when a run made by ``run.again`` or ``run.with_inputs`` gives it other inputs, and when the node's code changed
    since the id was written, as after a deploy, even when the question reads the same.

    To fix it, answer or decline the question that is waiting now. ``ctx.current`` is its id, and ``run.waiting``
    lists it.

    Args:
        loc: The node and the item indexes of the call the answer is for.
        waiting_id: The waiting id the answer was given for.
        current: The waiting id of the question that waits in its place.
        moved_to: The waiting id the same question has now, if it waits for another call of the node. That happens
            when a change of inputs gave its item another index.

    Example:
        asked = Graph.compile(make_graph(approve), registry).run({"amount": 5000})
        asked_again = asked.again({"amount": 5500})
        refused(lambda: asked_again.with_answers(asked.waiting[0].id, True))
    """
    return (
        f"The call '{waiting_id}' names now waits under '{current}', since its inputs or its node's code changed "
        "after that id was written. Use that id instead."
    )


@CALL_PROBLEMS.problem
def cannot_move_to_version(
    *loc: str | int, node: str, version: int, target: int, versions: list[int]
) -> str:
    """``registry.upgrade`` is asked to move a node to a version it can't reach from the version it is at.

    To fix it, ask for a version in ``ctx.versions``, or leave ``to`` out to get the newest.

    Args:
        loc: The node.
        node: The id of its node definition.
        version: The version the node is at.
        target: The version asked for.
        versions: The versions of the node definition.

    Example:
        refused(lambda: registry.upgrade(make_graph(upper), "upper", to=3))
    """
    return f"'{node}' can't move from version {version} to version {target}. Its versions are {comma_separated(versions)}."


@CALL_PROBLEMS.problem
def cannot_move_to_version_rewrite_failed(
    *loc: str | int,
    node: str,
    version: int,
    target: int,
    reason: str,
    error: str,
    error_ctx: dict[str, Any] | None = None,
) -> str:
    """``registry.upgrade`` ran the ``rewrite`` of a version's ``Upgrade``, and it raised a ``NodeError``.

    A ``NodeError`` keeps its message, since the node's developer wrote it for people. ``ctx.error`` is its ``code``
    and ``ctx.error_ctx`` its ``ctx``. A rewrite that raises any other exception is
    ``cannot_move_to_version_raised``, and one that returns no dict of input names is
    ``cannot_move_to_version_rewrite_returned_invalid``.

    ``ctx.version`` and ``ctx.target`` are the step whose rewrite failed. On a move over several versions, that may
    be a later step than the first.

    To fix it, follow the ``NodeError``'s message, or fix that version's ``Upgrade``. In the example, the rewrite
    refuses a full name.

    Args:
        loc: The node.
        node: The id of its node definition.
        version: The version the step moves from.
        target: The version the step moves to.
        reason: The ``NodeError``'s message.
        error: The ``code`` of the rewrite's ``NodeError``.
        error_ctx: The ``ctx`` of the rewrite's ``NodeError``, if it has one.

    Example:
        @node("wave", title="Wave", description="Waves at a person.")
        def wave_v1(name: str) -> str:
            return f"Hello {name}"


        def first_name(values: dict) -> dict:
            if " " in values["name"]:
                raise NodeError("A full name can't be moved to a first name.", code="full_name")
            return {"first": values["name"]}


        @node("wave", title="Wave", description="Waves at a person.", replaces=wave_v1, upgrade=Upgrade(rewrite=first_name))
        def wave(first: str) -> str:
            return f"Hello {first}"


        waving = NodeRegistry()
        waving.add(wave)
        refused(lambda: waving.upgrade(make_graph(wave_v1, constants={"wave.name": "Ada Lovelace"}), "wave"))
    """
    return (
        f"'{node}' can't move from version {version} to version {target}."
        f" The rewrite of its Upgrade failed: {reason.rstrip('.')}."
    )


@CALL_PROBLEMS.problem
def cannot_move_to_version_rewrite_returned_invalid(
    *loc: str | int,
    node: str,
    version: int,
    target: int,
    reason: str,
    errors: list[dict[str, Any]],
) -> str:
    """``registry.upgrade`` ran the ``rewrite`` of a version's ``Upgrade``, and it returned no dict of input names.

    A rewrite returns the node's constants as a dict whose keys are input names. Anything
    else, such as ``None`` when it forgets its ``return``, is refused. ``ctx.errors`` has pydantic's error, with
    ``loc`` ``[]``: ``dict_type`` for no dict, ``string_type`` for a key that isn't text. A rewrite that raises is
    ``cannot_move_to_version_rewrite_failed`` or ``cannot_move_to_version_raised``.

    ``ctx.version`` and ``ctx.target`` are the step whose rewrite returned it. On a move over several versions, that
    may be a later step than the first.

    To fix it, make that version's ``Upgrade`` return a dict of input names to values. In the example, the rewrite
    returns a list of pairs.

    Args:
        loc: The node.
        node: The id of its node definition.
        version: The version the step moves from.
        target: The version the step moves to.
        reason: What is wrong with what the rewrite returned.
        errors: pydantic's error, with its ``type``, ``loc``, ``msg`` and maybe ``ctx``.

    Example:
        @node("nod", title="Nod", description="Nods at a person.")
        def nod_v1(name: str) -> str:
            return f"Nod {name}"


        def as_pairs(values: dict) -> dict:
            return [("first", values["name"])]  # type: ignore[return-value]


        @node("nod", title="Nod", description="Nods at a person.", replaces=nod_v1, upgrade=Upgrade(rewrite=as_pairs))
        def nod(first: str) -> str:
            return f"Nod {first}"


        nodding = NodeRegistry()
        nodding.add(nod)
        refused(lambda: nodding.upgrade(make_graph(nod_v1, constants={"nod.name": "Ada"}), "nod"))
    """
    return (
        f"'{node}' can't move from version {version} to version {target}."
        f" The rewrite of its Upgrade returned {reason.rstrip('.')}. Return a dict of input names to values."
    )


@CALL_PROBLEMS.problem
def cannot_move_to_version_raised(
    *loc: str | int, node: str, version: int, target: int, error: str
) -> str:
    """``registry.upgrade`` ran the ``rewrite`` of a version's ``Upgrade``, and it raised an exception that isn't a ``NodeError``.

    The rewrite is the node author's code. The exception's text might quote a value, so the text and the traceback
    go to the ``conductor`` logger, and ``ctx.error`` only has the exception's class name. ``ctx.version`` and
    ``ctx.target`` are the step whose rewrite raised. On a move over several versions, that may be a later step than
    the first.

    To fix it, fix that version's ``Upgrade``, so its rewrite takes every value a graph saved with the older version
    can have.

    Args:
        loc: The node.
        node: The id of its node definition.
        version: The version the step moves from.
        target: The version the step moves to.
        error: The exception's class name.

    Example:
        @node("farewell", title="Farewell", description="Says goodbye to a person.")
        def farewell_v1(name: str) -> str:
            return f"Bye {name}"


        def split_rewrite(values: dict) -> dict:
            raise KeyError("first")


        @node("farewell", title="Farewell", description="Says goodbye to a person.", replaces=farewell_v1, upgrade=Upgrade(rewrite=split_rewrite))
        def farewell(first: str) -> str:
            return f"Bye {first}"


        upgrading = NodeRegistry()
        upgrading.add(farewell)
        refused(lambda: upgrading.upgrade(make_graph(farewell_v1, constants={"farewell.name": "Ada"}), "farewell"))
    """
    return (
        f"'{node}' can't move from version {version} to version {target}. The rewrite of its Upgrade raised {error},"
        " and the conductor log has the details."
    )


@CALL_PROBLEMS.problem
def context_missing(*loc: str | int, parameter: str, needs: str) -> str:
    """A node takes the run's context, and the call that starts or resumes the run gives no ``context``.

    A run never saves its context, so every call that goes on with the run must pass it again. Every node that takes
    the context gets this problem.

    To fix it, pass the object on each such call: ``graph.run(context=HostContext(...))``, ``run.resume(context=...)``
    and ``run.stream(context=...)``.

    Args:
        loc: The node's path, then its ``Context`` parameter.
        parameter: The node's ``Context`` parameter, which is its first.
        needs: The name of the class inside ``Context[...]``.

    Example:
        refused(lambda: Graph.compile(make_graph(who), registry).run())
    """
    return f"The node takes the run's context as '{parameter}', of class {needs}, but the call gave no context. Pass context= on every call that starts or resumes the run."


@CALL_PROBLEMS.problem
def invalid_answer(
    *loc: str | int,
    waiting_id: str,
    reason: str,
    errors: list[dict[str, Any]],
    column: str | None = None,
) -> str:
    """An answer as a whole is wrong: it isn't a value of the type its one question takes, or doesn't fit the several
    questions the call asked.

    Answers are checked the way their JSON would be, so a yes or no is ``true``, not ``"yes"``. An answer to several
    questions is wrong as a whole when it is no mapping, or answers two branches. A fault in the answer to one of
    several questions is ``invalid_answer_to_question``, ``missing_answer`` or ``unknown_question``, and every fault is
    reported at once. ``ctx.errors`` has each
    fault with pydantic's code or conductor's, such as ``bool_type``, ``not_a_choice``, ``dict_type`` for no mapping
    or ``several_branches_given``, and a ``loc`` inside the value.

    To fix it, answer one question with a value of its type, and several with a mapping by output name.

    Args:
        loc: The node and the item indexes of the call the answer is for.
        waiting_id: The waiting id the answer was given for.
        reason: What is wrong with the answer: the first error's message.
        errors: Every fault, each with its ``type``, ``loc``, ``msg`` and maybe ``ctx``, none quoting the answer.
        column: For a table, the column of the first value refused.

    Example:
        waiting = Graph.compile(make_graph(approve), registry).run({"amount": 5000})
        refused(lambda: waiting.with_answers(waiting.waiting[0].id, "yes"))
    """
    return f"That isn't a valid answer: {reason.rstrip('.')}."


@CALL_PROBLEMS.problem
def invalid_answer_to_question(
    *loc: str | int,
    waiting_id: str,
    question: str,
    reason: str,
    errors: list[dict[str, Any]],
    column: str | None = None,
) -> str:
    """The answer to one question of a node that asks several isn't one it takes.

    A node of several outputs asks one question per output, and is answered with a mapping by output name. There is
    one problem per question that is wrong. ``ctx.errors`` has each fault in it with pydantic's code or conductor's,
    such as ``bool_type``, ``not_a_choice``, or ``skipped_not_a_branch`` for ``SKIPPED`` on an output that isn't a
    branch, and a ``loc`` inside the question's value. A question left out is ``missing_answer``, and a name that isn't
    a question is ``unknown_question``. A fault in the answer as a whole is ``invalid_answer``.

    To fix it, answer the question with a value of its type. In the example, ``hours`` takes a number.

    Args:
        loc: The node and the item indexes of the call the answer is for.
        waiting_id: The waiting id the answer was given for.
        question: The question that is wrong: the output's name.
        reason: What is wrong with the answer to it: the first error's message.
        errors: Every fault in it, each with its ``type``, ``loc``, ``msg`` and maybe ``ctx``, none quoting the
            answer.
        column: For a table, the column of the first value refused.

    Example:
        @dataclass(frozen=True)
        class Plan:
            hours: int
            note: str


        @registry.node("plan", title="Plan", description="Asks a person to plan a task.", asks=True)
        def plan(task: str) -> Plan:
            raise Ask(f"How long does {task} take?")


        planning = Graph.compile(make_graph(plan), registry).run({"task": "painting"})
        refused(lambda: planning.with_answers("plan", {"hours": "two", "note": "Ida paints"}))
    """
    return f"That isn't a valid answer to '{question}': {reason.rstrip('.')}."


@CALL_PROBLEMS.problem
def invalid_context(*loc: str | int, expected: str, got: str) -> str:
    """A call gives ``context`` an object that isn't an instance of the class the registry names.

    To fix it, pass an instance of the registry's ``context_type``, or of a subclass of it.

    Args:
        loc: ``"context"``.
        expected: The name of the registry's class.
        got: The name of the class of the object given.

    Example:
        refused(lambda: Graph.compile(make_graph(who), registry).run(context=Caller("Ida")))  # type: ignore[arg-type]
    """
    return f"The context given is of class {got}, but the registry's context class is {expected}. Pass an instance of {expected}."


@CALL_PROBLEMS.problem
def invalid_context_no_context_type(*loc: str | int, got: str) -> str:
    """A call gives ``context`` to a run of a graph whose registry names no ``context_type``.

    To fix it, pass no context. Or name the class on the registry, like ``NodeRegistry(context_type=HostContext)``.

    Args:
        loc: ``"context"``.
        got: The name of the class of the object given.

    Example:
        plain = NodeRegistry()
        plain.add(upper)
        refused(lambda: Graph.compile(make_graph(upper), plain).run({"text": "a"}, context=Caller("Ida")))  # type: ignore[arg-type]
    """
    return f"The context given is of class {got}, but this graph's registry takes no context. Pass no context, or name its class with NodeRegistry(context_type=...)."


@CALL_PROBLEMS.problem
def invalid_input(
    *loc: str | int,
    name: str,
    reason: str,
    errors: list[dict[str, Any]],
    column: str | None = None,
) -> str:
    """A call gives a graph input a value its type doesn't take.

    Inputs are checked the way their JSON would be, as answers are, so a number is ``3``, not ``"3"``. A value JSON
    can't write, or with a set in it, is refused too. ``ctx.reason`` and ``ctx.errors`` say what was refused, just as
    they do for ``invalid_value``.

    To fix it, give a value of the input's type. ``graph.inputs[name].json_schema`` is the input's schema, with its
    limits.

    Args:
        loc: ``"inputs"`` and the input's name.
        name: The input's name.
        reason: Why the value is refused, without quoting it.
        errors: pydantic's list of what it refused, without the value.
        column: For a table, the column of the first value refused.

    Example:
        refused(lambda: Graph.compile(make_graph(count), registry).run({"n": "many"}))
    """
    return f"The value given for '{name}' isn't valid: {reason.rstrip('.')}. Give a value of the input's type."


@CALL_PROBLEMS.problem
def invalid_input_list_for_one_value(*loc: str | int, name: str, expected: str, length: int) -> str:
    """A call gives a list to a graph input that doesn't take a list.

    A graph only loops over a ``Series``: one a node returns, or a graph input of that type. So a list given to an input
    of one value is refused.

    To fix it, give one value, or make the graph input a ``Series``, which takes a list and refuses a single value: say
    so in the graph record, as in ``{"text": {"type": "Series[str]"}}``. Or give the list to a node that returns it as a
    ``Series``.

    Args:
        loc: ``"inputs"`` and the input's name.
        name: The input's name.
        expected: The type the input takes.
        length: How many items the list has.

    Example:
        refused(lambda: Graph.compile(make_graph(upper), registry).run({"text": ["a", "b"]}))
    """
    return (
        f"'{name}' takes one {expected}, but it was given a list of {length}. A graph only loops over a "
        "Series. Give one value, or say in the graph record that the graph input is a Series."
    )


@CALL_PROBLEMS.problem
def invalid_limit(limit: str, /, *, expected: str, errors: list[dict[str, Any]]) -> str:
    """A call gives a limit or a stop event a value it doesn't take.

    ``max_items`` is a whole number of at least 1. ``timeout`` is a finite number of seconds above 0, and
    ``checkpoint_every`` one of 0 or more: 0 asks for a checkpoint after every outcome recorded. ``cancel`` and
    ``hand_back`` are each an ``asyncio.Event`` or a ``threading.Event``. A yes or no is none of these.
    ``ctx.errors`` has pydantic's error, such as ``greater_than_equal`` for ``max_items=0``, ``finite_number`` for
    ``timeout=float("inf")`` or ``is_instance_of`` for ``cancel=True``, without the value.

    To fix it, give a value ``ctx.expected`` allows. Or leave it out: no limit on items or time, no checkpoints, or no
    event.

    Args:
        limit: ``max_items``, ``timeout``, ``checkpoint_every``, ``cancel`` or ``hand_back``.
        expected: What the limit takes, written as code, so it reads the same in every language: ``int >= 1``,
            ``0 < float < inf`` or ``0 <= float < inf`` for seconds, or ``asyncio.Event | threading.Event``.
        errors: What pydantic refused, each with its ``type``, ``loc``, ``msg`` and maybe ``ctx``, none quoting the
            value.

    Example:
        refused(lambda: Graph.compile(make_graph(upper), registry).run({"text": "a"}, max_items=0))
        refused(lambda: Graph.compile(make_graph(upper), registry).run({"text": "a"}, timeout=0))
    """
    return f"{limit} takes {expected}. Give it such a value, or leave it out if the run needs none."


@CALL_PROBLEMS.problem
def invalid_record(*loc: str | int, where: str, reason: str, errors: list[dict[str, Any]]) -> str:
    """What was given as a graph record isn't one, because its JSON doesn't have a graph record's shape.

    A graph record of the right shape is always compiled, however unfinished it is. What is wrong with it then goes in
    ``graph.problems``. This problem is only for JSON that isn't shaped like a record at all. In the example, the node
    says ``type`` where a graph record says ``node``.

    A record conductor wrote from what Python code gave it has a code of its own:
    ``invalid_record_from_make_graph`` or ``invalid_record_from_upgrade``.

    To fix it, fix the JSON. ``ctx.where`` says where it stops being a graph record. There is one problem per fault,
    and its ``ctx.errors`` has the fault's error, with ``loc`` ``[]``: pydantic's, such as ``extra_forbidden``, or
    conductor's own, such as ``json_invalid`` for text that isn't JSON or ``repeated_key`` for a key written twice.

    Args:
        loc: ``"record"`` and the steps to the fault inside the graph record.
        where: The same steps as one text, joined by dots, or ``record`` for the graph record as a whole.
        reason: What is wrong there.
        errors: The fault's error, with its ``type``, ``loc``, ``msg`` and maybe ``ctx``.

    Example:
        refused(lambda: Graph.compile('{"nodes": {"u": {"type": "upper"}}}', registry))
    """
    return f"This isn't a valid graph record. At '{where}': {reason.rstrip('.')}. Fix the record's JSON."


@CALL_PROBLEMS.problem
def invalid_record_from_make_graph(
    *loc: str | int, where: str, reason: str, errors: list[dict[str, Any]]
) -> str:
    """``make_graph``'s arguments would write something a graph record can't hold.

    For example, one edge is given twice, one id is given to two nodes, or a graph output names a field of an output.
    The fix is in the call, not in any JSON, which is why it isn't ``invalid_record``.

    To fix it, change the argument that wrote what ``ctx.where`` names. In the example, the same edge is given twice.

    Args:
        loc: ``"record"`` and the steps to the fault inside the graph record.
        where: The same steps as one text, joined by dots.
        reason: What is wrong there.
        errors: The fault's error, with its ``type``, ``loc``, ``msg`` and maybe ``ctx``.

    Example:
        refused(lambda: make_graph(
            ("a", upper), ("b", upper), edges=[("a.result", "b.text"), ("a.result", "b.text")],
        ))
    """
    return f"make_graph's arguments don't make a valid graph record. At '{where}': {reason.rstrip('.')}. Fix make_graph's arguments."


@CALL_PROBLEMS.problem
def invalid_record_from_upgrade(
    *loc: str | int,
    node: str,
    version: int,
    target: int,
    where: str,
    reason: str,
    errors: list[dict[str, Any]],
) -> str:
    """``registry.upgrade`` ran a version's ``Upgrade``, and what it wrote isn't a valid graph record.

    For example, a ``rewrite`` returns a value for an input that edges lead into, or that takes a graph input. That
    input would get two things. The record that was given is valid, so the mistake is the node author's.

    ``ctx.version`` and ``ctx.target`` are the step that wrote it. On a move over several versions, that may be a
    later step than the first.

    To fix it, fix that version's ``Upgrade``. In the example, the rewrite gives a value to ``name``, which takes a
    graph input.

    Args:
        loc: ``"record"`` and the steps to the fault inside the graph record.
        node: The id of the node definition the ``Upgrade`` is of.
        version: The version the step moves from.
        target: The version the step moves to.
        where: The same steps as ``loc``'s inside the record, as one text, joined by dots.
        reason: What is wrong there.
        errors: The fault's error, with its ``type``, ``loc``, ``msg`` and maybe ``ctx``.

    Example:
        @node("bow", title="Bow", description="Bows to a person.")
        def bow_v1(name: str) -> str:
            return f"Bow to {name}"


        def always_ada(values: dict) -> dict:
            return {"name": "Ada"}


        @node("bow", title="Bow", description="Bows to a person.", replaces=bow_v1, upgrade=Upgrade(rewrite=always_ada))
        def bow(name: str) -> str:
            return f"A deep bow to {name}"


        bowing = NodeRegistry()
        bowing.add(bow)
        refused(lambda: bowing.upgrade(make_graph(bow_v1), "bow"))
    """
    return (
        f"The Upgrade of '{node}' from version {version} to version {target} doesn't write a valid graph record. "
        f"At '{where}': {reason.rstrip('.')}. Fix that Upgrade."
    )


@CALL_PROBLEMS.problem
def missing_answer(*loc: str | int, waiting_id: str, question: str) -> str:
    """An answer to a node that asks several questions leaves out one that has to be answered.

    A question may be left out when it isn't ``required``: it has a default, or it is a branch, which is then skipped.
    ``run.waiting`` says so for each question.

    To fix it, answer the question too. In the example, ``note`` has no default.

    Args:
        loc: The node and the item indexes of the call the answer is for.
        waiting_id: The waiting id the answer was given for.
        question: The question left out: the output's name.

    Example:
        @dataclass(frozen=True)
        class Report:
            hours: int
            note: str


        @registry.node("report", title="Report", description="Asks a person to report on a task.", asks=True)
        def report(task: str) -> Report:
            raise Ask(f"How did {task} go?")


        reporting = Graph.compile(make_graph(report), registry).run({"task": "painting"})
        refused(lambda: reporting.with_answers("report", {"hours": 2}))
    """
    return f"The question '{question}' isn't answered. Give it an answer."


@CALL_PROBLEMS.problem
def missing_input(*loc: str | int, name: str) -> str:
    """A call leaves out a graph input that has no default.

    To fix it, give the input in the call. ``graph.inputs`` lists the graph inputs, and says which are required.

    Args:
        loc: ``"inputs"`` and the input's name.
        name: The input's name.

    Example:
        refused(lambda: Graph.compile(make_graph(upper), registry).run())
    """
    return f"The graph input '{name}' is required. Give it in the call."


@CALL_PROBLEMS.problem
def node_not_in_graph(*loc: str | int, node_id: str) -> str:
    """A call names a node the graph doesn't have.

    That is an id in ``forget=`` or ``up_to=``, the node ``registry.upgrade`` moves, or the node of a place given to
    ``make_graph``. Only ``forget=`` takes a node inside a subgraph, by its path, such as ``"loud/shout"``. The others
    take its subgraph node, ``"loud"``.

    To fix it, name one of the graph's nodes, which its record has under ``nodes``, or leave the id out.

    Args:
        loc: ``"forget"`` or ``"up_to"`` and the id, for an id given in one of them. Otherwise the id alone.
        node_id: The id given.

    Example:
        done = Graph.compile(make_graph(upper), registry).run({"text": "a"})
        refused(lambda: done.with_inputs(forget=["lower"]))
    """
    return f"'{node_id}' isn't a node of this graph. Use the id of a node in the graph's record, or of one given to make_graph. Only forget= takes a path, such as 'loud/shout', for a node inside a subgraph."


@CALL_PROBLEMS.problem
def hook_outputs_not_named(node_id: str, /) -> str:
    """``make_graph`` can't work out the outputs of a node whose hook reads types, in a graph with a subgraph.

    A ``compute_outputs`` hook with a parameter annotated ``type`` may name its outputs by the type that arrives. The
    types a subgraph gives are known only once the graph is compiled against a registry, which has the nodes inside
    it. ``make_graph`` has only the nodes it is given, so the hook gets ``Any`` for such a type, and here it gave no
    outputs.

    To fix it, name the outputs the graph returns with ``outputs=``, like ``outputs={"name": "fields.name"}``. Or wire
    them into another node with ``edges=``.

    Args:
        node_id: The node with the hook.

    Example:
        def by_field(row: type) -> dict[str, object]:
            return type_fields(row)


        @node("fields", title="Fields", description="Returns one output per field.", compute_outputs=by_field)
        def fields(row: dict[str, object]) -> dict[str, object]:
            return dict(row)


        @node("contact", title="Contact", description="Returns one contact.")
        def contact() -> Contact:
            return {"name": "Ida", "email": "ida@a.dk"}


        found = subgraph("found", title="Found", description="Finds a contact.")(make_graph(contact))
        refused(lambda: make_graph(found, fields, edges=[("found.result", "fields.row")]))
    """
    return (
        f"make_graph can't work out the outputs of '{node_id}' by itself, because its compute_outputs hook reads types, and the types a subgraph gives aren't known here. "
        "Name the ones the graph returns with make_graph's outputs=, or wire them into another node with edges=."
    )


@CALL_PROBLEMS.problem
def not_a_chain(node_id: str, /, *, before: str, inputs: list[str], outputs: list[str]) -> str:
    """``make_graph`` is given no edges, and it can't wire one of its nodes to the node before it.

    Without ``edges=``, ``make_graph`` wires the nodes in a chain. It takes the one output of the node before, and wires
    it to the node's one required input that an edge can feed and that ``constants=``, ``defaults=`` and ``inputs=``
    don't name. A subgraph's inputs and outputs
    are the graph inputs and outputs its record declares. When a node doesn't have exactly one such input, or the node
    before it doesn't have exactly one output, it can't.

    A function that returns a dataclass has one output per field, also when it only passes the dataclass on.
    ``@host_type`` on the dataclass makes it one value, the output ``result``.

    To fix it, pass the edges, like ``make_graph(upper, greet, edges=[("upper.result", "greet.name")])``.

    Args:
        node_id: The node that can't be wired.
        before: The node before it.
        inputs: The required inputs of ``node_id`` that an edge can feed and that no other argument names.
        outputs: The outputs of ``before``.

    Example:
        refused(lambda: make_graph(upper, greet, outputs={"shouted": "upper.result"}))
    """
    return (
        f"make_graph can't wire '{node_id}' after '{before}' by itself. That needs exactly one required input on '{node_id}' "
        f"that constants=, defaults= and inputs= don't name (it has {comma_separated(inputs)}) and one output on '{before}' "
        f"(it has {comma_separated(outputs)}). Pass edges= to make_graph. A node that returns a dataclass has one output per field, "
        "and @host_type on the dataclass makes it one output, 'result'."
    )


@CALL_PROBLEMS.problem
def not_a_chain_constant_only(node_id: str, /, *, before: str, inputs: list[str]) -> str:
    """``make_graph`` is given no edges, and the node's required inputs only take a constant.

    An input whose description says ``constant_only`` takes a constant, never an edge. So ``make_graph`` has nothing to
    wire the node before into.

    To fix it, give the input a constant and pass the edges, like
    ``make_graph(upper, pick, edges=[], constants={"pick.names": "a,b"})``.

    Args:
        node_id: The node that can't be wired.
        before: The node before it.
        inputs: The required inputs of ``node_id`` that only take a constant and have none.

    Example:
        refused(lambda: make_graph(upper, pick, outputs={"a": "pick.a"}))
    """
    return (
        f"make_graph can't wire '{node_id}' after '{before}' by itself, because only a constant can give {comma_separated(inputs)} a value. "
        f"Give {comma_separated(inputs)} a constant, and pass edges= to make_graph."
    )


@CALL_PROBLEMS.problem
def graph_inputs_share_a_name(*loc: str | int, name: str, inputs: list[str]) -> str:
    """``make_graph`` would make two or more inputs into graph inputs with the same name, and nothing says they take one value.

    ``make_graph`` turns each required input that gets nothing, no edge and no constant, into a graph input with the
    input's name. Each key of ``defaults`` becomes one too. Two inputs with the same name would then share the caller's
    one value. That may not be what you meant, so ``make_graph`` asks you to say.

    To fix it, give them names, like ``inputs={"name": "greet.name", "who": "greet-2.name"}``. Or say they share one
    value, like ``inputs={"text": ["a.text", "b.text"]}``.

    Args:
        loc: ``"inputs"`` and the name.
        name: The name.
        inputs: The inputs, each as ``node.input``.

    Example:
        refused(lambda: make_graph(upper, upper, edges=[], outputs={"a": "upper-1.result", "b": "upper-2.result"}))
    """
    return f"The inputs {comma_separated(inputs)} would each become the graph input '{name}'. Name them, or say they share one value, with make_graph's inputs=."


@CALL_PROBLEMS.problem
def graph_input_given_two_defaults(*loc: str | int, name: str, inputs: list[str]) -> str:
    """``make_graph``'s ``defaults=`` gives two inputs of one graph input different defaults.

    A graph record declares each graph input once, with one default. So when ``inputs=`` makes two inputs one graph
    input, ``defaults=`` can give it a default on either of them, but not two different ones.

    To fix it, give the default on one of the inputs, or give them both the same one.

    Args:
        loc: ``"inputs"`` and the graph input's name.
        name: The graph input's name.
        inputs: The inputs ``defaults=`` gives a default, each as ``node.input``.

    Example:
        refused(lambda: make_graph(
            ("a", upper), ("b", upper), edges=[], inputs={"text": ["a.text", "b.text"]},
            defaults={"a.text": "x", "b.text": "y"}, outputs={"a": "a.result", "b": "b.result"},
        ))
    """
    return f"The inputs {comma_separated(inputs)} both take the graph input '{name}', and defaults= gives them different defaults. Give the graph input one default."


@CALL_PROBLEMS.problem
def input_given_two_ways(node_id: str, input: str, /, *, ways: list[str]) -> str:
    """``make_graph`` is given one input in two ways, such as an edge in ``edges=`` and a graph input in ``inputs=``,
    or two graph inputs in ``inputs=``.

    An input in a graph record gets one thing: a constant, one graph input, or the edges into it. ``constants=``
    gives it a constant, ``inputs=`` and ``defaults=`` make it a graph input, and ``edges=`` gives it edges. So an
    input can be named by only one of those three, though ``inputs=`` and ``defaults=`` may both name it, and
    ``inputs=`` may name it under one graph input only. Several inputs may take one graph input, as ``{"text":
    ["a.text", "b.text"]}``.

    To fix it, keep the input in the one argument that gives it what you mean, and take it out of the others.
    ``ctx.ways`` lists the arguments that name it.

    Args:
        node_id: The node.
        input: The input.
        ways: The arguments that name it, in this order: ``constants``, ``defaults``, ``inputs`` and ``edges``.
            Where ``inputs=`` names it under two graph inputs, each is its own way, written ``inputs["a"]``.

    Example:
        refused(lambda: make_graph(upper, constants={"upper.text": "a"}, inputs={"text": "upper.text"}))
        refused(lambda: make_graph(upper, inputs={"a": "upper.text", "b": "upper.text"}))
    """
    return (
        f"make_graph gives the input '{node_id}.{input}' more than one value: {comma_separated(ways)}. An input takes one "
        "constant, one graph input or edges, so name it only once."
    )


@CALL_PROBLEMS.problem
def graph_outputs_share_a_name(*loc: str | int, name: str, outputs: list[str]) -> str:
    """``make_graph`` would make two or more outputs into graph outputs with the same name.

    ``make_graph`` turns each output that no edge leaves into a graph output with the output's name. Two outputs with
    the same name are still two values, so they can't share it.

    To fix it, name them, like ``outputs={"long": "a.result", "short": "b.result"}``.

    Args:
        loc: ``"outputs"`` and the name.
        name: The name.
        outputs: The outputs, each as ``node.output``.

    Example:
        refused(lambda: make_graph(upper, words, edges=[], inputs={"a": "upper.text", "b": "words.text"}))
    """
    return f"The outputs {comma_separated(outputs)} would each become the graph output '{name}'. Name them with make_graph's outputs=."


@CALL_PROBLEMS.problem
def invalid_argument(
    argument: str,
    /,
    *,
    function: str,
    reason: str,
    errors: list[dict[str, Any]],
    waiting_id: str | None = None,
) -> str:
    """A function of conductor's is given an argument it can't take, mostly one of another type than its signature says, such as
    ``make_graph(outputs=None)`` or ``run.with_decline(5)``.

    For ``make_graph``: the nodes are definitions, or tuples of an id and a definition such as ``("a", upper)``.
    ``edges`` is a sequence of pairs of text, such as a list of tuples. ``constants``, ``defaults`` and ``outputs``
    are mappings keyed by text, and ``outputs`` maps to text. ``inputs`` maps text to one place, or to a sequence of
    them. A sequence is any but text or bytes. A set is never taken, since it has no order.

    A waiting id is text, wherever a call names a waiting call by it: ``run.with_answers``, ``run.with_decline`` and
    ``graph.answers_as_json``. A reason, given to ``run.with_decline``, to ``run.with_cancel`` or with a decline or
    a cancel of the server that runs the graph, is text JSON can write, or ``None``: a problem's ``ctx`` keeps it, and
    a saved run writes that as JSON. ``ctx.errors`` has ``string_type`` for a reason that isn't text, and
    ``no_json_form`` for one JSON can't write, such as a ``str`` with a lone surrogate. ``forget`` and ``up_to``
    take node ids as a list, a tuple or a set, so one id alone is refused, and ``only_costs_nothing`` is ``True`` or
    ``False``. ``Graph.compile`` takes its ``registry`` as a ``NodeRegistry``, ``Run.from_json`` its ``graph`` as a
    ``Graph`` and ``graph.with_inputs`` its ``inputs`` as a mapping and its ``previous`` as a ``Run``: anything else is ``is_instance_of``. A type
    checker finds most of these faults too.

    To fix it, give the argument a value the function's signature and docstring allow. ``ctx.errors`` has every fault in it, each
    with pydantic's code, or ``not_a_node`` for a node, and its ``loc`` inside the argument: an index, or a key of a
    mapping. A key that isn't text is not quoted: the ``loc`` stops before it, at ``"[key]"``, and a fault in the value
    under it is left out.

    Args:
        argument: The argument, as the function's signature names it: ``nodes``, ``edges``, ``constants``,
            ``defaults``, ``inputs`` or ``outputs`` of ``make_graph``, the waiting call or the mapping keyed by
            waiting ids, a ``reason``, ``forget``, ``up_to``, ``only_costs_nothing``, ``registry``, ``graph`` or
            ``previous``.
        function: The function that takes the argument, such as ``make_graph``, ``run.with_decline`` or
            ``run.with_cancel``. ``forget`` and ``up_to`` are checked as the run is made, so for those it is
            ``graph.with_inputs``, also when they were given to ``run.with_inputs``, ``run.again`` or ``graph.run``.
            For ``only_costs_nothing``, and for ``up_to`` given to one of them, it is ``run.resume`` or ``run.stream``.
        reason: What is wrong with it: the message of the first error in ``errors``.
        errors: Every fault in it, each with its ``type``, ``loc``, ``msg`` and maybe ``ctx``.
        waiting_id: For the ``reason`` of a decline, the id the decline was given for.

    Example:
        waiting = Graph.compile(make_graph(approve), registry).run({"amount": 5000})
        refused(lambda: waiting.with_decline(waiting.waiting[0], reason=123))  # type: ignore[arg-type]
        refused(lambda: make_graph(upper, inputs={"text": {"upper.text"}}))  # type: ignore[dict-item]
    """
    return f"{function} can't take its {argument}: {reason.rstrip('.')}. Give it a value {function}'s signature and docstring allow."


@CALL_PROBLEMS.problem
def invalid_place(*loc: str | int, text: str) -> str:
    """``make_graph`` is given a place in the graph that isn't written ``"node.name"``.

    Each end of an edge, each key of ``constants`` or ``defaults``, and each place in ``inputs`` or ``outputs`` is a
    node's id and a name, joined by a dot. An edge's source may add one field of the value its output returns, like
    ``"read.result.email"``. Neither the id nor the name may be empty or contain a character places are written
    with, so ``"upper.result~"`` isn't a place either. The message lists those characters.

    Args:
        loc: The argument, and where in it. ``("edges", 1, 0)`` is the source of the second edge, and
            ``("constants", key)`` is a key of ``constants``.
        text: The text given.

    Example:
        refused(lambda: make_graph(upper, constants={"upper": "a"}))
    """
    separators = comma_separated(f"'{separator}'" for separator in SEPARATORS)
    return (
        f"'{text}' isn't a place in the graph. Write it as 'node.name', where neither part is empty or contains "
        f"any of {separators}."
    )


@CALL_PROBLEMS.problem
def unknown_graph_input(*loc: str | int, name: str) -> str:
    """A call gives a value under a name that isn't a graph input.

    To fix it, use the name of one of the graph's inputs, which ``graph.inputs`` has, or remove the name from the call.

    Args:
        loc: ``"inputs"`` and the name.
        name: The name the value was given under.

    Example:
        refused(lambda: Graph.compile(make_graph(upper), registry).run({"text": "a", "txt": "a"}))
    """
    return (
        f"The graph has no input '{name}'. Use the name of one of its inputs, or remove '{name}'."
    )


@CALL_PROBLEMS.problem
def unknown_question(*loc: str | int, waiting_id: str, question: str) -> str:
    """An answer to a node that asks several questions has a name that is none of them.

    To fix it, use the name of a question the call asks, or remove the name from the answer. ``run.waiting`` lists the
    call's questions.

    Args:
        loc: The node and the item indexes of the call the answer is for.
        waiting_id: The waiting id the answer was given for.
        question: The name that isn't a question.

    Example:
        @dataclass(frozen=True)
        class Booking:
            room: str
            seats: int


        @registry.node("book", title="Book", description="Asks a person to book a room.", asks=True)
        def book(meeting: str) -> Booking:
            raise Ask(f"Which room for {meeting}?")


        booking = Graph.compile(make_graph(book), registry).run({"meeting": "standup"})
        refused(lambda: booking.with_answers("book", {"room": "A", "seats": 4, "colour": "red"}))
    """
    return (
        f"The call asks no question '{question}'. Use the name of a question it asks, as run.waiting lists them, or "
        f"remove '{question}' from the answer."
    )


@CALL_PROBLEMS.problem
def not_waiting(*loc: str | int, waiting_id: str, status: str, moved_to: str | None = None) -> str:
    """An answer, or a decline with ``run.with_decline``, is for a waiting id that no call of the run is waiting under.

    To fix it, use one of the ids in ``run.waiting``.

    Args:
        loc: The node and the item indexes the waiting id names. If one of the indexes isn't a number, or a node id
            isn't a name (it is empty, or has a ``.`` in it), only what comes before it, so ``""`` is ``()``.
        waiting_id: The waiting id the answer was given for.
        status: The run's status.
        moved_to: The waiting id the same question has now, if it waits for another call of the node. That happens
            when a change of inputs gave its item another index.

    Example:
        waiting = Graph.compile(make_graph(approve), registry).run({"amount": 5000})
        refused(lambda: waiting.with_answers("upper", True))
    """
    return f"No question waits under the id '{waiting_id}'. The run's status is {status}. Only a question the run is waiting on can be answered."


@CALL_PROBLEMS.problem
def run_not_complete(*loc: str | int, status: str) -> str:
    """``run.outputs`` is read on a run that isn't complete yet, such as one that waits for a person.

    A run that ended before it was complete, such as one that failed, is ``run_not_complete_ended``.

    To fix it, answer what is waiting and call ``resume()``. Or read ``run.results``, which has every node's outputs so
    far.

    Args:
        loc: ``"outputs"``.
        status: The run's status: ``ready``, ``waiting`` or ``running``.

    Example:
        waiting = Graph.compile(make_graph(approve), registry).run({"amount": 5000})
        refused(lambda: waiting.outputs)
    """
    return f"The run is {status}, so it has no outputs yet. run.results has the outputs so far."


@CALL_PROBLEMS.problem
def run_not_complete_ended(*loc: str | int, status: str, reason: str) -> str:
    """``run.outputs`` is read on a run that ended before it was complete, such as one that failed or was cancelled.

    To fix it, do what the message of ``run.cause`` says, which ``ctx.reason`` repeats. A run that is ``failed``,
    ``stopped`` or ``timed_out`` goes on with ``resume()``. One that is ``cancelled`` or ``declined`` ended for good,
    and ``run.again()`` starts a new run from it. Or read ``run.results``, which has every node's outputs so far.

    Args:
        loc: ``"outputs"``.
        status: The run's status: ``failed``, ``stopped``, ``timed_out``, ``cancelled`` or ``declined``.
        reason: The message of the problem that ended the run, ``run.cause``.

    Example:
        stopped = Graph.compile(make_graph(words, upper), registry).run({"text": "a b c"}, max_items=2)
        refused(lambda: stopped.outputs)
    """
    return (
        f"The run is {status}, so it has no outputs. run.results has the outputs so far. {reason}"
    )


@CALL_PROBLEMS.problem
def saved_run_of_another_format(*loc: str | int, format: int, saved: int) -> str:
    """A saved run is written in another format from the one this version of conductor reads.

    Every saved run says its format under ``format``, a whole number that conductor moves on whenever what a
    saved run holds, or how it is written, changes. So a run saved by another version of conductor is told apart
    from a broken save, which is ``saved_run_unreadable``. A ``format`` that isn't a whole number is a broken save.

    To fix it, read it with a version of conductor that reads its format.

    Args:
        loc: ``"saved_run"``.
        format: The format this version of conductor reads.
        saved: The format the run was saved in.

    Example:
        uppercase_graph = Graph.compile(make_graph(upper), registry)
        from_a_later_conductor = json.loads(uppercase_graph.run({"text": "a"}).to_json())
        from_a_later_conductor["format"] = 2
        refused(lambda: Run.from_json(json.dumps(from_a_later_conductor), uppercase_graph))
    """
    return (
        f"This saved run is written in format {saved}, and this version of conductor reads format {format}. "
        f"Read it with a version of conductor that reads format {saved}."
    )


@CALL_PROBLEMS.problem
def saved_run_of_another_graph(*loc: str | int, graph: str, saved: str | None = None) -> str:
    """A saved run is loaded into a different graph from the one it was saved from.

    The saved run's ``graph`` is quoted only when it has a fingerprint's form, as in every run conductor saves. A
    hand-edited save may hold any value there, and a problem never quotes a value.

    To fix it, load it into the graph it was saved from. A graph that has changed starts a new run.

    Args:
        loc: ``"saved_run"``.
        graph: The fingerprint of the graph it is loaded into.
        saved: The fingerprint of the graph the run was saved from. Left out when the saved run's ``graph`` isn't
            one.

    Example:
        saved = Graph.compile(make_graph(upper), registry).run({"text": "a"}).to_json()
        refused(lambda: Run.from_json(saved, Graph.compile(make_graph(count), registry)))
    """
    return f"This saved run is of another graph, not this one ({graph}). Load it into the graph it was saved from."


@CALL_PROBLEMS.problem
def saved_run_unreadable(
    *loc: str | int, where: str, reason: str, errors: list[dict[str, Any]]
) -> str:
    """A saved run of this graph can't be read back.

    There are a few ways this happens. The text may have been changed after it was written. Other code may have written
    it, such as another version of conductor, or of a node or a type in the run. Or a value in the run may have a JSON
    form that doesn't read back. ``ctx.where`` says where the saved run stops fitting. ``ctx.errors`` has the fault's
    one error, with ``loc`` ``[]``: pydantic's, such as ``int_parsing`` or ``bytes_invalid_encoding``, without the
    value, or ``saved_lists_disagree`` where the saved lists of a node don't agree with each other or with the graph,
    such as an output's list longer than its calls. A saved question that offers an output no choice, or one choice
    twice, is refused as an ``Ask`` is, with ``too_short`` or ``choice_twice`` at that output's choices.

    To fix it, start a new run.

    Args:
        loc: ``"saved_run"`` and the steps to the fault inside the saved run.
        where: The same steps as one text, joined by dots, or ``saved_run`` for the saved run as a whole.
        reason: What is wrong there.
        errors: The fault's error, with its ``type``, ``loc``, ``msg`` and maybe ``ctx``.

    Example:
        uppering = Graph.compile(make_graph(upper), registry)
        changed = json.loads(uppering.run({"text": "a"}).to_json())
        changed["outcomes"] = {"upper": "not outcomes"}
        refused(lambda: Run.from_json(json.dumps(changed), uppering))
    """
    return (
        f"The saved run doesn't fit this graph at '{where}': {reason.rstrip('.')}. Start a new run."
    )


@CALL_PROBLEMS.problem
def run_unwritable(*loc: str | int, where: str) -> str:
    """A run has a value that can't be written as JSON.

    ``ctx.where`` names the output, or the graph input. A graph input is read from its JSON, so it has none only once
    a node has put something in it, or when its type fails to write it. In the example, ``cut_emoji`` returns a text with half of an emoji's pair, a lone
    surrogate, which JSON can't write. A value may also hold an object pydantic can't write, lists inside one another
    hundreds deep, or ``SKIPPED``, such as an item of a list typed ``Any``. Conductor doesn't say which: the value isn't
    searched, and what pydantic says of it may quote it.

    A node's return isn't searched for ``SKIPPED`` either, so such a run finishes in memory and is refused here, when it
    is saved. Until then, a node typed ``Any`` that passes on that ``SKIPPED``, whole or as an item of a ``Series``,
    skips what it feeds, and the run reads ``complete`` with its results shown. A host that reads the results without
    saving never sees the fault; the providers' worker saves at every checkpoint, so it fails the run there.

    When every input and output can be written, the fault is in a node's own words: ``run_unwritable_message``.

    To fix it, make each node return a value JSON can write, and change no value it is given: a node that needs another
    value makes a copy. Give each value a type pydantic can write. Return ``SKIPPED`` only as a branch's whole value or an
    item of a ``Series``.

    Args:
        loc: ``"saved_run"`` and the steps to the value, ``"outputs"`` and the graph output's name, or
            ``"results"``, the node's id and the output's name.
        where: The same steps as one text.

    Example:
        @registry.node("cut-emoji", title="Cut emoji", description="Ends a text with half of an emoji's pair.")
        def cut_emoji(text: str) -> str:
            return text + "\\ud83d"


        unwritable = Graph.compile(make_graph(cut_emoji), registry).run({"text": "a"})
        refused(lambda: unwritable.to_json())
    """
    return (
        f"The run can't be written as JSON: the value at '{where}' has no JSON form. JSON can't write half of an "
        "emoji's pair in a text, an object or a type pydantic can't write, lists hundreds deep, or SKIPPED inside "
        "a value. Let no node return one, or put one into a value it is given, and use types pydantic can write."
    )


@CALL_PROBLEMS.problem
def run_unwritable_message(*loc: str | int) -> str:
    """A run's inputs and outputs can all be written as JSON, but what a node said in an ``Ask`` can't.

    A saved run keeps the prompt and the choices of each ``Ask``. A text with half of an emoji's pair, a lone surrogate, has no JSON form. A node often makes one by
    cutting a text at a number of UTF-16 units.

    To fix it, fix the text the node gives its ``Ask``.

    Args:
        loc: ``"saved_run"``.

    Example:
        @registry.node("half-asked", title="Half asked", description="Asks, with half of an emoji's pair in its prompt.", asks=True)
        def half_asked(text: str) -> bool:
            raise Ask(f"Keep {text}\\ud83d?")


        half = Graph.compile(make_graph(half_asked), registry).run({"text": "a"})
        refused(lambda: half.to_json())
    """
    return (
        "The run can't be written as JSON, though each of its inputs and outputs can. An Ask in it has a text JSON "
        "can't write, such as half of an emoji's pair. Fix the text the node gives it."
    )
