"""The problems compiling a graph can find, listed in ``graph.problems``.

This is the "Compiling a graph" section of the problems page. Compiling never raises for these. It lists them, so an
editor can show them while the graph is being drawn, and a graph that has any of them runs only up to other nodes.

Code that reports one imports this module and calls the kind, like ``compile_problems.cycle(node_id)``.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from conductor._internal.utils import comma_separated

from .type import ProblemCatalogue

#: The id of a node of the graph, as the first part of a problem's ``loc``. Its path in the record is
#: ``("nodes", node_id)``.
NodeId = Annotated[str, "nodes"]

#: The name of an input, after its node's id: ``("nodes", node_id, "inputs", input)``.
InputName = Annotated[str, "inputs"]

#: The name of a graph input, as the first part of a problem's ``loc``: ``("inputs", graph_input)``.
GraphInputName = Annotated[str, "inputs"]

#: This module's section of the problems page, with its kinds.
COMPILE_PROBLEMS = ProblemCatalogue(
    "Compiling a graph",
    "These are listed in `graph.problems`. Compiling never raises for them, but a graph with any of them runs "
    'only up to the nodes that have none (`up_to=`). `loc` is the path in the graph record: `("nodes", node_id)`, '
    '`("nodes", node_id, "inputs", input)`, `("inputs", name)` for a graph input or `("outputs", name)` for a graph output. A '
    "problem inside a subgraph is listed in the subgraph's own graph, and each node that uses the subgraph has "
    "`subgraph_has_problems`.",
)


@COMPILE_PROBLEMS.problem
def branches_from_different_loops(
    node_id: NodeId, input: InputName, /, *, series: list[str]
) -> str:
    """Edges into one input come from branches whose values aren't inside the same loops.

    A call of a node inside a loop is for one item of that loop. So it can only take values from the same loop. In the
    example, ``u.text`` has an edge from each branch of ``r``. The long branch gives one value for each item of
    ``w.result``. The short branch goes through ``letters``, which returns a series of its own, so it gives one value
    for each item of ``letters.result``. A call of ``u`` can never have a value from both.

    To fix it, collect the inner loop first, in a node with a ``Series`` input. Or wire the input from one branch only.

    Args:
        node_id: The node.
        input: The input.
        series: The series each edge's value is an item of, once each and in the order of the edges' node ids, as its
            node's path and output, like ``lines.result``. For a loop inside a loop it is the inner one. A node inside the subgraph node ``e`` is written
            ``e/words.result``. An edge from a node that is in no loop adds none. So when there is only one series,
            another edge is from a node in no loop.

    Example:
        problems({"inputs": {"text": {}}, "nodes": {
            "w": {"node": "words", "inputs": {"text": {"graph_input": "text"}}},
            "r": {"node": "route", "inputs": {"text": {"sources": [{"node": "w", "output": "result"}]}}},
            "letters": {"node": "words", "inputs": {"text": {"sources": [{"node": "r", "output": "short"}]}}},
            "u": {"node": "upper", "inputs": {"text": {"sources": [{"node": "letters", "output": "result"}, {"node": "r", "output": "long"}]}}}
        }, "outputs": {"result": {"node": "u", "output": "result"}}})
    """
    return (
        f"'{input}' has edges from branches that aren't inside the same loops (looping over {comma_separated(series)}). "
        "One call can never get a value from each of them. "
        f"Collect the inner loop first, or wire '{input}' from one branch only."
    )


@COMPILE_PROBLEMS.problem
def compute_hook_failed(
    node_id: NodeId, /, *, reason: str, error: str, error_ctx: dict[str, Any] | None = None
) -> str:
    """A node's ``compute_...`` hook raised a ``NodeError``.

    A ``NodeError`` keeps its message, since the hook's developer wrote it for people, with its own fix.
    ``ctx.error`` is its ``type`` and ``ctx.error_ctx`` its ``ctx``. A hook that raises any other exception is
    ``compute_hook_raised``, and one that returns something compiling can't use is ``compute_hook_returned_invalid``.

    To fix it, do what the message says, or fix the hook. In the example, the hook of ``pick_some`` raises a
    ``NodeError`` for an empty text.

    Args:
        node_id: The node.
        reason: The ``NodeError``'s message.
        error: The ``NodeError``'s ``type``.
        error_ctx: The ``NodeError``'s ``ctx``, if it has one.

    Example:
        def some_names(names: str) -> dict[str, type]:
            if not names:
                raise NodeError("No output is named. Give the node a name.", type="no_names")
            return {name: str for name in names.split(",")}


        @registry.node("pick_some", title="Pick some", description="Returns one output per name.", compute_outputs=some_names)
        def pick_some(names: str) -> dict[str, str]:
            return {name: name for name in names.split(",")}


        problems({"nodes": {
            "pick": {"node": "pick_some", "inputs": {"names": {"constant": ""}}}
        }})
    """
    return f"The node couldn't work out its inputs and outputs: {reason}"


@COMPILE_PROBLEMS.problem
def compute_hook_returned_invalid(
    node_id: NodeId, /, *, reason: str, errors: list[dict[str, Any]]
) -> str:
    """A node's ``compute_...`` hook returned something compiling can't use.

    ``ctx.errors`` has one error, with ``loc`` ``[]``, whose ``type`` says what:

    - ``dict_type``: the hook didn't return a mapping of each port's name to its type.
    - ``not_a_name``: the hook gave a port a name it can't have. A name must not be
      empty, and must not contain ``.``, ``/``, ``@`` or ``~``, since those are used to write sources, node paths and
      waiting ids.
    - ``added_input_exists``: ``compute_added_inputs`` added an input the node already declares.
    - the type ``@node`` would refuse the port with, such as ``default_invalid`` or ``type_not_named``.

    To fix it, change the constant the hook reads, or fix the hook. In the example, the hook of ``name_each`` builds
    an output's name from the text, and ``a.b`` holds a ``.``.

    Args:
        node_id: The node.
        reason: Why compiling can't use what the hook returned.
        errors: What is wrong with it, as one error whose ``type`` is one of the types above.

    Example:
        def named_by_text(names: str) -> dict[str, type]:
            return {name: str for name in names.split(",")}


        @registry.node("name_each", title="Name each", description="Returns one output per name.", compute_outputs=named_by_text)
        def name_each(names: str) -> dict[str, str]:
            return {name: name for name in names.split(",")}


        problems({"nodes": {
            "each": {"node": "name_each", "inputs": {"names": {"constant": "a.b"}}}
        }})
    """
    return f"The node couldn't work out its inputs and outputs: {reason.rstrip('.')}. Check the node's constants and what is wired into it."


@COMPILE_PROBLEMS.problem
def compute_hook_raised(node_id: NodeId, /, *, error: str) -> str:
    """A node's ``compute_...`` hook raised an exception that isn't a ``NodeError``.

    A problem may be shown to anyone, and the exception's text might quote a value. So the text and the traceback go
    to the ``conductor`` logger, and ``ctx.error`` only has the exception's class name.

    To fix it, change the constant the hook reads, or fix the hook. In the example, ``pick``'s hook raises
    ``ValueError`` for an empty text.

    Args:
        node_id: The node.
        error: The exception's class name.

    Example:
        problems({"nodes": {
            "pick": {"node": "pick", "inputs": {"names": {"constant": ""}}}
        }})
    """
    return (
        f"The node couldn't work out its inputs and outputs: its hook raised {error}. Check the node's constants and "
        "what is wired into it; its developer can find the details in the conductor log."
    )


@COMPILE_PROBLEMS.problem
def context_does_not_fit(
    node_id: NodeId, /, *, parameter: str, needs: str, context_type: str
) -> str:
    """A node takes the run's context as a class that the registry's ``context_type`` isn't.

    The registry names the class of the context a host passes to each run, with ``NodeRegistry(context_type=...)``. A
    node asks for it as ``Context[X]``. That fits when ``X`` is the registry's class, a base class of it, or a
    ``Protocol`` the class satisfies.

    To fix it, ask for one of those, or name another class on the registry. In the example, ``count`` asks for an
    ``int``.

    Args:
        node_id: The node.
        parameter: The node's ``Context`` parameter, which is its first.
        needs: The name of the class inside ``Context[...]``.
        context_type: The name of the registry's class.

    Example:
        @registry.node("count_it", title="Count it", description="Returns the number the run is given.")
        def count_it(ctx: Context[int]) -> int:
            return ctx

        problems({"nodes": {
            "count": {"node": "count_it"}
        }})
    """
    return f"'{node_id}' asks for the run's context as {needs}, but the registry's context class is {context_type}. Ask for {context_type}, a base class of it, or a Protocol it satisfies."


@COMPILE_PROBLEMS.problem
def context_does_not_fit_missing_member(
    node_id: NodeId, /, *, parameter: str, needs: str, context_type: str, lacks: list[str]
) -> str:
    """A node takes the run's context as a ``Protocol``, and the registry's ``context_type`` lacks some of its members.

    Compiling only checks that a member of each name is there. Whether its type fits is for the host's type checker to
    say.

    To fix it, give the registry's class each member the node reads, or change what the node asks for. In the example,
    ``HostContext`` has no ``database``.

    Args:
        node_id: The node.
        parameter: The node's ``Context`` parameter, which is its first.
        needs: The name of the ``Protocol`` inside ``Context[...]``.
        context_type: The name of the registry's class.
        lacks: The name of each member the class doesn't have.

    Example:
        class HasDatabase(Protocol):
            @property
            def database(self) -> str: ...

        @registry.node("tables", title="Tables", description="Names the database it reads.")
        def tables(ctx: Context[HasDatabase]) -> str:
            return ctx.database

        problems({"nodes": {
            "tables": {"node": "tables"}
        }})
    """
    return f"'{node_id}' asks for the run's context as {needs}, but the registry's context class, {context_type}, has no {comma_separated(lacks)}. Add what the node reads to {context_type}, or change what the node asks for."


@COMPILE_PROBLEMS.problem
def context_does_not_fit_no_context_type(node_id: NodeId, /, *, parameter: str, needs: str) -> str:
    """A node takes the run's context, and the registry doesn't name a ``context_type``.

    To fix it, name the class of the context your runs get, like ``NodeRegistry(context_type=HostContext)``.

    A registry of nodes that don't know about any host, such as a package of nodes, names no class. Add it to your own
    registry with ``add_subregistry``. Its nodes are then checked against your class.

    Args:
        node_id: The node.
        parameter: The node's ``Context`` parameter, which is its first.
        needs: The name of the class inside ``Context[...]``.

    Example:
        plain = NodeRegistry()
        plain.add(who)
        problems(make_graph(who), plain)
    """
    return f"'{node_id}' asks for the run's context as {needs}, but the registry doesn't say what the context is. Name its class with NodeRegistry(context_type=...)."


@COMPILE_PROBLEMS.problem
def cycle(node_id: NodeId, /) -> str:
    """A node is on a cycle of edges.

    A graph calls each node after the nodes upstream of it, so no node on a cycle can be called, nor any node after
    them. Every node on the cycle gets this problem.

    To fix it, remove one of the edges that close the cycle.

    Args:
        node_id: The node.

    Example:
        problems({"nodes": {
            "a": {"node": "upper", "inputs": {"text": {"sources": [{"node": "b", "output": "result"}]}}},
            "b": {"node": "upper", "inputs": {"text": {"sources": [{"node": "a", "output": "result"}]}}}
        }})
    """
    return "The node is part of a cycle, so the graph can't run. Remove one of the edges that close the cycle."


@COMPILE_PROBLEMS.problem
def unknown_source_node(*loc: str | int, source: str, missing: str) -> str:
    """An edge, or a graph output, reads an output of a node the graph record doesn't have.

    To fix it, add the node, or read an output of a node the graph has. Or remove the edge or the graph output.

    Args:
        loc: The path to what reads it: ``"nodes"``, the node, ``"inputs"`` and the input for an edge, or ``"outputs"``
            and the name for a graph output.
        source: The output it reads, as text, like ``"a.result"``.
        missing: The id of the node that isn't in the graph record.

    Example:
        problems({"nodes": {
            "a": {"node": "upper", "inputs": {"text": {"sources": [{"node": "ghost", "output": "result"}]}}}
        }, "outputs": {"result": {"node": "gone", "output": "result"}}})
    """
    return f"'{source}' is an output of '{missing}', which isn't a node in the graph. Add that node, or read an output of a node the graph has."


@COMPILE_PROBLEMS.problem
def subgraph_contains_itself(node_id: NodeId, /, *, node: str, version: int, through: str) -> str:
    """A node uses a subgraph that contains itself, directly or through another subgraph.

    Itself is the same id and version. A subgraph's new version may use the version it replaces.

    The problem is on each node that uses such a subgraph, and ``ctx.through`` is the node inside the subgraph that leads
    back to it. In the example, the graph's node ``i`` uses ``itself``, whose node ``again`` does.

    To fix it, remove the node ``ctx.through`` names from the subgraph's own graph. When several of its nodes lead back,
    it is the first by id, and once that one is removed, compiling names the next.

    Args:
        node_id: The node that uses the subgraph.
        node: The id of the subgraph.
        version: The subgraph's version.
        through: The node inside the subgraph that uses it again, or uses another subgraph that contains it.

    Example:
        itself = subgraph(
            "itself",
            GraphRecord.model_validate({"nodes": {"again": {"node": "itself"}}}),
            title="Itself", description="A graph that contains itself.",
        )
        looping = NodeRegistry()
        looping.add(itself)
        problems({"nodes": {"i": {"node": "itself"}}}, looping)
    """
    return (
        f"The subgraph '{node}' (version {version}) contains itself, through its node '{through}'. "
        "Remove that node from the subgraph."
    )


@COMPILE_PROBLEMS.problem
def subgraph_has_problems(
    node_id: NodeId, /, *, node: str, version: int, count: int, graph: str
) -> str:
    """A node uses a subgraph whose own graph doesn't compile.

    The subgraph's problems aren't in this graph. They are the same wherever it is used, so they are listed once, in the
    subgraph's own graph. A graph that uses the subgraph in many nodes has this one problem on each.

    To fix it, compile the subgraph's own graph with the line in the message, and fix the problems it lists. One of them
    may be this same kind, for a subgraph further in. A host with an editor opens that graph and shows its problems
    there: the record is ``registry[ctx["node"]].versions[ctx["version"]].graph``, and
    ``Graph.compile(record, registry).problems`` has the problems.

    ``check_registry`` finds them in a test, before any graph uses the subgraph (``subgraph_broken``).

    Args:
        node_id: The node that uses the subgraph.
        node: The id of the subgraph.
        version: The subgraph's version.
        count: How many problems the subgraph's own graph has.
        graph: The Python that reads the subgraph's graph record from the registry.

    Example:
        broken = subgraph(
            "broken",
            GraphRecord.model_validate({"nodes": {"x": {"node": "nowhere"}}}),
            title="Broken", description="A graph with a node that isn't there.",
        )
        with_broken = NodeRegistry()
        with_broken.add(broken)
        problems({"nodes": {"b": {"node": "broken"}}}, with_broken)
    """
    return (
        f"The graph of the subgraph '{node}' doesn't compile. Problems found in it: {count}. "
        f"To read them: Graph.compile({graph}, registry).problems"
    )


@COMPILE_PROBLEMS.problem
def subgraphs_nested_too_deep(node_id: NodeId, /, *, node: str, limit: int) -> str:
    """More subgraphs are inside one another than a graph may have.

    A subgraph that uses a subgraph that uses a third is three inside one another. Compiling, describing and running a
    graph go down through them, and Python can go only so deep. A graph with too many is refused here, before any of
    those fails. How many subgraphs a graph uses side by side has no limit.

    The problem is on the node that adds one too many, counted from the innermost subgraph. When that node is inside a
    subgraph, the node that uses the subgraph has ``subgraph_has_problems``, as for any other problem inside.

    To fix it, put the nodes of one of the subgraphs straight into the graph that uses it.

    Args:
        node_id: The node that uses the subgraph.
        node: The id of the subgraph it uses.
        limit: The most subgraphs that may be inside one another.

    Example:
        deep = NodeRegistry()
        inside: dict[str, object] = {}
        for level in range(51):
            deep.add(subgraph(
                f"level-{level}",
                GraphRecord.model_validate({"nodes": inside}),
                title="Level", description="One more inside.",
            ))
            inside = {"i": {"node": f"level-{level}"}}
        problems({"nodes": inside}, deep)
    """
    return (
        f"With the subgraph '{node}', more than {limit} subgraphs are inside one another. "
        "Put the nodes of one of them straight into the graph that uses it."
    )


@COMPILE_PROBLEMS.problem
def invalid_value(
    node_id: NodeId,
    input: InputName,
    /,
    *,
    reason: str,
    errors: list[dict[str, Any]],
    column: str | None = None,
) -> str:
    """A constant in the graph record isn't a value of its input's type.

    The value is read strictly from its JSON form, as a caller's graph input is, so ``"3"`` is no ``int``. For an
    input typed by a type variable, it is read by the type the variable is bound to (``python -m conductor.about
    a-node-for-any-type``). A graph input's default the type refuses is ``graph_input_default_invalid``. A value ``make_graph`` or an upgrade's rewrite can't write as JSON is this problem too, at the
    call, with ``no_json_form`` or ``set_has_no_order`` in ``ctx.errors``.

    A problem may be shown to anyone, so it never quotes the value. ``ctx.reason`` says what the type refused.
    ``ctx.errors`` is pydantic's list of what it refused, each with a ``type``, a ``loc`` and a ``msg``. A host can key
    on a ``type`` such as ``greater_than_equal`` or ``bool_is_not_a_number``. Each ``loc`` only has list indexes and the
    fields the type declares. It never has a key of a dict, since a key is part of the value.

    To fix it, give a value of the input's type.

    Args:
        node_id: The node.
        input: The input.
        reason: Why the value is refused, without quoting it.
        errors: pydantic's list of what it refused, without the value.
        column: For a table, the column of the first value refused.

    Example:
        problems({"nodes": {
            "c": {"node": "count", "inputs": {"n": {"constant": "many"}}}
        }, "outputs": {"result": {"node": "c", "output": "result"}}})
    """
    return f"The graph record gives '{input}' a value that isn't valid: {reason.rstrip('.')}. Give it a value of the input's type."


@COMPILE_PROBLEMS.problem
def invalid_value_bound_default(
    node_id: NodeId,
    input: InputName,
    /,
    *,
    type: str,
    reason: str,
    errors: list[dict[str, Any]],
    column: str | None = None,
) -> str:
    """A default an input declares doesn't fit the type that a type variable gets in the graph.

    Take ``first(one: T, other: T = 0)``. Wired from a ``str`` output, or given a graph input of ``str``,
    ``T`` becomes ``str``, and ``0`` isn't a ``str``. This only matters for an input that uses its default. The default
    of an input the record gives a constant, a graph input or edges is checked too, but it is never used, so no problem
    is reported for it. An output's default is ``output_default_bound_invalid``.

    To fix it, give the input a default that fits every type ``T`` may get. Or give it a constant or an edge
    in the graph, or declare it with no default.

    Args:
        node_id: The node.
        input: The input.
        type: The type the input has with the type variable filled in.
        reason: Why that type refuses the default, without quoting it.
        errors: pydantic's list of what it refused, without the value.
        column: For a table, the column of the first value refused.

    Example:
        @registry.node("first", title="First", description="Returns the first of two values.")
        def first[T](one: T, other: T = 0) -> T:  # type: ignore[assignment]
            return one


        problems({"inputs": {"text": {}}, "nodes": {
            "u": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
            "f": {"node": "first", "inputs": {"one": {"sources": [{"node": "u", "output": "result"}]}}}
        }})
    """
    return f"What arrives at '{node_id}' makes '{input}' of type {type}, and its default doesn't fit: {reason.rstrip('.')}. Give it a constant or an edge, or change its default."


@COMPILE_PROBLEMS.problem
def output_default_bound_invalid(
    node_id: NodeId,
    /,
    *,
    output: str,
    type: str,
    reason: str,
    errors: list[dict[str, Any]],
    column: str | None = None,
) -> str:
    """A default an output declares doesn't fit the type that a type variable gets in the graph.

    Take a generic dataclass of outputs, ``Halves[T]``, whose field ``second: T = 0`` has a default. Wired from a
    ``str`` output, ``T`` becomes ``str``, and ``0`` isn't a ``str``, so a call that leaves the field out would
    return a value its type refuses. An output gets no constant or edge, so its default is the only place to fix.

    To fix it, give the output a default that fits every type ``T`` may get, or declare it with no default.

    Args:
        node_id: The node.
        output: The output.
        type: The type the output has with the type variable filled in.
        reason: Why that type refuses the default, without quoting it.
        errors: pydantic's list of what it refused, without the value.
        column: For a table, the column of the first value refused.

    Example:
        @dataclass
        class Halves[T]:
            first: T
            second: T = 0  # type: ignore[assignment]


        @registry.node("halve", title="Halve", description="Returns a value as the first of two halves.")
        def halve[T](whole: T) -> Halves[T]:
            return Halves[T](whole)  # type: ignore[arg-type]


        problems({"inputs": {"text": {}}, "nodes": {
            "u": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
            "h": {"node": "halve", "inputs": {"whole": {"sources": [{"node": "u", "output": "result"}]}}}
        }})
    """
    return f"What arrives at '{node_id}' makes the output '{output}' of type {type}, and its default doesn't fit: {reason.rstrip('.')}. Change its default, or declare it with no default."


@COMPILE_PROBLEMS.problem
def series_from_different_branches(node_id: NodeId, /, *, inputs: list[str]) -> str:
    """A node has two ``Series`` inputs, and they read branches that never both have a value for the same item.

    A node with two ``Series`` inputs leaves out an item when one of them has no value for it. In the example, each word
    is either short or long, never both. So every item would be left out.

    To fix it, write ``Series[X | None]`` on both inputs. That keeps every item, with ``None`` for the skipped
    branch. Or wire both branches into one input.

    Args:
        node_id: The node.
        inputs: The two inputs.

    Example:
        @registry.node("pair", title="Pair", description="Puts two lists of words side by side.")
        def pair(a: Series[str], b: Series[str]) -> str:
            return f"{a} {b}"


        problems({"inputs": {"text": {}}, "nodes": {
            "w": {"node": "words", "inputs": {"text": {"graph_input": "text"}}},
            "r": {"node": "route", "inputs": {"text": {"sources": [{"node": "w", "output": "result"}]}}},
            "p": {"node": "pair", "inputs": {"a": {"sources": [{"node": "r", "output": "short"}]}, "b": {"sources": [{"node": "r", "output": "long"}]}}}
        }})
    """
    return (
        f"{comma_separated(inputs)} read branches that never have a value for the same item, so the node would get no items at all. "
        "Write Series[X | None] on both to keep every item, or wire both branches into one input."
    )


@COMPILE_PROBLEMS.problem
def series_not_nested(node_id: NodeId, /, *, series: list[str], inputs: list[str]) -> str:
    """A node reads one item from each of two series, and nothing says which items go together.

    A node that reads an item of a series is called once for each item. With two series, that only works when one is
    returned inside the loop over the other. In the example, ``g`` would be called once per name and once per greeting,
    and nothing says which name goes with which greeting.

    There are two ways to fix it. Wire an item of one series into the node that returns the other. That node is then
    called once for each item of the first, and returns its series inside that loop. Or give one of the series whole to
    a ``Series`` input, so it arrives as one list.

    Args:
        node_id: The node.
        series: The two series, each as its node's path and output, like ``names.result``.
        inputs: The two inputs that read them.

    Example:
        problems({"inputs": {"names_text": {}, "greetings_text": {}}, "nodes": {
            "names": {"node": "words", "inputs": {"text": {"graph_input": "names_text"}}},
            "greetings": {"node": "words", "inputs": {"text": {"graph_input": "greetings_text"}}},
            "g": {"node": "greet", "inputs": {"name": {"sources": [{"node": "names", "output": "result"}]}, "greeting": {"sources": [{"node": "greetings", "output": "result"}]}}}
        }, "outputs": {"result": {"node": "g", "output": "result"}}})
    """
    return (
        f"'{node_id}' reads items from {comma_separated(series)}, but nothing says which items go together. "
        "Wire an item of one into the node that returns the other, or give one of them whole to a Series input."
    )


@COMPILE_PROBLEMS.problem
def series_not_nested_inside_subgraph(
    node_id: NodeId, /, *, series: list[str], inputs: list[str], subgraphs: list[str]
) -> str:
    """The same as ``series_not_nested``, but one of the two series is returned inside a subgraph.

    No edge in the outer graph can change how a subgraph loops. So the first fix of ``series_not_nested`` doesn't work
    here.

    To fix it, give one of the series whole to a ``Series`` input. Or change the subgraph so it returns both outputs
    from the same loop.

    Args:
        node_id: The node.
        series: The two series, each as its node's path and output. A series inside a subgraph is named by the path of
            the node inside, from this graph, like ``e/words.result``.
        inputs: The two inputs that read them.
        subgraphs: The ids of the subgraph nodes the series are inside.

    Example:
        registry.subgraph("split", make_graph(words), title="Split", description="Returns the words of a text.")
        problems({"inputs": {"text": {}}, "nodes": {
            "e": {"node": "split", "inputs": {"text": {"graph_input": "text"}}},
            "w": {"node": "words", "inputs": {"text": {"graph_input": "text"}}},
            "g": {"node": "greet", "inputs": {"name": {"sources": [{"node": "w", "output": "result"}]}, "greeting": {"sources": [{"node": "e", "output": "result"}]}}}
        }, "outputs": {"result": {"node": "g", "output": "result"}}})
    """
    return (
        f"'{node_id}' reads items from {comma_separated(series)}, but nothing says which items go together. "
        f"One of them is made inside a subgraph ({comma_separated(subgraphs)}), so no edge here can fix that. "
        "Give one of them whole to a Series input, or change the subgraph so it returns both from the same loop."
    )


@COMPILE_PROBLEMS.problem
def several_edges_into_one_input(
    node_id: NodeId, input: InputName, /, *, sources: list[str]
) -> str:
    """More than one edge into an input can give it a value on the same call.

    An input can take several edges only if at most one of them has a value on each call. That is the case when they
    come from different branches of one node, or from nodes downstream of them. A branch is an output whose default is
    ``SKIPPED`` (the reference has the rule, under "Branches"). A ``Series`` input follows the same rule.

    To fix it, add a node with an input for each edge, and wire them there. When the edges come from outputs of one
    function node, and a call gives a value to only one of them, give those outputs the default ``SKIPPED`` instead, as
    in ``big: int = SKIPPED``: that makes them branches, which may share an input.

    Args:
        node_id: The node.
        input: The input.
        sources: The edges' sources, as text.

    Example:
        problems({"inputs": {"a_text": {}, "b_text": {}}, "nodes": {
            "a": {"node": "upper", "inputs": {"text": {"graph_input": "a_text"}}},
            "b": {"node": "upper", "inputs": {"text": {"graph_input": "b_text"}}},
            "c": {"node": "upper", "inputs": {"text": {"sources": [{"node": "a", "output": "result"}, {"node": "b", "output": "result"}]}}}
        }, "outputs": {"result": {"node": "c", "output": "result"}}})
    """
    return (
        f"'{input}' has edges from {comma_separated(sources)}, and more than one of them can give it a value on the same call. "
        "Only edges from different branches of one node, or from nodes after them, may share an input, and a branch is "
        "an output whose default is SKIPPED, as in big: int = SKIPPED. Otherwise, add a node with an input for each edge."
    )


@COMPILE_PROBLEMS.problem
def type_mismatch(
    node_id: NodeId, input: InputName, /, *, source: str, got: str, expected: str
) -> str:
    """An edge's source gives a type that its input doesn't take.

    To fix it, wire an output of the type the input takes. Or put a node in between that converts one type into the
    other.

    Four common mismatches have a type of their own, below: ``type_mismatch_whole_table_or_list``,
    ``type_mismatch_missing_column``, ``type_mismatch_series_given_one_value`` and ``type_mismatch_series_into_list``.

    Args:
        node_id: The node the edge leads into.
        input: The input.
        source: The edge's source, as text, like ``"a.result"``.
        got: The type the source gives.
        expected: The type the input takes.

    Example:
        problems({"inputs": {"n": {}}, "nodes": {
            "c": {"node": "count", "inputs": {"n": {"graph_input": "n"}}},
            "u": {"node": "upper", "inputs": {"text": {"sources": [{"node": "c", "output": "result"}]}}}
        }, "outputs": {"result": {"node": "u", "output": "result"}}})
    """
    return (
        f"'{source}' gives {got}, but '{node_id}.{input}' takes {expected}. "
        f"Wire an output that gives {expected}, or convert the value in a node in between."
    )


@COMPILE_PROBLEMS.problem
def type_mismatch_whole_table_or_list(
    node_id: NodeId,
    input: InputName,
    /,
    *,
    source: str,
    got: str,
    expected: str,
    kind: Literal["table", "list"],
) -> str:
    """A whole table or list is wired into an input that takes one value.

    A table or a list is one value. To call the node once for each row or item, put a node in between that returns the
    rows or items as a ``Series``, that is, a node declared ``-> Series[R]``. Then wire that node's result into the
    input, or one field of each row or item, like ``each.result.email``.

    Args:
        node_id: The node the edge leads into.
        input: The input.
        source: The edge's source, as text, like ``"a.result"``.
        got: The type the source gives.
        expected: The type the input takes.
        kind: Whether the source is a table or a list.

    Example:
        problems({"inputs": {"text": {}}, "nodes": {
            "c": {"node": "contacts", "inputs": {"text": {"graph_input": "text"}}},
            "u": {"node": "upper", "inputs": {"text": {"sources": [{"node": "c", "output": "result"}]}}}
        }, "outputs": {"result": {"node": "u", "output": "result"}}})
    """
    return (
        f"'{source}' is a whole {kind}, but '{node_id}.{input}' takes one {expected}. To call '{node_id}' once per row or item, "
        "put a node in between that returns them as a Series. Then wire its result, or one field of it."
    )


@COMPILE_PROBLEMS.problem
def type_mismatch_missing_column(
    node_id: NodeId,
    input: InputName,
    /,
    *,
    source: str,
    got: str,
    expected: str,
    column: str,
    column_type: str,
) -> str:
    """A table is wired into a ``Table[R]`` input, and the table lacks a column the input needs.

    To fix it, wire a table that has every column the input needs, or add the column in a node in between. Or type the
    input as a bare ``Table``, which takes any columns.

    Args:
        node_id: The node the edge leads into.
        input: The input.
        source: The edge's source, as text, like ``"a.result"``.
        got: The type the source gives.
        expected: The type the input takes.
        column: The first column the input needs that the table doesn't have.
        column_type: That column's type.

    Example:
        class Invoice(TypedDict):
            name: str
            amount: int


        @registry.node("total", title="Total", description="Adds up the amounts on all invoices.")
        def total(invoices: Table[Invoice]) -> int:
            return int(invoices["amount"].sum())


        problems({"inputs": {"text": {}}, "nodes": {
            "c": {"node": "contacts", "inputs": {"text": {"graph_input": "text"}}},
            "t": {"node": "total", "inputs": {"invoices": {"sources": [{"node": "c", "output": "result"}]}}}
        }})
    """
    return (
        f"'{node_id}.{input}' needs the column '{column}' ({column_type}), and '{source}' doesn't have it. "
        "Add the column in a node in between, or wire a table whose type has it."
    )


@COMPILE_PROBLEMS.problem
def type_mismatch_series_into_list(
    node_id: NodeId, input: InputName, /, *, source: str, got: str, expected: str, item: str
) -> str:
    """A ``Series`` output is wired into an input that takes a ``list``.

    An input that isn't a ``Series`` takes one item of a ``Series`` per call, so its node is called once per item,
    and one item isn't a list. A ``Series[T]`` input takes the whole ``Series`` as one list, as a ``list[T]``
    parameter does in plain Python.

    To fix it, declare the input ``Series[T]``. Its node then gets every item as one list.

    Args:
        node_id: The node the edge leads into.
        input: The input.
        source: The edge's source, as text, like ``"a.result"``.
        got: The type the source gives.
        expected: The type the input takes.
        item: The type of one item of the list the input takes, like ``str``.

    Example:
        @registry.node("bundle", title="Bundle", description="Joins words into one line.")
        def bundle(parts: list[str]) -> str:
            return " ".join(parts)


        problems(make_graph(words, bundle))
    """
    return (
        f"'{source}' gives {got}, but '{node_id}.{input}' takes {expected}. "
        f"To take every item as one list, declare the input Series[{item}] in place of {expected}."
    )


@COMPILE_PROBLEMS.problem
def type_mismatch_series_given_one_value(
    node_id: NodeId, input: InputName, /, *, source: str, got: str, expected: str, item: str
) -> str:
    """A ``Series`` or ``Table`` input is wired to an output that gives each call of its node one value.

    A ``Series[T]`` input takes a list: a ``Series`` output passed whole, or the values of a loop its node is outside,
    collected. A ``Table[R]`` input takes a table, or collects rows the same way. One value is never made into a
    list of one. An edge gives each call one value in two cases:

    - Its source is in no loop, so it has one value in the run. Inside a subgraph, that's a node the subgraph calls
      once each time it is called.
    - Its source is inside a loop that the input's node is inside too, because another input put it there. Each call
      is for one item, and the source has one value for that item. In the example, ``word`` puts ``rank`` inside the
      loop over ``words.result``, and ``loud`` is called once per word too.

    A subgraph puts every node inside it inside its own node's loops. So a ``Series`` input inside a subgraph wired
    to a node the subgraph calls once gets this problem when the subgraph's own record is compiled, and wherever the
    subgraph is used.

    To fix it, give the input a ``Series``. There are three ways:

    - If the node takes one value per call, declare the input as one ``T``.
    - If it should get every item of the loop, collect them first in a node outside the loop, one that takes only
      that ``Series``, such as ``series-collect`` in ``syv-conductor-nodes``, and wire that node's result in.
    - If the node has an option for one value, use it. ``table-collect`` in ``syv-conductor-nodes`` takes a column
      that is the same for every row in ``constant_columns``.

    Args:
        node_id: The node the edge leads into.
        input: The input.
        source: The edge's source, as text, like ``"a.result"``.
        got: The type the source gives.
        expected: The type the input takes.
        item: The type of one item of the list the input takes, like ``str`` or ``Any``. The row type for a table, like ``row``.

    Example:
        @registry.node("rank", title="Rank", description="Ranks a word among all the words.")
        def rank(word: str, everyone: Series[str]) -> int:
            return sorted(everyone).index(word.upper())


        problems(make_graph(words, ("loud", upper), rank, edges=[
            ("words.result", "loud.text"), ("words.result", "rank.word"), ("loud.result", "rank.everyone"),
        ]))
    """
    return (
        f"'{source}' gives each call of '{node_id}' one {got}, but '{node_id}.{input}' takes a Series of {item}. "
        "To give it every item of a loop, collect them first in a node outside the loop that takes a Series. "
        f"Else make it an input that takes one {item}."
    )


@COMPILE_PROBLEMS.problem
def input_has_no_value(node_id: NodeId, input: InputName, /) -> str:
    """An input with no default gets no value from the graph record: no edge, no constant and no graph input.

    To fix it, wire an edge into it, or give it a constant. Or make it a graph input, like
    ``{"graph_input": "name"}``, so the caller gives its value.

    Args:
        node_id: The node.
        input: The input.

    Example:
        problems({"nodes": {"g": {"node": "greet", "inputs": {"name": {"constant": "Ida"}}}}})
    """
    return f"'{input}' gets no value. Wire an edge into it, give it a constant, or make it a graph input."


@COMPILE_PROBLEMS.problem
def input_has_no_value_constant_only(node_id: NodeId, input: InputName, /) -> str:
    """An input that only takes a constant has no default, and the graph record gives it no constant.

    An input whose description says ``constant_only`` gets its value from the graph record when the graph is compiled.
    No edge or caller can give it one.

    To fix it, give it a constant.

    Args:
        node_id: The node.
        input: The input.

    Example:
        problems({"nodes": {
            "pick": {"node": "pick"}
        }})
    """
    return f"'{input}' gets no value, and it only takes a constant. Give it one."


@COMPILE_PROBLEMS.problem
def input_takes_only_a_constant(
    node_id: NodeId, input: InputName, /, *, given: Literal["sources", "graph_input"]
) -> str:
    """The graph record wires an edge or a graph input into an input that only takes a constant.

    An input whose description says ``constant_only`` gets its value from the record's constant, or from its default.
    It never gets one from an edge or a caller. ``ctx.given`` says what the record gives it instead.

    To fix it, give it a constant, like ``{"constant": ...}``. Or leave it out, so it takes its default.

    Args:
        node_id: The node.
        input: The input.
        given: The record's key for what it gives the input: ``sources`` for edges, or ``graph_input``.

    Example:
        problems({"inputs": {"text": {}}, "nodes": {
            "u": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
            "pick": {"node": "pick", "inputs": {"names": {"sources": [{"node": "u", "output": "result"}]}}}
        }})
    """
    return f"'{input}' only takes a constant, not an edge or a graph input. Give it a constant."


@COMPILE_PROBLEMS.problem
def graph_input_used_two_ways(node_id: NodeId, input: InputName, /, *, graph_input: str) -> str:
    """An input takes a graph input, and its type doesn't fit that of another input of the same graph input.

    Each input a graph input feeds reads the caller's value by its own type. So the graph input has the type of one of
    those inputs: one whose every value each of the others takes, converting it where an edge would. ``int`` beside
    ``float``, ``Any`` or ``int | None`` is ``int``, and ``int`` beside ``Annotated[int, Param(ge=0)]`` is the one with
    the limit.

    This problem says that the inputs have no such type. ``int`` and ``str`` have none. Nor do ``ge=0`` and ``le=9``,
    or ``Literal["a", "b"]`` and ``Literal["b", "c"]``, since each has values the other refuses. A limit and choices are
    compared only for being the same, so ``ge=0`` and ``ge=5`` have none either. ``Series[int | None]`` and
    ``Series[int] | None`` do take each other's values, but only by leaving a ``None`` out, and nothing says whether a
    caller may give a ``None`` item or no list.

    The first input, in the order the nodes run in, is taken as right, unless it fits one further on. The problem is on
    each input that doesn't fit that one. A title, a description or a widget is never in question, and
    nor is the default, which is the record's.

    To fix it, give each input a graph input of its own, change their types so that one of them fits the others, or say
    the graph input's type in the record, as in ``{"x": {"type": "int"}}``. Then each input is held to that type.

    Args:
        node_id: The node of the input that doesn't fit.
        input: The input that doesn't fit.
        graph_input: The graph input's name.

    Example:
        problems({"inputs": {"x": {}}, "nodes": {
            "u": {"node": "upper", "inputs": {"text": {"graph_input": "x"}}},
            "c": {"node": "count", "inputs": {"n": {"graph_input": "x"}}},
        }})
    """
    return f"'{input}' takes a graph input that also feeds an input of another type, and neither type is known to suit both. Give each input a graph input of its own, or say the graph input's type in the graph record."


@COMPILE_PROBLEMS.problem
def unknown_graph_input(*loc: str | int, graph_input: str) -> str:
    """A call gives a value for a graph input the graph doesn't have, or a node's input takes one the graph record
    doesn't declare.

    A record declares each graph input once, under ``inputs``, with its default if it has one, as in
    ``{"inputs": {"text": {}}}``. An entry like ``{"graph_input": "text"}`` on a node's input then names it.

    To fix it, use the name of one of the graph's inputs, which ``graph.inputs`` has. Or declare this one, and name it
    on the node's input that takes it: a graph input that none takes is ``graph_input_not_used``. In Python,
    ``make_graph`` does both for each input that has to be given a value. One whose node has a default is left out, so
    name it: ``make_graph(cut, inputs={"n": "cut.n"})``.

    Args:
        loc: The path to the name in the call, ``"inputs"`` and the name, or in the graph record, to the node's input.
        graph_input: The name the graph has no input of.

    Example:
        problems({"nodes": {
            "u": {"node": "upper", "inputs": {"text": {"graph_input": "letter"}}}
        }})
    """
    return f"The graph has no input '{graph_input}'. Use the name of one of its inputs, or declare '{graph_input}' under the graph's inputs and name it as the graph_input of the node's input that takes it."


@COMPILE_PROBLEMS.problem
def graph_input_not_used(graph_input: GraphInputName, /) -> str:
    """The graph record declares a graph input with no type, and no input takes it.

    Without a ``type`` in the record, a graph input has the type of the inputs it feeds. One that feeds none has no
    type, so a value given for it can't be checked.

    To fix it, name it on an input, as in ``{"graph_input": "text"}``, or remove it from ``inputs``. Or give it a type, as in ``{"spare": {"type": "str"}}``.

    Args:
        graph_input: The graph input's name.

    Example:
        problems({"inputs": {"text": {}, "spare": {}}, "nodes": {
            "u": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}}
        }})
    """
    return f"The graph input '{graph_input}' is declared with no type, and no input takes it. Name it on an input, give it a type, or remove it."


@COMPILE_PROBLEMS.problem
def graph_input_default_invalid(
    graph_input: GraphInputName,
    /,
    *,
    reason: str,
    errors: list[dict[str, Any]],
    column: str | None = None,
) -> str:
    """The default the graph record declares for a graph input isn't a value of its type.

    The default is read strictly from its JSON form, as the value a caller gives is, so ``"3"`` is no ``int``. Without a
    ``type`` in the record, the type is that of an input the graph input feeds.

    ``ctx.reason`` and ``ctx.errors`` say what was refused, just as they do for ``invalid_value``.

    To fix it, give a default of that type, or leave it out, so that every caller gives a value.

    Args:
        graph_input: The graph input's name.
        reason: Why the default is refused, without quoting it.
        errors: pydantic's list of what it refused, without the value.
        column: For a table, the column of the first value refused.

    Example:
        problems({"inputs": {"n": {"default": "many"}}, "nodes": {
            "c": {"node": "count", "inputs": {"n": {"graph_input": "n"}}}
        }})
    """
    return f"The default of the graph input '{graph_input}' isn't valid: {reason.rstrip('.')}. Give it a default of the graph input's type."


@COMPILE_PROBLEMS.problem
def graph_input_type_invalid(
    graph_input: GraphInputName,
    /,
    *loc: str | int,
    type: str,
    reason: str,
    errors: list[dict[str, Any]],
) -> str:
    """The graph record declares a type for a graph input that no input of a node can have.

    A graph input's type is held to the rules of ``@node``. So a ``Series`` of ``Series`` is refused, and so is a table
    with a column a table doesn't keep. An id that names no type is ``unknown_type``.

    A table's column is held to them one by one, so each column with a fault has a problem of its own. The nodes that
    take the graph input can't be called.

    To fix it, change what ``reason`` names in the graph input's ``type`` or ``columns``.

    Args:
        graph_input: The graph input's name.
        loc: ``"type"``, or for a table's column ``"columns"``, its index and ``"type"``.
        type: The type the record declares there, such as ``"Series[Series[int]]"``.
        reason: Why ``@node`` refuses it, and what to write in its place.
        errors: What is wrong with it, as one error whose ``type`` is that of ``@node``'s refusal, such as
            ``nested_series`` or ``table_cell_not_kept``.

    Example:
        problems({"inputs": {"groups": {"type": "Series[Series[int]]"}}})
    """
    return f"The graph input '{graph_input}' can't be of type {type}: {reason.rstrip('.')}."


@COMPILE_PROBLEMS.problem
def union_members_alike_bound(
    node_id: NodeId, /, *, variable: str, type: str, member: str, alike: str
) -> str:
    """A type variable of a node becomes a union with two members JSON can't tell apart.

    Take ``either[T](a: T, b: T) -> T``. Wired from a ``str`` output and a ``date`` output, ``T`` becomes
    ``str | date``. A run keeps every value as JSON, so a ``date`` it returned would read back from a saved run as
    a ``str``. Two models that both declare only ``name`` would read back as the first. It is the rule a declared
    type is held to (``union_members_alike``), for the union of what arrives at the node.

    To fix it, give the inputs that share the variable values of one type, or of types JSON writes as different
    kinds, like ``int`` and ``str``.

    Args:
        node_id: The node.
        variable: The type variable, such as ``T``.
        type: The union it becomes, or the field of a class in it that holds the alike union.
        member: One of the two members, such as ``str``.
        alike: The other, such as ``date``.

    Example:
        from datetime import date


        @registry.node("today", title="Today", description="Returns a fixed day.")
        def today() -> date:
            return date(2026, 1, 2)


        @registry.node("either", title="Either", description="Returns the first of two values.")
        def either[T](a: T, b: T) -> T:
            return a


        problems({"inputs": {"text": {}}, "nodes": {
            "u": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
            "t": {"node": "today"},
            "e": {"node": "either", "inputs": {
                "a": {"sources": [{"node": "u", "output": "result"}]},
                "b": {"sources": [{"node": "t", "output": "result"}]}
            }}
        }})
    """
    return (
        f"What arrives at '{node_id}' makes {variable} of type {type}, whose members {member} and {alike} a saved run "
        "can't tell apart, since JSON writes them alike. Give it values of one type, or of types JSON writes as different kinds."
    )


@COMPILE_PROBLEMS.problem
def unknown_input(node_id: NodeId, input: InputName, /, *, version: int) -> str:
    """A constant or an edge is for an input the node doesn't have.

    ``registry.describe()`` has the inputs the node's newest version declares. ``graph.describe()`` has those of the
    version in the graph and those its hook added, but shows none for a node whose hook failed, or wasn't called for a
    value it reads. That value may be what the wrong name was meant for.

    The inputs are those of the version the record names, and a node that names none is version 1. So a name that only a
    newer version has is refused too, and ``ctx.version`` says which one was read.

    To fix it, use the name of one of that version's inputs, or remove the entry. Where the name is a newer version's,
    write that ``version`` on the node. If a newer version of the node renamed the input, ``registry.upgrade`` moves the
    constant to the new name.

    Args:
        node_id: The node.
        input: The name that isn't an input of the node.
        version: The version of the node definition the node was read as.

    Example:
        problems({"inputs": {"text": {}}, "nodes": {
            "u": {"node": "upper", "inputs": {"txt": {"constant": "a"}, "text": {"graph_input": "text"}}}
        }, "outputs": {"result": {"node": "u", "output": "result"}}})
    """
    return (
        f"'{node_id}' is version {version} of its node, which has no input '{input}'. Use the name of one of its inputs, "
        f"or remove '{input}' from the node. A node saved without a version is version 1, and registry.describe() has "
        "the inputs of the newest."
    )


@COMPILE_PROBLEMS.problem
def unknown_node(node_id: NodeId, /, *, node: str) -> str:
    """A node in the graph record names a node definition the registry doesn't have.

    To fix it, use one the registry has, which ``registry.describe()`` lists. Or add the missing one to the registry the
    graph is compiled with.

    Args:
        node_id: The node.
        node: The id of the node definition it names.

    Example:
        problems({"nodes": {
            "m": {"node": "send-mail"}
        }})
    """
    return f"The registry has no node '{node}'. Add it to the registry, or use one that registry.describe() lists."


@COMPILE_PROBLEMS.problem
def unknown_output(*loc: str | int, source: str) -> str:
    """An edge, or a graph output, reads an output that its node doesn't have.

    An edge that names a field the output's value doesn't have is ``unknown_output_field``.

    A function that returns a dataclass has one output per field, and none called ``result``: ``-> Size`` gives ``w``
    and ``h``. That goes for a dataclass passed on, too. ``@host_type`` on the dataclass makes it one value, the output
    ``result``.

    To fix it, name one of the node's outputs, or remove the edge or the graph output. ``graph.describe()`` lists them,
    for the graph it is in: inside a subgraph, that is the subgraph's own graph.

    Args:
        loc: The path to what reads it: ``"nodes"``, the node, ``"inputs"`` and the input for an edge, or ``"outputs"``
            and the name for a graph output.
        source: The output it reads, as text, like ``"a.result"``.

    Example:
        problems({"inputs": {"text": {}}, "nodes": {
            "a": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
            "b": {"node": "upper", "inputs": {"text": {"sources": [{"node": "a", "output": "loud"}]}}}
        }, "outputs": {"result": {"node": "b", "output": "loud"}}})
    """
    return f"'{source}' isn't an output of its node. Name one of the node's outputs, which its graph's describe() lists, or remove what reads '{source}'."


@COMPILE_PROBLEMS.problem
def unknown_output_field(node_id: NodeId, input: InputName, /, *, source: str, field: str) -> str:
    """An edge reads one field of an output's value, and the value has no field by that name.

    An edge may name one field of the value an output gives, like ``node.output.field``. The fields are those the
    output's type declares. A text or a number has none.

    To fix it, read one of those fields, or wire the whole output. The output's ``json_schema`` in
    ``graph.describe()`` names them, unless the host's class writes a JSON schema of its own without them. In the
    example, ``a.result`` is a text.

    Args:
        node_id: The node the edge leads into.
        input: The input it leads into.
        source: The edge's source, as text, like ``"a.result.email"``.
        field: The field the edge names.

    Example:
        problems({"inputs": {"text": {}}, "nodes": {
            "a": {"node": "upper", "inputs": {"text": {"graph_input": "text"}}},
            "b": {"node": "upper", "inputs": {"text": {"sources": [{"node": "a", "output": "result", "field": "email"}]}}}
        }, "outputs": {"result": {"node": "b", "output": "result"}}})
    """
    return (
        f"'{source}' reads the field '{field}', which that output's value doesn't have. "
        "Read a field its type declares, or wire the whole output."
    )


@COMPILE_PROBLEMS.problem
def unknown_output_field_of_whole_table_or_list(
    node_id: NodeId,
    input: InputName,
    /,
    *,
    source: str,
    field: str,
    kind: Literal["table", "list"],
) -> str:
    """An edge's source names a field of a whole table or list.

    A table or a list is one value, so it has no field to wire. To fix it, put a node after it that returns its rows or
    items as a ``Series``, that is, a node declared ``-> Series[R]``. Then wire the field from that node's result, like
    ``each.result.email``.

    Args:
        node_id: The node the edge leads into.
        input: The input it leads into.
        source: The edge's source, as text, like ``"a.result"``.
        field: The field the edge names.
        kind: Whether the source is a table or a list.

    Example:
        problems({"inputs": {"text": {}}, "nodes": {
            "c": {"node": "contacts", "inputs": {"text": {"graph_input": "text"}}},
            "u": {"node": "upper", "inputs": {"text": {"sources": [{"node": "c", "output": "result", "field": "email"}]}}}
        }, "outputs": {"result": {"node": "u", "output": "result"}}})
    """
    return (
        f"'{source}' names a field of a whole {kind}, and a whole {kind} has no fields to wire. Put a node after it that returns its rows "
        "or items as a Series. Then wire the field from that node's result."
    )


@COMPILE_PROBLEMS.problem
def unknown_type(graph_input: GraphInputName, /, *loc: str | int, type: str) -> str:
    """The type the graph record declares for a graph input, or for a column of it, has an id that names no type.

    Conductor's own types, such as ``int`` and ``Table``, are always there. A host's are those of the registry: each one
    a node of it uses, and each one it names (``NodeRegistry(types=[...])``).

    The nodes that take the graph input can't be called.

    To fix it, write the id as ``registry.describe()`` lists it. Or add the type to the registry the graph is compiled
    with.

    Args:
        graph_input: The graph input's name.
        loc: ``"type"``, or for a table's column ``"columns"``, its index and ``"type"``.
        type: The id that names no type.

    Example:
        problems({"inputs": {"count": {"type": "Series[integer]"}}})
    """
    return f"The registry has no type '{type}', which the graph input '{graph_input}' declares. Write the id of a type that registry.describe() lists or of one of conductor's own, such as int, or add the type to the registry."


@COMPILE_PROBLEMS.problem
def unknown_version(node_id: NodeId, /, *, node: str, version: int, newest: int) -> str:
    """A node in the graph record names a version its node definition doesn't have.

    To fix it, use a version the node definition has. ``registry.upgrade(record, node_id)`` moves a saved node to the
    newest version.

    Args:
        node_id: The node.
        node: The id of its node definition.
        version: The version the graph record names.
        newest: The newest version of the node definition.

    Example:
        problems({"inputs": {"text": {}}, "nodes": {
            "u": {"node": "upper", "version": 9, "inputs": {"text": {"graph_input": "text"}}}
        }, "outputs": {"result": {"node": "u", "output": "result"}}})
    """
    return f"'{node}' has no version {version}. The newest is {newest}."
