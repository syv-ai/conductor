"""Which loops a compiled node is in. A loop here means a node called once for each item of a list.

The example graph used in this file::

    lines(text: str) -> Series[str]            # called once; returns ["a", "b"]
    shout(line: str, mark: str = "!") -> str   # wired to lines.result: called once per line
    join(texts: Series[str]) -> str            # wired to shout.result: called once, with ["A!", "B!"]

``shout.line`` gets one item of ``lines.result`` per call, and ``join.texts`` collects what ``shout`` returned for
every line. So ``shout`` is inside the loop over ``lines.result``, and ``lines`` and ``join`` are in no loop.

Only the declared types decide the loops, never the values:

- An input that takes one ``T``, wired to an output declared ``Series[T]``, gets one item per call. Its node is
  inside the loop over that output. A ``Table`` input wired to a ``Series`` of tables gets one table per call.
- An input wired to an output of a node outside the loop gets the same value on every call inside it. That's an
  outer value.
- An input declared ``Series[T]``, or a ``Table[R]`` wired to rows, collects. What it's wired to must be inside
  a loop. It gets one value per item of the innermost of those loops, as a list, and its node is outside that loop.
  Wired to one value per call, because what it's wired to is in no loop or its node is inside that loop too, it gets
  the problem ``type_mismatch_series_given_one_value``. A ``Series`` output wired to it is passed whole.
- A node is inside the loops of the input that has the most. Every other input's loops must be the outermost of
  those, since the items of two different lists are never paired. An input whose loops aren't gets the problem
  ``series_not_nested``.
- A loop is named by the output it loops over. So every node that gets items of ``lines.result`` is in the same
  loop.

The full rules are in ``python -m conductor.about one-or-many``.
"""

from __future__ import annotations

from collections.abc import Mapping

from conductor._internal.base import NodePath, place_text
from conductor._internal.problem import Problem, compile_problems

from .edge_types import collects_and_expected_type, only_any, type_in_message
from .input import EdgeInput, Input, MissingInput, inside_a_subgraph_node


def node_loops(
    node_id: str, inputs: Mapping[str, Input]
) -> tuple[tuple[tuple[NodePath, str], ...], dict[str, Input], list[Problem]]:
    """Returns the loops a node is in, outermost first, its inputs with those the loops refuse made ``MissingInput``,
    and a problem for each refusal.

    A node is in the loops of the input that has the most. Then two kinds of input are refused, in this order:

    1. A ``Series`` or ``Table`` input that an edge gives one value per call (``_given_one_value``).
    2. An input whose loops aren't the outermost of the node's (``_not_nested``).

    Args:
        node_id: The node.
        inputs: The compiled input of each input of the node, by name, with the inputs whose edges can't be used
            together already refused.
    """
    # only an edge puts a node inside a loop
    loops = max((node_input.loops for node_input in inputs.values()), key=len, default=())
    changed, problems = _given_one_value(node_id, inputs, loops)
    kept = dict(inputs) | changed
    not_nested = _not_nested(node_id, kept, loops)
    for name in not_nested:
        kept[name] = MissingInput(kept[name].port)
    return loops, kept, [*problems, *not_nested.values()]


def _given_one_value(
    node_id: str,
    inputs: Mapping[str, Input],
    loops: tuple[tuple[NodePath, str], ...],
) -> tuple[dict[str, Input], list[Problem]]:
    """Finds the ``Series`` and ``Table`` inputs that an edge gives one value per call, and returns what each becomes.

    An edge gives each call one value when its value is made in no loop, or in no loop the node is outside.
    Say ``rank(line: str, everyone: Series[str])`` has ``line`` wired to ``lines.result`` and ``everyone`` to
    ``shout.result``, where ``shout`` is called once per line. ``line`` puts ``rank`` inside the loop over
    ``lines.result``, so a call of ``rank`` is for one line, and ``shout`` has one value for it. Wired to
    ``title.result``, made once, ``everyone`` would get one value too. Either way it gets
    ``type_mismatch_series_given_one_value`` and becomes ``MissingInput``.

    An edge from a ``Series`` output gives the whole list, and never one value. A ``Table`` input whose edges
    are all declared ``Any`` (``only_any``) takes their one value as a whole table.

    Returns:
        Each such input's new compiled input, by name, and the problem of each one refused.
    """
    changed: dict[str, Input] = {}
    problems: list[Problem] = []
    for name, node_input in inputs.items():
        sources = list(node_input.sources)
        if not sources:
            continue
        collects, item = collects_and_expected_type(node_input.port, sources)
        if not collects:
            continue
        one_value = [
            edge
            for edge in sources
            if not edge.per_item and loops[: len(edge.loops_of_value)] == edge.loops_of_value
        ]
        if not one_value:
            continue
        port = node_input.port
        if port.whole.row is not None and only_any(sources):
            changed[name] = EdgeInput(port, tuple(sources), sources[0].loops_of_value)
            continue
        problems.append(
            compile_problems.type_mismatch_series_given_one_value(
                node_id,
                name,
                source=str(one_value[0].wired_to),
                got=type_in_message(one_value[0].type, one_value[0].type.text),
                expected=type_in_message(port.whole, port.whole.text),
                item=type_in_message(item, item.text),
            )
        )
        changed[name] = MissingInput(port)
    return changed, problems


def _not_nested(
    node_id: str,
    inputs: Mapping[str, Input],
    loops: tuple[tuple[NodePath, str], ...],
) -> dict[str, Problem]:
    """Finds the inputs whose loops aren't the outermost of the node's ``loops``, and returns a problem for each.

    The items of two different lists are never paired, so such an input can't be used (``series_not_nested``).
    When one of the lists is returned inside a subgraph, no edge of this graph can fix it, and the problem says
    so.

    Returns:
        The problem of each input refused, by name.
    """
    refused: dict[str, Problem] = {}
    for name, node_input in inputs.items():
        if loops[: len(node_input.loops)] == node_input.loops:
            continue
        series = [loops[-1], node_input.loops[-1]]
        reading = next(n for n, other in inputs.items() if other.loops == loops)
        subgraphs = list(
            dict.fromkeys(node[0] for node, _ in series if inside_a_subgraph_node(node))
        )
        if subgraphs:
            refused[name] = compile_problems.series_not_nested_inside_subgraph(
                node_id,
                series=[place_text(*s) for s in series],
                inputs=[reading, name],
                subgraphs=subgraphs,
            )
        else:
            refused[name] = compile_problems.series_not_nested(
                node_id, series=[place_text(*s) for s in series], inputs=[reading, name]
            )
    return refused
