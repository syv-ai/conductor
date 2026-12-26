"""Ready-made nodes for conductor: text, numbers, yes or no, JSON, patterns, loops, tables and branches.

None of them call out to anything. They only work on the values they are given.

``registry`` has every node. Each module also has a ``registry`` of its own, so you can add all the nodes or
just some::

    import conductor_nodes
    from conductor import NodeRegistry

    mine = NodeRegistry()
    mine.add_subregistry(conductor_nodes.registry)               # everything
    mine.add_subregistry(conductor_nodes.text.registry)          # only the text nodes

Each module is one ``category``: ``control``, ``json``, ``logic``, ``math``, ``regex``, ``series``, ``table`` and
``text``. So ``conductor_nodes.registry.filter(lambda d: d.category == "math")`` gives the same nodes as
``conductor_nodes.math.registry``.

``PROBLEMS`` is the catalogue of every kind of problem the nodes fail with, such as ``division_by_zero``. Each
module declares the kinds its nodes fail with on a ``PROBLEMS`` of its own, beside the nodes. That of ``text`` is
empty. A host that words problems in its own language joins it with conductor's, and gives its sentences::

    problems = ProblemCatalogue.joined(conductor.PROBLEMS, conductor_nodes.PROBLEMS)
    danish = problems.with_sentences({"division_by_zero": "Man kan ikke dele med 0."})
"""

from conductor import NodeRegistry, ProblemCatalogue

from conductor_nodes import control, json_ops, logic, math, regex_ops, series, tables, text

#: The modules, one per category. Each has its nodes in ``registry`` and their kinds of problem in ``PROBLEMS``.
_MODULES = (text, math, logic, json_ops, regex_ops, series, tables, control)

registry = NodeRegistry()
for _module in _MODULES:
    registry.add_subregistry(_module.registry)

#: Every kind of problem the nodes fail with, in the order of the modules that declare them.
PROBLEMS = ProblemCatalogue.joined(*(module.PROBLEMS for module in _MODULES))

__all__ = [
    "PROBLEMS",
    "control",
    "json_ops",
    "logic",
    "math",
    "regex_ops",
    "registry",
    "series",
    "tables",
    "text",
]
