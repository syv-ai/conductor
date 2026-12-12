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
module whose nodes fail with a code of their own declares its kinds on a ``PROBLEMS`` of its own, beside the nodes. A
host that words problems in its own language finds each code there, with its sentence and its ``ctx`` keys::

    for kind in conductor_nodes.PROBLEMS:
        print(kind.code, kind.sentence)
"""

from conductor import NodeRegistry, ProblemCatalogue

from conductor_nodes import control, json_ops, logic, math, regex_ops, series, tables, text

registry = NodeRegistry()
for _module in (text, math, logic, json_ops, regex_ops, series, tables, control):
    registry.add_subregistry(_module.registry)

#: Every kind of problem the nodes fail with, in the order of the modules that declare them.
PROBLEMS = ProblemCatalogue.joined(
    math.PROBLEMS,
    logic.PROBLEMS,
    json_ops.PROBLEMS,
    regex_ops.PROBLEMS,
    tables.PROBLEMS,
    control.PROBLEMS,
)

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
