"""Checks that every node in ``conductor_nodes`` must pass, run over the whole registry at once."""

import re
from pathlib import Path
from types import ModuleType
from typing import Any

import conductor_nodes
import pytest
from conductor import Graph, NodeRegistry, Run, make_graph
from conductor.testing import check_registry

#: The package's modules, one per category, as its ``__all__`` lists them.
MODULES = [
    module
    for name in conductor_nodes.__all__
    if isinstance(module := getattr(conductor_nodes, name), ModuleType)
]
#: ``conductor_nodes.registry``, which has every node, and each module's own.
REGISTRIES = [conductor_nodes.registry, *(module.registry for module in MODULES)]

#: Sample inputs for each node, one dict per call. ``check_registry`` runs the node on each of them. The nodes here
#: only compute, with no outside service, so every one of them can have an example.
EXAMPLES = {
    "text-uppercase": [{"text": "hi"}],
    "text-lowercase": [{"text": "HI"}],
    "text-trim": [{"text": " hi "}],
    "text-length": [{"text": "hi"}],
    "text-concat": [{"a": "a", "b": "b", "separator": "-"}],
    "text-replace": [{"text": "a b", "needle": "b", "replacement": "c"}],
    "text-split": [{"text": "a\nb"}],
    "text-template": [
        {"template": "Dear {{name}}, pay {{amount}} kr.", "name": "Ida", "amount": 250}
    ],
    "text-list": [{"items": ["a", "b"]}],
    "text-join": [{"parts": ["a", "b"]}],
    "text-reverse": [{"text": "ab"}],
    "math-add": [{"a": 1, "b": 2}],
    "math-subtract": [{"a": 1, "b": 2}],
    "math-multiply": [{"a": 2, "b": 3}],
    "math-divide": [{"a": 1, "b": 4}],
    "math-modulo": [{"a": 7, "b": 4}],
    "math-round": [{"value": 3.14159, "decimals": 2}],
    "math-min": [{"values": [3, 1, 2]}],
    "math-max": [{"values": [3, 1, 2]}],
    "math-abs": [{"value": -2}],
    "logic-compare": [
        {"value": 3, "relation": "greater", "other": 2},
        {"value": "Hi", "relation": "starts_with", "other": "h", "ignore_case": True},
        {"value": None, "relation": "is_empty"},
    ],
    "logic-all": [{"count": 2, "value_1": True, "value_2": False}],
    "logic-any": [{"count": 2, "value_1": True, "value_2": False}],
    "logic-not": [{"value": True}],
    "json-parse": [{"text": '{"a": [1, 2]}'}],
    "json-stringify": [{"value": {"b": 1, "a": 2}, "sort_keys": True}],
    "json-get": [{"value": {"items": [{"id": "a"}]}, "path": "items.0.id"}],
    "regex-match": [{"text": "a1", "pattern": r"\d"}],
    "regex-replace": [{"text": "a1b2", "pattern": r"\d", "replacement": "-"}],
    "regex-extract": [{"text": "a1b22", "pattern": r"\d+"}],
    "control-if": [
        {"value": "x", "then": False},
        {
            "value": 7,
            "cases": [{"name": "large", "title": "More than 1.5 million"}, {"name": "seven"}],
            "large": False,
            "seven": True,
        },
    ],
    "control-switch": [
        {"value": 1, "case": "3.5", "cases": [{"name": "a"}, {"name": "b", "equals": "3.5"}]},
        {"value": 1, "case": "z", "cases": [{"name": "a"}]},
    ],
    "control-choose": [{"when": True, "then": "a", "otherwise": "b"}],
    "control-default": [{"value": None, "fallback": "x"}, {"value": "y", "fallback": "x"}],
    "series-split": [{"value": ["a", "b"]}],
    "series-collect": [{"values": ["a", "b"]}],
    "series-stack": [{"tables": [[{"name": "Ann"}], [{"name": "Bo"}]]}],
    "table-collect": [{"rows": [{"name": "Ann"}], "constant_columns": ["team"], "team": "red"}],
}


def test_the_whole_registry_passes_check_registry() -> None:
    assert check_registry(conductor_nodes.registry, examples=EXAMPLES) == []


def test_a_host_that_adds_the_nodes_needs_no_example_for_them() -> None:
    """A host's one test of its own registry checks the ready-made nodes too, which it has no examples for."""
    for ready_made in REGISTRIES:
        host = NodeRegistry()
        host.add_subregistry(ready_made)
        assert check_registry(host) == []


@pytest.mark.parametrize(
    ("node_id", "constants", "added"),
    [
        ("control-if", {}, ["then"]),
        ("text-template", {"template": "Dear {{name}}"}, ["name"]),
        ("logic-all", {"count": 3}, ["value_1", "value_2", "value_3"]),
        (
            "table-collect",
            {"columns": ["greeting"], "constant_columns": ["file"]},
            ["greeting", "file"],
        ),
    ],
)
def test_an_input_that_a_constant_adds_says_what_to_give_it(
    node_id: str, constants: dict[str, Any], added: list[str]
) -> None:
    """A person reads it in an editor, and a model that is given the node as a tool. No test asks for a text on every
    input: some need none beside their name, and one written for a test would say nothing."""
    registry = conductor_nodes.registry
    places = {f"{node_id}.{name}": value for name, value in constants.items()}
    graph = Graph.compile(make_graph(registry[node_id], constants=places), registry)

    described = {
        each.port.name: each.port for each in graph.describe().nodes[node_id].inputs.values()
    }
    assert all(described[name].description for name in added)


def test_every_node_has_an_example_so_no_body_goes_untried() -> None:
    assert set(conductor_nodes.registry) == set(EXAMPLES)


def test_each_module_is_one_category_and_the_package_registry_has_the_nodes_of_every_module() -> (
    None
):
    assert sum(len(module.registry) for module in MODULES) == len(conductor_nodes.registry)
    for module in MODULES:
        (category,) = {d.category for d in module.registry.values()}
        assert category, module.__name__
        assert set(conductor_nodes.registry.filter(lambda d, c=category: d.category == c)) == set(
            module.registry
        )


def test_every_version_of_every_node_costs_nothing_as_the_package_promises() -> None:
    for registry in REGISTRIES:
        for definition in registry.values():
            for version in definition.versions.values():
                assert version.policy.costs_nothing, (version.id, version.version)


def test_an_estimate_counts_the_calls_after_a_split_before_any_costly_call() -> None:
    registry = NodeRegistry()
    registry.add_subregistry(conductor_nodes.registry)

    @registry.node(
        "costly", title="Costly", description="Stands for a node whose call costs something."
    )
    def costly(item: str) -> str:
        return item

    graph = Graph.compile(
        make_graph(
            conductor_nodes.series.split, costly, edges=[("series-split.result", "costly.item")]
        ),
        registry,
    )
    estimated = Run(graph, {"value": ["a", "b", "c"]}).estimate_sync()

    costly_calls = estimated.nodes["costly"]
    assert (costly_calls.finished, costly_calls.total) == (0, 3)


def test_the_readme_lists_every_node_of_each_module_as_the_package_describes_it() -> None:
    """Each module's part of the list has its category, and one line per node with its title and description."""
    readme = Path(__file__).parents[2] / "packages" / "conductor-nodes" / "README.md"
    listed = readme.read_text().partition("## The nodes\n")[2].partition("\n## ")[0]
    parts = re.split(
        r"^\*\*`conductor_nodes\.(\w+)`\*\* \(category `(\w+)`\).*$", listed, flags=re.M
    )[1:]

    assert {
        (name, category): re.findall(r"^- .*$", lines, re.M)
        for name, category, lines in zip(parts[::3], parts[1::3], parts[2::3], strict=True)
    } == {
        (
            module.__name__.rpartition(".")[2],
            next(iter(module.registry.describe().nodes.values())).category,
        ): [f"- `{node.id}`, {node.title}: {node.description}" for node in module.registry.values()]
        for module in MODULES
    }
