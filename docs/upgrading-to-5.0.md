# Upgrading from 4.x to 5.0

This page is for a host that runs conductor 4.7: a registry with nodes of its own, stored graph records and saved runs. On 3.0, [upgrade to 4.0](upgrading-to-4.0.md) first. The [changelog](https://github.com/syv-ai/conductor/blob/main/CHANGELOG.md) has the reason for each change and every detail.

5.0 changes three of the ready-made nodes. A host that doesn't use `control-decide`, `control-switch` or `text-join` has [the rest](#the-rest) alone to read.

## Stored graphs

| Node | 4.7 | 5.0 |
|---|---|---|
| `control-decide` | the node | `control-if` |
| | the input `when` | `then` |
| | the outputs `if_true` and `if_false` | `then` and `else` |
| `control-switch` | `cases` is `["invoice", "receipt"]` | `[{"name": "invoice"}, {"name": "receipt"}]` |
| | the output `other` | `else` |
| `text-join` | with no `separator`, the parts are joined by `", "` | by a blank line |
| | any `separator` | one of `"\n\n"`, `"\n"`, `" "`, `", "` and `""` |

`control-choose` keeps `if_true` and `if_false`. This rewrites a record from 4.7, as the JSON you stored. Run it once on each graph, also on those you use as subgraphs, since `text-join` with no `separator` is a right graph in both:

```python
from copy import deepcopy
from typing import Any

OUTPUTS = {
    "control-decide": {"if_true": "then", "if_false": "else"},
    "control-switch": {"other": "else"},
}


def for_5_0(record: dict[str, Any]) -> dict[str, Any]:
    """Returns a graph record of conductor 4.7 as 5.0 reads it."""
    new = deepcopy(record)
    used = {node_id: node["node"] for node_id, node in record["nodes"].items()}

    def rename(source: dict[str, Any]) -> None:
        names = OUTPUTS.get(used.get(source["node"], ""), {})
        source["output"] = names.get(source["output"], source["output"])

    for node in new["nodes"].values():
        inputs = node.setdefault("inputs", {})
        if node["node"] == "control-decide":
            node["node"] = "control-if"
            if "when" in inputs:
                inputs["then"] = inputs.pop("when")
        elif node["node"] == "control-switch" and "constant" in inputs.get("cases", {}):
            inputs["cases"] = {"constant": [{"name": case} for case in inputs["cases"]["constant"]]}
        elif node["node"] == "text-join":
            inputs.setdefault("separator", {"constant": ", "})
        for entry in inputs.values():
            for source in entry.get("sources", []):
                rename(source)
    for output in new.get("outputs", {}).values():
        rename(output)
    return new
```

Then compile each graph and look at its `problems`. Three things need a person:

- A `separator` that isn't one of the five is `invalid_value`. Pick one of them, or use a node of your own.
- A case called `else` is `case_name_taken`, and one with a `.`, `/`, `@` or `~` in it is `case_name_invalid`. Both are the `ctx.error` of a `compute_hook_failed`. Give the case another name, and put what a person reads in its `title`.
- A graph input or an edge that gives `separator` compiles, and a text off the list is refused when the graph runs.

## Saved runs

A run belongs to the graph it was made from. One saved from a graph you rewrote is `saved_run_of_another_graph`, as after any edit, so finish or cancel the runs that wait before you deploy. The runs of every other graph carry on: fingerprints and the saved form are the same.

## The rest

| What changes | What to do |
|---|---|
| In Python, `control.decision` is `control.if_`, and `control.Decided` is gone. | Rename it. `make_graph` finds the ports of `control-if` only when the graph is compiled, so name them in `inputs=` and `outputs=`. |
| `case_named_other` is gone. | `case_name_taken` stands for it, with the name in `ctx.case`. |
| A type with a field written as text that names nothing is `type_not_supported_name_not_defined`. | Look for `type_not_supported` in your own words for problems. The name is in `ctx.name`. |
