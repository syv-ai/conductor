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

`control-choose` keeps `if_true` and `if_false`. This rewrites a record from 4.7, as the JSON you stored. Run it on each graph, also on those you use as subgraphs. A graph with `text-join` needs it too, though it compiles without, since the default is another:

```python
from copy import deepcopy
from typing import Any

OUTPUTS = {
    "control-decide": {"if_true": "then", "if_false": "else"},
    "control-switch": {"other": "else"},
}


def for_5_0(record: dict[str, Any]) -> dict[str, Any]:
    """Returns a graph record of conductor 4.7 as 5.0 reads it.

    Raises:
        ValueError: A ``control-switch`` has a case called ``else``, the name of its last output in 5.0.
    """
    new = deepcopy(record)
    nodes = new.get("nodes", {})
    used = {node_id: node["node"] for node_id, node in nodes.items()}

    def rename(source: dict[str, Any]) -> None:
        names = OUTPUTS.get(used.get(source["node"], ""), {})
        source["output"] = names.get(source["output"], source["output"])

    for node_id, node in nodes.items():
        inputs = node.setdefault("inputs", {})
        cases = inputs.get("cases", {}).get("constant")
        if node["node"] == "control-decide":
            node["node"] = "control-if"
            if "when" in inputs:
                inputs["then"] = inputs.pop("when")
        elif node["node"] == "control-switch" and isinstance(cases, list):
            if "else" in cases:
                raise ValueError(f"{node_id} has a case called 'else'. Give it another name first.")
            inputs["cases"] = {
                "constant": [{"name": case} if isinstance(case, str) else case for case in cases]
            }
        elif node["node"] == "text-join":
            inputs.setdefault("separator", {"constant": ", "})
        for entry in inputs.values():
            for source in entry.get("sources", []):
                rename(source)
    for output in new.get("outputs", {}).values():
        rename(output)
    return new
```

A case called `else` is refused, since its edges would become those of the output that was `other`. Rename the case in the 4.7 record first, in `cases`, in the edges and graph outputs that read it, and in whatever gives `case`.

Then compile each graph and look at its `problems`. Three things need a person:

- A `separator` that isn't one of the five is `invalid_value`. Pick one of them, or use a node of your own.
- An empty `cases` is `invalid_value`, where it ran. Every value went to `other`, so wire what gives `value` past the node.
- A graph input or an edge that gives `separator` may bring a text off the list. Where conductor can't know the text before a run, no problem says so, and it is refused when the graph runs.

## Saved runs

A run belongs to the graph it was made from. One saved from a graph you rewrote, or from a graph that uses it as a subgraph at any depth, is `saved_run_of_another_graph`, as after any edit. So finish or cancel the runs that wait before you deploy. A run whose `separator` is a text off the list can't be read either, whether the graph or the caller gave it. The runs of every other graph carry on: fingerprints and the saved form are the same.

## The rest

| What changes | What to do |
|---|---|
| In Python, `control.decision` is `control.if_`, and `control.Decided` is gone. | Rename it. |
| `make_graph` works out the ports a node's hooks give, and makes graph inputs and outputs of them. | Take out what you named in `inputs=` and `outputs=` only for that. A record written with some of a hook's outputs in `outputs=` has the others too. |
| Titles you give `control-decide` in `registry.with_titles`. | Give them to `control-if`, by the names above. The old id is refused where the registry is built, but an old name of a port, such as `when`, isn't: it titles nothing. |
| A parameter annotated `type` of your own `compute_outputs` hook gets the type of a graph input too, where it got `Any`. | Nothing, unless the hook relies on `Any`: its outputs may have a type now, so an edge from them that doesn't fit is a problem of the graph. |
| `case_named_other` is gone. | `case_name_taken` stands for it, with the name in `ctx.case`. |
| A type with a part that names what isn't defined, such as a field `to: "Adress"`, is `type_not_supported_name_not_defined`. | Look for `type_not_supported` in your own words for problems. The name is in `ctx.name`. |
