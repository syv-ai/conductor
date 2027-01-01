# Upgrading from 4.x to 5.0

This page is for a host that runs conductor 4.7: a registry with nodes of its own, stored graph records and saved runs. On 3.0, [upgrade to 4.0](upgrading-to-4.0.md) first. The [changelog](https://github.com/syv-ai/conductor/blob/main/CHANGELOG.md) has the reason for each change and every detail.

5.0 changes four of the ready-made nodes. A host that doesn't use `control-decide`, `control-choose`, `control-switch` or `text-join` has [the calls that run a graph](#the-calls-that-run-a-graph) and [the rest](#the-rest) alone to read.

## Stored graphs

| Node | 4.7 | 5.0 |
|---|---|---|
| `control-decide` | the node | `control-if` |
| | the input `when` | `then` |
| | the outputs `if_true` and `if_false` | `then` and `else` |
| `control-choose` | the inputs `if_true` and `if_false` | `then` and `otherwise` |
| `control-switch` | `cases` is `["invoice", "receipt"]` | `[{"name": "invoice"}, {"name": "receipt"}]` |
| | a case called `else` | `{"name": "else_case", "equals": "else"}` |
| | the output `other` | `else` |
| `text-join` | with no `separator`, the parts are joined by `", "` | by a blank line |
| | any `separator` | one of `"\n\n"`, `"\n"`, `" "`, `", "` and `""` |

This rewrites a record from 4.7, as the JSON you stored. Run it on each graph, also on those you use as subgraphs, and on one with `text-join` that compiles without it, since the default is another. Run it once, and only on records of 4.7: a record doesn't say which version it is of, and a `text-join` made for 5.0 with no `separator` would join by `", "` after it.

```python
from copy import deepcopy
from typing import Any

INPUTS = {
    "control-decide": {"when": "then"},
    "control-choose": {"if_true": "then", "if_false": "otherwise"},
}
OUTPUTS = {
    "control-decide": {"if_true": "then", "if_false": "else"},
    "control-switch": {"other": "else"},
}


def for_5_0(record: dict[str, Any]) -> dict[str, Any]:
    """Returns a graph record of conductor 4.7 as 5.0 reads it."""
    new = deepcopy(record)
    nodes = new.get("nodes", {})
    outputs = {node_id: dict(OUTPUTS.get(node["node"], {})) for node_id, node in nodes.items()}

    for node_id, node in nodes.items():
        names = INPUTS.get(node["node"], {})
        inputs = {names.get(name, name): entry for name, entry in node.get("inputs", {}).items()}
        node["inputs"] = inputs
        cases = inputs.get("cases", {}).get("constant")
        if node["node"] == "control-decide":
            node["node"] = "control-if"
        elif node["node"] == "control-switch" and isinstance(cases, list):
            new_cases = [{"name": case} if isinstance(case, str) else case for case in cases]
            if "else" in cases:
                name = "else_case"
                while name in cases:
                    name += "_"
                new_cases[cases.index("else")] = {"name": name, "equals": "else"}
                outputs[node_id]["else"] = name
            inputs["cases"] = {"constant": new_cases}
        elif node["node"] == "text-join":
            inputs.setdefault("separator", {"constant": ", "})

    entries = [entry for node in nodes.values() for entry in node["inputs"].values()]
    read = [source for entry in entries for source in entry.get("sources", [])]
    for source in [*read, *new.get("outputs", {}).values()]:
        names = outputs.get(source["node"], {})
        source["output"] = names.get(source["output"], source["output"])
    return new
```

A case called `else` gets the name `else_case`, and its edges with it. It still matches the text `else`, so what gives `case` stays as it is.

Then compile each graph and look at its `problems`. Four things need a person:

- A `separator` that isn't one of the five is `invalid_value`. Pick one of them, or use a node of your own.
- An empty `cases` is `invalid_value`, where it ran. Every value went to `other`, so wire what gives `value` past the node.
- A graph input or an edge that gives `separator` may bring a text off the list. Where conductor can't know the text before a run, no problem says so, and it is refused when the graph runs.
- A yes or no that may be `None`. `control-decide` took neither way then, and `control-choose` gave `None`. Now `control-if` takes `else` and `control-choose` gives `otherwise`, and no problem says so. To keep neither way, give the `control-if` a first case `missing`, wired from a `logic-compare` of the same answer with the `relation` `is_empty`. After a `control-choose`, add a `control-if` with that one case, and read its `else`.

## Saved runs

A run belongs to the graph it was made from. One saved from a graph you rewrote, or from a graph that uses it as a subgraph at any depth, is `saved_run_of_another_graph`, as after any edit. So finish or cancel the runs that wait before you deploy. A run whose `separator` is a text off the list can't be read either, whether the graph or the caller gave it. The runs of every other graph carry on: fingerprints and the saved form are the same.

## The calls that run a graph

`graph.run`, `run.resume`, `run.again` and `run.estimate` are awaited now. The plain calls have `_sync` in their names:

| 4.7 | 5.0 |
|---|---|
| `graph.run(inputs)` | `graph.run_sync(inputs)`, or `await graph.run(inputs)` in an `async def` |
| `run.resume()` | `run.resume_sync()`, or `await run.resume()` |
| `run.again(changed)` | `run.again_sync(changed)`, or `await run.again(changed)` |
| `await asyncio.to_thread(run.resume, context=ctx)` | `await run.resume(context=ctx)` |

`run.stream()` and the worker's own methods are as they were.

A call you miss gives a coroutine and calls no node:

- `graph.run(inputs).outputs` raises `AttributeError: 'coroutine' object has no attribute 'outputs'`, and Python warns that `coroutine 'Graph.run' was never awaited`.
- A call whose result you don't use only gives that warning. So search for these calls, run a type checker, which finds each `.outputs` on a coroutine, or run your tests with `-W error`.
- A node that returns `graph.run(...)` fails with `invalid_output`, and `not_awaited` in `ctx.errors`.

**The worker's `context` is an async context manager.** The shortest change wraps what your function returns:

```python
from contextlib import nullcontext


def context(run_id, metadata, stop):
    return nullcontext({"user": metadata["user"]})  # your context, where you returned it alone
```

It is called on your event loop, where it was called on a thread. If it reads a database with a client that blocks, or if it has something to close, write it as [an `async def` that yields](serving-runs.md#what-a-node-gets) and read with `await asyncio.to_thread(...)`. If the context held your event loop, so that a node could call an async client, write that node as an [`async def`](writing-nodes.md#calling-an-async-client) and take the loop out.

## The rest

| What changes | What to do |
|---|---|
| `title` and `description` are optional on `@node` and `subgraph`. The title is the id written out, and the description is the docstring's first paragraph, with its `Args:` for the inputs. A node with any description in its code, on the decorator or on an input, takes none from its docstring. With neither a docstring nor a `description=` it is `None`. | Those you give win. Let what reads a palette take `null` as a node's `description`. A node you take the last description out of the code of shows its docstring's texts to a person, so read them first. |
| Pydantic's `Field(gt=0)` in a node's hint is read as `Param(gt=0)`. `pydantic_field_in_hint` and `pydantic_discriminator_in_hint` are gone. | Nothing, unless your words for problems name the two. `field_argument_not_supported` and `default_not_a_value` are new. |
| A pydantic model, a dataclass and an enum need no `@host_type`, and needn't be frozen. Without one, the id is the class's name. | Nothing: keep the `@host_type`s you have. Taking one off changes the type's id, which a host's titles in `with_titles(types=...)` and a graph input's `type` name. |
| `@host_type` on a class a node was already built with, or a second one that says something else, is `type_declared_too_late`. | Declare a library's class once, in the module you import it from, before the nodes that use it. |
| A check of pydantic's that doesn't fit the type itself is refused, though a validator or a union beside it made it work: `Annotated[float \| str, AllowInfNan(False)]`. | Put the check on the type it is for: `Annotated[float, AllowInfNan(False)] \| str`. |
| In Python, `control.decision` is `control.if_`, and `control.Decided` is gone. | Rename it. |
| `make_graph` works out the ports a node's hooks give, and makes graph inputs and outputs of them. | Take out what you named in `inputs=` and `outputs=` only for that. A record written with some of a hook's outputs in `outputs=` has the others too. |
| Titles you give `control-decide` in `registry.with_titles`. | Give them to `control-if`, by the names above. The old id is refused where the registry is built, but an old name of a port, such as `when`, isn't: it titles nothing. |
| A choice in `registry.with_titles` takes a title and a description, where it took a title as text. | Write `{"choices": {"upper": {"title": "Store"}}}` for `{"choices": {"upper": "Store"}}`. The old form is refused where the registry is built. |
| Titles you give `if_true` and `if_false` of `control-choose`. | Give them to `then` and `otherwise`. |
| A graph input that feeds only conditions of `control-if` and `when` of `control-choose` takes `null`, and its `json_schema` says so. | Nothing, unless you read its `json_schema` for a plain `boolean`. |
| A parameter annotated `type` of your own `compute_outputs` hook gets the type of a graph input too, where it got `Any`. | Nothing, unless the hook relies on `Any`: its outputs may have a type now, so an edge from them that doesn't fit is a problem of the graph. |
| One graph input may feed inputs of different types, such as `int` and `float`, or `Series[str]` and `str`. It was `graph_input_used_two_ways`. | Nothing. Where neither input takes all the other's values, as for `int` and `str`, it still is. An editor that offers only inputs of one type for a graph input can offer more. |
| A list in a description, which is a node's `per_item_of`, its input's `source.series` and an entry of a port's `loops`, is an object as the record writes one, where it was a text. `"lines.result"` is `{"node": "lines", "output": "result"}`. `"per-word/split.result"`, a list inside a subgraph node, is `{"node": "per-word", "inside": {"node": "split", "output": "result"}}`. A `Series` graph input may be looped over too, and is `{"graph_input": "texts"}`. | Read the keys in place of splitting the text. In Python they are `Source`, `SubgraphSource` and `GraphInputEntry`, and `str()` of a `Source` is still `lines.result`. |
| A node in `graph.describe()` has no `problems`. They are in the description's own `problems`, once. | Read a node's from there: those whose `loc` starts with `["nodes", id]`. `found` still says whether the node compiled. |
| A graph input in a record may have two new keys, [`type` and `columns`](OVERVIEW.md#the-type-of-a-graph-input). | Nothing: a record without them has the fingerprint it had. An editor that writes a graph input from the keys it knows must keep these two. |
| A graph input that feeds both a `then` of `control-if` and an input of `bool`, such as `value` of `logic-not`, is a `bool`. A `None` is refused, or in a subgraph takes no way, as before. | Nothing. To send a `None` to `else`, declare the graph input: `{"type": "bool \| None"}`. |
| `invalid_edge_value` and `graph_input_not_used` have new sentences, with the same `ctx`. | Nothing, unless a test of yours holds their words. |
| `case_named_other` is gone. | `case_name_taken` stands for it, with the name in `ctx.case`. |
| A type with a part that names what isn't defined, such as a field `to: "Adress"`, is `type_not_supported_name_not_defined`. | Look for `type_not_supported` in your own words for problems. The name is in `ctx.name`. |
| Reading `run.outputs` or `run.outputs_to_json()` of a run that isn't complete raises `RunError`, where it raised `InvalidCallError`. So does `run_unwritable`, from `run.to_json()`, `run.outputs_to_json()` and `run.results_to_json()`, and `question_unwritable`, from `run.waiting` and `run.asked`. It is no `ValidationError` and no `ValueError`. | Catch it where you caught one of those around these, and name it in the `retry_on` of a node that runs a graph inside it. A web route that answered a node's failure with a 422 now gives a 500, so look at `run.cause` first where a client should be told why. |
| `run_not_complete`, `run_unwritable` and `run_unwritable_message` are in a section of their own, `kind.section` "Reading a run", where they were in "Refused calls". | Nothing, unless you group problems by it. |
| A run of the worker's whose `nodes_for` or `context` raised one of conductor's errors has the cause `raised_outside_a_node`, where it had that error's problem. | Nothing, unless you read such a cause. The log has the error. |
| `run_not_complete_ended` is gone. The error's problem is `run.cause` itself. | Take it out of your own words for problems: `with_sentences` refuses one it doesn't know. Read the status from `run.status`. |
| `execution_failed` has a new sentence, with the same `ctx`. | Nothing. One in a run saved by 4.x is shown with the old sentence, also where you have words of your own for it. |
| `subgraph("loud", title=...)(record)` and `registry.subgraph("loud", title=...)(record)` are one call. | Write `subgraph("loud", record, title=...)`. The old form is a `TypeError`. |
| `deprecation=Deprecation(header="Use version 2")` is `deprecated="Use version 2"`, and `Deprecation` is gone. | Write the parts you used as one text. An editor that reads `deprecation.header` of a description reads `deprecated`. |
| `NodeError(..., code="unreadable")` and `ExternalError(..., code=...)` take `type=`. | Rename it. The old name is a `TypeError` as the node raises, so its call fails with `execution_failed`: search for `code=`, or run a type checker. |
| `PROBLEMS.codes` and `kind.code` are `PROBLEMS.types` and `kind.type`. | Rename them. The JSON of a problem is the same. |
| A loop over a registry gives ids: `for node in registry` is `for node in registry.values()`, or `for id, node in registry.items()`. | Change each loop. A forgotten one fails on `.id` of a text. |
| Two registries of the same nodes are equal, and a registry can't be hashed. | Compare with `is` where you meant the same object. Don't use a registry as a key, or as an argument of a function under `functools.cache`. |
| `only_costs_nothing=True` of `graph.run`, `run.resume`, `run.stream` and `run.again` is `run.estimate()`. | `graph.with_inputs(inputs).estimate_sync()` is what `graph.run(inputs, only_costs_nothing=True).progress` was, and `run.with_inputs(changed).estimate_sync()` what `run.again(changed, only_costs_nothing=True)` gave. On an event loop, `await` the same call without `_sync`. Give it no context. To go on, `resume()` the run you estimated: it makes the free calls again. The old call gave a run, with its `status` and `cause`. To see why an estimate stopped, call `run.resume(up_to=[...])` with the ids of the free nodes, and read them there. |
| An estimate of a worker doesn't call your `context`. | Take out what your `context` does only for an estimate. |
| `registry.upgrade(record)` moves the whole graph. | Nothing. A loop over the record's nodes, with one call for each, can go. |
| `asked.question.prompt` is `asked.prompt`, and so for `loc`, `node`, `version`, `questions` and `inputs`. `Question` is gone. | Take `.question` out, in Python and in what reads the JSON. |
| A plain run, `graph.run_sync` or `run.resume_sync`, fails a node that hands `emit` a value the registry's `event_type` refuses, with `invalid_event`. It dropped the value unchecked, and only a stream failed the node. | Emit a value of that type, or add the class to the union. |
| `outputs`, `return_shape`, `compute_added_inputs` and `compute_outputs` of a definition are gone. | Read `definition.describe()`: its `outputs`, and `takes_added_inputs` and `computes_outputs` for whether it has the hooks. The function you gave as a hook is your own to keep. |
| `inputs` and `outputs` of a node in `definition.describe()`, `registry.describe()` and `graph.describe()` are by name, in the JSON too, where they were lists. | `describe().inputs[0]` is `describe().inputs["text"]`, and a search for a name is a lookup. A loop is one over `.values()`, or in JavaScript `Object.values(node.inputs)`. An entry still has its `name`. |
| `nodes` and `types` of `registry.describe()`, which `GET /nodes` answers with, are by id, where they were lists. | `{node.id: node for node in registry.describe().nodes}` is `registry.describe().nodes`. A loop is one over `.values()`, or `Object.values(palette.nodes)`. |
| The order of the keys in a description means something, such as the order of a node's inputs. | Don't store a description, least of all in a `jsonb` column, which sorts the keys. Make it again when you need it. JavaScript moves keys that are whole numbers, such as `"10"`, to the front, so start the names of nodes and ports with a letter where an editor shows their order. |
| `json_schema` of a port is the schema of its whole value, as in `graph.schemas`. A port with `is_series` true has `{"type": "array", "items": ...}`, where it had the schema of one item, and an output with `loops` has an array inside another for each. | Drop an array you put around it. For the control of one item, read `json_schema.items`, or follow its `$ref` into `$defs`. `type`, `choices` and `widget` are about one item as before. |
| A question that a 4.x worker stored is served as it was stored: in `worker.read`, `RunView.of_row` and `GET /runs/{id}`, its `json_schema` is still that of one item where `is_series` is true, and a table's has no list of rows. It is in its new form once a 5.0 worker stores what waits again, as when the run takes an answer to another question. A stored `node_waiting` event keeps the old schema for good, since an event is never written again. The answer itself is read the same either way. | Let the questions be answered before the editor changes, or take them from the run: `(await worker.load(run_id, allows=...)).waiting` makes each in its new form. A client that replays the events of such a run takes the questions from there too. |
| The `json_schema` of a graph's or a subgraph's output that may be skipped takes `null`, as `graph.schemas` had it. In a list, `null` is only where a run may write it. | Nothing, unless you read `null` in the schema of such an output as a value that may be `None`. |
| The `json_schema` of an input, and of a question, says all that may be given, and that of an output what conductor writes. A `Table` input has an `anyOf` of a list of rows and the `columns` form, and an output the `columns` form alone. | What reads the columns of a table input takes them from the rows, `json_schema.anyOf[0].items.properties`, or from `json_schema.anyOf[1]`. |
| The `json_schema` of a `Decimal` output is text, where it was a number or a text, and a bound on it is in `x-limits`. A `computed_field` of a model is in an output's. | Nothing, unless you read such an output as a number. |
| The `loc` of a problem in `graph.problems`, and in what a route answers for a graph, is the path in the graph record. The table [below](#where-a-problem-is) has each. | An editor that marks a node by `loc[0]` reads `loc[1]` where `loc[0]` is `"nodes"`. It can mark a graph input and a graph output too, which had an empty `loc`. |
| The `loc` of a refused answer is the answer's place in the call, `("answers", waiting_id)`, where it named the node. | Find the question by `loc[1]`, or by `ctx.waiting_id` as before. |
| Over HTTP, a refusal's `loc` starts with `body`, or with `path` for the id in the route. | Read it as you read FastAPI's own errors. |
| A fault in the shape of a graph record is a problem of its own type, such as `extra_forbidden`, `missing` or `repeated_key`, with that error's `msg` and `ctx`. `invalid_record` is gone, with its `where`, `reason` and `errors`. `invalid_record_from_make_graph` and `invalid_record_from_upgrade` are as they were. | Read `problem.type` where you read `problem.ctx["errors"][0]["type"]`, and `problem.loc` for `ctx.where`. Take `invalid_record` out of your own words for problems. The words you gave for the error under `errors=` stand for the problem now. |
| `graph_output_not_found` is `unknown_output`. `edge_names_missing_node` and `graph_output_names_missing_node` are `unknown_source_node`. `graph_input_not_declared` is `unknown_graph_input`, and the worker's `no_such_run` is `unknown_run`. | Rename them in your own words for problems, which `with_sentences` refuses with the old names, and wherever your code reads `type`. Each type has one sentence and one set of `ctx` keys: `source` for `unknown_output`, `source` and `missing` for `unknown_source_node`, and `graph_input` for `unknown_graph_input`. What `node_id`, `input`, `target`, and `output` said there is in `loc`. |
| In `ctx`, `node_id`, `node`, `input`, `output`, `graph_input` and `graph_output` each mean one thing in every problem. The name of a graph input is `graph_input`, where `invalid_input`, `invalid_input_list_for_one_value`, `missing_input`, `graph_inputs_share_a_name` and `graph_input_given_two_defaults` had `name`. `graph_outputs_share_a_name` has `graph_output` for `name`. | Write `{graph_input}` for `{name}` in your own words for them, which `with_sentences` refuses with the old key, and in a kind of problem of your own whose input `words(problem, name=)` titles. |
| A graph input's default that its type refuses is `graph_input_default_invalid`, where it was `invalid_value`. | Give it words of its own, and read its name in `ctx.graph_input`. `invalid_value` is at a node's input. |
| `run.with_decline(waiting)` names its argument `waiting_id`. It is given by position, as before. | Nothing, unless you read `ctx.argument` or the `loc` of its refusals. |
| `graph.values_of(cls)` gives each value's path in the graph record, `("nodes", "read", "inputs", "document")`, where it gave `("read", "document")`. | Read the node as `loc[1]` and the input as `loc[3]`. A graph input's is `("inputs", name)`, as it was. |
| The OpenAPI page of `run_router` has `GraphRecord`, `Event` and `Problem`. | Generate your client again. A type you wrote by hand for an event or a graph can go. |
| `syv-conductor-providers[fastapi]` needs FastAPI 0.151 or later. | Upgrade FastAPI with it. |
| The bodies of `POST /runs`, `/estimate` and `/compile` are read by FastAPI. | Send them with `content-type: application/json`. Where your code reads `type`, a value that isn't an object is `model_attributes_type`, and an empty body `missing`. Such an error may have no `ctx`. |
| A JSON body with a key written twice is refused as `repeated_key` by every route of `run_router`, and by your own on `RefusalRoute`. | Nothing, unless a client of yours sends one. |
| `GET /runs/{id}/events` is a 204 once the run ended for good and the client has its last event, where it was an empty 200. | Nothing for a browser's `EventSource`, which stops there. A client of your own that opens the stream again stops at a 204. |
| `await worker.events(...)` gives `None` in the same case. | In a route of yours that follows a run, answer `None` with a 204. |
| `await request.json()` in a route of your own on `RefusalRoute` raises an `HTTPException` with the 422 for a body it can't read, where it raised a `JSONDecodeError`. | Take out an `except ValueError` around it. |

## Where a problem is

Here `shout` is a node with the input `mark`, and `mark` a graph input. A problem of a call a run made still names the call, `("shout", 1)`, in `run.cause`, in events and in `Waiting`. A run that couldn't go on at all has in `run.cause` the place a refused call has: `("context",)`, or `("run_id", "nodes", "shout")` for a worker's run whose graph no longer compiles.

| The problem | `loc` in 4.7 | `loc` in 5.0 |
|---|---|---|
| of a node | `("shout",)` | `("nodes", "shout")` |
| of a node's input | `("shout", "mark")` | `("nodes", "shout", "inputs", "mark")` |
| of a node's output, or of its `Context` parameter | `("shout", "result")` | `("nodes", "shout")`, with the name in `ctx.output` or `ctx.parameter` |
| of a name a hook gave a port (`compute_hook_returned_invalid`) | `("shout", "a.b")` | `("nodes", "shout")` |
| of a graph input nothing takes | `()` | `("inputs", "mark")` |
| of a graph input's default (`graph_input_default_invalid`, which was `invalid_value`) | the first node input that takes it | `("inputs", "mark")` |
| of a graph output | `()` | `("outputs", "p")` |
| in the shape of a graph record | `("record", "nodes", "shout", "foo")` | `("nodes", "shout", "foo")` |
| of an answer, or of a decline | `("approve", 1)` | `("answers", "approve@1~3fa2c0d1")`, or `("waiting_id",)` |
| of one question of several | `("approve", 1)` | `("answers", "approve@1~3fa2c0d1", "hours")` |
| an id in `forget=` or `up_to=` that isn't in the graph | `("forget", "nope")` | `("forget", 0)`, its index |
| a place given to `make_graph` that names no node | `("nope",)` | the place, `("edges", 0, 1)` |
| a node `registry.upgrade` can't move, or doesn't find | `("shout",)` | `("nodes", "shout")`, or `("node_id",)` |
| `context_missing` | `("shout", "ctx")` | `("context",)`, with the node in `ctx.node_id` |

Over HTTP, `body` is in front:

| The problem | `loc` in 4.7 | `loc` in 5.0 |
|---|---|---|
| in the graph of `POST /runs` | `["shout", "mark"]` | `["body", "graph", "nodes", "shout", "inputs", "mark"]` |
| in the graph of `POST /compile`, when its shape is wrong | `["record", "nodes", "shout", "foo"]` | `["body", "nodes", "shout", "foo"]` |
| of a value for a graph input | `["inputs", "text"]` | `["body", "inputs", "text"]` |
| `previous` names no run | `["previous"]` | `["body", "previous"]` |
| the route's own run isn't there | `[]` | `["path", "run_id"]` |
| the stored run no longer loads (`answers`, `declines`, `again`, `resume`) | `["shout"]` or `["saved_run"]` | `["path", "run_id", "nodes", "shout"]` or `["path", "run_id", "saved_run"]` |
| `new_item_limit_not_taken` | `[]` | `["body", "max_items"]` |
