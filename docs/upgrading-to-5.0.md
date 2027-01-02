# Upgrading from 4.x to 5.0

Does your app run on conductor 4.7? This page takes it to 5.0, one step at a time.

If you are on an earlier 4.x, upgrade to 4.7 first. If you are on 3.0, [upgrade to 4.0](upgrading-to-4.0.md) first.

Most of the work is in your code, and a type checker finds much of it for you. You do it on a branch, while 4.7 still runs. Then there is one deploy, where you stop the old [workers](glossary.md#worker) before you start the new ones.

!!! warning
    If you keep runs, there is no way back without a backup. 4.x can't read a run that 5.0 has written, not even one that is done. So don't skip the backup in step 9.

If you have stored graphs, four ready-made nodes need a closer look: `control-decide`, `control-choose`, `control-switch` and `text-join`. Graphs that use them have to be rewritten, and there is a function for it below. Below, they are called "the four nodes".

You don't have to read the whole page. Follow the steps, and skip those that aren't about you. If you want to know why something changed, or what is new, it's in the [changelog](https://github.com/syv-ai/conductor/blob/main/CHANGELOG.md).

## The steps

| | While 4.7 still runs | Skip it if |
|---|---|---|
| 1 | [Find the graphs and the runs](#find-the-graphs-and-the-runs) it concerns | you have none of the four nodes |
| | **In the code, on a branch** | |
| 2 | Set the three packages, `syv-conductor`, `syv-conductor-nodes` and `syv-conductor-providers`, to `==5.0.0`, all at once, and FastAPI to 0.151 or later if you use its routes | |
| 3 | Change your Python: [the calls](#calls-in-python), [the nodes and registries](#nodes-and-registries), [your words for problems](#your-own-words-for-problems), and [the worker and the routes](#the-worker-the-routes-and-fastapi) | |
| 4 | Change [what reads conductor's JSON](#an-editor-or-another-client), such as an editor | nothing does |
| 5 | [Rewrite the graphs](#rewrite-the-graphs), on a copy. Those your code registers as subgraphs are rewritten in the code | you have none of the four nodes |
| 6 | Compile every stored graph, read its `problems`, and [run a type checker and your tests](#find-what-is-left) | |
| | **On the day of the deploy** | |
| 7 | [Stop new runs, and finish or cancel the old ones](#stop-new-runs-and-finish-the-old-ones) of the graphs you rewrite | you have none of the four nodes |
| 8 | [Stop every 4.x worker](#stop-the-4x-workers-first) | you have no worker |
| 9 | Back up the runs and their events, and the stored graphs, now that nothing writes. Then rewrite the stored graphs, and put the code and the clients out | |

!!! warning "Look for **No error**"
    Some changes give no error: your code still runs, and does something else. They are marked **No error** on this page. Nothing will tell you about them, so search your code for those.

### Find what is left

Run a type checker, such as `mypy`, as soon as 5.0 is installed. It lists the calls and arguments that are gone, and each missing `await` whose result you read.

It doesn't see a missing `await` whose result nobody reads. Your tests find those, if you run them like this:

```bash
pytest -W error::RuntimeWarning -W error::pytest.PytestUnraisableExceptionWarning
```

## Stored graphs and saved runs

### Find the graphs and the runs

Start here, while you are still on 4.7. This code finds what you have to do something about:

- `changes` tells you if a stored graph has one of the four nodes that 5.0 reads in another way, or uses a registered [subgraph](glossary.md#subgraph) that has one.
- `runs_to_end` lists the [runs](glossary.md#run) of such graphs in the worker's table, but for those that ended for good.

```python
import json
from collections.abc import Iterator
from typing import Any

from conductor import NodeRegistry, SubgraphDefinition

SEPARATORS = ["\n\n", "\n", " ", ", ", ""]
RUNS = "SELECT id, status, graph FROM runs WHERE status NOT IN ('complete', 'cancelled', 'declined')"


def changes(record: dict[str, Any], registry: NodeRegistry[Any]) -> bool:
    """Whether 5.0 needs this graph of 4.7 rewritten, or a subgraph it uses."""
    for node in record.get("nodes", {}).values():
        if node["node"] in ("control-decide", "control-choose", "control-switch"):
            return True
        if node["node"] == "text-join":
            separator = node.get("inputs", {}).get("separator", {})
            if separator.get("constant") not in SEPARATORS:  # left out, another text, or not a constant
                return True
        elif node["node"] in registry:
            used = registry[node["node"]].versions.get(node.get("version", 1))
            if isinstance(used, SubgraphDefinition) and changes(used.graph.model_dump(mode="json"), registry):
                return True
    return False


def runs_to_end(connection: Any, registry: NodeRegistry[Any]) -> Iterator[tuple[str, str]]:
    """The id and the status of each run to finish or cancel before the deploy."""
    for run_id, status, graph in connection.execute(RUNS):
        record = json.loads(graph) if isinstance(graph, str) else graph  # a jsonb column is a dict already
        if changes(record, registry):
            yield run_id, status
```

Give it `sqlite3.connect("runs.db")`, or `psycopg.connect(...)` for Postgres, and a [registry](glossary.md#registry) with all your nodes, as they are in 4.7. If your table has another name, put it in `RUNS`.

### Stop new runs, and finish the old ones

People go on starting runs until 4.7 stops. So first put this on the router in 4.7, and on each route of your own that starts a run. Questions can still be answered:

```python
from fastapi import HTTPException, Request


def no_new_runs(request: Request) -> None:
    if request.method == "POST" and request.url.path.endswith(("/runs", "/again")):
        raise HTTPException(503, "New runs can be started again after the upgrade.")


# app.include_router(run_router(...), dependencies=[Depends(no_new_runs)])
```

Then finish the runs that `runs_to_end` lists, or cancel them with `worker.cancel(run_id, allows=lambda metadata: True)`, until it lists none. You can start a cancelled one again on 5.0, as a new run of the rewritten graph.

What if you leave one? This is what 5.0 does with it:

| The run is | In the worker's store, with the node in the graph itself | With the node in a subgraph you rewrote |
|---|---|---|
| `waiting` | An answer or a decline is a 422 that names the node's problem, such as `unknown_node`. A resume is a 202 that changes nothing | The same, as `saved_run_of_another_graph` |
| `running` | It ends `failed`, with that problem as its cause | The same |
| `failed`, `stopped` or `timed_out` | A resume is a 202, and the run then ends `failed`, with that problem as its cause | The same |
| `complete`, `cancelled` or `declined` | It is shown as before. `again`, and `previous` in a new run, are a 422 | The same |

- You can read each of them with `worker.read` and `GET /runs/{id}`, and cancel one that hasn't ended for good.
- **No error:** a `text-join` in the graph itself that has no `separator` is not refused. Its run goes on, and joins by a blank line if it hadn't joined yet. So does a run made from it with `again`.
- A run you saved yourself, with `run.to_json()`, no longer loads, a complete one too: it is `saved_run_of_another_graph`, wherever the node is. Keep `run.outputs_to_json()` of those you still show.

Runs of all your other graphs carry on, also those that use a subgraph you didn't rewrite. And the database needs no change.

### Rewrite the graphs

This is what changed in the four nodes:

| Node | 4.7 | 5.0 |
|---|---|---|
| `control-decide` | the node | `control-if` |
| | the input `when` | `then` |
| | the outputs `if_true` and `if_false` | `then` and `else` |
| `control-choose` | the inputs `if_true` and `if_false` | `then` and `otherwise` |
| `control-switch` | `cases` is `["invoice", "receipt"]` | `[{"name": "invoice"}, {"name": "receipt"}]` |
| | a case called `else` | `{"name": "else_case", "equals": "else"}` |
| | the output `other` | `else` |
| `text-join` | with no `separator`, joins by `", "` | by a blank line. **No error** |
| | any `separator` | one of `"\n\n"`, `"\n"`, `" "`, `", "` and `""` |

You don't have to do it by hand. This function rewrites a [graph record](glossary.md#graph-record), as the JSON you stored.

Run it once on every graph, the ones you use as subgraphs too. Run it only on graphs from 4.7:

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

Then compile each graph on 5.0, and read its `problems`. There are a few things the function can't decide for you, so look for these yourself:

- **A `separator` that isn't one of the five** is `invalid_value`. Pick one of them, or write a node of your own. One that comes from a graph input or an edge is refused first when the graph runs.
- **An empty `cases`** is `invalid_value`. Every value went to `other`, so wire what gives `value` past the node.
- **No error: a yes or no that may be `None`.** `control-decide` took neither way, and `control-choose` gave `None`. Now `control-if` takes `else`, and `control-choose` gives `otherwise`. To keep neither way, give the `control-if` the `cases` `[{"name": "missing"}, {"name": "then"}]`, with `missing` wired from a `logic-compare` of the same answer with the `relation` `is_empty`. After a `control-choose`, add a `control-if` with the one case `missing`, and read its `else`.
- **No error until it runs: an edge from a `datetime` into a `date`** fails the call with `invalid_edge_value` when the time isn't midnight. So does an edge from a `tuple[int, str]` into a `Sequence[int]`, whose `"a"` is no `int`.

## Calls in Python

### The calls that run a graph are awaited

You `await` them in an `async def`. In plain code, each has a twin whose name ends in `_sync`:

```diff
 # in plain code, such as a script or a test
-run = graph.run(inputs)
-run = run.resume()
-run = run.again(changed)
+run = graph.run_sync(inputs)
+run = run.resume_sync()
+run = run.again_sync(changed)

 # in an async def
-run = await asyncio.to_thread(run.resume, context=ctx)
+run = await run.resume(context=ctx)
```

`run.stream()` and the worker's methods are as they were. If a node is a plain `def` and runs a graph, it calls `graph.run_sync`.

What happens if you miss one? No node is called, and reading the result fails with `'coroutine' object has no attribute 'outputs'`.

**No error** if you don't read the result: Python only warns that `coroutine 'Graph.run' was never awaited`. [Step 6](#find-what-is-left) finds both.

### A run asked to hand back and to cancel is handed back

This is only for you if you give `run.stream()` both `cancel=` and `hand_back=`.

**No error:** in 4.7, `cancel` won when both were set, and the run ended `cancelled`. Now the stream ends with a `run_checkpoint` whose run is `running`, or with a `run_end` if every call was done by then.

So if a user's cancel and a shutdown can come at the same time, look at your own `cancel` afterwards:

```python
from threading import Event as ThreadEvent

from conductor import Run
from conductor.events import RunCheckpoint, RunEnd


async def run_until_stopped(run: Run, cancelled: ThreadEvent, shutting_down: ThreadEvent) -> Run:
    """Returns the run as it ended, or as it was handed back."""
    async for event in run.stream(cancel=cancelled, hand_back=shutting_down):
        if isinstance(event, (RunCheckpoint, RunEnd)):
            run = event.run
    return run.cancel() if cancelled.is_set() else run
```

`run.cancel()` leaves a run that has ended for good as it is. If you use the worker, it does all this for you.

### What a run is made by, and its new names

`Run(graph, inputs)` makes a run. `graph.run(inputs)` makes one and runs it.

The old names are gone, so a type checker finds each of them:

| 4.7 | 5.0 |
|---|---|
| `graph.with_inputs(inputs, ...)` | `Run(graph, inputs, ...)`, with the same arguments. Left out, `max_items` is now that of `previous`, see below |
| `run.with_answers(waiting, value)`, `run.with_answers({id: value})` | `run.answer(waiting, value)`, `run.answer({id: value})` |
| `run.with_decline(waiting, reason=...)` | `run.decline(waiting, reason=...)` |
| `run.with_cancel(reason=...)` | `run.cancel(reason=...)` |
| `run.with_max_items(n).resume()` | `run.resume_sync(max_items=n)`. `stream` and `again` take it too. Left out, the run keeps its limit, and `None` removes it. To change it with no call, as on a run you save: `Run.from_json(saved, graph, max_items=n)` |
| `run.with_inputs(changed)` | `Run(run.graph, {**run.inputs, **changed}, previous=run)`, which keeps the run's limit |
| `run.with_inputs(changed).resume()` | `run.again_sync(changed)` |
| `run.none_input_calls`, of `NoneInputCall` | `run.left_out`, of `LeftOut` |
| `run.progress.none_input`, and that of each node | `left_out` |
| `registry.with_titles(...)` | `registry.reword(...)` |
| `PROBLEMS.with_sentences(...)` | `PROBLEMS.reword(...)` |

**No error:** a run still never changes in place. So `run.cancel()` alone on a line does nothing. Keep what each call gives back:

```diff
-run = run.with_cancel()
+run = run.cancel()
```

- **No error:** `graph.run(..., previous=old)` and `Run(..., previous=old)` keep the item limit of `old`, where `graph.run` and `graph.with_inputs` had none. So a run may end `stopped` where it was `complete`. Give `max_items=None` for no limit.
- A refusal of what `graph.with_inputs` was given has the `ctx.function` `Run`, also from `graph.run` and `run.again`. Those of a reply or a cancel have `run.answer`, `run.decline` or `run.cancel`.
- **No error:** if a caller gave a dict equal to the input's default but with its keys in another order, `Run(run.graph, {**run.inputs, **changed}, previous=run)` and `worker.again` give the node the default's order, where `run.with_inputs` and `worker.again` kept the caller's. `run.again` still does.
- Saved runs read back. So do a worker's rows and the events you stored, though 4.7 wrote `none_input` in them.

### An estimate is a call of its own

To count the calls a run would make, there is now a method for it:

```diff
-progress = graph.run(inputs, context=ctx, only_costs_nothing=True).progress
+progress = graph.estimate_sync(inputs)

-progress = run.again(changed, context=ctx, only_costs_nothing=True).progress
+progress = graph.estimate_sync({**run.inputs, **changed}, previous=run)
```

It gives you the progress, not a run. It takes no context, but it does take the other arguments of `graph.run` that an estimate can use.

In an `async def`, write `await graph.estimate(...)`. If you have a run already, `run.estimate()` does the same.

### A run that has no outputs raises `RunError`

If you read the outputs of a run that isn't complete, catch another exception than before:

```diff
 try:
     show(run.outputs)
-except InvalidCallError:  # or ValidationError, or ValueError
+except RunError:
     show(run.status)
```

- You get it from `run.outputs` and `run.outputs_to_json()` of a run that isn't complete, and where a value can't be written as JSON: by `run.to_json()`, `run.outputs_to_json()`, `run.results_to_json()`, `run.waiting` and `run.asked`.
- It isn't a `ValueError`. So a FastAPI route that lets it through answers 500, where it was a 422. If a client should be told why, read `run.cause` first.
- **No error:** add it to `Policy(retry_on=...)` of a node that runs a graph inside it, if you had `InvalidCallError` there.

When a graph refuses its inputs, that's still an `InvalidCallError`.

### Other calls

| 4.7 | 5.0 |
|---|---|
| `asked.question.prompt`, and `loc`, `node`, `version`, `questions`, `inputs` | `asked.prompt`, and so on. `Question` is gone |
| `for path, value in graph.values_of(cls)`, with `path` `("read", "document")` | `("nodes", "read", "inputs", "document")`. **No error** |
| `problem.loc[0]` of a problem in `graph.problems` is the node's id | `problem.loc[1]`. **No error**. [Where a problem is](#where-a-problem-is) has each |
| `make_graph(...)` of a node with a hook, such as `control.switch`, needs `inputs=` and `outputs=` for the ports of its hook | They are added by themselves. **No error:** a graph that named some of the outputs now gives the others too |
| `check_registry([node, ...])` | `check_registry(registry)` |
| `Graph.compile(record, wrapper)`, with an object that wraps a registry | Give it the registry. Inputs are a `Mapping` too |

New: `registry.upgrade(record)`, with no node id, moves every node of a graph at once.

## Nodes and registries

### What most hosts have

These four are the ones you are most likely to meet:

```diff
-raise NodeError("No rate.", code="no_rate")
+raise NodeError("No rate.", type="no_rate")

-@node("shout", title="Shout", description="...", deprecation=Deprecation(header="Use upper"))
+@node("shout", title="Shout", description="...", deprecated="Use upper")

-loud = subgraph("loud", title="Loud", description="...")(record)
+loud = subgraph("loud", record, title="Loud", description="...")

-for node in registry:
-    print(node.id)
+for node in registry.values():
+    print(node.id)
```

- **No error until it is raised:** the old `code=` is a `TypeError` inside the node, so its call fails with `execution_failed`. Search for `code=`. `ExternalError` is the same.
- `registry.subgraph` changes as `subgraph` does.
- A registry is a mapping from id to node. Two with the same nodes are equal, and it has no hash, so it can't be a key, or an argument under `functools.cache`. Use the id of what it was made for, such as the role. To copy the nodes of another registry, use `add_subregistry`.

### What some hosts have

These are rarer. Look down the first column, and stop at what you use:

| 4.7 | 5.0 |
|---|---|
| `control.decision`, and places such as `"control-decide.if_true"` in `make_graph` | `control.if_` and `"control-if.then"`. `control.Decided` is gone |
| titles for `control-decide` in `reword` | `control-if`, with the names of [the table above](#rewrite-the-graphs). **No error** for an input still called `when`: it titles nothing. The palette doesn't show the titles of `then` and `else`, so a test reads them in [the compiled graph](#the-ports-of-control-if) |
| titles for `if_true` and `if_false` of `control-choose` | `then` and `otherwise` |
| `{"choices": {"upper": "Store"}}` in the titles | `{"choices": {"upper": {"title": "Store"}}}`, which takes a `description` too |
| a `Choice` with a `description` that isn't text, such as `description=7` | Text or `None`, or give the keyword another name. A saved run that asked with such a choice is `saved_run_unreadable`, also once it was answered |
| `definition.outputs`, `.return_shape`, `.compute_added_inputs` and `.compute_outputs` | `definition.describe()`: its `outputs`, `takes_added_inputs` and `computes_outputs` |
| a node that gives `emit` a value its registry's `event_type` refuses | fails in every run with `invalid_event`, where it failed only in a stream |
| `@host_type` on a class after a node has used it, or twice with two meanings | `type_declared_too_late`. Declare it once, above the nodes |
| `type_not_supported`, where a node is declared with a type that names what isn't defined | `type_not_supported_name_not_defined`, with the name in `ctx.name` |
| `@host_type("row", ...)` or `@host_type("Literal", ...)` | Another id |
| `Annotated[float \| str, AllowInfNan(False)]` | Put the check on its own type: `Annotated[float, AllowInfNan(False)] \| str` |
| `type Size = Annotated[str, Param(constant_only=True)]` | It now counts, so an edge into such an input is refused. Its `title` and `choices` count too |
| a `compute_outputs` hook with a parameter annotated `type` | It gets the type of a graph input, where it got `Any` |

Nothing else in your nodes has to change.

!!! tip "New in 5.0, if you want it"
    - A node may be an [`async def`](nodes-context.md#calling-an-async-client).
    - You may leave out `title` and `description`.
    - A model or a dataclass needs no `@host_type`, and it needn't be frozen.
    - pydantic's `Field` works in a type hint.

## Your own words for problems

Do you show people your own text in place of conductor's? Then `reword`, which was `with_sentences`, finds most of this for you: it refuses a type or a `{key}` that is gone.

**No error** where your code compares `problem.type` or reads `problem.ctx`. Look those up here:

| 4.7 | 5.0 |
|---|---|
| `PROBLEMS.codes`, `kind.code` | `PROBLEMS.types`, `kind.type` |
| `no_such_run` | `unknown_run` |
| `graph_output_not_found` | `unknown_output`, with `{source}` |
| `edge_names_missing_node`, `graph_output_names_missing_node` | `unknown_source_node`, with `{source}` and `{missing}` |
| `graph_input_not_declared` | `unknown_graph_input`, with `{graph_input}` |
| `case_named_other` | `case_name_taken`, with `{case}` |
| `invalid_value`, of a graph input's default | `graph_input_default_invalid`, with `{graph_input}` and `{reason}` |
| `invalid_record` | gone. Each fault is a problem of its own type, such as `extra_forbidden`. Give its words under `errors=`: `reword({}, errors={"extra_forbidden": "..."})` |
| `host_type_not_supported` | `type_not_supported_by_pydantic`, with no `{id}` |
| `run_not_complete_ended` | gone. The problem is the run's own `cause` |
| `{name}` in `invalid_input`, `invalid_input_list_for_one_value`, `missing_input`, `unknown_graph_input`, `graph_inputs_share_a_name` and `graph_input_given_two_defaults` | `{graph_input}` |
| `{name}` in `graph_outputs_share_a_name` | `{graph_output}` |
| `{input}` or `{node_id}` in `unknown_output` | Left out: they are in `loc` |

`words(problem, name=...)` puts your title in place of `{graph_input}` or `{input}`. So write `{graph_input}` for `{name}` in a kind of your own that is about a graph input.

Two things to look at when you show a problem:

- **Which title do you give as `name`?** That of the input your sentence names. For `{graph_input}` it's the graph input in `problem.ctx`, and for `{input}` it's the node's input: in `problem.loc` for a graph's problem, and in `problem.ctx["input"]` for a run's. They can differ: `unknown_graph_input` can stand at the node's input `text`, and be about the graph input `letter`.
- **Do you show where it is?** `unknown_output` and `unknown_source_node` say which output is wrong, and only `loc` says what reads it. So if two edges have the same mistake, they have the same sentence. Put the place in front, such as the titles of the node and its input.

To find the types in your code, and in files of texts, search for them:

```bash
rg 'no_such_run|graph_output_not_found|edge_names_missing_node|graph_output_names_missing_node|graph_input_not_declared|case_named_other|invalid_record\b|host_type_not_supported|run_not_complete_ended'
```

## An editor or another client

This part is for code that reads conductor's JSON. In Python, that's `graph.describe()`, `registry.describe()` and `definition.describe()`. Over HTTP, it's `GET /nodes`, `POST /compile`, a run and its events.

If nothing of yours does, go on to [the worker](#the-worker-the-routes-and-fastapi).

### Lists that are now by name

You no longer have to search a list for a node or an input. Look it up by its name:

```diff
-const node = palette.nodes.find((node) => node.id === "shout");
-const input = node.inputs.find((input) => input.name === "text");
+const node = palette.nodes["shout"];
+const input = node.inputs["text"];

-for (const output of node.outputs) draw(output);
+for (const output of Object.values(node.outputs)) draw(output);
```

That goes for `nodes` and `types` of the palette, and for `inputs` and `outputs` of a node, in the palette and in a graph. `questions` of a waiting call is still a list.

!!! warning
    The keys are in order, so mind what may change it. A `jsonb` column sorts them, so don't store a description in one. And JavaScript puts keys such as `"10"` first, so start names with a letter.

### The ports of `control-if`

The palette no longer lists the [ports](glossary.md#port) of `control-if`, since its `cases` decide which it has. Instead, `takes_added_inputs` and `computes_outputs` are `true`.

So your editor reads the ports of each `control-if` from the compiled graph, with `POST /compile` or `graph.describe()`, as it does for a `control-switch`.

`cases` of both is a list of objects with a `name` and a `title`, so give it a control that writes those.

### Keys with another value

| Key | 4.7 | 5.0 |
|---|---|---|
| `json_schema`, where `is_series` is true | the schema of one item | of the whole list: read `json_schema.items` for one, and take away an array you put around it. **No error** |
| `json_schema` of a `Table` input or question | the `columns` form | `anyOf`: a list of rows, then the `columns` form. The columns are in `anyOf[0].items.properties` |
| `json_schema` of a yes or no that may now be `None`: `when` of `control-choose`, the cases of `control-if`, and a graph input that feeds only those | `{"type": "boolean"}` | `{"anyOf": [{"type": "boolean"}, {"type": "null"}]}`. **No error:** an editor that picks a checkbox by `json_schema.type` finds none |
| `json_schema` of `separator` of `text-join` | `{"type": "string"}` | has an `enum` of the five, and the port has `choices` |
| `json_schema` of a `Decimal` output | a number or a text | a text |
| `json_schema` of a graph output that may be skipped | never `null` | takes `null` too |
| `per_item_of` of a node | `per_item_of` | `loops_over`, `null` for a node called once. **No error:** JavaScript reads the old key as `undefined` |
| its value, and that of `source.series` and each of `loops` | `"lines.result"` | `{"node": "lines", "output": "result"}` |
| | `"per-word/split.result"`, inside a subgraph | `{"node": "per-word", "inside": {"node": "split", "output": "result"}}` |
| | never a graph input | `{"graph_input": "texts"}`, since a list given to a graph may be looped over |
| `none_input`, in the `progress` of a run and the `count` of an event | `none_input` | `left_out`. **No error:** JavaScript reads the old key as `undefined`. The worker sends an event a 4.7 worker stored as it was stored, so read both until those runs are gone |
| `deprecation`, with `header` and more | an object or `null` | `deprecated`, a text or `null` |
| `description` of a node | a text | a text or `null` |
| `problems` of a node in a graph | its problems | gone. They are in the graph's `problems`, where `loc` starts with `["nodes", id]` |

A `$ref` inside `json_schema.items` points into `json_schema.$defs`.

An editor that writes a graph input must keep two new keys it may have, [`type` and `columns`](OVERVIEW.md#the-type-of-a-graph-input).

**Questions that waited before the upgrade** keep the old `json_schema` in `GET /runs/{id}` and in `worker.read`, and stored events keep it for good. The answers are the same either way. But to show the question, do one of these:

- Let them be answered before you change the editor.
- Take them from `(await worker.load(run_id, allows=...)).waiting`, which has the new form.

### Where a problem is

A problem's `loc` is now the path in what you sent. **No error** for code that reads it, so search for `.loc`.

In this table, `shout` is a node with the input `mark`, and `approve` is a node that asks:

| The problem | `loc` in 4.7 | `loc` in 5.0 |
|---|---|---|
| of a node | `["shout"]` | `["nodes", "shout"]` |
| of a node's input | `["shout", "mark"]` | `["nodes", "shout", "inputs", "mark"]` |
| of a node's output or `Context`, or of a name its hook gave | `["shout", "result"]` | `["nodes", "shout"]`, with the name in `ctx` |
| of a graph input nothing takes | `[]` | `["inputs", "mark"]` |
| of a graph input's default | the first node input that takes it | `["inputs", "mark"]` |
| of a graph output | `[]` | `["outputs", "p"]` |
| in the shape of a graph record | `["record", "nodes", "shout", "foo"]` | `["nodes", "shout", "foo"]` |
| of a value for a graph input | `["inputs", "text"]` | the same |
| of an answer | `["approve"]` | `["answers", "approve~3fa2c0d1"]`, its waiting id |
| of one question of several | `["approve"]` | `["answers", "approve~3fa2c0d1", "hours"]` |
| of a decline | `["approve"]` | `["waiting_id"]` |
| of an id in `forget=` or `up_to=` | `["forget", "nope"]` | `["forget", 0]`, its index |
| of a place given to `make_graph` | `["nope"]` | `["edges", 0, 0]`, the place in the call |
| of a node `registry.upgrade` doesn't find | `["shout"]` | `["node_id"]` |
| `context_missing` | `["shout", "ctx"]` | `["context"]`, with the node in `ctx.node_id` |

An error in `problem.ctx["errors"]` has a `loc` of its own, inside the value. That one has changed for a table given as JSON, `{"columns": [...]}`. Here `amount` is the second column:

| The error | `loc` in 4.7 | `loc` in 5.0 |
|---|---|---|
| of a cell | `[1]` or `["amount"]` | `["columns", 1, "values", 0]` |
| of a whole column | `["amount"]`, or `[1]` if it has no `type` | `["columns", 1]` |
| of a column left out | `["amount"]` | `["columns"]` |

For a table given as rows, it's still `[0, "amount"]`.

In `run.cause`, `run.failed_calls`, events and `waiting`, a problem still names the call, `["shout", 1]`. Only a run that couldn't go on at all has the place a refused call has.

Over HTTP, `body` is in front, or `path` for the id in the address:

| The problem | `loc` in 4.7 | `loc` in 5.0 |
|---|---|---|
| in the graph of `POST /runs` | `["shout", "mark"]` | `["body", "graph", "nodes", "shout", "inputs", "mark"]` |
| in the shape of the graph of `POST /compile` | `["record", "nodes", "shout", "foo"]` | `["body", "nodes", "shout", "foo"]` |
| of a value for a graph input | `["inputs", "text"]` | `["body", "inputs", "text"]` |
| of an answer | `["approve"]` | `["body", "answers", "approve~3fa2c0d1"]` |
| `previous` names no run | `["previous"]` | `["body", "previous"]` |
| the run isn't there | `[]` | `["path", "run_id"]` |
| the stored run no longer loads | `["shout"]` or `["saved_run"]` | `["path", "run_id", "nodes", "shout"]` or `["path", "run_id", "saved_run"]` |
| `new_item_limit_not_taken` | `[]` | `["body", "max_items"]` |

`problems` in the answer of `POST /compile` are about the graph itself, so they have no `body`.

### Requests and streams

- Send JSON with `content-type: application/json`. Without it, `POST /runs`, `/estimate` and `/compile` answer 422.
- `GET /runs/{id}/events` answers 204 once the run ended for good and you have its last event, where it was an empty 200. A browser's `EventSource` stops there by itself. A client of your own that opens the stream again must stop there too.
- The OpenAPI page has the graph, the events and the problems now. Generate your client again.

## The worker, the routes and FastAPI

### Stop the 4.x workers first

Stop every 4.x worker before the first 5.0 worker starts. A 4.x worker can't read a run that 5.0 wrote.

And if the two share a table, each of them may take a run with a node that only the other one has, such as `control-if` or `control-decide`. That run ends `failed`.

### The worker's `context` is an async context manager

Your function now yields the context, where it returned it:

```diff
-def context(run_id: str, metadata: dict[str, str], stop: Event) -> Services:
-    return Services(metadata["user"], stop)
+@asynccontextmanager
+async def context(run_id: str, metadata: dict[str, str], stop: Event) -> AsyncGenerator[Services]:
+    yield Services(metadata["user"], stop)
```

It's called on your event loop now, and not on a thread. So:

- Read a database that blocks with `await asyncio.to_thread(...)`.
- If the context held your event loop, so that a node could call an async client, make that node an [`async def`](nodes-context.md#calling-an-async-client) and take the loop out. A script or a test that kept a loop on a thread for such a node can drop both, since `run_sync` calls an `async def` node by itself:

```diff
-def rate(ctx: Context[Services], currency: str) -> float:
-    return asyncio.run_coroutine_threadsafe(ctx.rates.get(currency), ctx.loop).result()
+async def rate(ctx: Context[Services], currency: str) -> float:
+    return await ctx.rates.get(currency)
```

An estimate no longer calls `context`.

[What a node gets](serving-runs.md#what-a-node-gets) has more on it.

### Routes of your own

| 4.7 | 5.0 |
|---|---|
| `await worker.events(...)` gives a stream | It gives `None` once the run ended for good and the client has its last event. Answer that with a 204 |
| `except ValueError` around `await request.json()` on `RefusalRoute` | Take it out. A body that can't be read is answered as a 422 |
| an `InvalidCallError` you read on the way, by its `loc` | See [where a problem is](#where-a-problem-is) |

- A JSON body with a key written twice is a 422, on your own routes on `RefusalRoute` too.
- A run whose `nodes_for` or `context` raised one of conductor's errors has the cause `raised_outside_a_node`. The log has the error.

## Recap

1. On 4.7: find the graphs and the runs that use the four nodes.
2. On a branch: change your code, run a type checker and your tests, and rewrite the graphs on a copy.
3. On the day: stop new runs, finish the old ones, stop every 4.x worker, back up the runs and the graphs, rewrite the stored graphs, and start 5.0.
