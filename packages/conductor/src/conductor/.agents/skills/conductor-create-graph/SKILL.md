---
name: conductor-create-graph
description: Writes a conductor graph record (GraphRecord, make_graph), compiles it with Graph.compile and runs it with graph.run. Use when building, saving, running, drawing, serving or debugging a conductor graph; wiring edges, setting constants, declaring a graph's inputs and outputs, giving graph inputs; reading outputs, problems or events; answering a node that asked a person (run.answer); or on "build a graph", "run a graph", "connect these nodes".
---

# Creating and running a conductor graph

A graph is data, a `GraphRecord`. It lists the graph's nodes by id. Each node names the node definition it uses, and says what each of its inputs gets. The record also names the graph's outputs.

`Graph.compile` checks a record against a registry and gives you a `Graph`, which says what is wrong with it. `graph.run_sync` runs it, and `await graph.run` on an event loop. `run.resume` and `run.again` are awaited too, each with a `_sync` twin for plain code.

To declare a node, use the **conductor-add-node** skill. The installed library is the authority on every rule: `python -m conductor.about record` (or `compiling`, `one-or-many`, `running`, `events`, `errors`).

```python
from conductor import Graph, NodeRegistry, Series

registry = NodeRegistry(category="text")


@registry.node("text-split", title="Split")
def split(text: str, separator: str = ",") -> Series[str]:
    """Splits a text at a separator."""
    return text.split(separator)


@registry.node("text-uppercase", title="Uppercase")
def uppercase(text: str) -> str:
    """Turns a text into capital letters."""
    return text.upper()


@registry.node("text-join", title="Join")
def join(parts: Series[str], separator: str = "") -> str:
    """Joins the pieces into one text."""
    return separator.join(parts)


record = {   # the record's JSON, as an editor saves it
    "inputs": {"text": {}},
    "nodes": {
        "words": {"node": "text-split", "inputs": {"text": {"graph_input": "text"}}},
        "loud": {"node": "text-uppercase", "inputs": {"text": {"sources": [{"node": "words", "output": "result"}]}}},
        "joined": {"node": "text-join", "inputs": {
            "parts": {"sources": [{"node": "loud", "output": "result"}]},
            "separator": {"constant": " + "},
        }},
    },
    "outputs": {"result": {"node": "joined", "output": "result"}},
}

graph = Graph.compile(record, registry)
if not graph.is_runnable:
    raise ValueError([(p.type, p.loc, p.msg) for p in graph.problems])
assert list(graph.inputs) == ["text"]                  # the graph inputs the record declares

run = graph.run_sync({"text": "red,green"})
assert run.outputs == {"result": "RED + GREEN"}       # the graph outputs, by name
results = run.results                                  # {node_id: {output: value}}; a node run per item gives a list, and one inside a subgraph is "round/notes"
assert results["loud"]["result"] == ["RED", "GREEN"]   # ran once per word
assert graph.describe().nodes["joined"].loops_over is None  # parts is Series[str]: one call
```

## The record as JSON

An editor writes the same record as JSON, and a host stores that:

```json
{"inputs": {"text": {}},
 "nodes": {"words": {"node": "text-split", "inputs": {"text": {"graph_input": "text"}}},
           "loud": {"node": "text-uppercase", "inputs": {"text": {"sources": [{"node": "words", "output": "result"}]}}},
           ...},
 "outputs": {"result": {"node": "joined", "output": "result"}}}
```

A graph declares what it takes and returns, the way a function declares its parameters and return value. Each graph input is declared once in `inputs`, with its `default` if it has one (`{"text": {"default": "a,b"}}`), and an entry names it. A graph output exists only in `outputs`. The record's order means nothing: `graph.inputs` and `graph.outputs` come in the order the nodes run in. A declared graph input with no `type` that no entry names is `graph_input_not_used`, and an entry naming one the record doesn't declare is `unknown_graph_input`.

A graph input has the type of what it feeds. To say it yourself, declare it: `{"count": {"type": "int"}}`, `{"names": {"type": "Series[str] | None"}}`, or a table with its columns, `{"sales": {"type": "Table", "columns": [{"name": "region", "type": "str"}]}}`. A type is written by its id, with `list[...]`, `Series[...]` and `| None` around it: `int`, `str`, `date`, `Decimal`, `Any`, `Table` or another of conductor's own, or a class's that `registry.types` has, by its name or its `@host_type`'s id, as in `{"type": "Series[Document]"}`. A generic model's is written as `registry.types` lists it, `Box[int]`. A node that doesn't take it then has the problem an edge gives (`type_mismatch`), and a type variable becomes it. An id that names no type is the graph's problem `unknown_type`. `make_graph` writes no types.

A graph input or output may also carry a `title`, a `description` and the host's `display` (`{"text": {"title": "Text to split"}}`, `{"result": {"node": "join", "output": "result", "title": "Joined"}}`). `graph.inputs`, `graph.outputs` and a subgraph node's ports show them, and a port without its own shows the node port's. They aren't in `graph.fingerprint`, so relabelling a port keeps saved runs.

A graph output whose node may be left out, because an input that doesn't take `None` may get it, is described in `graph.outputs` as an `X | None` one: `null` in its `json_schema`, and `"required": false, "default": null`. An output that may be skipped has `null` there too, and `"required": false` and no `default`, and so has one that joins some of a node's branches and not all. One that joins every branch is required, though a call that gives none of them a value skips it. In a list, `null` in the schema of its `items` is an item with no value, `None` or skipped, and `"required": false` says the whole list may be missing.

## What an input gets

Each input the record lists gets exactly one of:

- a `constant`, the same on every call;
- a `graph_input`, the caller's value, named as the record declares it in `inputs`;
- `sources`, the edges into it.

An input the record leaves out takes its declared default. A required input left out is `input_has_no_value`.

Some more rules for a record:

- A source may name one field of an output's value: `{"node": "series-split", "output": "result", "field": "email"}`. In `make_graph` that's `"series-split.result.email"`.
- Several sources into one input must be different branches of one function node (outputs whose default is `SKIPPED`), or downstream of them. Two outputs of one subgraph node are never branches, so they can't share an input. An output of a subgraph node is downstream of a branch wired into the node only if it needs that input inside. Otherwise it's `several_edges_into_one_input`.
- An if/else from `syv-conductor-nodes`: `logic-compare` (its `relation` one of `equals`, `not_equals`, `greater`, `less`, `at_least`, `at_most`, `contains`, `starts_with`, `ends_with`, `matches`, and its `value` and `other` each one text, number, yes or no, date or `Decimal`) into an input of `control-if`, which has one yes or no per case and sends its `value` to the first case that is true, or to `else`. With no `cases` given, there is one, `then`, so the outputs are `then` and `else`. For if / else if / else, give the constant `cases`, such as `[{"name": "large", "title": "More than 1.5 million"}, {"name": "medium"}]`: the inputs and outputs are `large` and `medium`, and a case's `name` is a key, like a node's id, that edges are wired to, while its `title` is what a person sees, and what you reword. `control-switch` has the same `cases`, and takes the one whose `name` is its `case`. For a text that can't be a name, add `equals`, as in `{"name": "v3_5", "equals": "3.5"}`. A missing operand (`None`) makes `logic-compare` false, `not_equals` included, so a missing value takes no case; test "is missing" with `logic-is-empty`, which takes any type, and "is not missing" with `logic-not` after it. A condition that is `None` isn't yes either, and `logic-not`, `logic-all` and `logic-any` give `None` when they get one, so that goes to `else` too. Join several answers with `logic-all` or `logic-any`, whose constant `count` gives inputs `value_1` up. For a value per way, such as a fixed text, wire the same answer into `control-choose.when`, which gives `then` when it is true and `otherwise` when it is false or `None`; never wire the outputs of a `control-if` into `control-choose`, since a skipped one skips it.
- `"off": true` on a node switches it off: it compiles, and its problems are reported (but its inputs need no value), and a run never calls it. Each of its calls is skipped, as on a branch not taken, and so is what reads only from it, which is described as an output that may be skipped. A graph input with no declared type that only nodes switched off take, and an output of one, are none of the graph's.
- A node with a single output names it `result`.
- A node id, an input, an output and a graph port are names: not empty, and with no `.`, `/`, `@` or `~` in them (`not_a_name`).

## One or many

The types decide how often a node runs:

- A `Series[X]` output wired to an input that takes one `X` runs that node once per item, and every node after it too.
- A `Series` or `Table` input collects the items again.
- A value from a node outside the loop is the same on every call.

A list or a table is one value. So a list given as a graph input or a constant, at an input that takes one value, is refused (`invalid_input_list_for_one_value`, `invalid_value`). To run once per item of it, declare the graph input a `Series` (`{"texts": {"type": "Series[str]"}}`), or use a node that returns a `Series`, such as `series-split` in `syv-conductor-nodes`.

## Writing a record from Python with `make_graph`

`make_graph(split, uppercase, join, constants={"text-join.separator": " + "})` writes a record too.

**Edges.**
- With no `edges=`, the nodes form a chain. Each node's one required input that `constants=`, `defaults=` and `inputs=` don't name is wired to the one output of the node before it.
- With `edges=[...]`, those are all the edges. Nothing is matched by name.

**Node ids.** Each node gets its definition's id. A node used twice gets `-1` and `-2` on the end, such as `text-split-1` and `text-split-2`.

**Graph inputs and outputs.** `make_graph` declares them for you:
- Each required input that gets nothing (no edge, no constant), on any node, becomes a graph input named after the input.
- Each output of a node that no edge leaves becomes a graph output named after the output. A node that any edge leaves gives none, not even an output no edge reads, such as an unwired branch: name that one in `outputs=`.
- An optional input that gets nothing keeps its own default, and a caller can't give it. Name it to let one: `inputs={"mark": "shout.mark"}`.
- The ports a node's constants decide count too: `then` and `else` of `control-if`, or `value_1` of `logic-all`.
- `inputs={"text": ["a.text", "b.text"]}` (one graph input feeding both) and `outputs={"long": "join.result"}` name some of them yourself. These are added on top of the automatic ones. An optional input named in `inputs=` keeps its own default.

**What it raises.**
- Two graph inputs that would share a name raise `graph_inputs_share_a_name`. Two outputs raise `graph_outputs_share_a_name`.
- One input given two of a constant, a graph input and edges, such as `edges=` and `inputs=` both naming `shout.text`, raises `input_given_two_ways`.
- The types a subgraph gives aren't known here. Outputs that a node names by such a type are named in `outputs=`. A node that then has no outputs raises `hook_outputs_not_named`.
- A text that isn't `"node.name"`, or whose id or name has a `/`, `@` or `~` in it, raises `invalid_place`. Its message lists the characters a name can't have.

## Quick reference

| You want | Do (examples in REFERENCE.md) |
|---|---|
| One value for two inputs | name one graph input on both, `{"graph_input": "text"}`. In `make_graph`, `inputs={"text": ["a.text", "b.text"]}`. It has the type of the one that takes the least, and each reads the value by its own type: `int` beside `float` or `T` is an `int`, while `int` and `str` are `graph_input_used_two_ways`. A `Series[str]` beside a `str` is the `Series`, and the node with the `str` runs once per item |
| Events as they happen | `async for event in graph.stream(inputs): ...`, or `run.stream()` for a run you have |
| To answer a node that asked | `run = run.answer(run.waiting[0], answer)`, or `run = run.answer({waiting.id: answer, ...})` for several, then `run = run.resume_sync()` |
| To refuse to answer it | `run = run.decline(run.waiting[0], reason="...")`: the run is `declined` with `answer_declined`, and has ended for good; `run.again_sync()` starts a new run that asks again |
| A service or the caller inside a node | `graph.run_sync(context=HostContext(caller=caller))`, with the class named on the registry: `NodeRegistry(context_type=HostContext)` |
| One node run, as in an editor | `run = run.again_sync(changed, up_to=["answer"])`: calls `answer` and the nodes it needs, never another; `run.resume_sync()` calls the rest. `forget=["answer"]` calls it again though nothing changed, and `forget=["round/notes"]` one node inside a subgraph. Also on `graph.run`, and `up_to=` on `run.resume` and `run.stream`. The rest of the graph may have problems or an input missing. `graph.inputs_up_to(["answer"])` is the part of `graph.inputs` such a run takes: the fields to show first. To stream it: `graph.stream(inputs, up_to=["answer"])` |
| A limit on a run | `run.resume_sync(timeout=60)`; `run.resume_sync(cancel=threading.Event())`, or the same on `graph.run` and `run.stream`, which ends the run for good, as `run = run.cancel(reason=None)` ends a waiting one; `run.stream(hand_back=threading.Event())` to stop and go on later, here or in another process; `graph.run_sync(max_items=1000)`, and `run = run.resume_sync(max_items=n)` to go on under another; `check_limits(timeout=..., checkpoint_every=...)` checks limits from settings at startup |
| To save | `graph.record.model_dump_json()`, the record as a `GraphRecord`. A run: `run.to_json()`, and `Run.from_json(saved, graph)` to read it back. `graph.fingerprint` tells whether two records do the same, whatever their labels; it stays the same within a major version. Without a compiled graph, or for an approval, hash the JSON of `record.without_labels()` with sorted keys |
| One JSON schema of a graph's inputs, as a model's tool or an HTTP body needs | `graph.schemas.inputs_schema()`, and `graph.schemas.outputs_schema()` for what `run.outputs_to_json()` writes. Don't put the `json_schema` of each input in one yourself: a `$ref` in it then leads nowhere |
| Nodes as the tools of a Pydantic AI agent | `Agent(model, toolsets=[NodeToolset(registry, ["price"])])`, from `conductor_ai`, the package `syv-conductor-ai`. Each node and subgraph you name is a tool, and the model can call it with any arguments, so never name a node that a subgraph guards. See [Nodes as an agent's tools](https://syv-ai.github.io/conductor/agents.md) |
| All your graphs as the tools of a Pydantic AI agent, each run by its id | `GraphToolset(find)`, from `conductor_ai`, where `async def find(ctx, id)` returns the compiled graph, or `None` when this user may not run it. The agent gets the tools `get_graph_inputs(id)` and `run_graph(id, inputs)`. If a graph can change, put its version in the id, `"12@9"`. For a person's yes, write `.approval_required(fn)` around everything else. See [Let the agent run your graphs](https://syv-ai.github.io/conductor/agents.md#let-the-agent-run-your-graphs) |
| A tool of an agent whose run a job makes, or whose inputs a person looks over first | a `WrapperToolset` around the `NodeToolset` that raises `CallDeferred` with the graph's record and the inputs; then give the agent `tool_result(run)`. See [A tool whose run is made elsewhere](https://syv-ai.github.io/conductor/agents.md#a-tool-whose-run-is-made-elsewhere) |
| A language model in a graph, one that asks a person too | a node that asks it, and for questions a chain of a turn, a reply and another turn. See [A model in your graph](https://syv-ai.github.io/conductor/model-in-a-graph.md) |
| How big a graph is, before it runs | `graph.node_count`: its function nodes, with those inside its subgraphs. A small record can come to a huge graph, and conductor sets no limit, so a host that takes graphs from people sets its own |
| A node that runs another graph, as an agent runs its tools | compile the graph once, outside the node, and in its function `graph.run_sync(inputs, context=ctx, cancel=ctx.cancel)`, or `await graph.run(...)` in an `async def`; offer only a graph whose `asks` is false. See [A node that runs graphs](https://syv-ai.github.io/conductor/nodes-context.md#a-node-that-runs-graphs) |
| What an editor draws from | `graph.describe()`, whose nodes carry the `deprecated` text of the version they name, and `registry.describe()` for the palette, with each category's title in `categories` |
| Who may read a document, or another value of yours | the node that opens it checks, with the run's context saying who asks (`Context[...]`), and `Policy(reuse_when_inputs_match=False)`, since reuse doesn't look at the context. A node whose own function calls that node, or runs a graph with it, needs the same policy. A walk over the graph can't find every way a value reaches a node ([Who may read what](https://syv-ai.github.io/conductor/OVERVIEW.md#who-may-read-what)) |
| Your own values in a stored graph, to tell the person who edits early | `for loc, document in graph.values_of(Document): ...`: the values of the class the graph sets, in constants, inputs' defaults and subgraphs, each at its path in the graph record, as a problem's `loc`; `inputs=` adds a caller's. It misses a value kept as plain JSON on an input that takes any value, which `graph.values_of(object)` yields, one inside a table, one a node makes as it runs, and one on a node that didn't compile |
| A registry for one request | `per_request = NodeRegistry()`, `per_request.add_subregistry(registry)`, `per_request.add(*definitions)` |
| HTTP routes | `worker = Worker(SqliteRunStore("runs.db"), nodes_for=)`, or a `RunStore` of your own over another database (`max_runs=` caps the runs one worker resumes at once, so workers on several replicas share them; `checkpoint_every=0` saves after every outcome recorded, for a few calls that cost money), then `app.include_router(run_router(worker, metadata=, run_filter=))`. `Worker` and `SqliteRunStore` are in `conductor_providers`, which needs no web framework, and `run_router` in `conductor_providers.fastapi`, which needs `syv-conductor-providers[fastapi]`. A client answers with `{"answers": {waiting_id: value}}`, and starts a new run from one with `{"inputs": {...}, "forget": [node_id]}` on `/again`. See [Serving runs over HTTP](https://syv-ai.github.io/conductor/serving-runs.md) |
| HTTP routes of your own | the same `Worker`, called from your routes and entered with `worker.serving()` in the lifespan, on `APIRouter(route_class=RefusalRoute)` so they refuse a call as the router does. Each method that changes a run also goes on with it: `await worker.create(...)` stores a run and starts it. `await worker.load(run_id, allows=)` gives the `Run`, for what each node gave (`run.results`); `worker.read` gives the view, at far less cost. Inside a database transaction of your own, or on a process that doesn't serve, use `worker.writes`, which only works the write out: apply it, commit, then `worker.resume(run_id)`, or leave the run to the sweep. `resume` gives a run that waits or has ended for good as it is, so call it after every write; when `writes.answer` or `writes.admit` gave `None` there was nothing to write, so call `worker.read` instead, since a `resume` would try a failed run again (`python -m conductor.about serving-runs`). A decline of a question that waits stops a running run's calls as a cancel does, so send no `cancel` beside it. A cancel ends any run that hasn't ended for good, a failed one too. A cancelled run is final, as a declined one is: an answer or a decline is refused, a resume gives it as it is, and `again` starts a new run from it. A cancel takes `reason=` (`{"reason"}` on `POST /cancel`), kept in `run_cancelled`'s `ctx.reason`, so keep no column of your own for why a run was cancelled. Runs in a table of your own: `worker.writes` gives each host write as a sync `StoredRun` or `RunWrite` you apply yourself, `RunView.of_row(row)` gives a row's view with no I/O, `dataclasses.fields(StoredRun)` and `asdict` name and fill the ten columns, `Worker(..., hold_runs=True)` holds every run until `admit`, whichever way it was started, and SQL names statuses by `RUN_GOING_ON`, `RUN_ENDED_EARLY` and `RUN_ENDED_FOR_GOOD`. Your `context` is called as `context(run_id, metadata, stop)`, `current_run_id()` gives the id anywhere in a resume call, and `handler.addFilter(run_id_filter)` puts it on log records. See [Your own routes](https://syv-ai.github.io/conductor/serving-runs.md#your-own-routes) and [Runs in your own database](https://syv-ai.github.io/conductor/runs-in-your-database.md) |

## Common mistakes

| Mistake | Fix |
|---|---|
| `try` around `Graph.compile` | it raises only for what isn't a graph record: text that isn't JSON, or a wrong shape (`InvalidCallError`, one problem per fault, such as `extra_forbidden`). Catch that where the record comes from outside. Every other fault is in `problems`; read `is_runnable` |
| Rebuilding the record to change a value per run | pass it with `graph.run_sync(inputs)`, or use a graph input with a `default` the caller may change |
| A loop node, or a `for` around `run` | wire a `Series` output to the node. The engine runs it once per item |
| A table wired to an input of one value (`type_mismatch_whole_table_or_list`) | put a node between them that returns the table's rows as a `Series`, such as `series-split`, and wire its result or one field of it. To join two tables on a key, wire both whole into one node |
| One value wired to a `Series` or `Table` input (`type_mismatch_series_given_one_value`) | if the node takes one value per call, declare the input as one `T`. If it should get every item of a loop, collect them first in a node outside the loop, such as `series-collect`, and wire its result in |
| A `Series` wired to a `list[T]` input (`type_mismatch_series_into_list`) | declare the input `Series[T]`, which takes every item as one list |
| Items of two Series at one node (`series_not_nested`) | put one inside the other: wire the first into the node that makes the second. Or give one of them whole to a `Series` input |
| `except` around `run` for a pause, an error or a timeout | these are statuses. Read `run.status`, `run.cause` for why it ended early (reading `run.outputs` of a run that isn't complete raises `RunError`, from the node's traceback), and `run.failed_calls` for the failed calls that a node's `Policy(on_failure="skip")` skipped |
| `graph.run_sync` in a server's event loop | it holds up the loop. Write `await graph.run(...)`, or `async for event in graph.stream(inputs)` to follow it. `async def` nodes are called on that loop, and the others on threads |
| `graph.run(inputs).outputs` (`AttributeError`) | `graph.run` is awaited: `(await graph.run(inputs)).outputs`, or `graph.run_sync(inputs).outputs` in plain code |

## Debugging

Read `graph.problems` first, then print every event of `run.stream()`. A failure is a `Problem` with a `type`, `msg` and `ctx`, and its `loc` is the path in the graph record, such as `("nodes", "shout", "inputs", "mark")`, or for a run the call that failed, `("shout", 1)`. The problem of a `syv-conductor-nodes` node, such as `not_json`, is in `conductor_nodes.PROBLEMS`, with what each `ctx` key means. `msg` is for whoever builds the graph. To show people your own words, give a sentence by type, `words = PROBLEMS.reword({"missing_input": "'{graph_input}' mangler."})`, and show `words.words(problem)`, or `words.words(problem, name=title)` with your own title for the input (`python -m conductor.about problem-and-error-types`). A `subgraph_has_problems` has the line that lists the problems of the subgraph's own graph: run it, and mend them there. `graph.describe()` says how often each node runs.
