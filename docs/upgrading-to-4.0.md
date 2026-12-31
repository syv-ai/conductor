# Upgrading from 3.0 to 4.0

This page is for a host that runs conductor 3.0: a registry with nodes of its own, stored graph records, saved runs, and perhaps runs served by `syv-conductor-providers`. On 2.x, [upgrade to 3.0](upgrading-to-3.0.md) first.

The [changelog](https://github.com/syv-ai/conductor/blob/main/CHANGELOG.md) has the reason for each change and every detail. The reference, `python -m conductor.about`, has the rules of 4.0.

## The order

1. **Change your code** on a branch, with 4.0 installed: [what changes with no error](#what-changes-with-no-error), and [the rest](#what-to-change-in-code). [What behaves differently](#what-behaves-differently) has the details. A host that doesn't use `syv-conductor-providers` skips the worker and the routes.
2. **Run [the check](#what-to-change-in-stored-data) on every stored graph and run**, on that branch, and on 3.0 to compare with.
3. **Mend what it lists while 3.0 still runs.** Fix the graphs, and finish or cancel the runs on 3.0, as [the table there](#what-to-change-in-stored-data) says. A run keeps the record it started with, so mending your stored record doesn't help it.
4. **Deploy.** You need not stop 3.0 first: [3.0 and 4.0 can run side by side](#30-and-40-side-by-side), and you can go back.
5. **Deploy the clients of your HTTP routes** as soon as the last 3.0 process is gone, and [never before](#the-routes). Until a client is deployed, every answer it sends is a 422.

The tables need no migration. Runs that wait, run or are held carry on in 4.0, all but those the check lists. Fingerprints and the ids of questions stay the same.

## What changes with no error

No tool finds these for you. The likeliest to hurt come first. Search for each as plain text, such as `rg -F '.again('`: without `-F`, `rg` refuses a lone bracket.

| What changes | Search for | What to do |
|---|---|---|
| A call past its `attempt_timeout` is made again when its node has `retries`, so it may pay or send twice | `attempt_timeout` | Give such a call [an idempotency key, or a timeout of its own](#timed-out) |
| `worker.create` and `worker.again` start the run at once, also before your transaction commits | `worker.create`, `.again(` | Use [`worker.writes`](#create-in-a-transaction) there |
| `checkpoint_every=0` gives hundreds of copies of the run where it gave a few | `checkpoint_every` | Pass [a number above 0](#checkpoints), unless the calls are few and cost money |
| `max_items=None` on a `resume`, or `null` over the route, removes the run's limit, where it kept it | `max_items` | Leave it out to keep the limit |
| A served run has no time limit | `Worker(` | Pass [`timeout=300`](#no-time-limit) if you relied on it |
| A cancel ends a failed run for good, where it could be resumed | `cancel` | Don't cancel [a run you may resume](#a-cancel) |
| `run.results` and `results_to_json()` have the nodes inside subgraphs too | `results` | Take [the graph's own nodes](#results) |
| `run.inputs` leaves out the graph's defaults | `.inputs` | Fill them in [where you show them](#inputs) |
| A problem's code is gone or split, so a comparison never matches | the command below | Look each code up in [the table](#your-own-words-for-problems) |
| A problem inside a subgraph is no longer in the graph that uses it, so an editor can't mark the inner node by its `loc` | `.loc` | Show it in [the subgraph's own graph](#graphs) |
| `only_costs_nothing=True`, and `POST /estimate` with a `previous`, count reused calls as finished | `only_costs_nothing`, `/estimate` | Show [the calls left](#estimates): `total - finished - waiting` |
| Outputs come in the order the nodes run in | `.outputs` | [Sort them by name](#outputs) where the order counts |
| An unnamed column is `""`, never `column_0` | `column_0` | Read [`""`](#tables) |
| Each event has `at`, so it no longer equals one made by hand, as in a test | `RunEnd(`, `NodeStart(`, `"run_end"`, `"node_start"` | Compare [without the times](#event-times) |

This finds the codes that are gone or split, also in a dict or a file of texts by code:

```bash
rg 'run_not_resumable|new_item_limit_while_running|invalid_decline_reason|ask_not_declared_in_source|invalid_answer_to_question|unknown_output|invalid_edge_value|run_unwritable|named_value_invalid|choices_invalid|execution_failed|table_cell_not_kept'
```

## What to change in code

The most likely change comes first. The last column is plain text to search your code for, with `rg -F`.

| 3.0 | 4.0 | Search for |
|---|---|---|
| `graph.with_inputs(inputs, previous=kept).with_forgotten("fetch")` | `graph.with_inputs(inputs, previous=kept, forget=["fetch"])` | `with_forgotten` |
| `run.with_forgotten("fetch").resume()` | `run.again(forget=["fetch"])` | `with_forgotten` |
| `run.again(changed, max_items=50)`, and `run.with_inputs` with it | `run.with_max_items(50).again(changed)` | `max_items` |
| `only_costs_nothing="no"`, or any other value that isn't a `bool` | `only_costs_nothing=False` | `only_costs_nothing` |
| `GraphRecord(outputs={"result": Source("join", "result")})` | `GraphRecord(outputs={"result": GraphOutputRecord(node="join", output="result")})` | `Source(` |
| `Run.declines_as_json({waiting_id: reason})` | `{waiting_id: reason}`: a reason is text, or `None`, and `run.with_decline` checks it when you give it | `declines_as_json` |
| `Run.reason_as_json(reason)` | `reason`, text or `None`: `run.with_cancel`, `worker.cancel` and `run.with_decline` check it | `reason_as_json` |
| `question.node or "unknown"`, or another check for `None` on `node` or `version` of a `Question` or a `Waiting` | `question.node`: both are always there, so a test that makes one gives both | the pattern below |
| `NodeRegistry(context_type=Session[str])`, a generic class given its arguments | `NodeRegistry(context_type=Session)` | `context_type=` |
| `definition.inputs`, `definition.context`, and [other members of conductor's own](#members-that-are-gone) | what each stood for | see the table there |

A type checker finds each of these but the check for `None` and the `context_type`. The old call raises, and the check for `None` only does nothing now. This finds such checks, and not every `@registry.node`. It is a pattern, so leave out `-F`:

```bash
rg '\.(node|version) (is|or|==|!=)|(if|not) [\w.]+\.(node|version)\b'
```

### Calling some nodes again, and stopping at one

`forget=` names the nodes to call again though nothing they receive changed. `graph.with_inputs`, `graph.run`, `run.with_inputs` and `run.again` take it. It is a list: one id given as text is refused, and so is an id the graph doesn't have (`node_not_in_graph`, with `forget` first in its `loc`). A node inside a subgraph is named by its path, `forget=["round/notes"]`, where 3.0 could forget only the whole subgraph.

`up_to=` is new. It calls the nodes you name and the ones they need, and never another. If you cut a graph down to run one node of it, run the whole graph up to that node instead. From 4.3.0 the rest of the graph may be unfinished: `up_to=` asks only for what the named nodes need. In 4.0 to 4.2 a node with a problem, or a required input left empty, refuses the run, also where `up_to=` never goes. So there, if your editor holds unfinished graphs, still cut out the nodes that can't run and every node that depends on them, and use `up_to=` on the rest:

```python
from conductor import ExternalError, Graph, NodeRegistry, make_graph

registry = NodeRegistry()  # yours: your nodes


@registry.node("fetch", title="Fetch", description="Fetches a page.")
def fetch(url: str) -> str:
    return f"the page at {url}"


@registry.node("shorten", title="Shorten", description="Keeps the first words.")
def shorten(text: str, words: int = 2) -> str:
    return " ".join(text.split()[:words])


@registry.node("send", title="Send", description="Sends a mail.")
def send(body: str) -> str:
    raise ExternalError("there is no mail server")


graph = Graph.compile(make_graph(fetch, shorten, send), registry)
kept = graph.run({"url": "example.com"}, up_to=["shorten"])  # no mail is sent
print(kept.status, kept.results["shorten"])  # ready {'result': 'the page'}

again = kept.again(forget=["fetch"], up_to=["shorten"])  # fetches again, though the url is the same
print(again.status)  # ready
```

`max_items` is gone from `run.with_inputs` and `run.again`, where `None` meant "keep the limit". A run made from a run keeps its limit, and `run.with_max_items` changes it. `graph.with_inputs` and `graph.run` take `max_items` as before.

<a id="estimates"></a>`run.resume(only_costs_nothing=True)`, which is [`run.estimate()` in 5.0](upgrading-to-5.0.md), still calls only the nodes that cost nothing. In a run made from another, it now also reuses the calls that need not be made again, and skips a branch not taken, whatever they cost. So an estimate, also from `POST /estimate`, no longer counts them as calls to make. The calls left are `total - finished - waiting` of `run.progress`. If every call is reused, the run is `complete`, where it was `ready`.

### Where the worker is imported from

The worker, the store and the views need no FastAPI, so they moved out of `conductor_providers.fastapi`, and each name is in one place. Search for `conductor_providers`.

| 3.0 | 4.0 |
|---|---|
| `from conductor_providers.fastapi import Worker`, and `RunStore`, `StoredRun`, `RunChanges`, `RunWrite`, `HostWrites`, `StoreFailedError`, `RunView`, `RunOutcome`, `SERVING_PROBLEMS`, `current_run_id` and `run_id_filter` | the same names from `conductor_providers` |
| `from conductor_providers.fastapi import run_router`, and `RefusalRoute` | the same |
| `from conductor_providers.fastapi.testing import check_run_store`, and `check_run_writes` and `resume_here` | the same names from `conductor_providers.testing` |
| `syv-conductor-providers` in your dependencies, for the routes | `syv-conductor-providers[fastapi]`. `syv-conductor[all]` has FastAPI too, and `syv-conductor[providers]` no longer does |
| `logging.getLogger("conductor_providers.fastapi")`, the worker's logger | `logging.getLogger("conductor_providers")` |

Without FastAPI installed, `import conductor_providers.fastapi` is a `ModuleNotFoundError` that says what to install.

### The worker

In 3.0, `create` and `again` only stored a run, and `answer` went on with one. Now every method of a `Worker` that changes a run goes on with it, and `worker.writes` only works a write out for you to apply.

| 3.0 | 4.0 | Search for |
|---|---|---|
| `created = await worker.create(...)`, then `await worker.resume(created.id, ...)`, and the same for `again` | `await worker.create(...)` | `worker.resume`, `.again(` |
| `worker.create(...)` in a transaction, or in a process that doesn't serve | `worker.writes.create(graph, inputs, metadata, run_id=...)`, and insert the row it returns. `previous=` takes the row of the previous run, not its id | `worker.create` |
| `worker.again(run_id, ...)` in a transaction, or in a process that doesn't serve | `worker.writes.again(row, inputs, metadata, run_id=...)`, and insert the row it returns. `row` is the old run's, and `run_id` the new one's | `.again(` |
| `worker.answer(..., resume=False)`, and `cancel` and `admit` with it | `worker.writes.answer(row, answers)`, and apply the write it returns | `resume=` |
| `worker.decline(...)` in a transaction | `worker.writes.decline(row, waiting_id)`, applied in the same way | `.decline(` |
| `run_router(worker, ..., start=False)` | `Worker(..., hold_runs=True)`, which [holds every run](#hold-every-run), those your own code starts too | `start=` |
| `start=False` on a call that makes a new run | [Hold only that run](#hold-only-some), in the row you insert | `start=` |
| `start=False` on an `answer` | `Worker(..., hold_runs=True)`, as for the routes | `start=` |
| `worker.resume(run_id, start=True)`, to start a run that failed though you hold runs | `worker.resume(run_id)`, then `worker.admit(run_id)`, for a run that ended early. If the process dies between the two, the run stays held until you admit it | `start=` |
| `resume_here(worker, created.id)` in a test, after `worker.create(...)` | `store.create(worker.writes.create(..., run_id="r1"))`, then `resume_here(worker, "r1")` | `resume_here` |
| `Worker(..., resume_timeout=600)` | `Worker(..., timeout=600)` | `resume_timeout` |
| `Worker(...)` with no `resume_timeout`, and runs you want ended after five minutes | `Worker(..., timeout=300)`. [The default is no limit](#no-time-limit) | `Worker(` |
| `worker.resume(run_id, max_items=None)`, to resume with the limit the run has | `worker.resume(run_id)`. `None` now removes the limit | `max_items` |
| `run_not_resumable` caught from a `resume` | Take the run it returns, and read its `status` if you need to know that it was cancelled or declined | `run_not_resumable` |

<a id="create-in-a-transaction"></a>**Look for `create` and `again` inside a transaction first.** Nothing refuses them there. In 4.0 the worker starts the run at once, before your commit, so it may run what you then roll back.

<a id="no-time-limit"></a>**A run has no time limit unless you set one.** In 3.0 each resume call ended `timed_out` after 300 seconds, a healthy one too. In 4.0 it goes on until the run is done, waits or fails. Set `timeout=` if you relied on the limit to end runs that hang. It starts no new call after that time, and waits for the calls going on, so give a node that may hang an `attempt_timeout` too.

**`worker.writes` checks no access.** `worker.answer(..., allows=...)` turned away a run the request may not see. `worker.writes` takes a row and no `allows`, so check the metadata of each row you read yourself, that of a `previous` run too.

A write of your own has one pattern: work it out, apply it, commit, then resume.

```python
import asyncio
import json
from collections.abc import Callable, Mapping
from typing import Any

from conductor import GraphRecord
from conductor_providers import RunStore, RunView, Worker


async def start(worker: Worker[dict[str, str], Any], store: RunStore, record: GraphRecord, inputs: Mapping[str, object], run_id: str) -> RunView:
    row = await asyncio.to_thread(worker.writes.create, record, inputs, {"user": "anna"}, run_id=run_id)
    await store.create(row)  # yours: your transaction, with your other rows, then its commit
    return await worker.resume(run_id, allows=lambda metadata: True)  # or leave the run to the next sweep


async def answer(
    worker: Worker[dict[str, str], Any], store: RunStore, run_id: str, answers: Mapping[str, object], allows: Callable[[dict[str, str]], bool]
) -> RunView:
    while True:
        row = await store.get(run_id)
        if row is None or not allows(json.loads(row.metadata)):  # with a metadata_type: Member.model_validate_json(row.metadata)
            raise LookupError(run_id)  # yours: your 404
        write = await asyncio.to_thread(worker.writes.answer, row, answers)
        if write is None:  # nothing to write, so nothing to go on with
            return await worker.read(run_id, allows=allows)
        # yours: apply the write in your transaction, then commit. False when another writer moved the row on: read it again
        if await store.update(run_id, write.rev, write.changes, write.event):
            return await worker.resume(run_id, allows=allows)
```

A cancel and a decline go the same way. When `writes.answer` or `writes.admit` returns `None`, give the run as `worker.read` does, as `answer` does here, and [don't call `resume`](runs-in-your-database.md#after-the-commit): it would try a failed run again. [Your writes](runs-in-your-database.md#your-writes) shows how to apply a write in SQL.

<a id="a-cancel"></a>**A cancel ends a run that failed, stopped or timed out too.** In 3.0, `worker.cancel`, `writes.cancel` and `POST /cancel` left such a run as it was, so a later resume went on with it. Now it ends `cancelled`, with your reason and one more `run_end` in its events, as `run.with_cancel()` ends it. `writes.cancel` returns `None` only for a run that is complete, cancelled or declined. A 3.0 process still leaves the run as it is.

**`resume` gives a run that waits, or is complete, cancelled or declined, as it is.** So the `resume` after your commit has nothing to catch, whether another worker took the run in between or your own write ended it. A cancelled or declined run is still final: `resume` calls nothing and writes nothing. With `max_items`, any run that didn't end early refuses it as `new_item_limit_not_taken`, which takes the place of `new_item_limit_while_running` and `run_not_resumable`.

<a id="hold-only-some"></a>**To hold only runs you insert yourself, leave `hold_runs` off.** Insert the row from `worker.writes.create` or `worker.writes.again` as `dataclasses.replace(row, owner=None, lease_until=None)`. No worker takes that run until you apply the write that `worker.writes.admit(row)` returns, or call `worker.admit`. Every other run starts by itself, also one that is answered over the routes.

<a id="hold-every-run"></a>**`hold_runs=True` holds every run that would start, whichever way it comes.** That goes for a run answered over `/answers` too. No route admits one, so your own code must call `worker.admit` for each. To start a run of your own at once, or to answer one, let it go in the same write: [Starting a run at once](runs-in-your-database.md#starting-a-run-at-once) has the code. Give every worker on one store the same value. Rows that 3.0 stored held stay held.

**A method that starts a run needs a serving worker.** `create` and `again` now raise a `RuntimeError` on a worker that never entered `serving()`, as `answer` and `resume` do, and store nothing.

### The routes

| 3.0 | 4.0 |
|---|---|
| `POST /runs/{id}/answers` with `{"approve~3fa2c0d1": true}` | `{"answers": {"approve~3fa2c0d1": true}}` |
| `POST /runs/{id}/again` with `{"text": "b"}` | `{"inputs": {"text": "b"}}`, and `"forget": ["fetch"]` beside it if you like |
| `POST /runs/{id}/resume` of a run that waits, or is complete, cancelled or declined: a 409 | a 202, with the run as it is |
| `POST /runs/{id}/resume` with `{"max_items": null}`: the run keeps its limit | the run has no limit any more, and a run that didn't end early refuses it, a 409. Send no `max_items` to keep the limit |
| `POST /runs/{id}/cancel`: a 200 | a 202, as the other routes that change a run |
| `POST /runs/{id}/cancel` of a run that failed, stopped or timed out: the run as it is | the run, `cancelled` |
| `POST /runs/{id}/resume` with `max_items`, of a run that didn't end early: a 409, `run_not_resumable` | a 409, `new_item_limit_not_taken` |
| `POST /runs`, or `/again`, of a new run that your own `run_filter` turns away: a 404, though the run was started | a 202, with the run |
| each run a route gives | the same, with a new key `failed_calls` |
| each event | the same, with a new key `at`, and `seconds` in a `node_complete` |

4.0 answers a bare body with a 422 and writes nothing, so the person can answer again.

**Never send the new `/answers` body to a 3.0 server.** It reads `{"answers": {...}}` as an answer to a question with the id `answers`. While the run is running, it says 202 and queues that. When the run stops, it refuses it as `not_waiting`, and what the person answered is lost. So switch your clients only once the last 3.0 process is gone. If you go back to 3.0, have them send the old bodies again before anyone answers.

If you generate a client, generate it again from the new OpenAPI document. The two bodies are named `Answers` and `Again`, and a `Waiting` always has `node` and `version`. If your old client refuses keys it doesn't know, make it ignore them before you deploy 4.0.

### Members that are gone

Some public classes had members that only conductor itself used, or that handed out objects of its own. They are gone. Where a member told you something, this tells you the same:

| 3.0 | 4.0 |
|---|---|
| `definition.inputs` | `definition.describe().inputs`, a list of each input's `PortDescription`: its `name`, `type`, `required`, `default` and the rest. If the `type` names one class, such as `str` or a `money` of your own, `registry.types[type]` is that class. `int | str`, `list[int]` and `Table` aren't in it: for those, `json_schema` says what the type holds |
| `definition.context` | [`check_registry(registry)`](#a-nodes-context), to find each node whose `Context` your runs don't give |
| `definition.input_names`, `definition.output_names` | `[port.name for port in definition.describe().inputs]` and `list(definition.outputs)` of a function; `definition.graph.inputs_offered` and `.outputs_offered` of a subgraph |
| `definition.required_inputs`, `.required_constants`, `.input_default(name)` | `required`, `constant_only` and `default` of each port in `definition.describe().inputs`; in `registry.describe().nodes` for a subgraph too |
| `definition.described_as(...)` | `definition.describe()` |
| `definition.where_declared` | `__module__` and `__qualname__` of `definition.function` |
| `definition.code_text` | nothing, if you used it to see which nodes changed: see [below](#a-nodes-code) |
| `definition.running_calls` | nothing: it is conductor's own |
| `record.graph_inputs_taken` | `record.inputs_offered`, which leaves out what only nodes switched off take |
| `record.shape()` | `Graph.compile(record, registry).fingerprint`, to tell whether two records are the same graph |
| `policy.most_at_once` | `policy.concurrency or 1` |
| `policy.threaded` | `(policy.concurrency or 1) > 1 or policy.attempt_timeout is not None` |
| `RunOutcome.of(run, status)`, `RunView.of(run, status)` | `RunView.of_row(row)`, for a run in your table |
| `error.within(place)` of a `NodeDeclarationError` | `NodeDeclarationError(error.problems[0], place)` |

`definition.compute_added_inputs` and `definition.compute_outputs` stay, with the function you gave at `.function`.

<a id="a-nodes-context"></a>**To find a node whose `Context` your runs don't give**, call `check_registry(registry)` from `conductor.testing`. It gives other problems too, so take those whose `type` starts with `context_does_not_fit`. The `loc` of each is the node's id and version, `("sign", 1)`. If your registry may take nodes from elsewhere while it runs, call it before you use the registry.

Nothing public says whether a node takes a context at all. `check_registry` can tell you in a roundabout way: make a registry with a class no node asks for, such as an empty `Nothing`, `asks = NodeRegistry(context_type=Nothing)`, and `asks.add(*registry)`. Then `check_registry(asks)` gives such a problem for each node that takes one, all but a node that asks for `Context[object]`, which any class fits.

<a id="a-nodes-code"></a>**To see which nodes' code changed**, you need no `code_text`. Conductor compares each node's code itself when a run reuses another's work, and calls a node again when its code changed. `up_to=` keeps it from calling the nodes you don't ask for. If one of those has changed, it has no result, and the run ends `ready`: read what the nodes gave from `run.results`, since `run.outputs` is only for a complete run.

- **To know which nodes still hold before anything is called**, go up to no node: `graph.with_inputs(inputs, previous=earlier).resume(up_to=[]).progress`. A node still holds when `progress.nodes[id]` has as many `finished` as `total`, and a node after a changed one doesn't. If a node takes a context, this needs a `context=` too, though it calls nothing. An instance of your class with nothing in it will do.
- **Some code conductor doesn't see**, such as another package's or a data file a node opens. Hash your own files for that, and give the nodes that use a changed one as `forget=`.
- **A hash you stored with `code_text` in it** no longer matches, so each node you kept with one is called again once after the upgrade.

### Your own words for problems

If you show people conductor's `msg`, and compare no codes, skip this part. Two mistakes that are fixed in different ways now have two codes, and no `ctx` holds an English phrase or a list of every name that would have been right.

**Give your sentences to conductor.** The code that fills them, and the rules for when to show `msg` instead, can go. This refuses, all at once, each sentence whose code is gone, and each with a `{key}` that is gone, such as `{inputs}` in one for `unknown_graph_input`:

```python
import conductor_nodes
from conductor import PROBLEMS, Problem, ProblemCatalogue
from conductor_providers import SERVING_PROBLEMS

# leave out the catalogue of a package you don't use, and add your own
danish = ProblemCatalogue.joined(PROBLEMS, conductor_nodes.PROBLEMS, SERVING_PROBLEMS).with_sentences(
    {"unknown_graph_input": "Grafen har intet input '{name}'.", "invalid_input": "'{name}' er forkert: {reason}."},
    errors={"greater_than_equal": "det skal være mindst {ge}"},  # words for a {reason}, by the code in ctx.errors
)

saved_by_3_0 = Problem(
    type="unknown_graph_input",
    loc=("inputs", "txet"),
    msg="The graph has no input 'txet'. Its inputs are text.",
    ctx={"name": "txet", "inputs": ["text"]},
)
print(danish.words(saved_by_3_0))  # The graph has no input 'txet'. Its inputs are text.
```

[In your own words](OVERVIEW.md#in-your-own-words) shows a server with two languages.

**It can't find three things**, so look for them yourself:

- **A sentence that can still be filled, but is wrong now.** One for `timeout` may say that the call isn't retried, and it is now. One for `input_given_two_ways` that has only `{input}` has lost the node: write `{node_id}.{input}`. One for `invalid_argument` may say that the type is wrong, and the text may be one JSON can't write.
- **A code you have no sentence for.** It is shown in English. A test such as the one in [In your own words](OVERVIEW.md#in-your-own-words) names them.
- **Code that compares `problem.type`** with a code that is gone or split. It never matches, and nothing says so.

This table has every code and `ctx` key that changed. "Reworded" means that conductor's own sentence is another, so read yours again.

| 3.0 code, and when | 4.0 code | What changed in `ctx` |
|---|---|---|
| `unknown_input` | `unknown_input`, reworded | no `inputs`: `graph.describe()`, or the registry, has the node's inputs. New `version`, the version the node was read as |
| `unknown_output`, of an output the node doesn't have | `unknown_output`, reworded | no `outputs`, and it never has `field`. New `node_id` and `input` |
| `unknown_output`, with `ctx.field` | `unknown_output_field` | `field` is always there. No `outputs`, which had each field as `node.output.field`. New `node_id` and `input` |
| `unknown_output_field_of_whole_table_or_list` | the same | no `outputs`, no `fields`. New `node_id` and `input` |
| `edge_names_missing_node` | the same | new `node_id` and `input` |
| `series_from_different_branches` | the same | new `node_id` |
| `type_mismatch_whole_table_or_list` | the same | no `fields` |
| `type_mismatch_missing_column` | `type_mismatch_missing_column`, reworded | no `has` |
| `graph_output_not_found` | `graph_output_not_found`, reworded | no `outputs` |
| `unknown_node` | `unknown_node`, reworded | no `choices` |
| `node_not_in_graph` | `node_not_in_graph`, reworded | no `nodes` |
| any code of a problem inside a subgraph, in the graph that uses it | `subgraph_has_problems`, once for each node that uses the subgraph. The problem itself is in [the subgraph's own graph](#graphs), with its code | `node`, `version`, `count` and `graph` |
| `subgraph_contains_itself`, at the node inside that leads back | `subgraph_contains_itself`, reworded, at each node that uses the subgraph: `("i",)`, where it was `("i", "again")` | new `version`, and `through`, the node inside that leads back |
| `unknown_graph_input` | `unknown_graph_input`, reworded | no `inputs` |
| `invalid_answer_to_question`, with `missing` in `ctx.errors` for the question itself: it was left out | `missing_answer` | `waiting_id` and `question` only: no `reason`, no `errors` |
| `invalid_answer_to_question`, with `extra_forbidden` in `ctx.errors` for the name itself, or `invalid_key` for a name that isn't text: it is no question | `unknown_question` | `waiting_id` and `question` only: no `reason`, no `errors` |
| `invalid_answer_to_question`, of a question given a wrong answer | `invalid_answer_to_question` | the same |
| `invalid_edge_value`, with `no_such_field` in `ctx.errors` | `invalid_edge_value_no_such_field` | `input` and `field` only: no `reason`, no `errors` |
| `invalid_edge_value`, with `skipped_inside` in `ctx.errors` | `invalid_edge_value_field_skipped` | `input` and `field` only: no `reason`, no `errors` |
| `invalid_edge_value`, of a value the input's type refuses | `invalid_edge_value` | it never has `field` |
| `run_unwritable`, of an output, or of a graph input that a node changed in place or whose type fails to write it | `run_unwritable`, reworded | no `reason`, which was the same text for every one |
| `run_unwritable`, with `ctx.where` `the run`: an `Ask` has a text JSON can't write. A `NodeError` with one is saved now | `run_unwritable_message`, at `("saved_run",)` | empty |
| `invalid_limit` | `invalid_limit`, reworded | `expected` in place of `must_be`, written as code: `int >= 1` for `max_items`, `0 < float < inf` for `timeout`, `0 <= float < inf` for `checkpoint_every`, and `asyncio.Event \| threading.Event` for `cancel` and `hand_back` |
| `invalid_record`, `invalid_record_from_make_graph` and `invalid_record_from_upgrade`, of the record as a whole | the same | `where` is `record`, where it was `the record` |
| `saved_run_unreadable`, of the saved run as a whole | the same | `where` is `saved_run`, where it was `the run` |
| `choices_invalid`, with `not_a_choice` first in `ctx.errors`, where a check on the hint changes that choice | `choices_invalid_changed_by_a_check` | no `instead` |
| `choices_invalid`, of any other choices, also with `not_a_choice` first where no check changes that choice | `choices_invalid`, reworded | no `instead` |
| `named_value_invalid`, of a member of an enum that couldn't be a type itself | `named_value_invalid_enum`, or `named_value_invalid_alike` when two of its members have one JSON | the enum's: `enum` and `member`, or `values` |
| `named_value_invalid`, of any other value | `named_value_invalid`, reworded | `type`, the name of the type to take, in place of `instead` |
| `ask_not_declared_in_source`, from `@node` | `ask_not_declared`, reworded, the code a run stops on: a `NodeDeclarationError` still, and in `PROBLEMS`, not in `DECLARATION_PROBLEMS` | the same: empty |
| `ask_not_declared`, as a run's cause | `ask_not_declared`, reworded | the same: empty |
| `invalid_decline_reason`, from `run.with_decline`, at the call that waits | `invalid_argument`, at `("reason",)` | `argument` is `reason`, `function` is `run.with_decline`, `decline` from a worker or `worker.writes`, and `reason` is the first error's message. `waiting_id` and `errors` are the same |
| `invalid_argument`, of a waiting id that isn't text, from `decline` of a worker or of `worker.writes`, at `("waiting",)`, or `("declines",)` while the run is running | `invalid_argument`, reworded, at `("waiting_id",)` | `argument` is `waiting_id`, and `function` is `decline`, where it was `run.with_decline` or `Run.declines_as_json` |
| `invalid_argument`, of any other argument | `invalid_argument`, reworded, since text JSON can't write is of the right type | the same: no `waiting_id` |
| `run_not_resumable`, of a resume with no `max_items` (`conductor-providers`) | none: the run as it is, a 202 | none |
| `run_not_resumable`, of a resume with a `max_items` | `new_item_limit_not_taken`, a 409 too | the same |
| `new_item_limit_while_running` | `new_item_limit_not_taken`, a 409 too | `status`, which is `running` |
| `raised_outside_a_node` | `raised_outside_a_node`, reworded | the same |
| `timeout` | `timeout`, reworded: the call may have been retried, or may never have begun | the same |
| `type_not_supported`, from `@node` or `@host_type` | `type_not_supported`, reworded | new `reason`, which says why |
| `input_given_two_ways` | `input_given_two_ways`, reworded: the message reads the same, but its sentence has `{node_id}.{input}` | new `node_id`, and `input` is the input's name alone, `text`, where it was `upper.text` |
| `table_cell_not_kept`, from `@node` | the same | new `errors`, which says why by a code |
| `param_limit_value_invalid`, from `@node` | the same | new `errors`, with `limit_value_invalid` |
| any code with `table_cell_not_kept` in `ctx.errors` | the same | that error's `type` says why a table doesn't keep the column, such as `cell_changed`, `cell_keys_differ` or `cell_nested_too_deep`, and its `ctx` has no `reason`. `python -m conductor.about types` lists the codes |
| `execution_failed`, from `series-stack` given tables of different columns, or of the same ones in another order (`conductor-nodes`) | `columns_differ` | `table`, `missing_count`, `missing`, `extra_count` and `extra`, in place of `error` |

- **Ten codes are new:** `choices_invalid_changed_by_a_check`, `invalid_edge_value_field_skipped`, `invalid_edge_value_no_such_field`, `missing_answer`, `run_unwritable_message`, `subgraph_has_problems`, `unknown_output_field` and `unknown_question` in `conductor`, `columns_differ` in `conductor-nodes`, and `new_item_limit_not_taken` in `conductor-providers`. A person using your app never meets the first: only the developer of a node does.
- **Four are gone:** `ask_not_declared_in_source`, `invalid_decline_reason`, `new_item_limit_while_running` and `run_not_resumable`.
- **`several_edges_into_one_input` is unchanged**, but [more graphs](#graphs) have it.
- **An editor that offered the right names from `ctx`** takes them from `registry.describe()` and `graph.describe()`.

**A problem that 3.0 saved keeps its 3.0 code, message and `ctx`.** That goes for a saved run, a row of the runs table and a stored event. `words` shows such a problem's `msg` where your sentence no longer says the same.

## What behaves differently

[The table above](#what-changes-with-no-error) has what to look for first.

### Graphs

**Two edges into one input that can both have a value are refused, also through a subgraph.** Say `way` has the branches `small` and `big`, and the subgraph node `pair` has `way.small` wired to one of its inputs. An output `pair.left` that doesn't need that input has a value whichever way `way` goes. Wired into one input with `way.big`, 3.0 compiled the two, took the first when both had a value, and said nothing. In 4.0 the graph has the problem `several_edges_into_one_input` and doesn't run. To fix it, add a node with an input for each edge, or keep only the edge you mean.

If a subgraph in your registry has such an input, every graph that uses it is refused. `check_registry(registry)` from `conductor.testing` finds it, as `subgraph_broken`.

**The problems inside a subgraph are listed once, in the subgraph's own graph.** 3.0 listed them in every graph that used the subgraph, with the id of each subgraph node in front of the `loc`. Now each node that uses it has one problem, `subgraph_has_problems`, and a `subgraph_contains_itself` or `subgraphs_nested_too_deep` further in is one of the problems inside, like any other. A run that fails inside a subgraph has its whole `loc`, as before.

- **An editor that marked the inner node** by a `loc` of two parts or more marks the subgraph node in the outer graph, and the inner node where a person opens the subgraph: compile the subgraph's own record there. No route of `run_router` serves that record, so an editor that works over HTTP gets it from a route of your own.
- **A host that listed every problem of a graph** in one place, such as a report, takes those of the subgraphs from this. Each subgraph is there once, however many nodes use it, with the `loc` in its own graph:

```python
from typing import Any

from conductor import Graph, NodeRegistry, SubgraphDefinition, make_graph, subgraph


def inside_subgraphs(graph: Graph[Any], registry: NodeRegistry[Any]) -> dict[tuple[str, int], list[Problem]]:
    """The problems of each subgraph that keeps `graph` from compiling, at any depth, by its id and version."""
    found: dict[tuple[str, int], list[Problem]] = {}
    to_follow = list(graph.problems)
    while to_follow:
        match to_follow.pop():
            case Problem(
                type="subgraph_has_problems" | "subgraph_contains_itself",
                ctx={"node": str(node_id), "version": int(version)},
            ) if (node_id, version) not in found:
                definition = registry[node_id].versions[version]
                assert isinstance(definition, SubgraphDefinition)
                problems = Graph.compile(definition.graph, registry).problems
                found[node_id, version] = problems
                to_follow += problems
    return found


subgraphs: NodeRegistry[None] = NodeRegistry()  # yours
inner = subgraph(
    "inner",
    '{"nodes": {"x": {"node": "nowhere"}}}',
    title="Inner", description="Names a node that isn't there.",
)
outer = subgraph(
    "outer",
    '{"nodes": {"a": {"node": "inner"}, "b": {"node": "inner"}}}',
    title="Outer", description="Uses the broken one twice.",
)
subgraphs.add(inner, outer)

broken = Graph.compile(make_graph(outer), subgraphs)
print([(problem.type, problem.loc) for problem in broken.problems])  # [('subgraph_has_problems', ('outer',))]
for (subgraph_id, version), problems in inside_subgraphs(broken, subgraphs).items():
    print(subgraph_id, version, [(problem.type, problem.loc) for problem in problems])
# outer 1 [('subgraph_has_problems', ('a',)), ('subgraph_has_problems', ('b',))]
# inner 1 [('unknown_node', ('x',))]
```

### Dates

**A number written as text is not a date.** For a `date` or a `datetime`, 3.0 read such a text as seconds or milliseconds since 1970:

| Given as text | 3.0 | 4.0 |
|---|---|---|
| `"0"` for a `date` | 1970-01-01 | refused |
| `"20260102"` for a `datetime` | 1970-08-23 11:48:22 UTC | refused |
| `"0"` for a `date \| int`, on an edge from an output of type `Any` | 1970-01-01 | the number 0 |
| `"2026-01-02"` | 2026-01-02 | 2026-01-02 |

The refusal has `number_is_not_a_date` in `ctx.errors`. It holds for a caller's input, a constant, a default, an answer, a table's rows and an edge from an `Any` output. A node whose own default or choice is such a text is refused where it is declared. A caller that has seconds sends the date's ISO text, or the node takes an `int` and converts it. The fields of a model or a dataclass of your own keep their own rule. So does a `pydantic.TypeAdapter` you call yourself, one of a `Table[R]` too: it still reads digits in a date column as a count of seconds.

### Tables

**A cell may have at most 20 lists and objects inside one another.** Each level of a tree such as `{"kids": [...]}` counts 2, so 10 levels are kept. A deeper cell is refused with `cell_nested_too_deep` in `ctx.errors`, wherever the table comes from, and a row type with a deeper column is refused where its node is declared. Pass such rows as a `Series`, or give the column its JSON as text.

**A column with no name is `""`.** The first column of a CSV is often one. In 3.0 its name depended on how the table came: a frame, such as from `pl.read_csv`, kept `""` in a live run, and had `column_0` once the run was saved and read. A table given as rows or JSON had `column_0` at once. So a node may read either name, and now reads only `""`.

- **A `pydantic.TypeAdapter(Table)` of your own** gives `""` for rows and JSON too. A rule of yours on column names may then refuse a file it took before.
- **A question about a table given as rows** has another waiting id in a new run, since the table has changed.

### Outputs

**Graph outputs come in the order the nodes run in**, and then as each node declares them. They were sorted by name. That goes for `graph.outputs`, `run.outputs`, `run.outputs_to_json()`, `graph.describe()` and the outputs of a subgraph node. Code that takes the first output, or compares the JSON as text, sees a change. For the old order, use `dict(sorted(run.outputs.items()))`.

**`graph.describe().nodes` comes in the order the nodes run in too**, as `run.progress.nodes` does. It was sorted by id. For the old order, use `dict(sorted(graph.describe().nodes.items()))`.

**A graph output that a run may give as `None` says so** in its description, in `graph.outputs`, in `graph.describe().outputs` and for the outputs of a subgraph. Runs give what they gave before: 3.0 described such an output by its type alone. Take `find(name: str) -> int | None` and `double(n: int) -> int`:

| Graph output | 3.0 | 4.0 |
|---|---|---|
| `double.result` in the chain `find -> double`, which isn't called when `find` returns `None` | `{"type": "integer"}`, `"required": true` | `{"anyOf": [{"type": "integer"}, {"type": "null"}]}`, `"required": false, "default": null` |
| The result of a node that joins two of a node's three branches | `"required": true` | `"required": false`, and no `default`: it may be skipped |
| `find.result`, with `find` called per item of a list | `null` in the `json_schema`, `"required": false, "default": null` | `null` in the `json_schema`, `"required": true`: an item may be `None`, the list itself never |

The changelog has [the other cases](https://github.com/syv-ai/conductor/blob/main/CHANGELOG.md).

- **If you store descriptions**, describe every graph again on 4.0, and tell whether a graph changed by its `fingerprint`, never by its description.
- **If you build a client or a form from them**, build it again, and handle `null` in a field that becomes nullable or optional: runs could already leave it empty.

### Runs

<a id="timed-out"></a>**A call past its `attempt_timeout` is made again when its node has `retries`.** 3.0 failed the run at the first one, whatever `retries` said. Conductor can't stop the attempt it gave up, so that one may still finish, beside the next. Look at every node with both settings:

- **One that pays, sends or writes something** needs a guard, such as an idempotency key.
- **`retries=0` isn't what 3.0 did.** It ends the retries of an `ExternalError` too, and no `Policy` keeps those and drops the others. To have that, let the node time out by itself first: give its client a timeout shorter than `attempt_timeout`, catch what the client raises, and raise a `NodeError`. That one is never retried. The run then ends with the code of your `NodeError`, not `timeout`.
- **With `concurrency` set, an attempt that was given up counts until it returns.** When such attempts hold every place, the run ends `failed` with `timeout`, and `resume()` goes on with the calls that waited.

<a id="checkpoints"></a>**A checkpoint comes as soon as `checkpoint_every` has passed and there is an outcome to save.** In 3.0 calls held it back. So a crash loses less, but `checkpoint_every=0` costs far more, since each checkpoint is the whole run. With `0`, 5,000 quick calls gave a few checkpoints in 3.0. In 4.0 they give hundreds, up to about 2,000, which was 60 to 210 MB of JSON. With `0.2` they give one or none, if you save a copy quickly. In 4.0 and 4.1 the seconds count from when a copy is made, so a host that takes longer than that to save one is handed the next almost at once. If the save is work in Python, such as writing the JSON of a large run, the run hardly goes on meanwhile. A save that waits for a database or a disk doesn't hold it back. In those versions, pass more seconds than that work takes for your largest run. From 4.2 on they count from when you ask for the event after the copy.

Keep `0` only for a few calls that cost money each. Pass `0.2` where a person watches the run, and more where nobody does: a `Worker` has 5 by default. A node's `node_complete` comes during a long call too. An `attempt_timeout` or a `concurrency` that a node has only for that can go.

<a id="results"></a>**`run.results` and `run.results_to_json()` have the nodes inside subgraphs too**, by their path: `run.results["round/notes"]` is what `notes` inside the subgraph node `round` gave. Everything 3.0 had is there under the same id. A class of yours whose keys are node names meets this first: `Name` refuses `round/notes`, so the whole result is refused. Code that looks each key up in the record meets it too. A node's id has no `/`, so this keeps the graph's own nodes, in both:

```python
import json

from conductor import Run


def own_results(run: Run) -> dict[str, dict[str, object]]:
    return {node_id: dict(outputs) for node_id, outputs in run.results.items() if "/" not in node_id}


def own_results_to_json(run: Run) -> str:
    results = json.loads(run.results_to_json())
    return json.dumps({node_id: outputs for node_id, outputs in results.items() if "/" not in node_id})
```

- **A stored `results_to_json()` gets larger**, by what the inner nodes gave: 4.4 MB, where it was 0.15, for 10,000 items through a subgraph of four nodes. `run.outputs_to_json()` is the small one, with the graph's outputs alone.
- **It refuses a value inside a subgraph that has no JSON form**, as `run_unwritable`. Such a run can't be saved either.

<a id="inputs"></a>**`run.inputs` leaves out each input whose value is the graph's default**, also in a run that 3.0 saved. It had the default filled in, as if the caller had given it. If you show every value a run was called with, or keep them as a record, this has them all, each default as JSON: `{**{name: port.default for name, port in run.graph.inputs.items() if not port.required}, **run.inputs}`. If you store inputs to call the graph with again, store `run.inputs` as it is, or they keep the old default. `run.inputs["mark"]` is a `KeyError` where the default was used. A run moved to an edited graph, with `edited.with_inputs(old.inputs, max_items=old.max_items, previous=old)`, now gets the edited graph's defaults:

- **A caller who gave the default's own value counts as one who left it out**, since a saved run doesn't say which it was. If such a run must keep the old value, give it in the call: `edited.with_inputs({**old.inputs, "mark": "!"}, previous=old)`.
- **An input that the edit made required is refused as `missing_input`.** Give it in the call. The value it had is `old.graph.inputs["mark"].default`.

<a id="event-times"></a>**Every event has `at`, when it happened, and `node_complete` has `seconds`, how long the node's calls took.** Code of yours that times nodes from outside can go.

- **A test that compares whole events** now fails. Compare the fields you mean, `(event.type, event.loc)`, or take the times out first: `event.model_copy(update={"at": None}) == NodeStart(loc=("shout",))`, and `{"at": None, "seconds": None}` for a `node_complete`. For an event's JSON, use `event.model_dump(mode="json", exclude={"at", "seconds"})`.
- **An event you stored with 3.0** has `None` for both. Show no time for it, not 0.

**Smaller changes:**

- **Calls of different nodes, and their events, may come in another order.** A node whose calls wait for each other no longer holds back the others.
- **An `ExternalError` has an attribute `retry_after`**, the seconds the next attempt waits in place of the policy's delay. If a class of yours that derives from it has a `retry_after` of its own, conductor reads it now. Make it a number of seconds. Anything else, such as the header's text `"30"` or a `timedelta`, is logged as a warning, and the policy's delay holds as in 3.0.
- **`series-stack` says why it failed.** Tables with different columns were `execution_failed`, and are `columns_differ`. A column with no value in any table gets the type of the first table that gives it one, where polars picked one wide enough for all.

## What to change in stored data

Five kinds of stored data can't be used in 4.0:

- a graph with [two edges into one input](#graphs) that can both have a value, and a run of it;
- a graph with a number as text where [a date](#dates) goes, and a run of it;
- a run with a very deep table cell;
- a run with a table whose row type declares a column named `""`, or a field named `""` inside a cell;
- a question conductor 2.0 wrote.

This check finds them when it runs on 4.0. On 3.0 it finds only the runs with a name `""`, which 3.0 can't read either, so run it there to see which lines are new. It changes nothing and calls no node, and it stands by itself:

<!-- the Python from here runs by itself -->

```python
from collections.abc import Iterator
from typing import Any

from conductor import Graph, InvalidCallError, NodeRegistry, Run


def check(what: str, record: str, registry: NodeRegistry[Any], saved_run: str | None = None) -> Iterator[str]:
    """One line for each problem in a graph record, and in a run of it saved with `run.to_json()`, if you give one."""
    try:
        compiled = Graph.compile(record, registry)
        problems = compiled.problems
        if saved_run is not None:
            Run.from_json(saved_run, compiled)
    except InvalidCallError as refused:
        problems = refused.problems
    for problem in problems:
        yield f"{what}: {problem.type} at {'.'.join(map(str, problem.loc))}: {problem.msg}"
```

Give it every record you have stored, the record of each subgraph among them, and every run you saved yourself, each with its record. For a graph with a broken subgraph, 4.0 gives one `subgraph_has_problems`, and what is wrong comes with the subgraph's own record:

```python
import datetime

registry = NodeRegistry()  # yours: your nodes


@registry.node("weekday", title="Weekday", description="Tells which day of the week a date is.")
def weekday(day: datetime.date) -> str:
    return day.strftime("%A")


saved_records = {"a day": '{"nodes": {"weekday": {"node": "weekday", "inputs": {"day": {"constant": "0"}}}}}'}  # yours

for name, saved in saved_records.items():
    for line in check(name, saved, registry):
        print(line)
# a day: invalid_value at weekday.day: The graph record gives 'day' a value that isn't valid: a number written as text is not a date. Give it a value of the input's type.
```

With `syv-conductor-providers`, give this every row of the runs table, as your store's `get` returns it:

```python
import json
from collections.abc import Callable, Iterable

from conductor_providers import RunView, StoredRun  # on 3.0: from conductor_providers.fastapi


def check_rows(rows: Iterable[StoredRun], nodes_for: Callable[[Any], NodeRegistry[Any]]) -> Iterator[str]:
    for row in rows:
        what = f"{row.status} run {row.id}"
        try:
            RunView.of_row(row)  # what a reader is shown
            nodes = nodes_for(json.loads(row.metadata))  # with a metadata_type: Member.model_validate_json(row.metadata)
            yield from check(what, row.graph, nodes, row.run)
        except Exception as error:  # the row can't be checked: say so, and go on with the next
            yield f"{what}: not read: {type(error).__name__}: {error}"


stored_runs: list[StoredRun] = []  # yours

for line in check_rows(stored_runs, nodes_for=lambda metadata: registry):
    print(line)
```

A line that 3.0 gives too was there before the upgrade, such as for an unfinished draft. A run with a column or a field named `""` is one of those, and still wants what the table says.

| The line says | What to do |
|---|---|
| `several_edges_into_one_input` | [Fix the graph](#graphs). Finish a run of it on 3.0, or cancel it: 4.0 can't load it, and the fixed graph has another fingerprint |
| `invalid_value`, and that a number written as text is not a date | In a record, write the date you mean, as `"2026-01-02"`. 3.0 read `"0"` as 1970-01-01. Finish a run of such a record on 3.0: 4.0 can't load it |
| `saved_run_unreadable`, and that a cell has more than 20 lists and objects inside one another | Finish the run on 3.0. For new runs, see [Tables](#tables) |
| `saved_run_unreadable`, and that the column `''` is missing, or `Field required` for a cell with a field named `""` | 3.0 saved the name as another one, and can't read the run back either. Cancel it, and start a new run with the same inputs on 4.0, which keeps the name. `again` can't, since it loads the old run |
| `not read: ValidationError`, for the `node` and `version` of what waits | Conductor 2.0 wrote the row, and the run has waited since. Its question can't be shown in 4.0, though the run takes an answer. Answer it or cancel it on 3.0, which writes the row anew |
| Any of these on a `complete`, `cancelled` or `declined` run | The run still shows as before, unless the line says `not read`. Only a new run made from it, with `again` or `previous`, is refused |

A `Waiting`, an `Asked` or an event that conductor 2.0 wrote, and that you stored yourself, can't be read into its class either. What 2.1 and later wrote reads as before. A saved run holds neither `node` nor `version`, so take the question from `run.waiting`.

## 3.0 and 4.0 side by side

Workers of 3.0 and 4.0 can serve runs on one table at the same time. Each takes over the other's runs, answers them, cancels them and starts new runs from them. No call whose outcome was saved is made again, but for [one case below](#a-union-in-the-other-order). So you can deploy one replica at a time.

**You can also go back.** 3.0 reads what 4.0 has written, both rows and runs you saved yourself, with the three exceptions below. After going back, [the same check](#what-to-change-in-stored-data), run on 3.0, lists the runs that 3.0 can't load.

Seven things to know while both run, or after you have gone back:

- **Set `Policy(on_failure="skip")` once the last 3.0 process is gone.** The policy is new, and 3.0 can't read a saved run in which it skipped a failed call. A 3.0 worker that takes such a run up ends it `failed`, and leaves what is saved as it was, so a `resume` on 4.0 goes on with it. After going back to 3.0 it can't be loaded.
- **Mend what the check lists first.** A 4.0 worker can take any run that is running. One it can't load ends `failed`, and a `resume` on 3.0 then goes on with it. A person's answer that was queued for such a run is refused too, and shows in the run's `refused`, so the person answers again on 3.0. A run that waits is left as it is: 4.0 refuses the answer. The same goes the other way, for a run 4.0 wrote and 3.0 can't load.
- **Code on 3.0 can't read an event of 4.0 with `TypeAdapter(Event)`**, since it refuses the new keys, `at` and `seconds`. The worker and the events route pass events on as they are, and need nothing. If code of yours reads stored events into their classes, take both keys out of the JSON first, until it runs on 4.0.
- **3.0 shows a problem of 4.0 as 4.0 wrote it**, with codes 3.0 doesn't have. Text of your own needs the rule [above](#your-own-words-for-problems) there too.
- **3.0 refuses a few graphs that 4.0 takes**, and can't load their runs. They have two `Series` inputs on one node, one from a branch and one from a subgraph's output that doesn't need the other branch (`series_from_different_branches`).
- <a id="a-union-in-the-other-order"></a>**A 3.0 process may have two types of a union in the other order**, `str | int` for `int | str`. An answer or a decline under a waiting id that the other version wrote may then be refused as `answer_stale`. The run goes on waiting, so give the id without its `~` part, `approve` for `approve~19496615`. A new run made from the other version's makes the calls of such nodes again. The changelog says which graphs this can happen to.
- **3.0 names a column with no name by its place**, `column_0` for the first. So a run that 4.0 saved can't be read there if its table has a column of that name too, or if a row type declares the column `""`.

This holds for 3.0. A 2.x process must not share a table with either.

## What you can take away

- Your copy of the guide's SQLite store. `SqliteRunStore`, from `conductor_providers`, reads the tables that one made, `runs` and `events`. Keep your own if you added columns, or write runs in your own transactions.
- Code that catches a node's failure and returns it as data, or as a branch of its own, only so that one item doesn't end the run: use [`Policy(on_failure="skip")`](writing-nodes.md#when-one-item-may-fail) once 3.0 is gone.
- A gate of your own that waits as long as a service's `Retry-After` says: raise `ExternalError(..., retry_after=30.0)`.
- A `try` around `worker.resume` for a run that another worker had finished already.
- Code that starts a run again when `POST /runs` was a 409 or a 500 though the run was stored: the route gives the run.
- Code that turns away dates such as `"0"` before a run.
- Your copy of conductor's agent skills, `add-node` and `create-graph`. `uvx library-skills` links the two that ship with the package, `conductor-add-node` and `conductor-create-graph`.
