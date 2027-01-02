# Many workers

You can run as many [workers](glossary.md#worker) on one [store](glossary.md#store) as you like, and each of them serves every [run](glossary.md#run).

There is nothing to set up. If you have the [app from the last page](serving-runs.md#the-smallest-app), this starts four processes, each with a worker, on the same SQLite file:

```bash
uv run uvicorn app:app --workers 4
```

A run that one process started can be read, followed and answered through any of the others. And if a process dies, another one goes on with its runs.

## How they share the runs

Three words are good to know:

- A worker holds a **lease** on each run it's working on, and keeps renewing it. It lasts 30 seconds by default (`lease=30`).
- Each worker **sweeps** three times per lease, so every 10 seconds by default. It looks for runs that no one holds any more, and takes them.
- While it works on a run, the worker saves a **checkpoint** every few seconds (`checkpoint_every=5`). That's the run, with every call that is done.

## When a worker dies { #a-kill }

Say a process is killed in the middle of a run.

Its lease isn't renewed any more, so it runs out. Another worker then takes the run, and goes on from the last checkpoint. It also logs a line with the run's id, at `INFO` on the `conductor_providers` logger.

What was done before the checkpoint isn't done again. Two kinds of [calls](glossary.md#call) are made again:

- Those that were going on when the process died.
- Those that finished after the last checkpoint.

So choose `checkpoint_every` as the seconds of finished calls you can afford to make again. The time your store takes to save comes on top (`python -m conductor.about retries-and-timeouts` has the details). The seconds count from when the last save was done, so a slow store gets fewer saves.

### If your calls cost money

Pass `checkpoint_every=0`. Then the run is saved after every call, so less is made again after a crash: the calls going on, and those since the last save that got through.

Each save writes the whole run, so [keep large values out of it](nodes-types.md#large-values). Only one save is written at a time. What finishes meanwhile is in the next one.

`0` is good for a few calls that cost money. For a long [series](glossary.md#series) of cheap calls, a save every few seconds costs less.

!!! warning
    A call that must happen only once, such as a payment, [needs more than that](nodes-errors.md#a-call-that-must-happen-once).

## When you deploy

When a worker shuts down, it:

1. Stops starting new calls.
2. Waits for the calls that are going on.
3. Saves the run, and hands it back.

Another worker picks the run up within seconds, and no call that finished is made twice.

Give the process time for that. If it's killed before its longest call is done, that call is made again.

## Share the load

By default a worker takes every run that is due. So the first one to sweep takes them all.

Give each worker `max_runs`, the most runs it works on at once:

```text
worker = Worker(..., max_runs=8)
```

Now a full worker leaves the other runs for the others. And it sweeps again as soon as one of its own runs stops. The run that has been due the longest goes first, so no run waits for ever.

It's no error to start a run on a full worker. You get it back as `running`, and it starts when a worker has room.

### Long runs and short ones

Runs have no priority, and a run keeps its place until it stops.

So with `max_runs=3`, three runs that take an hour hold up every short one for that hour. You can:

- Leave out `max_runs`. Then all the runs go side by side, and share the memory and the processor of the process.
- Run more workers, so there are more places than long runs.
- Decide yourself when each run starts. Make the worker with `hold_runs=True`, and [admit the runs](runs-in-your-database.md#starting-runs-when-you-choose): a short one at once, and the long ones a few at a time.

## Set a time limit

A worker has no time limit of its own. If you want one, give it `timeout=`, in seconds.

The time counts from when a worker takes the run until the run stops or is handed back. When it's up, no new call starts, the calls going on are waited for, and the run ends `timed_out`. You can go on with it with `POST /runs/{id}/resume`.

!!! tip
    The worker waits for the calls going on, so a node that hangs still holds up the run. Give such a node an `attempt_timeout` in its [policy](glossary.md#policy).

## Change a graph while its runs wait

A run may wait for a week. What if you edit its [graph](glossary.md#graph) meanwhile?

Nothing happens to the run. The store keeps the graph each run was started with, so the run goes on with that one. New runs take the edited graph, and `worker.again` keeps the graph of the run it's made from.

### When you change the nodes

The nodes aren't kept with the run. A run that waits gets the nodes your `nodes_for` gives on the day it goes on.

So these changes stop a run that was made before them from loading:

- You removed a node.
- You changed a type, so a saved value or an [edge](glossary.md#edge) no longer fits it.
- You edited a [subgraph](glossary.md#subgraph) and kept its version.

There are two ways around it:

- Deploy the change once the runs that use the node are done.
- Make it a new version of the node, declared with `replaces=` the old one. A graph that names the old version still runs the old version.

### Move a waiting run to the edited graph

Maybe you fixed a mistake in the graph, and want the runs that wait to have the fix. Then make a new run from the old one, and cancel the old one:

```python
from collections.abc import Callable

from conductor import GraphRecord, NodeRegistry
from conductor_providers import SqliteRunStore, Worker

worker = Worker(SqliteRunStore("runs.db"), nodes_for=lambda metadata: NodeRegistry())  # yours: the worker of your app


async def move_run(
    old_id: str,
    edited: GraphRecord,
    metadata: dict[str, str],
    allows: Callable[[dict[str, str]], bool],
) -> str:
    old = await worker.load(old_id, allows=allows)
    moved = await worker.create(edited, old.inputs, metadata, previous=old_id, allows=allows)
    await worker.cancel(old_id, allows=allows, reason="Moved to the edited graph")
    return moved.id  # yours: point the old run's links here
```

The new run has an id of its own, so point your links at it. It starts with the worker's own `max_items`.

A call isn't made again if it gets the same arguments, and its node is the same one as before: the same id in the graph, and the same version and code. A question that is answered there keeps its answer. So don't rename a node in the edit: under a new id it's called again, and asks again.

For a question that still waits:

- If the edit left its call as it was, it goes on waiting. In a series, its item may have another place in the list now. Then an answer to its old id is refused as `not_waiting`, with the new id in `ctx.moved_to`.
- If the edit changed the call's arguments, or you changed its node's code, the question is asked again under a new id.

!!! note "When a default has changed"
    `old.inputs` leaves out each input whose value is the graph's default. So the new run gets the default of the edited graph.

    If the edit took the default away, `create` refuses with `missing_input`, and the old run goes on waiting. Give the value yourself: `{**old.inputs, "mark": old.graph.inputs["mark"].default}` has the one it had.

## When two people answer at once

Two people may answer the same question at the same moment, each through their own worker. The question is answered once, and the other answer is refused as `not_waiting`.

Where the second person sees that depends on the run:

- If a worker is running the run, the answer is queued, and ends up in the run's `refused` when it stops.
- If not, it's a 422 at once.

## When the database is down

A run never fails because your store does.

The worker stops working on the run, and lets its lease run out. When the store is back, a worker goes on from the last checkpoint.

## What a follower sees

A page that [follows a run](serving-runs.md#following-a-run) gets the events from whichever worker has it. Each time a worker starts on the run, there is a new `run_start`.

So when another worker takes over, you may see some things again:

- A second `node_start` for a node that was being called.
- The values that call already had emitted.

If you show the calls that are going on, begin afresh at each `run_start`.

!!! note
    A `run_end` can also come with no `run_start` before it: when you decline a question in a run that isn't running, or cancel a run that no worker holds.

### When things happened

Each event has `at`, the time it happened, such as `"2026-12-26T09:30:00.250000Z"`. It's read from the clock of the process that made the event, and two computers' clocks may differ. So order events by their number, not by their time.

A `node_complete` also has `seconds`, how long the node's calls took together, without the waits between retries. It counts only the calls made since the last `run_start`. What happened before another worker took over, or before a person answered, isn't in it.

An event stored by conductor 3.0 has neither. Read into `Event`, both are `None`.

## When you upgrade conductor

| You come from | Can old and new workers share the table? |
|---|---|
| 4.x | No. [Stop every 4.x worker](upgrading-to-5.0.md#stop-the-4x-workers-first) before the first 5.0 one starts |
| 3.0, going to 4.0 | Yes, so you can deploy one replica at a time. The guide says [what to mind](upgrading-to-4.0.md#30-and-40-side-by-side) |
| 2.x | No. Stop them all first. [The guide](upgrading-to-3.0.md) has the steps |

## Recap

- Start as many workers as you like on one store. Each serves every run.
- If one dies, another goes on from the last checkpoint. `checkpoint_every` decides how much is done again.
- A deploy loses nothing, if the process gets the time to finish its calls.
- `max_runs` shares the load, and `timeout` limits the time.
- A run keeps the graph it was started with, but not the nodes.

`python -m conductor.about serving-runs` has the finer points, such as what happens to a cancel while another worker takes a run over.
