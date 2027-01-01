# Many workers

Run as many workers on one store as you like. Each of them serves every run.

A worker holds a lease on each run it works on. A sweep looks for runs whose lease ran out, three times a `lease`, so every 10 seconds by default. A resume call is one stretch of work on a run, until the run stops or the worker hands it back.

## A time limit

A worker sets no time limit of its own. Give it `timeout=`, in seconds, to end a run `timed_out` when one resume call of it takes longer. No new node call starts after that, and the calls going on are waited for. `POST /resume` goes on with such a run. A node that may hang needs an `attempt_timeout` in its `Policy`.

## Sharing the load

By default a worker takes every run that is due, so the first to sweep takes them all. Give each worker `max_runs`, the most runs it resumes at once, such as `Worker(..., max_runs=8)`, and the replicas share the load.

While a worker resumes `max_runs` runs, neither its sweep nor any of its methods takes another. A run it leaves stays due: another worker's sweep takes it, or this worker's own, which sweeps at once each time one of its runs stops. A sweep takes the run whose lease ran out longest ago first, so no run waits for ever. So `create` or `resume` on a full worker is no error. It returns the run running and held by no worker, and a run that had ended early is written that way. `resume_here`, the testing helper, isn't capped.

A run keeps its place until it stops, and runs have no priority. So with `max_runs=3`, three runs of an hour hold up every short one for that hour. Without `max_runs`, all of them run beside each other, and share the process's memory and processor. To let the short ones by, make the worker with `hold_runs=True` and [admit the runs yourself](runs-in-your-database.md#starting-runs-when-you-choose): a short one at once, and the long ones a few at a time. More workers help too, as long as there are more places than long runs.

## A kill

A running run is saved every few seconds (`checkpoint_every`) as its calls finish, also while the next one runs. The seconds count from when the last save landed, so a slow store gets fewer saves. Choose `checkpoint_every` as the seconds of finished calls you can afford to make again after a crash. The time your store takes comes on top, as `python -m conductor.about retries-and-timeouts` says. Its worker keeps renewing its lease. When a worker dies, its lease runs out (`lease`, 30 seconds), and another worker goes on from the last checkpoint, and logs one line with the run's id at `INFO` on the `conductor_providers` logger. Only the calls made since that checkpoint are made again, and the calls that were going on.

If your calls cost money, pass `checkpoint_every=0`. Then a save follows every outcome recorded. Each save writes the whole run, so [keep large values out of it](writing-nodes.md#large-values). While one is being written no other is made; once it lands, the next comes with the run as it is then. So a crash makes again the calls going on and those since the last save that landed. `0` suits a few calls that cost money; on a long series of cheap calls, a save every few seconds costs less. [A call that must happen once](writing-nodes.md#a-call-that-must-happen-once), such as a payment, needs more than that.

## What a follower sees

A run's stored events are a sequence of streams, each opened by `run_start`, one per resume call. So after a takeover a node whose call was going on gets a second `node_start`, and the values that call emitted may come again. A reader that shows the calls going on starts afresh at each `run_start`. A write of yours can add a `run_end` with no `run_start` before it: a decline of a run that isn't running, or a cancel of a run no worker holds, with nothing queued.

## When things happened

Each stored event has `at`, the time it happened, such as `"2026-12-26T09:30:00.250000Z"`, by the clock of the process that made it. A `node_complete` has `seconds`, how long the node's calls took, added up without the waits between retries. It counts only the calls of its own resume call, so after a takeover, or after a person answered, the time spent before is missing. An event that 3.0 stored has neither key, and `TypeAdapter(Event)` reads both as `None`. Order events by their number, since the clocks of two workers may differ.

## A deploy

When a worker shuts down, it stops starting nodes, waits for the calls already going on, saves the run and hands it back. Another worker picks it up within seconds, and no call is made twice.

## The upgrade from 4.x

Stop every 4.x worker before the first 5.0 one starts: [Upgrading from 4.x to 5.0](upgrading-to-5.0.md#stop-the-4x-workers-first) says why.

## The upgrade from 3.0

Workers of 3.0 and 4.0 can share a table, so deploy one replica at a time: [Upgrading from 3.0 to 4.0](upgrading-to-4.0.md#30-and-40-side-by-side) says what to mind.

## The upgrade from 2.x

No 2.x process may share a table with a later one, so stop them all first: [Upgrading from 2.x to 3.0](upgrading-to-3.0.md) has the steps.

## A graph change

A saved run reads back only into the graph record it was made on, so the store keeps that record in each run's row, under `graph`, and every worker reads the run back into it. Edit a graph while its runs wait, as in replacing an entry of `saved_graphs` in [your own routes](serving-runs.md#your-own-routes), and the runs already stored go on with the record they started with, while each run `create` starts takes the edited one. `worker.again` keeps the record of the run it is made from. The nodes are not kept: `nodes_for` gives a waiting run the nodes of the day, so a node removed, a type changed so that a saved value or an edge no longer fits it, or a subgraph edited under the same version, stops a run made before the change from loading. Deploy such a change once the runs that use it are done, or as a new version of the node declared with `replaces=` the old one, since a record that names the old version runs that version.

To move a waiting run onto the edited record instead, create a run of the edited record with `previous=` the old run's id, then cancel the old run. `worker.load` gives the old run, whose `inputs` are the ones the caller gave. They leave out each input whose value is the graph's default, so there the new run gets the edited graph's default. If the edit made such an input required, `create` refuses the move as `missing_input` and the old run goes on waiting: give the input yourself, as `{**old.inputs, "mark": old.graph.inputs["mark"].default}` for the value it had.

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

The new run makes no call that the edit left under the same node id with the same arguments, and those calls keep their answers. A question still waiting goes on waiting, at its item's new place if the edit moved it; an answer sent to its old id is then refused as `not_waiting`, with the new id in `ctx.moved_to`. A call whose arguments the edit changed, or whose node's code changed, asks again under a new id. It is a new run all the same: it has its own id, and it starts at the worker's `max_items`.

## A store outage

If your store raises, the worker never fails the run for it. It stops the run and lets the lease run out. Once the store is back, a worker goes on from the last checkpoint.

## Two answers at once

Of two workers that answer one run at the same moment, one goes on with the run. The other reads the run again. If a worker is running the run, the second answer is queued, and the run turns it down as `not_waiting` in its `refused` when it stops. If no worker holds the run yet, or it has already finished, the second answer is a 422 with the same `type`, at once. Either way, the question was answered once.

The worker's docstrings have the finer points, such as a cancel during a take-over, a run that can't be saved, or an answer that lands while a run's end is being written.
