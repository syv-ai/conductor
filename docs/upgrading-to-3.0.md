# Upgrading from 2.x to 3.0

This page is for a host that runs conductor 2.12: a registry with nodes of its own, stored graph records, and perhaps runs served by `syv-conductor-providers`. On an earlier 2.x, upgrade to 2.12 first.

Do it in this order:

1. Change your code on a branch, with 3.0 installed ([what to change in code](#what-to-change-in-code)).
2. Run the check over a copy of your records and runs, and mend what it lists ([what to change in stored data](#what-to-change-in-stored-data)).
3. Finish the runs 3.0 would end or refuse, stop every 2.x process, and start 3.0 ([before you upgrade](#before-you-upgrade)).

The [changelog](https://github.com/syv-ai/conductor/blob/main/CHANGELOG.md) has the reason for each change and every detail. The reference, `python -m conductor.about`, has the rules as they are in 3.0.

## Before you upgrade

Do these in the running 2.x system:

- **Go on with the cancelled runs you still need.** In 3.0 a cancelled run has ended for good. Answer or resume it now, and let it finish. Later, you can only start a new run from it.
- **Let runs that were cancelled and then resumed finish.** Such a run may still say `cancelled` in its saved `run`, and then 3.0 ends it. The check below lists them, on 2.12 too.
- **Finish the runs of a graph you will convert.** A run is read back into the record it started with, so converting your stored record doesn't help it.
- **Back up the runs table.** There is no way back once 3.0 has written to it: a 2.x process can't read those rows.
- **Stop every 2.x process before the first 3.0 worker starts**, and every other process that reads the runs table with conductor. So don't roll the deploy out one replica at a time. A worker that shuts down hands its runs back, and 3.0 goes on with them. The runs of a worker that was killed are taken once their lease runs out.

You don't need to empty the table. Runs that wait, run or are held carry on in 3.0, and the ids of their questions stay the same.

## What to change in code

The most likely change comes first. The last column is a pattern to search your code for, such as with `rg`.

| 2.12 | 3.0 | Search for |
|---|---|---|
| `Worker(context=lambda metadata, stop: ...)` | `Worker(context=lambda run_id, metadata, stop: ...)` | `context=` |
| `resume`, `answer` or `decline` on a cancelled run | `again`, which starts a new run that reuses its calls. To stop a run and go on with it later, use `run.stream(hand_back=event)` | `cancel` |
| Your own list of the statuses a run can be resumed from, or that ended for good | `cancelled` moves to those that ended for good, as in `RUN_ENDED_EARLY` and `RUN_ENDED_FOR_GOOD`. SQL written from the two constants follows | `cancelled`, `timed_out` |
| `POST /runs/{id}/cancel` with any body | `{"reason": "..."}` as JSON, or no body. Anything else, JSON `null` included, is a 422, and the run isn't cancelled | `/cancel` |
| `registry.with_titles({...})` or `with_titles(titles={...})` | `registry.with_titles(nodes={...})` | `with_titles` |
| `NodeRegistry(type_titles={...})` | `registry.with_titles(types={...})`, called once the nodes are added | `type_titles` |
| `logic-equals`, `logic-is-empty` and `text-contains`, also as `logic.equals`, `logic.is_empty` and `text.contains` in `make_graph` | `logic-compare`, or [a copy of your own](#records-that-use-a-removed-node) | `logic.equals`, `logic.is_empty`, `text.contains` |

**Change `context` before anything else.** With a function that takes two arguments, `Worker(...)` raises a `TypeError`, so your app doesn't start. mypy and pyright find it too. One that takes `*args`, or has a default for a third argument, isn't refused, so check that by hand: it would get the run's id as its metadata.

**`with_titles` returns a new registry**, and it refuses the title of a type that no node in the registry uses. If you keep one table of titles, give it the ones the registry has: `types={key: title for key, title in titles.items() if key in registry.types}`.

If you serve an editor or generate a client, generate it again from the new OpenAPI document: `/cancel` has a body named `Cancel`, and the list of statuses has another order. Offer no answer and no resume on a cancelled run.

### Your own words for problems

If you show people conductor's `msg`, skip this part.

Each code now has one wording, so some codes were split. Go through [the table of codes](https://github.com/syv-ai/conductor/blob/main/CHANGELOG.md) in the changelog, which has each old code beside the new. In short:

- **Eight codes are new:** `invalid_answer_to_question`, `invalid_record_from_make_graph`, `invalid_record_from_upgrade`, `run_not_complete_ended` and `subgraphs_nested_too_deep` in `conductor`, `number_unreadable` and `number_unwritable` in `conductor-nodes`, and `new_item_limit_while_running` in `conductor-providers`. A test such as the one in [When a call is refused](serving-runs.md#when-a-call-is-refused) names those you have no sentence for. Copy it again: the one in 2.12's docs left out the ready-made nodes.
- **One is gone:** `invalid_limit_seconds` is `invalid_limit`.
- **Two say something else:** `run_cancelled` and `run_not_resumable` no longer tell the reader to resume a cancelled run.
- **Code that tests a code needs the split too.** The usual ones are `invalid_answer`, which is `invalid_answer_to_question` when one of several questions got a wrong answer, and `run_not_complete`, which is `run_not_complete_ended` for a run that failed or was cancelled.

Runs and events stored by 2.x keep their old codes and messages. So use a sentence of your own only where conductor's own sentence for the code gives the same text as `msg`, and show `msg` everywhere else. `python -m conductor.about problem-and-error-codes` has the rule, under "When to show `msg` as it is". One old text is out of date: `run_cancelled` says to resume the run. So give that code your own sentence for every run.

If you declare problems on a `ProblemCatalogue` of your own, give each function one wording, and make two functions of one that picks between two.

### The columns of a stored run

This is for a host with a `RunStore` of its own, or one that reads the runs table itself.

- **`changes` has `outcome` only when what waits may have changed.** Test `"outcome" in changes` before you read it, and leave the column as it is when it isn't there. A store that writes only the columns in `changes`, as the one in [Serving runs](serving-runs.md#writing-a-store) does, needs no change. Run `check_run_store` and `check_run_writes` again: they check this too.
- **`RunOutcome` has no `progress`.** Read `RunView.of_row(row).progress`.
- **A run 2.x stored shows `progress` as `null`** until its next checkpoint, stop or answer. One that has ended keeps `null`, so an editor needs something to show there.
- **`owner` is a new id each time a worker takes a run.** A query that counts the runs of each worker by `owner` finds one run for each.

## What to change in stored data

The tables need no migration. But some stored records no longer compile, and a run of such a record can't go on: an answer to it is refused, and so is an `again`. This check finds them. It changes nothing and calls no node:

```python
import json
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from conductor import Graph, InvalidCallError, NodeRegistry, Problem, Run
from conductor_providers.fastapi import StoredRun


def lines(what: str, problems: Iterable[Problem]) -> Iterator[str]:
    for problem in problems:
        yield f"{what}: {problem.type} at {'.'.join(map(str, problem.loc))}: {problem.msg.partition('. ')[0]}"


def check_records(records: Iterable[tuple[str, str]], registry: NodeRegistry[Any]) -> Iterator[str]:
    """One line for each problem in your graph records, given as (name, JSON text)."""
    for name, record in records:
        try:
            yield from lines(f"record {name}", Graph.compile(record, registry).problems)
        except InvalidCallError as refused:  # not a graph record at all
            yield from lines(f"record {name}", refused.problems)


def check_runs(rows: Iterable[StoredRun], nodes_for: Callable[[Any], NodeRegistry[Any]]) -> Iterator[str]:
    """One line for each problem in your stored runs, and for each run 3.0 would end as cancelled."""
    for row in rows:
        what = f"{row.status} run {row.id}"
        metadata = json.loads(row.metadata)  # with a metadata_type: Member.model_validate_json(row.metadata)
        try:
            run = Run.from_json(row.run, Graph.compile(row.graph, nodes_for(metadata)))
        except InvalidCallError as refused:
            yield from lines(what, refused.problems)
            continue
        if run.status == "cancelled" and row.status != "cancelled":
            yield f"{what}: was cancelled and then resumed"
```

Give it all your records, and every row of the runs table. If you moved the `run` text of old runs to other storage, read it back in, as your store's `get` does:

```python
import conductor_nodes

registry = NodeRegistry()  # yours: your nodes
registry.add_subregistry(conductor_nodes.registry)

saved_records = {  # yours: every record you have stored
    "greeting": '{"nodes": {"same": {"node": "logic-equals", "inputs": {"value": {"constant": "a"}, "other": {"constant": "b"}}}}}'
}
stored_runs: list[StoredRun] = []  # yours: the ten columns of every row

for line in check_records(saved_records.items(), registry):
    print(line)  # record greeting: unknown_node at same: The registry has no node 'logic-equals'
for line in check_runs(stored_runs, nodes_for=lambda metadata: registry):
    print(line)
```

Run it with 2.12 as well. A record that is listed there too, such as an unfinished draft, was broken before the upgrade. If your registry has subgraphs, also run `check_registry(registry)` from `conductor.testing`, which finds the same problems in their records.

What each line means:

| The line says | What to do |
|---|---|
| `unknown_node`, with a node that is gone | [Keep the node or convert the record](#records-that-use-a-removed-node) |
| `subgraphs_nested_too_deep` | More than 50 subgraphs are inside one another. Put the nodes of some of them straight into the graph that uses them |
| `invalid_value`, and that a table doesn't keep a column as it is | [Give each column one type](#tables), in the record's constant or default |
| `was cancelled and then resumed` | Let the run finish in 2.x. If you do nothing, 3.0 ends it `cancelled` |
| Anything on a `complete`, `cancelled` or `declined` run | The run still shows as before. Only a new run made from it, with `again` or `previous`, is refused |

### Records that use a removed node

`logic-equals`, `logic-is-empty` and `text-contains` are gone from `syv-conductor-nodes`. The least work is to keep them: declare them in your own registry, under the same ids. Then no record and no run has to change:

```python
from collections.abc import Sized
from typing import Annotated

from conductor import Deprecation, Param, Policy
from conductor.widgets import Textarea

free = Policy(costs_nothing=True)
old = Deprecation(header="Use Compare", description="Compare asks the same question.", alternative="logic-compare")


@registry.node("logic-equals", title="Equals", description="Tells whether two values are the same.", category="logic", policy=free, deprecation=old)
def equals[T](value: T, other: T) -> Annotated[bool, Param(title="Equal")]:
    return value == other


@registry.node("logic-is-empty", title="Is empty", description="Tells whether a value is missing or empty.", category="logic", policy=free, deprecation=old)
def is_empty(value: Any) -> Annotated[bool, Param(title="Empty")]:
    return value is None or (isinstance(value, Sized) and len(value) == 0)


@registry.node("text-contains", title="Contains", description="Tells whether a text contains another.", category="text", policy=free, deprecation=old)
def contains(
    text: Annotated[str, Param(widget=Textarea())], needle: Annotated[str, Param(min_length=1)], case_sensitive: bool = True
) -> Annotated[bool, Param(title="Contains")]:
    return needle in text if case_sensitive else needle.lower() in text.lower()


print(list(check_records(saved_records.items(), registry)))  # []
```

The other way is to convert the records to `logic-compare`. The changelog has a table for it, with the few answers that differ and what to do where a graph input feeds one of these nodes. Run the check again afterwards.

## What behaves differently

These change with no change to your code:

- **A cancelled run takes nothing more.** An answer or a decline is refused as `not_waiting` (a 422), and a resume as `run_not_resumable` (a 409). Nothing waits in it. But a row that 2.x cancelled still has its questions in `outcome`, so go by the row's `status`.
- **A cancel wins over a failure.** A run you have cancelled ends `cancelled` even if its last call then fails, times out or goes over the item limit. In 2.x it could end `failed`, and be resumed. A decline sent after the cancel is refused, where it was queued.
- **A call that fails while a worker shuts down no longer fails the run.** The next worker makes the call again, so expect a second try. The first worker logs a warning with the run's id. The same goes for any stream you stop with `hand_back=`.
- **An estimate's `context` gets an id too**, a new one that no stored run has. So don't look the run up there. `current_run_id()` is still `None` in an estimate.
- **A broken subgraph is listed once for each node of the graph**, at the first place inside that uses it. An editor that marks each place marks fewer.

### Tables

2.x converted a table's column of mixed cells without a word: `[{"a": 1}, {"a": "x"}]` became two texts. Now a cell may change its type only when its value stays equal, so `1` beside `1.5` is still fine, and that table is refused with `table_cell_not_kept`. So is a column of objects with different keys. It holds wherever the table comes from: a caller, a person, a node's return or a graph record. `python -m conductor.about types` has the whole rule.

- **To fix it**, give the column's cells one type, declare the column in a row type (`Table[Row]`), or pass the rows as a `Series`.
- **The check finds the constants and defaults** in your records. It can't see what your callers send or your nodes return, so run your tests on 3.0 with the rows you get in production. A node whose own default is such a table is refused when it is declared.
- **Tables in stored runs read back as they were.** But a run can hold rows that aren't a table yet, such as the output of a node typed `Any` that leads into a `Table`. The check doesn't see those. If their cells are mixed, the run ends `failed` when it gets there.
- **Rows given in Python keep their dates, times, decimals and bytes**, where a bare `Table` got them as texts. So a node that parses those texts gets the value itself. In a `str` column, and in a bare `Table` inside another value such as a `dict[str, Table]`, they are refused: give them as texts there. Rows sent as JSON over HTTP hold a date only as text, as before.

## What you can take away

- `current_run_id()` in your `context` function, which is given the id.
- A second cancel, sent because the first one left the run `failed`.
- A cancel that was only there to pause a run, and the bridge from a `threading.Event` to an `asyncio.Event` for `hand_back`: it takes either.
- What you did to end a waiting `Run` without a `resume`. Call `run.with_cancel()`.
- Code that looks at `ctx` to pick between two sentences for one code. Keep it only as long as you show problems 2.x stored.
