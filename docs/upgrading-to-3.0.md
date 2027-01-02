# Upgrading from 2.x to 3.0

Does your app run on conductor 2.12? This page takes it to 3.0, one step at a time.

If you are on an earlier 2.x, upgrade to 2.12 first.

You change your code on a branch, and run a check on a copy of what you have stored. On the day of the deploy, you stop every 2.x process, make a backup, and start 3.0.

!!! warning
    This upgrade needs a stop, and there is no way back without a backup. 2.x can't read what 3.0 has written. So follow the steps in order, and don't skip the backup.

To know why something changed, look in the [changelog](https://github.com/syv-ai/conductor/blob/main/CHANGELOG.md), which also has every detail. The reference, `python -m conductor.about`, has the rules of 3.0.

## The order

1. **Change your code** on a branch, with `syv-conductor`, `syv-conductor-nodes` and `syv-conductor-providers` set to `==3.0.1` ([what to change in code](#what-to-change-in-code)).
2. **Run [the check](#what-to-change-in-stored-data) on a copy** of your records and runs, on that branch and on 2.12.
3. **Mend your live records**, not only the copy.
4. **Finish in 2.x the runs 3.0 can't go on with:** the cancelled runs you still need, those that were cancelled and then resumed, and those the check lists. A run keeps the record it started with, so mending your stored record doesn't help it.
5. **Stop every 2.x process**, and any other that reads the runs table with conductor. Don't roll the deploy out one replica at a time. A worker that shuts down hands its runs back, and 3.0 goes on with them.
6. **Run the check again, on the live data.** Runs have come and gone since the copy. If it lists a run you need, start 2.x again, finish the run there, and go back to step 5.
7. **Back up** the runs and their events, and your records if you changed them. Do it now that nothing writes, so a restore loses nothing. There is no way back without it: 2.x raises on every row 3.0 has written.
8. **Start 3.0.**

[Runs](glossary.md#run) that wait, run or are held carry on in 3.0, and the ids of their questions stay the same.

## What to change in code

These are the calls you have to write in another way, the most likely first. The last column is a pattern to search your code for, such as with `rg`.

| 2.12 | 3.0 | Search for |
|---|---|---|
| `Worker(context=lambda metadata, stop: ...)` | `Worker(context=lambda run_id, metadata, stop: ...)` | `context=` |
| `resume`, `answer` or `decline` on a cancelled run | `again`, which starts a new run that reuses its calls: a cancelled run has ended for good. The worker and the routes refuse the rest (`not_waiting`, a 422, or `run_not_resumable`, a 409). In core, `run.resume()` raises nothing and returns the run still `cancelled`. To stop a run and go on with it later, use `run.stream(hand_back=event)` | `cancel` |
| Your own list of the statuses a run can be resumed from, or that ended for good | `cancelled` moves to those that ended for good, as in `RUN_ENDED_EARLY` and `RUN_ENDED_FOR_GOOD`. SQL written from the two constants follows | `cancelled`, `timed_out` |
| `POST /runs/{id}/cancel` with any body | `{"reason": "..."}` as JSON, or no body. Anything else, JSON `null` included, is a 422, and the run isn't cancelled | `/cancel` |
| `registry.with_titles({...})` or `with_titles(titles={...})` | `registry.with_titles(nodes={...})` | `with_titles` |
| `NodeRegistry(type_titles={...})` | `registry.with_titles(types={...})`, called once the nodes are added | `type_titles` |
| `logic-equals`, `logic-is-empty` and `text-contains`, also as `logic.equals`, `logic.is_empty` and `text.contains` in `make_graph` | `logic-compare`, or [a copy of your own](#records-that-use-a-removed-node) | `logic.equals`, `logic.is_empty`, `text.contains` |

**Change `context` before anything else.** If your function takes two arguments, `Worker(...)` raises a `TypeError`, and your app doesn't start. mypy and pyright find it too.

But look out for a function with `*args`, or with a default for a third argument. That one isn't refused, and would get the run's id as its metadata.

**`with_titles` returns a new [registry](glossary.md#registry)**, so keep what it gives you. It refuses the title of a type that no node in the registry uses. The same goes for a node that isn't there, such as the three that are gone.

If you keep one table of titles for everything, give it only those the registry has: `types={key: title for key, title in titles.items() if key in registry.types}`.

If you have a client generated from the OpenAPI document, generate it again: `/cancel` has a body named `Cancel`, and the list of statuses has another order.

### Your own words for problems

If you show people conductor's `msg`, skip this part.

If you have sentences of your own, this is for you. Each code now has one wording, so some codes were split. The [changelog](https://github.com/syv-ai/conductor/blob/main/CHANGELOG.md) has a table with each old code beside the new. In short:

- **Eight codes are new:** `invalid_answer_to_question`, `invalid_record_from_make_graph`, `invalid_record_from_upgrade`, `run_not_complete_ended` and `subgraphs_nested_too_deep` in `conductor`, `number_unreadable` and `number_unwritable` in `conductor-nodes`, and `new_item_limit_while_running` in `conductor-providers`. A test such as the one in [In your own words](OVERVIEW.md#in-your-own-words) names those you have no sentence for. Copy it again: the one in 2.12's docs left out the ready-made nodes. That test is written for 5.0. Here, write `.codes` where it says `.types`.
- **One is gone:** `invalid_limit_seconds` is `invalid_limit`.
- **Two say something else:** `run_cancelled` and `run_not_resumable` no longer tell the reader to resume a cancelled run.
- **Code that tests a code needs the split too.** The usual ones are `invalid_answer`, which is `invalid_answer_to_question` when one of several questions got a wrong answer, and `run_not_complete`, which is `run_not_complete_ended` for a run that failed or was cancelled.

**Runs and events stored by 2.x keep their old codes and messages.** So use a sentence of your own only where conductor's own sentence for the code gives the same text as `msg`, and show `msg` everywhere else. `python -m conductor.about problem-and-error-codes` has the rule, under "When to show `msg` as it is".

One old text is out of date: `run_cancelled` says to resume the run. So give that code your own sentence for every run.

**If you declare problems on a `ProblemCatalogue` of your own**, give each function one wording. If one of them picks between two, make it two functions.

### The columns of a stored run

This is for you if you wrote a [store](glossary.md#store) of your own, or read the runs table with your own SQL.

- **`changes` has `outcome` only when what waits may have changed.** Test `"outcome" in changes` before you read it, and leave the column as it is when it isn't there. A store that writes only the columns in `changes`, as the one in [Runs in your own database](runs-in-your-database.md#writing-a-store) does, needs no change. `check_run_store` and `check_run_writes` check this too.
- **`changes` has `status` at every checkpoint.** If your `update` pushes news when it sees one, it now does so with `running` every few seconds. Compare it with the status the row had.
- **`RunOutcome` has no `progress`.** Read `RunView.of_row(row).progress`. A list of runs can do that [without loading each run](runs-in-your-database.md#reading-a-run-from-your-table).
- **A run 2.x stored shows `progress` as `null`** until its next checkpoint, stop or answer. One that has ended keeps `null`.
- **`owner` is a new id each time a worker takes a run.** SQL that counts the runs of each worker by it now finds one run for each id.

## What to change in stored data

Your database needs no migration. But some [graph records](glossary.md#graph-record) no longer compile, and a run of such a record can't go on.

This check finds them. It changes nothing and calls no node, and it needs only `syv-conductor`:

```python
from collections.abc import Iterator
from typing import Any

from conductor import Graph, InvalidCallError, NodeRegistry, Problem, Run


def check(
    what: str, record: str, registry: NodeRegistry[Any], saved_run: str | None = None, status: str | None = None
) -> Iterator[str]:
    """One line for each problem in a graph record, and in a run of it saved with `run.to_json()`, if you give one.

    `status` is the status you keep beside the saved run, if you keep one.
    """
    problems: list[Problem] = []
    try:
        graph = Graph.compile(record, registry)
        problems = graph.problems
        if saved_run is not None and Run.from_json(saved_run, graph).status == "cancelled" != status:
            yield f"{what}: its saved run is cancelled"
    except InvalidCallError as refused:
        problems = refused.problems
    for problem in problems:
        yield f"{what}: {problem.type} at {'.'.join(map(str, problem.loc))}: {problem.msg.partition('. ')[0]}"
```

Give it every record you have stored, and every run you saved yourself, each with its record:

```python
import conductor_nodes

registry = NodeRegistry()  # yours: your nodes
registry.add_subregistry(conductor_nodes.registry)

saved_records = {  # yours
    "greeting": '{"nodes": {"same": {"node": "logic-equals", "inputs": {"value": {"constant": "a"}, "other": {"constant": "b"}}}}}'
}

for name, record in saved_records.items():
    for line in check(f"record {name}", record, registry):
        print(line)
# record greeting: unknown_node at same: The registry has no node 'logic-equals'
```

With `syv-conductor-providers`, give this every row of the runs table, as your store's `get` returns it:

```python
import json
from collections.abc import Callable, Iterable

from conductor_providers import StoredRun  # in 3.0: from conductor_providers.fastapi


def check_rows(rows: Iterable[StoredRun], nodes_for: Callable[[Any], NodeRegistry[Any]]) -> Iterator[str]:
    for row in rows:
        what = f"{row.status} run {row.id}"
        try:
            metadata = json.loads(row.metadata)  # with a metadata_type: Member.model_validate_json(row.metadata)
            yield from check(what, row.graph, nodes_for(metadata), row.run, row.status)
        except Exception as error:  # the row can't be checked: say so, and go on with the next
            yield f"{what}: not checked: {type(error).__name__}: {error}"


stored_runs: list[StoredRun] = []  # yours

for line in check_rows(stored_runs, nodes_for=lambda metadata: registry):
    print(line)
```

- **It takes a while.** About two minutes for 10,000 runs, so allow for that while 2.x is stopped.
- **Compare with 2.12.** If 2.12 gives the same line, it was there before the upgrade, such as for an unfinished draft.
- **If your registry has [subgraphs](glossary.md#subgraph)**, also run `check_registry(registry)` from `conductor.testing`. It finds the same problems in their records.

This is what to do about each line:

| The line says | What to do |
|---|---|
| `unknown_node`, with a node that is gone | [Keep the node or convert the record](#records-that-use-a-removed-node) |
| `subgraphs_nested_too_deep` | More than 50 subgraphs are inside one another. Put the nodes of some of them straight into the graph that uses them |
| `invalid_value`, and that a table doesn't keep a column as it is | In a record, [give each column one type](#tables). A run keeps its own record, so finish it in 2.x |
| `its saved run is cancelled` | If you still need the run, finish it in 2.x. In 3.0 it ends `cancelled` |
| `saved_run_unreadable` or `invalid_record` | The JSON isn't one 3.0 reads. If 2.12 reads it, finish the run there. If not, it was broken before |
| `not checked` | Something in the row, or your `nodes_for`, raised the error named. Mend it, and check again |
| Anything on a `complete`, `cancelled` or `declined` run | The run still shows as before. Only a new run made from it, with `again` or `previous`, is refused |

### Records that use a removed node

`logic-equals`, `logic-is-empty` and `text-contains` are gone from `syv-conductor-nodes`.

The least work is to keep them. Declare them in your own registry, under the same ids, and no record and no run has to change:

```python
from collections.abc import Sized
from typing import Annotated, Any

from conductor import Param, Policy
from conductor.widgets import Textarea

free = Policy(costs_nothing=True)


@registry.node("logic-equals", title="Equals", description="Tells whether two values are the same.", category="logic", policy=free)
def equals[T](value: T, other: T) -> Annotated[bool, Param(title="Equal")]:
    return value == other
```

<!-- py and not python, so the tests don't run it: today's package has a node with this id -->

```py
@registry.node("logic-is-empty", title="Is empty", description="Tells whether a value is missing or empty.", category="logic", policy=free)
def is_empty(value: Any) -> Annotated[bool, Param(title="Empty")]:
    return value is None or (isinstance(value, Sized) and len(value) == 0)
```

```python
@registry.node("text-contains", title="Contains", description="Tells whether a text contains another.", category="text", policy=free)
def contains(
    text: Annotated[str, Param(widget=Textarea())], needle: Annotated[str, Param(min_length=1)], case_sensitive: bool = True
) -> Annotated[bool, Param(title="Contains")]:
    return needle in text if case_sensitive else needle.lower() in text.lower()


print(list(check("record greeting", saved_records["greeting"], registry)))  # []
```

Or convert the records to `logic-compare`. The changelog has a table for it, with the few answers that differ, and what to do where a graph input feeds one of these nodes.

## What behaves differently

Your code stays the same here, but what happens is different:

- **A row that 2.x cancelled still has its questions in `outcome`.** They can't be answered, so go by the row's `status`.
- **A cancel wins over a failure.** A run you have cancelled ends `cancelled` even if its last call then fails, times out or goes over the item limit. In 2.x it could end `failed`. A decline sent after the cancel is refused, where it was queued.
- **A call that fails while a worker shuts down no longer fails the run.** The next worker makes the call again, so expect a second try. The same goes for any stream you stop with `hand_back=`.
- **An estimate's `context` gets an id too**, a new one that no stored run has. So don't look the run up there. `current_run_id()` is still `None` in an estimate.
- **A broken subgraph is listed once for each node of the graph**, at the first place inside that uses it. An editor that marks each place marks fewer.

### Tables

2.x converted a [table](glossary.md#table)'s column of mixed cells without a word: `[{"a": 1}, {"a": "x"}]` became two texts.

Now that table is refused, with `table_cell_not_kept`. A cell may change its type only when its value stays equal, so `1` beside `1.5` is still fine. A column of objects with different keys is refused too.

It holds wherever the table comes from: a caller, a person, a node's return or a graph record. `python -m conductor.about types` has the whole rule.

- **To fix it**, give the column's cells one type, declare the column in a row type (`Table[Row]`), or pass the rows as a `Series`.
- **The check finds the constants and defaults** in your records. For what your callers send and your nodes return, run your tests on 3.0 with rows from production. A node whose own default is such a table is refused when it is declared.
- **Tables in stored runs read back as they were.** But a run can hold rows that aren't a table yet, such as the output of a node typed `Any` that leads into a `Table`. The check doesn't see those. If their cells are mixed, the run ends `failed` when it gets there. An answer that was queued with such a table is refused, and its question waits again.
- **Rows given in Python keep their dates, times, decimals and bytes**, where a bare `Table` got them as texts. So a node that parses those texts gets the value itself. In a `str` column, and in a bare `Table` inside another value such as a `dict[str, Table]`, they are refused: give them as texts there. Rows sent as JSON over HTTP hold a date only as text, as before.

## What you can take away

And some of what you wrote yourself can go now: 🎉

- `current_run_id()` in your `context` function, which is given the id.
- A second cancel, for a run the first one left `failed`.
- A cancel that was only there to pause a run, and the bridge from a `threading.Event` to an `asyncio.Event` for `hand_back`: it takes either.
- What you did to end a waiting `Run` without a `resume`. Call `run.with_cancel()`.
- Code that looks at `ctx` to pick between two sentences for one code. Keep it only as long as you show problems 2.x stored.

## Recap

1. On a branch: change your code, and run the check on a copy of your data.
2. Mend your live records, and finish in 2.x the runs 3.0 can't go on with.
3. Stop every 2.x process, run the check again, and back up.
4. Start 3.0.
