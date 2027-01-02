# When something fails

A text that isn't a number. A server that doesn't answer. A photo that isn't a photo.

Let's see what your [node](glossary.md#node) can do about each.

## Say what went wrong

Raise a `NodeError` with a message for people, and a `type` for code:

```python
from conductor import Graph, NodeError, NodeRegistry, make_graph

registry = NodeRegistry()


@registry.node("parse")
def parse(text: str) -> int:
    """Reads a text as a whole number."""
    if not text.isdigit():
        raise NodeError("The text is not a number.", type="not_a_number")
    return int(text)


run = Graph.compile(make_graph(parse), registry).run_sync({"text": "twelve"})
print(run.status)  # failed
if run.cause is not None:
    print(run.cause.type, run.cause.msg)  # not_a_number The text is not a number.
```

The run doesn't raise. It ends as `failed`, and `run.cause` is the [problem](glossary.md#problem) that ended it. When nothing went wrong, `run.cause` is `None`.

Need to tell the host more? Pass `ctx=`, a dict of plain JSON values, such as `ctx={"text": text}`. The host reads it in `run.cause.ctx`.

!!! note
    What about an exception you didn't expect? It fails the node too. The traceback goes to the `conductor` logger, and the host gets a fixed message with only the name of the exception's class, in `run.cause.ctx["error"]`.

    So nothing your node worked with can leak out through an error message.

## Try again

Some failures go away by themselves: a timeout, a rate limit, a server that restarts.

For those, raise an `ExternalError`, and say how many times to try again in the node's [`Policy`](glossary.md#policy):

```python
from conductor import ExternalError, Policy

attempts: list[str] = []


@registry.node("fetch", policy=Policy(retries=2, retry_delay=0.01))
def fetch(url: str) -> str:
    """Fetches a page from an address."""
    attempts.append(url)
    if len(attempts) < 3:
        raise ExternalError("The server did not answer.")
    return "<html>"


run = Graph.compile(make_graph(fetch), registry).run_sync({"url": "https://example.com"})
print(run.status, len(attempts))  # complete 3
```

It failed twice, and worked the third time.

Only an `ExternalError` is retried. A `NodeError`, or a bug, fails the same way every time.

!!! tip
    Does your client have its own exceptions for this? List them in `Policy(retry_on=(...))`, and they are retried as well, as if they were an `ExternalError`.

!!! tip
    Did the service say how long to wait? Pass it on: `raise ExternalError("Too many requests.", retry_after=30.0)`. The next try then waits 30 seconds, instead of the policy's delay. It still counts as one of the `retries`.

## Give up on a slow call

`Policy(attempt_timeout=10)` gives up on a try that takes more than 10 seconds. If there are `retries` left, the node is called again.

What happens to the slow call depends on how you wrote the node:

- An `async def` node is cancelled.
- A `def` node can't be stopped. It goes on in its thread, perhaps at the same time as the next try. So give your client a timeout of its own too.

!!! note
    Once the next try has started, or the call has failed, what the old one returns or [emits](nodes-context.md#saying-how-far-a-node-has-got) is dropped. So don't add up what a call costs from its events alone.

To set a policy for each deployment, read the setting where you declare the node: `Policy(retries=int(os.environ.get("FETCH_RETRIES", "2")))`. Changing `retries` or [`concurrency`](nodes-series.md#several-calls-at-once) doesn't make a later run call the node again for [results it can reuse](OVERVIEW.md#running-again).

The rules are in `python -m conductor.about versions-and-policies` and `python -m conductor.about retries-and-timeouts`.

## When one item may fail

You have an album with a thousand photos, and one of them is broken. That shouldn't stop the other 999.

Say `on_failure="skip"`:

```python
from conductor import Series


@registry.node("album")
def album(names: str) -> Series[str]:
    """Splits an album into its photos."""
    return names.split()


@registry.node("photo-size", policy=Policy(on_failure="skip"))
def photo_size(photo: str) -> int:
    """Measures a photo."""
    if photo.endswith(".txt"):
        raise NodeError(f"{photo} is no photo.", type="not_a_photo")
    return len(photo)


run = Graph.compile(make_graph(album, photo_size), registry).run_sync({"names": "sea.jpg notes.txt sun.jpg"})
print(run.status, run.outputs)  # complete {'result': [7, None, 7]}

for problem in run.failed_calls:
    print(problem.loc, problem.msg)  # ('photo-size', 1) notes.txt is no photo.
```

The run goes on, and the broken photo is `None`.

!!! warning
    Always read `run.failed_calls` after a run like this. The run is `complete` and has no `cause`, even if every photo failed.

    And it skips any exception. So a bug in your node looks like a broken photo, until you read the problems. Conductor also logs a warning for a node with failed calls.

Some details:

- If the node has `retries`, they come first. An `ExternalError` is skipped only when there are none left.
- A node that [collects](nodes-series.md#take-them-all) the results gets a list without the failed ones.
- If the node isn't in a loop, every node that needs its result is skipped too.
- `run.again_sync()` tries the failed calls again, and reuses the others.

!!! note
    Only a call that was made can be skipped like this. Say calls are past their `attempt_timeout` but still running, and they take up all of the node's `concurrency`. Then no new call can start. After one more `attempt_timeout`, the run ends as `failed`, with `timeout`. `run.resume_sync()` goes on with the calls that didn't get a turn.

## A call that must happen once

Your node pays an invoice. What if it's called twice?

It can happen, and not only because of retries:

| What happens | What may be called again |
|---|---|
| The call raises an `ExternalError`, and the node has `retries`. | The same call. Maybe the bank did pay, and only its answer got lost. |
| The call takes longer than its `attempt_timeout`, and the node has `retries`. | The same call, perhaps while the first one still runs. |
| The run failed or timed out, and you `resume` it. | A call that failed, or was waiting to be tried again. One that took longer than its `attempt_timeout` may still be running, or may have finished since. |
| The run goes on from its last save, for example when another [worker](many-workers.md#a-kill) takes it over. The process died, or it lives and couldn't reach its store for too long. | The calls that were going on, and those that finished after the save. If the process still lives, the first ones may still be running. |
| You start a run from an earlier one, with `run.again` or `previous=`. | A call whose arguments or code changed, one that failed, and one whose result the earlier run had [dropped](OVERVIEW.md#running-again). Also every call of a node that you `forget`, or that has `reuse_when_inputs_match=False`. |
| You start a run with no `previous=`. | Every call. |

A call that finished and was saved is never made again in its run. But there's always a moment between the payment and the save, and you can't remove it.

So make the second call harmless. Most payment services let you send an idempotency key. If they have seen the key before, they don't pay again. They answer with the payment they already made:

```python
paid: dict[str, str] = {}  # stands in for the bank, which keeps each payment by its key
answers_lost = ["the first one"]


def ask_bank(key: str, amount: int) -> str:
    receipt = paid.setdefault(key, f"receipt {len(paid) + 1}: {amount} kr.")
    if answers_lost:
        answers_lost.pop()
        raise ExternalError("The bank did not answer.")
    return receipt


@registry.node("pay-invoice", policy=Policy(retries=2, retry_delay=0.01))
def pay_invoice(number: str, amount: int) -> str:
    """Pays an invoice."""
    return ask_bank(key=f"invoice-{number}", amount=amount)


paying = Graph.compile(make_graph(pay_invoice), registry)
print(paying.run_sync({"number": "B-1", "amount": 900}).outputs)  # {'result': 'receipt 1: 900 kr.'}
print(paying.run_sync({"number": "B-1", "amount": 900}).outputs)  # {'result': 'receipt 1: 900 kr.'}
print(len(paid))                                                  # 1
```

The bank was called three times here, and the invoice was paid once.

!!! warning
    Make the key from what you pay, here the number of the invoice.

    A key you make inside the node, such as a `uuid4()`, is new at each try. And the id of the run is the same at each try, but another run of the same invoice has another one.

**What if the service takes no key?** Then keep track of it yourself:

1. Before you pay, write a row in your database, with the key as its unique id.
2. Pay.
3. Write what came back in the row.

If a call finds a row with no answer, it can't know if the money was sent. So it doesn't pay. It looks the payment up, or [asks a person](nodes-asking.md).

## List your problems

Some hosts show problems [in their own words](OVERVIEW.md#in-your-own-words), for example in another language. They need to know which problems your nodes can have.

So if your nodes are for others, declare each one on a `ProblemCatalogue`, and raise it from there:

```python
from conductor import ProblemCatalogue

PARSE_PROBLEMS = ProblemCatalogue()


@PARSE_PROBLEMS.problem
def not_a_whole_number(*, text: str) -> str:
    """A text that should be a whole number isn't one.

    Args:
        text: The text.
    """
    return f"'{text}' is not a whole number."


@registry.node("parse-strictly")
def parse_strictly(text: str) -> int:
    """Reads a text as a whole number."""
    if not text.isdigit():
        raise NodeError.from_problem(not_a_whole_number(text=text))
    return int(text)


cause = Graph.compile(make_graph(parse_strictly), registry).run_sync({"text": "twelve"}).cause
assert cause is not None
print(cause.type, dict(cause.ctx))  # not_a_whole_number {'text': 'twelve'}
print(cause.msg)                    # 'twelve' is not a whole number.
print([kind.type for kind in PARSE_PROBLEMS])  # ['not_a_whole_number']
```

One function now says everything: its name is the `type`, its parameters are the `ctx`, and it returns the message.

To have it retried, use `ExternalError.from_problem(...)`.

The host joins your list with conductor's own, `ProblemCatalogue.joined(PROBLEMS, PARSE_PROBLEMS)`, and has them all in one place.

!!! note
    Give the function only keyword parameters, after the `*`. Conductor fills in where the problem is, so one that already has a `loc` is refused with a `TypeError`.

!!! tip
    `syv-conductor-nodes` does this too. `conductor_nodes.PROBLEMS` has every problem its nodes can fail with.

## Recap

- `NodeError` is for a failure you can explain. The host gets your message.
- `ExternalError` is for a failure outside, and it's retried as often as `Policy(retries=...)` says.
- `attempt_timeout` gives up on a slow call. Give your client a timeout too.
- With `on_failure="skip"`, one broken item doesn't stop the rest. Read `run.failed_calls`.
- Any call may happen twice. If that costs money, send a key made from what you pay.

Next: [What the host gives the run](nodes-context.md).
