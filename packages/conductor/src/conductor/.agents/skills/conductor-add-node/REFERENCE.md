# conductor-add-node reference

One module, one example per kind of node; the rules are in `python -m conductor.about`.

```python
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Any

from conductor import SKIPPED, Ask, Choice, Context, Deprecation, ExternalError, Param, Policy, Series, Upgrade, node
from conductor.widgets import Textarea


@dataclass(frozen=True)
class Branches:                       # one output per field; the default SKIPPED makes each a branch, and a call gives a value to at most one
    yes: Annotated[str, Param(title="If yes")] = SKIPPED
    no: Annotated[str, Param(title="If no")] = SKIPPED


@node("route", title="Route", description="Sends the text one way or the other.", category="logic")
def route(text: Annotated[str, Param(title="Text", widget=Textarea())], go: Annotated[bool, Param(title="Yes?")]) -> Branches:
    return Branches(yes=text) if go else Branches(no=text)


@node("words", title="Words", description="The words of a text.", category="text")
def words(text: Annotated[str, Param(title="Text", widget=Textarea())]) -> Annotated[Series[str], Param(title="Words")]:
    return [word for word in text.split()]      # a list on a Series output: what reads one word runs once per word


@dataclass(frozen=True)
class HostContext:                    # the run's context: one object the host passes, its class named on the registry
    caller_name: str


@node("approve", title="Approve", description="Asks a person to approve or rewrite the proposal.", category="review", asks=True)
def approve(ctx: Context[HostContext], proposal: Annotated[str, Param(title="Proposal", widget=Textarea())]) -> Annotated[str, Param(title="Decision", widget=Textarea())]:
    # the context is the first parameter; what is asked is what the node returns, and how it looks is its Param
    raise Ask(f"{ctx.caller_name}, approve?", default=proposal)


@dataclass(frozen=True)
class Review:                         # a form: one question per field; a field's default is proposed
    approved: bool
    urgency: Annotated[str, Param(choices=[Choice("low", "Can wait"), Choice("high", "Today")])]   # fixed choices are the type, each value once
    owner: str
    note: Annotated[str | None, Param(widget=Textarea())] = None


@node("review", title="Review", description="Asks a person to review a proposal.", category="review", asks=True)
def review(proposal: str, team: list[str]) -> Review:
    # choices that are data come in on an input; on several outputs, they go by output name
    raise Ask(f"Review {proposal}", choices={"owner": team})


def fetch_v1(url: Annotated[str, Param(title="URL")]) -> Annotated[str, Param(title="Body")]:
    return f"<html>{url}</html>"

@node("fetch", title="Fetch", description="Fetches a web page.", category="http", policy=Policy(retries=3, retry_delay=0.5, attempt_timeout=10.0, concurrency=4, retry_on=(TimeoutError,)), replaces=node("fetch", title="Fetch v1", description="Fetches a web page.", deprecation=Deprecation(header="Use version 2"))(fetch_v1), upgrade=Upgrade(renamed_inputs={"url": "address"}))
def fetch(address: Annotated[str, Param(title="Address")]) -> Annotated[str, Param(title="Body")]:
    if not address:
        raise ExternalError("no address")          # retried, like any retry_on class
    return f"<html>{address}</html>"


def columns_outputs(names: str) -> dict[str, object]:
    if not names:
        raise ValueError("Type at least one column name.")   # a problem on the node when a graph is compiled; make_graph raises it in a chain, or after a subgraph
    return {name: str for name in names.split(",")}

@node("columns", title="Columns", description="One output for each column name.", category="table", compute_outputs=columns_outputs)
def columns(names: Annotated[str, Param(title="Column names")]) -> Mapping[str, Any]:
    return {name: name.upper() for name in names.split(",")}


@dataclass(frozen=True)
class Checked[T]:                     # generic outputs: each takes the type that arrives
    passed: T = SKIPPED
    failed: T = SKIPPED


@node("check", title="Check", description="Sends a value one way if it passed and the other if it failed.", category="logic")
def check[T](value: T, ok: bool) -> Checked[T]:        # a node for any type: T is the type that arrives, once a graph is compiled
    return Checked(passed=value) if ok else Checked(failed=value)


assert [port.name for port in approve.describe().inputs] == ["proposal"]   # the context is not an input
```

- A pydantic model a node returns is one value, not one output per field.
- Whether a port needs a hook or a type variable: `python -m conductor.about a-node-for-any-type`.
- `Ask` is a `BaseException`: an `except Exception` in the node lets it through.
- Only `ExternalError`, `retry_on` classes and an attempt past its `attempt_timeout` retry, on the schedule `python -m conductor.about` gives. A timed-out attempt can't be stopped, so it may run beside its retry: a node that pays or sends something guards against doing it twice.
- A service that says how long to wait: `raise ExternalError("Too many requests.", retry_after=30.0)`. No sleep in the node.
