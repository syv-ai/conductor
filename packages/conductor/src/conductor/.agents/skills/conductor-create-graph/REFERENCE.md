# conductor-create-graph reference

One module, on three text nodes declared at the top. Events, errors and serving runs: `python -m conductor.about events` (or `errors`, `serving-runs`).

```python
from typing import Annotated

from conductor import Ask, Graph, NodeRegistry, Param, Run, Series, node
from conductor.widgets import Textarea

registry = NodeRegistry(category="text")


@registry.node("text-split", title="Split")
def split(text: str, separator: str = ",") -> Series[str]:
    """Splits a text at a separator."""
    return text.split(separator)


@registry.node("text-uppercase", title="Uppercase")
def uppercase(text: str) -> str:
    """Turns a text into capital letters."""
    return text.upper()


# compiling raises only for what isn't a graph record; any other fault is a Problem: key on its type
broken = Graph.compile({"nodes": {"loud": {"node": "text-uppercase", "inputs": {"text": {"sources": [{"node": "ghost", "output": "result"}]}}}}}, registry)
assert [p.type for p in broken.problems] == ["unknown_source_node"]


@node("approve", category="review", asks=True)
def approve(proposal: Annotated[str, Param(title="Proposal", widget=Textarea())]) -> Annotated[str, Param(title="Decision", widget=Textarea())]:
    """Asks a person to approve a proposal."""
    raise Ask("Approve this?", default=proposal)


registry.add(approve)
asking = Graph.compile({"nodes": {
    "drafts": {"node": "text-split", "inputs": {"text": {"constant": "first,second"}}},
    "approve": {"node": "approve", "inputs": {"proposal": {"sources": [{"node": "drafts", "output": "result"}]}}},
}}, registry)

first = asking.run_sync()
assert first.status == "waiting" and [waiting.inputs["proposal"] for waiting in first.waiting] == ["first", "second"]
stored = Run.from_json(first.to_json(), asking)               # how a host keeps the run until it is answered
answered = stored.with_answers(stored.waiting[1].id, "Second, approved")
second = answered.resume_sync()
assert [waiting.inputs["proposal"] for waiting in second.waiting] == ["first"]
```

- An asking node's call waits, with the calls downstream of it; the rest runs on. Each entry of `run.waiting` carries `id`, `loc` (the node, then its item), `node` and `version` (the definition that asked, the one inside a subgraph), `prompt`, `inputs` and `questions`: a list with one per output, each with the output's `name`, the `PortDescription` `describe()` writes, with the `choices`, `default` and `widget` the node asked with. A question with no `default` key must be answered when `required` is true, and is a skipped branch when left out otherwise; `"default": null` is the value `None`. A node with one output is answered with its value, so its one question is `required`, a branch too, and its `default` is only the value to fill in.
- `run.with_answers(waiting, value)` takes an entry of `run.waiting` or its id, and a value of what the node returns (a mapping by output name for several outputs); `run.with_answers({waiting_id: value, ...})` answers several at once. A call not answered goes on waiting and is not called again. `run.with_decline(waiting, reason=...)` ends the run for good instead: it is `declined` with `answer_declined`, nothing more is called, and `run.again_sync()` starts a new run that asks again. `run.asked` lists every call a person answered or declined, an `Asked` with what a `Waiting` has but the id (`prompt`, `questions`, `inputs`, ...) and the reply (`answer`, or a decline's `reason`), from a run read back too.
- A wrong answer raises `InvalidCallError` (`invalid_answer`; for one of several questions `invalid_answer_to_question`, or `missing_answer` for one left out); so does a run that needs a context and is given none (`context_missing`). `run.again_sync(changed)` reuses the calls whose inputs match, and runs the rest. `forget=["fetch"]` calls a node again though nothing changed, and `up_to=["answer"]` calls only `answer` and the nodes it needs, also while the rest of the graph has problems (`graph.inputs_up_to(["answer"])` is the inputs it takes); each takes a list of node ids, and `forget=` also a path such as `"round/notes"` for a node inside a subgraph, which `run.results` has too.
- An event writes itself as JSON (`event.model_dump(mode="json")`). A `node_emitted` carries the value a node handed to `emit`, which `TypeAdapter(Event)` reads back as JSON and `TypeAdapter(EventOf[PageRead])` as the registry's `event_type`. Every event has `at`, when it happened, a `datetime` in UTC, and a `node_complete` has `seconds`, how long the node's calls took, added up without the waits. The other events carry counts, not values: read a node's values from `run.results`, or as JSON from `run.results_to_json()`. Setting `cancel=` on `stream`, `resume` or `graph.run` ends the run `cancelled` before its next call, for good; `stream(hand_back=)` stops it to go on later, also when `cancel` is set too. Leaving a stream's loop stops the calls too, once the stream is closed (`async with contextlib.aclosing(run.stream()) as events:`).
