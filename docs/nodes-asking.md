# Ask a person

Some things a person has to decide. Should we pay this bill? Who takes this ticket?

Your [node](glossary.md#node) can stop and ask. The [run](glossary.md#run) waits for the answer, for a minute or for a week, and then goes on.

## Ask a question

Raise `Ask` with the question, and say `asks=True` on the node:

```python
from conductor import Ask, Graph, NodeRegistry, make_graph

registry = NodeRegistry()


@registry.node("approve", asks=True)
def approve(amount: int) -> bool:
    """Asks a person to approve an amount."""
    raise Ask(f"Approve {amount} kr.?")


run = Graph.compile(make_graph(approve), registry).run_sync({"amount": 5000})
print(run.status)             # waiting
print(run.waiting[0].prompt)  # Approve 5000 kr.?
```

The run isn't done. It's waiting, and `run.waiting` has what it waits for.

Give it an answer, and go on:

```python
run = run.answer(run.waiting[0], True).resume_sync()
print(run.status, run.outputs)  # complete {'result': True}
```

The answer is now the node's output, as if your function had returned it. Conductor doesn't call the function again for that question.

!!! note
    `asks=True` tells the host, before any run, which graphs may stop for a person. If you forget it, `@node` refuses a function that raises `Ask`. If the `Ask` comes from another function that yours calls, the call fails instead. Both are [`ask_not_declared`](problems.md#ask_not_declared).

!!! warning
    A run never changes, so `run.answer(...)` and `resume_sync()` give you a new one. Keep the run they return.

## The return type says what to ask for

`approve` returns a `bool`, so the person gets a yes or a no. You didn't have to say that twice.

| Your node returns | The person gives |
|---|---|
| `str` | a text |
| `bool` | yes or no |
| `Color`, an enum | one of its members |
| `Annotated[str, Param(choices=["ida", "bo"])]` | one of those values |
| `Annotated[str, Param(suggestions=["ida", "bo"])]` | one of those values, or any other text |
| `Series[str]` | several texts |
| a dataclass | a form, with one question per field |

An editor can see all this before any run, with `describe()`.

The rules for each type are in `python -m conductor.about asking-a-person`.

## Offer choices from the run

Sometimes you don't know the choices when you write the node. A team changes from week to week.

Then take the choices as an input, and give them to `Ask`:

```python
@registry.node("pick", asks=True)
def pick(ticket: str, team: list[str]) -> str:
    """Asks a person which member of a team takes a ticket."""
    raise Ask(f"Who takes {ticket}?", choices=team, default=team[0])


run = Graph.compile(make_graph(pick), registry).run_sync({"ticket": "T-1", "team": ["ida", "al"]})
question = run.waiting[0].questions[0]
print(question.json_schema)  # {'enum': ['ida', 'al'], 'type': 'string'}
print(question.default)      # ida
```

`default` is the answer you propose.

Each choice is a value, or a [`Choice`](nodes-inputs.md#let-people-choose) with a title and a description.

## Suggest answers

With `suggestions`, the person picks one or writes their own. That's how an agent asks: it has a few ideas, and the person may have a better one.

```python
from pydantic import BaseModel

from conductor import Choice


class Option(BaseModel):
    label: str
    why: str


@registry.node("ask_person", asks=True)
def ask_person(question: str, options: list[Option]) -> str:
    """Asks a person an agent's question, with the agent's ideas for an answer."""
    raise Ask(question, suggestions=[Choice(option.label, option.label, option.why) for option in options])


run = Graph.compile(make_graph(ask_person), registry).run_sync(
    {"question": "Which database?", "options": [{"label": "Postgres", "why": "One server, SQL"}]}
)
print(run.waiting[0].questions[0].suggestions)  # (Choice(id='Postgres', title='Postgres', description='One server, SQL'),)
print(run.answer(run.waiting[0], "DuckDB").resume_sync().outputs)  # {'result': 'DuckDB'}
```

Each suggestion has to be a value the return type takes. An empty list means there are none.

!!! note
    `-> Literal["Postgres", "SQLite"] | str` takes the same answers as `str`, but suggests nothing. Use `Param(suggestions=[...])` or `Ask(..., suggestions=[...])`.

## Ask for several things

Return a dataclass, and the person gets a form. Each field is a question, and a `Param` gives it choices or a widget, as it does for an input:

```python
from dataclasses import dataclass
from typing import Annotated

from conductor import Param
from conductor.widgets import Textarea


@dataclass
class Review:
    approved: bool
    owner: Annotated[str, Param(choices=[Choice("ida", "Ida B."), Choice("bo", "Bo K.")])]
    note: Annotated[str | None, Param(widget=Textarea())] = None


@registry.node("review", asks=True)
def review(proposal: str) -> Review:
    """Asks a person to review a proposal."""
    raise Ask(f"Review: {proposal}")


graph = Graph.compile(make_graph(review), registry)
run = graph.run_sync({"proposal": "Move the server"})
print([question.name for question in run.waiting[0].questions])  # ['approved', 'owner', 'note']

answered = run.answer(run.waiting[0], {"approved": True, "owner": "ida"}).resume_sync()
print(answered.outputs)  # {'approved': True, 'owner': 'ida', 'note': None}
```

`note` has a default, so the answer can leave it out.

!!! note
    A form has several questions. So in `Ask`, you give `choices`, `suggestions` and `default` by field, for example `default={"owner": "ida"}`. Name only the fields you need.

## Answer it next week

People don't always answer right away. Save the run as JSON, and read it back when the answer comes, even in another process:

```python
from conductor import Run

stored = run.to_json()  # put this in your database

later = Run.from_json(stored, graph)  # the same graph, compiled again
later = later.answer(later.waiting[0], {"approved": True, "owner": "bo"}).resume_sync()
print(later.outputs)  # {'approved': True, 'owner': 'bo', 'note': None}
```

!!! tip
    If you serve your runs over HTTP, conductor can keep them for you. See [Serving runs over HTTP](serving-runs.md).

## When the answer is wrong

An answer that doesn't fit is refused before anything runs. You get every mistake at once, so you can show each one at its field:

```python
from conductor import InvalidCallError

try:
    run.answer(run.waiting[0], {"approved": "yes", "owner": "al", "colour": "red"})
except InvalidCallError as refused:
    for problem in refused.problems:
        print(problem.msg)
    # That isn't a valid answer to 'approved': Input should be a valid boolean.
    # That isn't a valid answer to 'owner': the value is not "ida" or "bo".
    # The call asks no question 'colour'. Use the name of a question it asks, or remove 'colour' from the answer.
```

There are three kinds of [problem](glossary.md#problem) here:

- [`invalid_answer_to_question`](problems.md#invalid_answer_to_question): the value is wrong. `ctx.errors` says how, with types such as `bool_type` or `not_a_choice`.
- [`missing_answer`](problems.md#missing_answer): a question has no answer.
- [`unknown_question`](problems.md#unknown_question): there is no question with that name.

## Ask a follow-up

You want a reason, but only when the answer is no.

Write one model for each answer, and return one or the other:

```python
from typing import Literal

from pydantic import Field


class Approve(BaseModel):
    decision: Literal["approve"]


class Reject(BaseModel):
    decision: Literal["reject"]
    reason: Annotated[str, Param(title="Why not?", widget=Textarea())]


@registry.node("decide", asks=True)
def decide(proposal: str) -> Annotated[Approve | Reject, Field(discriminator="decision")]:
    """Asks a person to approve a proposal, or to say why not."""
    raise Ask(f"Approve {proposal}?")


run = Graph.compile(make_graph(decide), registry).run_sync({"proposal": "the new server"})
print(run.answer(run.waiting[0], {"decision": "reject", "reason": "Too dear"}).resume_sync().outputs)
# {'result': Reject(decision='reject', reason='Too dear')}
```

The person picks "Approve" or "Reject", and only "Reject" asks for more. A rejection without a reason is refused.

If you write the editor, this is what you draw it from:

```python
for reply in run.waiting[0].questions[0].one_of or ():
    print(reply.title, [(field.name, field.title) for field in reply.fields or ()])
# Approve [('decision', None)]
# Reject [('decision', None), ('reason', 'Why not?')]
```

Each model in `one_of` has `fields`, and each field is described like any question. So the code that draws a question can draw these too.

- Show `one_of` as a pick, and then the fields of the one that's picked.
- A required field with only one choice, like `decision`, has nothing to ask. Fill it in and don't show it. It's required here even if your model gives it a default, because it says which model the answer is.
- The title of each model is its class's name. To change it, put `@host_type("reject", title="Turn it down")` above the class.
- A field can be a union of models too. That's a follow-up to a follow-up.

!!! warning
    Each model in `one_of` also has a `name`, to tell it from the others. Don't store it: it may change when another class with the same name joins the type. Store the answer, which has `decision` in it.

!!! tip
    An input whose type is a model has `fields` in the same way. So the same code can draw a form for it.

Does each answer lead to different nodes? Then use [branches](nodes-branches.md): a dataclass where each field defaults to `SKIPPED`. The person answers one, and the graph goes that way.

## Ask for a file

Your app stores the file, and the answer says which one it is. So return a model with what your app knows about a file, and give it a `FileUpload`:

```python
from conductor.widgets import FileUpload


class Upload(BaseModel):
    id: str
    name: str
    media_type: str


@registry.node("contract", asks=True)
def contract(case: str) -> Annotated[Upload, Param(title="Contract", widget=FileUpload(accept=(".pdf",), max_size_mb=20))]:
    """Asks a person for the contract of a case."""
    raise Ask(f"Upload the contract for {case}")


run = Graph.compile(make_graph(contract), registry).run_sync({"case": "C-7"})
print(run.waiting[0].questions[0].widget)  # {'type': 'file-upload', 'accept': ['.pdf'], 'max_size_mb': 20.0}

answer = {"id": "f-81", "name": "contract.pdf", "media_type": "application/pdf"}
print(run.answer(run.waiting[0], answer).resume_sync().outputs)  # {'result': Upload(id='f-81', name='contract.pdf', media_type='application/pdf')}
```

This is how it goes:

1. The editor uploads the file to an address in your app, and gets an id back.
2. It answers with that id.
3. The next node reads the file by its id, for example with a client from the [context](nodes-context.md).

For several files, return `Series[Annotated[Upload, ...]]`.

!!! warning
    `accept` and `max_size_mb` are only for the editor. Conductor never looks at the file. So check its type and size in your app, where it's uploaded.

!!! warning
    Don't ask for a `Path`. It's any text the person sends, so a node that opens it can be made to read any file on your server. Only use it in a program that runs on the person's own computer.

If the file is small, you can return `bytes`. It's sent as base64, which takes a third more room in the saved run.

## Use the answer in another node

The answer is always the output of the node that asked. So when another node needs it, connect them.

The node doesn't have to ask every time. This one approves small bills by itself:

```python
from typing import TypedDict


class Bill(TypedDict):
    number: str
    amount: int


@registry.node("approval", asks=True)
def approval(bill: Bill) -> bool:
    """Approves a small bill, and asks a person about a large one."""
    if bill["amount"] <= 500:
        return True
    raise Ask(f"Pay {bill['number']}, {bill['amount']} kr.?")


@registry.node("pay")
def pay(bill: Bill, ok: bool) -> str:
    """Pays a bill that is approved, and holds the rest."""
    return f"{'paid' if ok else 'held'} {bill['number']}"


approve_and_pay = make_graph(approval, pay, edges=[("approval.result", "pay.ok")], inputs={"bill": ["approval.bill", "pay.bill"]})
graph = Graph.compile(approve_and_pay, registry)
print(graph.run_sync({"bill": {"number": "B-1", "amount": 100}}).outputs)  # {'result': 'paid B-1'}

run = graph.run_sync({"bill": {"number": "B-2", "amount": 900}})
print(run.status)  # waiting
print(run.answer(run.waiting[0], False).resume_sync().outputs)  # {'result': 'held B-2'}
```

Both nodes need the bill, so `inputs={"bill": [...]}` gives both of them the same input of the graph.

`pay` knows nothing about people or questions. It's called once, with a real `bool`, so `pay(bill, ok=True)` is its unit test.

!!! tip
    Do you want to offer the two as one node? Make the graph a node: `registry.subgraph("approve_and_pay", approve_and_pay, description="...")`. See [A graph inside a graph](subgraphs.md).

## Things to know

- `Ask` is a `BaseException`, and not an `Exception`. So an `except Exception` in your node doesn't catch it by mistake.
- If the question isn't a text, or the choices, the suggestions or the default don't fit the return type, the node fails with one [`invalid_ask`](problems.md#invalid_ask) that lists every mistake.
- A person can also say no to the question itself, with `run.decline(...)`. Then the run [ends there](glossary.md#answer-and-decline).

## Recap

- `raise Ask("...")` in a node with `asks=True` stops the run and asks.
- The return type says what the person can answer.
- `run.answer(run.waiting[0], ...)` and then `resume_sync()` goes on.
- The run can be saved while it waits, and answered much later.
- The answer is the node's output, so connect it to the node that needs it.

Next: [When something fails](nodes-errors.md).
