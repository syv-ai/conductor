# Approve invoices over HTTP

People in a company send in invoices. The small ones are paid right away. For a large one, a manager decides, maybe a week later.

On this page you build the web API for that, from the first line to the last. It's one file, `app.py`, and it has six routes:

| Route | Who uses it | What it does |
|---|---|---|
| `POST /invoices` | everyone | Sends in an invoice |
| `GET /invoices/{run_id}` | the one who sent it, and managers | Says how it's going |
| `GET /to-approve` | managers | Lists what waits for an answer |
| `POST /invoices/{run_id}/answers` | managers, but not for their own invoice | Answers |
| `GET /failed` | managers | Lists what went wrong |
| `POST /invoices/{run_id}/retry` | managers | Tries again |

```bash
uv add "syv-conductor-providers[fastapi]" uvicorn
```

!!! tip
    Put the blocks on this page after one another in `app.py`, up to [Try it](#try-it). It runs as it is, with a pretend bank and a pretend login. The comments that start with `yours:` are where your own code goes.

## The nodes

There are two steps: somebody approves, and then the money is sent. So you need two [nodes](glossary.md#node):

```python
from dataclasses import dataclass
from typing import Annotated

from conductor import Ask, ExternalError, NodeError, NodeRegistry, Policy, make_graph
from pydantic import BaseModel, Field, StringConstraints

registry = NodeRegistry()

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Invoice(BaseModel):
    supplier: Name
    number: Name
    amount: int = Field(gt=0)


@dataclass
class Decision:
    approved: bool
    note: str | None = None


@registry.node("approve", asks=True)
def approve(invoice: Invoice) -> Decision:
    """Approves a small invoice, and asks a manager about a large one."""
    if invoice.amount < 1000:
        return Decision(approved=True)
    raise Ask(f"Pay {invoice.supplier} {invoice.amount} kr.?")
```

For an invoice under 1000, `approve` returns an answer itself. For any other, `raise Ask(...)` stops and asks.

`Decision` is what the manager fills in: a yes or a no, and a note if they want to write one.

Now the node that pays:

```python
import json

payments: dict[str, int] = {}  # yours: the bank, which knows a payment by its key


def bank_transfer(key: str, supplier: str, amount: int) -> str:
    """Pays once for each key. If the bank has seen the key before, it only gives the receipt again."""
    if payments.setdefault(key, amount) != amount:
        raise ValueError("This key was used for another amount.")
    return f"{amount} kr. to {supplier}"


@registry.node("pay", policy=Policy(retries=3))
def pay(invoice: Invoice, approved: bool, note: str | None) -> str:
    """Pays an approved invoice."""
    if not approved:
        return f"Not paid: {note or 'no reason given'}"
    key = json.dumps([invoice.supplier.casefold(), invoice.number.casefold()])
    try:
        receipt = bank_transfer(key, invoice.supplier, invoice.amount)
    except ConnectionError as error:
        raise ExternalError("The bank did not answer.") from error
    except ValueError as error:
        raise NodeError("This invoice is paid already, with another amount.", type="paid_already") from error
    return f"Paid {receipt}"
```

If the bank doesn't answer, `pay` is called again, up to three times. If it still doesn't answer, the run ends as `failed`. The approval is kept, so a manager can [try again](#when-the-bank-was-down) later.

But what if the bank did pay, and only its answer got lost? That's what the key is for. It's made from the supplier and the number of the invoice, so the second call pays nothing new.

The key only knows that two invoices are the same if they are written the same way. That's why `Name` cuts the spaces around a text, and `casefold` makes the letters small. In your own app, use the supplier's id, and not a name somebody typed.

!!! warning
    Any node that sends money needs a key like this. A server can also stop in the moment between the payment and the save, and then the call is made again. See [A call that must happen once](nodes-errors.md#a-call-that-must-happen-once).

## The graph

`pay` needs the invoice, and the two things in `Decision`:

```python
invoice_graph = make_graph(
    approve,
    pay,
    edges=[("approve.approved", "pay.approved"), ("approve.note", "pay.note")],
    inputs={"invoice": ["approve.invoice", "pay.invoice"]},
)
```

`Decision` is a dataclass, so each of its fields is an output of `approve`, with its own [edge](glossary.md#edge).

The [graph](glossary.md#graph) takes one `invoice`, and both nodes get it.

## The worker

A manager may take a week to answer, and your server will restart before that. So the [runs](glossary.md#run) have to live in a database:

```python
from conductor_providers import SqliteRunStore, Worker

DATABASE = "invoices.db"
worker = Worker(SqliteRunStore(DATABASE), nodes_for=lambda metadata: registry)
```

The [store](glossary.md#store) keeps the runs in a SQLite file. The [worker](glossary.md#worker) runs them, and saves them as they go.

## Who is who

You have your own login, so here is a pretend one. It believes whatever name is in a header:

```python
from collections.abc import Callable

from fastapi import Depends, Header, HTTPException


@dataclass(frozen=True)
class Person:
    name: str
    is_manager: bool = False


PEOPLE = {"ida": Person("ida"), "eva": Person("eva"), "bo": Person("bo", is_manager=True), "al": Person("al", is_manager=True)}


def current_person(x_user: Annotated[str, Header()]) -> Person:
    if x_user not in PEOPLE:
        raise HTTPException(401, "Who are you?")
    return PEOPLE[x_user]  # yours: your login


def current_manager(person: Annotated[Person, Depends(current_person)]) -> Person:
    if not person.is_manager:
        raise HTTPException(403, "Only a manager can do that.")
    return person


def may_see(person: Annotated[Person, Depends(current_person)]) -> Callable[[dict[str, str]], bool]:
    return lambda metadata: person.is_manager or metadata["sent_by"] == person.name
```

These are normal FastAPI dependencies.

The last one is the rule for who sees which run. Each run keeps some metadata, and you'll put the sender's name in it. So managers see every invoice, and everybody else sees their own.

## The routes

```python
import asyncio
import sqlite3
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, closing

from conductor_providers import RunView
from conductor_providers.fastapi import RefusalRoute
from fastapi import APIRouter, Body, FastAPI

routes = APIRouter(route_class=RefusalRoute)


@routes.post("/invoices", status_code=202)
async def send_in(invoice: Invoice, person: Annotated[Person, Depends(current_person)]) -> RunView:
    """Sends in an invoice."""
    return await worker.create(
        invoice_graph, {"invoice": invoice}, {"sent_by": person.name}, allows=lambda metadata: True
    )


@routes.get("/invoices/{run_id}")
async def how_is_it_going(
    run_id: str, allows: Annotated[Callable[[dict[str, str]], bool], Depends(may_see)]
) -> RunView:
    """Says how an invoice is doing."""
    return await worker.read(run_id, allows=allows)
```

`worker.create` starts a run and returns at once. The run goes on in the background, so the sender doesn't wait for the bank.

What they get back is a `RunView`. It has the run's `id`, its `status`, its questions and its outputs.

### What a manager sees

A manager wants a list of everything that waits. The runs are rows in a table, and [you can read it with SQL of your own](serving-runs.md#the-sqlite-store). So ask the table which ones are waiting, and read each of them:

```python
def ids_of(status: str) -> list[str]:
    with closing(sqlite3.connect(DATABASE)) as connection:
        return [run_id for (run_id,) in connection.execute("SELECT id FROM runs WHERE status = ?", (status,))]


async def runs_that_are(status: str) -> list[RunView]:
    run_ids = await asyncio.to_thread(ids_of, status)
    return [await worker.read(run_id, allows=lambda metadata: True) for run_id in run_ids]


@routes.get("/to-approve", dependencies=[Depends(current_manager)])
async def to_approve() -> list[RunView]:
    """Lists the invoices that wait for a manager."""
    return await runs_that_are("waiting")


@routes.post("/invoices/{run_id}/answers")
async def answer(
    run_id: str,
    answers: Annotated[dict[str, object], Body(embed=True)],
    manager: Annotated[Person, Depends(current_manager)],
) -> RunView:
    """Answers the question about an invoice."""
    return await worker.answer(run_id, answers, allows=lambda metadata: metadata["sent_by"] != manager.name)
```

Both routes depend on `current_manager`. So Ida can send in an invoice, but not approve it.

And look at `allows` in the last line. Bo is a manager, and can send in invoices too. But Bo can't approve an invoice that Bo sent in. That's a 404.

### When the bank was down

A run that failed has all its work saved, so it can go on from there:

```python
@routes.get("/failed", dependencies=[Depends(current_manager)])
async def failed() -> list[RunView]:
    """Lists the invoices that something went wrong for."""
    return await runs_that_are("failed")


@routes.post("/invoices/{run_id}/retry", dependencies=[Depends(current_manager)])
async def retry(run_id: str) -> RunView:
    """Goes on with an invoice that failed."""
    return await worker.resume(run_id, allows=lambda metadata: True)
```

`worker.resume` calls only `pay` again. Nobody has to approve the invoice a second time.

Look at the run's `cause` first. If its type is `external_failed`, the bank didn't answer, so try again. If it's `paid_already`, the invoice was paid with another amount, and trying again gives the same. Somebody has to look into that one.

### Put it together

```python
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    async with worker.serving():
        yield


app = FastAPI(lifespan=lifespan)
app.include_router(routes)
```

`worker.serving()` is on for as long as the app is. In that time the worker also picks up runs that another server left behind.

That's the whole app. Start it, and open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) to click around in it:

```bash
uv run uvicorn app:app
```

## Try it

Let's use it from Python, with FastAPI's `TestClient`. This is also how you'd test it. The client needs `httpx`:

```bash
uv add --dev httpx
```

Did you click around first? Then stop the server and delete `invoices.db`, so the list has only the invoices from here.

Put this in another file, `try_it.py`, with `from app import app` at the top:

```python
import time
from typing import Any

from fastapi.testclient import TestClient


def once_it_stops(client: TestClient, run_id: str) -> dict[str, Any]:
    """Reads a run until it is done, or waits for somebody."""
    while True:
        run: dict[str, Any] = client.get(f"/invoices/{run_id}", headers={"x-user": "bo"}).json()
        if run["status"] != "running":
            return run
        time.sleep(0.05)


paper = {"supplier": "Paper & Co", "number": "17", "amount": 250}
desks = {"supplier": "Desks Ltd", "number": "B-4", "amount": 18000}

with TestClient(app) as client:
    small = client.post("/invoices", json=paper, headers={"x-user": "ida"}).json()
    large = client.post("/invoices", json=desks, headers={"x-user": "ida"}).json()

    print(once_it_stops(client, small["id"])["outputs"])  # {'result': 'Paid 250 kr. to Paper & Co'}
    print(once_it_stops(client, large["id"])["status"])   # waiting
```

Ida sent in two invoices. The paper is paid, and the desks wait for a manager.

Leaving the `with` block stopped the server. Now it's next week, and Bo is back from holiday:

```python
with TestClient(app) as client:
    [invoice] = client.get("/to-approve", headers={"x-user": "bo"}).json()
    [question] = invoice["waiting"]
    print(question["prompt"])  # Pay Desks Ltd 18000 kr.?
    print([field["name"] for field in question["questions"]])  # ['approved', 'note']

    url = f"/invoices/{invoice['id']}/answers"
    yes = {"answers": {question["id"]: {"approved": True, "note": "Nice desks"}}}

    print(client.post(url, json=yes, headers={"x-user": "ida"}).status_code)  # 403
    print(client.post(url, json=yes, headers={"x-user": "bo"}).status_code)   # 200
    print(once_it_stops(client, invoice["id"])["outputs"])  # {'result': 'Paid 18000 kr. to Desks Ltd'}
```

The run was still there, and it went on from where it stopped. 🎉

Each entry in `questions` also has a JSON schema, so a page can draw the form from it.

!!! tip
    The runs stay in `invoices.db`. To run `try_it.py` from the start again, delete that file first.

### When something is wrong

What if Bo sends `"yes"` instead of `true`? What if Bo wants to approve an invoice of Bo's own? And what if Eva looks at an invoice that isn't hers?

```python
with TestClient(app) as client:
    chairs = {"supplier": "Chairs Ltd", "number": "9", "amount": 4000}
    sent = client.post("/invoices", json=chairs, headers={"x-user": "ida"}).json()
    [question] = once_it_stops(client, sent["id"])["waiting"]

    wrong = client.post(
        f"/invoices/{sent['id']}/answers",
        json={"answers": {question["id"]: {"approved": "yes"}}},
        headers={"x-user": "bo"},
    )
    print(wrong.status_code, wrong.json()["detail"][0]["type"])  # 422 invalid_answer_to_question

    own = client.post("/invoices", json=chairs | {"number": "10"}, headers={"x-user": "bo"}).json()
    [question] = once_it_stops(client, own["id"])["waiting"]
    yes = {"answers": {question["id"]: {"approved": True}}}
    print(client.post(f"/invoices/{own['id']}/answers", json=yes, headers={"x-user": "bo"}).status_code)  # 404
    print(client.post(f"/invoices/{own['id']}/answers", json=yes, headers={"x-user": "al"}).status_code)  # 200

    print(client.get(f"/invoices/{sent['id']}", headers={"x-user": "eva"}).status_code)  # 404
```

Nothing ran for the wrong answer, and the question is still open. You didn't write any code for that: conductor checks the answer, and `RefusalRoute` turns the refusal into a 422.

Bo's own invoice needs another manager, so Al approves it. And Eva gets a 404, as if the invoice wasn't there.

## Make it yours

- **Your own database.** Do you want the runs in Postgres, next to your other tables? [Write a store](runs-in-your-database.md), a class with six methods.
- **More servers.** On one machine, you can start as many as you like on the same file. For more machines, you need a database they can all reach. See [Many workers](many-workers.md).
- **A page that updates by itself.** `run_router` has a route that streams what happens in a run. See [Following a run](serving-runs.md#following-a-run).
- **Who approved it?** The metadata is written once, when the invoice is sent in. So if you need to know who answered, write it in a table of yours in the route `answer`.

## Recap

- The rule for who must approve is one `if`, in a normal function.
- `raise Ask(...)` stops the run, and the return type is the form the manager fills in.
- The worker keeps every run in a database, so an answer can come after a restart.
- Your own routes call the worker, and your own dependencies say who may do what.
- The payment has a key, so an invoice that is sent in twice, written the same way, is paid once.
