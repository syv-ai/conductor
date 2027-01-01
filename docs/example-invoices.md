# Approve invoices over HTTP

People in a company send in invoices. The small ones are paid right away. For a large one, a manager decides, maybe a week later.

On this page you build the web API for that, from the first line to the last. It's one file, `app.py`, and it has four routes:

| Route | Who uses it | What it does |
|---|---|---|
| `POST /invoices` | everyone | Sends in an invoice |
| `GET /invoices/{run_id}` | the one who sent it, and managers | Says how it's going |
| `GET /to-approve` | managers | Lists what waits for an answer |
| `POST /invoices/{run_id}/answers` | managers | Answers |

```bash
uv add "syv-conductor-providers[fastapi]" uvicorn
```

!!! tip
    Put the blocks on this page after one another in `app.py`, up to [Try it](#try-it). It runs as it is, with a pretend bank and a pretend login. The comments that start with `yours:` are where your own code goes.

## The nodes

There are two steps: somebody approves, and then the money is sent. So you need two [nodes](glossary.md#node):

```python
from dataclasses import dataclass

from conductor import Ask, ExternalError, NodeRegistry, Policy, make_graph
from pydantic import BaseModel, Field

registry = NodeRegistry()


class Invoice(BaseModel):
    supplier: str
    number: str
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
payments: dict[str, str] = {}  # yours: the bank, which knows a payment by its key


def bank_transfer(key: str, supplier: str, amount: int) -> str:
    """Pays once for each key. If the bank has seen the key before, it gives the receipt it gave then."""
    return payments.setdefault(key, f"{amount} kr. to {supplier}")


@registry.node("pay", policy=Policy(retries=3))
def pay(invoice: Invoice, approved: bool, note: str | None) -> str:
    """Pays an approved invoice."""
    if not approved:
        return f"Not paid: {note or 'no reason given'}"
    try:
        receipt = bank_transfer(f"{invoice.supplier}/{invoice.number}", invoice.supplier, invoice.amount)
    except ConnectionError as error:
        raise ExternalError("The bank did not answer.") from error
    return f"Paid {receipt}"
```

If the bank doesn't answer, `pay` is called again, up to three times.

But what if the bank did pay, and only its answer got lost? That's what the key is for. It's made from the supplier and the number of the invoice, so the second call pays nothing new.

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
from typing import Annotated

from fastapi import Depends, Header, HTTPException


@dataclass(frozen=True)
class Person:
    name: str
    is_manager: bool = False


PEOPLE = {"ida": Person("ida"), "eva": Person("eva"), "bo": Person("bo", is_manager=True)}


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

A manager wants a list of everything that waits. The runs are rows in a table, so ask the table which ones are waiting, and read each of them:

```python
def waiting_runs() -> list[str]:
    with closing(sqlite3.connect(DATABASE)) as connection:
        return [run_id for (run_id,) in connection.execute("SELECT id FROM runs WHERE status = 'waiting'")]


@routes.get("/to-approve", dependencies=[Depends(current_manager)])
async def to_approve() -> list[RunView]:
    """Lists the invoices that wait for a manager."""
    run_ids = await asyncio.to_thread(waiting_runs)
    return [await worker.read(run_id, allows=lambda metadata: True) for run_id in run_ids]


@routes.post("/invoices/{run_id}/answers", dependencies=[Depends(current_manager)])
async def answer(run_id: str, answers: Annotated[dict[str, object], Body(embed=True)]) -> RunView:
    """Answers the question about an invoice."""
    return await worker.answer(run_id, answers, allows=lambda metadata: True)
```

Both routes depend on `current_manager`. So Ida can send in an invoice, but she can't approve it.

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

What if Bo sends `"yes"` instead of `true`? Or somebody looks at an invoice that isn't theirs?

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

    print(client.get(f"/invoices/{sent['id']}", headers={"x-user": "eva"}).status_code)  # 404
```

Nothing ran for the wrong answer, and the question is still open. You didn't write any code for that: conductor checks the answer, and `RefusalRoute` turns the refusal into a 422.

And Eva gets a 404, as if the invoice wasn't there.

## Make it yours

- **Your own database.** Do you want the runs in Postgres, next to your other tables? [Write a store](runs-in-your-database.md), a class with six methods.
- **More servers.** You can start as many as you like on one store. See [Many workers](many-workers.md).
- **A page that updates by itself.** `run_router` has a route that streams what happens in a run. See [Following a run](serving-runs.md#following-a-run).
- **Who approved it?** The metadata is written once, when the invoice is sent in. So if you need to know who answered, write it in a table of yours in the route `answer`.

## Recap

- The rule for who must approve is one `if`, in a normal function.
- `raise Ask(...)` stops the run, and the return type is the form the manager fills in.
- The worker keeps every run in a database, so an answer can come after a restart.
- Your own routes call the worker, and your own dependencies say who may do what.
- The payment has a key, so it's made once.
