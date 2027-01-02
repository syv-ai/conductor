# A table from a pile of documents

You have a folder of receipts, and you want a table with the shop, the date and the total of each. A language model can read them. But some of them aren't receipts, and you don't want to pay for the same one twice.

On this page you write a script that:

- Calls the model once for each document, four at a time.
- Tells you how many calls it will make, before it makes them.
- Puts the answers in a table, and lists what wasn't a receipt.
- Calls the model only for the new ones when you run it again tomorrow.

```bash
uv add syv-conductor "pydantic-ai-slim[anthropic]"
```

[Pydantic AI](https://pydantic.dev/docs/ai/) calls the model here. Any other client works too, since the call is a line in a function of yours.

!!! tip
    Put the blocks on this page after one another in a file, and it runs, without an API key. A scripted model stands in for a real one. The comments that start with `yours:` are where your own code goes.

## What the model fills in

Say what you want from each document, as a class. And say what to do when it isn't there:

```python
from datetime import date

from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel


class Receipt(BaseModel):
    shop: str
    bought: date
    total: float


class NotAReceipt(BaseModel):
    """The document isn't a receipt."""

    what_it_is: str


read_by_model: list[str] = []  # so we can count the calls


def scripted(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """In place of a real model: reads a text such as ``Bakery, 2026-03-02, 48.50``."""
    [text] = [str(part.content) for part in messages[0].parts if isinstance(part, UserPromptPart)]
    read_by_model.append(text)
    if text.count(",") != 2:
        return ModelResponse([ToolCallPart("final_result_NotAReceipt", {"what_it_is": text})])
    shop, bought, total = text.split(", ")
    return ModelResponse([ToolCallPart("final_result_Receipt", {"shop": shop, "bought": bought, "total": total})])


reader: Agent[None, Receipt | NotAReceipt] = Agent(
    FunctionModel(scripted),  # yours: "anthropic:claude-sonnet-5-6"
    output_type=[Receipt, NotAReceipt],
    instructions="Read the receipt. The total is what was paid, with VAT.",
)
```

`output_type` gives the model two ways to answer. If you leave out `NotAReceipt`, the model has to make up a shop and a total for a holiday photo. And then they end up in your table.

## One document at a time

Now the [nodes](glossary.md#node). The first takes all the documents, and hands them on one by one:

```python
from dataclasses import dataclass
from typing import TypedDict

import polars as pl
from conductor import NodeRegistry, Policy, Series, Table, make_graph
from pydantic_ai.capabilities import TRANSIENT_MODEL_ERRORS

registry = NodeRegistry()


class Document(BaseModel):
    name: str
    text: str


@registry.node("documents", policy=Policy(costs_nothing=True))
def documents(batch: list[Document]) -> Series[Document]:
    """The documents, one at a time."""
    return batch
```

It returns a [`Series`](glossary.md#series), so the next node runs once for each document. That node calls the model:

```python
class Row(TypedDict):
    file: str
    shop: str
    bought: date
    total: float


@dataclass
class Reading:
    receipt: Row | None = None
    something_else: str | None = None


@registry.node(
    "read-receipt",
    policy=Policy(concurrency=4, retries=2, retry_on=TRANSIENT_MODEL_ERRORS, attempt_timeout=60, on_failure="skip"),
)
async def read_receipt(document: Document) -> Reading:
    """Reads a receipt with a language model."""
    answer = (await reader.run(document.text)).output
    if isinstance(answer, NotAReceipt):
        return Reading(something_else=f"{document.name}: {answer.what_it_is}")
    return Reading(receipt=Row(file=document.name, shop=answer.shop, bought=answer.bought, total=answer.total))
```

The function reads one document, and knows nothing about the others.

`Reading` is a dataclass, so each of its fields is an [output](glossary.md#input-and-output) of the node: `receipt` and `something_else`. One of them is `None`.

The [`Policy`](glossary.md#policy) says the rest:

- `concurrency=4`: up to four documents are read at once.
- `retries=2` and `retry_on=TRANSIENT_MODEL_ERRORS`: if the model's provider says "too many requests", has an error of its own, or can't be reached, try again, up to two times. A wrong key isn't tried again, since that fails every time. The provider's client may also try again by itself, within each of these tries. Those of OpenAI and Anthropic do, twice.
- `attempt_timeout=60`: give up on a call after a minute. That counts as a try too, so a slow document can take three minutes, and cost you each time.
- `on_failure="skip"`: if the call for one document fails in the end, go on with the others.

The last node takes all the rows, and makes the table:

```python
@registry.node("table")
def table(rows: Series[Row]) -> Table[Row]:
    """Puts the receipts in a table, with the oldest first."""
    return pl.DataFrame(sorted(rows, key=lambda row: row["bought"]))


receipts = make_graph(
    documents,
    read_receipt,
    table,
    edges=[("documents.result", "read-receipt.document"), ("read-receipt.receipt", "table.rows")],
    outputs={"receipts": "table.result", "something_else": "read-receipt.something_else"},
)
```

It takes a `Series`, so it's called once, with every row. Inside the function that's a normal list. A `None` isn't in it, so the table has only receipts.

`Table[Row]` is a `polars.DataFrame` with those four columns. Conductor checks that they are there, and that their types are right.

## Run it

```python
import asyncio
from pathlib import Path

from conductor import Graph, Run

graph = Graph.compile(receipts, registry)

folder = [  # yours: the text of each file
    {"name": "001.pdf", "text": "Bakery, 2026-03-02, 48.50"},
    {"name": "002.pdf", "text": "Hardware store, 2026-02-11, 312.00"},
    {"name": "003.jpg", "text": "A cat on a sofa"},
]


def keep(run: Run) -> None:
    """Writes the table for people, and the run for next time."""
    found = run.outputs["receipts"]
    assert isinstance(found, pl.DataFrame)  # so your type checker knows what it is
    print(found["file"].to_list(), found["total"].to_list())
    found.write_csv("receipts.csv")
    Path("receipts.json").write_text(run.to_json())


async def first_time() -> None:
    estimated = await graph.estimate({"batch": folder})
    print(estimated.nodes["read-receipt"].known)  # 3

    run = await graph.run({"batch": folder})
    keep(run)
    # ['002.pdf', '001.pdf'] [312.0, 48.5]
    print(run.outputs["something_else"])  # [None, None, '003.jpg: A cat on a sofa']
    print(run.failed_calls)  # []


asyncio.run(first_time())
```

`estimate` says that `read-receipt` has 3 calls to make. It called no model to find out. It called `documents`, which has `costs_nothing=True`. With a thousand files, you can show somebody that number, and ask if they want to go on.

Then the run made the calls. You got two rows, and a cat. And `receipts.csv` opens in a spreadsheet. 🎉

!!! warning
    Always show `run.failed_calls` next to the table. It has the documents that no call worked for. The run is `complete` even if that's all of them.

## Run it again tomorrow

The last line in `keep` saved the [run](glossary.md#run). That's what you need to not pay twice.

The next day there is one more file in the folder. Load the run, and run it again with the whole folder. Put this at the end of your file, and take out the line `asyncio.run(first_time())`, so you can see that nothing is left from yesterday but the saved run:

```python
async def next_day() -> None:
    read_by_model.clear()
    folder.append({"name": "004.pdf", "text": "Train tickets, 2026-03-09, 129.00"})

    yesterday = Run.from_json(Path("receipts.json").read_text(), graph)
    run = await yesterday.again({"batch": folder})
    print(read_by_model)  # ['Train tickets, 2026-03-09, 129.00']
    keep(run)
    # ['002.pdf', '001.pdf', '004.pdf'] [312.0, 48.5, 129.0]


asyncio.run(next_day())
```

There are four documents, and the model was called for one of them.

Conductor [reuses](glossary.md#reuse) a call that gets the same input as last time. That goes for the cat too, since "this isn't a receipt" is an answer like any other. Only a call that failed is made again, in case it works now.

`keep` saves the new run over the old one. So the day after starts from today, and the train tickets aren't read again either.

!!! note
    If you change the code of `read_receipt`, every document is read again. That includes the code it uses, such as the instructions of `reader`. The old answers came from the old code.

    A docstring doesn't count, not even the one on `NotAReceipt`, which the model reads. If you change that, name the node: `yesterday.again({"batch": folder}, forget=["read-receipt"])`.

    If you change what it returns, such as a new column in `Row`, or the graph itself, the saved run can't be read any more. Then `Run.from_json` raises an `InvalidCallError`, and you start again with `graph.run`.

## Make it yours

- **More from the model.** Keep an eye on what it costs, give it tools, or let it ask a person. See [A model in your graph](model-in-a-graph.md).
- **Real files.** Read them in a node, or before you start the run. If they are large, pass their ids around, and let `read_receipt` open them. Then give a file that changes a new id, or its old answer is used again. See [Large values](nodes-types.md#large-values).
- **Somebody checks the result.** Let a node [ask a person](nodes-asking.md) about a receipt with a total over 5000.
- **Show how far it is.** `run.stream()` gives you an event for each call that is done. See [How it works](OVERVIEW.md).
- **From a web page.** To start it with an upload, and keep the runs in a database, see [Serving runs over HTTP](serving-runs.md).

## Recap

- Write the function for one document. Return a `Series` from the node before it, and it runs for all of them.
- The `Policy` says how many at once, what to try again, and what to do with a document that can't be read.
- Give the model a way to say "this isn't one", and return that as an answer.
- `estimate` counts the calls before you pay for them.
- Save the run, and `again` only calls the model for what is new, or failed.
