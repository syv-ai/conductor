# What the host gives the run

Your [node](glossary.md#node) needs to know who is running the graph. Or it needs a database, or an HTTP client.

Those things don't belong in the graph. They come from the [host](glossary.md#host), the app that runs it, and they are called the run's [context](glossary.md#context).

## Take the context

The host makes a class for it, and names it on the registry. Your node takes it as its first parameter, typed `Context[...]`:

```python
from dataclasses import dataclass

from conductor import Context, Graph, NodeRegistry, make_graph


@dataclass(frozen=True)
class Caller:
    name: str


@dataclass(frozen=True)
class HostContext:
    caller: Caller


registry = NodeRegistry(context_type=HostContext)


@registry.node("sign")
def sign(ctx: Context[HostContext], text: str) -> str:
    """Signs a text with the name of the person running it."""
    return f"{text}, {ctx.caller.name}"


ida = HostContext(caller=Caller("Ida"))
run = Graph.compile(make_graph(sign), registry).run_sync({"text": "Done"}, context=ida)
print(run.outputs)  # {'result': 'Done, Ida'}
```

`ctx` isn't an input. Nobody sees it in an editor, and no edge can reach it. The host passes it with `context=`.

In a test, you pass it yourself:

```python
print(sign(ida, "Done"))  # Done, Ida
```

The context is never saved with the run. So the host passes it again each time it goes on with one: in `run.resume`, `run.stream` and `run.again`.

If it's of another class, your type checker says so, and the run refuses it with [`invalid_context`](problems.md#invalid_context).

!!! warning
    When conductor [reuses](glossary.md#reuse) an earlier result, it doesn't look at the context. So if Ida ran the graph, and Bo runs it again with `run.again`, Bo gets `'Done, Ida'`.

    Does the result depend on who is asking? Then take that as an input. Or say `Policy(reuse_when_inputs_match=False)`, and the node is called on every run.

## Nodes for any host

If your nodes are for others, you don't know the host's class.

So don't name it. Write a `Protocol` with only what you need:

```python
from typing import Protocol


class HasCaller(Protocol):
    @property
    def caller(self) -> Caller: ...


@registry.node("greet_caller", title="Greet the caller")
def greet_caller(ctx: Context[HasCaller]) -> str:
    """Greets the person running it."""
    return f"Hello {ctx.caller.name}"


print(Graph.compile(make_graph(greet_caller), registry).run_sync(context=ida).outputs)  # {'result': 'Hello Ida'}
```

Any host whose class has a `caller` can use this node. If a class doesn't, compiling the graph gives the problem [`context_does_not_fit_missing_member`](problems.md#context_does_not_fit_missing_member).

!!! tip
    Write each member as a read-only property, like here. With a plain attribute, your type checker says that a frozen dataclass doesn't fit the `Protocol`.

!!! note
    A `Protocol` helps with reuse too. `sign` names `HostContext`, so the class is part of the node's code. If the host adds a field to it, a run made from an earlier one calls `sign` again, and a question waiting on such a node gets a new id. `greet_caller` doesn't notice.

The rules are in `python -m conductor.about context`.

## Calling an async client

Is your client async? Write the node as an `async def`, and await it:

```python
import asyncio


class Translator:
    async def translate(self, page: str) -> str:
        return page.upper()  # stands in for a call of your async client


@dataclass(frozen=True)
class Services:
    translator: Translator


translating = NodeRegistry(context_type=Services)


@translating.node("translate-page")
async def translate_page(ctx: Context[Services], page: str) -> str:
    """Translates a page."""
    return await ctx.translator.translate(page)


graph = Graph.compile(make_graph(translate_page), translating)


async def app() -> None:
    services = Services(Translator())
    run = await graph.run({"page": "hello"}, context=services)
    print(run.outputs)  # {'result': 'HELLO'}
    print(await translate_page(services, "hello"))  # HELLO


asyncio.run(app())
```

The last line in `app` is the node's unit test.

Everything else is the same. An `async def` node has the same `Policy`, and can [ask a person](nodes-asking.md) or return `SKIPPED`. You can mix `def` and `async def` nodes in one graph.

Conductor will:

- Call an `async def` node on the event loop you're on. So it can use a client your app made when it started.
- Call a `def` node in a thread, so it doesn't block the loop.

!!! warning
    In an `async def`, await everything that waits. `time.sleep` or `requests.get` stops the whole loop, and every other request your server is answering. If your node has to block, write it as a normal `def`.

### In a script or a test

`run_sync` works too:

```python
print(graph.run_sync({"page": "hello"}, context=Services(Translator())).outputs)  # {'result': 'HELLO'}
```

Conductor makes an event loop for that one call.

!!! note
    That has some effects:

    - **An async client belongs to one loop.** An `httpx.AsyncClient` can't move to another loop once it has made a call. To use one client in several runs, await them all on the same loop.
    - **The `def` nodes in such a graph run in another thread.** A `sqlite3` connection in the context only works in the thread that made it. Open it in the node instead, or with `check_same_thread=False`.
    - **A context variable that such a `def` node sets** doesn't reach your code after `run_sync`.

    In a graph with only `def` nodes, `run_sync` calls them in your own thread. But a node with an `attempt_timeout`, or a `concurrency` above 1, always runs in another one.

### Several at once

A loop over 100 pages translates one page at a time, also with `async def`. To do eight at once, use `Policy(concurrency=8)`. See [several calls at once](nodes-series.md#several-calls-at-once).

### When it's stopped

An `async def` node can be stopped in the middle. That happens when the run is cancelled, when the call takes longer than its [`attempt_timeout`](nodes-errors.md#give-up-on-a-slow-call), or when you leave the stream.

Python then raises `asyncio.CancelledError` where your node awaits. Clean up in a `finally`, or with `async with`. The run waits up to 5 seconds for that.

!!! warning
    The `timeout` of the run doesn't stop a call that is going on. It only starts no new ones. So a call that hangs holds up the whole run.

    Give the node an `attempt_timeout`, or put `async with asyncio.timeout(30):` around what you await.

!!! tip
    Do you use an `asyncio.TaskGroup`? It wraps exceptions in an `ExceptionGroup`, so an `ExternalError` in it isn't retried. Catch the group and raise the error inside it, or use `asyncio.gather`, which doesn't wrap it.

## Saying how far a node has got

Reading a long document takes time. Tell the host which page you're on, with `emit`.

Name the type of what you send on the registry, and call `emit` in the node:

```python
from conductor import Run, emit
from conductor.events import NodeEmitted


@dataclass
class PageRead:
    page: int
    of: int


reading = NodeRegistry(event_type=PageRead)


@reading.node("read_pages")
def read_pages(document: str) -> int:
    """Reads a document, a page at a time."""
    pages = document.split("|")
    for number, _ in enumerate(pages, 1):
        emit(PageRead(page=number, of=len(pages)))
    return len(pages)


async def show_progress() -> None:
    run = Run(Graph.compile(make_graph(read_pages), reading), {"document": "a|b"})
    async for event in run.stream():
        if isinstance(event, NodeEmitted):
            print(event.event)
    # PageRead(page=1, of=2)
    # PageRead(page=2, of=2)


asyncio.run(show_progress())
```

The host gets each value as a `NodeEmitted` [event](glossary.md#event) while the node is still working.

In a unit test, collect them with `emitted`:

```python
from conductor.testing import emitted

with emitted(reading) as events:
    read_pages("a|b|c")
print(len(events))  # 3
```

If nobody is listening, the values are dropped. That's fine: your node doesn't have to know.

!!! tip
    Emit when something worth telling has happened, such as a page that's read. Not for every token: when runs are [served over HTTP](serving-runs.md), each value is a row in your database.

!!! note
    - A `NodeEmitted` says which call it came from. It comes after the node's `NodeStart`, and before the call's result.
    - A value of another type than the registry's `event_type` fails the call, with [`invalid_event`](problems.md#invalid_event), also when nobody listens. If the registry has no `event_type`, the values are dropped, and the `conductor` logger says so once.
    - A result that is [reused](glossary.md#reuse) emits nothing, because the node isn't called. Read the result in `run.results`.
    - Emit from the thread your node is called in, or with `asyncio.to_thread`. In a `threading.Thread` or a `ThreadPoolExecutor` of your own, the values are dropped.

    The rules are in `python -m conductor.about events`.

## A node that runs graphs

An agent is a model that calls tools. What if each tool is a whole graph?

!!! tip
    Do you use Pydantic AI? Then it's already made. See [A model in your graph](model-in-a-graph.md). Read on if you want to build it yourself.

First, compile the graphs the agent may use. Do it once, outside the node:

```python
import threading
from collections.abc import Callable
from dataclasses import field
from typing import Any


@dataclass(frozen=True)
class Session:
    model: Callable[[list[dict[str, Any]]], dict[str, Any]]
    cancel: threading.Event = field(default_factory=threading.Event)


agents = NodeRegistry(context_type=Session)


@agents.node("count_words")
def count_words(text: str) -> int:
    """Counts the words in a text."""
    return len(text.split())


TOOLS = {"count_words": Graph.compile(make_graph(count_words), agents)}
assert all(tool.is_runnable and not tool.asks for tool in TOOLS.values())
```

The context has the model to talk to, and an event that cancels the run.

The `assert` checks that each graph can run, and never asks a person. Inside the agent's call, nobody could answer.

Now the agent. It runs a graph the same way a host does:

```python
from typing import Annotated, Literal

from conductor import InvalidCallError, Param


def tool_spec(name: str, graph: Graph[Session]) -> dict[str, Any]:
    return {"name": name, "parameters": graph.schemas.inputs_schema()}


@agents.node("agent")
def agent(ctx: Context[Session], question: str, tools: Annotated[list[Literal["count_words"]], Param(constant_only=True)]) -> str:
    """Answers a question with graphs as its tools."""
    messages: list[dict[str, Any]] = [
        {"role": "tools", "content": [tool_spec(name, TOOLS[name]) for name in tools]},
        {"role": "user", "content": question},
    ]
    while "tool" in (reply := ctx.model(messages)):
        try:
            run = TOOLS[reply["tool"]].run_sync(reply["arguments"], context=ctx, cancel=ctx.cancel, timeout=30)
        except InvalidCallError as error:
            result: object = {"problems": [problem.model_dump(mode="json") for problem in error.problems]}
        else:
            result = run.outputs if run.cause is None else {"problem": run.cause.model_dump(mode="json")}
        messages.append({"role": "tool", "content": result})
    return str(reply["answer"])
```

The model always gets told what happened, so it can try again:

- If it gives wrong arguments, `run_sync` raises `InvalidCallError`, with every problem.
- If the run ended early, `run.cause` says why.
- If all went well, `run.outputs` has the result.

Let's try it with a model that follows a script. It gets the name of the argument wrong the first time:

```python
def scripted(messages: list[dict[str, Any]]) -> dict[str, Any]:
    last = messages[-1]
    if last["role"] == "user":
        return {"tool": "count_words", "arguments": {"words": last["content"]}}
    if "problems" in last["content"]:
        print([problem["type"] for problem in last["content"]["problems"]])  # ['unknown_graph_input', 'missing_input']
        return {"tool": "count_words", "arguments": {"text": messages[1]["content"]}}
    return {"answer": f"It has {last['content']['result']} words."}


answering = Graph.compile(make_graph(agent, constants={"agent.tools": ["count_words"]}), agents)
session = Session(scripted)
print(answering.run_sync({"question": "How many words is this?"}, context=session, cancel=session.cancel).outputs)  # {'result': 'It has 5 words.'}
```

The outer run and the inner runs have the same `cancel`. So when the host sets it, both stop.

!!! tip
    `graph.schemas.inputs_schema()` is made for a model's tools. It's one JSON schema for all the inputs, and it has the titles and descriptions of the choices in its texts. It also says that a table may be a list of rows, which a model writes much more easily than columns.

    Don't put it together yourself from each input's `json_schema`. Each of those is a document of its own, so a `$ref` inside it points nowhere when you move it into another.

The rules, and what reuse does with the inner graph, are in `python -m conductor.about retries-and-timeouts`, under "A node that runs a graph".

## Recap

- `ctx: Context[...]` as the first parameter gives your node what the host passed with `context=`.
- For other people's hosts, name a `Protocol` with only what you need.
- An `async def` node can await an async client.
- `emit(...)` tells the host how far you've got.
- A node can run a graph, the same way a host does.

Next: [New versions, and tests](nodes-versions.md).
