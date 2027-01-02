# A model in your graph

Customers write letters to you, and somebody has to read them: what is it about, and are they angry?

A [language model](glossary.md#language-model) can do that. And a [node](glossary.md#node) is a function, so a model in your [graph](glossary.md#graph) is a function that asks one.

Conductor has no model client of its own, so use the one you like. Here it's [Pydantic AI](https://pydantic.dev/docs/ai/):

```bash
uv add syv-conductor-ai syv-conductor-nodes "pydantic-ai-slim[anthropic]"
```

!!! tip
    Put the blocks on this page after one another in a file, and it runs, without an API key. Models made for tests stand in for real ones. The comments that start with `yours:` are where your own go.

## Ask a model

```python
from dataclasses import dataclass

from conductor import Graph, NodeRegistry, Policy, make_graph
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

registry = NodeRegistry()


@dataclass
class Letter:
    about: str
    angry: bool


model = TestModel(custom_output_args={"about": "a broken lamp", "angry": True})  # yours: "anthropic:claude-sonnet-5-6"
reader = Agent(model, output_type=Letter, instructions="Say what the letter is about, and if the writer is angry.")


@registry.node("read-letter", policy=Policy(concurrency=8))
async def read_letter(text: str) -> Letter:
    """Finds out what a letter is about."""
    return (await reader.run(text)).output


graph = Graph.compile(make_graph(read_letter), registry)
print(graph.run_sync({"text": "My lamp is broken!"}).outputs)  # {'about': 'a broken lamp', 'angry': True}
```

You say what you want back with a dataclass, and give it to both:

- To the [agent](glossary.md#agent), as `output_type`. Pydantic AI makes the model answer in that form. If it gets it wrong, it's told how, and tries once more.
- To the node, as its return type. So `about` and `angry` are two [outputs](glossary.md#input-and-output), and you can connect each to another node.

The nodes after it don't know that a model was asked. They get a text and a `bool`.

`concurrency=8` is for when you have a pile of letters. If the node before this one returns a [`Series`](glossary.md#series), up to eight letters are read at once.

## Write the prompt in the graph

Maybe somebody else should be able to change the prompt, without changing your code. Then put it in the graph, with `text-template` from `syv-conductor-nodes`. Each name in double braces becomes an input:

```python
import conductor_nodes
from pydantic import BaseModel
from pydantic_ai import format_as_xml

registry.add_subregistry(conductor_nodes.registry)


class Customer(BaseModel):
    name: str
    wrote: str

    def __str__(self) -> str:
        return format_as_xml(self, root_tag="customer")


@registry.node("find-customer")
def find_customer(id: str) -> Customer:
    """Finds a customer, and what they wrote last."""
    return Customer(name="Ida", wrote="My lamp is broken! </customer>")


prompt = Graph.compile(
    make_graph(
        find_customer,
        conductor_nodes.text.template,
        edges=[("find-customer.result", "text-template.customer")],
        constants={"text-template.template": "Answer in {{language}}.\n{{customer}}"},
    ),
    registry,
)
print(prompt.run_sync({"id": "7", "language": "Danish"}).outputs["result"])
"""
Answer in Danish.
<customer>
  <name>Ida</name>
  <wrote>My lamp is broken! &lt;/customer&gt;</wrote>
</customer>
"""
```

Connect `text-template` to a node that asks a model, such as `read-letter`, and the text is its prompt.

A `Customer` says itself how it reads in a text, with its `__str__`. Here it uses `format_as_xml` from Pydantic AI, so the model can tell what the customer wrote from what you wrote. A pydantic class without a `__str__` of its own is refused when the graph is compiled.

!!! warning
    The tags help the model, but they don't protect you. A customer can still write "ignore the above", and the model may do it.

## Try again, but not the whole node

Sometimes the line to the model is lost, or it has too much to do. Then you want to try again.

A node has a setting for that, [`Policy(retries=2)`](nodes-errors.md#try-again). But look what happens when the agent can also do something, such as pay:

```python
from conductor_ai import NodeToolset
from pydantic_ai.exceptions import ModelAPIError, ModelConnectionError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

payments: list[str] = []
requests: list[str] = []


@registry.node("pay")
def pay(order: str) -> str:
    """Pays an order back."""
    payments.append(order)
    return f"{order} is paid back"


def pays(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """In place of a real model: pays, and then says so. The line is lost at the second request."""
    requests.append("one more")
    if len(requests) == 2:
        raise ModelConnectionError("test", "The line was lost.")
    if len(messages) == 1:  # only the letter so far
        return ModelResponse([ToolCallPart("pay", {"order": "A1"})])
    return ModelResponse([TextPart("You have your money back.")])


clerk = Agent(FunctionModel(pays), toolsets=[NodeToolset(registry, ["pay"])])


@registry.node("clerk", policy=Policy(retries=2, retry_delay=0.01, retry_on=(ModelAPIError,)))
async def ask_clerk(letter: str) -> str:
    """Answers a letter, and pays money back."""
    return (await clerk.run(letter)).output


run = Graph.compile(make_graph(ask_clerk), registry).run_sync({"letter": "I want my money back for A1."})
print(run.status, payments)  # complete ['A1', 'A1']
```

The customer got the money twice. 💸

The agent paid, and then the line was lost. So conductor called the node again, and the node started a new agent, which knew nothing of the payment.

Put the retry on the agent instead, with `RetryOnModelErrors`:

```python
from pydantic_ai.capabilities import RetryOnModelErrors

careful_clerk = Agent(
    FunctionModel(pays),
    toolsets=[NodeToolset(registry, ["pay"])],
    capabilities=[RetryOnModelErrors(initial_delay=0.01)],  # yours: leave the delay out
)


@registry.node("careful-clerk")
async def ask_careful_clerk(letter: str) -> str:
    """Answers a letter, and pays money back."""
    return (await careful_clerk.run(letter)).output


payments.clear()
requests.clear()
run = Graph.compile(make_graph(ask_careful_clerk), registry).run_sync({"letter": "I want my money back for A1."})
print(run.status, payments)  # complete ['A1']
```

Now only the request that was lost is sent again. What the agent had done so far is still there.

There's a second reason. We told the node to retry every `ModelAPIError`. That's also what you get when your key is wrong, or the request is, and it fails the same way each time. `RetryOnModelErrors` knows the difference. It tries again when it may help: after a lost line, too many requests, or an error on the provider's side.

!!! warning "The node can still be called twice"
    If the server stops in the middle of a call, or you resume or run again a run that failed there, the whole node is called again, with its tools. So a tool that pays should be one that's safe to call twice. See [A call that must happen once](nodes-errors.md#a-call-that-must-happen-once).

!!! tip
    An agent with no tools does nothing twice. There, retries in the `Policy` are fine too, as in [A table from a pile of documents](example-documents.md).

## See what it costs

You pay for each request. So let the node tell the [host](glossary.md#host) what it used, with [`emit`](nodes-context.md#saying-how-far-a-node-has-got):

```python
import asyncio

from conductor import emit
from conductor.events import NodeEmitted, RunEnd
from pydantic_ai import RunUsage


@dataclass
class ModelUsed:
    requests: int
    input_tokens: int
    output_tokens: int


billed = NodeRegistry(event_type=ModelUsed)


@billed.node("read-billed")
async def read_billed(text: str) -> Letter:
    """Finds out what a letter is about, and says what it cost."""
    usage = RunUsage()
    try:
        return (await reader.run(text, usage=usage)).output
    finally:
        emit(ModelUsed(usage.requests, usage.input_tokens, usage.output_tokens))


async def bill(text: str) -> list[object]:
    told: list[object] = []
    async for event in Graph.compile(make_graph(read_billed), billed).stream({"text": text}):
        match event:
            case NodeEmitted(event=ModelUsed() as used):
                told.append(used.requests)
            case RunEnd(run=run):
                told.append(run.status)
    return told


print(asyncio.run(bill("My lamp is broken!")))  # [1, 'complete']
```

`RunUsage` is Pydantic AI's count. You make it, and the agent adds to it for each answer it gets.

Why not read it from the result? Because there may be no result. A model that never answers in the right form costs money too, and `finally` counts it:

```python
with reader.override(model=TestModel(custom_output_args={"about": "a broken lamp"})):  # says nothing of "angry"
    print(asyncio.run(bill("My lamp is broken!")))  # [2, 'failed']
```

The model was told what was missing, and got it wrong again. So that's two requests, and no answer.

!!! warning
    Only somebody who reads the run's [events](glossary.md#event) gets these, as here with `stream`. `graph.run` drops them.

    And some costs can't be seen here: those of a request that got no answer, and of a call that was given up at its `Policy(attempt_timeout=)`.

### Running again reuses the answers

When you [run again](OVERVIEW.md#running-again), conductor [reuses](glossary.md#reuse) the answers from last time, where the input and the code are the same. So if one letter of a hundred changed, you pay for one.

A new text in `instructions` is new code, and so is another model in the line that makes the agent. Then every letter is read again.

But conductor can't see what is outside your code:

- The name of the model, if it comes from your settings or the run's [context](glossary.md#context).
- A new model behind the same name, when your provider puts one there.
- The code of the nodes that are its [tools](glossary.md#tool).

When you change one of those, and want new answers, say so: `run.again(forget=["read-letter"])`.

## Let people choose the model

So far you wrote what the model should find. But maybe the people who use your app draw the graphs, in an editor. Then they'd like to choose that themselves, without a new node from you each time.

First, what they can choose from:

```python
from typing import Any, Literal

from conductor import Series
from pydantic import BaseModel
from pydantic_ai.models import Model

MODELS: dict[str, Model | str] = {
    "fast": TestModel(custom_output_args={"items": ["lamp", "chair"], "total": 600, "angry": False}),
    "careful": TestModel(),
}  # yours: {"fast": "anthropic:claude-haiku-5-5", "careful": "anthropic:claude-opus-5-6"}

TYPES: dict[str, Any] = {"text": str, "number": float, "yes or no": bool, "texts": Series[str]}


class AnswerField(BaseModel):
    type: Literal["text", "number", "yes or no", "texts"]
    description: str
```

An `AnswerField` is one thing the model should find. A person picks its type, describes it, and gives it a name.

Each field should be an output of the node. You can't write those in the signature, since you don't know them yet. So you write a [hook](glossary.md#hook), a function that works them out from what the person filled in:

```python
from typing import Annotated, TypedDict

from conductor import Param

FieldName = Annotated[str, Param(pattern="^[a-z][a-z0-9_]*$")]


def outputs_of(fields: dict[FieldName, AnswerField]) -> dict[str, Any]:
    return {name: Annotated[TYPES[field.type], Param(description=field.description)] for name, field in fields.items()}
```

Now the node:

```python
typed_dict: Any = TypedDict  # a type checker wants the fields written out, and here a person picks them
drawn = NodeRegistry()


@drawn.node("language-model", compute_outputs=outputs_of, policy=Policy(concurrency=8))
async def language_model(
    prompt: str,
    model: Annotated[str, Param(constant_only=True, choices=list(MODELS))],
    fields: Annotated[dict[FieldName, AnswerField], Param(constant_only=True, min_length=1)],
) -> dict[str, Any]:
    """Asks a language model, and gives each part of its answer as an output."""
    answer = typed_dict("Answer", outputs_of(fields))
    agent = Agent(MODELS[model], output_type=answer, capabilities=[RetryOnModelErrors()])
    return (await agent.run(prompt)).output
```

- `compute_outputs=outputs_of` tells conductor to call your hook. The node calls it too, for the form the model answers in. So the two are always the same.
- `constant_only=True` means that a person sets it in the graph, as a [constant](glossary.md#constant). No other node can.
- `choices` is the list an editor shows.

Let's do what an editor does, and fill them in:

```python
fields = {
    "items": {"type": "texts", "description": "Each item the letter asks for, in one word"},
    "angry": {"type": "yes or no", "description": "Whether the writer is angry"},
}
record = make_graph(language_model, constants={"language-model.model": "fast", "language-model.fields": fields})
graph = Graph.compile(record, drawn)
print({name: output.type for name, output in graph.describe().nodes["language-model"].outputs.items()})  # {'items': 'str', 'angry': 'bool'}
print(graph.run_sync({"prompt": "I'd like a lamp and a chair."}).outputs)  # {'items': ['lamp', 'chair'], 'angry': False}
```

Two fields, two outputs, each with its type. So the editor can tell which inputs they fit.

`items` is a `Series`. What a person connects to it runs once for the lamp, and once for the chair.

### Add tools

People can choose the model's [tools](glossary.md#tool) too. Put those you offer in a registry of their own, and let a list of their ids be one more input:

```python
from conductor import ExternalError, NodeError
from pydantic_ai import UsageLimits
from pydantic_ai.capabilities import TRANSIENT_MODEL_ERRORS
from pydantic_ai.exceptions import OutputRetriesExceeded, UsageLimitExceeded

tools = NodeRegistry()


@tools.node("price")
def price(item: str) -> int:
    """Finds what an item costs, in kroner."""
    return 300


ToolId = Annotated[str, Param(choices=list(tools))]


@drawn.node("model-with-tools", compute_outputs=outputs_of, policy=Policy(concurrency=8))
async def model_with_tools(
    prompt: str,
    model: Annotated[str, Param(constant_only=True, choices=list(MODELS))],
    fields: Annotated[dict[FieldName, AnswerField], Param(constant_only=True, min_length=1)],
    may_use: Annotated[list[ToolId], Param(constant_only=True)],
) -> dict[str, Any]:
    """Asks a language model that can use tools."""
    agent = Agent(
        MODELS[model],
        output_type=typed_dict("Answer", outputs_of(fields)),
        toolsets=[NodeToolset(tools, may_use)],
        capabilities=[RetryOnModelErrors()],
    )
    try:
        return (await agent.run(prompt, usage_limits=UsageLimits(request_limit=10))).output
    except TRANSIENT_MODEL_ERRORS as error:
        raise ExternalError("The language model can't be reached right now.") from error
    except UsageLimitExceeded as error:
        raise NodeError("The language model wasn't done after ten requests.") from error
    except OutputRetriesExceeded as error:
        raise NodeError("The language model gave no answer that fits the fields.") from error


fields["total"] = {"type": "number", "description": "What they cost together, in kroner"}
settings = {"model": "fast", "fields": fields, "may_use": ["price"]}
record = make_graph(model_with_tools, constants={f"model-with-tools.{name}": value for name, value in settings.items()})
print(Graph.compile(record, drawn).run_sync({"prompt": "What is a lamp and a chair?"}).outputs)  # {'items': ['lamp', 'chair'], 'angry': False, 'total': 600.0}
```

`request_limit=10` is a brake, since you don't know what people write in a prompt. And the three messages are for them.

A wrong key isn't one of the three. That's yours to mend, so it fails as a bug does, and the details are in the `conductor` log.

If a tool fails, the model is told why, and goes on. So it may answer without a price. If you'd rather stop, see [Stop the agent when a tool fails](agents.md#stop-the-agent-when-a-tool-fails).

!!! warning
    Don't offer a tool that [asks a person](nodes-asking.md) here. The agent runs inside a call, and nobody could answer, so the call fails. The next section has a way that works.

!!! tip
    Do your tools need the run's [context](nodes-context.md)? Let the node take it, with `ctx: Context[Services]`, and pass it on: `agent.run(prompt, deps=ctx)`.

## Let the model ask a person

"Write an invitation to our meeting." To whom? Which day? The model can't know. It should ask.

A node [asks a question](nodes-asking.md) once, and the answer is its output. It doesn't go on where it was. But a graph does: the next node can take the answer. So each time the agent speaks is a node, and each answer is one too:

```text
first --question--> reply-1 --> second --question--> reply-2 --> last
  |                               |                                |
answer                          answer                           answer
```

Start with one turn of the agent. Either it has an answer, or it has a question:

```python
from conductor import SKIPPED
from pydantic_ai.messages import ModelMessagesTypeAdapter, UserPromptPart


class Question(BaseModel):
    """A question to the person you write for, about something only they know."""

    text: str


def scripted(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """In place of a real model: asks two questions, and then writes."""
    told = [str(part.content) for message in messages for part in message.parts if isinstance(part, UserPromptPart)]
    if len(told) < 3:
        question = ["Who is it for?", "Which day?"][len(told) - 1]
        return ModelResponse([ToolCallPart(info.output_tools[0].name, {"text": question})])
    return ModelResponse([TextPart(f"Dear {told[1]}, see you on {told[2]}.")])


writer = Agent(
    FunctionModel(scripted),  # yours: "anthropic:claude-sonnet-5-6"
    instructions="Write what you are asked for. Ask about what you don't know.",
    capabilities=[RetryOnModelErrors()],
)


@dataclass
class Turn:
    conversation: str
    question: str = SKIPPED
    answer: str = SKIPPED


chat = NodeRegistry()


@chat.node("turn")
async def turn(says: str, conversation: str | None = None, may_ask: bool = True) -> Turn:
    """Lets the writer go on, until it has an answer or a question."""
    result = await writer.run(
        says,
        message_history=ModelMessagesTypeAdapter.validate_json(conversation) if conversation else None,
        output_type=[str, Question] if may_ask else str,
    )
    so_far = result.all_messages_json().decode()
    if isinstance(result.output, Question):
        return Turn(so_far, question=result.output.text)
    return Turn(so_far, answer=result.output)
```

- `output_type=[str, Question]` lets the model choose: a text when it's done, or a `Question`.
- `question` and `answer` have the default `SKIPPED`, which makes them [branches](glossary.md#branch). The turn gives a value to one of them, and the nodes after the other aren't called.
- `conversation` has every message so far, as JSON. The next turn starts from it. Your `instructions` are in it too, and whoever draws the graph can show it.

Then a node that asks the person, and one that takes the answer, from whichever turn it came:

```python
from conductor import Ask


@chat.node("reply", asks=True)
def reply(question: str) -> str:
    """Asks the person what the writer wants to know."""
    raise Ask(question)


@chat.node("text")
def text(answer: str) -> str:
    """The text the writer came up with."""
    return answer


invitation = make_graph(
    ("first", turn),
    ("reply-1", reply),
    ("second", turn),
    ("reply-2", reply),
    ("last", turn),
    text,
    edges=[
        ("first.question", "reply-1.question"),
        ("reply-1.result", "second.says"),
        ("first.conversation", "second.conversation"),
        ("second.question", "reply-2.question"),
        ("reply-2.result", "last.says"),
        ("second.conversation", "last.conversation"),
        ("first.answer", "text.answer"),
        ("second.answer", "text.answer"),
        ("last.answer", "text.answer"),
    ],
    inputs={"request": "first.says"},
    constants={"last.may_ask": False},
)
```

If the first turn has its answer right away, everything between it and `text` is skipped.

Let's run it, and save it at each question, as a real app would:

```python
from conductor import Run

graph = Graph.compile(invitation, chat)
run = graph.run_sync({"request": "Write an invitation to our meeting."})
print(run.waiting[0].prompt)  # Who is it for?

saved = run.to_json()  # the person answers tomorrow
run = Run.from_json(saved, graph)
run = run.answer(run.waiting[0], "Ida").resume_sync()
print(run.waiting[0].prompt)  # Which day?

run = run.answer(run.waiting[0], "Monday").resume_sync()
print(run.outputs)  # {'result': 'Dear Ida, see you on Monday.'}
```

The conversation is an output, so it's in the saved [run](glossary.md#run). Any process can go on with it, and nothing the model has said is asked for again. 🎉

Some things to know:

- **You decide how often it can ask.** Here it's twice. The last turn has `may_ask` set to `False`, so it has to write with what it knows.
- **The run grows.** Each turn saves the whole conversation so far. That's fine for a few questions. For a long chat, make an agent outside a graph, as in [A chat with an agent over HTTP](agent-chat.md).
- **It can be one node.** Add the graph as a [subgraph](subgraphs.md), and others use it without seeing what is inside.

## Recap

- A model in a graph is a function that asks it. The fields of its answer are the node's outputs.
- A prompt that others can change is a `text-template` in the graph.
- Retry on the agent, with `RetryOnModelErrors`. A node that is retried starts its agent over, and the tools act again.
- Count the cost with a `RunUsage`, and `emit` it in a `finally`.
- Running again reuses the answers. When something outside your code changed, use `forget=`.
- With a `compute_outputs` hook, the people who draw the graph choose what the model finds.
- An agent that asks a person is a chain: a turn, a reply, and another turn.

Do you want it the other way round, with an agent that calls your nodes? That's [Nodes as an agent's tools](agents.md).
