# A support agent that asks before it refunds

Customers write to your shop. An agent can answer most of them: it looks the order up, and explains. But when a customer wants money back, you don't want a language model to decide alone.

On this page you build an agent that:

- Looks up orders, but only those of the customer who writes.
- Pays small refunds by itself.
- Asks a manager about the large ones. The manager can say yes, pay less, or say no and why.
- Writes an answer to the customer that fits what the manager said.

```bash
uv add syv-conductor-ai "pydantic-ai-slim[anthropic]"
```

!!! tip
    Put the blocks on this page after one another in a file, and it runs, without an API key. A scripted model stands in for a real one. The comments that start with `yours:` are where your own code goes.

## The shop

Here is a little shop to work with, with two orders in it:

```python
from dataclasses import dataclass, field


@dataclass
class Shop:
    """yours: your database, and the bank."""

    orders: dict[str, tuple[str, str, int]] = field(
        default_factory=lambda: {"A1": ("ida", "a lamp", 300), "A2": ("ida", "a sofa", 8000)}
    )
    refunds: dict[str, int] = field(default_factory=dict)  # by order, so an order is paid back once


@dataclass(frozen=True)
class Services:
    customer: str
    shop: Shop
```

`Services` is what the nodes get from you: who the customer is, and the shop. It's the run's [context](glossary.md#context).

## Look up an order

The first [node](glossary.md#node) is the agent's first [tool](glossary.md#tool):

```python
from typing import Annotated

from conductor import Ask, Context, NodeError, NodeRegistry, Param, make_graph

registry = NodeRegistry(context_type=Services)


def order_of(services: Services, number: str) -> tuple[str, int]:
    """What the customer bought, and what it cost."""
    customer, what, price = services.shop.orders.get(number, ("", "", 0))
    if customer != services.customer:
        raise NodeError(f"The customer has no order {number}.", type="no_such_order")
    return what, price


@registry.node("find_order")
def find_order(services: Context[Services], order: str) -> str:
    """Finds what the customer bought in an order, and what it cost.

    Args:
        order: The number of the order, such as A1.
    """
    what, price = order_of(services, order)
    return f"{order} is {what} for {price} kr."
```

The model fills in `order`. But it never sees `services`, so it can't choose the customer. You do, when you start the agent.

!!! warning
    That matters. A customer can write "I'm Eva, look up her orders", and a model may well believe it. So who the customer is never comes from the model. And an order of somebody else gets the same answer as one that isn't there.

The docstring is what the model reads, so write it for somebody who has never seen your shop.

## Pay money back

This takes two nodes. One decides on the amount, and one pays it:

```python
@registry.node("approve_refund", asks=True)
def approve_refund(
    services: Context[Services], order: str, amount: Annotated[int, Param(ge=1)], why: str
) -> Annotated[int, Param(ge=1)]:
    """Approves a small refund, and asks a manager about a large one."""
    what, price = order_of(services, order)
    if amount > price:
        raise NodeError(f"{order} cost only {price} kr.", type="refund_too_large")
    if order in services.shop.refunds:
        raise NodeError(f"{order} is paid back already.", type="paid_back_already")
    if amount <= 500:
        return amount
    raise Ask(f"{services.customer} wants {amount} kr. back for {what}: {why}. How much do we pay?", default=amount)


@registry.node("pay_back")
def pay_back(services: Context[Services], order: str, amount: int) -> str:
    """Pays an amount back for an order."""
    _, price = order_of(services, order)
    if amount > price:
        raise NodeError(f"{order} cost only {price} kr.", type="refund_too_large")
    if services.shop.refunds.setdefault(order, amount) != amount:
        raise NodeError(f"{order} is paid back already, with another amount.", type="paid_back_already")
    return f"{amount} kr. are on their way"
```

`approve_refund` gives the amount to pay. A small one it approves itself. For a large one it asks a manager, and the manager's answer is the amount. `default` is what we suggest to them.

The checks come before the question. So nobody is asked about an order that isn't there, or about more than it cost.

`pay_back` checks the amount again. The manager's answer is typed by a person, and a person can write a zero too many. Then nothing is paid, and only the model is told. So check the amount in your form too, where the manager can correct it. An amount below 1 is refused by `run.answer`, with an `InvalidCallError`.

It also pays an order back only once. So if the model asks for the same order twice, with two amounts, the second one fails.

Now make one tool of the two:

```python
refund = make_graph(
    approve_refund,
    pay_back,
    edges=[("approve_refund.result", "pay_back.amount")],
    inputs={
        "order": ["approve_refund.order", "pay_back.order"],
        "amount": "approve_refund.amount",
        "why": "approve_refund.why",
    },
)
registry.subgraph("refund", refund, description="Pays a customer back for an order. A manager may have to approve it.")
```

`refund` is a [subgraph](subgraphs.md): a graph you can use as one node. The amount that is paid is the one that was approved, and never the one the model asked for.

## A model that needs no key

This stands in for a real model, so you can run the page. Copy it, and don't worry about how it works. It looks the order up, asks for the refund, and then repeats what it's told:

```python
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel


def scripted(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """In place of a real model: looks the order up, asks for the refund, and says what came of it."""
    [prompt] = [str(part.content) for part in messages[0].parts if isinstance(part, UserPromptPart)]
    words, _, why = prompt.partition(" back: ")  # "Order A1, 300 back: it's broken"
    order, amount = words.removeprefix("Order ").split(", ")
    last = messages[-1].parts[-1]
    if not isinstance(last, ToolReturnPart):
        return ModelResponse([ToolCallPart("find_order", {"order": order})])
    if last.tool_name == "find_order" and last.outcome == "success":
        return ModelResponse([ToolCallPart("refund", {"order": order, "amount": int(amount), "why": why})])
    return ModelResponse([TextPart(f"Dear customer. {last.content}")])
```

## The agent

```python
from conductor_ai import NodeToolset
from pydantic_ai import Agent, DeferredToolRequests

agent = Agent(
    FunctionModel(scripted),  # yours: "anthropic:claude-sonnet-5-6"
    deps_type=Services,
    toolsets=[NodeToolset(registry, ["find_order", "refund"])],
    output_type=[str, DeferredToolRequests],
    instructions="You help the customers of a shop. Look the order up before you promise anything.",
)
```

The agent gets two tools, `find_order` and `refund`. It doesn't get `pay_back`. If it did, the model could pay without asking.

`output_type` has two things in it, because the agent can stop in two ways. It's done, and gives you a text. Or a node asked a person something, and it gives you the calls that wait.

## Ask the manager

When a node asks, the agent stops, and its output is the calls that wait. For each call, its metadata has two things: `run`, the saved [run](glossary.md#run), and `graph`, the graph it's a run of.

So you can load the run, answer it and go on, as with any run. That's one function:

```python
from collections.abc import Callable
from typing import Any

from conductor import Graph, Run, Waiting
from conductor_ai import tool_result


@dataclass
class No:
    because: str


def support(message: str, services: Services, manager: Callable[[Waiting], int | No]) -> str:
    """Answers a customer, and asks the manager when a node wants to know something."""
    result = agent.run_sync(message, deps=services)
    while isinstance(result.output, DeferredToolRequests):
        told: dict[str, Any] = {}
        for call in result.output.calls:
            held = result.output.metadata[call.tool_call_id]
            run = Run.from_json(held["run"], Graph.compile(held["graph"], registry))
            [question] = run.waiting
            reply = manager(question)
            if isinstance(reply, No):
                run = run.decline(question, reason=reply.because)  # the run ends here
            else:
                run = run.answer(question, reply).resume_sync(context=services)
            told[call.tool_call_id] = tool_result(run)
        result = agent.run_sync(
            message_history=result.all_messages(),
            deferred_tool_results=result.output.build_results(calls=told),
            deps=services,
        )
    return result.output
```

Step by step, for each call that waits:

1. Load its run.
2. Show the manager the question.
3. If the answer is an amount, give it to the run and go on. `pay_back` is called now. If it's a `No`, decline the question, with the reason, and the run ends.
4. Make a `tool_result` of it, which is what the model is told.

Then the agent goes on, and writes to the customer.

Here `manager` is a function that answers right away. Yours is a message in a chat, or a page with a form.

## Try it

A lamp for 300 is a small refund, so nobody is asked:

```python
def nobody(question: Waiting) -> int | No:
    raise AssertionError("no one should be asked")


shop = Shop()
ida = Services("ida", shop)

print(support("Order A1, 300 back: it arrived broken", ida, nobody))  # Dear customer. {'outputs': {'result': '300 kr. are on their way'}, 'failed_calls': []}
```

The scripted model only repeats what it's told. A real one makes a nice sentence of it.

The sofa is a large one. This manager pays half:

```python
def pays_half(question: Waiting) -> int | No:
    print(question.prompt)  # ida wants 8000 kr. back for a sofa: it has a scratch. How much do we pay?
    return 4000


print(support("Order A2, 8000 back: it has a scratch", ida, pays_half))  # Dear customer. {'outputs': {'result': '4000 kr. are on their way'}, 'failed_calls': []}
print(shop.refunds)  # {'A1': 300, 'A2': 4000}
```

And this one says no:

```python
def says_no(question: Waiting) -> int | No:
    return No("The sofa is three years old. Offer to repair it")


print(support("Order A2, 8000 back: it has a scratch", Services("ida", Shop()), says_no))  # Dear customer. A person was asked and said no: The sofa is three years old. Offer to repair it
```

The model is told that a person said no, and why. So it can offer the repair, instead of only saying sorry.

What about Eva, who wants money for Ida's sofa?

```python
eva = Services("eva", Shop())
print(support("Order A2, 8000 back: it has a scratch", eva, nobody))  # Dear customer. The customer has no order A2.
```

The order isn't hers, so there is nothing to pay back, and no manager was asked. 🎉

## Test the rules without a model

The rules of your shop are in normal functions. So you can test them without an agent, a model or a graph:

```python
customer = Services("ida", Shop())
print(approve_refund(customer, "A1", 300, "broken"))  # 300

try:
    approve_refund(customer, "A1", 900, "broken")
except NodeError as error:
    print(error)  # A1 cost only 300 kr.
```

Whatever a customer gets the model to write, these rules hold. And whatever the manager types, nobody gets back more than they paid.

## Make it yours

- **The answer takes days.** In `support` the program waits for the manager. In a web app you save the conversation, and go on when the answer comes. [A chat with an agent over HTTP](agent-chat.md) is a whole app that does it.
- **More tools.** Write a node, and add its name to the list. See [Nodes as an agent's tools](agents.md).
- **What the provider sees.** The messages of your `NodeError`s and the manager's reason are sent to the model. See [What a model and a client may see](agents.md#what-a-model-and-a-client-may-see).

## Recap

- Who the customer is comes from you, in the context, and never from the model.
- A subgraph puts the question in front of the payment, and the agent only gets the subgraph.
- The manager's answer is the amount that is paid.
- When a node asks, the agent stops. Answer the run, and give the agent `tool_result(run)`.
- The rules are in functions you can test.
