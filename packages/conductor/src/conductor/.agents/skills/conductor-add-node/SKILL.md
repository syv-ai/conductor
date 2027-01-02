---
name: conductor-add-node
description: Writes a conductor node, a Python function under @node. Use when adding or changing a syv-conductor node, or choosing its widgets, types, outputs, branches, versions, retries, Context values or questions to a person; or on "add a node", "register a node", "expose X as a node".
---

# Adding a conductor node

A node is a plain Python function. Its type hints are its interface: each parameter is an input, and the return type is its output. So `def greet(name: str) -> str` under `@node("greet")` is already a node. `Annotated[..., Param(...)]` adds what a person sees in an editor.

To wire nodes into a graph and run it, use the **conductor-create-graph** skill. The installed library is the authority on every rule: `python -m conductor.about node` (or `versions`, `hooks`, `types`).

```python
from typing import Annotated

from conductor import NodeRegistry, Param

registry = NodeRegistry(category="text")   # its nodes' category, unless one sets its own


@registry.node("greet")               # the id; a graph pins it with a version
def greet(
    name: Annotated[str, Param(title="Name")],
    times: Annotated[int, Param(title="Times")] = 1,
) -> str:
    """Greets a person by name.

    Args:
        name: Who to greet.
        times: How many times to say it.
    """
    return " ".join(f"hello {name}" for _ in range(times))


assert greet("Ida") == "hello Ida"    # a node is called like its function
assert registry["greet"] is greet
```

A registry made by `registry.reword(...)` holds retitled copies, so there `registry["greet"] is greet` no longer holds: compare by `.id` and `.version`.

## What `@node` checks

`@node` checks the declaration when the module is imported. A mistake raises `NodeDeclarationError`. Its `problems` holds one problem, and its `type` says which mistake it is.

**Id, title and description.**
- The id is required, since stored graphs hold it.
- The title and description are what a person reads in the palette. By default the title is the id written out ("split-lines" gives "Split lines"), and the description is the first paragraph of the function's docstring. A Google-style `Args:` section there describes the inputs.
- The descriptions of a node have one source. If any is written in the code, `description=`, or a `Param(description=)` on an input or in a shared alias it uses, all are, and the docstring is for developers and isn't read. So write them all in the docstring, or all in the code. Titles and limits don't count, and an output is always described in its own `Param`.
- A port's title is its `Param(title=)`, and `None` without one.

**Inputs.**
- Give an input a widget only where it says more than its type, such as `Param(widget=Textarea())` for a long text. A host's editor picks the control for a `str`, a number, a `bool` or a list from the type, so `TextInput()`, `NumberInput()`, `Switch()` and `ListInput()` there add nothing.
- A default makes an input optional, and the palette shows it as `default` (`null` means the value `None`). An input without a default is `required` and has no `default` key.
- `Param(constant_only=True)` makes an input a setting that's fixed when the graph is drawn. An edge never wires it, and a caller never gives it.
- `Param(ge=0, max_length=31, ...)` sets pydantic's limits on a value. `@node` refuses a limit that can't apply to the type.
- Pydantic's `Annotated[int, Field(title="Times", ge=0)]` is read as the same `Param`. `widget`, `choices`, `suggestions` and `constant_only` are on `Param` alone. An argument an input doesn't take, such as `alias`, `default` or `examples`, is refused (`field_argument_not_supported`), and so is `n: int = Field(gt=0)` (`default_not_a_value`): write `n: Annotated[int, Field(gt=0)] = 3`.
- `Any` means a value passed on without being read.

**Outputs.**
- An output whose default is `SKIPPED` is a branch, `(type, SKIPPED)` in a hook. A call gives a value to at most one branch of a node. Only an output can default to `SKIPPED`.
- `SKIPPED` means a way not taken, and `None` means no value. An output that may be missing beside other outputs is `str | None`, not a branch.

**The function.**
- It's a `def`, or an `async def` when it awaits a client. It returns a value of its declared type, and never yields.
- An `async def` never blocks: no `time.sleep`, no `requests`. It would hold up the host's event loop. A `def` may block, since it is called on a thread.

## Quick reference

| The node needs | Write (examples in REFERENCE.md) |
|---|---|
| Several outputs | a dataclass as the return type itself, one output per field. Put `Annotated[str, Param(title=...)]` on a field to say more. To return it as one value, the output `result`, put `@host_type` on it, or make it a pydantic model |
| To run once per item | return `Series[X]`. A node that takes one `X` from it runs once per item, and so does everything after it |
| Every item in one call | a `Series[X]` input. It collects the items, in order |
| A whole table in or out | `Table[Contact]` (a `TypedDict` names the columns, and the table has exactly those) or a bare `Table`. It's a `polars.DataFrame` and counts as one value. The node may return it as a list of rows. A cell has at most 20 lists and objects inside one another. A `Table` input wired to records collects them |
| The name of a column of a table input | `def sort[R](table: Table[R], by: Column[R]) -> Table[R]`, or `list[Column[R]]` for several. It is the `Literal` of the arriving table's columns, so a wrong name doesn't compile, and a plain `str` in the function. Where the columns aren't known, as from a bare `Table`, it is text, and a wrong name fails in the node's own call. Put no limits or `choices` on it |
| A branch | give each output the default `SKIPPED`, and return a value on at most one of them. Two independent ways to go are two nodes |
| To take `None` | `email: str \| None`. Otherwise the call is left out: the node isn't called for that item, and its outputs are `None` there |
| A person's answer | `raise Ask(prompt)`, and `asks=True` on the `@node`, or `@node` refuses the function. The answer becomes the node's outputs. See "Asking a person" below |
| A client, a clock, the caller | the run's context: `def sign(ctx: Context[HostContext], text: str)`. Name the class once with `NodeRegistry(context_type=HostContext)`, and pass the object as `run.resume_sync(context=HostContext(...))` |
| To say how far it has got | `emit(PageRead(page=2, of=10))` as it works. Name the type once with `NodeRegistry(event_type=PageRead)`. A stream gives each value as a `NodeEmitted`; a run nobody streams checks it and drops it, and a direct call drops it. Emit milestones, not tokens |
| Retries, a timeout, a concurrency limit | `@node("x", policy=Policy(retries=3, attempt_timeout=10, concurrency=4))` |
| An answer from a language model | `async def read(text: str) -> Letter: return (await agent.run(text)).output`, with an agent of Pydantic AI, `output_type=Letter`: each field of the dataclass is an output. Retry on the agent, with `capabilities=[RetryOnModelErrors()]`, and not in the node's `Policy`, which starts the agent over, so its tools act twice. See [A model in your graph](https://syv-ai.github.io/conductor/model-in-a-graph.md) |
| One failed item mustn't end the run | `policy=Policy(on_failure="skip")`; the host reads `run.failed_calls`, since the run is `complete` though calls failed |
| A second version | `replaces=node("x")(run_v1), upgrade=Upgrade(renamed_inputs={...})` on `@node`. A port gone with nothing in its place: `Upgrade(dropped_inputs=("old",), dropped_outputs=("old",))`, which removes its value, edges and graph outputs |
| A type that follows what arrives | a type variable: `def keep[T](value: T) -> T`, `def split[T](value: Table[T] \| list[T]) -> Series[T]`, or a generic dataclass of outputs. `T` becomes the type that arrives, on an edge or as a graph input, when the graph is compiled |
| Inputs or outputs named by a constant | `compute_added_inputs=` / `compute_outputs=`: plain functions whose parameters name the inputs they read, and that return `{name: type hint}`. Added inputs arrive in `**values`. A parameter annotated `type` gets the arriving type; `type_fields(t)` gives its fields. A class of your own that only a hook names isn't in `registry.types`: name it with `NodeRegistry(types=[...])` |
| An email, a web address, a path, an IP address | pydantic's own types and the standard library's need no declaration: `EmailStr`, `HttpUrl`, `AwareDatetime`, `pathlib.Path`, `ipaddress.IPv4Address` |
| A model, dataclass or enum of your own | nothing but the class: `class Address(BaseModel)` or `@dataclass`, a library's too. Its id is the class's name. A node never changes a value it is given, and makes a new one with `dataclasses.replace` or `model_copy(update=...)` |
| Another id or title for a class, or classes it accepts on an edge | `@host_type("address", title="Address", accepts=[...])` above the class, before the first node that uses it. A subclass doesn't inherit it |
| A text or number class of your own | always `@host_type("invoice-number", title="Invoice number")` above `class InvoiceNumber(str)` |
| A library's class pydantic can't check, as `httpx.URL` | a model of your own, with a field that says how: `url: Annotated[httpx.URL, PlainValidator(httpx.URL, json_schema_input_type=str), PlainSerializer(str, return_type=str)]`. `json_schema_input_type` is what its JSON is, for an editor. `@host_type` and the `Annotated` hint on a port are both refused |

### Asking a person

- The return type of the function that raises `Ask` says what the answer is and how to ask: `-> str` is free text, `-> bool` a yes or no, `-> Annotated[str, Param(choices=["low", "high"])]` one of those values, and a dataclass a form. Every type is in `python -m conductor.about asking-a-person`.
- The output's `Param` says how the question looks. Fixed choices are part of the type: `Param(choices=[...])` on a plain type, each a value or a `Choice(id, title, description)` to give it a title and, if it needs one, a longer text, as `Annotated[str, Param(choices=[Choice("low", "Can wait"), Choice("high", "Today")])]`. Write each value once: never a `Literal` that repeats the choices' values.
- Choices limit the answer. `suggestions=`, on `Param` or `Ask` and written the same way, proposes values beside a box for any other. Use it for an agent's options.
- `Ask(prompt, choices=..., suggestions=..., default=...)` carries what only the run knows: choices or suggestions that are data, such as a list on an input, and a proposed answer. Each has the answer's shape. On a node with several outputs, they go by output name.
- For a follow-up, such as a reason only when the answer is no, return a union of pydantic models told apart by a `Literal`: `-> Annotated[Approve | Reject, Field(discriminator="decision")]`. The question's `one_of` has each model's `fields`, each titled and given a widget by the field's own `Param`.
- For a file, return a model of the host's own (`id`, `name`) with `widget=FileUpload(...)`: the host stores the file, and the answer names it. `accept` and `max_size_mb` are only for the editor, so the host checks the file. Never open a `Path` a person answered with on a server.
- A node that needs the answer reads it through an edge. For example, `approval(invoice) -> bool` asks, and is wired into `pay(invoice, ok: bool)`. To offer the two as one palette entry, put them in a `subgraph`.

## Registries

- `@registry.node` takes the same arguments as `@node`, and adds the node to the registry.
- Plain `@node` registers nothing. Add such nodes later with `registry.add(node_a, node_b)`.
- A module keeps a registry of its own, and the host joins them with `registry.add_subregistry(module_registry)`. `NodeRegistry(category=, tags=, extra=)` sets defaults for its nodes. `danish = registry.reword(nodes={"text-uppercase": {"title": "Store bogstaver", "inputs": {"text": {"title": "Tekst"}}}})` returns a new registry with your own titles for the nodes already in it, their ports and their choices (`{"choices": {"upper": {"title": "Store"}}}`), instead of declaring them again; the original is left as it was. `reword(categories={"logic": "Logik"})` titles the nodes' categories and `reword(types={"str": "Tekst"})` the types, which `describe().categories` and `describe().types` show. `PROBLEMS.reword({"missing_input": "'{graph_input}' mangler."})` does the same for the messages of problems, and `danish.words(problem)` writes one.
- Two definitions under one id raise. `replace` and `remove` change one. `registry.filter(predicate)` gives a narrower registry.
- `extra=` is your own JSON about a node: JSON values only, no tuple, date or `inf`. Conductor keeps it and never reads it. `registry[id].extra` is the newest version's; for a record's node or a waiting call, read `registry[id].versions[version].extra`. Every argument of `@node` is held to its signature's type where the node is declared (`invalid_declaration_argument`), so `tags=["text"]`, never `tags="text"`.

## Testing a registry

Calling `greet("Ida")` tests one node. `check_registry` tests what a declaration alone can't show, for a whole registry. `python -m conductor.about testing` lists its checks.

```python
from conductor.testing import check_registry

assert check_registry(registry, examples={"greet": [{"name": "Ida"}]}) == []
```

- A node's body is only called for a node you give an example (a node may send mail). It's called once per example, through the engine.
- A body that changes a value it was given, as `items.append(x)` does, is `changed_its_inputs`. Make a new value instead: `[*items, x]`, `dataclasses.replace`, `model_copy(update=...)`, `frame.with_columns(...)`.
- `("greet", 1)` as a key gives examples for an older version.
- `context=HostContext(...)` gives the examples the run's context, the same way `graph.run_sync` takes it.
- `with emitted(registry) as events: read(doc)` (from `conductor.testing`) collects what a node called directly hands to `emit`, checked against the registry's `event_type`. A refusal the node caught is raised again as the block ends, so wrap the whole block: `with pytest.raises(InvalidCallError), emitted(registry):`.
- A known failure goes in a test of its own, over `registry.filter(...)`, marked `pytest.mark.xfail(strict=True)`. `python -m conductor.about example-run-failed` shows one.
- To keep a released version's ports as they are, snapshot what each `(id, version)` declares and compare it in a test: [Keep a released version as it is](https://syv-ai.github.io/conductor/nodes-versions.md#keep-a-released-version-as-it-is).

## Common mistakes

| Mistake | Fix |
|---|---|
| A retry loop inside the node | use `Policy(retries=...)`, and raise `ExternalError` or set `retry_on` |
| `NodeError(..., type="x")` written out in a package of nodes for others | declare each problem once on the package's `ProblemCatalogue`, with keyword-only parameters, and raise from the kind: `raise NodeError.from_problem(kind(...))` (`ExternalError.from_problem` to be retried), so a host can list every type ([List your problems](https://syv-ai.github.io/conductor/nodes-errors.md#list-your-problems)) |
| Catching `Exception` around an `Ask` | `Ask` is a `BaseException`, so `except Exception` lets it through. Don't catch `BaseException` |
| `Ask(default=value)` on a node with several outputs | write `default={"output_name": value}`, by output name, as the answer is. An `Ask` that doesn't fit the outputs fails the node as `invalid_ask` |
