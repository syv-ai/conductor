# Writing nodes for others

You have a Python function that other people could use. Maybe they draw [graphs](glossary.md#graph) in an editor, maybe they write them in Python.

Turn it into a [node](glossary.md#node), and they can put it in their graphs.

This tutorial shows you how, one thing at a time. You don't need to know conductor yet.

This first page has all you need for a first node. The [pages after it](#the-rest-of-the-tutorial) each add one thing.

## Your first node

Write a function with type hints, and put `@registry.node(...)` on top:

```python
from conductor import NodeRegistry

registry = NodeRegistry()


@registry.node("shout")
def shout(text: str) -> str:
    """Writes a text in capitals."""
    return text.upper() + "!"


print(shout("hello"))  # HELLO!
```

That's a node. 🎉

It's still your function, so you can call it. That's also how you write its unit test.

Here is what each part does:

- `registry` is a [registry](glossary.md#registry): the nodes that graphs may use.
- `"shout"` is the node's id. Saved graphs use it to find the node, so pick one you can keep.
- The type hints say what goes in and what comes out. `shout` takes a text and returns a text.

!!! tip
    On each page of this tutorial, the code runs from top to bottom as one script. The comment after a `print` is what it prints. So you can copy a page into a file and try it.

## Run it

To run a node, put it in a graph:

```python
from conductor import Graph, make_graph

graph = Graph.compile(make_graph(shout), registry)
run = graph.run_sync({"text": "hello"})
print(run.outputs)  # {'result': 'HELLO!'}
```

Three things happen here:

- `make_graph(shout)` writes a graph with one node in it. When people draw graphs in an editor, you get the same thing as JSON.
- `Graph.compile(...)` [checks the graph](glossary.md#compile) against your registry.
- `graph.run_sync(...)` runs it, and gives you a [run](glossary.md#run).

Nothing in the graph gives `text` a value. So `text` becomes an input of the graph, and you pass it when you run.

The function returns one value, so it has one output, and that output is called `result`. No other node reads it, so the graph returns it.

!!! tip
    In an `async def`, such as a route in FastAPI, write `await graph.run(...)` instead. It takes the same arguments.

## Connect two nodes

Write another node, and give `make_graph` both:

```python
@registry.node("count-letters")
def count_letters(text: str) -> int:
    """Counts the letters in a text."""
    return sum(char.isalpha() for char in text)


run = Graph.compile(make_graph(shout, count_letters), registry).run_sync({"text": "hi there"})
print(run.outputs)           # {'result': 7}
print(run.results["shout"])  # {'result': 'HI THERE!'}
```

`make_graph` connects them in a row. `shout` gets your text, and `count-letters` gets what `shout` returned.

- `run.outputs` is what the graph returns.
- `run.results` has the outputs of every node, by node id.

!!! note
    `run.outputs` needs a run that is complete. On any other run it raises a `RunError`, which says why. `run.results` works on any run.

    To get them as JSON text, use `run.outputs_to_json()` and `run.results_to_json()`. A node inside a [subgraph](glossary.md#subgraph) is in `run.results` too, [by its path](subgraphs.md#finding-what-happened-inside).

## Say exactly how it's connected

A row isn't always what you want. You can also write each connection yourself. A place in the graph is always `"node.name"`:

| Write | And you get |
|---|---|
| `edges=[("shout.result", "count-letters.text")]` | An [edge](glossary.md#edge). List all of them: with `edges`, nothing is connected for you. |
| `constants={"shout.text": "hey"}` | A [fixed value](glossary.md#constant), the same on every run. |
| `defaults={"shout.text": "hey"}` | An input of the graph, with a value the caller may change. |
| `inputs={"words": "shout.text"}` | An input of the graph, with a name you choose. |

For example, a constant and a default look the same until you pass a value:

```python
fixed = Graph.compile(make_graph(shout, constants={"shout.text": "hey"}), registry)
print(fixed.run_sync().outputs)  # {'result': 'HEY!'}

flexible = Graph.compile(make_graph(shout, defaults={"shout.text": "hey"}), registry)
print(flexible.run_sync().outputs)                # {'result': 'HEY!'}
print(flexible.run_sync({"text": "yo"}).outputs)  # {'result': 'YO!'}
```

If a parameter has a default, like `times: int = 2`, the node uses that default, and the graph doesn't ask for it. To let the caller set it, name it in `inputs` or `defaults`. Named in `inputs`, it keeps its own default.

!!! note
    `make_graph` only writes the graph, and raises if it can't. A graph with a mistake in it still compiles, and the mistakes are in `graph.problems`. You'll see one [on the next page](nodes-inputs.md#when-a-value-isnt-allowed).

    All the rules of `make_graph` are in `python -m conductor.about writing-a-graph-in-python`.

## Describe it for people

In an editor, people see a title and a description, not your code. You have already written both:

```python
@registry.node("cut-text")
def cut_text(text: str, n: int = 3) -> str:
    """Keeps the first letters of a text.

    Args:
        text: The text to cut.
        n: How many letters to keep.
    """
    return text[:n]


described = cut_text.describe()
print(described.title)                    # Cut text
print(described.description)              # Keeps the first letters of a text.
print(described.inputs["n"].description)  # How many letters to keep.
```

- The title is the id, written out.
- The description is the first paragraph of the docstring.
- The descriptions of the inputs come from `Args:`, in Google's style.

`describe()` gives you what an editor gets. `registry.describe()` does it for the whole registry. Both are pydantic models, so `model_dump(mode="json")` gives you the JSON.

### When the docstring is for developers

Sometimes the docstring has details that only matter to you. Then write the words for people on the decorator:

```python
@registry.node("fetch-page", title="Get a web page", description="Gets the text of a web page.")
def fetch_page(url: str) -> str:
    """Fetches ``url`` with the shared client. A redirect is followed once."""
    return f"the text of {url}"


print(registry["fetch-page"].title)        # Get a web page
print(registry["fetch-page"].description)  # Gets the text of a web page.
```

You can give a `title=` whichever way you write the descriptions.

!!! warning
    A node's descriptions come from one place: the code or the docstring. If you write a `description=` on the decorator or on any input, nothing is read from that node's docstring.

    That also goes for a shared type with a description in it, such as `Name = Annotated[str, Field(description="A person's name")]`. Use it on one input, and the docstring is off for the whole node.

!!! note
    An output is always described in the code, in a `Param` on the return type. And if you run Python with `-OO`, there are no docstrings, so write all the descriptions in the code.

## Share them

When you make nodes for other people, keep them in a registry of their own:

```python
text_nodes = NodeRegistry(category="text", tags=["acme"])


@text_nodes.node("repeat", extra={"docs_url": "https://example.com/repeat"})
def repeat(text: str, times: int = 2) -> str:
    """Repeats a text."""
    return text * times


print(repeat("ab"))  # abab
```

The registry's `category`, `tags` and `extra` are the defaults for every node you add to it.

The app that runs the graphs is called the [host](glossary.md#host). It adds your registry to its own:

```python
host = NodeRegistry()
host.add_subregistry(text_nodes)

print(host["repeat"].category, host["repeat"].tags)  # text ('acme',)
```

Your nodes are copied in, with your defaults. If the host already has a node with one of your ids, `add_subregistry` raises.

`extra` is for your own JSON about a node, such as a link to its docs. Conductor keeps it and shows it to the host, but never reads it.

!!! note
    A wrong argument is refused right where you declare the node or the registry, with [`invalid_declaration_argument`](problems.md#invalid_declaration_argument). For example `tags="text"` instead of `tags=["text"]`, or a tuple or a date in `extra`, which JSON doesn't have.

### Make a node without a registry

`@node` makes a node and adds it nowhere. You can add it later:

```python
from conductor import node


@node("reverse")
def reverse(text: str) -> str:
    """Writes a text backwards."""
    return text[::-1]


registry.add(reverse)
print(list(registry))  # ['shout', 'count-letters', 'cut-text', 'fetch-page', 'reverse']
```

A registry works like a dict from id to node. So `registry["reverse"]` gets one, and `for id, node in registry.items()` goes through them all.

## The rest of the tutorial

You can read the pages in this order, or jump to the one you need:

1. [Inputs a person fills in](nodes-inputs.md): titles, limits, choices, and the control an editor shows.
2. [Types](nodes-types.md): models, tables, files, and classes of your own.
3. [One or many](nodes-series.md): work on every line of a letter, without writing the loop.
4. [Several outputs, and branches](nodes-branches.md): return more than one thing, or choose which way to go.
5. [A node for any type](nodes-any-type.md): nodes that adapt to the graph they are in.
6. [Ask a person](nodes-asking.md): stop, ask a question, and go on with the answer.
7. [When something fails](nodes-errors.md): errors people understand, retries, and payments that must happen once.
8. [What the host gives the run](nodes-context.md): the current user, a client, async code, and progress.
9. [New versions, and tests](nodes-versions.md): change a node without breaking saved graphs.

Should your node ask a language model? Then go on with [A model in your graph](model-in-a-graph.md).

Every rule is also in the reference that comes with the package. `python -m conductor.about` prints all of it, and `python -m conductor.about <section>` prints one part.

!!! tip
    Do you write code with an agent? Conductor comes with a skill for writing nodes. See [Work with an agent](work-with-an-agent.md).

## Recap

- A node is a function with type hints, and `@registry.node("id")` on top.
- You can still call it, and that's its test.
- `make_graph` connects nodes, `Graph.compile` checks the graph, and `run_sync` or `await graph.run(...)` runs it.
- People read the title and the description. They come from the id and the docstring, unless you write others.
- Keep nodes for others in a registry of their own. The host adds it with `add_subregistry`.
