---
hide:
  - navigation
  - toc
---

<div class="home-top" markdown>
<div markdown>

# Run graphs of typed Python functions

You write the functions, and connect them in a [graph](glossary.md#graph). Conductor checks it, runs it, and waits when a person has to decide. And since a graph is plain JSON, the people who use your app can make their own.

</div>
<figure class="home-graph">
<svg viewBox="0 0 560 236" role="img" aria-label="The text a, b, c goes into lines, which gives three texts. shout runs once for each. join gets all three results and gives A!+B!+C!.">
<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L10 5 L0 10 z"/></marker></defs>
<g class="edge"><path d="M118 118 H148"/><path d="M238 108 C262 100 262 40 288 40"/><path d="M238 118 H288"/><path d="M238 128 C262 136 262 196 288 196"/><path d="M378 40 C404 40 404 100 428 108"/><path d="M378 118 H428"/><path d="M378 196 C404 196 404 136 428 128"/></g>
<g class="value"><text x="112" y="98" text-anchor="end">"a\nb\nc"</text><text x="252" y="34">"a"</text><text x="252" y="106">"b"</text><text x="252" y="212">"c"</text><text x="388" y="34">"A!"</text><text x="388" y="106">"B!"</text><text x="388" y="212">"C!"</text><text x="473" y="172" text-anchor="middle">"A!+B!+C!"</text></g>
<g class="given"><rect x="44" y="104" width="74" height="28" rx="14"/><text x="81" y="123" text-anchor="middle">text</text></g>
<g class="node"><rect x="150" y="98" width="88" height="40" rx="8"/><text x="194" y="123" text-anchor="middle">lines</text><rect x="290" y="20" width="88" height="40" rx="8"/><text x="334" y="45" text-anchor="middle">shout</text><rect x="290" y="98" width="88" height="40" rx="8"/><text x="334" y="123" text-anchor="middle">shout</text><rect x="290" y="176" width="88" height="40" rx="8"/><text x="334" y="201" text-anchor="middle">shout</text><rect x="430" y="98" width="88" height="40" rx="8"/><text x="474" y="123" text-anchor="middle">join</text></g>
</svg>
<figcaption><code>lines</code> gives three texts, so <code>shout</code> runs three times. <code>join</code> takes them all.</figcaption>
</figure>
</div>

<div class="home-ways" markdown>
<div markdown>

## I write the code

```bash
uv add syv-conductor
```

Make your first graph, let it ask a person, save it, and go on days later.

[Getting started](getting-started.md){ .md-button .md-button--primary }

</div>
<div markdown>

## My agent writes it

```bash
uv add syv-conductor
uvx library-skills --all --yes
```

Your coding agent gets skills that teach it conductor, and a reference it can read offline. The command links the skills of every package you have installed.

[Work with an agent](work-with-an-agent.md){ .md-button .md-button--primary }

</div>
</div>

<div class="home-code" markdown>
<div markdown>

## The graph above, as code

A [node](glossary.md#node) is a function. Its type hints say what goes in and what comes out.

They also say how often it runs. `lines` returns a [`Series`](glossary.md#series), which is many texts. `shout` takes one, so it runs once for each. You never write the loop.

The graph is plain JSON. Here `make_graph` writes it for you, and an editor can write it just as well.

</div>

```python
from conductor import Graph, NodeRegistry, Series, make_graph

registry = NodeRegistry()


@registry.node("lines")
def lines(text: str) -> Series[str]:
    """The lines of a text."""
    return text.splitlines()


@registry.node("shout")
def shout(line: str) -> str:
    """Puts a line in capitals."""
    return line.upper() + "!"


@registry.node("join")
def join(texts: Series[str]) -> str:
    """Joins every text it is given."""
    return "+".join(texts)


graph = Graph.compile(make_graph(lines, shout, join), registry)
print(graph.run_sync({"text": "a\nb\nc"}).outputs)  # {'result': 'A!+B!+C!'}
```

</div>

<div class="home-more" markdown>

## Is it for you?

- **A step is slow, or costs money.** What is done is saved, and isn't done again when something after it fails or changes.
- **A person decides in the middle.** They may take days, and your server may restart in the meantime.
- **Your users put the steps together.** You decide which functions they get, and conductor tells them what is wrong with what they made.

If a normal function with a `for` loop does the job, write that. And conductor has no editor of its own. It gives yours the nodes, their inputs and the problems to show, as JSON.

</div>

<div class="home-more" markdown>

## Three whole examples

- **[Approve invoices over HTTP](example-invoices.md).** A web API where a manager says yes or no, a week later if need be.
- **[A table from a pile of documents](example-documents.md).** A model reads each receipt once, four at a time.
- **[A support agent that asks before it refunds](example-support-agent.md).** It pays the small ones, and a manager decides on the large ones.

</div>

<div class="home-more" markdown>

## What comes with it

- **[A node can ask a person](getting-started.md#nodes-that-ask-a-person).** The run waits for the answer, for days if it has to. What is done isn't done again.
- **[A run is JSON](getting-started.md#save-it-and-answer-later).** Save it, and go on in another process, even after a deploy.
- **[A mistake has a place](getting-started.md#when-something-is-wrong).** An editor can show it right on the node, in your own words.
- **[Runs over HTTP](serving-runs.md).** You get routes for FastAPI that start, follow and answer runs, on as many servers as you need.
- **[A model in your graph](model-in-a-graph.md).** A language model fills in the outputs of a node, and asks a person when it has to.
- **[Nodes as an agent's tools](agents.md).** A Pydantic AI agent can call your nodes, and it pauses when one asks a person.
- **Your app stays yours.** Conductor needs Pydantic, Polars and two small typing packages. You pick the web framework, the database and the login.

</div>
