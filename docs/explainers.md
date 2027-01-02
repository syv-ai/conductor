# Illustrated pages

These pages show you how conductor works, with diagrams, examples you can step through, and the output that each example prints.

Read them in order, or start with the one you need.

1. [Overview](explainers/overview.html): the packages, one run from start to finish, and why conductor is built the way it is.
2. [A node and its types](explainers/nodes-and-types.html): what `@node` reads from your function, with `Param`, the four shapes of output, `@host_type` and the hooks.
3. [The graph record and compiling](explainers/graph-record-and-compiling.html): a graph as JSON, and what `Graph.compile` checks.
4. [Series and tables](explainers/series-and-tables.html): when a node is called once, and when it's called once per item.
5. [Asking a person](explainers/asking-a-person.html): a node that raises `Ask`, what you show the person, and how they answer or decline.
6. [Subgraphs](explainers/subgraphs.html): a whole graph as one node of another graph.
7. [Saved runs and reuse](explainers/saved-runs-and-reuse.html): a run as JSON, read back, and run again without making the same calls twice.
8. [Running and streaming](explainers/running-and-streaming.html): `resume()`, `stream()`, the scheduler, and a run's outcomes, status and events.
9. [Problems](explainers/problems.html): how conductor tells you what went wrong, and every kind of problem.
10. [The standard nodes](explainers/standard-nodes.html): the ready-made nodes of `syv-conductor-nodes`.
11. [Serving runs](explainers/serving-runs.html): `syv-conductor-providers`, which keeps runs in your store and serves them over HTTP.
12. [Nodes as an agent's tools](explainers/agents.html): `syv-conductor-ai`, which gives your nodes to a Pydantic AI agent, and how the agent waits for a person.

!!! tip
    The examples are real. A test runs each of them and checks the output you see on the page.

??? note "Read them without the site"
    Each page is one HTML file in `docs/explainers/`, so you can open it straight from disk.

    But some of what you see is written in from the code when the docs are built. So these are missing when you open a file itself:

    - The list on the problems page.
    - The palette of the standard nodes.
    - What compiling says of each broken graph you can try.
    - The widgets that step through a loop.
