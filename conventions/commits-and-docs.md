# Commits and docs

## Docs are part of the change

Update `README.md`, `docs/`, `about/llms.txt`, the skills, conductor's own docstrings and comments, and a `CHANGELOG.md` line in the same commit as any change a host sees (a public name, JSON, a problem's type, a `ctx` key).

Why: stale docs teach hosts and agents the wrong thing, and they act on it.

```text
Bad:  refactor(graph): Graph.load becomes Graph.compile   (README still says Graph.load)
Good: refactor(graph): Graph.compile; README, docs, llms.txt and CHANGELOG say so
```

## A docs page talks to one reader

Write the pages in `docs/` as the FastAPI docs are written: to "you", in short sentences and plain words. Start from what the reader wants to do, with the smallest example that runs, then say what happened, then add one thing. Fine print goes in a box (`!!! note`, `!!! warning`) or is left to the reference. A word of conductor's links to `docs/glossary.md` the first time a page uses it, and a long page ends with a `## Recap`.

Why: a reader comes with a job to do. A page that lists rules is right, and is not read.

```text
Bad:  A node whose output port is annotated `Series` induces per-item invocation of its consumers.
Good: Here `lines` returns two texts, and `shout` takes one. So `shout` runs twice.
```
