"""The pages ``conductor.about`` has the text of: the problems page, and the router's problems on the page on serving runs.

Neither is a file in ``docs/``: the problems page is ``python -m conductor.about problems``, printed from the
functions that declare each kind of problem, with the ready-made nodes' kinds after conductor's own (``_NODES``). A
``<!-- problems: ... -->`` line on any page is replaced by the kinds of that catalogue.
"""

from __future__ import annotations

from pathlib import Path

from conductor.about import fill_placeholders, problems_page

#: The section the problems page ends with: the problems of ``syv-conductor-nodes``, which the core's reference can't
#: list, since the core doesn't import its companions.
_NODES = """## The ready-made nodes

The nodes of `syv-conductor-nodes` fail with problems of their own, declared in `conductor_nodes.PROBLEMS` and not in `PROBLEMS`. A call that fails has one as its `run.cause`, with `loc` the call's. A `compute_...` hook that fails is `compute_hook_failed` when the graph is compiled, with its type as `ctx.error` and its `ctx` as `ctx.error_ctx`.

<!-- problems: conductor_nodes.PROBLEMS -->
"""


def write_problems(docs: Path) -> None:
    """Writes ``problems.md`` into ``docs``, and fills in each ``<!-- problems: ... -->`` line of the pages there."""
    (docs / "problems.md").write_text(f"{problems_page()}\n\n{_NODES}")
    for page in docs.glob("*.md"):
        page.write_text(fill_placeholders(page.read_text()))
