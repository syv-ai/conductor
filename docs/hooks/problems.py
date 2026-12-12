"""The docs build's own step: the problems page, and the router's problems on the page on serving runs.

Neither is a file in ``docs/``: the problems page is ``python -m conductor.about problems``, printed from the
functions that declare each kind of problem, with the ready-made nodes' kinds after conductor's own (``_NODES``). A
``<!-- problems: ... -->`` line on any page is replaced by the kinds of that catalogue. ``mkdocs.yml`` names this file
under ``hooks``.
"""

from __future__ import annotations

from typing import Any

from conductor.about import fill_placeholders, problems_page
from mkdocs.structure.files import File, Files

#: The section the problems page ends with: the codes of ``syv-conductor-nodes``, which the core's reference can't
#: list, since the core doesn't import its companions.
_NODES = """## The ready-made nodes

The nodes of `syv-conductor-nodes` fail with codes of their own, declared in `conductor_nodes.PROBLEMS` and not in `PROBLEMS.codes`. A call that fails has one as its `run.cause`, with `loc` the call's. A `compute_...` hook that fails is `compute_hook_failed` when the graph is compiled, with the code as `ctx.error` and its `ctx` as `ctx.error_ctx`.

<!-- problems: conductor_nodes.PROBLEMS -->
"""


def on_files(files: Files, config: Any) -> Files:
    """Adds ``problems.md``, as ``python -m conductor.about problems`` prints it, then the ready-made nodes' kinds."""
    files.append(File.generated(config, "problems.md", content=f"{problems_page()}\n\n{_NODES}"))
    return files


def on_page_markdown(markdown: str, **_: Any) -> str:
    """Replaces each placeholder line of a page by what it stands for."""
    return fill_placeholders(markdown)
