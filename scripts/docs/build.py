"""Builds the docs site into ``site/``: ``uv run --group docs python scripts/docs/build.py``.

Zensical makes the site from ``build/docs``, a copy of ``docs/`` with the pages written from elsewhere put in
(``zensical.toml``). ``getting-started.md`` is the README from its first section on, ``problems.md`` is what
``python -m conductor.about problems`` prints, and some illustrated pages get data from a run of their code.

For agents, the site also has each page as the Markdown it is made from, such as ``agents.md`` beside ``agents/``, and
``llms.txt``, which lists them.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

from explainers import write_explainers
from problems import write_problems

ROOT = Path(__file__).parents[2]
DOCS, SITE = ROOT / "build" / "docs", ROOT / "site"
_ON_GITHUB = "https://github.com/syv-ai/conductor/blob/main/docs/"


def main() -> None:
    """Gathers the pages, builds the site, and puts the Markdown for agents beside it."""
    shutil.rmtree(DOCS, ignore_errors=True)
    shutil.copytree(ROOT / "docs", DOCS)
    (DOCS / "getting-started.md").write_text(_getting_started((ROOT / "README.md").read_text()))
    write_problems(DOCS)
    write_explainers(DOCS)
    subprocess.run(["zensical", "build", "--clean", "--strict"], cwd=ROOT, check=True)
    config = tomllib.loads((ROOT / "zensical.toml").read_text())["project"]
    for page in DOCS.glob("*.md"):
        shutil.copy(page, SITE / page.name)
    (SITE / "llms.txt").write_text(_llms_txt(config))


def _getting_started(readme: str) -> str:
    """Returns the README as a page of the site: without its logo, and with its links to the docs made the site's own."""
    _, _, text = readme.partition("</p>\n\nYou write")
    return "# Getting started\n\nYou write" + text.replace(_ON_GITHUB, "")


def _llms_txt(config: dict[str, Any]) -> str:
    """Returns the list of the site's pages for an agent, in the form of https://llmstxt.org."""
    lines = [
        f"# {config['site_name']}",
        f"> {config['site_description']}",
        "In a project that has conductor installed, `python -m conductor.about` prints the whole reference for that "
        "version, and `uvx library-skills --all --yes` links its skills into the project. Prefer both to these pages.",
    ]
    for section in config["nav"]:
        ((title, pages),) = section.items()
        if isinstance(pages, list):
            lines.append(f"## {title}")
            lines.append("\n".join(_link(config["site_url"], page) for page in pages))
    return "\n\n".join(lines) + "\n"


def _link(site_url: str, page: dict[str, str]) -> str:
    ((title, path),) = page.items()
    first = re.search(r"^(?![#<\-`|]).+", (DOCS / path).read_text(), re.M)
    return f"- [{title}]({site_url}{path})" + (f": {first[0]}" if first else "")


if __name__ == "__main__":
    main()
