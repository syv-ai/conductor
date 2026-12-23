"""Tests of the kinds of problem the router reports.

Each kind's sentence must fill in from its ``ctx`` keys and give its message, and the docs page on serving runs must list every kind.
"""

import re
from pathlib import Path

from conductor import Problem
from conductor.about import fill_placeholders
from conductor_providers.fastapi import SERVING_PROBLEMS

from tests.test_core.sentences import gives_its_sentence, wrong_fills

PAGE = Path(__file__).parents[2] / "docs" / "serving-runs.md"
#: Each kind of the catalogue, by its code.
KINDS = {kind.code: kind for kind in SERVING_PROBLEMS}


def test_every_serving_kinds_sentence_fills_from_its_ctx_keys_and_leaves_no_brace() -> None:
    for kind in SERVING_PROBLEMS:
        filled = kind.sentence.format(**{key: "x" for key in kind.ctx_type.__annotations__})

        assert "{" not in filled and "}" not in filled, kind.code


def test_a_serving_kinds_sentence_filled_from_its_ctx_is_its_message() -> None:
    """``run_not_resumable`` has a second wording, for a run that is running, which its docstring gives."""
    made: list[Problem] = [
        KINDS["no_such_run"](),
        KINDS["no_such_run"]("previous"),
        KINDS["raised_outside_a_node"](error="ValueError"),
    ]
    resumed = KINDS["run_not_resumable"](status="running")

    assert {problem.type for problem in [*made, resumed]} == KINDS.keys()
    assert [wrong for problem in made for wrong in wrong_fills(KINDS[problem.type], problem)] == []
    assert "wording" in (KINDS["run_not_resumable"].__doc__ or "")
    assert gives_its_sentence(KINDS["run_not_resumable"], resumed)


def test_the_page_on_serving_runs_writes_in_every_serving_kind() -> None:
    """The page has one marker, which the docs build fills in from ``SERVING_PROBLEMS``.

    Each kind of problem gets a heading named after its code.
    """
    page = PAGE.read_text()
    filled = fill_placeholders(page)

    assert re.findall(r"<!-- problems: ([\w.]+) -->", page) == [
        "conductor_providers.fastapi.SERVING_PROBLEMS"
    ]
    assert [kind.code for kind in SERVING_PROBLEMS if f"### `{kind.code}`" not in filled] == []
