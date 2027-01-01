"""Tests for the messages of conductor's problems, and for the problems page.

Every kind of problem conductor can report has a message, and an entry with an example on the problems page
(``python -m conductor.about problems``). These tests check that each message says how to fix the problem, and that
each example on the page really makes the problem it sits under.
"""

from __future__ import annotations

import ast
import re
import sys
from ast import Call, Expr, Name
from pathlib import Path
from types import ModuleType

import pytest
from conductor import DECLARATION_PROBLEMS, PROBLEMS, Problem, ProblemKind
from conductor.testing import REGISTRY_CHECK_PROBLEMS
from pytest import MonkeyPatch

from tests.test_core.doc_examples import problem_examples, run_problem_example
from tests.test_core.sentences import wrong_fills

_ROOT = Path(__file__).parents[2]
_PACKAGE = _ROOT / "packages" / "conductor" / "src" / "conductor"
_TEMPLATE = (_PACKAGE / "about" / "problems.md").read_text()
#: The kinds whose message has no fix of its own. A node's failure, and a hook's ``NodeError``, use the developer's own
#: words. An outside failure has nothing a person can act on. And an answer's ``reason`` is pydantic's account of what
#: is wrong with it.
_NO_FIX = {
    "node_error",
    "compute_hook_failed",
    "external_failed",
    "invalid_answer",
    "invalid_answer_to_question",
}
#: The kinds whose message is the one the node gave its ``NodeError``. So an example's message isn't the kind's own.
_MESSAGE_IS_THE_NODES = {"node_error"}


def test_every_message_says_what_to_do() -> None:
    """Each message says what is wrong, and then how to fix it.

    The test looks for a second clause after a full stop, colon or semicolon. The fix may be a list of the values to
    pick from. The kinds in ``_NO_FIX`` are left out.
    """
    sentences = [(kind.code, kind.sentence) for kind in [*PROBLEMS, *DECLARATION_PROBLEMS]]
    without = [
        code
        for code, text in sentences
        if code not in _NO_FIX and not re.search(r"[;:.] \S", text.removesuffix(": {reason}"))
    ]
    assert without == []


def _setup() -> str:
    """Returns the setup at the top of the problems page, which every example builds on: its first Python block."""
    return re.findall(r"```python\n(.*?)```", _TEMPLATE, re.S)[0]


def _is_of_kind(kind: ProblemKind[...], problem: Problem) -> bool:
    """Whether ``problem`` is a problem of ``kind``.

    Its code must be the kind's. Its message must be one the kind's sentence could write, with any text
    in place of each ``{field}``.
    """
    if problem.type != kind.code:
        return False
    if kind.code in _MESSAGE_IS_THE_NODES:
        return True
    pattern = re.escape(kind.sentence)
    for replacement_field in re.findall(r"\\\{\w+\\\}", pattern):
        pattern = pattern.replace(replacement_field, ".*")
    return re.fullmatch(pattern, problem.msg, re.S) is not None


_PAGE_EXAMPLES = problem_examples()

#: Every kind with an example on the problems page.
_KINDS = [*PROBLEMS, *DECLARATION_PROBLEMS, *REGISTRY_CHECK_PROBLEMS]


@pytest.mark.parametrize("kind", _KINDS, ids=[kind.code for kind in _KINDS])
def test_a_kinds_example_makes_its_problem_and_no_other(
    kind: ProblemKind[...], monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    """Each example on the page makes problems of its own kind, and of no other.

    The example runs on its own, after the page's setup. Its last line gives the problems it made.
    """
    monkeypatch.chdir(tmp_path)
    made = run_problem_example(kind.code).made
    assert made and [problem for problem in made if not _is_of_kind(kind, problem)] == []


@pytest.mark.parametrize("kind", _KINDS, ids=[kind.code for kind in _KINDS])
def test_a_kinds_sentence_filled_from_its_examples_ctx_is_its_message(
    kind: ProblemKind[...], monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    """A host fills a kind's sentence from ``ctx`` as the reference says, and gets conductor's message.

    That holds for every value of ``ctx``, so a kind has one wording. A node's own failure isn't made by a kind: it has
    the node's message, and ``node_error``'s sentence is a fallback.
    """
    monkeypatch.chdir(tmp_path)
    made = run_problem_example(kind.code).made

    if kind.code in _MESSAGE_IS_THE_NODES:
        assert kind.sentence == kind().msg
    else:
        assert [wrong for problem in made for wrong in wrong_fills(kind, problem)] == []


#: The kinds of a graph's problem. What a hook gave is left out: its reason may name a port that no node can have.
_OF_A_GRAPH = [
    kind
    for kind in PROBLEMS
    if kind.section == "Compiling a graph" and kind.code != "compute_hook_returned_invalid"
]


@pytest.mark.parametrize("kind", _OF_A_GRAPH, ids=[kind.code for kind in _OF_A_GRAPH])
def test_a_graphs_problem_that_names_an_input_or_an_output_has_it_and_its_node_in_ctx(
    kind: ProblemKind[...], monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    """A host finds the port a message names under one set of keys, whatever the kind, with no text to split."""
    monkeypatch.chdir(tmp_path)
    for problem in run_problem_example(kind.code).made:
        if len(problem.loc) != 2 or not re.search(
            rf"['.]{re.escape(str(problem.loc[1]))}'", problem.msg
        ):
            continue
        ports = [problem.ctx.get(key) for key in ("input", "output", "parameter")]
        assert problem.ctx["node_id"] == problem.loc[0] and problem.loc[1] in ports


@pytest.mark.parametrize(
    "saved",
    [
        Problem(
            type="invalid_answer",
            loc=("plan",),
            msg="That isn't a valid answer to 'hours': Input should be a valid integer.",
            ctx={
                "waiting_id": "plan~1",
                "question": "hours",
                "reason": "Input should be a valid integer",
                "errors": [],
            },
        ),
        Problem(
            type="invalid_record",
            loc=("record", "nodes", "a"),
            msg="This isn't a valid graph record. At 'nodes.a': It is given twice. Fix make_graph's arguments.",
            ctx={
                "where": "nodes.a",
                "reason": "It is given twice",
                "errors": [],
                "written_by": "make_graph's arguments",
            },
        ),
        Problem(
            type="run_not_complete",
            loc=("outputs",),
            msg="The run is failed, so it has no outputs yet. run.results has the outputs so far. No paper.",
            ctx={"status": "failed", "reason": "No paper."},
        ),
        Problem(
            type="branches_from_different_loops",
            loc=("u", "text"),
            msg="'text' has edges from branches inside different loops: a.result, none (not in a loop). One call can "
            "never get a value from both. Collect the inner loop first, or wire 'text' from one branch only.",
            ctx={"node_id": "u", "input": "text", "series": ["a.result", None]},
        ),
    ],
    ids=lambda saved: saved.type,
)
def test_a_saved_problem_whose_code_meant_more_then_is_not_the_message_its_sentence_gives(
    saved: Problem,
) -> None:
    """Conductor 2 made each of these. Its ``ctx`` fills the kind's sentence, which then says less, or something false.

    So a host's own sentence for the code isn't used for it either, and its ``msg`` is shown.
    """
    worded = PROBLEMS.with_sentences({saved.type: "Noget andet."})

    assert worded.words(saved) == saved.msg


#: The helper in the page's setup that each section's examples get their problems with. Each section says where a
#: host finds its problems: in ``graph.problems``, in a refused call's ``InvalidCallError``, as a run's cause, in
#: the ``RunError`` that reading a run raises, or in a ``NodeDeclarationError``.
_MET_BY = {
    "Compiling a graph": "problems",
    "Refused calls": "refused",
    "Why a run stopped": "why_it_stopped",
    "Reading a run": "unreadable",
    "Declaring a node": "declaration_refused",
}
_SECTIONED = [*PROBLEMS, *DECLARATION_PROBLEMS]


@pytest.mark.parametrize("kind", _SECTIONED, ids=[kind.code for kind in _SECTIONED])
def test_a_kinds_example_meets_its_problem_where_its_sections_text_says(
    kind: ProblemKind[...],
) -> None:
    """Each example gets its problem where its section of the page says a host finds it.

    The example's last line calls its section's helper. The test above runs that line, so the problem really turns up
    there.
    """
    *_, last = ast.parse(_PAGE_EXAMPLES[kind.code]).body
    assert (
        isinstance(last, Expr)
        and isinstance(last.value, Call)
        and isinstance(last.value.func, Name)
    )
    assert last.value.func.id == _MET_BY[kind.section]


def test_every_node_of_the_setup_runs(monkeypatch: MonkeyPatch) -> None:
    """Every node in the page's setup runs without a problem.

    Most examples only compile graphs of these nodes and never call them. So ``check_registry`` calls each one here.
    """
    page = ModuleType("problems_page")
    monkeypatch.setitem(sys.modules, page.__name__, page)
    exec(compile(_setup(), "problems page: setup", "exec"), page.__dict__)  # noqa: S102
    examples = {
        "upper": [{"text": "a"}],
        "greet": [{"name": "Ida", "greeting": "Hi"}],
        "count": [{"n": 2}],
        "words": [{"text": "a b"}],
        "join": [{"texts": ["a", "b"]}],
        "route": [{"text": "ab"}, {"text": "abcdef"}],
        "approve": [{"amount": 5}],
        "who": [{}],
        "pick": [{"names": "a,b"}],
        "contacts": [{"text": "Ida ida@example.com"}],
    }
    assert set(examples) == {definition.id for definition in page.registry}
    assert (
        page.check_registry(
            page.registry, examples=examples, context=page.HostContext(page.Caller("Ida"))
        )
        == []
    )
