"""A host's own sentences for problems: ``ProblemCatalogue.with_sentences`` and ``words``."""

import json
import math
from typing import Annotated, Any, TypedDict

import polars as pl
import pytest
from conductor import (
    DECLARATION_PROBLEMS,
    PROBLEMS,
    Ask,
    Graph,
    InvalidCallError,
    NodeError,
    Param,
    Problem,
    ProblemCatalogue,
    Run,
    Table,
    make_graph,
    node,
)
from conductor.testing import REGISTRY_CHECK_PROBLEMS
from pydantic import AfterValidator, JsonValue
from pydantic_core import PydanticCustomError

from tests.test_core.doc_examples import run_problem_example
from tests.test_core.nodes import registry_of

DANISH = PROBLEMS.with_sentences(
    {
        "missing_input": "'{graph_input}' skal udfyldes.",
        "invalid_input": "'{graph_input}' kan ikke bruges: {reason}.",
        "answer_declined": "Afvist: {reason}.",
        "not_a_chain": "Mangler: {inputs}, {outputs}.",
    },
    errors={"greater_than_equal": "det skal være mindst {ge}", "int_type": "Skriv et helt tal."},
)


def _refused(hint: Any, value: Any) -> Problem:
    """The problem of a graph input of type ``hint`` that is given ``value``."""

    @node("takes", title="Takes", description="For a test.")
    def takes(age: hint) -> str:  # type: ignore[valid-type]
        return ""

    with pytest.raises(InvalidCallError) as refused:
        Graph.compile(make_graph(takes), registry_of(takes)).run_sync({"age": value})
    (problem,) = refused.value.problems
    return problem


AGE = Annotated[int, Param(ge=18)]


def test_a_problem_is_worded_by_the_hosts_sentence_and_its_reason_by_the_hosts_words() -> None:
    assert DANISH.words(_refused(AGE, 3)) == "'age' kan ikke bruges: det skal være mindst 18."


def test_a_fault_in_a_records_shape_is_worded_by_the_hosts_words_for_that_error() -> None:
    record = {"nodes": {"a": {"node": "x", "off": "yes", "foo": 1}}}
    with pytest.raises(InvalidCallError) as refused:
        Graph.compile(record, registry_of())
    danish = PROBLEMS.with_sentences(errors={"extra_forbidden": "Nøglen kendes ikke"})
    assert {p.type: danish.words(p) for p in refused.value.problems} == {
        "bool_type": "Input should be a valid boolean",
        "extra_forbidden": "Nøglen kendes ikke",
    }


def _entry(**entry: Any) -> dict[str, Any]:
    return {"nodes": {"a": {"node": "x", "inputs": {"text": entry}}}}


_SHAPE_FAULTS: dict[str, Any] = {
    "json_invalid": "{",
    "repeated_key": '{"nodes": {}, "nodes": {}}',
    "missing": {"nodes": {"a": {}}},
    "extra_forbidden": {"foo": 1},
    "model_type": {"outputs": {"o": "a.result"}},
    "bool_is_not_a_number": {"nodes": {"a": {"node": "x", "version": True}}},
    "not_a_name": {"nodes": {"a.b": {"node": "x"}}},
    "not_a_field": _entry(sources=[{"node": "b", "output": "r", "field": ""}]),
    "repeated_source": _entry(sources=[{"node": "b", "output": "r"}] * 2),
    "no_sources": _entry(sources=[]),
    "one_of_constant_graph_input_sources": _entry(),
    "output_has_field": {"outputs": {"o": {"node": "a", "output": "r", "field": "f"}}},
    "no_json_form": {"nodes": {"a": {"node": "x\ud83d"}}},
    "finite_number": _entry(constant=float("nan")),
    "invalid-json-value": _entry(constant={"a", "b"}),
    "blank_text": {"inputs": {"i": {"title": " "}}},
    "not_a_type": {"inputs": {"i": {"type": "int | str"}}},
    "columns_without_a_table": {
        "inputs": {"i": {"type": "int", "columns": [{"name": "c", "type": "int"}]}}
    },
    "repeated_column": {
        "inputs": {"i": {"type": "Table", "columns": [{"name": "c", "type": "int"}] * 2}}
    },
    "too_short": {"inputs": {"i": {"type": "Table", "columns": []}}},
}


@pytest.mark.parametrize("error_type", _SHAPE_FAULTS)
def test_a_hosts_words_stand_for_any_fault_in_a_records_shape_and_for_no_message_of_a_nodes_own(
    error_type: str,
) -> None:
    """The type alone says too little: a node may fail with one, and a host may have a kind of that name."""
    danish = PROBLEMS.with_sentences(errors={error_type: "duer ikke"})
    with pytest.raises(InvalidCallError) as refused:
        Graph.compile(_SHAPE_FAULTS[error_type], registry_of())
    (fault,) = refused.value.problems
    by_a_node = NodeError("The attachment has no pages", type=error_type).problems[0]

    # the words for an error in a column come after the column's name
    words = "'c': duer ikke" if "column" in fault.ctx else "duer ikke"
    assert (fault.type, danish.words(fault)) == (error_type, words)
    assert danish.words(Problem.model_validate_json(fault.model_dump_json())) == words
    assert danish.words(by_a_node) == "The attachment has no pages"


def test_a_problem_of_a_hosts_kind_named_as_an_error_keeps_its_message() -> None:
    own = ProblemCatalogue()

    @own.problem
    def missing(*, file: str) -> str:
        return f"The file {file} is gone."

    danish = PROBLEMS.with_sentences(errors={"missing": "mangler"})
    assert danish.words(missing(file="a.txt")) == "The file a.txt is gone."


def test_words_that_end_in_a_full_stop_do_not_double_the_sentences() -> None:
    assert DANISH.words(_refused(AGE, "x")) == "'age' kan ikke bruges: Skriv et helt tal."


def test_an_error_the_host_has_no_words_for_keeps_its_own() -> None:
    refused = _refused(Annotated[int, Param(le=99)], 120)

    assert (
        DANISH.words(refused) == "'age' kan ikke bruges: Input should be less than or equal to 99."
    )


def test_a_type_the_host_has_no_sentence_for_keeps_conductors_with_the_hosts_words_in_it() -> None:
    """So ``errors=`` alone gives an error other words in conductor's own sentences."""
    plain = PROBLEMS.with_sentences(errors={"greater_than_equal": "it must be {ge} or more"})
    refused = _refused(AGE, 3)

    assert plain.words(refused) == (
        "The value given for 'age' isn't valid: it must be 18 or more. Give a value of the input's type."
    )
    assert PROBLEMS.words(refused) == refused.msg


@pytest.mark.parametrize("kind", PROBLEMS, ids=lambda kind: kind.type)
def test_conductors_catalogue_words_each_problem_as_its_message(kind: Any) -> None:
    for problem in run_problem_example(kind.type).made:
        assert PROBLEMS.words(problem) == problem.msg


def test_an_empty_list_and_a_key_left_out_are_a_dash_in_a_hosts_sentence() -> None:
    kinds = {kind.type: kind for kind in PROBLEMS}

    assert DANISH.words(kinds["answer_declined"]("ask", reason=None)) == "Afvist: –."
    assert DANISH.words(kinds["answer_declined"]("ask", reason="for dyrt")) == "Afvist: for dyrt."
    chain = kinds["not_a_chain"]("b", before="a", inputs=[], outputs=["x", "y"])
    assert DANISH.words(chain) == "Mangler: –, x, y."


@pytest.mark.parametrize(
    "problem",
    [
        Problem(
            type="missing_input",
            loc=("inputs", "text"),
            msg="'text' is required; give it a value.",
            ctx={"graph_input": "text"},
        ),
        Problem(type="missing_input", msg="The graph input 'a' is required. Give it in the call."),
        Problem(type="gone_since", msg="It was so.", ctx={"graph_input": "text"}),
        NodeError("The case is locked.", type="missing_input").problems[0],
        NodeError("The case is locked.").problems[0],
    ],
    ids=["another message", "another ctx", "a type that is gone", "a node's type", "a node's"],
)
def test_a_problem_no_sentence_here_says_the_same_as_is_its_message(problem: Problem) -> None:
    """An earlier version saved it, or a node wrote it."""
    assert DANISH.words(problem) == problem.msg


def test_an_older_problem_without_a_key_the_hosts_sentence_names_is_its_message() -> None:
    """Conductor's sentence for the type is the same, but doesn't name ``version``, which is new."""
    worded = PROBLEMS.with_sentences({"cycle": "{node_id} er med i kredsen."})
    (now,) = run_problem_example("cycle").made[:1]
    older = now.model_copy(update={"ctx": {}})

    assert worded.words(now) == f"{now.ctx['node_id']} er med i kredsen."
    assert worded.words(older) == now.msg


@pytest.mark.parametrize(
    "errors",
    [
        None,
        "greater_than_equal",
        5,
        [],
        {},
        ["greater_than_equal"],
        [{"msg": "no type"}],
        [{"type": 5}],
        [{"type": None, "ctx": {"ge": 1}}],
        [{"type": "greater_than_equal"}],
        [{"type": "greater_than_equal", "ctx": None}],
        [{"type": "greater_than_equal", "ctx": [18]}],
        [{"type": "greater_than_equal", "ctx": {"gt": 18}}],
        [[]],
        [None],
    ],
    ids=json.dumps,
)
def test_a_problem_read_with_any_errors_is_worded_with_its_reason(errors: JsonValue) -> None:
    """A saved problem is read as it is, so its ``ctx.errors`` may be anything."""
    now = _refused(AGE, 3)
    saved = Problem.model_validate_json(
        now.model_copy(update={"ctx": {**now.ctx, "errors": errors}}).model_dump_json()
    )

    assert DANISH.words(saved) == f"'age' kan ikke bruges: {now.ctx['reason']}."


def test_the_cause_of_a_saved_run_is_worded_once_the_run_is_read_back() -> None:
    @node("wait", title="Wait", description="For a test.")
    def wait(text: str) -> str:
        raise KeyError(text)

    graph = Graph.compile(make_graph(wait), registry_of(wait))
    worded = PROBLEMS.with_sentences({"execution_failed": "Trinnet fejlede ({error})."})
    run = Run.from_json(graph.run_sync({"text": "x"}).to_json(), graph)

    assert run.cause is not None
    assert worded.words(run.cause) == "Trinnet fejlede (KeyError)."


# --- a title of the host's in place of an input's name ----------------------------------------------------------------


def test_a_title_stands_in_place_of_the_inputs_name_and_the_problem_keeps_the_name() -> None:
    refused = _refused(AGE, 3)
    before = refused.model_dump_json()

    said = DANISH.words(refused, name="Alder")

    assert said == "'Alder' kan ikke bruges: det skal være mindst 18."
    assert refused.model_dump_json() == before


def test_no_title_is_the_inputs_name() -> None:
    """So a host hands on the title a port may lack."""
    refused = _refused(AGE, 3)

    assert DANISH.words(refused, name=None) == DANISH.words(refused)


@pytest.mark.parametrize("kind", PROBLEMS, ids=lambda kind: kind.type)
def test_a_title_stands_for_the_name_or_the_input_of_any_sentence_and_changes_no_other(
    kind: Any,
) -> None:
    """A host can rely on it without knowing the type, also where the sentence has neither."""
    for problem in run_problem_example(kind.type).made:
        said = PROBLEMS.words(problem, name="Alder")

        titled = kind.sentence.replace("{graph_input}", "Alder").replace("{input}", "Alder")
        assert said == PROBLEMS.with_sentences({kind.type: titled}).words(problem)


def test_no_sentence_has_both_so_a_title_never_stands_for_two_inputs() -> None:
    kinds = (*PROBLEMS, *DECLARATION_PROBLEMS, *REGISTRY_CHECK_PROBLEMS)

    assert [
        kind.type
        for kind in kinds
        if "{graph_input}" in kind.sentence and "{input}" in kind.sentence
    ] == []


def test_a_title_is_put_in_as_it_is() -> None:
    """A field written in it isn't filled."""
    assert DANISH.words(_refused(AGE, 3), name="{reason}") == (
        "'{reason}' kan ikke bruges: det skal være mindst 18."
    )


def test_a_hosts_sentence_without_the_name_leaves_the_title_out() -> None:
    worded = DANISH.with_sentences({"missing_input": "Et felt mangler."})
    (missing,) = run_problem_example("missing_input").made

    assert worded.words(missing, name="Alder") == "Et felt mangler."


def test_a_title_stands_for_the_name_in_the_sentence_and_never_in_its_reason() -> None:
    """Words for an error may have a ``{name}``, which names something else."""
    kinds = {kind.type: kind for kind in PROBLEMS}
    worded = PROBLEMS.with_sentences(errors={"added_input_exists": "'{name}' findes i forvejen"})
    problem = kinds["invalid_value"](
        "take",
        "text",
        reason="taken",
        errors=[{"type": "added_input_exists", "loc": [], "msg": "taken", "ctx": {"name": "b"}}],
    )

    assert worded.words(problem, name="Tekst") == (
        "The graph record gives 'Tekst' a value that isn't valid: 'b' findes i forvejen. "
        "Give it a value of the input's type."
    )


@pytest.mark.parametrize(
    "problem",
    [
        Problem(
            type="missing_input",
            loc=("inputs", "text"),
            msg="'text' is required; give it a value.",
            ctx={"graph_input": "text"},
        ),
        NodeError("The case is locked.", type="missing_input").problems[0],
    ],
    ids=["an older version's", "a node's"],
)
def test_a_problem_shown_by_its_message_has_no_place_for_a_title(problem: Problem) -> None:
    assert DANISH.words(problem, name="Tekst") == problem.msg


# --- an error of a host's own type -----------------------------------------------------------------------------------


def _an_iban(text: str) -> str:
    if not text.startswith("DK"):
        raise PydanticCustomError("not_an_iban", "{text} is no IBAN", {"text": text})
    if len(text) > 4:
        raise ValueError(text)
    return text


IBAN = Annotated[str, AfterValidator(_an_iban)]


def test_an_error_of_a_hosts_own_type_is_worded_by_its_own_type() -> None:
    worded = DANISH.with_sentences(errors={"not_an_iban": "det er ikke et IBAN-nummer"})

    assert (
        worded.words(_refused(IBAN, "SE1")) == "'age' kan ikke bruges: det er ikke et IBAN-nummer."
    )


@pytest.mark.parametrize("given", ["SE1", "DK123"], ids=["a type of its own", "a ValueError"])
def test_the_words_for_value_error_stand_for_a_types_own_check_with_none_of_its_own(
    given: str,
) -> None:
    """The error of a type's own check comes without its ``ctx``, which may quote the value."""
    worded = DANISH.with_sentences(errors={"value_error": "værdien er forkert"})

    assert worded.words(_refused(IBAN, given)) == "'age' kan ikke bruges: værdien er forkert."


# --- what with_sentences takes ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sentences", "errors", "said"),
    [
        (
            {"mising_input": "x"},
            {},
            "'mising_input' is the type of no problem in this catalogue; the closest are miss",
        ),
        ({"zzzz": "x"}, {}, "'zzzz' is the type of no problem in this catalogue"),
        (
            {"missing_input": "{nam}"},
            {},
            r"has \{nam\}, and the ctx of 'missing_input' has graph_input",
        ),
        ({"cycle": "{node}"}, {}, r"has \{node\}, and the ctx of 'cycle' has node_id"),
        ({"missing_input": "{name!r}"}, {}, "a brace that is no field"),
        ({"missing_input": "{}"}, {}, "a brace that is no field"),
        ({}, {"greater_than_equal": "{gt}"}, r"has \{gt\}, and the ctx of .* has ge, column"),
        ({}, {"cell_changed": "{reason}"}, "has column, cell, given, became"),
        ({}, {"value_error": "{error}"}, "has column"),
        ({}, {"not_an_iban": "{text"}, "a brace that is no field"),
        (
            {},
            {"not_an_iban": "{text}"},
            "'not_an_iban' is the type of no error of pydantic's or conductor's",
        ),
        ({}, {"greater_than_equals": "{ge}"}, "closest are greater_than_equal"),
        ({}, {"none_required": "{got}"}, r"has \{got\}"),
        ({"missing_input": None}, {}, "'missing_input' is a NoneType, not text"),
        ({}, {"missing": None}, "'missing' is a NoneType, not text"),
    ],
)
def test_a_sentence_that_could_not_be_filled_is_refused_where_it_is_given(
    sentences: dict[str, Any], errors: dict[str, Any], said: str
) -> None:
    with pytest.raises(TypeError, match=said):
        PROBLEMS.with_sentences(sentences, errors=errors)


def test_every_fault_is_named_at_once() -> None:
    unfilled: Any = {"nope": "x", "cycle": None, "missing_input": "{a} {b}"}

    with pytest.raises(TypeError, match=r"'nope'.*'cycle' is a NoneType.*\{a\}.*\{b\}.*\{c\}"):
        PROBLEMS.with_sentences(unfilled, errors={"missing": "{c}"})


def test_a_new_catalogue_is_given_and_later_sentences_go_on_top() -> None:
    again = DANISH.with_sentences({"missing_input": "Udfyld '{graph_input}'."})
    (missing,) = run_problem_example("missing_input").made
    name = missing.ctx["graph_input"]

    assert PROBLEMS.words(missing) == missing.msg
    assert DANISH.words(missing) == f"'{name}' skal udfyldes."
    assert again.words(missing) == f"Udfyld '{name}'."
    assert again.words(_refused(AGE, 3)) == DANISH.words(_refused(AGE, 3))
    assert (again.types, again.sections) == (PROBLEMS.types, PROBLEMS.sections)


# --- several catalogues ----------------------------------------------------------------------------------------------


def test_joined_catalogues_take_sentences_for_the_kinds_of_each_and_bring_those_they_have() -> None:
    house = ProblemCatalogue()

    @house.problem
    def door_locked(*, door: str) -> str:
        return f"The door {door} is locked. Ask for the key."

    joined = ProblemCatalogue.joined(DANISH, DECLARATION_PROBLEMS, house).with_sentences(
        {"door_locked": "Døren {door} er låst."}
    )
    (missing,) = run_problem_example("missing_input").made

    assert joined.words(door_locked(door="A")) == "Døren A er låst."
    assert joined.words(missing) == DANISH.words(missing)


def test_two_catalogues_with_different_words_for_one_error_are_not_joined() -> None:
    other = DECLARATION_PROBLEMS.with_sentences(errors={"greater_than_equal": "mindst {ge}"})
    same = DECLARATION_PROBLEMS.with_sentences(
        errors={"greater_than_equal": "det skal være mindst {ge}"}
    )

    ProblemCatalogue.joined(DANISH, same)
    with pytest.raises(TypeError, match="greater_than_equal: two of the catalogues"):
        ProblemCatalogue.joined(DANISH, other)


# --- the types of errors ---------------------------------------------------------------------------------------------


def test_the_words_for_a_tables_refused_column_are_filled_from_its_error() -> None:
    worded = DANISH.with_sentences(
        errors={"cell_changed": "kolonnen {column} har både {given} og {became}"}
    )

    assert worded.words(_refused(Table, [{"a": 1}, {"a": "x"}])) == (
        "'age' kan ikke bruges: kolonnen a har både int og str."
    )


def test_a_declarations_problems_are_worded_too() -> None:
    worded = DECLARATION_PROBLEMS.with_sentences(
        {"table_cell_not_kept": "{column}: {reason}."},
        errors={"cell_type_not_in_tables": "{cell} kan ikke stå i en tabel"},
    )
    (problem,) = run_problem_example("table_cell_not_kept").made

    assert worded.words(problem) == "points: dict[str, int] kan ikke stå i en tabel."


# --- an error in a table's column ------------------------------------------------------------------------------------


class _Account(TypedDict):
    age: AGE
    acct: IBAN


_COLUMN_WORDS = DANISH.with_sentences(
    {"invalid_value": "{input}: {reason}.", "invalid_answer": "Svaret er forkert: {reason}."},
    errors={"value_error": "forkert værdi", "column_missing": "kolonnen {column} mangler"},
)
_GOOD = {"age": 20, "acct": "DK1"}
_COLUMN_FAULTS = [
    ({**_GOOD, "age": 3}, "'age': det skal være mindst 18"),
    ({**_GOOD, "acct": "SE1"}, "'acct': forkert værdi"),
    ({**_GOOD, "acct": "DK123"}, "'acct': forkert værdi"),
    ({"acct": "DK1"}, "kolonnen age mangler"),
]


@pytest.mark.parametrize(
    "form", [lambda row: [row], lambda row: pl.DataFrame([row])], ids=["rows", "frame"]
)
@pytest.mark.parametrize(
    ("row", "said"),
    _COLUMN_FAULTS,
    ids=["a limit", "a host's type", "a ValueError", "no column"],
)
def test_an_error_in_a_callers_table_names_its_column(
    form: Any, row: dict[str, Any], said: str
) -> None:
    problem = _refused(Table[_Account], form(row))

    assert problem.ctx["errors"][0]["ctx"]["column"] == problem.ctx["column"]
    assert _COLUMN_WORDS.words(problem) == f"'age' kan ikke bruges: {said}."


@pytest.mark.parametrize(
    ("row", "said"),
    _COLUMN_FAULTS,
    ids=["a limit", "a host's type", "a ValueError", "no column"],
)
def test_an_error_in_a_constant_or_an_answers_table_names_its_column(
    row: dict[str, Any], said: str
) -> None:
    @node("ask", title="Ask", description="For a test.", asks=True)
    def ask(rows: Table[_Account]) -> Table[_Account]:
        raise Ask("Accounts?")

    (constant,) = Graph.compile(
        make_graph(ask, constants={"ask.rows": [row]}), registry_of(ask)
    ).problems
    waiting = Graph.compile(make_graph(ask), registry_of(ask)).run_sync({"rows": [_GOOD]})
    with pytest.raises(InvalidCallError) as refused:
        waiting.with_answers({waiting.waiting[0].id: [row]})
    (answer,) = refused.value.problems

    assert _COLUMN_WORDS.words(constant) == f"rows: {said}."
    assert _COLUMN_WORDS.words(answer) == f"Svaret er forkert: {said}."


def test_a_number_that_is_not_finite_in_a_bare_table_names_its_column() -> None:
    worded = DANISH.with_sentences(errors={"finite_number": "tallet er uendeligt"})

    problem = _refused(Table, [{"a": math.inf}])

    assert worded.words(problem) == "'age' kan ikke bruges: 'a': tallet er uendeligt."


@pytest.mark.parametrize(
    ("sentence", "words", "said"),
    [
        ("{column} i {graph_input}: {reason}.", "mindst {ge}", "age i age: mindst 18."),
        ("{graph_input}: {reason}.", "{column} mindst {ge}", "age: age mindst 18."),
    ],
    ids=["the sentence", "the error's words"],
)
def test_a_column_the_host_names_itself_is_named_once(sentence: str, words: str, said: str) -> None:
    worded = PROBLEMS.with_sentences(
        {"invalid_input": sentence}, errors={"greater_than_equal": words}
    )

    assert worded.words(_refused(Table[_Account], [{**_GOOD, "age": 3}])) == said


def test_the_column_is_a_dash_in_an_errors_words_where_there_is_none() -> None:
    worded = DANISH.with_sentences(errors={"greater_than_equal": "{column}: mindst {ge}"})

    assert worded.words(_refused(AGE, 3)) == "'age' kan ikke bruges: –: mindst 18."


#: The runs of ``read`` below that conductor 3.0.1 saved, given the texts "pen" and "cup". The error of each has its
#: column in its ``loc`` and in the problem's ``ctx``, and not in its own.
_SAVED_BY_3_0_1 = {
    "no column": """{"format":1,"graph":"fa47da536468b677","ended_early":{"status":"failed","cause":{"type":"invalid_output","loc":["read"],"msg":"The node's return doesn't fit its outputs: the column 'price' is missing, and the row type needs it. Fix what the node returns.","ctx":{"reason":"the column 'price' is missing, and the row type needs it","output":"result","errors":[{"type":"column_missing","loc":[0,"price"],"msg":"the column 'price' is missing, and the row type needs it"}],"column":"price"}}},"max_items":null,"inputs":{"text":"pen"},"outcomes":{},"reusable":{},"complete":[]}""",
    "a limit": """{"format":1,"graph":"fa47da536468b677","ended_early":{"status":"failed","cause":{"type":"invalid_output","loc":["read"],"msg":"The node's return doesn't fit its outputs: column 'price': Input should be greater than or equal to 1. Fix what the node returns.","ctx":{"reason":"column 'price': Input should be greater than or equal to 1","output":"result","errors":[{"type":"greater_than_equal","loc":[0,"price"],"msg":"column 'price': Input should be greater than or equal to 1","ctx":{"ge":1}}],"column":"price"}}},"max_items":null,"inputs":{"text":"cup"},"outcomes":{},"reusable":{},"complete":[]}""",
}


class _Priced(TypedDict):
    item: str
    price: Annotated[int, Param(ge=1)]


@pytest.mark.parametrize(
    ("saved", "errors", "said"),
    [
        ("no column", {"column_missing": "kolonnen {column} mangler"}, "kolonnen price mangler"),
        ("no column", {}, "the column 'price' is missing, and the row type needs it"),
        ("a limit", {"greater_than_equal": "mindst {ge}"}, "'price': mindst 1"),
        ("a limit", {"greater_than_equal": "{column} mindst {ge}"}, "price mindst 1"),
    ],
)
def test_an_error_in_a_table_that_conductor_3_0_1_saved_names_its_column(
    saved: str, errors: dict[str, str], said: str
) -> None:
    """``value_error`` is worded in each, and its words are never used for an error of another type."""

    @node("read", title="Read", description="For a test.")
    def read(text: str) -> Table[_Priced]:
        return pl.DataFrame()

    worded = PROBLEMS.with_sentences(
        {"invalid_output": "Trinnet gav {reason}."},
        errors={"value_error": "forkert værdi", **errors},
    )
    run = Run.from_json(_SAVED_BY_3_0_1[saved], Graph.compile(make_graph(read), registry_of(read)))

    assert run.cause is not None
    assert worded.words(run.cause) == f"Trinnet gav {said}."


_Unnamed = TypedDict("_Unnamed", {"": AGE})


@pytest.mark.parametrize(
    ("hint", "table", "error_type"),
    [
        (Table[_Unnamed], pl.DataFrame({"a": [1]}), "column_missing"),
        (Table[_Unnamed], pl.DataFrame({"": [None]}), "column_blank"),
        (Table[_Unnamed], [{"": 3}], "greater_than_equal"),
        (Table, [{"": 20}, {"": "x"}, {"": 3}], "cell_changed"),
        (Table, [{"": math.inf}], "finite_number"),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_a_column_with_an_empty_name_is_the_place_of_its_error(
    hint: Any, table: Any, error_type: str
) -> None:
    problem = _refused(hint, table)
    (error,) = problem.ctx["errors"]

    assert (error["type"], error["loc"][-1], error["ctx"]["column"]) == (error_type, "", "")
    assert problem.ctx["column"] == ""
    assert "'': nej" in DANISH.with_sentences(errors={error_type: "nej"}).words(problem)
