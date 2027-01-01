"""Problems: how conductor tells a person that something is wrong.

Whatever goes wrong, conductor reports it the same way, as a ``Problem``. A problem has a type such as
``unknown_input``, a place, a message for whoever builds the graph, and the values the message was made from. So a host handles one
model, whether the fault is in a graph, in a call or in a run.

Each kind of problem is a small function that writes its message, and calling it makes the problem. The kinds live
in one module for each section of the problems page:

- ``compile_problems``: faults in a graph, found when it is compiled.
- ``call_problems``: a call that conductor refuses.
- ``run_problems``: why a run stopped.
- ``reading_problems``: a run that can't give what is read of it.
- ``declaration_problems``: faults in how a node or a type is declared.

Code that reports a problem imports the module and calls the kind, like ``compile_problems.cycle(node_id)``.

A host's own sentences are kept by a catalogue (``ProblemCatalogue.with_sentences``). ``sentences.py`` checks and fills
them, and ``error_types.py`` lists the types of the errors in ``ctx.errors``.

The exceptions conductor raises live here too, in ``errors.py``, which says who meets which one and when. Every kind,
with an example of each, is on the problems page: ``python -m conductor.about problems``.
"""

from . import call_problems, compile_problems, declaration_problems, reading_problems, run_problems
from .catalogue import PROBLEMS
from .declaration_problems import DECLARATION_PROBLEMS
from .error_types import (
    OWN_ERRORS,
    RECORD_SENTENCES,
    ConstantMessage,
    error_keys,
    known_error_types,
)
from .errors import (
    LOGGER,
    CellFault,
    ExternalError,
    InvalidCallError,
    NodeDeclarationError,
    NodeError,
    NodeTracebackError,
    RunError,
    argument_errors,
    arguments_reason,
    author_code_problem,
    bool_is_not_a_number,
    cell_became_text,
    cell_not_kept,
    cell_of_another_type,
    cell_type_not_kept,
    conductor_error,
    in_conductors_words,
    is_conductor_error,
    no_json_form,
    number_is_not_a_date,
    raised_again,
    saved_lists_disagree,
    seconds_to_wait,
    set_has_no_order,
    shape_error,
    shape_problem,
    value_free_errors,
)
from .type import Problem, ProblemCatalogue, ProblemKind

__all__ = [
    "CellFault",
    "DECLARATION_PROBLEMS",
    "ExternalError",
    "InvalidCallError",
    "LOGGER",
    "NodeDeclarationError",
    "NodeError",
    "NodeTracebackError",
    "OWN_ERRORS",
    "RECORD_SENTENCES",
    "ConstantMessage",
    "PROBLEMS",
    "Problem",
    "ProblemCatalogue",
    "ProblemKind",
    "RunError",
    "call_problems",
    "compile_problems",
    "declaration_problems",
    "reading_problems",
    "run_problems",
    "author_code_problem",
    "seconds_to_wait",
    "bool_is_not_a_number",
    "cell_not_kept",
    "cell_became_text",
    "cell_of_another_type",
    "cell_type_not_kept",
    "conductor_error",
    "error_keys",
    "known_error_types",
    "in_conductors_words",
    "is_conductor_error",
    "no_json_form",
    "number_is_not_a_date",
    "raised_again",
    "saved_lists_disagree",
    "set_has_no_order",
    "argument_errors",
    "arguments_reason",
    "shape_error",
    "shape_problem",
    "value_free_errors",
]
