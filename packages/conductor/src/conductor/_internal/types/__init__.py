"""Type hints, as conductor reads them.

Every input and output of a node has a type hint, like ``int``, ``list[str]`` or
``Annotated[int, Param(ge=0)]``. Conductor needs more from a hint than Python gives. It needs a name to show a
person, a pydantic schema to check values with, a way to write a value as JSON, and a rule for whether an edge
may join two types. ``Type`` wraps one hint and answers all of these.

The rest of the package supports it. ``Param`` is what a node author adds to a hint: a title, limits like
``ge=0``, choices to pick from. ``Choice`` is one of those choices. A host's own
class goes by its name, or by the id and title ``@host_type`` gives it. ``read_as_argument`` and ``read_as_output`` read a value that enters a graph by its type, strictly,
the way its JSON text would be read, and ``written_as_json`` writes one or refuses it. ``KindByKey`` marks a union of
one-field models, so a mapping is read as the model whose field is its one key.

The files:

- ``type.py``: ``Type``, and which hints a node may declare.
- ``param.py`` and ``choice.py``: ``Param``, and ``Choice`` with the rules a value is held to a type's choices by.
- ``column.py``: ``Column``, the name of a column of a table, which is a ``Literal`` once the row is known.
- ``column_as_a_type_checker_reads_it.pyi``: what a type checker sees for ``Column[R]``, a ``str``.
- ``host_type.py``: ``@host_type``, and the ids and titles of a host's classes, of conductor's own and of Python's.
- ``hint.py``: small helpers that take a hint apart, and ``type_fields``, the fields a class declares.
- ``json_schema.py``: how a type's JSON schema is written, with the limits JSON Schema has no keyword for.
- ``fit.py``: whether an edge may join two types.
- ``fields.py``: one field taken out of a value.
- ``rules.py``: the rules conductor adds to a type's own check, from which ``Type`` builds the check of an argument
  and of an output.
- ``read.py``: ``read_as_argument``, ``read_as_output``, ``output_as_json`` and ``written_as_json``, and ``GIVEN``
  and ``FRAMES_INSIDE``, by which a table knows that its rows are given by a caller, and finds a frame that is inside a
  value.
- ``tables_inside.py``: whether a table inside a value read from its JSON has a cell that became text.
- ``kind_by_key.py``: ``KindByKey``.

The full rules are in the reference: ``python -m conductor.about types``.
"""

from .choice import (
    Choice,
    Choices,
    ChoiceTitles,
    Suggestions,
    choice_key,
    choice_texts,
    choices_in_message,
    choices_schema,
    declared_choices,
    fitting_suggestions,
    one_of,
    pick_texts,
    retitled_choices,
    titles_by_key,
)
from .column import Column
from .fields import UnreadableFieldError, field_of
from .fit import fit
from .hint import (
    a_number,
    alias_value,
    aliased,
    allows_extra,
    declares_fields,
    field_hints,
    hint_parts,
    is_alias,
    is_typed_dict,
    type_fields,
    union_members,
)
from .host_type import NAMES, OWN_TYPES, TYPE_ID, NotBlank, host_type, is_declared
from .json_schema import MadeTitle, takes_null, words_of_choices
from .kind_by_key import KindByKey
from .param import SIZED, Param, as_written, split_hint
from .read import (
    FRAMES_INSIDE,
    GIVEN,
    not_finite,
    output_as_json,
    read_as_argument,
    read_as_output,
    written_as_json,
)
from .rules import not_a_bool
from .type import TABLE_ROW, UNTYPED, Type, TypeRefusal, Walked, json_by_its_class, made_key

__all__ = [
    "FRAMES_INSIDE",
    "GIVEN",
    "NAMES",
    "OWN_TYPES",
    "SIZED",
    "TABLE_ROW",
    "TYPE_ID",
    "UNTYPED",
    "Choice",
    "ChoiceTitles",
    "Choices",
    "Suggestions",
    "Column",
    "KindByKey",
    "MadeTitle",
    "UnreadableFieldError",
    "NotBlank",
    "Param",
    "Type",
    "TypeRefusal",
    "Walked",
    "a_number",
    "alias_value",
    "aliased",
    "allows_extra",
    "as_written",
    "choice_key",
    "choice_texts",
    "choices_in_message",
    "choices_schema",
    "declared_choices",
    "declares_fields",
    "field_hints",
    "field_of",
    "fit",
    "fitting_suggestions",
    "hint_parts",
    "host_type",
    "is_alias",
    "is_declared",
    "is_typed_dict",
    "json_by_its_class",
    "made_key",
    "not_a_bool",
    "not_finite",
    "one_of",
    "output_as_json",
    "pick_texts",
    "read_as_argument",
    "read_as_output",
    "retitled_choices",
    "split_hint",
    "takes_null",
    "titles_by_key",
    "type_fields",
    "union_members",
    "words_of_choices",
    "written_as_json",
]
