"""``Column[R]``, the name of one column of ``Table[R]``, as a type.

A type is a ``Literal`` or ``str`` as soon as its row is known, so the rest of conductor never meets a ``Column``.
Only one whose row is still a type variable is kept as it is written, until an edge fills the variable in.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ForwardRef, Literal

from pydantic import GetCoreSchemaHandler
from pydantic_core import CoreSchema

from conductor._internal.base import AliasAskedAgain

from .hint import READ_AS, field_names, substituted
from .host_type import host_type


# An edge may bring any text to a column whose row isn't known yet. The type is checked again once it is.
@host_type("Column", title="Column", accepts=[str])
class _Column[R]:
    """The name of one column of ``Table[R]``, as ``keyof R`` is in TypeScript.

    Write it on an input beside a table with the same ``R``, for a column that a person picks::

        def sort[R](table: Table[R], by: Column[R]) -> Table[R]:
            return table.sort(by)

    It means the ``Literal`` of the names of ``R``'s columns. For a row with the columns ``name`` and ``amount``,
    ``Column[R]`` is ``Literal["name", "amount"]``, so a graph with any other name doesn't compile, and an editor
    gets the two names as the input's choices. The node gets a plain ``str``, and a type checker sees one too.

    Where ``R`` names no columns, as in a bare ``Table``, ``Column[R]`` is ``str``. A wrong name is then found only
    when the node uses it.
    """

    # Named as a host imports it, since a message about a hint may quote it.
    __module__, __qualname__ = "conductor", "Column"

    def __class_getitem__(cls, row: Any) -> Any:
        """Returns the ``Literal`` of the columns ``row`` names, or ``str`` if it names none.

        A row with a type variable in it, or one written as text, isn't known yet. Its ``Column`` is made again once
        it is (``AliasAskedAgain``).
        """
        if isinstance(row, str):
            row = ForwardRef(row)
        if isinstance(row, ForwardRef) or substituted(row, {}) is not row:
            return AliasAskedAgain(cls, (row,))
        names = field_names(row)
        return Literal[names] if names else str

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        """Returns the schema of a ``Column`` no row was given for, in a class whose fields pydantic reads itself.

        A row left open there reads as its variable's bound, and as text without one.
        """
        return handler(str if source is cls else substituted(source, {}))


if TYPE_CHECKING:  # a type checker sees a Column as the text a node gets
    from .column_as_a_type_checker_reads_it import Column
else:
    Column = _Column

# a bare Column names no row, so it is text
READ_AS[_Column] = str
