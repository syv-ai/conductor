"""Reading a value that enters a graph, where JSON could have come instead.

A caller's graph inputs and a person's answers may come from Python or over HTTP, a graph record's constants
and defaults are JSON, and a node's own default is written into a record, and all must read the same. So such a
value is read strictly, the way its JSON text would be: ``True`` is a ``bool`` and ``"yes"`` is refused, ``3`` is an
``int`` and ``"3"`` is refused, and a ``date`` may be given as a ``date`` or as its ISO text. A saved run is read as
strictly, by its own reader, which also reads a float that isn't finite back from its text.

A value is read by one of its type's two checks. ``read_as_argument`` reads it as an input is read, by the type's
``argument_validator``: a caller's graph input, a constant, a default, a decline's reason. ``read_as_output`` reads it
as what a node gives is read, by its ``output_validator``: a person's answer, an ``Ask``'s choices and default, and a
value ``make_graph`` writes into a record.

Two things have no JSON form here. A set has no order (``set_has_no_order``), and a frame is a value only where
its type is a table, which reads it as it is. Anything else pydantic can't write, such as an object held in
memory, is ``no_json_form``. And a number that enters is finite: ``inf`` and ``nan`` are refused here with
pydantic's ``finite_number``, though what a node computes may hold them. Every refusal here is pydantic's
``ValidationError``, as a type's own is, so a caller handles one kind of error.

A table is the one type that is read as it is. In JSON a ``datetime`` is text, and a column that names no type would
keep the text, where a table's cell never becomes another value. So a frame and rows are read from Python, once, and the
table is told that someone gives them (``GIVEN``), since a cell of theirs may be its type's JSON, as an enum's text is. A
table inside another value goes through JSON with it, and is refused if a cell of it didn't survive that
(``check_tables_inside``).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Iterator, Mapping
from types import MappingProxyType
from typing import Any, Final, get_args, get_origin, get_type_hints

import polars as pl
from pydantic import RootModel, ValidationError
from pydantic_core import PydanticCustomError, PydanticSerializationError, SchemaValidator

from conductor._internal.base import (
    READ_BY_NAME,
    Loc,
    finite_json_text,
    holds_a_set,
    is_json_data,
    value_parts,
)
from conductor._internal.problem import no_json_form, set_has_no_order

from .type import Type, json_by_its_class

#: The pydantic context of a value a caller or a person gives in Python and that is read as it is. A table reads its
#: rows by it (``table/read.py``). It is empty, so a host's own check that asks for its context finds none.
GIVEN: Final[Mapping[str, Any]] = MappingProxyType({})


def read_as_argument(value_type: Type, value: Any) -> Any:
    """Reads ``value`` strictly by ``value_type``'s ``argument_validator``, as the same value sent as JSON text is
    read: a caller's graph input, a constant or a default.

    Raises:
        ValidationError: See ``_read``.
    """
    return _read(value_type, value_type.argument_validator, value)


def read_as_output(value_type: Type, value: Any) -> Any:
    """Reads ``value`` strictly by ``value_type``'s ``output_validator``, as the same value sent as JSON text is
    read: a person's answer, or a value written into a record.

    Raises:
        ValidationError: See ``_read``.
    """
    return _read(value_type, value_type.output_validator, value)


def _read(value_type: Type, validator: SchemaValidator, value: Any) -> Any:
    """Reads ``value`` by ``value_type`` strictly with ``validator``, one of the type's two checks: a table as it is, and
    any other value from its JSON text (``read_entering_value``). Either way each check of a host's runs once.

    Raises:
        ValidationError: As ``read_entering_value`` raises it, with the type's id as its title, ``finite_number`` for a
            table with a number that isn't finite, at its column, or ``table_cell_not_kept`` for a table inside
            ``value`` with a cell its JSON would make another value.
    """
    title = value_type.id
    if not _is_read_as_it_is(value_type, value):
        read = read_entering_value(validator, value, title=title)
        # a table of no rows has no cell to lose
        if (
            value_type.holds_a_table
            and not is_json_data(value)
            and any(isinstance(part, pl.DataFrame) and part.height for part in value_parts(read))
        ):
            check_tables_inside(value_type, value)
        return read
    read = _checked(
        title,
        value,
        lambda: validator.validate_python(value, strict=True, context=GIVEN, **READ_BY_NAME),
    )
    if isinstance(read, pl.DataFrame) and (column := _column_not_finite(read)) is not None:
        raise ValidationError.from_exception_data(
            title, [{"type": "finite_number", "loc": (column,), "input": value}]
        )
    return read


def _is_read_as_it_is(value_type: Type, value: Any) -> bool:
    """Whether ``value`` is a frame given for a table or a union with one, or a table in any form but its JSON."""
    if isinstance(value, pl.DataFrame):
        return any(Type(option).row is not None for option in value_type.options)
    return value_type.row is not None and not (isinstance(value, Mapping) and is_json_data(value))


def check_tables_inside(value_type: Type, value: Any) -> None:
    """Refuses ``value``, which its type takes, if a table inside it has a cell its JSON makes another value
    (``Type.check_given``). A value for a type with no table in it is never refused.

    Raises:
        ValidationError: ``table_cell_not_kept`` at the first such table, or ``no_json_form`` for an iterator, which can
            be read only once.
    """
    if (found := _table_refused(value_type, value)) is not None:
        loc, refusal = found
        raise ValidationError.from_exception_data(
            value_type.id, [{"type": refusal, "loc": loc, "input": value}]
        )


def _table_refused(value_type: Type, value: Any) -> tuple[Loc, PydanticCustomError] | None:
    """Returns the first table inside ``value`` that ``check_given`` refuses, by its place, with the refusal.

    It goes where the type says a table is, and looks at nothing else. Of a union it is refused only if each member with
    a table in it refuses it, since which one reads the value isn't known yet.
    """
    if not value_type.holds_a_table or is_json_data(value):
        return None
    if isinstance(value, Iterator):
        return (), no_json_form(
            "the rows of a table inside another value can't come from an iterator: give a list of them"
        )
    if value_type.row is not None:
        try:
            value_type.check_given(value)
        except PydanticCustomError as refusal:
            return (), refusal
        return None
    if len(value_type.options) > 1:
        members = [
            member for option in value_type.options if (member := Type(option)).holds_a_table
        ]
        refused = [_table_refused(member, value) for member in members]
        return refused[0] if all(refused) else None
    if (hidden := _table_not_found(value_type, value)) is not None:
        return (), hidden
    for step, part_type, part in _parts_by_type(value_type, value):
        if (found := _table_refused(part_type, part)) is not None:
            return (step, *found[0]), found[1]
    return None


def _table_not_found(value_type: Type, value: Any) -> PydanticCustomError | None:
    """Returns the refusal of ``value`` if none of its type's fields with a table in them is there, and something JSON
    would change is where the type has no field. A check of the host's may make the table of that."""
    tables = [name for name, field in value_type.fields.items() if Type(field).holds_a_table]
    if isinstance(value, Mapping):
        absent = [name for name in tables if name not in value]
        outside: Any = {key: part for key, part in value.items() if key not in value_type.fields}
    else:
        absent, outside = [name for name in tables if not hasattr(value, name)], value
    if not tables or absent != tables or is_json_data(outside):
        return None
    return no_json_form(
        f"it has no '{tables[0]}', which is or has a table, and it holds a value JSON has no kind for where its type"
        " has no field, such as a date: give that value as text"
    )


def _parts_by_type(value_type: Type, value: Any) -> Iterator[tuple[int | str, Type, Any]]:
    """Yields each value directly inside ``value``, given for ``value_type``: its place, the type it is read by, and
    itself. A value of another shape than the type's gives none."""
    hint = value_type.options[0]
    origin, arguments = get_origin(hint) or hint, get_args(hint)
    named_tuple = get_type_hints(origin, include_extras=True) if hasattr(origin, "_fields") else {}
    fields = value_type.fields or named_tuple
    if isinstance(value, RootModel):
        value = value.root
    if isinstance(origin, type) and issubclass(origin, RootModel):
        yield "root", Type(fields["root"]), value
    elif isinstance(value, Mapping):
        types = fields or dict.fromkeys(value, arguments[-1] if arguments else Any)
        yield from ((str(key), Type(types[key]), value[key]) for key in types if key in value)
    elif value_type.fields:
        yield from (
            (name, Type(field), getattr(value, name, None)) for name, field in fields.items()
        )
    elif isinstance(value, Iterable):
        if value_type.item is not None:
            items: Iterable[Any] = itertools.repeat(value_type.item.hint)
        elif named_tuple:
            items = named_tuple.values()
        else:
            one_type = origin is not tuple or arguments[-1] is Ellipsis
            items = itertools.repeat(arguments[0]) if one_type else arguments
        parts = zip(items, value, strict=False)
        yield from ((i, Type(hint), part) for i, (hint, part) in enumerate(parts))


def read_entering_value(validator: SchemaValidator, value: Any, *, title: str) -> Any:
    """Reads a value that enters a graph strictly by a bare validator, held to the rules of such a value.

    It reads ``value`` the way ``validator`` reads the same value sent as JSON text, with every rule this module
    names: a number that isn't finite, a set and a value with no JSON form are refused, a host's object is
    written by its own class's schema, and each field of a host's model or dataclass is written and read under its
    name, never an alias (``WRITE_BY_NAME``, ``READ_BY_NAME``). ``read_as_argument`` and ``read_as_output`` read a value by a type through
    it. A type's choices are read by it too (``declared_choices``), since a choice is given as an answer is, by a
    validator that may hold more checks than the type's own.

    The value is written as JSON text (``json_text``) and read back strictly, a host's object written by its own
    class's schema (``json_by_its_class``), as a value of its type is. A number in it must be finite: pydantic's
    parser reads the text with ``allow_inf_nan=False``, so ``inf`` and ``nan`` are refused at any depth, whatever
    the type, ``Any`` and a host's model included, with pydantic's own ``finite_number``. Their texts,
    ``"Infinity"`` and ``"NaN"``, are text, which a ``float`` refuses. A dict's key is held to it too, once the
    validator has read it.

    A host's own check may raise something other than pydantic's error, such as ``float(None)``'s ``TypeError``.
    That is a refusal too, as ``Type.takes_value`` reads it: a ``ValidationError`` with ``value_error``.

    Args:
        validator: The check the value is read by.
        value: The value given.
        title: The title of a refusal, such as the type's id.

    Raises:
        ValidationError: The validator refuses the value, ``finite_number`` for a number in it that isn't finite,
            ``set_has_no_order`` if the value has a set in it, or ``no_json_form`` if it can't be written as JSON,
            a frame among them.
    """
    text = written_as_json(title, value, lambda: finite_json_text(value, title, fallback=_written))
    read = _checked(
        title, value, lambda: validator.validate_json(text, strict=True, **READ_BY_NAME)
    )
    # A dict's key is text in the JSON, so the text can't show a key that isn't finite, like dict[float, str]'s
    # "Infinity", until the validator has read it. A saved run is read by its own reader, so it may keep such keys.
    finite_json_text(
        [key for part in value_parts(read) if isinstance(part, dict) for key in part], title
    )
    return read


def _checked(title: str, value: Any, check: Callable[[], Any]) -> Any:
    """Returns what ``check``, a call of a validator on ``value``, gives.

    A host's own check may raise something other than pydantic's error where pydantic would refuse, such as
    ``float(None)``'s ``TypeError``, as ``Type.takes_value`` says. That is a refusal too, so it is raised as a
    ``ValidationError`` with ``value_error``, titled ``title``.
    """
    try:
        return check()
    except ValidationError:
        raise
    except Exception as error:  # noqa: BLE001  a host's own check, which may raise anything
        raise ValidationError.from_exception_data(
            title, [{"type": "value_error", "loc": (), "input": value, "ctx": {"error": error}}]
        ) from None


def _column_not_finite(frame: pl.DataFrame) -> str | None:
    """The first float column of ``frame`` with a ``NaN`` or an infinite cell, or ``None`` when it has none."""
    floats = frame.select(pl.col(pl.Float32, pl.Float64))
    held = floats.select((~pl.all().is_finite()).any())
    return next((column for column in held.columns if held[column].item()), None)


def _written(value: Any) -> Any:
    """Writes an object pydantic can't write by itself, by its own class's schema (``json_by_its_class``): what
    ``to_json`` calls as its ``fallback`` here.

    Raises:
        PydanticCustomError: ``no_json_form`` for a frame, which is a value only where the type is a table.
        TypeError: The object's class has no schema that writes it.
    """
    if isinstance(value, pl.DataFrame):
        raise no_json_form(
            "a frame is read as it is only where a run is given it for a table, or a union with one; anywhere else, such"
            " as a constant or a choice, give its rows as a list with one object per row"
        )
    return json_by_its_class(value)


def written_as_json[T](title: str, value: Any, write: Callable[[], T]) -> T:
    """Calls ``write``, which writes ``value`` as JSON, and returns what it gives, or refuses a value with no JSON
    form.

    A value JSON can't hold is refused with pydantic's ``ValidationError``, as a type refuses a value, so a caller
    handles one kind of error. The two readers here write a value through it, and so does the validator of an
    answer a host keeps. A set is looked for first, since pydantic writes it as an array by itself (``holds_a_set``).

    Args:
        title: The title of the error, such as the type's id.
        value: The value written.
        write: Writes ``value``. It may raise ``PydanticSerializationError``, which is ``no_json_form``, or a
            refusal of its ``fallback``, such as a frame where the type is no table.

    Raises:
        ValidationError: ``set_has_no_order``, ``no_json_form`` or the fallback's refusal, with an empty ``loc``,
            or whatever ``write`` raises as one.
    """
    try:
        if holds_a_set(value):
            raise set_has_no_order()
        return write()
    except PydanticSerializationError:
        refused = no_json_form()
    except PydanticCustomError as error:
        refused = error
    raise ValidationError.from_exception_data(title, [{"type": refused, "loc": (), "input": value}])
