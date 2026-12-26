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

Two things have no JSON form here. A set has no order (``set_has_no_order``), and a frame is a value only where its
type is a table. Anything else pydantic can't write, such as an object held in memory, is ``no_json_form``. And a number
that enters is finite: ``inf`` and ``nan`` are refused here with pydantic's ``finite_number``, though what a node
computes may hold them. Every refusal here is pydantic's ``ValidationError``, as a type's own is, so a caller handles one
kind of error.

A table is the one type that is read as it is. In JSON a ``datetime`` is text, and a column that names no type would
keep the text, where a table's cell never becomes another value. So a frame and rows are read from Python, once, and the
table is told that someone gives them (``GIVEN``), since a cell of theirs may be its type's JSON, as an enum's text is.

A table inside another value goes through JSON with it. Rows there are refused if a cell of them became its text
(``check_tables_inside``). A frame there is read as it is (``FramesInside``).
"""

from __future__ import annotations

import functools
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextvars import ContextVar
from typing import Any, Final

import polars as pl
from pydantic import ValidationError
from pydantic_core import (
    ErrorDetails,
    PydanticCustomError,
    PydanticKnownError,
    PydanticSerializationError,
    SchemaValidator,
    from_json,
)

from conductor._internal.base import (
    READ_BY_NAME,
    finite_json_text,
    holds_a_set,
    is_json_data,
    value_parts,
)
from conductor._internal.problem import (
    in_conductors_words,
    no_json_form,
    raised_again,
    set_has_no_order,
)

from .tables_inside import check_tables_inside
from .type import Type, json_by_its_class

#: Whether the value being read is one a caller or a person gives in Python, read as it is. A table reads its rows by it
#: (``table/read.py``). It isn't pydantic's context, which a host's own check may look at and finds to be ``None``.
GIVEN: Final[ContextVar[bool]] = ContextVar("conductor_given", default=False)


class FramesInside:
    """The frames inside one value that is read from its JSON, such as a list of frames given for a ``Series[Table]``.

    A frame has no JSON of its own that keeps every cell. So a key is written in its place, ``{"conductor_frame":
    "<key>"}``, and the table that is read there takes the frame itself by it (``frame_at``), and checks it as a frame
    given alone.

    Two rules keep a key out of every value a host is given. A type whose reading runs a function outside its tables
    takes no frame inside a value (``Type.runs_code_outside_its_tables``). And a value is taken
    only if every frame is found in it as the table read from it (``tables_in``). Each key is in one place, so none is
    left then. A special method of a host's own object, such as ``__getattribute__`` or ``__len__``, may still see a key
    in the object while it is read, before the value is refused.
    """

    _NAME = "conductor_frame"

    def __init__(self) -> None:
        self._frames: dict[str, pl.DataFrame] = {}
        #: The keys a table was given, whether it took the frame or refused it.
        self._given_to_a_table: set[str] = set()
        #: Each table read from a frame, by its ``id``, with the frame's key and the table's type. It is kept here, so
        #: no other object has its ``id``.
        self._read: dict[int, tuple[pl.DataFrame, str, Type]] = {}

    def written(self, value: Any) -> Any:
        """Writes an object pydantic can't write by itself, as ``_written`` does, and a frame as a key."""
        if not isinstance(value, pl.DataFrame):
            return _written(value)
        key = uuid.uuid4().hex
        self._frames[key] = value
        return {self._NAME: key}

    def is_key(self, value: Any) -> bool:
        """Says whether ``value``, read from the JSON, stands for one of the frames."""
        return (
            isinstance(value, Mapping)
            and len(value) == 1
            and isinstance(key := value.get(self._NAME), str)
            and key in self._frames
        )

    def frame_at(self, value: Mapping[str, str]) -> pl.DataFrame:
        """Returns the frame ``value`` stands for, for the table that is read in its place."""
        key = value[self._NAME]
        self._given_to_a_table.add(key)
        return self._frames[key]

    def read_as(self, value: Mapping[str, str], table: Type, frame: pl.DataFrame) -> pl.DataFrame:
        """Returns ``frame``, which the type ``table`` read from the frame ``value`` stands for, as an object of its
        own, by which ``tables_in`` finds it."""
        read = frame.clone()
        self._read[id(read)] = (read, value[self._NAME], table)
        return read

    def tables_in(self, read: Any) -> dict[str, Type] | None:
        """Returns the type of the table each frame was read as, by key, or ``None`` if ``read`` lacks one of them."""
        found = [self._read[id(part)] for part in value_parts(read) if id(part) in self._read]
        tables = {key: table for _, key, table in found}
        return tables if len(tables) == len(self._frames) else None

    def explained_by(self, error: ValidationError) -> bool:
        """Says whether ``error`` is why every frame wasn't read: a table refused it, or a value around it was refused
        before the frame was read, such as a list that is too long. Any other frame is where the type has no table."""
        unexplained = self._frames.keys() - self._given_to_a_table
        for fault in error.errors(include_url=False):
            around = fault["input"]
            if not self.is_key(around):
                unexplained -= {
                    part[self._NAME] for part in value_parts(around) if self.is_key(part)
                }
        return not unexplained

    def as_json(self, data: Any, tables: Mapping[str, Type]) -> Any:
        """Returns ``data``, the JSON the frames were written in, with each frame's own JSON for its key.

        Args:
            data: The JSON data, or a part of it.
            tables: What ``tables_in`` gives for the value read from it.

        Raises:
            PydanticCustomError: ``Type.given_as_json`` can't write a frame.
        """
        if self.is_key(data):
            key = data[self._NAME]
            return tables[key].given_as_json(self._frames[key])
        if isinstance(data, dict):
            return {name: self.as_json(part, tables) for name, part in data.items()}
        return [self.as_json(part, tables) for part in data] if isinstance(data, list) else data


#: The frames inside the value being read, for the tables in it to take (``table/read.py``). ``None`` when a value is
#: read whose type has no table inside, or that isn't given in Python.
FRAMES_INSIDE: Final[ContextVar[FramesInside | None]] = ContextVar(
    "conductor_frames_inside", default=None
)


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
            table with a number that isn't finite, at its column, or ``cell_became_text`` for a table inside
            ``value`` with a cell its JSON would make another value.
    """
    title = value_type.id
    if not _is_read_as_it_is(value_type, value):
        return _read_from_its_json(value_type, validator, value)[1]
    given = GIVEN.set(True)
    try:
        read = _checked(
            title,
            value,
            lambda: validator.validate_python(value, strict=True, **READ_BY_NAME),
        )
    except ValidationError as error:
        # a frame's own cells are Python's, and its refusals are worded for them
        raise error if isinstance(value, pl.DataFrame) else _worded_as_json(error) from None
    finally:
        GIVEN.reset(given)
    if isinstance(read, pl.DataFrame) and (refused := not_finite(read)) is not None:
        raise ValidationError.from_exception_data(
            title, [{"type": refused, "loc": (), "input": value}]
        )
    return read


def _worded_as_json(error: ValidationError) -> ValidationError:
    """Returns ``error``, raised for a value read from Python, in the words pydantic has for the same value in JSON.

    The two differ for a few faults. A row that isn't one "should be a valid dictionary" in Python and "an object" in
    JSON. A fault with words of its own, conductor's or a host's, keeps them.
    """
    faults = error.errors()
    if not any(map(_has_pydantics_words, faults)):
        return error
    return ValidationError.from_exception_data(
        error.title,
        [
            {
                "type": fault["type"],
                "loc": fault["loc"],
                "input": fault["input"],
                "ctx": fault.get("ctx", {}),
            }
            if _has_pydantics_words(fault)
            else raised_again(fault)
            for fault in faults
        ],
        input_type="json",
    )


def _has_pydantics_words(fault: ErrorDetails) -> bool:
    """Whether ``fault`` is of a type pydantic knows, with the message pydantic itself gives one from Python."""
    try:
        return PydanticKnownError(fault["type"], fault.get("ctx")).message() == fault["msg"]  # type: ignore[arg-type]
    except (KeyError, TypeError):
        # a host's own type, or one of pydantic's that a host raised without its ctx
        return False


def output_as_json(value_type: Type, value: Any) -> Any:
    """Returns ``value`` as JSON data that ``value_type`` reads as ``value`` itself, once it takes ``value``.

    It is for an answer a host keeps. What was read is let go, so a check of the host's that changes a value changes it
    once, where the run reads the answer. The value is written once, and the JSON that was read is what is returned: an
    iterator in it gives its items only once.

    Raises:
        ValidationError: As ``read_as_output`` raises it.
        PydanticCustomError: ``Type.given_as_json`` can't write a table.
    """
    if is_json_data(value):
        read_as_output(value_type, value)
        return value
    if _is_read_as_it_is(value_type, value):
        value = list(value) if isinstance(value, Iterator) else value
        read_as_output(value_type, value)
        return value_type.given_as_json(value)
    return _read_from_its_json(value_type, value_type.output_validator, value)[0]()


def _is_read_as_it_is(value_type: Type, value: Any) -> bool:
    """Whether ``value`` is a frame given for a table or a union with one, or a table in any form but its JSON."""
    if isinstance(value, pl.DataFrame):
        return any(Type(option).row is not None for option in value_type.options)
    return value_type.row is not None and not (isinstance(value, Mapping) and is_json_data(value))


def _read_from_its_json(
    value_type: Type, validator: SchemaValidator, value: Any
) -> tuple[Callable[[], Any], Any]:
    """Returns what gives the JSON data of ``value``, and what ``validator``, a check of ``value_type``, reads from it.

    Raises:
        ValidationError: As ``read_entering_value`` raises it. ``no_json_form`` for a frame inside ``value`` where the
            type has no table, or runs a function outside its tables. Or
            ``cell_became_text`` for a table inside ``value`` with a cell that became its text.
    """
    title = value_type.id
    if not value_type.holds_a_table or is_json_data(value):
        text = _text_of(title, value, _written)
        return functools.partial(from_json, text), _read_text(validator, value, text, title)
    frames = FramesInside()
    takes_frames = not value_type.runs_code_outside_its_tables
    text = _text_of(title, value, frames.written if takes_frames else _written)
    inside = FRAMES_INSIDE.set(frames)
    try:
        read = _read_text(validator, value, text, title)
        tables = frames.tables_in(read)
    except ValidationError as error:
        if frames.explained_by(error):
            raise
        tables = None
    finally:
        FRAMES_INSIDE.reset(inside)
    if tables is None:
        raise ValidationError.from_exception_data(
            title, [{"type": _no_frame_here(), "loc": (), "input": value}]
        ) from None
    check_tables_inside(title, value, read)
    return lambda: frames.as_json(from_json(text), tables), read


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
    return _read_text(validator, value, _text_of(title, value, _written), title)


def _text_of(title: str, value: Any, fallback: Callable[[Any], Any]) -> str:
    """Returns the JSON text of ``value``, as ``read_entering_value`` says. ``fallback`` writes what pydantic can't."""
    return written_as_json(title, value, lambda: finite_json_text(value, title, fallback=fallback))


def _read_text(validator: SchemaValidator, value: Any, text: str, title: str) -> Any:
    """Returns what ``validator`` reads from ``text``, the JSON of ``value``, as ``read_entering_value`` says."""
    read = _checked(
        title,
        value,
        lambda: validator.validate_json(text, strict=True, **READ_BY_NAME),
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


def not_finite(frame: pl.DataFrame) -> PydanticCustomError | None:
    """The refusal of a table given with a number that isn't finite: pydantic's own, naming the first float column of
    ``frame`` with a ``NaN`` or an infinite cell. ``None`` when it has none."""
    floats = frame.select(pl.col(pl.Float32, pl.Float64))
    held = floats.select((~pl.all().is_finite()).any())
    column = next((column for column in held.columns if held[column].item()), None)
    if column is None:
        return None
    return in_conductors_words(
        "finite_number", "column '{column}': Input should be a finite number", {"column": column}
    )


def _written(value: Any) -> Any:
    """Writes an object pydantic can't write by itself, by its own class's schema (``json_by_its_class``): what
    ``to_json`` calls as its ``fallback`` here.

    Raises:
        PydanticCustomError: ``no_json_form`` for a frame, which is a value only where the type is a table.
        TypeError: The object's class has no schema that writes it.
    """
    if isinstance(value, pl.DataFrame):
        raise _no_frame_here()
    return json_by_its_class(value)


def _no_frame_here() -> PydanticCustomError:
    """The refusal of a frame where no table is read, or where one inside a value may not take it (``FramesInside``)."""
    return no_json_form(
        "a frame is read as it is only where a run is given it for a table, or a union with one, and inside another"
        " value only if its type has no validator outside its tables; anywhere else, such as a constant or a choice,"
        " give its rows as a list with one object per row"
    )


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
