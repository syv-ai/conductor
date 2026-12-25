"""How conductor writes a table as JSON.

A table is written as a list of its columns, in order. Each column has a name, a word for the type of its cells,
and the cells themselves::

    {"columns": [{"name": "customer", "type": "str", "values": ["Ann", "Bo"]},
                 {"name": "amount", "type": "float", "values": [12.5, 3.0]}]}

The columns are a list and not an object keyed by name, because a store may give an object's keys back in
another order. A ``bytes`` column's cells are written as base64 text, as all bytes are (``JSON_CONFIG``):
``{"name": "data", "type": "bytes", "values": ["__4="]}``.
"""

from __future__ import annotations

import copy
import datetime
import weakref
from collections.abc import Mapping
from decimal import Decimal
from typing import Any, cast

import polars as pl
from pydantic_core import CoreSchema, SchemaValidator, core_schema

from conductor._internal.base import json_hash, json_typed_dict_schema

#: The cell types a column is written with by name, each with its polars dtype and the schema that converts its
#: cells back from JSON. A column of any other kind, such as a list or a struct, is written with the word ``json``
#: and comes back as the JSON it was written as.
#:
#: Each schema is strict, whatever mode a caller reads the table in. Read laxly, pydantic takes ``true`` as the
#: number 1 and ``0`` as the date 1970-01-01. It changes no ``bytes`` and no ``Decimal`` so.
CELLS: Mapping[type, tuple[Any, CoreSchema]] = {
    bool: (pl.Boolean, core_schema.bool_schema(strict=True)),
    int: (pl.Int64, core_schema.int_schema(strict=True)),
    float: (pl.Float64, core_schema.float_schema(strict=True)),
    str: (pl.String, core_schema.str_schema(strict=True)),
    bytes: (pl.Binary, core_schema.bytes_schema()),
    datetime.date: (pl.Date, core_schema.date_schema(strict=True)),
    datetime.datetime: (pl.Datetime, core_schema.datetime_schema(strict=True)),
    datetime.time: (pl.Time, core_schema.time_schema(strict=True)),
    datetime.timedelta: (pl.Duration, core_schema.timedelta_schema(strict=True)),
    Decimal: (pl.Decimal, core_schema.decimal_schema()),
}

#: The word a column of any other kind is written with.
JSON_WORD = "json"

#: The words a written column gives as its type, each with the type of its cells, such as ``int`` for ``"int"``. The
#: word ``json`` says nothing of its cells.
WORDS: Mapping[str, Any] = {**{kind.__name__: kind for kind in CELLS}, JSON_WORD: Any}

#: The schema of a cell of a column of each word. A cell may be ``None``.
WRITTEN_CELLS: Mapping[str, CoreSchema] = {
    word: core_schema.nullable_schema(CELLS[kind][1] if kind in CELLS else core_schema.any_schema())
    for word, kind in WORDS.items()
}


def _date_or_time_or_text(strict: CoreSchema) -> CoreSchema:
    """Returns the schema of a date or a time that may be given in Python as its text too, as JSON has it.

    Args:
        strict: The strict schema of its type, which takes the text in JSON alone.
    """
    read_text: Any = SchemaValidator(strict).validate_strings

    def from_text(cell: Any) -> Any:
        return read_text(cell) if isinstance(cell, str) else cell

    return core_schema.json_or_python_schema(
        json_schema=strict,
        python_schema=core_schema.no_info_before_validator_function(from_text, strict),
    )


def _read_by(word: str) -> CoreSchema:
    """Returns the schema the cells of a column of ``word`` are checked by: strict, but for a type's own text.

    JSON has no date and no float that isn't finite, so each is written as text. A caller that reads laxly may give
    the text, which pydantic's strict schema refuses.
    """
    strict = WRITTEN_CELLS[word]
    kind = WORDS[word]
    if kind is float:
        not_finite = core_schema.literal_schema(["NaN", "Infinity", "-Infinity"])
        lax: CoreSchema = core_schema.union_schema(
            [strict, core_schema.chain_schema([not_finite, core_schema.float_schema()])],
            custom_error_type="float_type",
        )
    elif kind in (datetime.date, datetime.datetime, datetime.time, datetime.timedelta):
        lax = _date_or_time_or_text(strict)
    else:
        return strict
    return core_schema.lax_or_strict_schema(lax_schema=lax, strict_schema=strict)


#: The pydantic schema of a table's JSON, as the module docstring shows it. Each column's ``type`` word picks the
#: schema its cells are checked by. Each column is read by conductor's config (``json_typed_dict_schema``), so a
#: ``bytes`` column reads its cells from base64 text, as every ``bytes`` value does.
WRITTEN_TABLE = core_schema.typed_dict_schema(
    {
        "columns": core_schema.typed_dict_field(
            core_schema.list_schema(
                core_schema.tagged_union_schema(
                    {
                        word: json_typed_dict_schema(
                            {
                                "name": core_schema.typed_dict_field(core_schema.str_schema()),
                                "type": core_schema.typed_dict_field(
                                    core_schema.literal_schema([word])
                                ),
                                "values": core_schema.typed_dict_field(
                                    core_schema.list_schema(_read_by(word))
                                ),
                            },
                            extra_behavior="forbid",
                        )
                        for word in WRITTEN_CELLS
                    },
                    discriminator="type",
                )
            )
        ),
    },
    extra_behavior="forbid",
)


def written_table(frame: pl.DataFrame) -> dict[str, Any]:
    """Converts a frame to the JSON conductor writes for a table."""
    return written_columns(frame, frame.to_dict(as_series=False))


def written_columns(frame: pl.DataFrame, cells: Mapping[str, list[Any]]) -> dict[str, Any]:
    """Writes a table as JSON from cells that are already converted.

    The column types come from ``frame``, and the values from ``cells``, a list of cells per column name. A caller
    that has already turned the cells into JSON values passes them here, so they are not converted twice.
    """
    columns = []
    for (name, values), dtype in zip(cells.items(), frame.dtypes, strict=True):
        columns.append({"name": name, "type": word_of(dtype), "values": values})
    return {"columns": columns}


def word_of(dtype: Any) -> str:
    """Returns the word a column of the polars type ``dtype`` is written with, such as ``"int"`` for ``pl.Int64``."""
    kind = dtype.to_python()
    return kind.__name__ if kind in CELLS else JSON_WORD


#: The digests ``table_digest`` has worked out, by ``id(frame)``. A frame has no hash, so it can't be a dict key
#: itself. Each entry keeps a weak reference to its frame, which removes the entry when the frame is freed.
_DIGESTS: dict[int, tuple[weakref.ref[pl.DataFrame], str]] = {}


def table_digest(frame: pl.DataFrame) -> str:
    """Returns a short hash of a table's JSON: its column names, cell types and cells.

    The hash is worked out the first time a frame is asked about, and the same frame object gets the same answer
    after that. Say 2,000 calls each receive one 2,000-row table. When a new run checks which calls it can reuse,
    the table is written as JSON once, not 2,000 times.

    Two frames with equal cells get equal hashes. A frame changed in place after its hash was worked out keeps the
    old hash, so a node must not change a table it was given.
    """
    kept = _DIGESTS.get(id(frame))
    if kept is not None and kept[0]() is frame:
        return kept[1]
    digest = json_hash(written_table(frame), 16)
    _keep_digest(frame, digest)
    return digest


def own_copy[V](value: V) -> V:
    """Returns a copy of ``value`` that shares nothing a node can change with it.

    A run gets its own copy of its graph's constants and of the defaults of its graph inputs, once, when it is made.
    So a node that changes a value it was given, which it must not do, can't change a later run of the same graph.

    A frame is copied with ``clone()``. The clone shares the frame's memory until one of them is changed, so it costs
    almost nothing, and it gets the frame's digest, so ``table_digest`` doesn't hash the table again for every run.
    Any other value is copied with ``copy.deepcopy``, which keeps its exact class. Its cost grows with the value's
    size: a few microseconds for a small value, about 10 ms for a 10k-row list of dicts. A frame inside another value
    is cloned too, but its digest is worked out again. A value ``copy.deepcopy`` can't copy raises its ``TypeError``,
    so the run is never made.

    Raises:
        TypeError: ``copy.deepcopy`` can't copy the value.
    """
    if not isinstance(value, pl.DataFrame):
        return copy.deepcopy(value)
    digest = table_digest(value)
    clone = value.clone()
    _keep_digest(clone, digest)
    return cast("V", clone)


def _keep_digest(frame: pl.DataFrame, digest: str) -> None:
    """Stores ``digest`` as the digest of ``frame``, until the frame is freed."""
    key = id(frame)
    _DIGESTS[key] = (weakref.ref(frame, lambda _: _DIGESTS.pop(key, None)), digest)
