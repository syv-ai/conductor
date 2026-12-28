"""The codec of a graph: what its saved runs are written and read with.

``type.py`` declares every key of a saved run, with what holds for every graph. ``RunCodec`` takes the core schemas
pydantic builds for those classes, and narrows some of their fields to what only one graph knows: the names of its
nodes, inputs and outputs, and the type of each value. Reading a saved run through the codec checks all of that in
one pass.

Pydantic builds the classes' schemas once, for all graphs, so a host that compiles a graph for each run it starts
pays only for the graph's own part.

``saved_type`` is the type an output's value is saved as, and ``where_in`` turns the place of an error in a
saved run into text.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, is_dataclass
from types import MappingProxyType, NoneType, UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints

from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError, ValidationInfo
from pydantic_core import (
    CoreConfig,
    CoreSchema,
    PydanticSerializationError,
    SchemaSerializer,
    SchemaValidator,
    core_schema,
    to_json,
)

from conductor._internal.base import (
    HOSTS_OWN_CLASSES,
    JSON_CORE_CONFIG,
    READ_BY_NAME,
    WRITE_BY_NAME,
    json_typed_dict_schema,
    parts_of,
    place_text,
    schemas_in,
    under_definitions,
    union_of,
    with_definitions,
    with_schemas_in,
)
from conductor._internal.graph import Graph
from conductor._internal.port import Port
from conductor._internal.types import UNTYPED, Type

from .type import SavedOutcomes, SavedReusable, SavedRun


def saved_type(output: Port) -> Type:
    """Returns the type ``output``'s value on one call is saved as, in a saved run and by ``run.outputs_to_json()``.

    For ``shout.result``, a ``str``, it is ``Type(str | None)``, with ``None`` for a call that has no outputs. For a
    ``Series`` it is how a run stores the list (``SeriesItems``, or ``SeriesRows`` for a table), or ``None``.
    """
    return Type(union_of((output.whole.stored_hint, NoneType)))


def _value_schema(value_type: Type, *, output: bool) -> CoreSchema:
    """Returns the core schema a saved run checks and writes one value with.

    A saved run is read strictly, as a value that enters a graph is (``read_as_argument``, ``read_as_output``). A
    graph input is checked by its type's argument check (``Type.argument_schema``), and an output's value by its
    output check (``Type.output_schema``), the one a node's return gets. So ``true`` saved for an ``int`` is refused,
    and so is ``"Yes"`` saved for an output whose type a deploy made a ``bool``. ``_read_back`` says how.

    A pydantic model or a dataclass writes its fields by its own config, whatever schema it sits in. By default that
    writes ``inf`` as ``null``, which a ``float`` field can't read back. So a type with a model or dataclass inside is
    written the way ``Type.to_json`` writes it: first as Python's JSON values, which keep the float, then as text by
    the codec's config. Each field is written under its name, never an alias, and ``run_from_json`` reads it by its
    name, so a field with ``alias``, ``serialization_alias`` or ``validation_alias`` reads back as it was saved,
    whatever the class's config says.

    Args:
        value_type: The value's type.
        output: Whether it is an output's value on one call. Otherwise it is a graph input.
    """
    schema: CoreSchema = _read_back(
        value_type.output_schema if output else value_type.argument_schema, strict=True
    )
    if not _holds_a_model(schema):
        return schema
    as_json = core_schema.plain_serializer_function_ser_schema(
        functools.partial(value_type.serializer.to_python, mode="json", **WRITE_BY_NAME)
    )
    # what pydantic defined beside the type stays beside it
    inner, definitions = under_definitions(schema)
    return with_definitions(core_schema.chain_schema([inner], serialization=as_json), definitions)


#: The texts the codec's config writes a float that isn't finite as (``JSON_CONFIG``).
_NOT_FINITE = ["NaN", "Infinity", "-Infinity"]


#: Ends the name of a definition that is read strictly.
_STRICT = ":strict"


def _read_back(schema: Mapping[str, Any], *, strict: bool) -> Any:
    """Returns a copy of a value's core schema that a saved run reads strictly, and that reads a float that isn't
    finite back from its text.

    The codec's config is strict, and so is the config of each ``TypedDict`` inside the value here, since a
    ``TypedDict`` reads its fields by its own config. A host's own model or dataclass is left as it is, and read by
    its own config, as conductor's rules leave its fields to it (``with_rules``).

    A type that the value uses twice, such as a ``TypedDict``, is defined once beside it, and one definition may be
    used both inside a host's class and outside. So each is declared twice: under its own name, with ``strict=False``,
    which a host's class refers to, and read strictly, under a name of its own (``_STRICT``), which the rest of the
    value refers to. Both read a float that isn't finite back.

    Read strictly, a ``float`` takes only a number, but the codec writes ``inf`` as ``"Infinity"``. So each
    ``float`` here first reads a number strictly, or one of ``"NaN"``, ``"Infinity"`` and ``"-Infinity"`` laxly, as
    the float it stands for. Any other text is refused: ``"3"`` is no ``float``. Then the float is checked by the
    ``float`` as declared, so a limit names itself: ``"-Infinity"`` under ``ge=0`` is ``greater_than_equal``. A lax
    read is a weaker match than a strict one, so beside ``str`` in a union, ``"NaN"`` is the text, as a node
    returned it.

    A table's cells, and a ``Series`` of rows saved as a table, are read by the table's own reader, which reads each
    column strictly too.

    Args:
        schema: The schema to copy.
        strict: Whether each ``TypedDict`` in it is read strictly, and not by the config it was declared with.
    """
    kind = schema["type"]
    if kind in HOSTS_OWN_CLASSES:
        return schema
    if kind == "float":
        # the chain stands for the float in the rest of the schema: it takes the float's ref and how it is written
        as_declared: Any = {key: value for key, value in schema.items() if key != "ref"}
        a_float = core_schema.union_schema(
            [
                core_schema.float_schema(),
                core_schema.chain_schema(
                    [
                        core_schema.literal_schema(_NOT_FINITE),
                        core_schema.float_schema(strict=False),
                    ]
                ),
            ]
        )
        return core_schema.chain_schema(
            [a_float, as_declared],
            ref=schema.get("ref"),
            serialization=schema.get("serialization", core_schema.simple_ser_schema("float")),
        )
    if kind == "definition-ref":
        return {**schema, "schema_ref": schema["schema_ref"] + _STRICT} if strict else schema
    if kind == "definitions":
        inner, declared = under_definitions(schema)
        # the wrapper is copied, so any other key it has, like its metadata, is kept
        return {
            **schema,
            "schema": _read_back(inner, strict=strict),
            "definitions": [
                *(_read_back(one, strict=False) for one in declared.values()),
                *(
                    {**_read_back(one, strict=True), "ref": ref + _STRICT}
                    for ref, one in declared.items()
                ),
            ],
        }
    walked = with_schemas_in(schema, lambda inside, _key: _read_back(inside, strict=strict))
    if strict and "config" in walked:
        walked["config"] = {**walked["config"], "strict": True}
    return walked


def _named_apart(schema: Mapping[str, Any], number: int) -> dict[str, Any]:
    """Returns a copy of a value's core schema whose definitions have names no other value's have: each ``ref``, and
    each reference to it, ends in ``number``.

    Pydantic builds a ``TypedDict`` under the config of the class around it, but names its definition by the
    ``TypedDict`` alone. So one in a model with ``str_strip_whitespace=True`` and the same one in another node's output
    are two schemas of one name, and a codec that has both would read both values by one of them.

    A reference may also be in how a value is written, so ``serialization`` and ``computed_fields`` are copied too.
    """
    copied = with_schemas_in(schema, lambda inside, _key: _named_apart(inside, number))
    for name in ("ref", "schema_ref"):
        if name in copied:
            copied[name] = f"{copied[name]}#{number}"
    if "serialization" in copied:
        copied["serialization"] = _named_apart(copied["serialization"], number)
    for key in ("definitions", "computed_fields"):
        if key in copied:
            copied[key] = [_named_apart(one, number) for one in copied[key]]
    return copied


def _holds_a_model(schema: CoreSchema) -> bool:
    """Returns whether a core schema has a pydantic model or a dataclass anywhere inside it.

    A value is written by its ``serialization`` schema where it has one, so a model there counts too, as in a
    ``PlainSerializer`` whose ``return_type`` is a model.
    """
    return any(part["type"] in HOSTS_OWN_CLASSES for part in parts_of(schema, _with_serialization))


def _with_serialization(part: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    """Returns the schemas inside one part of a core schema that ``_holds_a_model`` walks into: every schema inside
    it (``schemas_in``), and the ``serialization`` schema it is written by, if it has one."""
    inside = [one for one, _ in schemas_in(part)]
    if "serialization" in part:
        inside.append(part["serialization"])
    return inside


def _exact_keys(
    required: Mapping[str, CoreSchema], optional: Mapping[str, CoreSchema] = MappingProxyType({})
) -> CoreSchema:
    """Returns the core schema of a JSON object with a fixed set of keys, each checked by its own schema.

    The object must have every key of ``required``, may have the keys of ``optional``, and may have no other key.
    ``_exact_keys({}, {"lines": a, "shout": b})`` accepts ``{}`` and ``{"shout": ...}``, and refuses
    ``{"other": ...}``.
    """
    schema = json_typed_dict_schema(
        {
            **{name: core_schema.typed_dict_field(one) for name, one in required.items()},
            **{
                name: core_schema.typed_dict_field(one, required=False)
                for name, one in optional.items()
            },
        },
        extra_behavior="forbid",
    )
    # a typed dict reads its fields by its own config, and a saved run is read strictly
    schema["config"] = {**schema.get("config", {}), "strict": True}
    return schema


def _with_fields(schema: Mapping[str, Any], fields: Mapping[str, CoreSchema]) -> dict[str, Any]:
    """Returns a copy of the core schema of a class of ``type.py``, with the fields in ``fields`` checked by the
    schemas given there.

    The class's validators, its config and its other fields stay, and so does the default of a field replaced. The
    copy has no ``ref``, since it is no longer the schema that ``ref`` names.
    """
    copied = {key: value for key, value in schema.items() if key != "ref"}
    if schema["type"] != "model-fields":  # a validator of the class around it, or the class itself
        return {**copied, "schema": _with_fields(schema["schema"], fields)}
    replaced = {}
    for name, checked_by in fields.items():
        field = schema["fields"][name]
        declared = field["schema"]
        inside = {**declared, "schema": checked_by} if declared["type"] == "default" else checked_by
        replaced[name] = {**field, "schema": inside}
    return {**copied, "fields": {**schema["fields"], **replaced}}


@functools.cache
def _declared(saved_class: type[BaseModel]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Returns the core schema pydantic built for a class of ``type.py``, and the definitions it uses, by ``ref``.

    It is the same for every graph, and building it is most of the work, so it is built once.
    """
    return under_definitions(TypeAdapter(saved_class).core_schema)


#: The config of the codec's schema. A type that a value's type refers to, such as a recursive alias or a named alias
#: used twice, is defined beside the classes, not inside one, so it is read by this config and not by theirs
#: (``_SAVED`` in ``type.py``). Strict here too, so ``"no"`` in one is no ``bool``.
_CODEC_CONFIG: CoreConfig = {**JSON_CORE_CONFIG, "strict": True}

#: A call number, or the index of an item: a whole number from 0.
_NUMBER = core_schema.int_schema(ge=0)


@dataclass(frozen=True)
class _SavedOutput:
    """What a node's schemas in the codec depend on for one of its outputs.

    Attributes:
        name: The output's name.
        type: The type its value on one call is saved as (``saved_type``).
        is_series: Whether it is a ``Series``.
        takes_none: Whether the output's type takes ``None``, and whether its items do.
    """

    name: str
    type: Type
    is_series: bool
    takes_none: tuple[bool, bool]


class RunCodec:
    """Writes the saved runs of one graph, and reads them back.

    ``SavedRun`` and the classes inside it say what holds for every graph. The codec's schema is theirs, with the
    fields that depend on the graph narrowed to its own keys and types. For the README graph ``lines -> shout ->
    join``, the codec only accepts a saved run whose ``graph`` is this graph's fingerprint. Its ``inputs`` must have
    the one key ``text``, holding a ``str``. Its ``outcomes`` and ``reusable`` may have no keys but ``lines``,
    ``shout`` and ``join``. Under ``shout``, ``outputs`` has the one key ``result``, a list of ``str | None``.

    The codec makes no class of its own: what it reads is a ``SavedRun``, whatever the graph.
    """

    def __init__(
        self,
        fingerprint: str,
        inputs: Mapping[str, Type],
        outputs: Mapping[str, Mapping[str, Port]],
    ) -> None:
        """Builds the codec's schema.

        Nodes whose outputs have the same names and types share one schema, which the run's schema refers to. A graph
        of 500 nodes has most of them in common.

        Args:
            fingerprint: The graph's fingerprint.
            inputs: The type of each graph input, by name.
            outputs: The outputs of each function node, by the node's name in a saved run.
        """
        run, definitions = _declared(SavedRun)

        def _with_every_input(read: dict[str, Any], info: ValidationInfo) -> dict[str, Any]:
            """Refuses a run that lacks a graph input, unless it was saved from an unfinished graph."""
            if (missing := [name for name in inputs if name not in read]) and info.data.get(
                "unfinished"
            ) is None:
                raise ValidationError.from_exception_data(
                    "inputs",
                    [{"type": "missing", "loc": (name,), "input": read} for name in missing],
                )
            return read

        #: Every schema another one refers to, by its ``ref``: those pydantic made, the values' (``_value``) and
        #: the nodes' (``_shared``).
        self._definitions = dict(definitions)
        #: The schema of each value, by its type and whether it is an output's. Equal types share one.
        self._values: dict[tuple[Type, bool], CoreSchema] = {}
        given = {name: self._value(of_input, output=False) for name, of_input in inputs.items()}
        # by what a node's schemas depend on: each output's name, its type, whether it is a Series, and whether it and
        # its items take None
        of_same_outputs: dict[tuple[_SavedOutput, ...], tuple[CoreSchema, CoreSchema]] = {}
        outcomes, reusable = {}, {}
        for node, node_outputs in outputs.items():
            same_outputs = tuple(
                _SavedOutput(
                    name,
                    saved_type(output),
                    output.is_series,
                    (output.whole.optional, output.type.optional),
                )
                for name, output in node_outputs.items()
            )
            if same_outputs not in of_same_outputs:
                fields = self._by_output(same_outputs)
                takes_none = {output.name: output.takes_none for output in same_outputs}
                number = len(of_same_outputs)
                of_same_outputs[same_outputs] = (
                    self._shared(SavedOutcomes, number, fields, takes_none),
                    self._shared(SavedReusable, number, fields, takes_none),
                )
            outcomes[node], reusable[node] = of_same_outputs[same_outputs]
        #: The schema of what each node may reuse, by the node's name.
        self._reusable = reusable
        names = list(outputs)
        self._schema = with_definitions(
            _with_fields(  # type: ignore[arg-type]  # a core schema is a dict
                run,
                {
                    "graph": core_schema.literal_schema([fingerprint]),
                    "inputs": core_schema.with_info_after_validator_function(
                        _with_every_input, _exact_keys({}, given)
                    ),
                    "outcomes": _exact_keys({}, outcomes),
                    "reusable": _exact_keys({}, reusable),
                    "complete": core_schema.list_schema(core_schema.literal_schema(names))
                    if names
                    else core_schema.list_schema(max_length=0),
                },
            ),
            self._definitions,
        )

    def _value(self, value_type: Type, *, output: bool) -> CoreSchema:
        """Returns the schema of one value (``_value_schema``), its definitions put beside the whole schema's."""
        if (value_type, output) not in self._values:
            schema, definitions = under_definitions(
                _named_apart(_value_schema(value_type, output=output), number=len(self._values))
            )
            self._definitions.update(definitions)
            self._values[value_type, output] = schema  # type: ignore[assignment]  # a core schema is a dict
        return self._values[value_type, output]

    def _by_output(self, outputs: Sequence[_SavedOutput]) -> dict[str, CoreSchema]:
        """Returns the schemas of the fields keyed by a node's outputs, for its ``outcomes`` and ``reusable`` alike."""
        numbers = core_schema.list_schema(_NUMBER)
        return {
            "outputs": _exact_keys(
                {
                    output.name: core_schema.list_schema(self._value(output.type, output=True))
                    for output in outputs
                }
            ),
            "skipped": _exact_keys({}, {output.name: numbers for output in outputs}),
            "skipped_items": _exact_keys(
                {},
                {
                    output.name: core_schema.dict_schema(_NUMBER, numbers)
                    for output in outputs
                    if output.is_series
                },
            ),
        }

    def _shared(
        self,
        saved_class: type[SavedOutcomes],
        number: int,
        fields: Mapping[str, CoreSchema],
        takes_none: Mapping[str, tuple[bool, bool]],
    ) -> CoreSchema:
        """Defines the schema of the nodes with one set of outputs, and returns a reference to it.

        Args:
            saved_class: ``SavedOutcomes`` or ``SavedReusable``.
            number: Which set of outputs of the graph it is, for the definition's name.
            fields: What ``_by_output`` returned for the outputs.
            takes_none: By output name, whether the output's type takes ``None``, and whether its items do.
        """
        declared, definitions = _declared(saved_class)
        self._definitions.update(definitions)
        ref = f"{saved_class.__name__}:{number}"
        self._definitions[ref] = core_schema.no_info_after_validator_function(  # type: ignore[assignment]
            lambda saved: saved.with_nulls_checked(takes_none),
            _with_fields(declared, fields),  # type: ignore[arg-type]  # a core schema is a dict
            ref=ref,
        )
        return core_schema.definition_reference_schema(ref)

    @functools.cached_property
    def _validator(self) -> SchemaValidator:
        return SchemaValidator(self._schema, _CODEC_CONFIG)

    @functools.cached_property
    def _reusable_validator(self) -> SchemaValidator:
        """The validator of what nodes may reuse, by the node's name: the ``reusable`` of a saved run alone."""
        return SchemaValidator(
            with_definitions(_exact_keys({}, self._reusable), self._definitions), _CODEC_CONFIG
        )

    @functools.cached_property
    def _serializer(self) -> SchemaSerializer:
        return SchemaSerializer(self._schema, _CODEC_CONFIG)

    def read(self, saved: str | bytes) -> SavedRun:
        """Checks the JSON text of a saved run, and returns what it holds.

        A field is saved under its name, never an alias (``_value_schema``), so it is read by its name.

        Raises:
            ValidationError: The text isn't a saved run of this graph.
        """
        read: SavedRun = self._validator.validate_json(saved, **READ_BY_NAME)
        return read

    def write(self, saved: SavedRun, include: Mapping[str, Any] | None = None) -> str:
        """Returns a saved run as JSON text, without the keys whose value is their default.

        Args:
            saved: The run, as ``saved_run`` returns it.
            include: The part of it to write, as pydantic's ``include`` picks one. ``None`` writes it all.

        Raises:
            PydanticSerializationError: A value can't be written as JSON.
        """
        return self._serializer.to_json(saved, include=include, exclude_defaults=True).decode()

    def outputs_as_json(self, node: str, saved: SavedOutcomes) -> dict[str, list[Any]]:
        """Returns the ``outputs`` of one node as JSON data, each value as ``write`` writes it.

        Args:
            node: The node's name in a saved run.
            saved: The node's outcomes, as ``saved_outcomes`` returns them.
        """
        written: dict[str, list[Any]] = self._serializer.to_python(
            SavedRun.model_construct(outcomes={node: saved}),
            mode="json",
            include={"outcomes": {node: {"outputs"}}},
        )["outcomes"][node]["outputs"]
        return written

    def reusable_as_json(self, node: str, saved: SavedReusable) -> JsonValue:
        """Returns what one node may reuse as JSON data, as ``write`` writes it. ``None`` if a value has no JSON form.

        Args:
            node: The node's name in a saved run.
            saved: What it may reuse, as ``saved_reusable`` returns it.
        """
        try:
            written: JsonValue = self._serializer.to_python(
                SavedRun.model_construct(reusable={node: saved}),
                mode="json",
                include={"reusable": {node}},
                exclude_defaults=True,
            )["reusable"][node]
        except PydanticSerializationError:
            return None
        return written

    def reusable_from_json(self, node: str, written: JsonValue) -> SavedReusable | None:
        """Returns what ``reusable_as_json`` wrote, read by the node's types now. ``None`` if they refuse it."""
        try:
            read: dict[str, SavedReusable] = self._reusable_validator.validate_json(
                to_json({node: written}, inf_nan_mode="strings"), **READ_BY_NAME
            )
        except ValidationError:
            return None
        return read[node]


def where_in(loc: Sequence[str | int]) -> str:
    """Returns the place of an error in a saved run as text, such as ``"outcomes.g.outputs.result.0"``.

    ``loc`` is the place as pydantic gives it. The text stops at the value found there, and doesn't go into the
    value, since a step inside it may be a key of the value's own dict. So
    ``("outcomes", "g", "outputs", "result", 0, "counts", "ida")`` gives ``"outcomes.g.outputs.result.0"``, where
    the value of ``g.result`` on call 0 is ``{"counts": {"ida": ...}}``. ``("inputs", "text")`` and
    ``("outcomes", "g", "states", 0)`` are kept whole. An empty ``loc`` gives ``"saved_run"``.

    The steps are followed through the fields of ``SavedRun``. A value starts wherever a field declares ``Any``, or a
    type with nothing inside, such as ``str``.
    """
    kept: list[str] = []
    hint: Any = SavedRun
    for step in loc:
        hint = _inside(hint, step)
        if hint is None:
            break
        kept.append(str(step))
    return ".".join(kept) or "saved_run"


def _inside(hint: Any, step: str | int) -> Any:
    """Returns the hint that ``step`` leads to inside ``hint``, or ``None`` when ``hint`` is a value's.

    ``hint`` is one of the hints of the fields of ``SavedRun``. A step that a class doesn't declare leads to ``Any``.
    """
    if get_origin(hint) in (
        Union,
        UnionType,
    ):  # an optional key, ``X | None``: follow ``X``
        (hint,) = (member for member in get_args(hint) if member is not NoneType)
    origin, args = get_origin(hint) or hint, get_args(hint)
    if (fields_of_class := _fields_of(origin)) is not None:
        return fields_of_class.get(str(step), Any)
    if origin in (dict, Mapping):
        return args[1]
    if origin is list:
        return args[0]
    return None


def _fields_of(hint: Any) -> dict[str, Any] | None:
    """Returns the hint of each field of ``hint`` by name, if it is a pydantic model or a dataclass.

    It returns ``None`` for any other hint. The classes of a saved run are models, and ``Unanswered`` inside one is a
    dataclass.
    """
    if isinstance(hint, type) and issubclass(hint, BaseModel):
        return {name: field.annotation for name, field in hint.model_fields.items()}
    if isinstance(hint, type) and is_dataclass(hint):
        return get_type_hints(hint)
    return None


def codec_of(graph: Graph[Any]) -> RunCodec:
    """Returns the codec of ``graph``, which its runs are written as JSON and read back with.

    It is built the first time one of the graph's runs is written or read, and the ``Graph`` keeps it.
    """
    return RunCodec(
        graph.fingerprint,
        inputs={
            **{name: port.whole for name, port in graph._typed_inputs().items()},
            **dict.fromkeys(graph._unfinished.untyped_inputs, UNTYPED),
        },
        outputs={
            place_text(path): node.compiled_node.outputs
            for path, node in graph._blueprint.function_nodes.items()
        },
    )
