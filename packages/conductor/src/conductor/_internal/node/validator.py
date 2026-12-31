"""Checking what a node's developer gives: the arguments of ``@node``, and what the node's own code returns, its function
on each call, its hooks when a graph is compiled, and its upgrades.

``DeclarationValidator`` checks the arguments of ``@node``, ``subgraph`` and ``NodeRegistry`` when the node or the
registry is declared, and of the registry's methods. ``tags="abc"`` is refused, since ``tags`` is a list or tuple of text, and so is a date in
``extra``, which is JSON a host is shown.

``ReturnValidator`` checks what a node's function returns, and turns it into the node's outputs by name. Say
``shout(line: str) -> str`` returns ``"B!"``. The validator gives ``{"result": "B!"}``. If it returns ``3``
instead, the call fails with an ``invalid_output`` problem on the output ``result``.

Values are checked strictly. A value that already has the right class is kept as it is, a dict becomes a model,
but ``"12"`` is never an ``int``. A node with several outputs returns a dataclass with no ``@host_type``, or
a mapping when a ``compute_outputs`` hook gave its outputs. Its whole return is checked in one go, by the rules a
person's answer to the node is checked by too (``outputs_schema``), and only the first fault is reported: a fault in
the shape before a fault in a value. ``SKIPPED`` is a branch's whole value, or an item of a ``Series``. Inside any
other value it has no JSON form, and the return isn't walked for it: the run is refused when it is saved
(``run_unwritable``).

``HookValidator`` checks what a ``compute_added_inputs`` or ``compute_outputs`` hook returns, and turns it into
ports. Say a node's ``compute_outputs`` hook, given ``names="a,b"``, returns ``{"a": str, "b": (int, 0)}``. The
node gets two outputs, ``a: str``, and ``b: int`` with the default 0. Each port is held to the same rules as one
``@node`` declares. A hook that returns ``{"a.b": str}`` fails, since ``a.b`` isn't a valid name.

``EventValidator`` checks a value a node hands to ``emit`` against its registry's ``event_type``. It is built
when the registry is declared, so a type conductor can't check or write as JSON is refused there.

``RewriteValidator`` checks what the ``rewrite`` of a node's ``Upgrade`` returns, when ``registry.upgrade`` moves a
graph record to a newer version of the node. It must be a dict of input name to value, and each value is written as
JSON.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Coroutine, Mapping, Sequence
from typing import Annotated, Any, TypedDict

from annotated_types import Ge
from pydantic import (
    AfterValidator,
    BeforeValidator,
    ConfigDict,
    InstanceOf,
    JsonValue,
    PlainValidator,
    StrictStr,
    TypeAdapter,
    ValidationError,
    create_model,
    with_config,
)
from pydantic.errors import PydanticUserError
from pydantic_core import ErrorDetails, PydanticCustomError, SchemaValidator, core_schema

from conductor._internal.base import (
    READ_BY_NAME,
    REQUIRED,
    SKIPPED,
    ConductorModel,
    Name,
    Validator,
    finite_json_text,
)
from conductor._internal.port import (
    DeclaredInputValidator,
    DeclaredOutputValidator,
    Port,
    ReturnShape,
    outputs_schema,
)
from conductor._internal.problem import (
    ConstantMessage,
    InvalidCallError,
    NodeDeclarationError,
    argument_errors,
    arguments_reason,
    call_problems,
    compile_problems,
    conductor_error,
    declaration_problems,
    in_conductors_words,
    run_problems,
    shape_error,
)
from conductor._internal.record import WrittenValuesValidator
from conductor._internal.types import NotBlank, Type, written_as_json

from .policy import Policy
from .type import (
    FunctionDefinition,
    HookName,
    NodeDefinition,
    SubgraphDefinition,
    Upgrade,
    version_number,
)


class ReturnValidator(Validator[Any, dict[str, Any]]):
    """A validator for what a node's function returns.

    It checks the returned value against the node's outputs, and returns the outputs by name. A node that returns
    ``SKIPPED`` gets ``SKIPPED`` on every output. A coroutine is refused whatever the outputs' types take, ``Any`` too: it is
    a value nobody awaited, never an output.

    One is built for each node of a compiled graph, on the node's first call.

    Raises (when called):
        InvalidCallError: One ``invalid_output`` problem. It names the output when there is one to name, and never
            quotes the value.
    """

    def __init__(self, return_shape: ReturnShape, outputs: Mapping[str, Port]) -> None:
        """Builds the validator for one node.

        Args:
            return_shape: How the node's function returns its outputs, as ``@node`` read it from its return type.
            outputs: The node's outputs, by name.
        """
        self._outputs = outputs
        # Each output is checked by its type's own validator, not by its schema joined into this one. Two outputs
        # may hold one plain dataclass built under two configs, which pydantic names by one ref. An output a node
        # can't return SKIPPED on must be returned; a branch may be left out of a mapping.
        schemas = {
            name: core_schema.typed_dict_field(
                core_schema.no_info_plain_validator_function(
                    functools.partial(
                        port.whole.output_validator.validate_python, strict=True, **READ_BY_NAME
                    )
                ),
                required=not port.is_branch,
            )
            for name, port in outputs.items()
        }
        self._validate = SchemaValidator(
            outputs_schema(outputs, schemas, return_shape)
        ).validate_python

    def __call__(self, returned: Any) -> dict[str, Any]:
        """Checks what the function returned, and returns the node's outputs by name.

        Raises:
            InvalidCallError: See the class.
        """
        if isinstance(returned, Coroutine):
            raise _refused_shape(
                conductor_error(
                    "not_awaited",
                    "the node returned a coroutine, and nothing awaited it. Write the node as an async def that awaits it",
                    {},
                )
            )
        if returned is SKIPPED:
            return dict.fromkeys(self._outputs, SKIPPED)
        try:
            read: dict[str, Any] = self._validate(returned, strict=True)
        except ValidationError as error:
            raise _first_fault(self._outputs, error, returned) from None
        return read


def _refused_shape(
    fault: ErrorDetails | PydanticCustomError, output: str | None = None
) -> InvalidCallError:
    """Turns a fault in the shape of what a node returned into an ``invalid_output`` error.

    Args:
        fault: The fault, as pydantic gave it, or as the error conductor raises for it.
        output: The output the fault is about, when there is one to name.
    """
    error = shape_error(fault)
    return InvalidCallError(
        [run_problems.invalid_output(reason=error["msg"], output=output, errors=[error])]
    )


def _first_fault(
    outputs: Mapping[str, Port], error: ValidationError, returned: Any
) -> InvalidCallError:
    """Turns the first fault in what a node returned into an ``invalid_output`` error.

    A fault in the return's shape comes first: not the dataclass, not a mapping, an output that isn't a branch is
    ``SKIPPED``, then an output missing from a returned mapping, a key that isn't an output, and two branches with a
    value. A fault in an output's value comes after them. An output missing is pydantic's own ``missing``, at the
    output's name, as an answer to the node gives it, while the reason says it of a return. A key that isn't an
    output is pydantic's ``extra_forbidden``, or ``invalid_key`` for one that isn't text, at ``"[key]"``: such a key
    may be built from data, so it is never quoted, and ``ctx.output`` is left out. A value that an output's type
    refuses is described as the type describes it, with every error pydantic found in that output.
    """

    def about_a_name(fault: ErrorDetails) -> str | None:
        """The reason for a fault about an output's name rather than its value, or ``None``."""
        if len(fault["loc"]) != 1:
            return None
        name = fault["loc"][0]
        if name not in outputs:
            return "a key of the mapping the node returned isn't one of its outputs"
        if fault["type"] == "missing" and isinstance(returned, Mapping) and name not in returned:
            return f"'{name}' is missing from the outputs the node returned"
        return None

    faults = error.errors()
    skipped = next((fault for fault in faults if fault["type"] == "skipped_not_a_branch"), None)
    if skipped is not None:
        return _refused_shape(skipped, str(skipped["loc"][0]))
    first = next((fault for fault in faults if not fault["loc"] or about_a_name(fault)), faults[0])
    if not first["loc"]:
        several = first["type"] == "several_branches_given"
        return _refused_shape(first, shape_error(first)["ctx"]["given"][1] if several else None)
    name = str(first["loc"][0])
    if reason := about_a_name(first):
        # a key that is no output may be built from data, so it is named only as a key, as a key that isn't text is
        output = name if name in outputs else None
        loc = [name] if output else ["[key]"]
        return InvalidCallError(
            [
                run_problems.invalid_output(
                    reason=reason, output=output, errors=[shape_error(first, loc=loc)]
                )
            ]
        )
    return InvalidCallError(
        [
            run_problems.invalid_output(
                output=name, **outputs[name].whole.refusal(error, under=(name,))
            )
        ]
    )


#: Checks what a hook returns: a mapping of valid names, each to a type or to ``(type, default)``.
_HOOK_PORTS = TypeAdapter(dict[Name, Any])


class HookValidator(Validator[Any, dict[str, Port]]):
    """A validator for what one hook of a node returns.

    A hook returns its ports as a mapping of name to type, or to ``(type, default)``. The validator turns each into
    a ``Port``, held to the same rules ``@node`` holds a declared port to. Ports from ``compute_added_inputs`` are
    checked like inputs, with ``DeclaredInputValidator``. Ports from ``compute_outputs`` are checked like outputs,
    with ``DeclaredOutputValidator``.

    Raises (when called):
        InvalidCallError: ``compute_hook_returned_invalid`` problems, each with one error in ``ctx.errors``. There is
            one at each name that isn't a valid name (``not_a_name``). If the hook returned no mapping, there is one
            at the node (``dict_type``). If ``@node`` would refuse a port, its error's ``type`` is that of the
            declaration's problem, like ``default_invalid``, and its message names the port but quotes none of the declaration's
            text, which can quote the default. If the hook gives a name the node declares itself, there is one at
            the node (``added_input_exists``).
    """

    def __init__(self, node_id: str, hook: HookName, taken: frozenset[str]) -> None:
        """Builds the validator for one hook of one node.

        Args:
            node_id: The node's id. The problems name it.
            hook: Which hook it is.
            taken: The names the hook can't give, since the node declares them itself.
        """
        self._node_id = node_id
        self._hook = hook
        self._taken = taken
        self._read_port: type[DeclaredInputValidator | DeclaredOutputValidator] = (
            DeclaredInputValidator if hook == "compute_added_inputs" else DeclaredOutputValidator
        )

    def __call__(self, returned: Any) -> dict[str, Port]:
        """Checks what the hook returned, and returns its ports by name.

        Raises:
            InvalidCallError: See the class.
        """
        try:
            hints = _HOOK_PORTS.validate_python(returned)
        except ValidationError as invalid:
            if not invalid.errors()[0]["loc"]:  # no location: not a mapping
                reason = (
                    f"its {self._hook} hook returned a {type(returned).__name__}, not a mapping of each port's name"
                    " to its type"
                )
                raise InvalidCallError(
                    [
                        compile_problems.compute_hook_returned_invalid(
                            self._node_id, reason=reason, errors=[shape_error(invalid.errors()[0])]
                        )
                    ]
                ) from None
            raise InvalidCallError(
                compile_problems.compute_hook_returned_invalid(
                    self._node_id,
                    str(fault["loc"][0]),
                    reason=f"its {self._hook} hook returned a name a port can't have ({fault['msg']})",
                    errors=[shape_error(fault)],
                )
                for fault in invalid.errors()
            ) from None
        ports: dict[str, Port] = {}
        for name, given in hints.items():
            hint, default = _hint_and_default(given)
            try:
                ports[name] = self._read_port(name, hint)(default)
            # @node would refuse the port, so the hook failed. The declaration's message can quote the default the
            # hook gave, so the problem keeps only its type.
            except NodeDeclarationError as error:
                refused = shape_error(
                    in_conductors_words(
                        error.problems[0].type,
                        "its {hook} hook gave '{name}' a type or a default that @node refuses",
                        {"hook": self._hook, "name": name},
                    )
                )
                raise InvalidCallError(
                    [
                        compile_problems.compute_hook_returned_invalid(
                            self._node_id, reason=refused["msg"], errors=[refused]
                        )
                    ]
                ) from None
        taken = sorted(ports.keys() & self._taken)
        if taken:
            exists = shape_error(
                conductor_error(
                    "added_input_exists",
                    "it adds '{name}', which the node already declares",
                    {"name": taken[0]},
                )
            )
            raise InvalidCallError(
                [
                    compile_problems.compute_hook_returned_invalid(
                        self._node_id, reason=exists["msg"], errors=[exists]
                    )
                ]
            )
        return ports


def _hint_and_default(given: Any) -> tuple[Any, Any]:
    """Splits what a hook returns for one port into its type and its default.

    A hook gives ``(type, default)``, or a type alone. A type alone has no default, so it gets ``REQUIRED``.
    """
    if isinstance(given, tuple) and len(given) == 2:
        return given[0], given[1]
    return given, REQUIRED


class RewriteValidator(Validator[Any, dict[str, JsonValue]]):
    """A validator for what the ``rewrite`` of an ``Upgrade`` returns, for one step of ``registry.upgrade``.

    A rewrite returns the node's constants as a dict of input name to value. The validator
    checks that it is such a dict, and writes each value as the JSON a graph record stores. Say a rewrite returns
    ``{"day": date(2026, 1, 2)}``. The validator gives ``{"day": "2026-01-02"}``.

    Raises (when called):
        InvalidCallError: ``cannot_move_to_version_rewrite_returned_invalid`` at the node, with pydantic's error in
            ``ctx.errors``, if the rewrite returned no dict, or one with a key that isn't text. ``invalid_value`` at the
            node and input for a value that can't be written as JSON.
    """

    def __init__(self, node_id: str, node: str, version: int, target: int) -> None:
        """Builds the validator for one step of one node.

        Args:
            node_id: The node's id in the graph. The problems name it.
            node: The id of its node definition.
            version: The version the step moves from.
            target: The version the step moves to.
        """
        self._node_id = node_id
        self._node = node
        self._version = version
        self._target = target

    def __call__(self, returned: Any) -> dict[str, JsonValue]:
        """Checks what the rewrite returned, and returns it as JSON, by input name.

        Raises:
            InvalidCallError: See the class.
        """
        try:
            values = _REWRITTEN_VALUES.validate_python(returned)
        except ValidationError as invalid:
            first = invalid.errors()[0]
            raise InvalidCallError(
                [
                    call_problems.cannot_move_to_version_rewrite_returned_invalid(
                        self._node_id,
                        node=self._node,
                        version=self._version,
                        target=self._target,
                        reason=f"a {type(returned).__name__}"
                        if not first["loc"]
                        else "a dict with a key that isn't text",
                        errors=[shape_error(first)],
                    )
                ]
            ) from None
        return WrittenValuesValidator(self._node_id)(values)


#: Checks what an ``Upgrade``'s rewrite returns: a dict whose keys are text.
_REWRITTEN_VALUES = TypeAdapter(dict[str, Any])


def node_definition(given: Any) -> NodeDefinition:
    """Takes a node, wherever a developer gives one: to a registry, to ``make_graph`` or as ``replaces=``.

    Raises:
        PydanticCustomError: ``not_a_node``, for anything else.
    """
    if isinstance(given, (FunctionDefinition, SubgraphDefinition)):
        return given
    raise conductor_error(
        "not_a_node",
        "a node is what @node(...) or subgraph(...) makes, and this "
        f"{type(given).__name__} isn't one",
    )


def _given_id(given: Any) -> Any:
    """Returns the id ``@node`` is given, to be checked as a name.

    Raises:
        PydanticCustomError: Pydantic's ``string_type`` if it is the function, as in ``@registry.node`` with no call.
    """
    if callable(given):
        raise in_conductors_words(
            "string_type",
            """this is the function; write the node's id first, as in @registry.node("greet")""",
        )
    return given


def _a_function(given: Any) -> Callable[..., Any]:
    """Takes what ``@node`` is put above, which has a name, as every function and method has.

    A callable object, such as a node that is made already or a ``functools.partial``, has none.

    Raises:
        PydanticCustomError: Pydantic's ``is_instance_of``, for anything else.
    """
    if callable(given) and hasattr(given, "__name__"):
        return given
    raise in_conductors_words(
        "is_instance_of",
        f"this {type(given).__name__} isn't a function or a method",
        {"class": "function"},
    )


def _a_notice(given: Any) -> Any:
    """Takes the text of ``deprecated=``, which ``NotBlank`` then checks.

    Raises:
        PydanticCustomError: Pydantic's ``string_type`` for anything else, such as ``True``, saying what to write.
    """
    if isinstance(given, str):
        return given
    raise in_conductors_words("string_type", ConstantMessage.NOT_WHAT_TO_USE_INSTEAD)


def _finite(extra: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    """Returns ``extra`` if every number in it is finite, by the one rule for a number that enters (``finite_json_text``).

    Raises:
        ValidationError: Pydantic's ``finite_number``, or ``no_json_form`` for one nested too deep, at ``extra``.
    """
    written_as_json("extra", extra, lambda: finite_json_text(extra, "extra"))
    return extra


#: A host's own JSON about a node: a mapping keyed by text, whose numbers are finite.
Extra = Annotated[Mapping[StrictStr, JsonValue], AfterValidator(_finite)]


@with_config(ConfigDict(strict=True))
class DeclarationArguments(TypedDict, total=False):
    """The arguments ``@node`` and ``subgraph`` take, by name, as their signatures declare them.

    Each caller gives only the arguments it has: ``subgraph`` has no ``policy``, hooks or ``asks``. ``function`` is what
    the decorator ``@node(...)`` is put above.
    Each argument's default is in its caller's signature. The id is a name, as a node's id in a graph record is. The
    title and description are text a person reads, so one that is given isn't blank.
    """

    id: Annotated[Name, BeforeValidator(_given_id)]
    title: NotBlank | None
    description: NotBlank | None
    version: Annotated[int, Ge(1)] | None
    category: StrictStr
    tags: Sequence[StrictStr]
    extra: Extra
    docs: StrictStr | None
    policy: InstanceOf[Policy]
    deprecated: Annotated[NotBlank, BeforeValidator(_a_notice)] | None
    compute_added_inputs: Callable[..., Any] | None
    compute_outputs: Callable[..., Any] | None
    replaces: Annotated[NodeDefinition, PlainValidator(node_definition)] | None
    upgrade: Upgrade | None
    asks: bool
    function: Annotated[Any, PlainValidator(_a_function)]


#: Checks the arguments of ``@node`` and ``subgraph``.
DECLARATION_ARGUMENTS = TypeAdapter(DeclarationArguments)


class DeclarationValidator[A](Validator[Mapping[str, Any], A]):
    """The validator for the arguments a developer gives ``@node``, ``subgraph``, ``NodeRegistry`` or one of its methods.

    Each argument is held to its annotation, strictly, so ``tags="abc"``, ``version=True``, ``policy={}`` and
    ``extra={"when": date.today()}`` are refused where the node is declared, never later. ``extra`` is JSON a host is
    shown: its values are JSON values, and a number in it is finite. An ``Upgrade``'s own fields are held to its
    annotations too, so ``Upgrade(renamed_inputs=5)`` is refused here. The id is refused if it isn't a name
    (``not_a_name``), and a title or description that is empty or only whitespace (``blank_text``). What the
    arguments say together, such as whether ``replaces=`` names the same node, is checked after it, by the caller.

    Raises (when called):
        NodeDeclarationError: One ``invalid_declaration_argument``, with every fault in ``ctx.errors`` and in its
            ``reason``. Its ``loc`` is the node's id, or ``()`` when the id itself is refused or there is no id, as
            for a registry. Its text names the node's version, unless the version itself is unknown.
    """

    def __init__(self, declared_with: str, arguments: TypeAdapter[A]) -> None:
        """Builds the validator for one way of declaring.

        Args:
            declared_with: What takes the arguments, such as ``"@node"`` or ``"registry.add"``. The message starts with
                it.
            arguments: Checks the arguments, by name, each by its annotation.
        """
        self._declared_with, self._arguments = declared_with, arguments

    def __call__(self, arguments: Mapping[str, Any]) -> A:
        """Checks ``arguments`` and returns them.

        Raises:
            NodeDeclarationError: See the class.
        """
        try:
            return self._arguments.validate_python(dict(arguments))
        except ValidationError as error:
            faults = [
                {**fault, "loc": [argument, *fault["loc"]]}
                for argument, inside in argument_errors(error, arguments).items()
                for fault in inside
            ]
        # an id that is refused can't place the fault, and a refused version can't name it
        refused = {fault["loc"][0] for fault in faults}
        place = (arguments["id"],) if "id" in arguments and "id" not in refused else ()
        version = arguments.get("version")
        unknown = "version" in refused or (version is None and "replaces" in refused)
        raise NodeDeclarationError(
            declaration_problems.invalid_declaration_argument(
                declared_with=self._declared_with,
                reason=arguments_reason(faults),
                errors=faults,
            ),
            *place,
            version=None if unknown else version_number(version, arguments.get("replaces")),
        )


class EventValidator(Validator[Any, Any]):
    """A validator for a value a node hands to ``emit``, against its registry's ``event_type``.

    It checks the value strictly, as a node's return is checked, so ``"1"`` is no ``int``. It returns the value as
    the type's check gives it, which for a model instance is the instance itself.

    ``NodeRegistry(event_type=...)`` builds one, and every graph compiled against the registry keeps it.

    Attributes:
        event_type: The registry's ``event_type``, such as ``PageRead`` or a union of models.

    Raises (when called):
        InvalidCallError: One ``invalid_event`` problem, which never quotes the value.
    """

    def __init__(self, event_type: Any) -> None:
        """Builds the validator now, so a type conductor can't check or write as JSON is refused where the registry
        is declared.

        A stream writes each value inside an event, a ``ConductorModel``, so a model with one field of the type is
        built here once, and then dropped: whatever pydantic refuses there, such as a type with no JSON form or a
        ``polars.DataFrame``, it would refuse in every stream.

        Raises:
            NodeDeclarationError: ``type_not_supported`` if pydantic can't check ``event_type`` or write it in an
                event.
        """
        self.event_type = event_type
        self._type = Type(event_type)
        try:
            self._validate = self._type.output_validator.validate_python
            create_model("EmittedEvent", __base__=ConductorModel, event=(event_type, ...))
        except PydanticUserError as refused:
            raise NodeDeclarationError(
                declaration_problems.type_not_supported(
                    type=repr(event_type),
                    reason="pydantic can't check it, or can't write it as JSON",
                )
            ) from refused

    def __call__(self, event: Any) -> Any:
        """Returns ``event`` as the type's check gives it.

        Raises:
            InvalidCallError: See the class.
        """
        try:
            return self._validate(event, strict=True)
        except ValidationError as error:
            raise InvalidCallError(
                [run_problems.invalid_event(**self._type.refusal(error))]
            ) from None
