# ruff: noqa  # a scaffold that wraps private walks, deleted before the last commit
"""Scaffold, deleted before the branch's last commit: the walks moved onto ``parts_of`` answer as the old ones did.

Loaded as a pytest plugin (``-p tests.test_core.schema_walk_scaffold``), it wraps ``_holds_any``, ``_holds_a_model``
and ``_class_of`` so that every call, from every test that runs, also runs the walk as it was at 2.6.0 and fails on
a different answer. ``pytest_sessionfinish`` prints how many calls each compared.
"""

from collections import Counter
from typing import Any

import pytest
from pytest import Config, Session
from conductor._internal.base import HOSTS_OWN_CLASSES, looked_up, schemas_in, under_definitions
from conductor._internal.run.json import codec
from conductor._internal.types import type as type_module
from conductor._internal.types.type import TABLE_ROW, Type, _keeps_extra_fields

compared: Counter[str] = Counter()


def old_holds_any(schema: Any) -> bool:
    definitions: dict[str, Any] = {}
    walked: set[str] = set()

    def walk(part: Any) -> bool:
        kind = part["type"]
        if kind in ("any", "function-plain") or _keeps_extra_fields(part):
            return True
        if kind == "lax-or-strict":
            return walk(part["strict_schema"])
        if TABLE_ROW in (metadata := part.get("metadata", {})):
            return Type(metadata[TABLE_ROW]).takes_any
        if kind == "definition-ref":
            if part["schema_ref"] in walked:
                return False
            walked.add(part["schema_ref"])
            referred = looked_up(part, definitions)
            return referred is not None and walk(referred)
        if kind == "definitions":
            definitions.update(under_definitions(part)[1])
        return any(walk(one) for one, _ in schemas_in(part))

    return walk(schema)


def old_holds_a_model(schema: Any) -> bool:
    return (
        schema["type"] in HOSTS_OWN_CLASSES
        or any(old_holds_a_model(one) for one, _ in schemas_in(schema))
        or any(map(old_holds_a_model, under_definitions(schema)[1].values()))
        or ("serialization" in schema and old_holds_a_model(schema["serialization"]))
    )


def old_class_of(schema: Any) -> Any:
    if isinstance(cls := schema.get("cls"), type):
        return cls
    return next(
        (found for one, _ in schemas_in(schema) if (found := old_class_of(one)) is not None), None
    )


def _compared(name: str, new: Any, old: Any) -> Any:
    def both(schema: Any) -> Any:
        answer = new(schema)
        assert answer == old(schema), (name, schema)
        compared[name] += 1
        return answer

    return both


@pytest.hookimpl
def pytest_configure(config: Config) -> None:
    type_module._holds_any = _compared("_holds_any", type_module._holds_any, old_holds_any)
    type_module._class_of = _compared("_class_of", type_module._class_of, old_class_of)
    codec._holds_a_model = _compared("_holds_a_model", codec._holds_a_model, old_holds_a_model)


@pytest.hookimpl
def pytest_sessionfinish(session: Session) -> None:
    print(f"\nschema walk scaffold compared: {dict(compared)}")
