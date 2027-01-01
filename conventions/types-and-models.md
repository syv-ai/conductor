# Types and models

## Fail loud

Let an unexpected state raise: no `except Exception: return None`, no silent default and no fallback that turns a fault into a skip.

Why: a silent default turns a bug into a wrong result found much later; a loud failure points at the cause.

```python
try: return to_json(value)
except Exception: return None    # bad
return to_json(value)            # good
```

## Invalid states cannot be written

Split a record whose fields hide an either/or into two types, give no field a `None` or empty value in one of its uses or a union of several types for one thing, and no type two meanings (a path to a node or to an output).

Why: a union of several shapes for one field means the shape was not decided where the value is made.

```python
class Version: function: Callable | None; graph: GraphRecord | None   # bad
class FunctionVersion: function: Callable                            # good, with
class SubgraphVersion: graph: GraphRecord
```

## What a person sees is declared

Read text a person sees from the definition, never guess it where it is shown with a class name, a docstring or `getattr` with a default, and advise in a problem only what is right in every case. A title or description that isn't given has one default, worked out in one place. A node's is the id written out (`written_out`) and the texts of the function's docstring (`read_docstring`). So has a type of a host's: its class's name written out (`declaration_of`).

Why: a default made in one place is the same everywhere it is shown, and a host can read and replace it; one guessed where it is shown can't be.

Write a node's descriptions in one place: all in its docstring, the first paragraph and `Args:`, or all in its code, `description=` and each input's `Param(description=)`, with the docstring for developers. The ready-made nodes have them in the code. Conductor reads one or the other for a node, never both.

```python
title = getattr(definition, "title", None) or definition.id   # bad
title = definition.title                                      # good: @node gave it its default
```

## What a host keeps is a ConductorModel

Make what a host saves or sends (the graph record, a problem, an event, a waiting call, how a run ended early) a `ConductorModel`, which refuses a key it doesn't declare and crosses JSON with pydantic's own `model_dump_json` and `model_validate_json`, and keep what compiling and running build per call a dataclass. Two exceptions: `Choice` takes any key (`extra="allow"`), since a choice carries every keyword it is given, and the saved run's classes in `run/json/type.py` are plain pydantic models, since only a graph's codec checks and writes them, by value types that may have no JSON form until the run is saved.

Why: one base class gives every host-facing shape the same JSON rules, and a per-call dataclass pays for no validation it doesn't need.

```python
class Waiting(BaseModel): ...          # bad: a host-facing model with its own JSON rules
class Waiting(ConductorModel): ...     # good; a compiled input stays @dataclass(frozen=True)
```
