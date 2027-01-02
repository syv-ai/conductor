# Layout

## The repository

- `packages/conductor/` (`syv-conductor`, import `conductor`): the engine.
- `packages/conductor-nodes/` (`syv-conductor-nodes`, import `conductor_nodes`): nodes that only compute, with a registry per module.
- `packages/conductor-providers/` (`syv-conductor-providers`, import `conductor_providers`): a `Worker`, which keeps runs in a `RunStore`, `SqliteRunStore` or one a host writes, and resumes them, with no web framework; `conductor_providers.fastapi`, the routes over a worker, which alone needs FastAPI (the extra `fastapi`); and `conductor_providers.testing`, the checks for a host's own store. Each public name is in the `__all__` of one of the three.
- `packages/conductor-ai/` (`syv-conductor-ai`, import `conductor_ai`): `NodeToolset`, a registry's nodes as the tools of a Pydantic AI agent, `GraphToolset`, two tools by which it runs any graph the host finds for it, and `tool_result`, what a model is told of a run. It brings `pydantic-ai-slim`, so nothing in it goes into the engine, which knows nothing of agents.
- `tests/`: `test_core` for the engine, `test_nodes` for the nodes, `test_providers` for the providers, `test_ai` for the agent's tools, with a scripted model.
- `docs/`: the user docs (`architecture/docs.md` says what is where).
- `conventions/`: how the code is written.
- `scripts/setup.sh`: sets a checkout up. It checks uv, the environment, the commit hooks and rulecast, and installs what is missing; `--check` only reports.
- `scripts/format_markdown.py`: the Markdown fixer a commit hook runs. It writes each paragraph and list item on one line and never changes a word.

Pushing a `v*` tag publishes the four packages to PyPI, at one version. The companions import only conductor's public modules (an import-linter contract in `pyproject.toml`), and no core test imports a companion (`tests/test_core/test_no_companion_imports.py`).

## The engine

The public modules are files and packages of `conductor/`: `__init__.py`, `widgets.py` (the controls, which it lists from `_internal/widget/`), `events.py`, `testing/` (`check_registry`, one test for a whole registry) and `about/` (the reference). Beside them, `.agents/skills/` holds the agent skills for adding a node and building a graph. They ship in the wheel, where `library-skills` looks for a package's skills, so a skill links to nothing outside its own folder but by a full URL. That tool reads only the packages a project lists itself, so each companion points it to `syv-conductor` in `.agents/library-skills.json`. Everything else is in `_internal/`.

In `_internal/`, a concept is a package, and its `__init__.py` is its surface. Each package's docstring says what the concept is and what each of its files holds, and each file's docstring says what it has. Read those, not a copy here: the code keeps them true. A file is named for its job, and the same name means the same job in every package (`conventions/modules-and-imports.md`).

The packages stand in layers, and each imports only the layers below it: `utils/` at the bottom, then `base/`, up to `registry/` and `run/`, and `make_graph/` above them all, a convenience that nothing in the core imports. The import-linter contracts in `pyproject.toml` write the layers out once, with the one import that goes up a layer and why, and say that `_internal/` imports no public module; `tests/test_core/test_layers.py` runs them. A name is imported from a module of conductor only if its `__all__` lists it, which `tests/test_core/test_imports_listed.py` checks across `packages/` and `tests/`; a submodule imported by name is allowed. A module imports another package only through its `__init__.py`, and its own package's modules by a relative name: ruff's `TID252` keeps a relative import inside its package, and a commit hook refuses an absolute import of another package's file.
