# Conductor

A general-purpose Python library that runs graphs of typed nodes. It serves any host, so nothing in it is fitted to one application, and its word is graph. The engine is `packages/conductor/` (`syv-conductor`, import `conductor`), with three companions beside it: `conductor-nodes`, ready-made nodes, `conductor-providers`, runs served over FastAPI, and `conductor-ai`, nodes as an agent's tools. The project uses `uv` workspaces.

## Commands

```bash
scripts/setup.sh             # uv, the environment (uv sync --all-groups), the commit hooks and rulecast: installs what is missing; --check only reports
uv run pytest tests/ -q -n auto -m "not slow"   # the suite as CI runs it, on every core
uv run pytest <file> -q    # one file
uvx ruff@0.17.0 check --fix .  # lint at the version the commit hook pins; CI runs `ruff check .`
uvx ruff@0.17.0 format .       # format; CI runs `ruff format --check .`
uv run mypy packages         # type-check, as CI does
uv run --group docs python scripts/docs/build.py  # the docs site, as CI builds it, in site/
```

CI runs ruff, mypy, pytest and the docs build on every PR, and pytest on Python 3.12 and 3.14. A test whose point is a wall-clock bound is marked `slow`, and CI deselects it.

## Every change

- The public API is what the five public modules list in `__all__`: `conductor`, `conductor.widgets`, `conductor.events`, `conductor.testing` and `conductor.about`. Everything in `conductor._internal` is internal, and so is any name with a leading underscore. A breaking change to the public API needs a major version.
- Code outside the engine, the companions and the docs included, imports only those modules.
- A change a host sees updates `README.md`, `docs/`, the reference (`about/llms.txt`) and the skills (`packages/conductor/src/conductor/.agents/skills/`) in the same commit, with a `CHANGELOG.md` line under `[Unreleased]`. Docs say what the code does; where a commit message and the code disagree, the code is right.
- Identifiers are English.

## Where to read more

- `conventions/`: how the code is written (names, docstrings, types, validation, modules, design, tests, commits), one file per area. Read the file for each area you change. Rulecast's hooks (`.rulecast-config.yaml`) hand you the section for a file when you open it.
- `architecture/layout.md`: the packages, the engine's layers, and where to find what each package holds.
- `architecture/docs.md`: the docs, the reference, and the tests that run their examples.
- Each package of `conductor/_internal/` says what it holds in its `__init__.py` docstring, and each file in its own.
- `python -m conductor.about`: the reference, the one complete statement of conductor's rules. It is what the engine promises, and a change keeps it.
