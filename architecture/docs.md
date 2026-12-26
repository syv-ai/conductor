# The docs

- `README.md` is the first page, and `docs/index.md` includes it whole.
- `docs/writing-nodes.md` is for node authors; `docs/OVERVIEW.md`, `docs/subgraphs.md`, `docs/serving-runs.md`, `docs/many-workers.md` and `docs/runs-in-your-database.md` each teach one part.
- `docs/upgrading-to-4.0.md` takes a host from 3.0 to 4.0, and `docs/upgrading-to-3.0.md` one from 2.12 to 3.0. They are the pages that say what the version before did. The reasons stay in `CHANGELOG.md`, and each table a host follows is in the guide alone.
- `docs/explainers/` has the illustrated HTML pages, one per part of the engine, listed by `docs/explainers.md`. `docs/hooks/explainers.py` writes in the data two of them show when the docs are built.
- The reference, `packages/conductor/src/conductor/about/` (`python -m conductor.about`), is the one complete statement of the rules, with the problems page beside it. Its `__init__.py` says how both pages are filled in from the code.

A rule is written out once, in the reference, and the pages teach by example. The reference keeps no list of public names: a line such as `<!-- names: conductor.events -->` marks where a module's names go, and they are written in from its `__all__`, each with the first paragraph of its docstring. So a public name is described in its docstring and ordered in `__all__`. Every kind of problem is written into the problems page from the function that declares it, with its example.

Every Python block on a page runs: `tests/test_core/test_doc_examples_run.py` runs each page as one module and checks what its prints show, and `tests/test_core/test_doc_examples_type_check.py` type-checks them. After the comment `<!-- the Python from here runs by itself -->`, a page's Python is a module of its own, for code a reader pastes alone. `tests/test_core/test_explainer_samples_run.py` runs the explainers' samples and checks what they print; nothing type-checks them. A sample prints the same every run: one whose output depends on scheduling, such as two calls racing, sorts what it prints or fixes its order some other way.
