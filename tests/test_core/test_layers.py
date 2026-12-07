"""Conductor's imports keep the import-linter contracts in ``pyproject.toml``.

The packages inside ``conductor._internal`` import only the packages below them, with the one upward import the
layers contract allows. ``conductor._internal`` imports none of the public modules, and the companion packages
import only those. This test runs import-linter on the contracts.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_import_contracts_are_kept() -> None:
    # Run it in its own process. import-linter sets up logging for its output, and other tests read the logs.
    found = subprocess.run(
        [Path(sys.executable).with_name("lint-imports"), "--no-cache"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert found.returncode == 0, found.stdout
