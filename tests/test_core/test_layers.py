"""Conductor's imports keep the import-linter contracts in ``pyproject.toml``.

The packages inside ``conductor._internal`` import only the packages below them, with the one upward import the
layers contract allows. ``conductor._internal`` imports none of the public modules, and the companion packages
import only those. This test runs import-linter on the contracts.

A checkout may lack a companion's source: the 2.0 release is reviewed as stacked branches, and the core's branch
has no ``conductor_nodes`` yet. So the contracts are checked without every package whose source,
``packages/<dist>/src/<package>``, the checkout lacks, and without every contract that names one. In the full
workspace nothing is left out, so a package that is in the tree but not installed still fails the check.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def in_checkout(package: str) -> bool:
    """Says whether the checkout holds a workspace package's source."""
    return any(ROOT.glob(f"packages/*/src/{package}"))


def packages_named(contract: dict[str, Any]) -> set[str]:
    """Returns the top-level packages a contract's module lists name, both ends of an ignored import included."""
    return {
        module.strip().split(".")[0]
        for value in contract.values()
        if isinstance(value, list)
        for entry in value
        for module in entry.split("->")
    }


def in_this_checkout(config: dict[str, Any]) -> dict[str, Any]:
    """Returns an import-linter config without the packages the checkout lacks, and the contracts that name them."""
    absent = {package for package in config["root_packages"] if not in_checkout(package)}
    return {
        "root_packages": [package for package in config["root_packages"] if package not in absent],
        "contracts": [
            contract for contract in config["contracts"] if not packages_named(contract) & absent
        ],
    }


def as_toml(config: dict[str, Any]) -> str:
    """Writes an import-linter config as a ``pyproject.toml``; a JSON string, list or boolean is TOML too."""
    lines = ["[tool.importlinter]", f"root_packages = {json.dumps(config['root_packages'])}"]
    for contract in config["contracts"]:
        lines += ["", "[[tool.importlinter.contracts]]"]
        lines += [f"{key} = {json.dumps(value)}" for key, value in contract.items()]
    return "\n".join(lines) + "\n"


def test_the_import_contracts_are_kept(tmp_path: Path) -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["importlinter"]
    (tmp_path / "pyproject.toml").write_text(as_toml(in_this_checkout(config)))
    # Run it in its own process. import-linter sets up logging for its output, and other tests read the logs.
    found = subprocess.run(
        [Path(sys.executable).with_name("lint-imports"), "--no-cache", tmp_path / "pyproject.toml"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert found.returncode == 0, found.stdout


def test_a_contract_over_a_package_not_in_the_checkout_is_left_out() -> None:
    """A contract naming a package whose source is absent is left out, and the contracts over the rest are kept."""
    kept = {
        "name": "core",
        "type": "forbidden",
        "source_modules": ["conductor._internal"],
        "forbidden_modules": ["conductor"],
    }
    left_out = {
        "name": "absent",
        "type": "forbidden",
        "source_modules": ["absent_pkg"],
        "forbidden_modules": ["conductor"],
    }
    ignoring = {
        "name": "ignores",
        "type": "layers",
        "layers": ["a", "b"],
        "ignore_imports": ["conductor.a -> absent_pkg.b"],
    }
    config = {"root_packages": ["conductor", "absent_pkg"], "contracts": [kept, left_out, ignoring]}

    assert in_this_checkout(config) == {"root_packages": ["conductor"], "contracts": [kept]}
