"""Tests of where a host imports the providers' names from, and that only the routes need FastAPI."""

from __future__ import annotations

import subprocess
import sys
from collections import Counter
from subprocess import CompletedProcess

import conductor_providers
from conductor_providers import fastapi, testing

#: Makes ``import fastapi`` and ``import starlette`` fail in a process, as they do where FastAPI isn't installed.
_WITHOUT_FASTAPI = "import sys; sys.modules.update(dict.fromkeys(['fastapi', 'starlette']))\n"


def _run_without_fastapi(code: str) -> CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", _WITHOUT_FASTAPI + code], capture_output=True, text=True, timeout=60
    )


def test_the_worker_the_store_and_the_checks_import_without_fastapi() -> None:
    imported = _run_without_fastapi(
        "from conductor_providers import *\nfrom conductor_providers.testing import *\n"
        "print(Worker.__name__, check_run_store.__name__)"
    )

    assert imported.stdout == "Worker check_run_store\n", imported.stderr


def test_the_routes_without_fastapi_say_what_to_install() -> None:
    refused = _run_without_fastapi("import conductor_providers.fastapi")

    assert refused.returncode == 1
    assert refused.stderr.splitlines()[-1] == (
        "ModuleNotFoundError: conductor_providers.fastapi needs FastAPI, which isn't installed: install "
        "syv-conductor-providers[fastapi]. Everything but the routes is in conductor_providers, which needs no FastAPI"
    )


def test_a_module_fastapi_itself_misses_is_named_as_python_names_it() -> None:
    """FastAPI is installed there, so telling the host to install it would send it the wrong way."""
    refused = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['starlette'] = None\nimport conductor_providers.fastapi",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert "starlette" in refused.stderr.splitlines()[-1]
    assert "syv-conductor-providers" not in refused.stderr.splitlines()[-1]


def test_each_public_name_is_listed_in_one_module() -> None:
    listed = Counter(
        name for module in (conductor_providers, fastapi, testing) for name in module.__all__
    )

    assert [name for name, times in listed.items() if times > 1] == []
