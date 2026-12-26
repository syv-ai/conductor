"""The agent skills ship with ``syv-conductor``, where ``library-skills`` looks for a package's skills.

A tool such as ``uvx library-skills`` finds a skill as ``conductor/.agents/skills/<name>/SKILL.md`` in the installed
package. It reads only the packages a project lists itself, so each companion names ``syv-conductor`` in an
``.agents/library-skills.json`` of its own, and a project that lists only the companion is offered the skills too.

The tests build the wheels and the sdist as a release does, with hatchling, the packages' build backend. It is a
development dependency, so the build needs no network.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tarfile
from pathlib import Path
from zipfile import ZipFile

import pytest
from pytest import TempPathFactory

PACKAGES = Path(__file__).parents[2] / "packages"
SOURCE = PACKAGES / "conductor" / "src"
SKILLS = SOURCE / "conductor" / ".agents" / "skills"
SKILL_NAMES = ["conductor-add-node", "conductor-create-graph"]


def skill_files() -> dict[str, bytes]:
    """Returns the content of each file of the skills in the checkout, by its path in the installed package."""
    return {
        path.relative_to(SOURCE).as_posix(): path.read_bytes()
        for path in SKILLS.rglob("*")
        if path.is_file()
    }


def build(package: str, directory: Path) -> None:
    """Builds the wheel and the sdist of a package in ``packages/`` into a directory."""
    done = subprocess.run(
        [sys.executable, "-m", "hatchling", "build", "-d", str(directory)],
        cwd=PACKAGES / package,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.fixture(scope="module")
def built(tmp_path_factory: TempPathFactory) -> Path:
    """Builds ``syv-conductor``, and returns the directory its wheel and sdist are in."""
    directory = tmp_path_factory.mktemp("dist")
    build("conductor", directory)
    return directory


def test_the_wheel_holds_every_file_of_the_skills(built: Path) -> None:
    [wheel] = built.glob("*.whl")
    with ZipFile(wheel) as archive:
        held = {
            name: archive.read(name)
            for name in archive.namelist()
            if name.startswith("conductor/.agents/")
        }
    assert held == skill_files()


def test_the_sdist_holds_every_file_of_the_skills(built: Path) -> None:
    [sdist] = built.glob("*.tar.gz")
    root = f"{sdist.name.removesuffix('.tar.gz')}/src/"
    with tarfile.open(sdist) as archive:
        held = {
            member.name.removeprefix(root): file.read()
            for member in archive
            if member.name.startswith(f"{root}conductor/.agents/")
            and (file := archive.extractfile(member)) is not None
        }
    assert held == skill_files()


@pytest.mark.parametrize("companion", ["conductor-nodes", "conductor-providers"])
def test_a_companions_wheel_names_the_package_that_has_the_skills(
    companion: str, tmp_path: Path
) -> None:
    build(companion, tmp_path)
    [wheel] = tmp_path.glob("*.whl")
    with ZipFile(wheel) as archive:
        config = archive.read(f"{companion.replace('-', '_')}/.agents/library-skills.json")
    assert json.loads(config) == {"include": ["syv-conductor"]}


def test_the_skills_are_the_two_a_host_is_told_of() -> None:
    assert sorted(path.parent.name for path in SKILLS.glob("*/SKILL.md")) == SKILL_NAMES


@pytest.mark.parametrize("name", SKILL_NAMES)
def test_a_skill_is_named_as_its_folder(name: str) -> None:
    """Agents and ``library-skills`` take a skill's name from both, so the two are the same."""
    _, front_matter, _ = (SKILLS / name / "SKILL.md").read_text().split("---\n", 2)
    assert f"name: {name}" in front_matter.splitlines()
