"""The project file: installers must be able to read every dependency line."""

import tomllib
from pathlib import Path

import pytest

requirements = pytest.importorskip("packaging.requirements")

PROJECT = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))


def lines():
    project = PROJECT["project"]
    found = list(project["dependencies"])
    for extra in project.get("optional-dependencies", {}).values():
        found += extra
    for group in PROJECT.get("dependency-groups", {}).values():
        found += [line for line in group if isinstance(line, str)]
    return found


@pytest.mark.parametrize("line", lines())
def test_a_dependency_line_can_be_read(line):
    requirements.Requirement(line)


@pytest.mark.parametrize("machine", [
    ("linux", "x86_64"), ("linux", "aarch64"), ("win32", "AMD64"), ("darwin", "arm64"),
])
@pytest.mark.parametrize("python", ["3.11", "3.12", "3.13", "3.14"])
def test_the_compiler_is_installed_where_it_was_measured_or_declared(machine, python):
    system, processor = machine
    where = {"sys_platform": system, "platform_machine": processor, "python_version": python,
             "python_full_version": python + ".0"}
    asked = [requirements.Requirement(line) for line in PROJECT["project"]["dependencies"]]
    compilers = [line for line in asked if line.name == "llvmlite"]
    assert compilers
    assert any(line.marker is None or line.marker.evaluate(where) for line in compilers)
