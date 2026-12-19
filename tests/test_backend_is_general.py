"""The backend names no physical component: the ones FullFlow comes with are custom components to it."""

import ast
import importlib
import inspect
import pkgutil
from pathlib import Path

import fullflow
import fullflow.System.Components as components

# FullFlow's own components, which stand for no physical part, may be named.
OWN = {"Lookup", "Maps", "Sensor", "Sequence"}


def physical():
    """(module names, class names) of the components that stand for physical parts."""
    modules, classes = set(), set()
    for found in pkgutil.iter_modules(components.__path__):
        if found.name in OWN or found.name.startswith("_"):
            continue
        modules.add(found.name)
        module = importlib.import_module(f"{components.__name__}.{found.name}")
        for name, value in vars(module).items():
            if inspect.isclass(value) and value.__module__ == module.__name__:
                classes.add(name)
    return modules, classes


def backend_files():
    root = Path(fullflow.__file__).parent
    for folder in ("Engine", "Solvers"):
        yield from sorted((root / folder).rglob("*.py"))


def test_there_are_physical_components_to_look_for():
    modules, classes = physical()
    assert len(modules) >= 5 and len(classes) >= 20


def test_the_backend_imports_no_physical_component():
    modules, classes = physical()
    found = []
    for path in backend_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "System.Components" in node.module:
                last = node.module.rsplit(".", 1)[-1]
                names = {alias.name for alias in node.names}
                if last in modules or (last == "Components" and names & (modules | classes)) or names & classes:
                    found.append(f"{path.name}:{node.lineno} imports {node.module} {sorted(names)}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if "System.Components." in alias.name and alias.name.rsplit(".", 1)[-1] in modules:
                        found.append(f"{path.name}:{node.lineno} imports {alias.name}")
    assert not found, found


def test_the_backend_names_no_physical_component():
    modules, classes = physical()
    found = []
    for path in backend_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None
            if name in modules | classes:
                found.append(f"{path.name}:{node.lineno} names {name}")
    assert not found, found
