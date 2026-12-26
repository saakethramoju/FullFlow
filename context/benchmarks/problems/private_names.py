"""Item 35: names that begin with an underscore, in the components that stand for physical parts."""

import ast
from pathlib import Path

import fullflow.System.Components as components

OWN = {"Lookup", "Maps", "Sensor", "Sequence"}

for path in sorted(Path(components.__path__[0]).glob("*.py")):
    if path.stem in OWN or path.stem.startswith("_"):
        continue
    for kind in ast.parse(path.read_text(encoding="utf-8")).body:
        if not isinstance(kind, ast.ClassDef):
            continue
        names = {node.attr for node in ast.walk(kind) if isinstance(node, ast.Attribute)}
        names |= {node.name for node in ast.walk(kind) if isinstance(node, ast.FunctionDef)}
        names |= {node.id for node in ast.walk(kind) if isinstance(node, ast.Name)}
        private = sorted(name for name in names if name.startswith("_") and not name.startswith("__") and name != "_")
        if private:
            print(f"{path.name}: {kind.name}: {', '.join(private)}")
