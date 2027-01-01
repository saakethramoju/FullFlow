"""Build the library of the ready-made evaluator.

    python -m fullflow.Engine.ready.build

The library holds the evaluator of ``engine.c`` and the step loop of
``Solvers/transient/stepping.code`` as machine code, so that a solve needs
nothing made for it. In a release it would be built for each system when its
wheel is made. Here it is built with the C compiler at hand, and the step loop
is turned into machine code by ``llvmlite``, which stands in for the compiler
that a wheel would be built with.

``python -m fullflow.Engine.ready.build object`` also keeps the whole of it
as one object file, which ``llvmlite`` can load in place of the library.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .library import name

HERE = Path(__file__).resolve().parent
# What the C compiler is told: no call of the C library's math is replaced by another, and no
# product is added to a sum in one operation, so that every number is the one Python gets.
FLAGS = ["-O2", "-fno-builtin", "-fno-math-errno", "-ffp-contract=off"]
WINDOWS, MAC = sys.platform == "win32", sys.platform == "darwin"
if not WINDOWS:
    FLAGS += ["-fPIC", "-fvisibility=hidden"]
if MAC:
    # The oldest system the library runs on, whatever the one it is built on.
    FLAGS += ["-mmacosx-version-min=11.0"]


def triple():
    """The system that LLVM makes the step loop for."""
    from llvmlite import binding as llvm

    said = llvm.get_process_triple()
    return said.split("-")[0].replace("aarch64", "arm64") + "-apple-macosx11.0.0" if MAC else said


def step_loop_object():
    """The step loop as an object file for this system, and the shapes of its arrays."""
    from llvmlite import binding as llvm

    from fullflow.Engine.compiler import jit, kernel

    text, links, sites = kernel.program()
    # Names of the library's own: a name such as ``accept`` is also one of the C library's.
    for name in tuple(links) + ("run", "attempt", "settle", "staged"):
        text = text.replace(f'@"{name}"', f'@"loop_{name}"')
    jit._start()
    machine = llvm.Target.from_triple(triple()).create_target_machine(opt=3, reloc="pic", codemodel="default")
    text = re.sub(r'^target triple = ".*"$', f'target triple = "{triple()}"', text, count=1, flags=re.MULTILINE)
    module = llvm.parse_assembly(text)
    module.verify()
    builder = llvm.create_pass_builder(machine, llvm.create_pipeline_tuning_options(speed_level=3))
    builder.getModulePassManager().run(module, builder)
    return machine.emit_object(module), sites


def build(with_object=False):
    """Build the library next to this file; where it is."""
    from fullflow.Engine.compiler import kernel

    # On Windows clang, which links as Microsoft's compiler does and reads the flags of the others.
    compiler = shutil.which("clang") if WINDOWS else shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if compiler is None:
        raise RuntimeError("no C compiler was found")
    loop, sites = step_loop_object()
    target = HERE / name()
    with tempfile.TemporaryDirectory() as folder:
        step = Path(folder) / "step.o"
        step.write_bytes(loop)
        subprocess.run([compiler, *FLAGS, "-shared", "-o", str(target), str(HERE / "engine.c"), str(step),
                        *([] if WINDOWS else ["-lm"])], check=True)
        if with_object:
            engine = Path(folder) / "engine.o"
            subprocess.run([compiler, *FLAGS, "-c", "-o", str(engine), str(HERE / "engine.c")], check=True)
            subprocess.run(["ld", "-r", "-o", str(HERE / "ready.o"), str(engine), str(step)], check=True)
    # What the step loop was read from, and the shapes of its own arrays, which say how much room a model gives it.
    (HERE / "ready.json").write_text(json.dumps({
        "sources": kernel.sources(), "sites": [list(shape) for shape in sites],
        "engine": _digest(HERE / "engine.c")}))
    return target


def _digest(path):
    import hashlib

    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


if __name__ == "__main__":
    print(build(with_object="object" in sys.argv[1:]))
