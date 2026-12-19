"""
Time every example and save its results, so two FullFlow versions can be compared.

    python measure.py reference.npz                      # all examples and vehicle.py
    python measure.py new.npz ../../examples/transient/33predator_prey.py
    python measure.py --compare reference.npz new.npz
    python measure.py --scripts                           # whole scripts, as a user runs them

The FullFlow that the running Python imports is the one measured. For a
reference, use a separate environment with the released version installed.

``first`` is the first solve in a fresh process, including any compilation.
``repeat`` is the fastest of three more solves after ``Network.restore()``. Printing
is not timed, and neither is saving a transient.
"""

import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parents[1] / "examples"


def numbers(value, name="", out=None):
    """Flatten the numeric values of a result dictionary."""
    out = {} if out is None else out
    if isinstance(value, dict):
        for key, item in value.items():
            if key not in {"solver", "metadata", "events"}:
                numbers(item, f"{name}/{key}", out)
        return out
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return out
    out[name] = array
    return out


def _code(solver, network):
    """Whether a transient solve ended on compiled code, and what Python's share of it was."""
    worth = network.__dict__.get("_transient_worth")
    cache = getattr(solver, "_runtime_cache", None)
    if worth is None or cache is None or not hasattr(cache, "transient_items"):
        return {}
    entry = cache.__dict__.get("_compiled_transient")
    return {"compiled": entry is not None and entry[1] is not None, "python_seconds": worth.python_seconds,
            "build_expected": worth.cost}


def run_one(script, destination):
    """Run one script, timing each solve it makes."""
    from fullflow import SteadyState, Transient

    solves, saved = [], {}
    active = [False]
    # A repeat would replace the operating points that linearize() reads.
    repeats = "linearize(" not in Path(script).read_text() and not os.environ.get("MEASURE_NO_REPEAT")
    # Scaling every number State by (1 + MEASURE_PERTURB) shows how far round-off alone moves the results.
    perturb = float(os.environ.get("MEASURE_PERTURB", "0"))
    if os.environ.get("MEASURE_THOROUGH"):
        # The code a long study ends up on, from the first solve: what its repeats cost.
        from fullflow.Engine import runtime
        from fullflow.Engine.compiler import jit
        jit.QUICK = False
        runtime.EAGER = True

    def wrap(cls):
        original = cls.solve

        def solve(self, *args, **kwargs):
            if active[0]:
                return original(self, *args, **kwargs)
            active[0] = True
            quiet = dict(kwargs, verbose=False, statistics=False)
            if hasattr(self, "save"):
                quiet["filename"] = None
            network = self.network
            record = {"solver": cls.__name__, "repeat": None}
            try:
                if perturb:
                    from fullflow.Solvers.state_copy import NetworkStateSnapshot
                    for state in NetworkStateSnapshot.capture(network).states:
                        if state._expr is None and type(state._value) is float:
                            state._value *= 1.0 + perturb
                start = network.snapshot()
                began = time.perf_counter()
                result = original(self, *args, **quiet)
                record["first"] = time.perf_counter() - began
                record.update(_code(self, network))
                work = getattr(self, "work_statistics", None) or {}
                record.update(evaluations=work.get("residual_calls"), steps=work.get("implicit_step_calls"))
                saved.update({f"{len(solves)}{key}": value for key, value in numbers(result).items()})
                if hasattr(self, "save") and kwargs.get("filename") is not None:
                    self.save(kwargs["filename"])
                if repeats:
                    end = network.snapshot()
                    try:
                        # The first repeat is where code a study runs is built thoroughly, once.
                        for _ in range(3 if record["first"] < 20.0 else 1):
                            network.restore(start)
                            began = time.perf_counter()
                            original(self, *args, **quiet)
                            elapsed = time.perf_counter() - began
                            record["repeat"] = min(elapsed, record["repeat"] or elapsed)
                            record.setdefault("second", elapsed)
                    except Exception as error:
                        record["repeat error"] = f"{type(error).__name__}: {error}".splitlines()[-1][:200]
                    network.restore(end)
                solves.append(record)
                return result
            finally:
                active[0] = False

        cls.solve = solve

    wrap(Transient)
    wrap(SteadyState)
    sys.argv = [script]
    os.chdir(Path(script).parent)
    sys.path.insert(0, str(Path(script).parent))
    runpy.run_path(script, run_name="__main__")
    np.savez(destination, solves=json.dumps(solves), **{f"v{key}": value for key, value in saved.items()})


def measure(destination, scripts):
    scripts = [Path(script).resolve() for script in scripts] or sorted(EXAMPLES.glob("*/*.py")) + [HERE / "vehicle.py"]
    merged, table = {}, {}
    environment = dict(os.environ, MPLBACKEND="Agg", BROWSER="true")
    for script in scripts:
        name = f"{script.parent.name}/{script.stem}"
        part = Path(destination).resolve().with_suffix(".part.npz")
        part.unlink(missing_ok=True)
        done = subprocess.run([sys.executable, __file__, "--one", str(script), str(part)],
                              capture_output=True, text=True, env=environment)
        if not part.exists():
            lines = done.stderr.strip().splitlines() or ["no output"]
            table[name] = {"error": lines[-1]}
            print(f"{name:45s} FAILED  {lines[-1][:90]}", flush=True)
            continue
        with np.load(part) as data:
            table[name] = json.loads(str(data["solves"]))
            merged.update({f"{name}|{key}": data[key] for key in data.files if key != "solves"})
        part.unlink()
        for solve in table[name]:
            repeat = f"{solve['repeat']:8.4f} s" if solve["repeat"] else "       -  "
            print(f"{name:45s} {solve['solver']:12s} first {solve['first']:8.4f} s  repeat {repeat}  "
                  f"steps {solve['steps']}  evaluations {solve['evaluations']}"
                  + (f"  REPEAT FAILED {solve['repeat error']}" if "repeat error" in solve else ""), flush=True)
    np.savez_compressed(destination, table=json.dumps(table), **merged)


def compare(before, after):
    a, b = np.load(before), np.load(after)
    old, new = json.loads(str(a["table"])), json.loads(str(b["table"]))
    for name in new:
        if name not in old or "error" in old[name] or "error" in new[name]:
            print(f"{name:45s} not comparable: {new[name] if 'error' in new[name] else old.get(name, 'missing')}")
            continue
        worst = (0.0, "")
        for key in (key for key in b.files if key.startswith(name + "|")):
            if key not in a.files or a[key].shape != b[key].shape:
                worst = (np.inf, key.split("|")[1] + " (shape or name changed)")
                break
            scale = max(float(np.nanmax(np.abs(a[key]), initial=0.0)), 1e-9)
            difference = float(np.nanmax(np.abs(a[key] - b[key]), initial=0.0)) / scale
            if not np.array_equal(np.isnan(a[key]), np.isnan(b[key])):
                difference = np.inf
            worst = max(worst, (difference, key.split("|")[1]))
        for i, (x, y) in enumerate(zip(old[name], new[name])):
            repeat = f"x{x['repeat'] / y['repeat']:8.1f}" if x["repeat"] and y["repeat"] else "        -"
            print(f"{name:45s} {x['solver']:12s} first x{x['first'] / y['first']:8.1f}  repeat {repeat}"
                  + (f"  largest difference {worst[0]:.1e} {worst[1]}" if i == 0 else ""))


def whole_scripts(scripts):
    """Time each script in a scratch folder, from starting Python to the end."""
    scripts = [Path(script).resolve() for script in scripts] or sorted(EXAMPLES.glob("*/*.py")) + [HERE / "vehicle.py"]
    environment = dict(os.environ, MPLBACKEND="Agg", BROWSER="true")
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / "examples"
        shutil.copytree(EXAMPLES, copy)
        shutil.copy(HERE / "vehicle.py", copy)
        for script in scripts:
            target = copy / (script.relative_to(EXAMPLES) if script.is_relative_to(EXAMPLES) else script.name)
            began = time.perf_counter()
            done = subprocess.run([sys.executable, str(target)], cwd=target.parent, capture_output=True, text=True, env=environment)
            elapsed = time.perf_counter() - began
            print(f"{script.parent.name}/{script.stem:40s} {elapsed:8.2f} s" + ("" if done.returncode == 0 else "  FAILED"), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        run_one(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "--scripts":
        whole_scripts(sys.argv[2:])
    elif sys.argv[1] == "--compare":
        compare(*sys.argv[2:4])
    else:
        measure(sys.argv[1], sys.argv[2:])
