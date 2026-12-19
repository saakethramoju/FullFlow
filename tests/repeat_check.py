"""Run a script, repeating each solve from a snapshot; fail if a repeat differs.

    python repeat_check.py <script>          a repeat must give the first answer exactly
    python repeat_check.py runs <script>     a repeat must run to the end; differences are printed
    python repeat_check.py close <script>    as FullFlow runs by itself: a repeat must be close to the first

The first two make code at each network's first solve, so that both solves run on it.
In the third FullFlow decides when code is made, and a first solve may run in Python.
"""

import runpy
import sys

import numpy as np

from fullflow import SteadyState, Transient

from test_repeat import flatten

script = sys.argv[1]
active = [False]
differences = []
# With "runs" as the first argument a repeat only has to finish; otherwise it must match the first solve.
mode = sys.argv[1] if sys.argv[1] in ("runs", "close") else "exact"
exact = mode == "exact"
if not exact:
    del sys.argv[1]
    script = sys.argv[1]
if mode != "close":
    from fullflow.Engine import runtime

    runtime.EAGER = True
# How far a repeat may be from a first solve that ran in Python, against the largest value of each result.
CLOSE = 1e-5


def _close(first, second):
    """True when two results agree to ``CLOSE`` of the first one's largest value."""
    try:
        x, y = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    except (TypeError, ValueError):
        return np.array_equal(first, second)
    if x.size == 0:
        return True
    peak = float(np.nanmax(np.abs(x))) if np.isfinite(x).any() else 0.0
    return bool(np.all(np.isnan(x) == np.isnan(y)) and np.nanmax(np.abs(x - y), initial=0.0) <= CLOSE * max(peak, 1e-300))


def wrap(cls):
    original = cls.solve

    def solve(self, *args, **kwargs):
        if active[0]:
            return original(self, *args, **kwargs)
        active[0] = True
        try:
            quiet = dict(kwargs, verbose=False, statistics=False, filename=None)
            start = self.network.snapshot()
            first = original(self, *args, **quiet)
            steps = dict(getattr(self, "work_statistics", {}) or {})
            self.network.restore(start)
            second = original(self, *args, **quiet)
            again = dict(getattr(self, "work_statistics", {}) or {})
            a, b = flatten(first), flatten(second)
            for key in a:
                if mode == "close":
                    # The tracks the script asked for are compared, each against its own largest
                    # value. A balanced rate, which is zero but for the solver's tolerance, has no
                    # size of its own to compare with.
                    if not (key.startswith("/tracked/") and key.endswith("/values")) and key != "/time":
                        continue
                    if key in b and np.shape(a[key]) == np.shape(b[key]) and _close(a[key], b[key]):
                        continue
                    differences.append(f"{cls.__name__}: {key} is not close")
                    break
                if key not in b or not np.array_equal(a[key], b[key], equal_nan=True):
                    differences.append(f"{cls.__name__}: {key} differs")
                    break
            for key in ("implicit_step_calls", "residual_calls") if mode != "close" else ():
                if steps.get(key) != again.get(key):
                    differences.append(f"{cls.__name__}: {key} {steps.get(key)} then {again.get(key)}")
            # The script goes on from the repeat, which is the solve its solver last made.
            if kwargs.get("filename") is not None and hasattr(self, "save"):
                self.save(kwargs["filename"])
            return second
        finally:
            active[0] = False

    cls.solve = solve


wrap(Transient)
wrap(SteadyState)
sys.argv = [script]
sys.path.insert(0, __import__("os").path.dirname(script))
runpy.run_path(script, run_name="__main__")
if differences:
    print("\n".join(differences))
    if mode != "runs":
        sys.exit(1)
