"""Run a script, repeating each solve from a snapshot; fail if a repeat differs."""

import runpy
import sys

import numpy as np

from fullflow import SteadyState, Transient

from test_repeat import flatten

script = sys.argv[1]
active = [False]
problems = []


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
            end = self.network.snapshot()
            self.network.restore(start)
            second = original(self, *args, **quiet)
            again = dict(getattr(self, "work_statistics", {}) or {})
            a, b = flatten(first), flatten(second)
            for key in a:
                if key not in b or not np.array_equal(a[key], b[key], equal_nan=True):
                    problems.append(f"{cls.__name__}: {key} differs")
                    break
            for key in ("implicit_step_calls", "residual_calls"):
                if steps.get(key) != again.get(key):
                    problems.append(f"{cls.__name__}: {key} {steps.get(key)} then {again.get(key)}")
            self.network.restore(end)
            if kwargs.get("filename") is not None and hasattr(self, "save"):
                self.save(kwargs["filename"])
            return first
        finally:
            active[0] = False

    cls.solve = solve


wrap(Transient)
wrap(SteadyState)
sys.argv = [script]
sys.path.insert(0, __import__("os").path.dirname(script))
runpy.run_path(script, run_name="__main__")
if problems:
    print("\n".join(problems))
    sys.exit(1)
