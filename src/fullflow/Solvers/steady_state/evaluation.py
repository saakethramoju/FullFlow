"""Derived-state evaluation during steady-state solves."""

from fullflow.Solvers.evaluation import DerivedStateEvaluator


class StateEvaluator(DerivedStateEvaluator):
    def run(self, max_passes=20, tolerance=1e-10):
        return super().run(max_passes, tolerance, transient=False)
