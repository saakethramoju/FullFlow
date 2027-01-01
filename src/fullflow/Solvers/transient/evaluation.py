"""Derived-state evaluation during transient solves."""

from fullflow.Solvers.evaluation import DerivedStateEvaluator


class TransientStateEvaluator(DerivedStateEvaluator):
    def run(self, max_passes=50, tolerance=1e-10, cache=None):
        return super().run(max_passes, tolerance, cache, transient=True)
