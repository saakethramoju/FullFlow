"""Item 25: below an accuracy of 1e-7, substeps are solved less closely than the accuracy needs, and the run does not say so."""

import shutil
import warnings

import numpy as np
from scipy.integrate import solve_ivp

from fullflow import Component, Network, State, Transient


class Robertson(Component):
    def __init__(self, name: str, network: Network, y1: State, y2: State, y3: State,
                 d1: State = None, d2: State = None, d3: State = None):
        self.setup()

    def evaluate_states(self):
        y1, y2, y3 = self.y1.value, self.y2.value, self.y3.value
        self.d1.value = -0.04 * y1 + 1.0e4 * y2 * y3
        self.d2.value = 0.04 * y1 - 1.0e4 * y2 * y3 - 3.0e7 * y2 * y2
        self.d3.value = 3.0e7 * y2 * y2

    @property
    def dynamics(self):
        return [(self.y1, self.d1), (self.y2, self.d2), (self.y3, self.d3)]


def rates(t, y):
    return [-0.04 * y[0] + 1e4 * y[1] * y[2], 0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] ** 2, 3e7 * y[1] ** 2]


shutil.rmtree("fullflow_cache", ignore_errors=True)
times = np.arange(11) * 100.0
exact = solve_ivp(rates, (0.0, 1000.0), [1.0, 0.0, 0.0], method="Radau", rtol=1e-12, atol=1e-16, t_eval=times).y
print(f"SciPy, Radau at 1e-12: the first amount ends at {exact[0][-1]:.10f}")
for accuracy in (1e-6, 1e-7, 1e-8, 1e-9):
    network, amounts = Network("Robertson"), (State(1.0), State(0.0), State(0.0))
    Robertson("Reaction", network, *amounts)
    for index, amount in enumerate(amounts):
        network.track(f"y{index + 1}", amount)
    solver, start = Transient(network), network.snapshot()
    for run in range(2):
        network.restore(start)
        with warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter("always")
            result = solver.solve(dt=100.0, t_final=1000.0, accuracy=accuracy)
        found = np.array([result["tracked"][f"y{index + 1}"]["values"] for index in range(3)], dtype=float)
        error = float(np.max(np.max(np.abs(found - exact), axis=1) / np.max(np.abs(exact), axis=1)))
        print(f"accuracy={accuracy:g}, solve {run + 1}: ends at {amounts[0].value:.10f}, {error / accuracy:5.1f} times the accuracy, "
              f"{result['solver']['work']['residual_calls']} evaluations, {'with' if warned else 'no'} warning", flush=True)
