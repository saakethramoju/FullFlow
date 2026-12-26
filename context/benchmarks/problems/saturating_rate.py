"""Item 25: with `accuracy`, a rate that saturates is followed 40 to 60 times less closely than asked, and the run does not say so."""

import shutil
import warnings

import numpy as np
from scipy.integrate import solve_ivp

from fullflow import Component, Network, State, Transient


class Follower(Component):
    """Follows a sine at a rate that is held between -1 and 1."""

    def __init__(self, name: str, network: Network, x: State, gain: State, rate: State = None):
        self.setup()

    def evaluate_states(self):
        wanted = self.gain.value * (np.sin(2.0 * self.network.time.value) - self.x.value)
        self.rate.value = min(max(wanted, -1.0), 1.0)

    @property
    def dynamics(self):
        return [(self.x, self.rate)]


shutil.rmtree("fullflow_cache", ignore_errors=True)
for gain, x0, dt in ((50.0, 0.5, 0.1), (5000.0, 3.0, 0.5)):
    times = np.arange(0.0, 10.0 + 1e-9, dt)
    exact = solve_ivp(lambda t, y: [min(max(gain * (np.sin(2.0 * t) - y[0]), -1.0), 1.0)], (0.0, 10.0), [x0],
                      method="Radau", rtol=1e-11, atol=1e-13, t_eval=times, max_step=0.01).y[0]
    network, x = Network("Follower"), State(x0)
    Follower("Follower", network, x=x, gain=gain)
    network.track("x", x)
    solver, start = Transient(network), network.snapshot()
    for run in range(2):
        network.restore(start)
        with warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter("always")
            result = solver.solve(dt=dt, t_final=10.0, accuracy=1e-5)
        found = np.asarray(result["tracked"]["x"]["values"], dtype=float)
        error = float(np.max(np.abs(found - exact)) / np.max(np.abs(exact)))
        print(f"gain={gain:g}, dt={dt:g}, solve {run + 1}: ends at {x.value:.8f} (SciPy {exact[-1]:.8f}), {error / 1e-5:5.1f} times the accuracy, "
              f"{result['solver']['work']['residual_calls']} evaluations, {'with' if warned else 'no'} warning", flush=True)
