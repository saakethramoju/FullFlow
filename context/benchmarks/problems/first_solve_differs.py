"""Item 41: with `accuracy`, the first solve in Python ends somewhere else than its repeats on compiled code."""

import shutil
import warnings

from fullflow import Component, Network, State, Transient


class VanDerPol(Component):
    def __init__(self, name: str, network: Network, a: State, b: State, ra: State = None, rb: State = None):
        self.setup()

    def evaluate_states(self):
        a, b = self.a.value, self.b.value
        self.ra.value = b
        self.rb.value = 1000.0 * (1.0 - a * a) * b - a

    @property
    def dynamics(self):
        return [(self.a, self.ra), (self.b, self.rb)]


shutil.rmtree("fullflow_cache", ignore_errors=True)
print("SciPy, Radau at 1e-11: 1.4845757")
for dt in (20.0, 5.0, 1.0):
    network, a, b = Network("Oscillator"), State(2.0), State(0.0)
    VanDerPol("Oscillator", network, a, b)
    network.track("a", a)
    solver, start = Transient(network), network.snapshot()
    for run in range(3):
        network.restore(start)
        with warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter("always")
            result = solver.solve(dt=dt, t_final=600.0, accuracy=1e-5)
        print(f"dt={dt:4.0f}, solve {run + 1}: ends at {a.value:10.7f}, {len(result['tracked']['a']['time'])} points kept, "
              f"{result['solver']['work']['residual_calls']} evaluations, {'with' if warned else 'no'} warning", flush=True)
