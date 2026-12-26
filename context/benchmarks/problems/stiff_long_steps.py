"""Items 25 and 37: where Newton solves only steps far shorter than the results are kept at, the general solver takes long ones and the end is off with no warning."""

import shutil
import warnings

from scipy.integrate import solve_ivp

from fullflow import Component, Network, State, Transient


class VanDerPol(Component):
    def __init__(self, name: str, network: Network, a: State, b: State, stiffness: State,
                 ra: State = None, rb: State = None):
        self.setup()

    def evaluate_states(self):
        a, b = self.a.value, self.b.value
        self.ra.value = b
        self.rb.value = self.stiffness.value * (1.0 - a * a) * b - a

    @property
    def dynamics(self):
        return [(self.a, self.ra), (self.b, self.rb)]


shutil.rmtree("fullflow_cache", ignore_errors=True)
# The oscillator of `first_solve_differs.py`, a thousand times stiffer and a thousand times longer.
stiffness, dt, t_final = 1.0e6, 20000.0, 600000.0
exact = solve_ivp(lambda t, y: [y[1], stiffness * (1.0 - y[0] ** 2) * y[1] - y[0]], (0.0, t_final), [2.0, 0.0],
                  method="Radau", rtol=1e-11, atol=1e-13).y[0][-1]
print(f"SciPy, Radau at 1e-11: {exact:.7f}")
network, a, b = Network("Oscillator"), State(2.0), State(0.0)
VanDerPol("Oscillator", network, a, b, stiffness=stiffness)
network.track("a", a)
solver, start = Transient(network), network.snapshot()
for run in range(3):
    network.restore(start)
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        result = solver.solve(dt=dt, t_final=t_final, accuracy=1e-5)
    work = result["solver"]["work"]
    print(f"solve {run + 1}: ends at {a.value:10.7f}, {abs(a.value - exact) / 2.0 / 1e-5:5.1f} times the accuracy, "
          f"{len(result['tracked']['a']['time'])} points kept, {work['residual_calls']} evaluations, "
          f"{work['scipy_solves']} solves by the general solver, {'with' if warned else 'no'} warning", flush=True)
