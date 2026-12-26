"""Item 25: evaluations of the model that `accuracy` and other methods need for the same actual error."""

import signal
import warnings

import numpy as np
from scipy.integrate import solve_ivp

from fullflow import Component, Network, State, Transient

warnings.simplefilter("ignore")


class Predators(Component):
    def __init__(self, name: str, network: Network, a: State, b: State, ra: State = None, rb: State = None):
        self.setup()

    def evaluate_states(self):
        a, b = self.a.value, self.b.value
        self.ra.value = a * (1.0 - 0.5 * b)
        self.rb.value = b * (-0.8 + 0.01 * a)

    @property
    def dynamics(self):
        return [(self.a, self.ra), (self.b, self.rb)]


class Orbit(Component):
    def __init__(self, name: str, network: Network, a: State, b: State, c: State, d: State,
                 ra: State = None, rb: State = None, rc: State = None, rd: State = None):
        self.setup()

    def evaluate_states(self):
        a, b = self.a.value, self.b.value
        cube = (a * a + b * b)**1.5
        self.ra.value, self.rb.value = self.c.value, self.d.value
        self.rc.value, self.rd.value = -a / cube, -b / cube

    @property
    def dynamics(self):
        return [(self.a, self.ra), (self.b, self.rb), (self.c, self.rc), (self.d, self.rd)]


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


class Robertson(Component):
    def __init__(self, name: str, network: Network, a: State, b: State, c: State,
                 ra: State = None, rb: State = None, rc: State = None):
        self.setup()

    def evaluate_states(self):
        first, second = 0.04 * self.a.value, 1e4 * self.b.value * self.c.value
        third = 3e7 * self.b.value * self.b.value
        self.ra.value, self.rb.value, self.rc.value = second - first, first - second - third, third

    @property
    def dynamics(self):
        return [(self.a, self.ra), (self.b, self.rb), (self.c, self.rc)]


CASES = {
    "predator and prey": (Predators, [40.0, 1.0], 60.0, 30, False),
    "orbit": (Orbit, [1.0, 0.0, 0.0, 1.3], 60.0, 30, False),
    "Van der Pol, stiff": (VanDerPol, [2.0, 0.0], 600.0, 30, True),
    "Robertson, stiff": (Robertson, [1.0, 0.0, 0.0], 1000.0, 20, True),
}


def stop(*_):
    raise TimeoutError


def fewest(points, error):
    return min((work for actual, work in points if actual <= error), default=None)


for name, (kind, start, end, count, stiff) in CASES.items():
    network = Network("Case")
    states = [State(value) for value in start]
    kind("Case", network, *states)
    for index, state in enumerate(states):
        network.track(f"y{index}", state)
    solver, begin = Transient(network), network.snapshot()

    values, answers = [State(value) for value in start], [State() for _ in start]
    plain = kind("Plain", Network("Plain"), *values, *answers)

    def rate(_, y):
        for state, value in zip(values, y):
            state.value = float(value)
        plain.evaluate_states()
        return [state.value for state in answers]

    times = np.linspace(0.0, end, count + 1)
    exact = solve_ivp(rate, (0.0, end), start, "Radau" if stiff else "DOP853", rtol=1e-11, atol=1e-15, t_eval=times).y
    size = np.abs(exact).max(axis=1)[:, None]
    work = {"accuracy": []}
    signal.signal(signal.SIGALRM, stop) if hasattr(signal, "SIGALRM") else None
    for accuracy in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
        try:
            signal.alarm(60) if hasattr(signal, "alarm") else None
            for _ in range(3):
                # The first solve can take other steps: see first_solve_differs.py.
                network.restore(begin)
                result = solver.solve(dt=end / count, t_final=end, accuracy=accuracy)
        except TimeoutError:
            break
        finally:
            signal.alarm(0) if hasattr(signal, "alarm") else None
        tracks = [result["tracked"][f"y{index}"] for index in range(len(states))]
        kept = [int(np.argmin(np.abs(np.asarray(tracks[0]["time"]) - t))) for t in times]
        found = [np.asarray(track["values"])[kept] for track in tracks]
        work["accuracy"].append((float((np.abs(np.array(found) - exact) / size).max()),
                                 result["solver"]["work"]["residual_calls"]))
    for method in ("Radau", "BDF", "LSODA") if stiff else ("Radau", "LSODA", "DOP853"):
        work[method] = []
        for tolerance in 10.0**-np.arange(3, 11.0):
            answer = solve_ivp(rate, (0.0, end), start, method, rtol=tolerance, atol=1e-3 * tolerance * size[:, 0], t_eval=times)
            # SciPy leaves out the evaluations of its own matrices.
            matrices = answer.njev * len(start) if method != "LSODA" else 0
            work[method].append((float((np.abs(answer.y - exact) / size).max()), int(answer.nfev + matrices)))
    print(name)
    for method, points in work.items():
        print(f"    {method:9s}", "   ".join(f"error {error:.0e}: {fewest(points, error)}" for error in (1e-4, 1e-5, 1e-6)), flush=True)
