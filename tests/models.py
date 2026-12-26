"""Small networks with answers that can be worked out by hand."""

import math
import random

import numpy as np

from fullflow import Balance, Component, Network, Sequence, State


class Decay(Component):
    """dx/dt = -rate * x."""

    def __init__(self, name, network, x, rate, x_dot=None):
        self.setup()

    def evaluate_states(self):
        self.x_dot.value = -self.rate.value * self.x.value

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def decay(x0=2.0, rate=3.0):
    network = Network("Decay")
    x = State(x0)
    Decay("Decay", network, x=x, rate=rate)
    network.track("x", x)
    return network, x


class Oscillator(Component):
    """Undamped spring and mass: x' = v, v' = -w^2 x."""

    def __init__(self, name, network, x, v, frequency, x_dot=None, v_dot=None):
        self.setup()

    def evaluate_states(self):
        self.x_dot.value = self.v.value
        self.v_dot.value = -self.frequency.value ** 2 * self.x.value

    @property
    def dynamics(self):
        return [(self.x, self.x_dot), (self.v, self.v_dot)]


def oscillator(frequency=2.0):
    network = Network("Oscillator")
    x, v = State(1.0), State(0.0)
    Oscillator("Spring", network, x=x, v=v, frequency=frequency)
    network.track("x", x)
    network.track("v", v)
    return network, x, v


class DrainingTank(Component):
    """Height of liquid draining through an orifice: h' = -k sqrt(h)."""

    def __init__(self, name, network, height, k, height_dot=None, outflow=None):
        self.setup()

    def evaluate_states(self):
        h = self.height.value
        self.outflow.value = self.k.value * math.sqrt(max(h, 0.0))
        self.height_dot.value = -self.outflow.value

    @property
    def dynamics(self):
        return [(self.height, self.height_dot)]


def draining_tank(h0=4.0, k=0.5):
    network = Network("Draining Tank")
    h = State(h0)
    tank = DrainingTank("Tank", network, height=h, k=k)
    network.track("height", h)
    network.track("outflow", tank.outflow)
    return network, h


class CoupledTanks(Component):
    """Two tanks joined by a linear resistance, the second draining to ambient."""

    def __init__(self, name, network, h1, h2, a, b, flow=None, h1_dot=None, h2_dot=None):
        self.setup()

    def evaluate_states(self):
        self.flow.value = self.a.value * (self.h1.value - self.h2.value)
        self.h1_dot.value = -self.flow.value
        self.h2_dot.value = self.flow.value - self.b.value * self.h2.value

    @property
    def dynamics(self):
        return [(self.h1, self.h1_dot), (self.h2, self.h2_dot)]


def coupled_tanks(a=0.7, b=0.3):
    network = Network("Coupled Tanks")
    h1, h2 = State(3.0), State(1.0)
    CoupledTanks("Tanks", network, h1=h1, h2=h2, a=a, b=b)
    network.track("h1", h1)
    network.track("h2", h2)
    return network, h1, h2


def stiff_pair(fast=1000.0, slow=1.0):
    """A fast and a slow decay coupled through an algebraic mean."""
    network = Network("Stiff Pair")
    x, y, mean = State(1.0), State(1.0), State(1.0)
    Decay("Fast", network, x=x, rate=fast)
    Decay("Slow", network, x=y, rate=slow)
    Balance("Mean", network, variable=mean, function=lambda: mean.value - 0.5 * (x.value + y.value))
    network.track("x", x)
    network.track("y", y)
    network.track("mean", mean)
    return network, x, y, mean


class GasBottle(Component):
    """Pressure is the unknown; the stored quantity is the gas mass."""

    def __init__(self, name, network, pressure, volume, gas_constant, temperature, k,
                 mass=None, mass_dot=None):
        self.setup()

    def evaluate_states(self):
        self.mass.value = self.pressure.value * self.volume.value / (self.gas_constant.value * self.temperature.value)
        self.mass_dot.value = -self.k.value * self.pressure.value

    @property
    def dynamics(self):
        return [(self.pressure, self.mass, self.mass_dot)]


def gas_bottle(p0=2.0e6, volume=0.05, gas_constant=287.0, temperature=300.0, k=1.0e-7):
    network = Network("Gas Bottle")
    p = State(p0)
    bottle = GasBottle("Bottle", network, pressure=p, volume=volume, gas_constant=gas_constant,
                       temperature=temperature, k=k)
    network.track("pressure", p)
    network.track("mass", bottle.mass)
    return network, p


class Relaxation(Component):
    """A stiff oscillator, ``a'' = stiffness (1 - a^2) a' - a``: slow stretches with a sudden turn between them.

    ``opaque`` makes it run in Python.
    """

    opaque = False

    def __init__(self, name: str, network: Network, a: State, b: State, stiffness: State,
                 a_dot: State = None, b_dot: State = None):
        self.setup()

    def evaluate_states(self):
        if self.opaque:
            # Not written in Python, and it changes what it is called on: no code is made of it.
            random.random()
        a, b = self.a.value, self.b.value
        self.a_dot.value = b
        self.b_dot.value = self.stiffness.value * (1.0 - a * a) * b - a

    @property
    def dynamics(self):
        return [(self.a, self.a_dot), (self.b, self.b_dot)]


def relaxation(stiffness=1000.0, a0=2.0, b0=0.0, opaque=False):
    network = Network("Relaxation")
    a, b = State(a0), State(b0)
    part = Relaxation("Oscillator", network, a=a, b=b, stiffness=stiffness)
    part.opaque = opaque
    network.track("a", a)
    return network, a, b


class Robertson(Component):
    """Three reacting amounts whose rates differ by nine orders: Robertson's problem."""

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


def robertson():
    network = Network("Robertson")
    amounts = State(1.0), State(0.0), State(0.0)
    Robertson("Reaction", network, *amounts)
    for index, amount in enumerate(amounts):
        network.track(f"y{index + 1}", amount)
    return network, amounts


class Leak(Component):
    """A stored total, ``14 x + jump``, that leaks at ``k x``. ``opaque`` makes it run in Python."""

    opaque = False

    def __init__(self, name: str, network: Network, jump: State, x: State, k: State,
                 total: State = None, leak: State = None):
        self.setup()

    def evaluate_states(self):
        if self.opaque:
            # Not written in Python, and it changes what it is called on: no code is made of it.
            random.random()
        self.total.value = 14.0 * self.x.value + self.jump.value
        self.leak.value = -self.k.value * self.x.value

    @property
    def dynamics(self):
        return [(self.x, self.total, self.leak)]


def leak(opaque=False):
    """The leaking total with ``jump`` raised to 5000 over the first 0.2 s."""
    network, jump = Network("Leak"), State(0.0)
    Sequence("Ramp", network, target=jump, times=[0.0, 0.2, 5.0], values=[0.0, 5000.0, 5000.0])
    part = Leak("Leak", network, jump=jump, x=0.0, k=40.0)
    part.opaque = opaque
    network.track("x", part.x)
    return network, part.x


def backward_euler_linear(matrix, x0, dt, steps):
    """Exact backward Euler for x' = A x."""
    matrix = np.asarray(matrix, dtype=float)
    step = np.linalg.inv(np.eye(len(x0)) - dt * matrix)
    out = [np.asarray(x0, dtype=float)]
    for _ in range(steps):
        out.append(step @ out[-1])
    return np.array(out)
