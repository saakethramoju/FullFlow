"""Print a digest of every program a small model compiles; run under different hash seeds by the tests."""

import hashlib
import math
import sys

import numpy as np

from fullflow import Component, Lookup, Network, State, StateArray, Transient
from fullflow.Engine import runtime
from fullflow.Engine.compiler import cache, jit

cache.FOLDER = False
runtime.EAGER = True
digests = []
original = jit.Library.__init__


def init(self, text, *args, **kwargs):
    digests.append(hashlib.sha256(str(text).encode()).hexdigest()[:16])
    original(self, text, *args, **kwargs)


jit.Library.__init__ = init


class Rods(Component):
    """Forty rods that exchange heat with their neighbours, written as a loop over them."""

    def __init__(self, name, network, temperatures, source, gain, rates=None, hottest=None, mean=None):
        self.setup()

    def evaluate_states(self):
        temperatures = self.temperatures.value
        rates = np.zeros(40)
        # Many names that the loop carries from one pass to the next.
        hottest, coldest, total, squares, weighted, alternating, last, count = -1e30, 1e30, 0.0, 0.0, 0.0, 0.0, 0.0, 0
        for i in range(40):
            value = temperatures[i]
            rates[i] = self.gain.value * (self.source.value - value)
            if value > hottest:
                hottest = value
            if value < coldest:
                coldest = value
            total = total + value
            squares = squares + value ** 2
            weighted = weighted + (i + 1) * value
            alternating = value - alternating
            last = value + 0.0 * last
            count = count + 1
        self.rates.value = rates
        self.hottest.value = hottest + 0.0 * (coldest + squares + weighted + alternating + last)
        self.mean.value = total / count

    @property
    def dynamics(self):
        return [(self.temperatures, self.rates)]


def table(x):
    # A set is changed while this runs, which the compiler does not read: the step runs in Python.
    seen = set()
    seen.add(round(x, 9))
    return 300.0 + 5.0 * math.tanh(x) + 0.0 * len(seen)


network = Network("Rods")
source = Lookup("Source", network, table, x=State(0.5))
Rods("Rods", network, temperatures=StateArray.full((40,), 300.0), source=source.output, gain=State(0.4))
network.track("mean", network.component_list[-1].mean)
Transient(network).solve(dt=0.05, t_final=1.0, history="tracked", verbose=False)
print("programs", len(digests), " ".join(digests))
