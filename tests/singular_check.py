"""A model of 215 unknowns in which stored totals jump up from zero.

    python singular_check.py <totals that jump> <solves>

Prints how far each solve ends from the exact answer. Each total is held where
it is, so its unknown has to make up for the jump. A total that starts at zero
has an equation that answers to no unknown once the jump is in it: a row of
zeros in the matrix of that step.
"""

import sys

import numpy as np

from fullflow import Component, Network, State, StateArray, Transient

UNKNOWNS = 215
MATRIX = 14.0 * np.eye(UNKNOWNS) + np.random.default_rng(11).normal(size=(UNKNOWNS, UNKNOWNS)) / UNKNOWNS


class Moving(Component):
    """Stands still, and then moves at a constant rate."""

    def __init__(self, name: str, network: Network, rate: State, start: State, position: State = None,
                 jump: State = None):
        self.setup()

    def evaluate_states(self):
        self.position.value = self.rate.value * max(self.network.time.value - self.start.value, 0.0)
        self.jump.value = self.position.derivative.value


class Totals(Component):
    """Totals that every unknown is part of. The first ``jumping`` take the jump, the others hold 3."""

    def __init__(self, name: str, network: Network, jump: State, x: StateArray[UNKNOWNS],
                 total: StateArray[UNKNOWNS] = None, jumping: int = UNKNOWNS):
        self.setup()
        self.matrix = MATRIX
        self.taken = np.arange(UNKNOWNS) < jumping

    def evaluate_states(self):
        self.total.value = self.matrix @ self.x.value + np.where(self.taken, self.jump.value, 3.0)

    @property
    def dynamics(self):
        return [(self.x[i], self.total[i], 0.0) for i in range(UNKNOWNS)]


def jumping(count):
    """The network, its unknowns, and the values they end at."""
    network = Network("Jump From Zero")
    moving = Moving("Moving", network, rate=200.0, start=0.5)
    totals = Totals("Totals", network, jump=moving.jump, x=[0.0] * UNKNOWNS, jumping=count)
    exact = np.linalg.solve(MATRIX, np.where(np.arange(UNKNOWNS) < count, -200.0, 0.0))
    return network, totals.x, exact


def off(x, exact):
    return float(np.max(np.abs(np.asarray(x.value, dtype=float) - exact)))


if __name__ == "__main__":
    network, x, exact = jumping(int(sys.argv[1]))
    solver = Transient(network)
    start = network.snapshot()
    for solve in range(int(sys.argv[2])):
        network.restore(start)
        solver.solve(dt=0.05, t_final=0.6, verbose=False)
        print("off by", off(x, exact), flush=True)
