"""Item 38: the first solves of a model with much arithmetic. Run it in a folder without `fullflow_cache`."""

import shutil
from time import perf_counter

import numpy as np

from fullflow import Component, Network, State, Transient


class Source(Component):
    """A source that is the sum of many terms."""

    def __init__(self, name: str, network: Network, left: State, right: State, terms: list, mean: State = None):
        self.setup()

    def evaluate_states(self):
        terms, left, right, total = self.terms.value, self.left.value, self.right.value, 0.0
        for i in range(len(terms)):
            total += terms[i] * np.sin(left * terms[i]) * np.exp(-0.01 * right * terms[i])
        self.mean.value = total / len(terms)


class Cell(Component):
    def __init__(self, name: str, network: Network, value: State, left: State, right: State, source: State,
                 rate: State = None):
        self.setup()

    def evaluate_states(self):
        value = self.value.value
        self.rate.value = self.left.value - 2.0 * value + self.right.value + self.source.value - 0.1 * value**3

    @property
    def dynamics(self):
        return [(self.value, self.rate)]


shutil.rmtree("fullflow_cache", ignore_errors=True)
for count, size in ((40, 200), (100, 100)):
    network, zero = Network("Chain"), State(0.0)
    x = [State(1.0 + 0.01 * i) for i in range(count)]
    for i in range(count):
        mean = State()
        Source(f"Source {i}", network, x[i], x[i - 1] if i else zero, [0.1 * k for k in range(1, size + 1)], mean)
        Cell(f"Cell {i}", network, x[i], x[i - 1] if i else zero, x[i + 1] if i < count - 1 else zero, mean)
    network.track("First", x[0])
    solver, begin, times = Transient(network), network.snapshot(), []
    for _ in range(7):
        network.restore(begin)
        clock = perf_counter()
        solver.solve(dt=0.02, t_final=20.0, history="tracked")
        times.append(perf_counter() - clock)
    print(f"{count} cells of {size} terms, solve by solve:", " ".join(f"{time:.2f}" for time in times), "s", flush=True)
