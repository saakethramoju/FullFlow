"""Items 10, 20 and 21: a chain of cells, and what each kind of solve takes, the first time and again."""

from time import perf_counter

from fullflow import Component, Network, State, SteadyState, Transient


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


def chain(count):
    network, source, zero = Network("Chain"), State(1.0), State(0.0)
    x = [State(1.0 + 0.01 * i) for i in range(count)]
    for i in range(count):
        Cell(f"Cell {i}", network, x[i], x[i - 1] if i else zero, x[i + 1] if i < count - 1 else zero, source)
    network.track("First", x[0])
    return network, x, source


def show(name, solve, before, runs):
    times = []
    for _ in range(runs):
        before()
        clock = perf_counter()
        solve()
        times.append(1e3 * (perf_counter() - clock))
    print(f"    {name:12s} first {times[0]:7.1f} ms, repeat {min(times[runs // 2:]):7.1f} ms", flush=True)


for count in (10, 60):
    print(count, "cells")
    network, x, source = chain(count)
    begin, steady = network.snapshot(), SteadyState(network)
    show("steady", steady.solve, lambda: network.restore(begin), 40)
    show("linearize", lambda: steady.linearize(inputs=[source], outputs=[x[0]]), lambda: None, 6)
    network, x, source = chain(count)
    begin, transient = network.snapshot(), Transient(network)
    show("initialize", transient.initialize, lambda: network.restore(begin), 12)
    show("transient", lambda: transient.solve(dt=0.01, t_final=5.0), lambda: network.restore(begin), 12)
