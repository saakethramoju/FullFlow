"""Item 37: steps that compiled code cannot solve are solved in Python. The same model, started at zero and away from it."""

from time import perf_counter

from fullflow import Component, Network, Sequence, State, Transient


class Total(Component):
    """The total holds a value that jumps, so x has to make up for it."""

    def __init__(self, name: str, network: Network, jump: State, x: State, push: State, total: State = None):
        self.setup()

    def evaluate_states(self):
        self.total.value = 14.0 * self.x.value + self.jump.value

    @property
    def dynamics(self):
        return [(self.x, self.total, self.push)]


class Cell(Component):
    def __init__(self, name: str, network: Network, value: State, left: State, right: State, rate: State = None):
        self.setup()

    def evaluate_states(self):
        value = self.value.value
        self.rate.value = self.left.value - 2.0 * value + self.right.value - 0.1 * value**3

    @property
    def dynamics(self):
        return [(self.value, self.rate)]


for count in (1, 20, 60):
    for start in (0.0, 1000.0):
        network = Network("Ramp")
        jump, push = State(0.0), State(0.0)
        Sequence("Ramp", network, target=jump, times=[0.0, 0.2, 5.0], values=[0.0, 5000.0, 5000.0])
        x = [State(start)] + [State(0.0) for _ in range(count)]
        push <<= 0.01 * x[1]
        Total("Total", network, jump, x[0], push)
        for i in range(1, count + 1):
            Cell(f"Cell {i}", network, x[i], x[i - 1], x[i + 1] if i < count else State(0.0))
        network.track("x", x[0])
        solver, begin, times = Transient(network), network.snapshot(), []
        for _ in range(4):
            network.restore(begin)
            clock = perf_counter()
            result = solver.solve(dt=0.05, t_final=1.0, accuracy=1e-5)
            times.append(perf_counter() - clock)
        print(f"{count:3d} cells, x starts at {start:6.0f}: first {times[0]:6.3f} s, repeat {min(times[1:]):6.3f} s, "
              f"{result['solver']['work']['residual_calls']:6d} evaluations", flush=True)
