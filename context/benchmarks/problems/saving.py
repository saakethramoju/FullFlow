"""Item 33: what keeping results costs, for a component that holds a table nobody changes."""

from time import perf_counter

from fullflow import Component, Network, State, StateArray, Transient


class Tank(Component):
    def __init__(self, name: str, network: Network, level: State, inflow: StateArray, table: list, rate: State = None):
        self.setup()

    def evaluate_states(self):
        self.rate.value = self.inflow[0].value - 0.5 * self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.rate)]


def repeat(expression, rows, **options):
    network = Network("Tank")
    level, flow = State(1.0), State(2.0)
    first = flow * 1.5 if expression else State(3.0)
    Tank("Tank", network, level, StateArray([first, State(0.0)]), [[float(i), 2.0 * i] for i in range(rows)])
    network.track("Level", level)
    solver, start = Transient(network), network.snapshot()
    if options:
        options["store"] = {"Level": (level, "final")}
    for _ in range(12):
        network.restore(start)
        begin = perf_counter()
        solver.solve(dt=0.01, t_final=20.0, **options)
        taken = perf_counter() - begin
    return taken


for expression in (False, True):
    for rows in (10, 1000):
        print(f"{'an input is an expression' if expression else 'inputs are plain States':26s} {rows:5d} rows: "
              f"full history {repeat(expression, rows):7.4f} s, "
              f"minimal {repeat(expression, rows, history='minimal'):7.4f} s", flush=True)
