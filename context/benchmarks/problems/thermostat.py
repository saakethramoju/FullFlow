"""Item 9: a thermostat that switches about a hundred times, with its switches located and without."""

from time import perf_counter

from fullflow import Component, Network, Sequence, State, Transient


class Room(Component):
    def __init__(self, name: str, network: Network, temperature: State, heater: State, rate: State = None):
        self.setup()

    def evaluate_states(self):
        self.rate.value = 20.0 * self.heater.value - (self.temperature.value - 10.0)

    @property
    def dynamics(self):
        return [(self.temperature, self.rate)]


def thermostat(t, temperature, on):
    return 0.0 if temperature >= 21.0 else 1.0 if temperature <= 19.0 else on


for accuracy in (None, 1e-6):
    for event in (False, True):
        network = Network("Room")
        temperature, on = State(15.0), State(1.0)
        Room("Room", network, temperature, on)
        Sequence("Thermostat", network, target=on, function=thermostat, inputs=[temperature, on], event=event)
        network.track("Temperature", temperature)
        solver, begin, times = Transient(network), network.snapshot(), []
        for _ in range(14):
            network.restore(begin)
            clock = perf_counter()
            result = solver.solve(dt=0.01, t_final=20.0, accuracy=accuracy)
            times.append(1e3 * (perf_counter() - clock))
        print(f"accuracy={accuracy}, event={event}: first {times[0]:.0f} ms, repeat {min(times[5:]):.1f} ms, "
              f"{result['solver']['work']['residual_calls']} evaluations", flush=True)
