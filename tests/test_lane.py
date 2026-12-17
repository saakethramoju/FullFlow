"""Plain steps solved on the compiled buffers give the steps of the general loop."""

import numpy as np
import pytest

from fullflow import Component, Network, Sequence, State, Transient
import fullflow.Solvers.transient.lane as lane


class Bottle(Component):
    """A pressure filled through a valve, with a leak a schedule sets."""

    def __init__(self, name, network, pressure, opening, leak, vent, pressure_dot=None):
        self.setup()

    def evaluate_states(self):
        self.pressure_dot.value = (self.opening.value * (10.0 - self.pressure.value)
                                   - (self.leak.value + self.vent.value) * self.pressure.value)

    @property
    def dynamics(self):
        return [(self.pressure, self.pressure_dot)]


def valve(t, pressure, opening):
    """Closes above 7 and opens below 5."""
    if pressure > 7.0:
        return 0.0
    if pressure < 5.0:
        return 1.0
    return opening


def build(event):
    network = Network("Lane Bottle")
    pressure, opening, leak, vent = State(1.0), State(1.0), State(0.1), State(0.0)
    if event:
        Sequence("Valve", network, target=opening, inputs=[pressure, opening], event=True,
                 function=valve)
    Sequence("Leak", network, target=leak, times=[0.0, 0.7, 1.4], values=[0.1, 0.4, 0.2])
    Bottle("Bottle", network, pressure=pressure, opening=opening, leak=leak, vent=vent)
    rise = (2.0 * pressure).derivative
    # A vent that opens while the pressure rises fast, read by the leak.
    Sequence("Vent", network, target=vent, inputs=[rise], continuous=True,
             function=lambda t, r: min(max(0.01 * r, 0.0), 0.2))
    network.track("rise", rise)
    network.track("vent", vent)
    return network


@pytest.mark.parametrize("stepper", [False, True])
@pytest.mark.parametrize("event", [False, True])
def test_lane_matches_general_steps(event, stepper, monkeypatch):
    taken = []
    compiled = []
    run = lane.Lane.run

    def counted(self, *args, **kwargs):
        steps = run(self, *args, **kwargs)
        taken.append(steps)
        compiled.append(self.stepper is not None)
        return steps

    monkeypatch.setattr(lane.Lane, "run", counted)
    monkeypatch.setattr(lane, "STEPPER", stepper)
    results = {}
    for enabled in (False, True):
        monkeypatch.setattr(lane, "ENABLED", enabled)
        network = build(event)
        results[enabled] = Transient(network).solve(dt=0.05, t_final=2.0, history="tracked")
    assert sum(taken) > 10
    assert all(compiled) == stepper and any(compiled) == stepper
    a, b = results
    assert np.array_equal(results[a]["time"], results[b]["time"])
    for name, entry in results[False]["tracked"].items():
        old = np.asarray(entry["values"], dtype=float)
        new = np.asarray(results[True]["tracked"][name]["values"], dtype=float)
        scale = max(float(np.max(np.abs(old))), 1e-300)
        assert np.max(np.abs(new - old)) <= 1e-9 * scale, name
