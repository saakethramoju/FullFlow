"""``Transient.solve(accuracy=...)``: steps chosen so the error of each stays below the setting."""

import math
import warnings

import numpy as np
import pytest

pytest.importorskip("llvmlite")

from fullflow import Component, Network, Sequence, State, Transient
from fullflow.Exceptions import FullFlowConfigurationError

import models


def track(result, name):
    return np.asarray(result["tracked"][name]["values"], dtype=float)


def worst(result, name, exact):
    times = np.asarray(result["time"], dtype=float)
    answer = exact(times)
    return float(np.max(np.abs(track(result, name) - answer)) / np.max(np.abs(answer)))


CASES = {
    "decay": (lambda: models.decay(x0=2.0, rate=3.0), "x", lambda t: 2.0 * np.exp(-3.0 * t), 0.1, 2.0),
    "oscillator": (lambda: models.oscillator(frequency=2.0), "x", lambda t: np.cos(2.0 * t), 0.1, 6.0),
    # h' = -k sqrt(h) gives sqrt(h) = sqrt(h0) - k t / 2.
    "draining tank": (lambda: models.draining_tank(h0=4.0, k=0.5), "height",
                      lambda t: (2.0 - 0.25 * t) ** 2, 0.25, 4.0),
    # The pressure is the unknown and the mass is what is stored: p' = -k R T p / V.
    "gas bottle": (lambda: models.gas_bottle(), "pressure",
                   lambda t: 2.0e6 * np.exp(-1.0e-7 * 287.0 * 300.0 / 0.05 * t), 0.5, 10.0),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_error_falls_as_the_setting_is_tightened(name):
    build, tracked, exact, dt, t_final = CASES[name]
    errors = []
    for accuracy in (None, 1e-3, 1e-5, 1e-7, 1e-9):
        network = build()[0]
        result = Transient(network).solve(dt=dt, t_final=t_final, history="tracked", accuracy=accuracy)
        # Results are kept at the same times with and without it.
        assert np.allclose(result["time"], np.arange(len(result["time"])) * dt, rtol=0.0, atol=1e-9)
        errors.append(worst(result, tracked, exact))
    plain, rest = errors[0], errors[1:]
    assert rest[0] < 0.1 * plain
    # Each setting is met to within a small factor, and each is closer than the one before.
    for accuracy, error in zip((1e-3, 1e-5, 1e-7, 1e-9), rest):
        assert error < 20.0 * accuracy, (name, accuracy, error)
    assert all(later < 0.2 * earlier for earlier, later in zip(rest, rest[1:])), (name, rest)


def test_an_algebraic_unknown_is_as_accurate_as_the_states_it_follows():
    network, x, y, mean = models.stiff_pair(fast=50.0, slow=1.0)
    result = Transient(network).solve(dt=0.1, t_final=2.0, history="tracked", accuracy=1e-7)
    times = np.asarray(result["time"], dtype=float)
    exact = 0.5 * (np.exp(-50.0 * times) + np.exp(-times))
    assert np.max(np.abs(track(result, "mean") - exact)) < 1e-6


def test_a_repeat_gives_the_first_result_exactly():
    network, x, v = models.oscillator(frequency=2.0)
    solver = Transient(network)
    start = network.snapshot()
    first = solver.solve(dt=0.1, t_final=3.0, history="tracked", accuracy=1e-6)
    network.restore(start)
    again = solver.solve(dt=0.1, t_final=3.0, history="tracked", accuracy=1e-6)
    for name in ("x", "v"):
        assert np.array_equal(track(first, name), track(again, name))
    # A full history holds the same values.
    network.restore(start)
    full = solver.solve(dt=0.1, t_final=3.0, history="full", accuracy=1e-6)
    assert np.array_equal(track(first, "x"), np.asarray(full["tracked"]["x"]["values"], dtype=float))


class Heater(Component):
    """A room that loses heat to 0 degrees and gains it from a heater that is on or off."""

    def __init__(self, name, network, temperature, power, loss, temperature_dot=None):
        self.setup()

    def evaluate_states(self):
        self.temperature_dot.value = self.power.value - self.loss.value * self.temperature.value

    @property
    def dynamics(self):
        return [(self.temperature, self.temperature_dot)]


def thermostat(event):
    network = Network("Thermostat")
    temperature, power = State(15.0), State(0.0)
    Heater("Room", network, temperature=temperature, power=power, loss=0.5)

    def switch(t, measured, command):
        if measured < 18.0:
            return 20.0
        if measured > 22.0:
            return 0.0
        return command

    Sequence("Thermostat", network, power, function=switch, inputs=[temperature, power], event=event)
    network.track("temperature", temperature)
    network.track("power", power)
    return network


def test_a_located_switch_is_found_as_closely_as_the_steps_are_taken():
    """With event=True the heater goes off where the room reaches 22 degrees."""
    network = thermostat(True)
    result = Transient(network).solve(dt=0.25, t_final=3.0, history="tracked", accuracy=1e-7)
    times = np.asarray(result["time"], dtype=float)
    power = track(result, "power")
    # T' = 20 - T / 2 from 15 degrees: T = 40 - 25 exp(-t / 2) reaches 22 at 2 ln(25 / 18).
    expected = 2.0 * math.log(25.0 / 18.0)
    off = times[np.argmax(power == 0.0)]
    assert off == pytest.approx(expected, abs=1e-5)
    before = times <= expected
    exact = 40.0 - 25.0 * np.exp(-0.5 * times[before])
    assert np.max(np.abs(track(result, "temperature")[before] - exact)) < 1e-5


def test_a_command_from_accepted_values_acts_when_results_are_kept():
    """Without event or sample_rate the thermostat acts once for each dt, as it does in plain steps."""
    network = thermostat(False)
    result = Transient(network).solve(dt=0.25, t_final=3.0, history="tracked", accuracy=1e-7)
    times = np.asarray(result["time"], dtype=float)
    temperature, power = track(result, "temperature"), track(result, "power")
    # The command kept at each time is held until the next, and the room follows its equation exactly.
    for i in range(len(times) - 1):
        target = 2.0 * power[i]
        expected = target + (temperature[i] - target) * math.exp(-0.5 * (times[i + 1] - times[i]))
        assert temperature[i + 1] == pytest.approx(expected, abs=2e-5), i
    assert 0.0 in power and 20.0 in power


class Talkative(Component):
    def __init__(self, name, network, x, x_dot=None):
        self.setup()

    def evaluate_states(self):
        print("", end="")
        self.x_dot.value = -self.x.value

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def test_a_network_that_is_not_all_compiled_says_so():
    network = Network("Talkative")
    Talkative("Talkative", network, x=State(1.0))
    with pytest.raises(FullFlowConfigurationError, match="accuracy"):
        Transient(network).solve(dt=0.1, t_final=1.0, accuracy=1e-6)


@pytest.mark.parametrize("value", [0.0, -1e-6, 1.0, 2.0])
def test_the_setting_is_a_fraction(value):
    network, x = models.decay()
    with pytest.raises(ValueError, match="accuracy"):
        Transient(network).solve(dt=0.1, t_final=1.0, accuracy=value)


def test_no_warning_where_the_accuracy_is_reached():
    network, x = models.decay()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solver = Transient(network)
        solver.solve(dt=0.1, t_final=1.0, history="tracked", accuracy=1e-6)
    assert "accuracy_missed_steps" not in solver.work_statistics
