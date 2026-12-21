"""Times a run would otherwise step to that are too close together to step between.

A switch that is found a few billionths of a second from the start or the end of its step,
and a run whose last whole step ends that far short of its final time, would leave a step
no equation can be solved over: rounding alone is larger than the tolerance there.
"""

import numpy as np
import pytest

from fullflow import Component, Network, Sequence, State, Transient
from fullflow.Solvers.transient.events import shortest_step

DT, RTOL, KEPT = 0.1, 1e-8, 0.3
SHORTEST = shortest_step(DT, RTOL)


@pytest.fixture(params=["compiled", "python"])
def route(request, monkeypatch):
    """Steps on compiled code, or as a network that cannot be compiled takes them."""
    if request.param == "compiled":
        pytest.importorskip("llvmlite")
    else:
        from fullflow.Engine import runtime

        monkeypatch.setattr(runtime, "COMPILED", False)
    return request.param


class Drain(Component):
    """A level that falls at a steady rate, twice as fast once the valve is open."""

    def __init__(self, name, network, level, flow, valve, level_dot=None):
        self.setup()

    def evaluate_states(self):
        self.level_dot.value = -self.flow.value * (1.0 + self.valve.value)

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


class Opens:
    """Opens the valve once the level is below ``line``."""

    def __init__(self, line):
        self.line = line

    def __call__(self, t, level, valve):
        return 1.0 if level < self.line else valve


def drain(crossing, t_final=1.0, event=True):
    """The level over time, with the line it opens the valve at crossed at ``crossing``."""
    network = Network("Drain")
    level, valve = State(5.0), State(0.0)
    Drain("Drain", network, level=level, flow=0.1, valve=valve)
    if event:
        Sequence("Valve", network, target=valve, inputs=[level, valve],
                 function=Opens(5.0 - 0.1 * crossing), event=True)
    network.track("level", level)
    result = Transient(network).solve(dt=DT, t_final=t_final, rtol=RTOL, history="tracked")
    return result


def level_after(crossing, t):
    return 5.0 - 0.1 * crossing - 0.2 * (t - crossing)


def switched(result):
    records = result["events"]["sequence"]
    assert len(records) == 1
    return float(records[0]["time"])


def test_the_shortest_step_is_a_millionth_of_the_step_and_what_rounding_allows():
    assert shortest_step(0.1, 1e-8) == pytest.approx(1e-7)
    assert shortest_step(1e-3, 1e-8) == pytest.approx(4 * np.finfo(float).eps / 1e-8)
    assert shortest_step(1e-3, 1e-12) == pytest.approx(4 * np.finfo(float).eps / 1e-12)


@pytest.mark.parametrize("after", [0.0, 1e-13, 1e-10, 3e-9, 4e-8])
def test_a_switch_right_after_a_kept_time_is_taken_a_shortest_step_after_it(route, after):
    result = drain(KEPT + after)
    times = np.asarray(result["time"], dtype=float)
    assert times[-1] == 1.0
    when = switched(result)
    # The switch is not placed before its line is crossed, nor more than a shortest step late.
    assert KEPT + after - 1e-12 <= when <= KEPT + SHORTEST * (1.0 + 1e-9)
    assert np.min(np.diff(times)) >= SHORTEST * (1.0 - 1e-9)
    assert float(result["tracked"]["level"]["values"][-1]) == pytest.approx(
        level_after(KEPT + after, 1.0), abs=1e-7)


@pytest.mark.parametrize("before", [1e-10, 3e-9, 2e-8, 9e-8])
def test_a_switch_right_before_a_kept_time_is_taken_at_it(route, before):
    result = drain(KEPT - before)
    times = np.asarray(result["time"], dtype=float)
    assert times[-1] == 1.0
    assert switched(result) == pytest.approx(KEPT, abs=1e-12)
    assert np.min(np.diff(times)) >= SHORTEST * (1.0 - 1e-9)
    assert float(result["tracked"]["level"]["values"][-1]) == pytest.approx(
        level_after(KEPT - before, 1.0), abs=1e-7)


@pytest.mark.parametrize("inside", [2e-7, 1e-5, 0.03])
def test_a_switch_further_inside_its_step_is_taken_where_it_is_found(route, inside):
    for crossing in (KEPT + inside, KEPT + DT - inside):
        result = drain(crossing)
        when = switched(result)
        # Within the millionth of a step a switch is located to.
        assert crossing - 1e-12 <= when <= crossing + 1.01e-6 * DT
        assert float(result["tracked"]["level"]["values"][-1]) == pytest.approx(
            level_after(crossing, 1.0), abs=1e-7)


@pytest.mark.parametrize("beyond", [-3e-9, 3e-9, 8e-8])
def test_a_run_ends_at_its_final_time_without_a_step_too_short(route, beyond):
    result = drain(0.0, t_final=1.0 + beyond, event=False)
    times = np.asarray(result["time"], dtype=float)
    assert times[-1] == 1.0 + beyond
    assert np.min(np.diff(times)) >= SHORTEST * (1.0 - 1e-9)
    # Ten steps: the last one a little longer or shorter than the others.
    assert len(times) == len(np.asarray(drain(0.0, t_final=1.0, event=False)["time"]))
    assert float(result["tracked"]["level"]["values"][-1]) == pytest.approx(
        5.0 - 0.1 * (1.0 + beyond), abs=1e-9)


def test_a_run_of_many_steps_ends_at_its_final_time(route):
    """Twenty thousand additions of the step leave the time a little short of the final time."""
    pytest.importorskip("llvmlite")
    network = Network("Drain")
    level = State(5.0)
    Drain("Drain", network, level=level, flow=1e-3, valve=0.0)
    network.track("level", level)
    network.time.value = 300.0
    result = Transient(network).solve(dt=1e-3, t_final=320.0, rtol=RTOL, history="tracked")
    times = np.asarray(result["time"], dtype=float)
    assert times[-1] == 320.0
    assert len(times) == 20001
    assert np.min(np.diff(times)) > 0.9e-3
