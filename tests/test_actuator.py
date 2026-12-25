"""The actuator that the README shows: a model defines it, and its steps are compiled."""

import numpy as np
import pytest

from fullflow import Component, Network, Sequence, State, Transient
from fullflow.Engine import runtime
import fullflow


@pytest.fixture(params=["compiled", "python"])
def route(request, monkeypatch):
    """Steps on compiled code, or as a network that cannot be compiled takes them."""
    if request.param == "compiled":
        pytest.importorskip("llvmlite")
    else:
        monkeypatch.setattr(runtime, "COMPILED", False)
    return request.param


class Actuator(Component):
    """Follows a command at a limited speed, within its travel."""

    def __init__(
        self,
        name: str,
        network: Network,
        command: State,
        position: State,
        minimum: State,
        maximum: State,
        rate_limit: State,
    ):
        self.setup()

    def evaluate_states(self):
        previous = self.position.previous
        step = self.rate_limit.value * (self.network.time.value - self.network.time.previous)
        command = max(self.minimum.value, min(self.maximum.value, self.command.value))
        self.position.value = max(previous - step, min(previous + step, command))


class Follower(Component):
    """Something that integrates what the actuator gives it, so that the network has an unknown."""

    def __init__(self, name: str, network: Network, opening: State, level: State):
        self.setup()

    @property
    def dynamics(self):
        return [(self.level, self.opening.value - 0.5 * self.level.value)]


TIMES = [0.0, 0.1, 0.9, 1.0, 1.6, 2.0]
COMMANDS = [0.2, 1.4, 1.4, -0.5, -0.5, 0.6]


def valve():
    network = Network("Valve")
    command, position = State(COMMANDS[0]), State(0.1)
    Sequence("Command", network, target=command, times=TIMES, values=COMMANDS)
    Actuator("Actuator", network, command=command, position=position, minimum=0.0, maximum=1.0, rate_limit=2.0)
    follower = Follower("Follower", network, opening=position, level=0.0)
    network.track("position", position)
    network.track("command", command)
    network.track("level", follower.level)
    return network, position


def expected(times, commands, dt=0.05, speed=2.0, start=0.1):
    """The positions worked out by hand: towards the command within its travel, at most ``speed * dt`` a step."""
    position, out = start, [start]
    for time, command in zip(times[1:], commands[1:]):
        target = max(0.0, min(1.0, command))
        position = max(position - speed * dt, min(position + speed * dt, target))
        out.append(position)
    return np.array(out)


def test_the_actuator_of_the_readme_follows_its_command_within_its_limits(route):
    network, position = valve()
    result = Transient(network).solve(dt=0.05, t_final=2.0, history="tracked")
    time = np.asarray(result["time"], dtype=float)
    commands = np.asarray(result["tracked"]["command"]["values"], dtype=float)
    found = np.asarray(result["tracked"]["position"]["values"], dtype=float)
    np.testing.assert_allclose(found, expected(time, commands), rtol=0.0, atol=1e-12)
    assert found.max() == 1.0 and found.min() == 0.0
    # No step moves it by more than its speed allows.
    assert np.max(np.abs(np.diff(found))) <= 2.0 * 0.05 + 1e-12


def test_a_model_with_the_actuator_takes_its_steps_on_compiled_code():
    pytest.importorskip("llvmlite")
    network, position = valve()
    solver = Transient(network)
    solver.solve(dt=0.05, t_final=2.0)
    found = solver._cache().__dict__.get("_plain_steps")
    assert found is not None and found[1] is not None
    assert found[1].stepper is not None


def test_there_is_no_built_in_actuator():
    assert not hasattr(fullflow, "Actuator")
