"""One component that runs in Python leaves the others on compiled code, and the steps in the compiled loop."""

import math
import random

import numpy as np
import pytest

pytest.importorskip("llvmlite")

from fullflow import Component, Network, Sensor, Sequence, State, StateArray, Transient
from fullflow.Engine import runtime
import fullflow.Solvers.transient.lane as lane


class Cart(Component):
    """A mass on a spring: x' = v, m v' = force."""

    def __init__(self, name, network, x, v, force, mass, x_dot=None, v_dot=None):
        self.setup()

    def evaluate_states(self):
        self.x_dot.value = self.v.value
        self.v_dot.value = self.force.value / self.mass.value

    @property
    def dynamics(self):
        return [(self.x, self.x_dot), (self.v, self.v_dot)]


class Spring(Component):
    """The force of a spring, a damper and a push. ``opaque`` makes it run in Python."""

    opaque = False

    def __init__(self, name, network, x, v, push, stiffness, damping, force=None):
        self.setup()

    def evaluate_states(self):
        if self.opaque:
            # Not written in Python, and it changes what it is called on: no code is made of it.
            random.random()
        x, v = self.x.value, self.v.value
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * v * abs(v)


class Meter(Component):
    """Reads the force and keeps its work rate: a compiled reader of what the spring gives."""

    def __init__(self, name, network, force, v, power=None):
        self.setup()

    def evaluate_states(self):
        self.power.value = self.force.value * self.v.value


def pushed(t, x, push):
    """Pushes while the cart is far to the left, and lets go once it is back on the right."""
    if x < -0.05:
        return 6.0
    if x > 0.1:
        return 0.0
    return push


def cart(opaque=True, event=False, spring=Spring, sampled=False, function=pushed, **more):
    network = Network("Cart")
    x, v, push = State(0.3), State(0.0), State(0.0)
    stiffness, damping, mass = State(40.0), State(0.8), State(2.0)
    if event:
        Sequence("Push", network, target=push, inputs=[x, push], event=True, function=function)
    elif sampled:
        Sequence("Push", network, target=push, inputs=[x, push], sample_rate=20.0, function=function)
    else:
        Sequence("Push", network, target=push, times=[0.0, 0.4, 0.9], values=[0.0, 5.0, -2.0])
    part = spring("Spring", network, x=x, v=v, push=push, stiffness=stiffness, damping=damping, **more)
    part.opaque = opaque
    Cart("Cart", network, x=x, v=v, force=part.force, mass=mass)
    meter = Meter("Meter", network, force=part.force, v=v)
    network.track("x", x)
    network.track("v", v)
    network.track("force", part.force)
    network.track("power", meter.power)
    return network


def solve(network, t_final=1.5, dt=0.01, history="tracked", solver=None, **more):
    solver = solver or Transient(network)
    result = solver.solve(dt=dt, t_final=t_final, history=history, verbose=False, **more)
    tracks = {name: np.array(entry["values"], dtype=float) for name, entry in result["tracked"].items()}
    tracks["time"] = np.array(result["tracked"]["x"]["time"] if "time" in result["tracked"]["x"] else result["time"],
                              dtype=float)
    return solver, tracks


def code(solver):
    return solver._cache()._compiled_transient[1]


def loop(solver):
    """The compiled step loop the solver's network has, or None."""
    found = solver._cache().__dict__.get("_plain_steps")
    return None if found is None else found[1]


def same(first, second):
    return first.keys() == second.keys() and all(
        first[name].shape == second[name].shape and np.array_equal(first[name], second[name]) for name in first)


def close(first, second, tolerance=1e-9):
    assert first.keys() == second.keys()
    for name in first:
        assert first[name].shape == second[name].shape, name
        scale = max(float(np.max(np.abs(second[name]))), 1e-12)
        assert float(np.max(np.abs(first[name] - second[name]))) <= tolerance * scale, name
    return True


def in_python(network, **more):
    """The tracks the same network gives when Python takes every step."""
    before = lane.ENABLED, runtime.COMPILED
    lane.ENABLED = runtime.COMPILED = False
    try:
        return solve(network, **more)[1]
    finally:
        lane.ENABLED, runtime.COMPILED = before


@pytest.mark.parametrize("event", [False, True])
def test_the_step_loop_takes_a_model_with_one_component_in_python(event):
    solver, tracks = solve(cart(opaque=True, event=event))
    compiled = code(solver)
    assert len(compiled.python_steps) == 1 and "Spring" in str(runtime.python_notes(solver._cache()))
    steps = loop(solver)
    assert steps is not None and steps.special is not None and not steps.special.leaves
    assert compiled.python_in_loop() is None and compiled.unwatched is None and compiled.missed is None
    # The same numbers as with the component compiled: it works out the same sums and products.
    whole, reference = solve(cart(opaque=False, event=event))
    assert not code(whole).python_steps
    assert same(tracks, reference)
    assert close(tracks, in_python(cart(opaque=True, event=event)), 1e-7)


def test_a_repeat_with_a_component_in_python_is_the_first_solve_again():
    network = cart(opaque=True, event=True)
    start = network.snapshot()
    solver, first = solve(network)
    for _ in range(2):
        network.restore(start)
        _, again = solve(network, solver=solver)
        assert same(first, again)
    assert loop(solver) is not None


@pytest.mark.parametrize("history", ["full", "tracked"])
def test_every_history_holds_what_a_component_in_python_gave(history):
    _, tracks = solve(cart(opaque=True), history=history)
    _, reference = solve(cart(opaque=False), history=history)
    assert same(tracks, reference)


def test_the_network_is_left_where_the_steps_ended():
    network = cart(opaque=True)
    solver, tracks = solve(network, t_final=0.8)
    spring = next(c for c in network.component_list if c.name == "Spring")
    # What the component in Python was given and gave is what the last step ended at.
    assert spring.force.value == tracks["force"][-1] and spring.x.value == tracks["x"][-1]
    assert network.time.value == pytest.approx(0.8)
    # And the solve goes on from there as one solve does.
    _, rest = solve(network, solver=solver, t_final=1.5)
    _, whole = solve(cart(opaque=True))
    assert rest["x"][-1] == pytest.approx(whole["x"][-1], rel=1e-9)


class Clocked(Spring):
    """A spring whose push also follows the time and the step size the solver takes."""

    def evaluate_states(self):
        if self.opaque:
            random.random()
        x, v = self.x.value, self.v.value
        sway = 0.5 * math.sin(3.0 * self.network.time.value) + 2.0 * self.dt
        self.force.value = self.push.value + sway - self.stiffness.value * x - self.damping.value * v * abs(v)


def test_a_component_in_python_reads_the_time_and_the_step_size_of_the_step_at_hand():
    solver, tracks = solve(cart(opaque=True, spring=Clocked))
    assert loop(solver) is not None and code(solver).python_steps and not loop(solver).special.leaves
    _, reference = solve(cart(opaque=False, spring=Clocked))
    assert same(tracks, reference)
    assert float(np.max(np.abs(tracks["force"] - solve(cart(opaque=True))[1]["force"]))) > 0.1


class Latched(Spring):
    """Past a stretch it also reads the stiffness of the cart's twin, which its trace has not seen it read."""

    def __init__(self, name, network, x, v, push, stiffness, damping, other, force=None):
        self.setup()

    def evaluate_states(self):
        if self.opaque:
            random.random()
        x, v = self.x.value, self.v.value
        force = self.push.value - self.stiffness.value * x - self.damping.value * v * abs(v)
        if x < -0.05:
            force -= 0.2 * self.other.value
        self.force.value = force


class Other(Component):
    """Gives a number that follows the speed, for ``Latched`` to read on some of its ways."""

    def __init__(self, name, network, v, other=None):
        self.setup()

    def evaluate_states(self):
        self.other.value = 1.0 + self.v.value * self.v.value


def latched(opaque):
    network = Network("Latched")
    x, v, push = State(0.3), State(0.0), State(0.0)
    stiffness, damping, mass = State(40.0), State(0.8), State(2.0)
    Sequence("Push", network, target=push, times=[0.0, 0.4, 0.9], values=[0.0, 5.0, -2.0])
    # Made after the spring: until the spring is seen to read it, nothing puts it before the spring.
    other = State(1.0)
    part = Latched("Spring", network, x=x, v=v, push=push, stiffness=stiffness, damping=damping, other=other)
    part.opaque = opaque
    Cart("Cart", network, x=x, v=v, force=part.force, mass=mass)
    Other("Other", network, v=v, other=other)
    network.track("x", x)
    network.track("v", v)
    network.track("force", part.force)
    return network


def test_a_component_in_python_that_takes_another_way_is_followed():
    solver, tracks = solve(latched(True))
    assert float(np.min(tracks["x"])) < -0.05 < float(tracks["x"][0])
    # Python took the step in which the component first read the other number, the components
    # were put in order again, and the loop went on.
    assert loop(solver) is not None and code(solver).python_steps
    _, reference = solve(latched(False))
    assert close(tracks, reference, 1e-9)
    assert close(tracks, in_python(latched(True)), 1e-7)


class Remembering(Spring):
    """Reads what the speed was at the step before: the loop cannot give it that."""

    def evaluate_states(self):
        if self.opaque:
            random.random()
        x, v = self.x.value, self.v.value
        try:
            before = self.v.previous
        except ValueError:
            before = v
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * 0.5 * (v + before)


def test_a_component_in_python_that_reads_the_step_before_keeps_python_s_steps():
    solver, tracks = solve(cart(opaque=True, spring=Remembering))
    compiled = code(solver)
    assert compiled.python_steps
    # The loop found it out at its first try and is not asked again.
    assert compiled.unwatched is not None and "before the step" in compiled.unwatched
    assert "before the step" in str(runtime.python_notes(solver._cache()))
    assert close(tracks, in_python(cart(opaque=True, spring=Remembering)), 1e-9)


class Rated(Spring):
    """Reads a rate of change, which the loop keeps in its buffers."""

    def __init__(self, name, network, x, v, push, stiffness, damping, rate, force=None):
        self.setup()

    def evaluate_states(self):
        if self.opaque:
            random.random()
        x, v = self.x.value, self.v.value
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * v - 0.01 * self.rate.value


def test_a_component_in_python_that_reads_a_rate_keeps_python_s_steps():
    def build(opaque):
        network = Network("Rated")
        x, v, push = State(0.3), State(0.0), State(0.0)
        stiffness, damping, mass = State(40.0), State(0.8), State(2.0)
        Sequence("Push", network, target=push, times=[0.0, 0.4, 0.9], values=[0.0, 5.0, -2.0])
        part = Rated("Spring", network, x=x, v=v, push=push, stiffness=stiffness, damping=damping,
                     rate=(3.0 * x).derivative)
        part.opaque = opaque
        Cart("Cart", network, x=x, v=v, force=part.force, mass=mass)
        network.track("x", x)
        network.track("v", v)
        network.track("force", part.force)
        return network

    solver, tracks = solve(build(True))
    compiled = code(solver)
    # The loop found it out at its first try and is not asked again.
    assert compiled.python_steps and compiled.unwatched is not None and compiled.python_in_loop() is not None
    assert close(tracks, in_python(build(True)), 1e-9)
    assert close(tracks, solve(build(False))[1], 1e-7)


class Failing(Spring):
    """Stops with an error once the cart is far enough out."""

    def evaluate_states(self):
        if self.opaque:
            random.random()
        x, v = self.x.value, self.v.value
        if x < -0.08:
            raise ArithmeticError("the spring broke")
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * v * abs(v)


def test_an_error_of_a_component_in_python_is_the_error_python_gives():
    def message(network):
        with pytest.raises(Exception) as caught:
            solve(network)
        return type(caught.value).__name__, str(caught.value), float(network.time.value)

    found = message(cart(opaque=True, spring=Failing))
    before = lane.ENABLED
    lane.ENABLED = False
    try:
        expected = message(cart(opaque=True, spring=Failing))
    finally:
        lane.ENABLED = before
    assert found[0] == expected[0] and "the spring broke" in found[1] + expected[1] or found[:2] == expected[:2]
    assert found[2] == pytest.approx(expected[2], abs=1e-9)


class Bus:
    """An object of the model's own that components leave numbers on for each other."""

    def __init__(self):
        self.drag = 0.0
        self.gain = 1.0


class Dragging(Component):
    """Compiled: leaves the drag on the bus."""

    bus = None

    def __init__(self, name, network, v):
        self.setup()

    def evaluate_states(self):
        v = self.v.value
        self.bus.drag = 0.8 * v * abs(v)


class Bussed(Spring):
    """Reads the drag from the bus and leaves a gain there."""

    bus = None

    def evaluate_states(self):
        if self.opaque:
            random.random()
        x = self.x.value
        self.force.value = self.push.value - self.stiffness.value * x - self.bus.drag
        self.bus.gain = 1.0 + 0.5 * x * x


class Gauge(Component):
    """Compiled: reads the gain the spring left on the bus."""

    bus = None

    def __init__(self, name, network, force, reading=None):
        self.setup()

    def evaluate_states(self):
        self.reading.value = self.bus.gain * self.force.value


def bussed(opaque):
    network = Network("Bussed")
    x, v, push = State(0.3), State(0.0), State(0.0)
    stiffness, damping, mass = State(40.0), State(0.8), State(2.0)
    bus = Bus()
    Sequence("Push", network, target=push, times=[0.0, 0.4, 0.9], values=[0.0, 5.0, -2.0])
    drag = Dragging("Drag", network, v=v)
    part = Bussed("Spring", network, x=x, v=v, push=push, stiffness=stiffness, damping=damping)
    Cart("Cart", network, x=x, v=v, force=part.force, mass=mass)
    gauge = Gauge("Gauge", network, force=part.force)
    # Held as they are, not as States: the bus is an object of the model's own.
    drag.bus = part.bus = gauge.bus = bus
    part.opaque = opaque
    network.track("x", x)
    network.track("v", v)
    network.track("force", part.force)
    network.track("reading", gauge.reading)
    return network


def test_numbers_left_on_an_object_of_the_model_s_own_pass_between_python_and_code():
    solver, tracks = solve(bussed(True))
    assert code(solver).python_steps and loop(solver) is not None
    reference = in_python(bussed(True))
    assert close(tracks, reference, 1e-7)
    # The gain is in the reading, and it is not the number the bus started with.
    assert float(np.max(np.abs(tracks["reading"] - tracks["force"]))) > 1e-3
    # The drag the spring reads from the bus is the damping of the plain cart: the cart goes the same way.
    assert float(np.max(np.abs(tracks["x"] - solve(cart(opaque=False), dt=0.01)[1]["x"]))) < 1e-12
    assert close(tracks, solve(bussed(False))[1], 1e-7)


def test_a_try_that_takes_no_step_leaves_the_network_as_it_was():
    network = cart(opaque=True, spring=Failing)
    solver = Transient(network)
    spring = next(c for c in network.component_list if c.name == "Spring")
    # Up to where the spring breaks the loop takes the steps; then every way stops with its error.
    with pytest.raises(Exception):
        solver.solve(dt=0.01, t_final=1.5, history="tracked", verbose=False)
    reached = float(network.time.value)
    # The time and the values are those of the last step that was taken, not of a try beyond it.
    assert reached < 1.5 and spring.x.value > -0.08
    before = lane.ENABLED
    lane.ENABLED = False
    try:
        other = cart(opaque=True, spring=Failing)
        with pytest.raises(Exception):
            Transient(other).solve(dt=0.01, t_final=1.5, history="tracked", verbose=False)
    finally:
        lane.ENABLED = before
    twin = next(c for c in other.component_list if c.name == "Spring")
    assert reached == pytest.approx(float(other.time.value), abs=1e-9)
    assert spring.x.value == pytest.approx(twin.x.value, rel=1e-7)


def test_accuracy_takes_its_steps_in_the_loop_with_a_component_in_python():
    solver, tracks = solve(cart(opaque=True), accuracy=1e-5)
    assert loop(solver) is not None and code(solver).python_steps
    _, reference = solve(cart(opaque=False), accuracy=1e-5)
    assert close(tracks, reference, 1e-9)


class Peaked(Spring):
    """Keeps the largest speed it has seen, as a number, and the force grows with it."""

    def __init__(self, name, network, x, v, push, stiffness, damping, force=None):
        self.setup()
        self.peak = 0.0

    def evaluate_states(self):
        if self.opaque:
            random.random()
        x, v = self.x.value, self.v.value
        self.peak = max(self.peak, abs(v))
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * v * (1.0 + self.peak)


def test_a_number_that_a_component_in_python_remembers_goes_with_the_steps():
    solver, tracks = solve(cart(opaque=True, spring=Peaked))
    compiled = code(solver)
    assert compiled.python_steps and compiled.unwatched is None and loop(solver) is not None
    spring = next(c for c in solver.network.component_list if c.name == "Spring")
    # The largest speed of the run, as far as the points the solver tried lie from those it kept.
    assert spring.peak == pytest.approx(float(np.max(np.abs(tracks["v"]))), rel=1e-3)
    assert close(tracks, in_python(cart(opaque=True, spring=Peaked)), 1e-4)


class Listing(Spring):
    """Keeps every speed it was asked at in a list."""

    def __init__(self, name, network, x, v, push, stiffness, damping, force=None):
        self.setup()
        self.seen = []

    def evaluate_states(self):
        if self.opaque:
            random.random()
        x, v = self.x.value, self.v.value
        self.seen.append(v)
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * v * abs(v)


def test_what_a_component_in_python_remembers_in_a_list_keeps_python_s_steps():
    network = cart(opaque=True, spring=Listing)
    solver, tracks = solve(network)
    compiled = code(solver)
    # The loop found the list changed at its first call, kept none of its steps, and is not asked again.
    assert compiled.python_steps and compiled.unwatched is not None and "holds" in compiled.unwatched
    assert "holds" in str(runtime.python_notes(solver._cache()))
    before = lane.ENABLED
    lane.ENABLED = False
    try:
        other = cart(opaque=True, spring=Listing)
        _, reference = solve(other)
    finally:
        lane.ENABLED = before
    # The same steps as without the loop, and the same list: the tries that were not kept left nothing in it.
    assert same(tracks, reference)
    mine = next(c for c in network.component_list if c.name == "Spring").seen
    theirs = next(c for c in other.component_list if c.name == "Spring").seen
    assert mine == theirs


def test_a_minimal_history_follows_what_a_component_in_python_gives():
    def kept(opaque):
        network = cart(opaque=opaque)
        spring = next(c for c in network.component_list if c.name == "Spring")
        result = Transient(network).solve(dt=0.01, t_final=1.5, history="minimal", verbose=False, store={
            "force": {"largest": (spring.force, "max"), "trace": (spring.force, "trace")}, "x": (spring.x, "final")})
        return result["force"]["largest"], np.array(result["force"]["trace"], dtype=float), result["x"]

    found, reference = kept(True), kept(False)
    assert found[0] == reference[0] and np.array_equal(found[1], reference[1]) and found[2] == reference[2]


def test_a_study_of_a_model_with_a_component_in_python_makes_its_code_once():
    def study(opaque):
        network = cart(opaque=opaque, event=True)
        spring = next(c for c in network.component_list if c.name == "Spring")
        solver = Transient(network)
        start = network.snapshot()
        ends = []
        for stiffness in (40.0, 55.0, 30.0, 40.0):
            network.restore(start)
            spring.stiffness.value = stiffness
            solver.initialize(verbose=False)
            _, tracks = solve(network, solver=solver)
            ends.append((tracks["x"][-1], tracks["force"][-1], len(tracks["x"])))
        return solver, ends

    solver, found = study(True)
    compiled = code(solver)
    _, reference = study(False)
    assert found == reference
    # The first and the last sample are the same model, and the same numbers.
    assert found[0] == found[3] and found[0] != found[1]
    assert compiled.python_steps and compiled.unwatched is None and loop(solver) is not None
    assert solver._cache().__dict__.get("_orders_compiled", (None, 0))[1] <= 1


class Fork(Component):
    """In Python: gives the next component a name and a table to read, which are not numbers."""

    def __init__(self, name, network, x, choice=None, table=None):
        self.setup()

    def evaluate_states(self):
        random.random()
        self.choice.value = "stiff" if self.x.value > 0.0 else "soft"
        self.table.value = {"stiff": 1.0 + self.x.value, "soft": 0.5}


class Chosen(Spring):
    """In Python too: reads the name and the table, and gives the force as a number."""

    def __init__(self, name, network, x, v, push, stiffness, damping, choice, table, force=None):
        self.setup()

    def evaluate_states(self):
        random.random()
        x, v = self.x.value, self.v.value
        scale = self.table.value[self.choice.value]
        self.force.value = self.push.value - scale * self.stiffness.value * x - self.damping.value * v * abs(v)


def forked():
    network = Network("Forked")
    x, v, push = State(0.3), State(0.0), State(0.0)
    stiffness, damping, mass = State(40.0), State(0.8), State(2.0)
    Sequence("Push", network, target=push, times=[0.0, 0.4, 0.9], values=[0.0, 5.0, -2.0])
    fork = Fork("Fork", network, x=x)
    part = Chosen("Spring", network, x=x, v=v, push=push, stiffness=stiffness, damping=damping,
                  choice=fork.choice, table=fork.table)
    Cart("Cart", network, x=x, v=v, force=part.force, mass=mass)
    meter = Meter("Meter", network, force=part.force, v=v)
    network.track("x", x)
    network.track("v", v)
    network.track("force", part.force)
    network.track("power", meter.power)
    return network


def test_components_in_python_that_pass_each_other_what_is_not_a_number_keep_python_s_steps():
    network = forked()
    solver, tracks = solve(network)
    compiled = code(solver)
    # The step loop keeps what every State held at the step before, and it keeps numbers.
    assert len(compiled.python_steps) == 2 and loop(solver) is None
    assert "not a number" in compiled.python_in_loop() and "not a number" in str(runtime.python_notes(solver._cache()))
    assert close(tracks, in_python(forked()), 1e-9)
    # The network is left with the name and the table of the point the run ended at.
    fork = next(c for c in network.component_list if c.name == "Fork")
    assert fork.choice.value == ("stiff" if tracks["x"][-1] > 0.0 else "soft")
    assert fork.table.value["stiff"] == 1.0 + tracks["x"][-1]
    assert float(np.min(tracks["x"])) < 0.0 < float(np.max(tracks["x"]))


class Motion(Component):
    """The cart itself in Python: it gives the rates the solver integrates, for a group of States."""

    def __init__(self, name, network, state, force, mass, x_dot=None, v_dot=None):
        self.setup()

    def evaluate_states(self):
        random.random()
        x, v = self.state.value
        self.x_dot.value = float(v)
        self.v_dot.value = self.force.value / self.mass.value

    @property
    def dynamics(self):
        return [(self.state[0], self.x_dot), (self.state[1], self.v_dot)]


class GroupSpring(Component):
    """Compiled: the force from the two States of the cart's group."""

    def __init__(self, name, network, state, push, stiffness, damping, force=None):
        self.setup()

    def evaluate_states(self):
        x, v = self.state.value[0], self.state.value[1]
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * v * abs(v)


def test_a_component_in_python_gives_the_rates_of_a_group_of_states():
    def build():
        network = Network("Group Cart")
        state, push = StateArray([State(0.3), State(0.0)]), State(0.0)
        Sequence("Push", network, target=push, times=[0.0, 0.4, 0.9], values=[0.0, 5.0, -2.0])
        spring = GroupSpring("Spring", network, state=state, push=push, stiffness=State(40.0), damping=State(0.8))
        Motion("Cart", network, state=state, force=spring.force, mass=State(2.0))
        network.track("x", state[0])
        network.track("force", spring.force)
        return network

    def run(network):
        solver = Transient(network)
        result = solver.solve(dt=0.01, t_final=1.5, history="tracked", verbose=False)
        return solver, {name: np.array(entry["values"], dtype=float) for name, entry in result["tracked"].items()}

    solver, tracks = run(build())
    assert code(solver).python_steps and loop(solver) is not None and code(solver).unwatched is None
    _, reference = solve(cart(opaque=False))
    # The same cart as the one of two States.
    assert float(np.max(np.abs(tracks["x"] - reference["x"]))) < 1e-9
    before = lane.ENABLED, runtime.COMPILED
    lane.ENABLED = runtime.COMPILED = False
    try:
        _, python = run(build())
    finally:
        lane.ENABLED, runtime.COMPILED = before
    assert float(np.max(np.abs(tracks["x"] - python["x"]))) < 1e-8


def test_a_solve_that_starts_from_initialize_takes_the_same_steps():
    network = cart(opaque=True, event=True)
    solver = Transient(network)
    solver.initialize(verbose=False)
    _, tracks = solve(network, solver=solver)
    _, reference = solve(cart(opaque=True, event=True))
    assert same(tracks, reference) and loop(solver) is not None


# ---- What a call of a component in Python leaves behind ---------------------------------------
def spring_of(network):
    return next(c for c in network.component_list if c.name == "Spring")


def general(network, **more):
    """The tracks the same network gives on compiled rows without the step loop."""
    before = lane.ENABLED
    lane.ENABLED = False
    try:
        return solve(network, **more)[1]
    finally:
        lane.ENABLED = before


class Whole(Spring):
    """Keeps the largest speed it has seen in a number that starts as a whole number."""

    def __init__(self, name, network, x, v, push, stiffness, damping, force=None):
        self.setup()
        self.peak = 0

    def evaluate_states(self):
        random.random()
        x, v = self.x.value, self.v.value
        self.peak = max(self.peak, abs(v))
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * v * (1.0 + self.peak)


class Level(Spring):
    """Keeps how far the cart has been from its start in a number that starts as a truth value."""

    def __init__(self, name, network, x, v, push, stiffness, damping, force=None):
        self.setup()
        self.peak = False

    def evaluate_states(self):
        random.random()
        x, v = self.x.value, self.v.value
        self.peak = max(self.peak, abs(x - 0.3))
        self.force.value = (self.push.value - self.stiffness.value * x - self.damping.value * v * abs(v)
                            - self.peak)


@pytest.mark.parametrize("spring", [Whole, Level])
def test_a_number_a_component_remembers_may_become_another_kind_of_number(spring):
    network = cart(spring=spring)
    solver, tracks = solve(network)
    reference_network = cart(spring=spring)
    reference = in_python(reference_network)
    assert close(tracks, reference, 1e-4)
    assert spring_of(network).peak == pytest.approx(spring_of(reference_network).peak, rel=1e-3)
    assert type(spring_of(network).peak) is float and spring_of(network).peak > 0.1
    # The code that was made for a whole number or a truth value was made again for the fraction.
    assert code(solver).python_steps and loop(solver) is not None and code(solver).unwatched is None
    other = cart(spring=spring)
    assert close(general(other), reference, 1e-4)
    assert spring_of(other).peak == pytest.approx(spring_of(reference_network).peak, rel=1e-3)


GAIN = 1.0
SETTINGS = type(math)("settings_of_the_test")
SETTINGS.gain = 1.0


class Shelf:
    def __init__(self):
        self.gain = 1.0


class Switched(Spring):
    """Leaves a gain for another component: 2 while the cart is left of its rest, 1 on the right."""

    gain = 1.0
    where = "shelf"
    shelf = None

    def evaluate_states(self):
        global GAIN
        random.random()
        x, v = self.x.value, self.v.value
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * v * abs(v)
        gain = 1.0 if x > 0.0 else 2.0
        if self.where == "shelf":
            self.shelf.gain = gain
        elif self.where == "module":
            GAIN = gain
        elif self.where == "class":
            Switched.gain = gain
        else:
            SETTINGS.gain = gain


class Reading(Component):
    """Compiled: reads the gain where the spring left it."""

    where = "shelf"
    shelf = None

    def __init__(self, name, network, force, reading=None):
        self.setup()

    def evaluate_states(self):
        if self.where == "shelf":
            gain = self.shelf.gain
        elif self.where == "module":
            gain = GAIN
        elif self.where == "class":
            gain = Switched.gain
        else:
            gain = SETTINGS.gain
        self.reading.value = gain * self.force.value


def switched(where):
    global GAIN
    GAIN = Switched.gain = SETTINGS.gain = 1.0
    network = cart(spring=Switched)
    part = spring_of(network)
    reader = Reading("Reading", network, force=part.force)
    part.where = reader.where = where
    part.shelf = reader.shelf = Shelf()
    network.track("reading", reader.reading)
    return network


@pytest.mark.parametrize("where", ["shelf", "module", "class", "another module"])
@pytest.mark.parametrize("t_final", [1.3, 1.5])
def test_a_number_that_a_component_in_python_changes_for_a_while_is_seen(where, t_final):
    # At 1.3 the cart is back on the right: the gain ends as it began, and was 2 on the way.
    solver, tracks = solve(switched(where), t_final=t_final)
    reference = in_python(switched(where), t_final=t_final)
    doubled = np.abs(reference["reading"] - 2.0 * reference["force"]) < 1e-9 * (1.0 + np.abs(reference["force"]))
    assert 20 < int(np.sum(doubled)) < len(doubled) - 20
    assert bool(doubled[-1]) == (t_final == 1.5)
    assert close(tracks, reference, 1e-6)
    # Python took the steps at which the gain first changed; the code made then reads the gain as
    # it runs, and the loop went on.
    assert code(solver).python_steps and loop(solver) is not None and code(solver).unwatched is None
    # The module, the class and the other module end with the gain of the last point.
    assert (GAIN, Switched.gain, SETTINGS.gain) == tuple(
        (2.0 if t_final == 1.5 else 1.0) if place == where else 1.0 for place in ("module", "class", "another module"))
    assert close(general(switched(where), t_final=t_final), reference, 1e-6)


class Paced(Spring):
    """The push also follows the step size."""

    def evaluate_states(self):
        random.random()
        x, v = self.x.value, self.v.value
        self.force.value = (self.push.value + 200.0 * self.dt - self.stiffness.value * x
                            - self.damping.value * v * abs(v))


class Dividing(Spring):
    """Divides by the step size once the run has started."""

    def evaluate_states(self):
        random.random()
        x, v = self.x.value, self.v.value
        scale = 0.01 / self.dt if self.network.time.value > 0.0 else 1.0
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * scale * v * abs(v)


def test_the_network_ends_with_what_the_step_size_of_the_last_step_gives():
    network = cart(spring=Paced)
    solver = Transient(network)
    result = solver.solve(dt=0.01, t_final=0.8, history="tracked", verbose=False)
    force = result["tracked"]["force"]["values"]
    assert loop(solver) is not None and code(solver).python_steps
    reference_network = cart(spring=Paced)
    reference = in_python(reference_network, t_final=0.8)
    assert spring_of(network).force.value == pytest.approx(force[-1], rel=1e-12)
    assert spring_of(network).force.value == pytest.approx(spring_of(reference_network).force.value, rel=1e-7)
    assert result["components"]["Spring"]["force"]["final"] == pytest.approx(reference["force"][-1], rel=1e-7)
    # A component that divides by the step size is not asked with none.
    _, tracks = solve(cart(spring=Dividing))
    assert close(tracks, in_python(cart(spring=Dividing)), 1e-6)


@pytest.mark.parametrize("event", [False, True])
def test_every_row_of_a_full_history_has_the_step_size_of_its_step(event):
    solver, tracks = solve(cart(spring=Paced, event=event), history="full")
    assert loop(solver) is not None and code(solver).python_steps
    reference = in_python(cart(spring=Paced, event=event), history="full")
    assert close(tracks, reference, 1e-6)


class Holding(Spring):
    """Gives a State only while the push is off; on its other calls the State keeps what it was last given."""

    def __init__(self, name, network, x, v, push, stiffness, damping, held, force=None):
        self.setup()

    def evaluate_states(self):
        random.random()
        x, v = self.x.value, self.v.value
        if self.push.value < 1.0:
            self.held.value = 1.0 + x
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * v * abs(v)


class Held(Component):
    """Compiled: reads the held value."""

    def __init__(self, name, network, held, v, reading=None):
        self.setup()

    def evaluate_states(self):
        self.reading.value = self.held.value * (1.0 + self.v.value)


def holding(kind):
    held = State(0.0)
    network = cart(spring=Holding, event=kind == "event", sampled=kind == "sampled", held=held)
    reader = Held("Held", network, held=held, v=spring_of(network).v)
    network.track("held", held)
    network.track("reading", reader.reading)
    return network


@pytest.mark.parametrize("kind", ["schedule", "event", "sampled"])
def test_a_state_given_on_some_calls_keeps_what_it_was_last_given(kind):
    network = holding(kind)
    solver, tracks = solve(network)
    assert loop(solver) is not None and code(solver).python_steps and code(solver).unwatched is None
    reference_network = holding(kind)
    reference = in_python(reference_network)
    # It was 1.3 at the start and is held at other values while the push is on.
    assert float(np.min(reference["held"])) < 1.0 < float(np.max(reference["held"]))
    assert close(tracks, reference, 1e-6)
    assert spring_of(network).held.value == pytest.approx(spring_of(reference_network).held.value, rel=1e-7)
    assert close(general(holding(kind)), reference, 1e-6)


def strong(t, x, push):
    """A hard push once the cart is left of -0.05, so that the step at hand is cut short there."""
    if x < -0.05:
        return 600.0
    if x > 0.1:
        return 0.0
    return push


class Tripping(Spring):
    """Trips a latch a little past where the push sets in, and adds 3 to its force from then on.

    The solver's first, full step goes past both; the step it keeps ends where
    the push sets in, before the latch. ``kept`` says where the latch is held.
    """

    kept = "flag"
    limit = -0.0535

    def __init__(self, name, network, x, v, push, stiffness, damping, force=None):
        self.setup()
        self.tripped = False
        self.mode = "closed"
        self.memory = Shelf()
        self.memory.gain = False

    def evaluate_states(self):
        random.random()
        x, v = self.x.value, self.v.value
        past = x < self.limit
        if self.kept == "flag":
            # Given anew at every call.
            self.tripped = self.tripped or past
            tripped = self.tripped
        elif self.kept == "first":
            # Given for the first time at the try.
            if past:
                self.tripped = True
            tripped = self.tripped
        elif self.kept == "name":
            self.mode = "open" if (past or self.mode == "open") else "closed"
            tripped = self.mode == "open"
        else:
            # On an object of the component's own.
            if past:
                self.memory.gain = True
            tripped = self.memory.gain
        self.force.value = (self.push.value + (3.0 if tripped else 0.0) - self.stiffness.value * x
                            - self.damping.value * v * abs(v))


def tripping(kept):
    network = cart(spring=Tripping, event=True, function=strong)
    spring_of(network).kept = kept
    return network


@pytest.mark.parametrize("kept", ["flag", "first", "name", "object"])
def test_a_try_that_is_not_kept_leaves_nothing_in_what_a_component_remembers(kept):
    solver, tracks = solve(tripping(kept))
    reference = in_python(tripping(kept))
    high = reference["force"] > 500.0
    row = int(np.flatnonzero(high[1:] & ~high[:-1])[-1]) + 1
    # The step that is kept ends before the latch: the force there has no 3 in it.
    assert tracks["time"][row] == pytest.approx(reference["time"][row], rel=1e-7)
    assert tracks["force"][row] == pytest.approx(reference["force"][row], rel=1e-6)
    assert close(tracks, reference, 1e-6)
    compiled = code(solver)
    if kept in ("flag", "first"):
        # A number or a truth value the component gives itself goes with the steps.
        assert loop(solver) is not None and compiled.unwatched is None and compiled.python_in_loop() is None
    elif kept == "name":
        assert "not a number" in compiled.python_in_loop()
    else:
        assert "holds" in compiled.unwatched
    other = general(tripping(kept))
    assert close(other, reference, 1e-6)
    if kept == "object":
        # The steps that were not kept were put back to the last number: Python's own steps went on
        # from there as if the loop had not tried.
        assert same(tracks, other)


class Named(Spring):
    """Gives itself a name and a pair at every call, beside a number."""

    def __init__(self, name, network, x, v, push, stiffness, damping, force=None):
        self.setup()
        self.side = "right"
        self.point = (0.0, 0.0)
        self.speed = 0.0

    def evaluate_states(self):
        random.random()
        x, v = self.x.value, self.v.value
        self.side = "left" if x < 0.0 else "right"
        self.point = (x, v)
        self.speed = abs(v)
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * v * abs(v)


def test_a_full_history_has_the_names_a_component_in_python_gave_itself_at_every_step():
    def full(network):
        return Transient(network).solve(dt=0.01, t_final=1.0, history="full", verbose=False)["components"]["Spring"]

    found = full(cart(spring=Named))
    before = lane.ENABLED, runtime.COMPILED
    lane.ENABLED = runtime.COMPILED = False
    try:
        reference = full(cart(spring=Named))
    finally:
        lane.ENABLED, runtime.COMPILED = before
    assert found["side"]["values"] == reference["side"]["values"]
    assert {"left", "right"} == set(reference["side"]["values"])
    assert np.allclose(np.array(found["point"]["values"]), np.array(reference["point"]["values"]), rtol=1e-6,
                       atol=1e-9)
    assert np.allclose(found["speed"]["values"], reference["speed"]["values"], rtol=1e-6, atol=1e-9)


class Leaving(Spring):
    """Leaves a gain on a shared object, another at every point."""

    shelf = None

    def evaluate_states(self):
        random.random()
        x, v = self.x.value, self.v.value
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * v * abs(v)
        self.shelf.gain = 1.0 + 0.5 * x * x


def stiffer(kind, spring):
    """The cart with a Sequence of ``kind``; 'sensor' makes the spring stiffer once the cart passes zero."""
    import fullplot as fplt

    network = cart(spring=spring, event=kind == "event", sampled=kind == "sampled")
    part = spring_of(network)
    if spring is Leaving:
        reader = Reading("Reading", network, force=part.force)
        part.shelf = reader.shelf = Shelf()
        network.track("reading", reader.reading)
    if kind == "sensor":
        line = fplt.Trace(x=[0.0, 10.0], y=[0.0, 0.0], name="Zero", role="blueline")
        sensor = Sensor("Sensor", network, reading=part.x, conditions=line)
        program = Sequence("Program", network)
        program.command(part.stiffness, fplt.Trace(x=[0.0, 10.0], y=[60.0, 60.0], name="Stiffer", role="command"),
                        condition=(sensor, "Zero"))
        network.track("stiffness", part.stiffness)
    return network


def switches(result):
    return [(round(float(e["time"]), 6), e["sequence"], float(e["value"])) for e in result["events"]["sequence"]]


@pytest.mark.parametrize("spring", [Listing, Leaving])
@pytest.mark.parametrize("kind", ["schedule", "event", "sampled", "sensor"])
def test_steps_that_are_not_kept_leave_no_switch_or_sensor_event_behind(kind, spring):
    def run(network):
        result = Transient(network).solve(dt=0.01, t_final=1.5, history="tracked", verbose=False)
        return result, {name: np.array(entry["values"], dtype=float) for name, entry in result["tracked"].items()}

    result, tracks = run(stiffer(kind, spring))
    before = lane.ENABLED, runtime.COMPILED
    lane.ENABLED = runtime.COMPILED = False
    try:
        reference_result, reference = run(stiffer(kind, spring))
    finally:
        lane.ENABLED, runtime.COMPILED = before
    assert close(tracks, reference, 1e-6)
    assert switches(result) == switches(reference_result)


class Stopped(Spring):
    """Meets Ctrl-C, or an exit, once: as a signal that arrives while it runs."""

    kind = KeyboardInterrupt
    fired = False

    def evaluate_states(self):
        random.random()
        x, v = self.x.value, self.v.value
        if self.network.time.value > 0.5 and not Stopped.fired:
            Stopped.fired = True
            raise self.kind("stop")
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * v * abs(v)


@pytest.mark.parametrize("kind", [KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("looped", [True, False])
def test_ctrl_c_inside_a_component_in_python_stops_the_solve(kind, looped):
    Stopped.fired, Stopped.kind = False, kind
    network = cart(spring=Stopped)
    before = lane.ENABLED
    lane.ENABLED = looped
    try:
        with pytest.raises(kind):
            solve(network)
    finally:
        lane.ENABLED = before
    # The network is at a point the solver had given it: the last step before the stop, or, where
    # the loop took the steps on its own, the point its run began at.
    assert Stopped.fired and float(network.time.value) < 0.52
    if not looped:
        assert float(network.time.value) > 0.4
    # And the solve can be taken up again from there.
    _, rest = solve(network, t_final=1.0)
    assert rest["time"][-1] == pytest.approx(1.0)


SEEN = []


class Telling(Spring):
    """Reads the clock and the speed past their ``value``: as a text, and where the State keeps it."""

    def evaluate_states(self):
        random.random()
        SEEN.append(str(self.network.time))
        x, v = self.x.value, self.v._value
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * v * abs(v)


def test_a_state_read_past_its_value_is_the_state_of_the_step_at_hand():
    SEEN.clear()
    solver, tracks = solve(cart(spring=Telling), t_final=0.5)
    assert loop(solver) is not None and code(solver).python_steps
    told = {text.split("value=")[1].rstrip(")") for text in SEEN}
    SEEN.clear()
    reference = in_python(cart(spring=Telling), t_final=0.5)
    assert told == {text.split("value=")[1].rstrip(")") for text in SEEN} and len(told) > 50
    assert close(tracks, reference, 1e-6)


class Plain(Spring):
    """The same spring, compiled."""

    def evaluate_states(self):
        x, v = self.x.value, self.v.value
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * v * abs(v)


@pytest.mark.parametrize("spring", [Spring, Plain])
@pytest.mark.parametrize("kind", ["schedule", "event", "sampled"])
def test_linearize_at_a_saved_time_takes_the_command_that_was_in_force_then(kind, spring):
    def matrices():
        network = cart(spring=spring, event=kind == "event", sampled=kind == "sampled")
        solver = Transient(network)
        solver.solve(dt=0.01, t_final=1.0, history="full", verbose=False)
        part = spring_of(network)
        meter = next(c for c in network.component_list if c.name == "Meter")
        return solver.linearize(inputs=[part.stiffness, part.damping], outputs=[part.force, meter.power],
                                times=[0.25, 0.5, 0.75], verbose=False)

    found = matrices()
    before = lane.ENABLED, runtime.COMPILED
    lane.ENABLED = runtime.COMPILED = False
    try:
        reference = matrices()
    finally:
        lane.ENABLED, runtime.COMPILED = before
    for time_value in reference:
        for name in ("A", "B", "C", "D", "x0", "xdot0", "u0", "y0"):
            mine = np.asarray(getattr(found[time_value], name), dtype=float)
            theirs = np.asarray(getattr(reference[time_value], name), dtype=float)
            assert float(np.max(np.abs(mine - theirs))) <= 1e-5 * max(float(np.max(np.abs(theirs))), 1e-12), \
                (time_value, name)


class Tabled(Spring):
    """Reads its stiffness from a table it holds; ``writes`` also puts the speed into an array to work with."""

    writes = False

    def __init__(self, name, network, x, v, push, stiffness, damping, force=None):
        self.setup()
        self.grid = np.linspace(-1.0, 1.0, 9)
        self.table = {"scale": np.linspace(0.8, 1.2, 9)}
        self.last = np.zeros(2)

    def evaluate_states(self):
        random.random()
        x, v = self.x.value, self.v.value
        scale = float(np.interp(x, self.grid, self.table["scale"]))
        if self.writes:
            self.last[0] = v
            self.last[1] = abs(v)
            v = float(self.last[0])
        drag = self.damping.value * v * abs(v)
        self.force.value = self.push.value - scale * self.stiffness.value * x - drag


@pytest.mark.parametrize("writes", [False, True])
def test_an_array_a_component_in_python_holds_is_read_and_not_written_while_the_loop_runs(writes):
    def build():
        network = cart(spring=Tabled, event=True)
        spring_of(network).writes = writes
        return network

    network = build()
    solver, tracks = solve(network)
    compiled = code(solver)
    part = spring_of(network)
    # The arrays can be written to again once the code has returned.
    assert part.grid.flags.writeable and part.table["scale"].flags.writeable and part.last.flags.writeable
    other_network = build()
    other = general(other_network)
    if writes:
        # No call can write into the array while the loop is ahead of the network: Python's own
        # steps took the model, and the array holds what the last point gave.
        assert "writes into an array" in compiled.unwatched
        assert same(tracks, other)
        assert np.array_equal(part.last, spring_of(other_network).last) and part.last[1] > 0.0
    else:
        assert compiled.unwatched is None and loop(solver) is not None and compiled.python_in_loop() is None
        assert close(tracks, other, 1e-9)
        assert close(tracks, in_python(build()), 1e-7)


class Weighted(Component):
    """A mass on a spring whose stiffness and damping come as a pair. Compiled."""

    def __init__(self, name, network, x, v, weights, x_dot=None, v_dot=None):
        self.setup()

    def evaluate_states(self):
        weights = self.weights.value
        self.x_dot.value = self.v.value
        self.v_dot.value = -(weights[0] * self.x.value + weights[1] * self.v.value) / 2.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot), (self.v, self.v_dot)]


class Weights(Component):
    """In Python: gives the pair as whole numbers on the right, and as fractions on the left."""

    def __init__(self, name, network, x, weights=None, count=None):
        self.setup()

    def evaluate_states(self):
        random.random()
        if self.x.value > 0.0:
            self.weights.value = np.array([40, 1])
            self.count.value = True
        else:
            self.weights.value = np.array([40.5, 1.5])
            self.count.value = 2.5


@pytest.fixture
def made(monkeypatch):
    """One entry for each time code is made for a model."""
    from fullflow.Engine.compiler import program as compiler

    found = []
    original = compiler.CompiledTransient.__init__

    def counting(self, cache, program, reorder=False, fold_numbers=False):
        if not fold_numbers:
            # The second reading of a model, with its numbers as part of the code, is the same making.
            found.append(1)
        original(self, cache, program, reorder, fold_numbers)

    monkeypatch.setattr(compiler.CompiledTransient, "__init__", counting)
    return found


def test_a_component_in_python_that_gives_whole_numbers_and_fractions_in_turn_gets_code_for_fractions(made):
    def build():
        network = Network("Weighted")
        x, v = State(0.3), State(0.0)
        giver = Weights("Weights", network, x=x)
        Weighted("Mass", network, x=x, v=v, weights=giver.weights)
        network.track("x", x)
        network.track("v", v)
        network.track("count", giver.count)
        return network

    def run(network):
        solver = Transient(network)
        start = network.snapshot()
        found = []
        for _ in range(3):
            network.restore(start)
            result = solver.solve(dt=0.01, t_final=1.2, history="tracked", verbose=False)
            found.append({name: np.array(entry["values"], dtype=float) for name, entry in result["tracked"].items()})
        return solver, found

    solver, tracks = run(build())
    # The cart crosses to the left and comes back: the pair changes its kind twice in every solve.
    assert float(np.min(tracks[0]["x"])) < 0.0 < float(tracks[0]["x"][-1])
    assert {1.0, 2.5} == set(tracks[0]["count"].tolist())
    # Code for whole numbers once, then code that holds floats there, and no more for the solves after.
    assert len(made) == 2 and loop(solver) is not None and code(solver).unwatched is None
    assert same(tracks[1], tracks[2])
    before = lane.ENABLED, runtime.COMPILED
    lane.ENABLED = runtime.COMPILED = False
    try:
        _, reference = run(build())
    finally:
        lane.ENABLED, runtime.COMPILED = before
    for found in tracks:
        assert close(found, reference[0], 1e-7)
    del made[:]
    lane.ENABLED = False
    try:
        _, other = run(build())
    finally:
        lane.ENABLED = before[0]
    assert len(made) == 2
    for found in other:
        assert close(found, reference[0], 1e-7)
