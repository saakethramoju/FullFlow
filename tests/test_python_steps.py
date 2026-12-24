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
    # A number that a component in Python gives on an object the others read is a memory that
    # steps taken on the buffers do not put back: the step loop leaves the model to the solver's
    # own steps, and says why.
    assert code(solver).python_steps and "changes a number (" in code(solver).unwatched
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
def test_an_array_a_component_in_python_holds_may_be_read_and_not_written_in_the_loop(writes):
    def build():
        network = cart(spring=Tabled, event=True)
        spring_of(network).writes = writes
        return network

    network = build()
    solver, tracks = solve(network)
    compiled = code(solver)
    part = spring_of(network)
    # The arrays are compared, not locked: they can be written to as ever.
    assert part.grid.flags.writeable and part.table["scale"].flags.writeable and part.last.flags.writeable
    other_network = build()
    other = general(other_network)
    if writes:
        # The array was found changed after the first call that wrote into it, and put back:
        # Python's own steps took the model, and the array holds what the last point gave.
        assert "an array" in compiled.unwatched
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


# ---- What a component in Python reaches past its own numbers ---------------------------------------
class Guarded(Spring):
    """Works in an array it holds, and takes care of its own errors."""

    def __init__(self, name, network, x, v, push, stiffness, damping, force=None):
        self.setup()
        self.work = np.zeros(2)

    def evaluate_states(self):
        random.random()
        try:
            np.multiply(self.v.value, abs(self.v.value), out=self.work[:1])
            self.work[1] = self.stiffness.value * self.x.value
            self.force.value = self.push.value - self.work[1] - self.damping.value * self.work[0]
        except Exception:
            self.force.value = 0.0


def test_a_component_that_looks_after_its_own_errors_gets_no_error_to_look_after():
    network = cart(spring=Guarded)
    solver, tracks = solve(network)
    reference = in_python(cart(spring=Guarded))
    # The cart moves: nothing was raised in the component for its handler to answer with a force of 0.
    assert float(np.max(np.abs(tracks["x"] - 0.3))) > 0.1
    assert close(tracks, reference, 1e-9)
    # Its array was found changed, and Python's own steps took the model.
    assert "array" in code(solver).unwatched
    assert same(tracks, general(cart(spring=Guarded)))


class Kept(Spring):
    """Trips a latch a little past where the push sets in; ``where`` says where the latch is kept."""

    where = "array"
    limit = -0.0535
    other = None

    def __init__(self, name, network, x, v, push, stiffness, damping, force=None):
        self.setup()
        self.memory = None

    def evaluate_states(self):
        random.random()
        x, v = self.x.value, self.v.value
        past = x < self.limit
        where = self.where
        if where in ("array", "list"):
            # In what a State holds, changed where it lies.
            if past:
                self.memory.value[0] = True
            tripped = bool(self.memory.value[0])
        elif where == "dict":
            if past:
                self.memory.value["tripped"] = True
            tripped = self.memory.value["tripped"]
        elif where == "direct":
            # In a State, past its ``value``.
            if past:
                self.memory._value = True
            tripped = self.memory.value
        elif where == "other dict":
            # In what another component holds.
            if past:
                self.other.notes["tripped"] = True
            tripped = self.other.notes["tripped"]
        elif where == "other array":
            if past:
                self.other.table[0] = 1.0
            tripped = self.other.table[0] > 0.5
        else:
            if past:
                self.other.helper.gain = True
            tripped = self.other.helper.gain
        self.force.value = (self.push.value + (3.0 if tripped else 0.0) - self.stiffness.value * x
                            - self.damping.value * v * abs(v))


def kept(where):
    network = cart(spring=Kept, event=True, function=strong)
    part = spring_of(network)
    part.where = where
    part.memory = State({"array": np.zeros(2), "list": [False], "dict": {"tripped": False}}.get(where, False))
    meter = next(c for c in network.component_list if c.name == "Meter")
    meter.notes, meter.table, meter.helper = {"tripped": False}, np.zeros(2), Shelf()
    meter.helper.gain = False
    part.other = meter
    return network


@pytest.mark.parametrize("where", ["array", "list", "dict", "direct", "other dict", "other array", "other object"])
def test_a_latch_kept_where_the_buffers_do_not_reach_keeps_python_s_steps(where):
    solver, tracks = solve(kept(where))
    reference = in_python(kept(where))
    high = reference["force"] > 500.0
    row = int(np.flatnonzero(high[1:] & ~high[:-1])[-1]) + 1
    # The step that is kept ends before the latch: the force there has no 3 in it.
    assert tracks["time"][row] == pytest.approx(reference["time"][row], rel=1e-7)
    assert tracks["force"][row] == pytest.approx(reference["force"][row], rel=1e-6)
    assert close(tracks, reference, 1e-6)
    # The try that tripped it was put back, and the loop does without the model.
    assert code(solver).unwatched is not None
    assert same(tracks, general(kept(where)))


LEVEL = 1


def level(x, truth):
    """A whole number, another, and then a fraction, as the cart comes in from the right."""
    if x > 0.2:
        return False if truth else 1
    if x > 0.1:
        return True if truth else 2
    return 2.5


class Stepped(Spring):
    """Leaves a number for another component that is a whole number or a truth value first, and a fraction later."""

    gain = 1
    where = "shelf"
    truth = False
    shelf = None

    def evaluate_states(self):
        global LEVEL
        random.random()
        x, v = self.x.value, self.v.value
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * v * abs(v)
        gain = level(x, self.truth)
        if self.where == "shelf":
            self.shelf.gain = gain
        elif self.where == "module":
            LEVEL = gain
        else:
            Stepped.gain = gain


class Levelled(Component):
    """Compiled: reads the number where the spring left it."""

    where = "shelf"
    shelf = None

    def __init__(self, name, network, force, reading=None):
        self.setup()

    def evaluate_states(self):
        if self.where == "shelf":
            gain = self.shelf.gain
        elif self.where == "module":
            gain = LEVEL
        else:
            gain = Stepped.gain
        self.reading.value = gain * self.force.value


def stepped(where, truth):
    global LEVEL
    LEVEL = Stepped.gain = level(0.3, truth)
    network = cart(spring=Stepped)
    part = spring_of(network)
    reader = Levelled("Reading", network, force=part.force)
    part.where = reader.where = where
    part.truth = truth
    part.shelf = reader.shelf = Shelf()
    part.shelf.gain = level(0.3, truth)
    network.track("reading", reader.reading)
    return network


@pytest.mark.parametrize("truth", [False, True])
@pytest.mark.parametrize("where", ["shelf", "module", "class"])
def test_a_number_left_for_code_may_become_a_fraction(where, truth):
    solver, tracks = solve(stepped(where, truth))
    reference = in_python(stepped(where, truth))
    force = reference["force"]
    plenty = np.abs(force) > 1e-6
    gains = set(np.round(reference["reading"][plenty] / force[plenty], 6).tolist())
    assert gains == ({0.0, 1.0, 2.5} if truth else {1.0, 2.0, 2.5})
    assert close(tracks, reference, 1e-6)
    assert "changes a number (" in code(solver).unwatched
    assert close(general(stepped(where, truth)), reference, 1e-6)


REGISTRY = {"shelf": None}


def shelf_of(shelf=Shelf()):
    return shelf


class Passing(Spring):
    """Doubles a gain for the two steps in which the cart passes its rest, on a shelf it reaches in one of several ways."""

    where = "network"
    other = None

    def evaluate_states(self):
        random.random()
        x, v = self.x.value, self.v.value
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * v * abs(v)
        inside = abs(x) < 0.012
        where = self.where
        if where == "network":
            self.network.shelf.gain = 2.0 if inside else 1.0
        elif where == "other":
            self.other.shelf.gain = 2.0 if inside else 1.0
        elif where == "registry":
            REGISTRY["shelf"].gain = 2.0 if inside else 1.0
        elif where == "default":
            shelf_of().gain = 2.0 if inside else 1.0
        else:
            self.network.shelf.drag = "fast" if inside else "slow"


class Passed(Component):
    """Compiled: reads the gain where the spring left it."""

    where = "network"
    shelf = None

    def __init__(self, name, network, force, reading=None):
        self.setup()

    def evaluate_states(self):
        where = self.where
        if where == "other":
            gain = self.shelf.gain
        elif where == "network":
            gain = self.network.shelf.gain
        elif where == "registry":
            gain = REGISTRY["shelf"].gain
        elif where == "default":
            gain = shelf_of().gain
        elif self.network.shelf.drag == "fast":
            gain = 2.0
        else:
            gain = 1.0
        self.reading.value = gain * self.force.value


def passing(where):
    shelf_of().gain = 1.0
    network = cart(spring=Passing, event=True)
    part = spring_of(network)
    reader = Passed("Reading", network, force=part.force)
    part.where = reader.where = where
    shelf = reader.shelf = Shelf()
    shelf.drag = "slow"
    if where in ("network", "name"):
        network.shelf = shelf
    elif where == "other":
        part.other = reader
    elif where == "registry":
        REGISTRY["shelf"] = shelf
    network.track("reading", reader.reading)
    return network


@pytest.mark.parametrize("where", ["network", "other", "registry", "default", "name"])
def test_a_value_changed_for_a_few_steps_is_seen_wherever_it_is_kept(where):
    def doubled(tracks):
        return np.flatnonzero((np.abs(tracks["reading"] - 2.0 * tracks["force"]) < 1e-9 * (1.0 + np.abs(tracks["force"])))
                              & (np.abs(tracks["force"]) > 1e-9)).tolist()

    solver, tracks = solve(passing(where))
    reference = in_python(passing(where))
    # Two rows at each passage, each inside one stretch of steps: back to 1 where the stretch ends.
    assert len(doubled(reference)) == 4
    assert doubled(tracks) == doubled(reference)
    assert close(tracks, reference, 1e-6)
    assert close(general(passing(where)), reference, 1e-6)


class Summing(Spring):
    """Keeps a sum of where the cart was at the times before, and pushes with its mean."""

    def __init__(self, name, network, x, v, push, stiffness, damping, force=None):
        self.setup()
        self.count = 0
        self.last = -1.0
        self.total = 0.0
        self.now = 0.0

    def evaluate_states(self):
        random.random()
        t = self.network.time.value
        x, v = self.x.value, self.v.value
        if t > self.last:
            # A new time: what the last evaluation at the time before held is added.
            self.total += self.now
            self.count += 1
            self.last = t
        self.now = x
        self.force.value = (self.push.value + 0.5 * self.total / self.count - self.stiffness.value * x
                            - self.damping.value * v * abs(v))


@pytest.mark.parametrize("event", [False, True])
def test_accuracy_does_not_combine_what_a_component_remembers(event):
    solver, tracks = solve(cart(spring=Summing, event=event), accuracy=1e-5)
    assert loop(solver) is not None and code(solver).python_steps and code(solver).unwatched is None
    before = lane.ENABLED
    lane.ENABLED = False
    try:
        reference = solve(cart(spring=Summing, event=event), accuracy=1e-5)[1]
    finally:
        lane.ENABLED = before
    # The sum is what the calls made of it, not an answer of the step to be combined with others.
    assert close(tracks, reference, 1e-6)


class Timed(Spring):
    """Keeps the time it first saw the cart on the left: None until then."""

    def __init__(self, name, network, x, v, push, stiffness, damping, force=None):
        self.setup()
        self.since = None

    def evaluate_states(self):
        random.random()
        x, v = self.x.value, self.v.value
        if self.since is None and x < 0.0 and self.network.time.value > 0.0:
            self.since = self.network.time.value
        extra = 0.0 if self.since is None else 0.5
        self.force.value = self.push.value + extra - self.stiffness.value * x - self.damping.value * v * abs(v)


def test_what_is_no_number_for_a_while_makes_code_once_more_and_not_at_every_step(made):
    solver, tracks = solve(cart(spring=Timed))
    reference = in_python(cart(spring=Timed))
    assert float(np.min(reference["x"])) < 0.0
    # Tracks as far apart as the tries of the two routes are, where the time was taken.
    assert close(tracks, reference, 1e-3)
    # Code with a place for the number it kept at the start, and code without one: no more.
    assert len(made) <= 3
    assert "not a number" in code(solver).python_in_loop()


class Reader(Spring):
    """Reads its stiffness from a large table it holds and never changes."""

    def __init__(self, name, network, x, v, push, stiffness, damping, force=None):
        self.setup()
        self.table = {index: 1.0 + 1e-6 * index for index in range(3000)}
        self.rows = [[index, 2.0 * index] for index in range(500)]

    def evaluate_states(self):
        random.random()
        x, v = self.x.value, self.v.value
        scale = self.table[int(1000 * abs(x)) % 3000] * (1.0 + 1e-9 * self.rows[7][1])
        self.force.value = self.push.value - scale * self.stiffness.value * x - self.damping.value * v * abs(v)


def test_a_large_table_a_component_only_reads_is_compared_where_a_stretch_of_steps_ends(monkeypatch):
    from fullflow.Engine.compiler import program
    from fullflow.Solvers.linearization import checkpoints

    compared = []
    real = checkpoints._unchanged

    def unchanged(now, kept):
        if type(kept) in (dict, list) and len(kept) >= 500:
            compared.append(len(kept))
        return real(now, kept)

    monkeypatch.setattr(checkpoints, "_unchanged", unchanged)
    network = cart(spring=Reader, event=True)
    solver, tracks = solve(network)
    compiled = code(solver)
    assert loop(solver) is not None and compiled.unwatched is None
    calls = solver.step_solver.work_statistics["residual_calls"]
    # Compared a few times for each stretch of steps, not at each of the thousands of calls.
    assert compared and len(compared) < calls / 5
    assert close(tracks, in_python(cart(spring=Reader, event=True)), 1e-7)


def test_ctrl_c_that_arrives_between_two_calls_of_the_component_stops_the_solve():
    import signal
    import sys

    from fullflow.Engine.compiler import program

    target = program.CompiledTransient._run_python_step.__code__
    sent = []

    def call(frame, event, argument):
        # Ctrl-C that arrives while compiled code runs: Python looks at it at the first line it
        # runs next, which is in the call back, where nothing could catch what it raised.
        if frame.f_code is target and event == "call":
            sent.append(1)
            if len(sent) == 40:
                signal.raise_signal(signal.SIGINT)
        return None

    network = cart(spring=Spring)
    solver = Transient(network)
    sys.settrace(call)
    try:
        with pytest.raises(KeyboardInterrupt):
            solver.solve(dt=0.01, t_final=1.5, history="tracked", verbose=False)
    finally:
        sys.settrace(None)
    # The code stopped at the next call back: the interrupt was not left waiting for the stretch to end.
    assert 40 <= len(sent) <= 42
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    # The network is at a point the solver gave it, and the solve can be taken up again.
    _, rest = solve(network, solver=solver, t_final=1.0)
    assert rest["time"][-1] == pytest.approx(1.0)
    whole = solve(cart(spring=Spring), t_final=1.0)[1]
    assert rest["x"][-1] == pytest.approx(whole["x"][-1], rel=1e-9)


class Shown(Spring):
    """Shows the step size it reads among what it saves."""

    @property
    def export_attributes(self):
        return {"force": self.force, "seen_dt": float(self.dt)}


@pytest.mark.parametrize("opaque", [True, False])
def test_rows_that_end_with_a_consistency_solve_show_no_step_size(opaque):
    def rows(network):
        result = Transient(network).solve(dt=0.01, t_final=0.5, history="full", verbose=False, accuracy=1e-5)
        return result["components"]["Spring"]["seen_dt"]["values"]

    found = rows(cart(opaque=opaque, spring=Shown))
    before = lane.ENABLED, runtime.COMPILED
    lane.ENABLED = runtime.COMPILED = False
    try:
        reference = rows(cart(opaque=opaque, spring=Shown))
    finally:
        lane.ENABLED, runtime.COMPILED = before
    found, reference = np.asarray(found, dtype=float), np.asarray(reference, dtype=float)
    assert found.shape == reference.shape and len(found) > 20
    # No step size at the points that were made consistent, which with ``accuracy`` are all of them.
    assert np.array_equal(found, reference) and not reference[1:].any()


class Graded(Component):
    gain = 1.0


class Racked:
    gain = 1.0


class Rating(Spring):
    """Leaves a gain on a class, 1 on the right and 2 on the left."""

    how = "subclass"

    def evaluate_states(self):
        random.random()
        x, v = self.x.value, self.v.value
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * v * abs(v)
        gain = 1.0 if x > 0.0 else 2.0
        if self.how == "object":
            Racked.gain = gain
        else:
            Graded.gain = gain


class Inheriting(Graded):
    """Compiled: reads the class's gain through what inherits it."""

    how = "subclass"
    rack = None

    def __init__(self, name, network, force, reading=None):
        self.setup()

    def evaluate_states(self):
        if self.how == "subclass":
            gain = Inheriting.gain
        elif self.how == "type":
            gain = type(self).gain
        elif self.how == "self":
            gain = self.gain
        else:
            gain = self.rack.gain
        self.reading.value = gain * self.force.value


def inheriting(how):
    Graded.gain = Racked.gain = 1.0
    network = cart(spring=Rating)
    part = spring_of(network)
    reader = Inheriting("Reading", network, force=part.force)
    part.how = reader.how = how
    reader.rack = Racked()
    network.track("reading", reader.reading)
    return network


@pytest.mark.parametrize("route", ["loop", "general"])
@pytest.mark.parametrize("how", ["subclass", "type", "self", "object"])
def test_a_number_of_a_class_read_through_what_inherits_it_stays_the_class_s(how, route):
    def doubled(tracks):
        return int(np.sum(np.abs(tracks["reading"] - 2.0 * tracks["force"]) < 1e-9 * (1.0 + np.abs(tracks["force"]))))

    network = inheriting(how)
    tracks = solve(network)[1] if route == "loop" else general(network)
    reader = next(c for c in network.component_list if c.name == "Reading")
    # Nothing was left on the class that inherits it, or on the object, to hide the class's number.
    assert "gain" not in vars(Inheriting) and "gain" not in vars(reader) and "gain" not in vars(reader.rack)
    reference = in_python(inheriting(how))
    assert 20 < doubled(reference) < len(reference["x"]) - 20
    assert doubled(tracks) == doubled(reference)
    assert close(tracks, reference, 1e-6)


# ---------------------------------------------------------------------------
# What the step loop takes a component in Python for: a function of numbers
# ---------------------------------------------------------------------------


def strong_law(x):
    return 1.5 * x


def weak_law(x):
    return x


class Lawful(Spring):
    """Keeps which law to use as a function, once the cart has been on the left."""

    def evaluate_states(self):
        random.random()
        x, v = self.x.value, self.v.value
        if x < 0.0:
            self.law = strong_law
        law = getattr(self, "law", weak_law)
        self.force.value = self.push.value - self.stiffness.value * law(x) - self.damping.value * v * abs(v)


def test_a_function_that_a_component_in_python_keeps_is_not_lost():
    solver, tracks = solve(cart(spring=Lawful, event=True))
    assert close(tracks, in_python(cart(spring=Lawful, event=True)), 1e-7)
    # Nothing carries a function from one call on the buffers to the next: the loop says so.
    assert "gives itself a function" in code(solver).unwatched


class Journal(Spring):
    """Writes each new time down once, and notes it in a number the first trace does not show."""

    def evaluate_states(self):
        random.random()
        now = self.network.time.value
        if now > getattr(self, "last", 0.0):
            self.last = now
            self.__dict__.setdefault("times", []).append(now)
        x, v = self.x.value, self.v.value
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * v * abs(v)


def test_a_call_that_goes_beyond_its_trace_leaves_nothing_behind_in_a_list():
    network = cart(spring=Journal)
    solver, tracks = solve(network)
    part = next(component for component in network.component_list if component.name == "Spring")
    reference = cart(spring=Journal)
    assert close(tracks, in_python(reference), 1e-7)
    other = next(component for component in reference.component_list if component.name == "Spring")
    # Each time once, as in Python: the first call on the buffers wrote one down and was not kept.
    assert part.times == other.times and len(part.times) == len(set(part.times))


class Latch:
    def __init__(self):
        self.tripped = False


WIDE = {}


class Tripwire(Spring):
    """Trips a latch on an object that belongs to the meter, and reaches it through the module."""

    def evaluate_states(self):
        random.random()
        x, v = self.x.value, self.v.value
        latch = WIDE["meter"].latch
        if x < -0.0501:
            latch.tripped = True
        self.force.value = (self.push.value + (3.0 if latch.tripped else 0.0) - self.stiffness.value * x
                            - self.damping.value * v * abs(v))


def tripwire():
    network = cart(spring=Tripwire, event=True)
    meter = next(component for component in network.component_list if component.name == "Meter")
    meter.latch = Latch()
    WIDE["meter"] = meter
    return network


def test_what_a_component_in_python_changes_on_another_ones_object_is_put_back_with_a_step():
    solver, tracks = solve(tripwire())
    # The latch trips in a step that is not kept. The solver's own steps put it back: so does the loop.
    assert close(tracks, in_python(tripwire()), 1e-7)
    assert "changes, from one call to the next" in code(solver).unwatched


class Rack:
    def __init__(self):
        self.law = weak_law


def double_law(x):
    return 2.0 * x


class Chooser(Spring):
    """Gives the shelf another law for the steps in which the cart is near the middle."""

    def evaluate_states(self):
        random.random()
        x, v = self.x.value, self.v.value
        self.shelf.law = double_law if abs(x) < 0.012 else weak_law
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * v * abs(v)


class Applied(Component):
    """Compiled: reads the law to use from the shelf."""

    def __init__(self, name, network, force, reading=None):
        self.setup()

    def evaluate_states(self):
        self.reading.value = self.shelf.law(self.force.value)


def choosing():
    shelf = Rack()
    network = cart(spring=Chooser, event=True)
    part = next(component for component in network.component_list if component.name == "Spring")
    reader = Applied("Applied", network, force=part.force)
    # The one object, held by both as it is.
    part.shelf = reader.shelf = shelf
    network.track("reading", reader.reading)
    return network


def test_a_function_swapped_for_two_steps_is_seen():
    solver, tracks = solve(choosing())
    reference = in_python(choosing())
    doubled = np.abs(reference["reading"] - 2.0 * reference["force"]) < 1e-9 * (1.0 + np.abs(reference["force"]))
    # The law is the other one for a few rows at each passage, and back before a stretch of steps ends.
    assert 0 < int(np.sum(doubled)) < 12
    assert close(tracks, reference, 1e-6)


class Speedometer(Component):
    """Compiled: leaves the speed in a plain attribute."""

    def __init__(self, name, network, v):
        self.speed = 0.0
        self.setup()

    def evaluate_states(self):
        self.speed = abs(self.v.value)


class Peeking(Spring):
    """Reads the gauge's speed through the dictionary of its attributes, which nothing follows."""

    def __init__(self, name, network, x, v, push, stiffness, damping, force=None, gauge=None):
        self.setup()

    def evaluate_states(self):
        random.random()
        x, v = self.x.value, self.v.value
        speed = vars(self.gauge)["speed"]
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * v * speed


def peeking(event):
    network = Network("Cart")
    x, v, push = State(0.3), State(0.0), State(0.0)
    if event:
        Sequence("Push", network, target=push, inputs=[x, push], event=True, function=pushed)
    else:
        Sequence("Push", network, target=push, times=[0.0, 0.4, 0.9], values=[0.0, 5.0, -2.0])
    gauge = Speedometer("Speedometer", network, v=v)
    part = Peeking("Spring", network, x=x, v=v, push=push, stiffness=State(40.0), damping=State(0.8), gauge=gauge)
    Cart("Cart", network, x=x, v=v, force=part.force, mass=State(2.0))
    for name, value in (("x", x), ("v", v), ("force", part.force)):
        network.track(name, value)
    return network


@pytest.mark.parametrize("event", [False, True])
def test_a_number_read_past_what_is_followed_is_the_one_of_the_step(event):
    solver, tracks = solve(peeking(event))
    assert code(solver).python_steps and loop(solver) is not None and code(solver).unwatched is None
    assert close(tracks, in_python(peeking(event)), 1e-7)


class Stepwise(Spring):
    """A filter moved on once for each new time, its level given to a State in that branch only."""

    def __init__(self, name, network, x, v, push, stiffness, damping, force=None, level=None, old=False):
        self.setup()
        self.last = 0.0
        self.kept = 0.3
        self.seen = 0.3

    def evaluate_states(self):
        random.random()
        now = self.network.time.value
        if now > self.last:
            # Moved on with the x of the last call at the time before, which is a solved one.
            self.last = now
            self.kept = 0.9 * self.kept + 0.1 * self.seen
            self.level.value = self.kept
        x, v = self.x.value, self.v.value
        self.seen = x
        before = self.x.previous if self.old.value and now > 0.0 else 0.0
        self.force.value = self.push.value - self.stiffness.value * x - self.damping.value * v * abs(v) + 0.0 * before


def stepwise(old):
    level = State(0.3)
    network = cart(spring=Stepwise, level=level, old=old)
    network.track("level", level)
    return network


@pytest.mark.parametrize("old", [False, True])
def test_a_state_given_once_for_each_new_time_holds_what_it_was_given(old):
    # With ``old`` the component also reads what a State held a step ago: the loop leaves the
    # model to the solver's own steps, which begin a step again where the order of the
    # components changed under it, from what the components held when it began.
    solver, tracks = solve(stepwise(old))
    reference = in_python(stepwise(old))
    assert float(np.max(np.abs(reference["level"] - 0.3))) > 1e-3
    assert close(tracks, reference, 1e-7)
    assert close(general(stepwise(old)), reference, 1e-7)


def test_accuracy_leaves_a_state_as_the_component_in_python_gave_it():
    solver, tracks = solve(stepwise(False), t_final=0.3, accuracy=1e-6)
    reference = in_python(stepwise(False), t_final=0.3, accuracy=1e-6)
    # Not the levels of one, two and three substeps combined into one that no call gave.
    assert float(np.max(np.abs(tracks["level"][2:] - reference["level"][2:]))) <= 1e-9


class Keeping(Spring):
    """Only holds the solver, as to ask it for its statistics when the run is over."""


def test_a_component_that_holds_the_solver_stays_in_the_step_loop():
    network = cart(spring=Keeping, event=True)
    part = next(component for component in network.component_list if component.name == "Spring")
    solver = Transient(network)
    part.solver = solver
    solver, tracks = solve(network, solver=solver)
    assert loop(solver) is not None and code(solver).unwatched is None
    assert close(tracks, in_python(cart(spring=Keeping, event=True)), 1e-7)


class Listed(Spring):
    """Trips a latch that lies in a list that a State holds."""

    def __init__(self, name, network, x, v, push, stiffness, damping, force=None, memo=None):
        self.setup()

    def evaluate_states(self):
        random.random()
        x, v = self.x.value, self.v.value
        latch = self.memo.value[0]
        if x < -0.0501:
            latch.tripped = True
        self.force.value = (self.push.value + (3.0 if latch.tripped else 0.0) - self.stiffness.value * x
                            - self.damping.value * v * abs(v))


def listed():
    network = cart(spring=Listed, event=True)
    part = next(component for component in network.component_list if component.name == "Spring")
    part.memo.value = [Latch()]
    return network


def test_an_object_in_a_list_that_a_state_holds_is_put_back_with_a_step():
    solver, tracks = solve(listed())
    # The copy of the list holds a copy of the object, as the solver's own copy of a State does.
    assert close(tracks, in_python(listed()), 1e-7)
    assert "changes, from one call to the next" in code(solver).unwatched
