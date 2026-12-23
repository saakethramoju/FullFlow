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


def cart(opaque=True, event=False, spring=Spring, **more):
    network = Network("Cart")
    x, v, push = State(0.3), State(0.0), State(0.0)
    stiffness, damping, mass = State(40.0), State(0.8), State(2.0)
    if event:
        Sequence("Push", network, target=push, inputs=[x, push], event=True, function=pushed)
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
    # The loop found the list changed when its first steps ended, did not keep them, and is not asked again.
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
