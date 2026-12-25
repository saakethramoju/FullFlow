"""Steady solves: Python evaluates the rows until compiled code pays, and both give the same numbers."""

import copy
import math

import numpy as np
import pytest

from fullflow import Balance, Component, Network, State, SteadyState
from fullflow.Engine import runtime, steady


class Orifices(Component):
    """Three orifices in a row; the two pressures between them make the flows equal."""

    def __init__(self, name, network, inlet, outlet, first, second, areas, bore, loss,
                 flows=None, area=None, head=None):
        self.setup()

    def evaluate_states(self):
        if not self.area.is_assigned:
            # Bound at the first evaluation, and again after each restore to a point before it.
            self.area <<= math.pi / 4.0 * self.bore ** 2
        pressures = (self.inlet.value, self.first.value, self.second.value, self.outlet.value)
        scale = self.area.value
        flows = []
        for index in range(3):
            drop = pressures[index] - pressures[index + 1]
            flows.append(scale * self.areas.value[index] * math.copysign(math.sqrt(abs(drop) + 1e-12), drop))
        self.flows.value = np.array(flows)
        self.head.value = float(np.interp(flows[0], self.loss.value[0], self.loss.value[1]))

    @property
    def balances(self):
        flows = self.flows.value
        return [(self.first, flows[0] - flows[1]), (self.second, flows[1] - flows[2])]


def orifices():
    network = Network("Orifices")
    parts = dict(
        inlet=State(9.0e5), outlet=State(1.0e5), first=State(6.0e5), second=State(3.0e5),
        areas=State(np.array([1.0, 0.6, 0.8])), bore=State(0.02),
        loss=State(np.array([[0.0, 0.1, 0.5, 2.0], [0.0, 3.0, 20.0, 90.0]])),
    )
    Orifices("Orifices", network, **parts)
    # A Balance of the user's on top of the component's own: the outlet pressure gives a wanted head.
    target = State(12.0)
    component = network.component_list[0]
    Balance("Head", network, variable=parts["outlet"], function=(component.head - target) / 10.0)
    return network, parts, component


def solve(network, compiled=True):
    """Solve; the values that came out."""
    before = runtime.COMPILED
    runtime.COMPILED = compiled
    try:
        SteadyState(network).solve(verbose=False)
    finally:
        runtime.COMPILED = before
    component = network.component_list[0]
    return np.concatenate([[component.first.value, component.second.value, component.outlet.value,
                            component.head.value, component.area.value], component.flows.value])


def same(found, expected):
    """Compiled code and Python give the same solution, to rounding.

    On some processors the two agree to the last bit. Where NumPy or the C
    library round a product and a sum in one step, they differ in the last digits.
    """
    found, expected = np.asarray(found, dtype=float), np.asarray(expected, dtype=float)
    scale = np.maximum(np.abs(expected), 1e-300)
    worst = float(np.max(np.abs(found - expected) / scale))
    assert worst <= 1e-12, f"compiled and Python solutions differ by {worst:.3e} of a value"
    return True


@pytest.fixture
def early(monkeypatch):
    """Make compiled rows at a network's second solve, as a long study would somewhere on its way."""
    pytest.importorskip("llvmlite")
    monkeypatch.setattr(steady, "_BUILD_SECONDS", 1e-9)
    monkeypatch.setattr(steady, "_BUILD_SECONDS_AN_ITEM", 0.0)
    # Solves of so small a model take about as long either way: keep the compiled rows.
    monkeypatch.setattr(steady, "_FASTER", math.inf)


def test_a_first_solve_compiles_nothing(early):
    network, _, _ = orifices()
    solve(network)
    rows = steady.rows_for(network)
    assert rows.compiled is None and rows.choice is None
    assert rows.python_seconds > 0.0


def test_compiled_rows_give_the_numbers_python_gives(early):
    network, parts, _ = orifices()
    start = network.snapshot()
    expected = solve(network, compiled=False)
    for _ in range(4):
        network.restore(start)
        found = solve(network)
        assert same(found, expected)
    rows = steady.rows_for(network)
    assert rows.compiled is not None and rows.choice is True
    # The formula bound again after each restore did not ask for new code.
    assert rows.rebuilds == 0
    assert not rows.compiled.python_steps


def test_a_steady_study_takes_up_its_faster_code(early, monkeypatch):
    from fullflow.Engine.compiler import background, program

    network, parts, _ = orifices()
    start = network.snapshot()
    expected = solve(network, compiled=False)
    found = []
    for _ in range(3):
        network.restore(start)
        found.append(solve(network))
    rows = steady.rows_for(network)
    assert rows.compiled is not None and rows.compiled.quick
    # As if the rows had lost their thorough build's time: it is asked for where the next solve starts.
    monkeypatch.setattr(program.Function, "cost", lambda self: 0.0)
    for _ in range(3):
        network.restore(start)
        found.append(solve(network))
        assert background.wait()
    assert rows.compiled.plain.library.thorough
    assert all(np.array_equal(found[0], other) for other in found[1:])
    assert same(found[0], expected)


def test_changed_inputs_are_solved_with_the_code_at_hand(early):
    network, parts, _ = orifices()
    start = network.snapshot()
    solve(network)
    solve(network)
    rows = steady.rows_for(network)
    code = rows.compiled
    assert code is not None
    for inlet, bore in ((8.0e5, 0.021), (1.2e6, 0.018), (7.5e5, 0.025)):
        network.restore(start)
        parts["inlet"].value = inlet
        parts["bore"].value = bore
        found = solve(network)
        network.restore(start)
        parts["inlet"].value = inlet
        parts["bore"].value = bore
        expected = solve(network, compiled=False)
        assert same(found, expected)
    assert rows.compiled is code and rows.rebuilds == 0


def test_a_table_changed_in_place_is_the_table_that_is_solved_with(early):
    network, parts, _ = orifices()
    start = network.snapshot()
    solve(network)
    solve(network)
    assert steady.rows_for(network).compiled is not None
    network.restore(start)
    parts["loss"].value[1, 2] = 35.0
    parts["areas"].value[1] = 0.9
    found = solve(network)
    network.restore(start)
    parts["loss"].value[1, 2] = 35.0
    parts["areas"].value[1] = 0.9
    expected = solve(network, compiled=False)
    assert same(found, expected)
    # And it is not the answer of the tables as they were.
    network.restore(start)
    parts["loss"].value[1, 2] = 20.0
    parts["areas"].value[1] = 0.6
    assert not np.array_equal(solve(network, compiled=False), expected)


class Relief(Component):
    """Two restrictions in a row with a relief path between them that opens for good above a limit."""

    def __init__(self, name, network, inlet, outlet, middle, k1, k2, limit, flow=None, out=None, relief=None):
        self.open = 0.0
        self.setup()

    def evaluate_states(self):
        d1 = self.inlet.value - self.middle.value
        d2 = self.middle.value - self.outlet.value
        self.flow.value = self.k1.value * math.copysign(math.sqrt(abs(d1) + 1e-30), d1)
        self.out.value = self.k2.value * math.copysign(math.sqrt(abs(d2) + 1e-30), d2)
        if self.middle.value > self.limit.value:
            self.open = 1.0
        self.relief.value = self.open * 1.0e-4 * math.sqrt(max(self.middle.value, 0.0))

    @property
    def balances(self):
        return [(self.middle, self.flow.value - self.out.value - self.relief.value)]


def test_the_check_of_new_rows_leaves_what_the_components_keep(early):
    """Python is asked for its rows a little way off the solution: a latch that the solution does not reach stays shut."""
    network = Network("Relief")
    inlet = State(8.0e5)
    pipe = Relief("Pipe", network, inlet=inlet, outlet=State(1.0e5), middle=State(2.0e5), k1=1.0e-3, k2=2.0e-3,
                  limit=State(2.6e5))
    solver = SteadyState(network)
    for value in (8.0e5, 8.2e5, 8.4e5, 8.99e5, 8.99e5, 8.99e5):
        inlet.value = value
        solver.solve(verbose=False)
        # (k1^2 inlet + k2^2 outlet) / (k1^2 + k2^2) with the relief path shut.
        assert float(pipe.middle.value) == pytest.approx(0.2 * value + 8.0e4, rel=1e-6)
        assert pipe.open == 0.0
    rows = steady.rows_for(network)
    assert rows.compiled is not None and rows.choice is True


class Restricted(Component):
    """Flow through two restrictions in a row; the pressure between them makes the flows equal."""

    def __init__(self, name, network, inlet, outlet, middle, k1, k2, flow=None, out=None):
        self.calls = 0
        self.peak = 0.0
        self.setup()

    def evaluate_states(self):
        self.calls += 1
        d1 = self.inlet.value - self.middle.value
        d2 = self.middle.value - self.outlet.value
        self.flow.value = self.k1.value * math.copysign(math.sqrt(abs(d1) + 1e-30), d1)
        self.out.value = self.k2.value * math.copysign(math.sqrt(abs(d2) + 1e-30), d2)
        self.peak = max(self.peak, self.middle.value)

    @property
    def balances(self):
        return [(self.middle, self.flow.value - self.out.value)]


def test_a_sweep_of_a_component_that_counts_its_evaluations_is_solved(early):
    """Such a component reads what it wrote at its evaluation before: the note of the model's order is kept
    for a steady network as for a transient one."""
    network = Network("Sweep")
    inlet = State(8.0e5)
    pipe = Restricted("Pipe", network, inlet=inlet, outlet=State(1.0e5), middle=State(2.0e5), k1=1.0e-3, k2=2.0e-3)
    solver = SteadyState(network)
    for value in np.linspace(8.0e5, 9.0e5, 6):
        inlet.value = float(value)
        solver.solve(verbose=False)
        assert float(pipe.middle.value) == pytest.approx(0.2 * value + 8.0e4, rel=1e-6)
    assert pipe.calls > 0 and pipe.peak >= float(pipe.middle.value)


def test_another_balance_is_another_model(early):
    network, parts, component = orifices()
    start = network.snapshot()
    solve(network)
    solve(network)
    rows = steady.rows_for(network)
    assert rows.compiled is not None
    # One more unknown and one more equation: the inlet pressure gives a wanted first pressure.
    wanted = State(5.0e5)
    Balance("First", network, variable=parts["inlet"], function=(parts["first"] - wanted) / 1.0e5)
    start = network.snapshot()
    found = solve(network)
    network.restore(start)
    expected = solve(network, compiled=False)
    assert same(found, expected)
    assert abs(parts["first"].value - 5.0e5) < 1e-3


class Root(Component):
    """A square root that stops with an error below zero, as a property package does."""

    def __init__(self, name, network, x, target, y=None):
        self.setup()

    def evaluate_states(self):
        x = self.x.value
        if x < 0.0:
            raise ValueError("no root below zero")
        self.y.value = math.sqrt(x) + 0.1 * x

    @property
    def balances(self):
        return [(self.x, self.y.value - self.target.value)]


def test_a_point_that_stops_with_an_error_is_handled_as_python_handles_it(early):
    def build():
        network = Network("Root")
        x = State(40.0)
        Root("Root", network, x=x, target=State(0.3))
        return network, x

    network, x = build()
    start = network.snapshot()
    SteadyState(network).solve(verbose=False)
    for _ in range(3):
        network.restore(start)
        SteadyState(network).solve(verbose=False)
    found = x.value
    assert steady.rows_for(network).compiled is not None
    network, x = build()
    before = runtime.COMPILED
    runtime.COMPILED = False
    try:
        SteadyState(network).solve(verbose=False)
    finally:
        runtime.COMPILED = before
    assert found == x.value
    assert abs(math.sqrt(found) + 0.1 * found - 0.3) < 1e-9


def test_a_copy_of_a_network_starts_without_code(early):
    network, _, _ = orifices()
    start = network.snapshot()
    solve(network)
    network.restore(start)
    solve(network)
    rows = steady.rows_for(network)
    assert rows.compiled is not None
    # The code holds this network's own objects and cannot be copied; a copy is made without it.
    twin = copy.deepcopy(network)
    assert steady.rows_for(twin) is not rows
    assert steady.rows_for(twin).compiled is None
    assert steady.rows_for(network).compiled is not None


def test_rows_that_are_no_faster_compiled_stay_in_python(early, monkeypatch):
    monkeypatch.setattr(steady, "_FASTER", 0.0)
    network, _, _ = orifices()
    start = network.snapshot()
    expected = solve(network, compiled=False)
    for _ in range(3):
        network.restore(start)
        assert np.array_equal(solve(network), expected)
    rows = steady.rows_for(network)
    assert rows.choice is False and rows.compiled is None
    assert "against" in rows.notes()[0][1]


def test_the_summary_names_what_python_evaluates(early, capsys):
    network, _, _ = orifices()
    start = network.snapshot()
    solve(network)
    rows = steady.rows_for(network)
    # Nothing was tried in a first solve, and nothing is said.
    assert rows.notes() == [] or rows.compiled is not None
    network.restore(start)
    solve(network)
    assert rows.compiled is not None and rows.notes() == []


def test_rows_that_python_does_not_accept_are_not_trusted(early, monkeypatch):
    """A solve never ends at a point that only the compiled rows call a solution."""
    from fullflow.Engine.compiler.program import CompiledTransient

    network, parts, _ = orifices()
    start = network.snapshot()
    expected = solve(network, compiled=False)
    residual = CompiledTransient.residual

    def other_rows(self, x):
        rows = residual(self, x)
        # Rows of another model: their solution is not this one's.
        return None if rows is None else rows + 0.25

    monkeypatch.setattr(CompiledTransient, "residual", other_rows)
    for _ in range(4):
        network.restore(start)
        assert same(solve(network), expected)
    rows = steady.rows_for(network)
    assert rows.choice is False and rows.compiled is None
    assert "not the rows Python gives" in rows.reason


def test_rows_that_are_wrong_and_steep_are_not_trusted_either(early, monkeypatch):
    """Rows that are wrong by a large factor are steep. Their own slope must not be the measure of what counts as zero."""
    from fullflow.Engine.compiler.program import CompiledTransient

    network, parts, _ = orifices()
    start = network.snapshot()
    expected = solve(network, compiled=False)
    residual = CompiledTransient.residual

    def steep_rows(self, x):
        # The rows of the model a thousandth away, a million times as large: zero at another point.
        rows = residual(self, np.asarray(x, dtype=float) / 1.001)
        return None if rows is None else 1.0e6 * rows

    monkeypatch.setattr(CompiledTransient, "residual", steep_rows)
    for _ in range(4):
        network.restore(start)
        assert same(solve(network), expected)
    rows = steady.rows_for(network)
    assert rows.choice is False and "not the rows Python gives" in rows.reason


class Pipe(Component):
    """A pipe whose loss coefficients are kept as 32-bit floats."""

    def __init__(self, name, network, upstream, downstream, flow):
        self.error = 0.0
        self.ks = None
        self.setup()

    def evaluate_states(self):
        k = self.ks[1] * (1.0 + self.ks[0] * self.flow.value)
        self.error = (self.upstream.value - self.downstream.value) - k * self.flow.value * abs(self.flow.value)

    @property
    def balances(self):
        return [(self.flow, self.error)]


@pytest.mark.parametrize("size", [1.0, 1.0e9])
def test_numbers_kept_as_32_bit_floats_keep_their_code_in_any_units(early, size):
    """Compiled code works them out in double precision: the seventh digit of every term, whatever its size."""
    def run(compiled):
        before = runtime.COMPILED
        runtime.COMPILED = compiled
        try:
            network = Network("Pipe")
            flow, upstream = State(0.3), State(1.5e5 * size)
            pipe = Pipe("Pipe", network, upstream=upstream, downstream=1.0e5 * size, flow=flow)
            pipe.ks = np.array([0.37, 1.3e5 * size]).astype(np.float32)
            solver = SteadyState(network)
            start = network.snapshot()
            flows = []
            for k in range(6):
                network.restore(start)
                upstream.value = (1.5e5 + 1e3 * k) * size
                solver.solve(verbose=False)
                flows.append(float(flow.value))
        finally:
            runtime.COMPILED = before
        return flows, network

    python, _ = run(False)
    compiled, network = run(True)
    assert compiled == pytest.approx(python, rel=1e-6)
    rows = steady.rows_for(network)
    assert rows.compiled is not None and rows.choice is not False


class Split(Component):
    """Flows through two openings from one pressure, which settles where they add up to the supply."""

    def __init__(self, name, network, supply, pressure, openings, flows=None):
        self.setup()

    def evaluate_states(self):
        pressure = self.pressure.value
        self.flows.value = np.array([opening * math.sqrt(max(pressure, 0.0)) for opening in self.openings.value])

    @property
    def balances(self):
        return [(self.pressure, float(np.sum(self.flows.value)) - self.supply.value)]


def split():
    network = Network("Split")
    part = Split("Split", network, supply=State(3.0), pressure=State(1.0), openings=State(np.array([0.5, 1.0])))
    return network, part


@pytest.fixture
def looks(monkeypatch):
    """One entry for each time a network is looked through anew for a steady solve."""
    from fullflow.Solvers.steady_state import runtime as views

    made = []
    real = views.RuntimeCache.refresh

    def counting(self, *arguments):
        made.append(1)
        real(self, *arguments)

    monkeypatch.setattr(views.RuntimeCache, "refresh", counting)
    return made


def study(network, part, supplies, start):
    found = []
    for supply in supplies:
        network.restore(start)
        part.supply.value = supply
        SteadyState(network).solve(verbose=False)
        found.append((float(part.pressure.value), part.flows.value.copy()))
    return found


def test_a_study_takes_over_what_the_last_solve_found_of_its_network(looks, monkeypatch):
    supplies = [3.0, 4.5, 6.0, 1.5, 2.25, 9.0]
    network, part = split()
    start = network.snapshot()
    found = study(network, part, supplies, start)
    for supply, (pressure, flows) in zip(supplies, found):
        assert pressure == pytest.approx((supply / 1.5) ** 2, rel=1e-6)
        assert float(np.sum(flows)) == pytest.approx(supply, rel=1e-6)
    # The network was looked through at the first solve; the later ones took over what was found.
    assert 1 <= len(looks) <= 2
    # And the numbers are the ones of a study that looks through its network at every solve, twice.
    from fullflow.Solvers.steady_state import runtime as views

    del looks[:]
    monkeypatch.setattr(views.RuntimeCache, "again", lambda self: None)
    network, part = split()
    plain = study(network, part, supplies, network.snapshot())
    assert len(looks) == 2 * len(supplies)
    assert all(a[0] == b[0] and np.array_equal(a[1], b[1]) for a, b in zip(found, plain))


def test_a_state_in_the_place_of_another_has_the_network_looked_through(looks):
    network, part = split()
    start = network.snapshot()
    study(network, part, [3.0, 4.5, 6.0], start)
    seen = len(looks)
    # The component is given another State to read its supply from.
    network.restore(start)
    part.supply = State(12.0)
    SteadyState(network).solve(verbose=False)
    assert len(looks) > seen
    assert float(part.pressure.value) == pytest.approx((12.0 / 1.5) ** 2, rel=1e-6)


def test_a_component_under_another_name_is_labeled_by_it(looks):
    network, part = split()
    start = network.snapshot()
    study(network, part, [3.0, 4.5, 6.0], start)
    seen = len(looks)
    network.restore(start)
    part.name = "Divider"
    solver = SteadyState(network)
    solver.solve(verbose=False)
    assert len(looks) > seen
    assert any("Divider" in label for label in solver._cache().iteration_labels)


def test_a_network_whose_formulas_are_bound_anew_is_solved_as_before(looks):
    """It holds other objects after every restore: it is looked through at each solve, and gives the same numbers."""
    network, parts, component = orifices()
    start = network.snapshot()
    first = solve(network)
    for _ in range(8):
        network.restore(start)
        assert np.array_equal(solve(network), first)
    assert len(looks) >= 9


def test_a_network_that_always_holds_other_objects_is_asked_only_now_and_then(monkeypatch):
    from fullflow.Solvers.steady_state import runtime as views

    asked, count = [], [0]
    real = views.RuntimeCache.again

    def asking(self):
        asked.append(1)
        return real(self)

    def other_links(self):
        # As if something were given another object to hold at every look.
        count[0] += 1
        return (count[0],)

    monkeypatch.setattr(views.RuntimeCache, "again", asking)
    monkeypatch.setattr(views.RuntimeCache, "_links", other_links)
    network, part = split()
    start = network.snapshot()
    found = study(network, part, [3.0] * 40, start)
    assert all(pressure == pytest.approx(4.0, rel=1e-6) for pressure, _ in found)
    # Eighty caches were made; the question was put to the first few and to every sixteenth after.
    assert len(asked) <= 6 + 80 // 16 + 1


def test_a_state_in_the_place_of_another_inside_a_kind_of_dictionary_has_the_network_looked_through(looks):
    import collections

    network, part = split()
    part.extras = collections.OrderedDict(spare=State(1.0))
    start = network.snapshot()
    study(network, part, [3.0, 4.5, 6.0], start)
    seen = len(looks)
    network.restore(start)
    part.extras["spare"] = State(2.0)
    solver = SteadyState(network)
    solver.solve(verbose=False)
    assert len(looks) > seen
    assert any(state is part.extras["spare"] for state in solver._cache().state_refs)


@pytest.mark.parametrize("holder", ["an ordered dictionary", "a dictionary that makes its items", "a list of its own class",
                                    "a list ten deep"])
def test_a_component_of_another_network_is_refused_wherever_it_is_put(holder):
    """Put where it lies into something the component held all along, after solves that took over what was found."""
    import collections

    class Row(list):
        pass

    network, part = split()
    if holder == "an ordered dictionary":
        part.extras = collections.OrderedDict()
        place = lambda guest: part.extras.__setitem__("guest", guest)
    elif holder == "a dictionary that makes its items":
        part.extras = collections.defaultdict(list)
        place = lambda guest: part.extras["guest"].append(guest)
    elif holder == "a list of its own class":
        part.extras = Row()
        place = part.extras.append
    else:
        innermost = []
        nested = innermost
        for _ in range(10):
            nested = [nested]
        part.extras = nested
        place = innermost.append
    start = network.snapshot()
    study(network, part, [3.0, 4.5, 6.0], start)
    other, foreign = split()
    place(foreign)
    with pytest.raises(ValueError, match="another Network"):
        SteadyState(network).solve(verbose=False)


class Recounted(Component):
    """Counts its evaluations; has one equation, or two when ``two`` is set."""

    def __init__(self, name, network, x, y, target, error=None, other=None):
        self.setup()
        self.calls = 0
        self.two = False

    def evaluate_states(self):
        self.calls += 1
        self.error.value = self.x.value - self.target.value
        self.other.value = self.y.value - 2.0 * self.target.value

    @property
    def balances(self):
        found = [(self.x, self.error)]
        if self.two:
            found.append((self.y, self.other))
        return found


def test_a_network_whose_equations_changed_is_evaluated_as_often_as_one_that_is_looked_through(monkeypatch):
    """A component that counts, relaxes or draws at each evaluation gets the answer it got."""
    from fullflow.Solvers.steady_state import runtime as views

    def counts():
        network = Network("Recounted")
        part = Recounted("Part", network, x=State(0.0), y=State(0.0), target=State(1.5))
        found = []
        for two in (False, False, True, True, False, False):
            part.two = two
            before = part.calls
            SteadyState(network).solve(verbose=False)
            found.append(part.calls - before)
        return found

    taken_over = counts()
    monkeypatch.setattr(views.RuntimeCache, "again", lambda self: None)
    assert taken_over == counts()


class Offset(Component):
    """x settles at the target; y is free unless a Balance of the user's solves it."""

    def __init__(self, name, network, x, y, target, error=None, x_dot=None):
        self.setup()
        self.transient = False

    def evaluate_states(self):
        self.error.value = self.x.value - self.target.value
        self.x_dot.value = self.target.value - self.x.value

    @property
    def balances(self):
        return [] if self.transient else [(self.x, self.error)]

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)] if self.transient else []


@pytest.mark.parametrize("transient", [False, True], ids=["steady", "transient"])
def test_balances_named_by_something_that_is_gone_through_once_are_ignored_all_the_same(transient):
    """``ignore_balances`` may be given as a generator: it is read once, where the solve begins."""
    from fullflow import Balance, Transient

    def solved(ignore):
        network = Network("Ignored")
        part = Offset("Part", network, x=State(0.0), y=State(0.0), target=State(1.5))
        part.transient = transient
        Balance("Extra", network, variable=part.y, function=part.y - 4.0)
        if transient:
            Transient(network).solve(dt=0.1, t_final=0.5, verbose=False, ignore_balances=ignore)
        else:
            SteadyState(network).solve(verbose=False, ignore_balances=ignore)
        return float(part.y.value)

    assert solved(None) == pytest.approx(4.0)
    assert solved(["Extra"]) == pytest.approx(0.0)
    assert solved(name for name in ["Extra"]) == pytest.approx(0.0)
    assert solved(iter(("Extra",))) == pytest.approx(0.0)
