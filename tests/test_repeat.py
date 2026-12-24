"""A solve repeated from a restored snapshot gives exactly the first answer."""

import numpy as np

from fullflow import Transient

import models


def flatten(value, name="", out=None):
    out = {} if out is None else out
    if isinstance(value, dict):
        for key, item in value.items():
            if key not in {"solver", "metadata", "events"}:
                flatten(item, f"{name}/{key}", out)
        return out
    try:
        out[name] = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        pass
    return out


def assert_same(first, second):
    a, b = flatten(first), flatten(second)
    assert a.keys() == b.keys()
    for key in a:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)


def test_repeat_after_restore():
    network, h1, h2 = models.coupled_tanks()
    solver = Transient(network)
    start = network.snapshot()
    first = solver.solve(dt=0.1, t_final=2.0)
    network.restore(start)
    second = solver.solve(dt=0.1, t_final=2.0)
    assert_same(first, second)


def test_two_solvers_on_one_network():
    network, x = models.decay()
    start = network.snapshot()
    first = Transient(network).solve(dt=0.1, t_final=1.0)
    network.restore(start)
    second = Transient(network).solve(dt=0.1, t_final=1.0)
    assert_same(first, second)


def test_two_networks_in_turn():
    a, xa = models.decay(x0=1.0)
    b, xb = models.decay(x0=5.0)
    ra = Transient(a).solve(dt=0.1, t_final=1.0)
    rb = Transient(b).solve(dt=0.1, t_final=1.0)
    np.testing.assert_allclose(np.asarray(rb["tracked"]["x"]["values"]), 5.0 * np.asarray(ra["tracked"]["x"]["values"]), rtol=1e-9)


def test_continue_a_solve():
    network, x = models.decay(x0=1.0, rate=1.0)
    solver = Transient(network)
    solver.solve(dt=0.1, t_final=0.5)
    solver.solve(dt=0.1, t_final=1.0)
    np.testing.assert_allclose(x.value, 1.0 / 1.1 ** 10, rtol=1e-8)


def test_samples_with_new_inputs_compile_nothing():
    """Restore, set an input, initialize and solve, as a Monte Carlo study does for each sample."""
    pytest = __import__("pytest")
    pytest.importorskip("llvmlite")
    from fullflow.Engine.compiler import program
    from fullflow.Solvers.transient import lane

    network, x = models.decay(x0=2.0, rate=3.0)
    rate = network.component_list[0].rate
    # A derivative that the steps keep a rate for.
    network.track("slope", (2.0 * x).derivative)
    solver = Transient(network)
    solver.initialize()
    start = network.snapshot()
    built = []
    for cls in (program.CompiledTransient, lane.Lane):
        original = cls.__init__

        def counted(self, *args, _original=original, _name=cls.__name__, **kwargs):
            built.append(_name)
            return _original(self, *args, **kwargs)

        cls.__init__ = counted
    try:
        counts = []
        for sample, value in enumerate((3.0, 2.5, 2.0, 3.5, 1.5)):
            before = len(built)
            network.restore(start)
            rate.value = value
            solver.initialize()
            result = solver.solve(dt=0.01, t_final=1.0, history="tracked")
            counts.append(len(built) - before)
            # Backward Euler of x' = -rate x.
            expected = 2.0 / (1.0 + value * 0.01) ** 100
            assert result["tracked"]["x"]["values"][-1] == pytest.approx(expected, rel=1e-9), sample
            assert solver._cache()._plain_steps[1] is not None
    finally:
        program.CompiledTransient.__init__ = program.CompiledTransient.__init__.__kwdefaults__["_original"]
        lane.Lane.__init__ = lane.Lane.__init__.__kwdefaults__["_original"]
    # The number of an input State is read when the code runs: no sample compiles anything.
    assert counts == [0, 0, 0, 0, 0]


def test_statistics_lines_come_from_the_compiled_steps(capsys):
    pytest = __import__("pytest")
    pytest.importorskip("llvmlite")
    from fullflow.Solvers.transient import lane

    results, taken = {}, []
    run = lane.Lane.run

    def counted(self, *args, **kwargs):
        steps = run(self, *args, **kwargs)
        taken.append(steps)
        return steps

    lane.Lane.run = counted
    try:
        for statistics in (False, True):
            network, x = models.decay()
            capsys.readouterr()
            results[statistics] = Transient(network).solve(dt=0.01, t_final=1.0, statistics=statistics)
            lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("t=")]
            assert len(lines) == (100 if statistics else 0)
            if statistics:
                assert lines[-1].startswith("t=1  dt=0.01  error=") and " evals" in lines[-1] or " eval" in lines[-1]
    finally:
        lane.Lane.run = run
    # Both runs took their steps on the compiled code.
    assert len(taken) >= 2 and sum(taken) >= 190
    assert_same(results[False], results[True])


class Dealer(models.Component):
    """A stock that drains with demand, and a price that follows the stock."""

    def __init__(self, name, network, stock, price, demand, stock_dot=None, price_dot=None):
        self.setup()

    def evaluate_states(self):
        self.stock_dot.value = -self.demand.value - 2.0 * self.stock.value
        self.price_dot.value = -0.5 * self.stock.value

    @property
    def dynamics(self):
        return [(self.stock, self.stock_dot), (self.price, self.price_dot)]


def test_repeat_when_a_rate_was_unset_at_the_snapshot():
    """The demand reads the rate of the price, which no evaluation has computed at the snapshot."""
    network = models.Network("Dealer")
    stock, price = models.State(1.0), models.State(10.0)
    Dealer("Dealer", network, stock=stock, price=price, demand=0.3 * price.derivative)
    network.track("price", price)
    solver = Transient(network)
    start = network.snapshot()
    first = solver.solve(dt=0.01, t_final=0.5)
    network.restore(start)
    second = solver.solve(dt=0.01, t_final=0.5)
    assert_same(first, second)


def test_samples_from_a_snapshot_taken_before_any_solve(monkeypatch):
    """A study may keep the network as it was built; each sample then starts with no history."""
    pytest = __import__("pytest")
    pytest.importorskip("llvmlite")
    from fullflow.Solvers.transient import consistency, switching

    network, x = models.decay(x0=2.0, rate=3.0)
    network.track("slope", (2.0 * x).derivative)
    start = network.snapshot()
    solver = Transient(network)
    started, python = [], []
    original = switching.Switching.initialize

    def initialize(self, *args):
        started.append(original(self, *args))
        return started[-1]

    solve = consistency.ConsistencySolver.solve

    def counted(self, *args, **kwargs):
        python.append(1)
        return solve(self, *args, **kwargs)

    monkeypatch.setattr(switching.Switching, "initialize", initialize)
    monkeypatch.setattr(consistency.ConsistencySolver, "solve", counted)
    results = []
    for sample in range(4):
        network.restore(start)
        solver.initialize()
        results.append(solver.solve(dt=0.01, t_final=1.0, history="tracked"))
    # Compiled code starts every solve, also where no previous value exists yet.
    assert started and all(started)
    assert not python
    for again in results[1:]:
        assert_same(results[0], again)
    expected = 2.0 / (1.0 + 3.0 * 0.01) ** 100
    assert results[0]["tracked"]["x"]["values"][-1] == pytest.approx(expected, rel=1e-9)


def test_links_seen_before_and_after_a_solve_are_both_remembered():
    """Restoring before each sample moves between two sets of links; neither is walked again."""
    pytest = __import__("pytest")
    pytest.importorskip("llvmlite")
    network, x = models.decay(x0=2.0, rate=3.0)
    start = network.snapshot()
    solver = Transient(network)
    walks = []
    for sample in range(4):
        network.restore(start)
        solver.initialize()
        solver.solve(dt=0.01, t_final=0.2, history="tracked")
        cache = solver._cache()
        if sample == 1:
            original = type(cache)._collect_all_state_refs

            def counted(self):
                walks.append(1)
                return original(self)

            type(cache)._collect_all_state_refs = counted
    type(cache)._collect_all_state_refs = original
    assert not walks


import pytest  # noqa: E402

from fullflow import Component, Network, State  # noqa: E402


def test_linearizing_between_two_solves_makes_no_code_again(monkeypatch):
    """``linearize`` evaluates with settings of its own, which must not take the place of the solve's schedule."""
    pytest.importorskip("llvmlite")
    from fullflow.Engine.compiler import program as compiler

    class Tank(Component):
        def __init__(self, name, network, level, area, opening, flow=None, level_dot=None):
            self.setup()

        def evaluate_states(self):
            self.flow.value = 0.1 * self.opening.value * max(self.level.value, 0.0) ** 0.5
            self.level_dot.value = -self.flow.value / self.area.value

        @property
        def dynamics(self):
            return [(self.level, self.level_dot)]

    made = []
    original = compiler.CompiledTransient.__init__

    def counting(self, *arguments, **named):
        made.append(1)
        original(self, *arguments, **named)

    monkeypatch.setattr(compiler.CompiledTransient, "__init__", counting)
    network = Network("Tank")
    tank = Tank("Tank", network, level=State(1.0), area=1.0, opening=1.0)
    network.track("level", tank.level)
    solver = Transient(network)
    start = network.snapshot()
    levels, matrices = [], []
    for _ in range(4):
        network.restore(start)
        levels.append(float(solver.solve(dt=0.01, t_final=1.0, history="full")["tracked"]["level"]["values"][-1]))
        matrices.append(solver.linearize(inputs=[tank.opening], outputs=[tank.flow]))
    assert len(made) == 1
    assert levels == [levels[0]] * 4
    for other in matrices[1:]:
        for name in ("A", "B", "C", "D"):
            assert np.array_equal(getattr(matrices[0], name), getattr(other, name))


def test_a_study_that_makes_a_model_for_every_sample_frees_the_models_it_dropped():
    """The models hold themselves in rings of references, which only Python's collector frees; it is left to."""
    import gc
    import weakref

    assert gc.isenabled()
    dropped = []
    for sample in range(80):
        network, x = models.decay()
        x.value = 1.0 + 0.01 * sample
        Transient(network).solve(dt=0.1, t_final=1.0)
        dropped.append(weakref.ref(network))
        del network, x
    assert gc.isenabled()
    # Before, every one of them was still there.
    assert sum(found() is not None for found in dropped) < 40
