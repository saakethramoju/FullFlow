"""A first build is quick; the thorough build that replaces it gives the same numbers."""

import math

import numpy as np
import pytest

pytest.importorskip("llvmlite")

from fullflow import Component, Network, Sequence, State, Transient
from fullflow.Engine.compiler import cache, jit, program


class Swing(Component):
    """A damped swing pushed by a command, written with the math a model uses."""

    def __init__(self, name, network, angle, speed, push, angle_dot=None, speed_dot=None):
        self.setup()

    def evaluate_states(self):
        angle, speed = self.angle.value, self.speed.value
        drag = 0.05 * abs(speed) ** 1.5 * math.copysign(1.0, speed)
        swirl = 0.01 * math.exp(-angle * angle) * math.atan2(speed, 1.0 + angle ** 2)
        self.angle_dot.value = speed
        self.speed_dot.value = -9.81 * math.sin(angle) - drag + self.push.value * math.cos(angle) + swirl

    @property
    def dynamics(self):
        return [(self.angle, self.angle_dot), (self.speed, self.speed_dot)]


def swing():
    network = Network("Swing")
    angle, speed, push = State(0.4), State(0.0), State(0.0)
    Sequence("Push", network, target=push, times=[0.0, 0.5, 1.2], values=[0.0, 2.0, -1.0])
    Swing("Swing", network, angle=angle, speed=speed, push=push)
    network.track("angle", angle)
    network.track("speed", speed)
    return network


def solve(solver, t_final=2.0):
    result = solver.solve(dt=0.01, t_final=t_final, history="tracked", verbose=False)
    return {name: np.array(entry["values"], dtype=float) for name, entry in result["tracked"].items()}


def code(solver):
    return solver._cache()._compiled_transient[1]


def same(first, second):
    return first.keys() == second.keys() and all(np.array_equal(first[name], second[name]) for name in first)


@pytest.fixture
def folder(tmp_path):
    """A folder of kept code that starts empty, so that no thorough code is there yet."""
    before = cache.FOLDER
    cache.FOLDER = tmp_path
    yield tmp_path
    cache.FOLDER = before


def test_the_first_solve_runs_quick_code_and_a_study_runs_thorough_code(folder, monkeypatch):
    # So small a model loses very little to quick code; here a study builds at its first repeat.
    monkeypatch.setattr(program, "_STUDY", 0.0)
    network = swing()
    solver = Transient(network)
    start = network.snapshot()
    first = solve(solver)
    compiled = code(solver)
    assert compiled.quick and not all(function.library.thorough for function in compiled.functions)
    assert not compiled.repeated
    # Solving again from the start is what a study does: the thorough build is made first.
    network.restore(start)
    second = solve(solver)
    assert compiled.repeated
    assert not compiled.quick and all(function.library.thorough for function in compiled.functions)
    network.restore(start)
    third = solve(solver)
    assert same(first, second) and same(first, third)
    assert first["angle"][-1] != first["angle"][0]


def test_a_few_repeats_that_lose_little_stay_on_quick_code(folder):
    network = swing()
    solver = Transient(network)
    start = network.snapshot()
    first = solve(solver)
    for _ in range(3):
        network.restore(start)
        again = solve(solver)
        assert same(first, again)
    compiled = code(solver)
    # What four solves lost to quick code is far less than a fifth of what the build takes.
    assert compiled.repeated and compiled.quick
    assert program._LOST * compiled.quick_seconds < program._STUDY * compiled.thorough_cost()


def test_going_on_from_where_a_solve_ended_is_not_a_repeat(folder):
    network = swing()
    solver = Transient(network)
    solve(solver, 1.0)
    solve(solver, 2.0)
    assert code(solver).quick


def test_quick_and_thorough_builds_agree_on_every_digit(folder, monkeypatch):
    quick_solver = Transient(swing())
    quick = solve(quick_solver)
    assert code(quick_solver).quick
    monkeypatch.setattr(jit, "QUICK", False)
    thorough_solver = Transient(swing())
    thorough = solve(thorough_solver)
    assert not code(thorough_solver).quick
    assert same(quick, thorough)


def test_code_replaced_in_the_middle_of_a_run_gives_the_same_numbers(folder, monkeypatch):
    whole = solve(Transient(swing()))
    calls = []
    original = program.CompiledTransient.ran

    def ran(self):
        calls.append(self.quick)
        if len(calls) == 3:
            self.build_thoroughly()
        return original(self)

    monkeypatch.setattr(program.CompiledTransient, "ran", ran)
    solver = Transient(swing())
    replaced = solve(solver)
    assert len(calls) >= 3 and not code(solver).quick
    assert same(whole, replaced)


def test_quick_code_that_ran_long_enough_is_built_thoroughly(folder, monkeypatch):
    # As if a thorough build cost nothing: the first look at the clock is already too long.
    monkeypatch.setattr(program.CompiledTransient, "thorough_cost", lambda self: 0.0)
    solver = Transient(swing())
    solve(solver)
    assert not code(solver).quick


def test_thorough_code_kept_from_an_earlier_run_is_used_at_once(folder):
    solver = Transient(swing())
    first = solve(solver)
    compiled = code(solver)
    texts = [function.library.text for function in compiled.functions if not function.library.thorough]
    assert texts
    quick_names = [cache.name(text, f"{jit.identity()}|quick") for text in texts]
    assert all((folder / name[:2] / name).exists() for name in quick_names)
    compiled.build_thoroughly()
    # The quick code has had its use.
    assert not any((folder / name[:2] / name).exists() for name in quick_names)
    loaded = cache.loaded
    again = Transient(swing())
    second = solve(again)
    assert not code(again).quick and cache.loaded > loaded
    assert same(first, second)


def test_quick_code_is_kept_for_the_next_run(folder):
    first = solve(Transient(swing()))
    loaded = cache.loaded
    solver = Transient(swing())
    second = solve(solver)
    assert code(solver).quick and cache.loaded > loaded
    assert same(first, second)


def test_parsed_source_is_let_go_when_a_solve_ends(folder):
    from fullflow.Engine.compiler import reader

    network = swing()
    solver = Transient(network)
    start = network.snapshot()
    first = solve(solver)
    # The files that were parsed to make the code are tens of thousands of objects: none stay.
    assert not reader._modules and not reader._indexes and not reader._trees
    # Code made later, here for another network of the same components, parses what it needs again.
    other = swing()
    again = solve(Transient(other))
    assert same(first, again)
    assert not reader._modules and not reader._trees
    network.restore(start)
    assert same(first, solve(solver))
