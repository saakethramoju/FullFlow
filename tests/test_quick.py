"""A first build is quick; the thorough build that replaces it gives the same numbers."""

import math

import numpy as np
import pytest

pytest.importorskip("llvmlite")

from fullflow import Component, Network, Sequence, State, Transient
from fullflow.Engine.compiler import background, cache, jit, program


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


def first_builds(compiled):
    return [function for function in compiled.functions if not function.library.thorough]


def test_the_first_build_of_the_rows_is_tidy_and_of_the_step_loop_quick(folder):
    solver = Transient(swing())
    solve(solver)
    compiled = code(solver)
    assert compiled.quick and len(first_builds(compiled)) == len(compiled.functions)
    assert compiled.plain.kind == "rows" and compiled.plain.library.tidy == bool(jit.tidies())
    loops = [function for function in compiled.functions if function.kind == "loop"]
    assert loops and not any(function.library.tidy for function in loops)
    assert not any(function.library.tidy for function in compiled.functions if function.kind == "entry")


def test_rows_without_the_passes_of_a_tidy_build_are_built_quickly(folder, monkeypatch):
    whole = solve(Transient(swing()))
    monkeypatch.setattr(jit, "_tidy_known", False)
    solver = Transient(swing())
    plain = solve(solver)
    compiled = code(solver)
    assert compiled.quick and not compiled.plain.library.tidy
    assert same(whole, plain)


def again(network, solver, start):
    """Solve once more from ``start``, after the builds asked for so far are made."""
    assert background.wait()
    network.restore(start)
    return solve(solver)


def test_a_first_build_that_lost_enough_gets_its_thorough_build_from_another_thread(folder, monkeypatch):
    network = swing()
    solver = Transient(network)
    start = network.snapshot()
    first = solve(solver)
    compiled = code(solver)
    assert compiled.quick
    # As if every first build had lost its thorough build's time but the rows.
    monkeypatch.setattr(program.Function, "cost", lambda self: math.inf if self.kind == "rows" else 0.0)
    second = again(network, solver, start)
    third = again(network, solver, start)
    assert not compiled.plain.library.thorough and compiled.quick
    assert all(function.library.thorough for function in compiled.functions if function.kind != "rows")
    # And now the rows.
    monkeypatch.setattr(program.Function, "cost", lambda self: 0.0)
    fourth = again(network, solver, start)
    fifth = again(network, solver, start)
    assert not compiled.quick and not first_builds(compiled)
    sixth = again(network, solver, start)
    assert all(same(first, other) for other in (second, third, fourth, fifth, sixth))
    assert first["angle"][-1] != first["angle"][0]


def test_no_build_is_asked_for_where_a_solve_ends(folder, monkeypatch):
    asked = []
    monkeypatch.setattr(background, "ask", lambda library: asked.append(library) or True)
    monkeypatch.setattr(program.Function, "cost", lambda self: 0.0 if self.lost > 0.0 else math.inf)
    monkeypatch.setattr(program, "_WITHIN", math.inf)
    network = swing()
    solver = Transient(network)
    start = network.snapshot()
    solve(solver)
    # Every function that ran has lost its build's time, and the process may be about to end.
    assert not asked
    network.restore(start)
    solve(solver)
    # A second solve started: the code is run again.
    assert asked


def test_without_a_thread_a_build_is_made_between_two_calls(folder, monkeypatch):
    monkeypatch.setattr(background, "ask", lambda library: False)
    network = swing()
    solver = Transient(network)
    start = network.snapshot()
    first = solve(solver)
    compiled = code(solver)
    assert compiled.quick
    monkeypatch.setattr(program.Function, "cost", lambda self: 0.0)
    network.restore(start)
    second = solve(solver)
    assert not compiled.quick
    assert same(first, second)


def test_a_build_that_failed_on_its_thread_is_made_between_two_calls(folder, monkeypatch):
    import threading

    real = jit.Library
    failed = []

    def library(text, *arguments, **named):
        if threading.current_thread() is not threading.main_thread():
            failed.append(text)
            raise RuntimeError("no build here")
        return real(text, *arguments, **named)

    network = swing()
    solver = Transient(network)
    start = network.snapshot()
    first = solve(solver)
    compiled = code(solver)
    monkeypatch.setattr(program.Function, "cost", lambda self: 0.0)
    monkeypatch.setattr(jit, "Library", library)
    second = again(network, solver, start)
    # The thread's builds failed: the functions are told so, and are built where they are called.
    third = again(network, solver, start)
    assert failed and not compiled.quick
    assert same(first, second) and same(first, third)


def test_a_few_repeats_that_lose_little_stay_on_their_first_builds(folder):
    network = swing()
    solver = Transient(network)
    start = network.snapshot()
    first = solve(solver)
    for _ in range(3):
        network.restore(start)
        again = solve(solver)
        assert same(first, again)
    compiled = code(solver)
    # What four solves lost is far less than what any of the thorough builds takes.
    assert len(first_builds(compiled)) == len(compiled.functions)
    assert all(function.lost < 0.5 * function.cost() for function in compiled.functions)
    assert any(function.lost > 0.0 for function in compiled.functions)


def test_the_rows_count_their_evaluations_inside_the_step_loop(folder, monkeypatch):
    counted = []
    original = program.CompiledTransient._count

    def count(self):
        counted.append((float(self.buffers["scalars"][program._EVALUATIONS[0]]), self.plain.calls))
        return original(self)

    monkeypatch.setattr(program.CompiledTransient, "_count", count)
    solver = Transient(swing())
    solve(solver)
    compiled = code(solver)
    evaluations = sum(count for count, _ in counted)
    direct = sum(calls for _, calls in counted)
    # Nearly all evaluations of a run are made by the step loop, not by calls from Python,
    assert evaluations > 200 and direct < 0.2 * evaluations
    # so what the rows lost is counted from them, and the step loop is not charged for it.
    assert compiled.plain.lost > 0.0
    assert compiled.buffers["scalars"][program._EVALUATIONS[0]] == 0.0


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

    def ran(self, ending=False):
        calls.append(self.quick)
        if len(calls) == 3:
            self.build_thoroughly()
        return original(self, ending)

    monkeypatch.setattr(program.CompiledTransient, "ran", ran)
    solver = Transient(swing())
    replaced = solve(solver)
    assert len(calls) >= 3 and not code(solver).quick
    assert same(whole, replaced)


def test_first_builds_that_ran_long_enough_within_one_solve_are_built_thoroughly(folder, monkeypatch):
    # As if a thorough build cost nothing: the first look at the clock is already too long.
    monkeypatch.setattr(program.Function, "cost", lambda self: 0.0)
    network = swing()
    solver = Transient(network)
    part = solve(solver, 1.0)
    asked = [function for function in code(solver).functions if function.asked]
    assert asked
    assert background.wait()
    rest = solve(solver, 2.0)
    assert not code(solver).quick
    # The same two solves on first builds alone, kept in another folder.
    monkeypatch.setattr(program.Function, "cost", lambda self: math.inf)
    cache.FOLDER = folder / "other"
    other = Transient(swing())
    assert same(part, solve(other, 1.0)) and same(rest, solve(other, 2.0))
    assert len(first_builds(code(other))) == len(code(other).functions)


def test_thorough_code_kept_from_an_earlier_run_is_used_at_once(folder):
    solver = Transient(swing())
    first = solve(solver)
    compiled = code(solver)
    texts = [function.library.text for function in compiled.functions if not function.library.thorough]
    assert texts
    kinds = ["tidy" if function.library.tidy else "quick" for function in compiled.functions
             if not function.library.thorough]
    quick_names = [cache.name(text, f"{jit.identity()}|{kind}") for text, kind in zip(texts, kinds)]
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
    assert not reader._modules and not reader._indexes
    # Code made later, here for another network of the same components, finds the functions it read.
    other = swing()
    again = solve(Transient(other))
    assert same(first, again)
    assert not reader._modules and not reader._indexes
    network.restore(start)
    assert same(first, solve(solver))


def check(mode, folder):
    import os
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).with_name("background_check.py")
    done = subprocess.run([sys.executable, str(script), mode, str(folder)], capture_output=True, text=True,
                          cwd=str(script.parent), timeout=120)
    assert done.returncode == 0, (done.returncode, done.stdout[-500:], done.stderr[-2000:])
    assert done.stdout.strip().splitlines()[-1].startswith("ok "), done.stdout[-500:]
    if mode == "exit":
        assert not done.stderr.strip(), done.stderr[-2000:]


def test_a_process_that_exits_while_builds_are_made_exits_as_ever(tmp_path):
    check("exit", tmp_path)


@pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="no fork on this system")
def test_a_process_forked_while_builds_are_made_builds_too(tmp_path):
    check("fork", tmp_path)


def test_one_process_makes_the_code_that_several_want(folder, monkeypatch):
    name = "0f" * 32
    assert cache.claim(name)
    # Said once: whoever asks next waits for the code instead.
    assert not cache.claim(name)
    cache.release(name)
    assert cache.claim(name)
    # A word left by a process that ended does not hold for ever.
    monkeypatch.setattr(cache, "_CLAIMED", -1.0)
    assert cache.claim(name)
    cache.release(name)
    assert not cache.has(name)
    cache.save(name, b"code")
    assert cache.has(name)
    # Without a folder there is nobody to wait for.
    cache.FOLDER = False
    assert cache.claim(name) and not cache.has(name)
    cache.release(name)
