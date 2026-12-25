"""A first build is quick; the thorough build that replaces it gives the same numbers."""

import math
import sys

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
    # Nor is any remembered from a test that kept its code in no folder.
    jit._recent.clear()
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
    failed = []

    def in_pieces(text, names=()):
        failed.append(text)
        raise RuntimeError("no build here")

    network = swing()
    solver = Transient(network)
    start = network.snapshot()
    first = solve(solver)
    compiled = code(solver)
    monkeypatch.setattr(program.Function, "cost", lambda self: 0.0)
    monkeypatch.setattr(jit.Library, "in_pieces", staticmethod(in_pieces))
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

    def ran(self, ending=False, left=None):
        calls.append(self.quick)
        if len(calls) == 3:
            self.build_thoroughly()
        return original(self, ending, left)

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


# ---- The thread that makes the thorough builds ------------------------------------------------
def asked_again(network, solver, start, count=2):
    """Solve ``count`` more times from ``start``, waiting for the builds asked for before each."""
    found = []
    for _ in range(count):
        found.append(again(network, solver, start))
    return found


def test_two_networks_of_one_make_each_get_their_thorough_code(monkeypatch):
    # Kept in no folder: what the first one's build made is not there for the second to load.
    before = cache.FOLDER
    cache.FOLDER = False
    try:
        monkeypatch.setattr(program.Function, "cost", lambda self: 0.0)
        networks = [swing(), swing()]
        solvers = [Transient(network) for network in networks]
        starts = [network.snapshot() for network in networks]
        first = [solve(solver) for solver in solvers]
        assert all(code(solver).quick for solver in solvers)
        # Both ask for the same code while it is being made.
        for network, solver, start in zip(networks, solvers, starts):
            network.restore(start)
            solve(solver)
        for _ in range(2):
            for network, solver, start in zip(networks, solvers, starts):
                found = again(network, solver, start)
                assert same(found, first[0])
        assert not any(code(solver).quick for solver in solvers)
        assert not background._jobs
        # The second one's code was made from what the first one's build left in memory.
        assert jit._recent
    finally:
        cache.FOLDER = before
        jit._recent.clear()


def test_a_model_that_is_gone_leaves_no_build_behind(folder, monkeypatch):
    import gc
    import weakref

    made = []
    real = jit.Library.in_pieces.__func__

    def in_pieces(text, names=()):
        library, pieces = real(jit.Library, text, names)
        made.append(weakref.ref(library))

        def slowly():
            # Slow enough for the model to be gone before its builds are made.
            for _ in pieces:
                __import__("time").sleep(0.05)
                yield

        return library, slowly()

    monkeypatch.setattr(program.Function, "cost", lambda self: 0.0)
    monkeypatch.setattr(jit.Library, "in_pieces", staticmethod(in_pieces))
    network = swing()
    solver = Transient(network)
    start = network.snapshot()
    solve(solver)
    network.restore(start)
    solve(solver)
    functions = [weakref.ref(function) for function in code(solver).functions]
    assert any(function().asked for function in functions) and background._jobs
    # The model is let go of while its builds are asked for or being made.
    del network, solver, start
    gc.collect()
    assert background.wait()
    gc.collect()
    assert not background._jobs and not background._let_go
    assert all(function() is None for function in functions)
    # What was made for it went with it.
    assert all(library() is None for library in made)


def test_code_made_on_the_thread_is_taken_up_without_asking_llvm(folder, monkeypatch):
    monkeypatch.setattr(program.Function, "cost", lambda self: 0.0)
    network = swing()
    solver = Transient(network)
    start = network.snapshot()
    first = solve(solver)
    network.restore(start)
    solve(solver)
    assert background.wait()
    compiled = code(solver)
    ready = [function for function in compiled.functions if function.ready]
    assert ready
    # Where every name the code is asked for is, was found on the thread.
    for function in ready:
        assert set(function.names()) <= set(function.ready.where)
    asked = []
    real = jit.Library._place

    def place(self, name):
        if name not in self.where:
            asked.append(name)
        return real(self, name)

    monkeypatch.setattr(jit.Library, "_place", place)
    network.restore(start)
    assert same(first, solve(solver))
    assert not any(function.ready for function in compiled.functions)
    assert any(function.library.thorough for function in ready) and not asked


def consistent(compiled):
    """Whether every function is called where its code is, and calls the others where theirs is."""
    import ctypes

    places = set()
    for function in compiled.functions:
        place = function.library.engine.get_function_address(function.name)
        places.add(place)
        if ctypes.cast(function.call, ctypes.c_void_p).value != place:
            return False
    return all(address in places for function in compiled.functions
               for name, address in function.links.items() if name.startswith("entry_"))


@pytest.mark.parametrize("stops", [1, 2, 3])
def test_an_interrupt_while_new_code_is_put_in_place_leaves_every_function_whole(folder, monkeypatch, stops):
    network = swing()
    solver = Transient(network)
    start = network.snapshot()
    first = solve(solver)
    compiled = code(solver)
    assert compiled.quick and consistent(compiled)
    real = jit.Library.set_pointer
    calls = []

    def set_pointer(self, name, address):
        calls.append(name)
        # Ctrl-C at the moment a caller is pointed at new code: once, or again while what was left is done.
        if moving and len(stopped) < stops:
            stopped.append(name)
            raise KeyboardInterrupt
        return real(self, name, address)

    real_move = program.CompiledTransient._move
    moving, stopped = [], []

    def move(self):
        moving.append(1)
        try:
            return real_move(self)
        finally:
            moving.pop()

    monkeypatch.setattr(program.CompiledTransient, "_move", move)
    monkeypatch.setattr(jit.Library, "set_pointer", set_pointer)
    with pytest.raises(KeyboardInterrupt):
        compiled.build_thoroughly()
    assert len(stopped) == min(stops, 2)
    if stops == 1:
        # What the interrupt left undone was done before it went on its way.
        assert compiled._moving is None and not compiled.quick and consistent(compiled)
    else:
        # A second one in the same moment: the code that was replaced is still there to be called.
        assert compiled._moving is not None and compiled._replaced
    network.restore(start)
    if stops == 3:
        # The next solve meets a third as it starts, and what was left is done before it goes on its way.
        with pytest.raises(KeyboardInterrupt):
            solve(solver)
        network.restore(start)
    assert same(first, solve(solver))
    assert compiled._moving is None and not compiled._replaced and not compiled.quick and consistent(compiled)
    network.restore(start)
    assert same(first, solve(solver))


def slow_pieces(count, seconds, done):
    """Stands for a thorough build of ``count`` pieces of LLVM's work that take ``seconds`` each."""
    def in_pieces(text, names=()):
        library = jit.Library.__new__(jit.Library)
        library.thorough = True

        def pieces():
            for index in range(count):
                done.append(index)
                __import__("time").sleep(seconds)
                yield
            done.append("made")

        return library, pieces()

    return staticmethod(in_pieces)


class Asker:
    """Stands for a compiled function that asks for its thorough build."""

    def __init__(self, name="0e" * 32):
        self.library = type("First", (), {"name": name, "text": "text", "thorough": False})()
        self.ready = None

    def names(self):
        return []


def wait_until(condition, seconds=5.0):
    import time

    until = time.monotonic() + seconds
    while not condition() and time.monotonic() < until:
        time.sleep(0.002)
    return condition()


def test_a_build_goes_on_after_a_fork_where_it_stopped(folder, monkeypatch):
    done = []
    monkeypatch.setattr(jit.Library, "in_pieces", slow_pieces(4, 0.05, done))
    asker = Asker()
    assert background.ask(asker)
    assert wait_until(lambda: len(done) >= 2)
    # What a fork does before and after, without the fork.
    background._before_fork()
    assert background._thread is None and background._jobs and "made" not in done
    reached = len(done)
    __import__("time").sleep(0.12)
    # Nothing is built while the fork is under way.
    assert len(done) == reached
    background._after_fork()
    assert background.wait()
    # Each piece was made once: the build was not begun again.
    assert done == [0, 1, 2, 3, "made"] and asker.ready.thorough
    # It stays with whoever asked until it is put in place.
    assert background.taken(asker) is asker.ready


def test_an_interrupt_while_a_fork_waits_for_the_thread_is_given_after_the_fork(folder, monkeypatch):
    import signal
    import threading
    import time

    done = []
    monkeypatch.setattr(jit.Library, "in_pieces", slow_pieces(2, 0.3, done))
    asker = Asker()
    assert background.ask(asker)
    assert wait_until(lambda: len(done) >= 1)
    threading.Timer(0.05, signal.raise_signal, [signal.SIGINT]).start()
    # The wait is not cut short: the fork must not happen in the middle of the piece.
    background._before_fork()
    # It was held back, and the handler of Ctrl-C is the one that was there before.
    assert background._thread is None and background._arrived == [signal.SIGINT]
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    assert not background._halted or background._jobs
    with pytest.raises(KeyboardInterrupt):
        background._after_fork()
        time.sleep(2.0)
    assert background._arrived == []
    assert background.wait()
    assert done == [0, 1, "made"] and background.taken(asker).thorough


def test_a_claim_of_a_process_that_is_gone_is_taken_over(folder, monkeypatch):
    import os
    import subprocess
    import sys
    import time

    name = "0d" * 32
    # Claimed by a process that ended without taking its word back, as a worker that is stopped does.
    done = subprocess.run([sys.executable, "-c",
                           "import sys; from fullflow.Engine.compiler import cache; "
                           "cache.FOLDER = sys.argv[1]; assert cache.claim(sys.argv[2]); print(__import__('os').getpid())",
                           str(folder), name], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-1000:]
    path = folder / "claims" / name
    assert path.read_text().split()[0] == done.stdout.strip()
    assert not cache.running(int(done.stdout)) and cache.running(os.getpid())
    assert cache.claim(name)
    assert path.read_text().split()[0] == str(os.getpid())
    # This process's own word holds while it is said again.
    assert not cache.claim(name)
    # One under its number that it does not hold was left by an earlier process of that number.
    cache._mine.discard(name)
    assert cache.claim(name) and name in cache._mine
    assert not cache.claim(name)
    old = time.time() - 2.0 * cache._CLAIMED
    os.utime(path, (old, old))
    cache.renew(name)
    assert not cache.claim(name)
    # A word from another computer cannot be looked into: its age decides.
    path.write_text("1 another-computer")
    assert not cache.claim(name)
    os.utime(path, (old, old))
    assert cache.claim(name)
    # One from the future was left by a clock that is wrong.
    ahead = time.time() + 3600.0
    os.utime(path, (ahead, ahead))
    path.write_text("1 another-computer")
    os.utime(path, (ahead, ahead))
    assert cache.claim(name)
    cache.release(name)
    assert not path.exists()


def test_a_first_solve_asks_for_no_build_it_would_not_outlast(folder, monkeypatch):
    asked = []
    monkeypatch.setattr(background, "ask", lambda function: asked.append(function) or True)
    monkeypatch.setattr(program.Function, "cost", lambda self: 0.05)
    lefts = []
    real = program.CompiledTransient.ran

    def ran(self, ending=False, left=None):
        if not ending:
            lefts.append(left)
            for function in self.functions:
                # As if every first build had lost its thorough build's time.
                function.lost = 1.0
        return real(self, ending, left)

    monkeypatch.setattr(program.CompiledTransient, "ran", ran)
    network = swing()
    solver = Transient(network)
    start = network.snapshot()
    solve(solver)
    # The solve was to be over in less than the builds take: none was asked for.
    assert lefts and all(left is not None and left < 0.1 for left in lefts) and not asked
    network.restore(start)
    solve(solver)
    # Run again, the code is likely to run many times.
    assert asked


def test_the_thread_begins_no_piece_while_a_solve_makes_its_code(folder, monkeypatch):
    import time

    done = []
    monkeypatch.setattr(jit.Library, "in_pieces", slow_pieces(3, 0.01, done))
    monkeypatch.setattr(jit, "_MOMENT", 0.1)
    asker = Asker()
    with jit.in_front():
        assert background.ask(asker)
        time.sleep(0.15)
        # A solve is making its code: the thread waits, and is not held by any lock.
        assert not done and len(jit._sessions) == 1
    time.sleep(0.03)
    # Nor a moment after: the solve makes more code a few thousandths of a second later.
    assert not done
    assert background.wait()
    assert done == [0, 1, 2, "made"] and not jit._sessions


def test_solves_in_two_threads_do_not_wait_for_each_other(folder):
    import threading

    barrier = threading.Barrier(2, timeout=20.0)
    met = []

    class Meeting(Swing):
        """Waits, at its first evaluation, for the other thread's solve to come as far."""

        def evaluate_states(self):
            if not self.waited:
                self.waited = True
                barrier.wait()
                met.append(threading.current_thread().name)
            Swing.evaluate_states(self)

    def build():
        network = Network("Swing")
        angle, speed, push = State(0.4), State(0.0), State(0.0)
        Sequence("Push", network, target=push, times=[0.0, 0.5, 1.2], values=[0.0, 2.0, -1.0])
        part = Meeting("Swing", network, angle=angle, speed=speed, push=push)
        part.waited = False
        network.track("angle", angle)
        network.track("speed", speed)
        return network

    # The compiler is loaded, and code is made, before the two meet.
    alone = solve(Transient(swing()))
    found, failed = {}, []

    def run(name):
        try:
            found[name] = solve(Transient(build()))
        except BaseException as error:  # noqa: BLE001
            failed.append(error)

    threads = [threading.Thread(target=run, args=(name,), name=name) for name in ("first", "second")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60.0)
    assert not failed and not any(thread.is_alive() for thread in threads)
    assert sorted(met) == ["first", "second"]
    assert same(found["first"], alone) and same(found["second"], alone)
    assert not jit._sessions


def test_the_build_of_a_model_that_is_gone_is_kept_for_the_next_of_its_make(folder, monkeypatch):
    import gc

    monkeypatch.setattr(program.Function, "cost", lambda self: 0.0)

    def sample():
        network = swing()
        solver = Transient(network)
        start = network.snapshot()
        first = solve(solver)
        network.restore(start)
        second = solve(solver)
        names = [function.library.name for function in code(solver).functions]
        return first, second, names, code(solver).quick

    first, second, names, quick = sample()
    assert quick and same(first, second)
    gc.collect()
    # The model is gone; its builds are made all the same, once, and kept in the folder.
    assert background.wait()
    assert not background._jobs and all(cache.has(name) for name in names)
    # The next model of the same make starts on them.
    solver = Transient(swing())
    assert same(first, solve(solver)) and not code(solver).quick


def test_an_interrupt_before_a_finished_build_is_put_in_place_does_not_lose_it(folder, monkeypatch):
    monkeypatch.setattr(program.Function, "cost", lambda self: 0.0)
    network = swing()
    solver = Transient(network)
    start = network.snapshot()
    first = solve(solver)
    network.restore(start)
    solve(solver)
    assert background.wait()
    compiled = code(solver)
    ready = [function for function in compiled.functions if function.ready]
    assert ready
    real = program.CompiledTransient._link
    stopped = []

    def link(self, *arguments, **named):
        if not stopped:
            stopped.append(1)
            raise KeyboardInterrupt
        return real(self, *arguments, **named)

    monkeypatch.setattr(program.CompiledTransient, "_link", link)
    network.restore(start)
    with pytest.raises(KeyboardInterrupt):
        solve(solver)
    # Nothing was put in place, and nothing was lost.
    assert all(function.ready for function in ready) and compiled.quick
    network.restore(start)
    assert same(first, solve(solver))
    assert not any(function.ready for function in compiled.functions)
    assert all(function.library.thorough for function in ready) and consistent(compiled)


def test_an_interrupt_as_the_replaced_code_is_let_go_of_is_the_interrupt(folder, monkeypatch):
    network = swing()
    solver = Transient(network)
    start = network.snapshot()
    first = solve(solver)
    compiled = code(solver)
    real = background.let_go
    stopped = []

    def let_go(libraries):
        if not stopped:
            stopped.append(len(libraries))
            raise KeyboardInterrupt
        return real(libraries)

    monkeypatch.setattr(background, "let_go", let_go)
    with pytest.raises(KeyboardInterrupt):
        compiled.build_thoroughly()
    assert stopped and stopped[0] > 0
    assert compiled._moving is None and not compiled._replaced and not compiled.quick and consistent(compiled)
    network.restore(start)
    assert same(first, solve(solver))


@pytest.mark.skipif(not hasattr(__import__("signal"), "SIGUSR1"), reason="needs a signal of the script's own")
def test_what_a_handler_raises_while_a_fork_waits_is_raised_after_it_once_and_as_it_is(folder, monkeypatch):
    import signal
    import threading
    import time

    class Late(TimeoutError):
        __slots__ = ("limit",)

    error = Late(110, "the time is up")
    error.limit = 3.0
    ran = []

    def handler(number, frame):
        ran.append(number)
        raise error

    before = signal.signal(signal.SIGUSR1, handler)
    try:
        done = []
        monkeypatch.setattr(jit.Library, "in_pieces", slow_pieces(2, 0.3, done))
        asker = Asker()
        assert background.ask(asker)
        assert wait_until(lambda: len(done) >= 1)
        threading.Timer(0.05, signal.raise_signal, [signal.SIGUSR1]).start()
        background._before_fork()
        # The handler has not run: what it raises in a step of a fork has nowhere to go.
        assert not ran and background._arrived == [signal.SIGUSR1]
        assert signal.getsignal(signal.SIGUSR1) is handler
        with pytest.raises(TimeoutError) as caught:
            background._after_fork()
            time.sleep(2.0)
        # The very error, with all it holds, and the handler ran once.
        assert caught.value is error and caught.value.errno == 110 and caught.value.limit == 3.0
        assert ran == [signal.SIGUSR1] and background._arrived == []
        assert background.wait()
    finally:
        signal.signal(signal.SIGUSR1, before)


@pytest.mark.skipif(not __import__("os").path.exists("/proc/self/stat") or not hasattr(__import__("os"), "fork"),
                    reason="the system does not tell")
def test_a_process_that_ended_and_was_not_waited_for_holds_no_claim(folder):
    import os
    import time

    child = os.fork()
    if child == 0:
        os._exit(0)
    try:
        until = time.monotonic() + 5.0
        while cache._status(child) is not None and cache._status(child)[0] != "Z" and time.monotonic() < until:
            time.sleep(0.005)
        # It has ended and is still listed, since nobody has waited for it.
        assert cache._status(child)[0] == "Z"
        assert not cache.running(child) and cache.running(os.getpid())
    finally:
        os.waitpid(child, 0)
    assert not cache.running(child)
    # A claim says when its process began: another one with the same number is not it.
    name = "0c" * 32
    path = folder / "claims" / name
    assert cache.claim(name)
    words = path.read_text().split()
    assert words[0] == str(os.getpid()) and words[2] == cache._began(os.getpid())
    cache._mine.discard(name)
    path.write_text(f"{os.getppid()} {words[1]} 1")
    assert cache.running(os.getppid()) and cache.claim(name)
    cache.release(name)


def test_one_build_is_made_for_two_models_of_the_same_make(folder, monkeypatch):
    done = []
    monkeypatch.setattr(jit.Library, "in_pieces", slow_pieces(3, 0.05, done))
    first, second = Asker(), Asker()
    assert background.ask(first)
    assert wait_until(lambda: len(done) >= 1)
    # The same code is asked for while its build is under way: no second build, and no claim
    # on the code against this very process.
    assert background.ask(second) and len(background._jobs) == 1
    assert background.wait()
    assert done[:4] == [0, 1, 2, "made"]
    # Code that is loaded is pointed at what one user calls: the second gets its own, taken
    # from what the one build left.
    assert first.ready.thorough and second.ready.thorough and first.ready is not second.ready


def test_builds_that_only_models_that_are_gone_wait_for_are_few(folder, monkeypatch):
    import gc

    done = []
    monkeypatch.setattr(jit.Library, "in_pieces", slow_pieces(2, 0.2, done))
    kept = Asker("aa" * 32)
    assert background.ask(kept)
    assert wait_until(lambda: len(done) >= 1)
    count = background._LEFT_BEHIND + 12
    askers = [Asker(f"{index:02x}" * 32) for index in range(count)]
    for asker in askers:
        assert background.ask(asker)
    del askers, asker
    gc.collect()
    background.tidy()
    # The build of a model that is there stays, with a few of those that nobody waits for.
    names = [job.name for job in background._jobs]
    assert "aa" * 32 in names and len(names) <= background._LEFT_BEHIND + 1
    # The newest of them are the ones that stay.
    assert f"{count - 1:02x}" * 32 in names and "00" * 32 not in names
    monkeypatch.setattr(jit.Library, "in_pieces", slow_pieces(1, 0.0, done))
    assert background.wait()


@pytest.fixture
def exits(monkeypatch):
    """What Python does with the thread when it exits, and what the next process starts with."""
    # Put back as they were when the test is over.
    monkeypatch.setattr(background, "_stopped", False)
    monkeypatch.setattr(background, "_halted", False)
    monkeypatch.setattr(background, "_ended", False)
    # No test before this one failed, as far as a process that ends can tell: it ends well.
    for name in ("last_exc", "last_type", "last_value", "last_traceback"):
        monkeypatch.delattr(sys, name, raising=False)

    def exits():
        background._at_exit()
        left = [job.name for job in background._jobs]
        del background._jobs[:]
        background._stopped = False
        background._halted = False
        background._ended = False
        return left

    return exits


def test_a_build_left_behind_at_exit_is_finished_at_the_next_exit(folder, monkeypatch, exits):
    done = []
    monkeypatch.setattr(jit.Library, "in_pieces", slow_pieces(4, 0.1, done))

    first = Asker()
    assert background.ask(first)
    assert wait_until(lambda: len(done) >= 1)
    began = len(done)
    # The first process ends in the middle of the build: it is not waited for, and a note says so.
    assert exits() == [first.library.name] and "made" not in done and len(done) <= began + 1
    assert cache.note(background._left(background._Job(first)))["left"] is True
    # The next process comes as far and ends: this once the build is finished first.
    del done[:]
    second = Asker()
    assert background.ask(second)
    assert wait_until(lambda: len(done) >= 1)
    assert exits() == [] and done == [0, 1, 2, 3, "made"]
    assert second.ready.thorough


def test_a_script_that_ends_with_an_error_waits_for_no_build(folder, monkeypatch, exits):
    done = []
    monkeypatch.setattr(jit.Library, "in_pieces", slow_pieces(4, 0.1, done))
    first = Asker()
    assert background.ask(first)
    assert wait_until(lambda: len(done) >= 1)
    exits()
    del done[:]
    second = Asker()
    assert background.ask(second)
    assert wait_until(lambda: len(done) >= 1)
    # As where the script was stopped, or failed: the error it ended with is there for all to see.
    monkeypatch.setattr(sys, "last_exc", KeyboardInterrupt(), raising=False)
    monkeypatch.setattr(sys, "last_type", KeyboardInterrupt, raising=False)
    assert exits() == [second.library.name] and "made" not in done
    # It was not waited for: nothing says that it is too long a build to wait for, and the next
    # process that ends in the middle of it finishes it.
    assert cache.note(background._left(background._Job(second))) == {"left": True, "long": False}
    monkeypatch.delattr(sys, "last_exc", raising=False)
    monkeypatch.delattr(sys, "last_type", raising=False)
    del done[:]
    third = Asker()
    assert background.ask(third)
    assert wait_until(lambda: len(done) >= 1)
    assert exits() == [] and done == [0, 1, 2, 3, "made"]
    # Made, it is left by no process any more.
    assert cache.note(background._left(background._Job(third))) is None


def test_a_signal_ends_the_wait_at_the_end_of_a_process(folder, monkeypatch, exits):
    """Whoever sends one is not kept waiting for a build; what was sent reaches its handler afterwards."""
    import signal
    import threading

    if not hasattr(signal, "SIGUSR1"):
        pytest.skip("no such signal here")
    done, got = [], []
    monkeypatch.setattr(jit.Library, "in_pieces", slow_pieces(40, 0.05, done))
    first = Asker()
    assert background.ask(first)
    assert wait_until(lambda: len(done) >= 1)
    exits()
    del done[:]
    second = Asker()
    assert background.ask(second)
    assert wait_until(lambda: len(done) >= 1)
    before = signal.signal(signal.SIGUSR1, lambda number, frame: got.append(number))
    try:
        for number in (signal.SIGUSR1, signal.SIGINT):
            sender = threading.Timer(0.2, signal.pthread_kill, [threading.main_thread().ident, number])
            sender.start()
            began = __import__("time").monotonic()
            left = exits()
            waited = __import__("time").monotonic() - began
            sender.join()
            # Far short of the two seconds the build takes; Ctrl-C has done its work by ending the wait.
            assert left == [second.library.name] and "made" not in done and waited < 1.0
            assert cache.note(background._left(background._Job(second))) == {"left": True, "long": False}
            del done[:]
            second = Asker()
            assert background.ask(second)
            assert wait_until(lambda: len(done) >= 1)
        assert wait_until(lambda: got == [signal.SIGUSR1])
    finally:
        signal.signal(signal.SIGUSR1, before)
        exits()


def test_the_wait_at_the_end_is_given_up_where_the_thread_gets_no_turn(folder, monkeypatch, exits):
    """As while another thread of the script goes on making models: its builds go ahead of the thread's."""
    import time

    done = []
    monkeypatch.setattr(jit.Library, "in_pieces", slow_pieces(4, 0.05, done))
    monkeypatch.setattr(background, "_NO_TURN", 0.3)
    first = Asker()
    assert background.ask(first)
    assert wait_until(lambda: len(done) >= 1)
    exits()
    del done[:]
    held = [True]
    real = jit.let_pass

    def no_turn(ends):
        while held[0] and not ends():
            time.sleep(0.01)
        return real(ends)

    monkeypatch.setattr(jit, "let_pass", no_turn)
    second = Asker()
    assert background.ask(second)
    time.sleep(0.1)
    began = time.monotonic()
    left = exits()
    waited = time.monotonic() - began
    held[0] = False
    assert left == [second.library.name] and "made" not in done and 0.25 < waited < 2.0


def _worker_that_ends():
    pass


def test_a_worker_that_multiprocessing_forks_ends_its_builds_as_any_process(folder, monkeypatch, tmp_path):
    """Before Python 3.13 such a worker ends without the handlers of ``atexit``."""
    import multiprocessing
    import os

    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("no fork here")
    ended = tmp_path / "ended"
    parent = os.getpid()
    end = background._end

    def noted(stop):
        if stop and os.getpid() != parent:
            ended.write_text("ended")
        return end(stop)

    monkeypatch.setattr(background, "_end", noted)
    worker = multiprocessing.get_context("fork").Process(target=_worker_that_ends)
    worker.start()
    worker.join(60)
    assert worker.exitcode == 0 and ended.read_text() == "ended"


def test_a_folder_that_may_not_be_looked_into_holds_nothing(folder, monkeypatch):
    import pathlib

    def refused(self):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(pathlib.Path, "is_file", refused)
    assert cache.has("0e" * 32) is False


def test_the_count_of_builds_under_way_is_not_left_behind_by_an_interrupt(folder):
    import signal

    from fullflow.Engine import interrupts

    # Ctrl-C while something is built is held back until it is built, and then given.
    with pytest.raises(KeyboardInterrupt):
        with jit.in_front():
            signal.raise_signal(signal.SIGINT)
            assert len(jit._sessions) == 1
            reached = True
    assert reached and not jit._sessions
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    # One held back inside another is the outer one's to give.
    outer, inner = object(), object()
    with pytest.raises(KeyboardInterrupt):
        try:
            interrupts.hold(outer)
            try:
                interrupts.hold(inner)
                signal.raise_signal(signal.SIGINT)
            finally:
                interrupts.release(inner)
            assert interrupts.held(outer)
            passed = True
        finally:
            interrupts.release(outer)
    assert passed and signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_ctrl_c_at_any_instruction_of_a_build_leaves_the_collector_as_it_was(folder):
    """Also between two lines of what switches the collector off and on again."""
    import gc
    import signal

    from fullflow.Engine import runtime

    codes = {runtime._build_begins.__code__, runtime._build_ends.__code__, runtime.building.__wrapped__.__code__}

    def build(at):
        seen = [0]

        def instruction(frame, event, arg):
            # Every instruction where Python tells of each, every line where it tells of lines.
            if event in ("opcode", "line"):
                seen[0] += 1
                if seen[0] == at:
                    signal.raise_signal(signal.SIGINT)
            return instruction

        def calls(frame, event, arg):
            if frame.f_code in codes:
                frame.f_trace_opcodes = True
                return instruction
            return None

        interrupted = False
        sys.settrace(calls)
        try:
            with runtime.building():
                pass
        except KeyboardInterrupt:
            interrupted = True
        finally:
            sys.settrace(None)
        return seen[0] >= at, interrupted

    assert gc.isenabled()
    at, interrupted = 1, 0
    while True:
        reached, raised = build(at)
        assert gc.isenabled() and not runtime._builds and runtime._collector[0] is None, at
        assert not jit._sessions and signal.getsignal(signal.SIGINT) is signal.default_int_handler, at
        if not reached:
            break
        assert raised, at
        interrupted += 1
        at += 1
    assert interrupted > 30
    # A collector that the script switched off stays off.
    gc.disable()
    try:
        with runtime.building():
            assert not gc.isenabled()
        assert not gc.isenabled()
    finally:
        gc.enable()


def test_ctrl_c_where_the_lock_of_the_builds_is_taken_leaves_it_free(folder):
    """At any instruction of what a solve does with the thread of builds at its end."""
    import signal

    codes = {background.tidy.__code__, background._taken.__wrapped__.__code__}

    def tidied(at):
        seen = [0]

        def instruction(frame, event, arg):
            if event in ("opcode", "line"):
                seen[0] += 1
                if seen[0] == at:
                    signal.raise_signal(signal.SIGINT)
            return instruction

        def calls(frame, event, arg):
            if frame.f_code in codes:
                frame.f_trace_opcodes = True
                return instruction
            return None

        interrupted = False
        sys.settrace(calls)
        try:
            background.tidy()
        except KeyboardInterrupt:
            interrupted = True
        finally:
            sys.settrace(None)
        return seen[0] >= at, interrupted

    at, interrupted = 1, 0
    while True:
        reached, raised = tidied(at)
        assert not background._waiting._is_owned(), at
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler, at
        if not reached:
            break
        assert raised, at
        interrupted += 1
        at += 1
    assert interrupted > 10


def test_another_signal_whose_handler_raises_leaves_a_build_as_ctrl_c_does(folder):
    """A timeout that a script set with ``signal.alarm``, at any instruction of a build."""
    import gc
    import signal

    from fullflow.Engine import runtime

    if not hasattr(signal, "SIGALRM"):
        pytest.skip("no such signal here")

    class TimedOut(Exception):
        pass

    def out_of_time(number, frame):
        raise TimedOut

    codes = {runtime._build_begins.__code__, runtime._build_ends.__code__, runtime.building.__wrapped__.__code__}

    def build(at):
        seen = [0]

        def instruction(frame, event, arg):
            if event in ("opcode", "line"):
                seen[0] += 1
                if seen[0] == at:
                    signal.raise_signal(signal.SIGALRM)
            return instruction

        def calls(frame, event, arg):
            if frame.f_code in codes:
                frame.f_trace_opcodes = True
                return instruction
            return None

        raised = False
        sys.settrace(calls)
        try:
            with runtime.building():
                pass
        except TimedOut:
            raised = True
        finally:
            sys.settrace(None)
        return seen[0] >= at, raised

    before = signal.signal(signal.SIGALRM, out_of_time)
    try:
        at, raised_times = 1, 0
        while True:
            reached, raised = build(at)
            assert gc.isenabled() and not runtime._builds and runtime._collector[0] is None, at
            assert not runtime._builds_lock.locked() and not jit._sessions, at
            assert signal.getsignal(signal.SIGALRM) is out_of_time, at
            assert signal.getsignal(signal.SIGINT) is signal.default_int_handler, at
            if not reached:
                break
            assert raised, at
            raised_times += 1
            at += 1
        assert raised_times > 30
    finally:
        signal.signal(signal.SIGALRM, before)


def test_a_child_forked_while_another_thread_made_code_starts_clean(folder):
    """The thread that had switched the collector off and held Ctrl-C back is not in the child."""
    import gc
    import signal

    from fullflow.Engine import interrupts, runtime

    scope, build = object(), object()
    try:
        # As a thread in the middle of a build leaves things, seen by a child that another thread forked.
        interrupts.hold_all(scope)
        runtime._build_begins(build)
        assert not gc.isenabled() and type(signal.getsignal(signal.SIGINT)) is interrupts._Held
        runtime.forked()
        assert gc.isenabled() and not runtime._builds and runtime._collector[0] is None
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
        assert not runtime._builds_lock.locked()
        with runtime.building():
            assert not gc.isenabled()
        assert gc.isenabled()
    finally:
        runtime._build_ends(build)
        interrupts.release_all(scope)
        gc.enable()


class Stopped(Component):
    """Raises Ctrl-C in the middle of a solve where ``stop`` is set."""

    stop = False

    def __init__(self, name, network, level, rate=None):
        self.setup()

    def evaluate_states(self):
        if self.stop and self.network.time.value > 0.2:
            raise KeyboardInterrupt
        self.rate.value = -self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.rate)]


def test_a_script_whose_solve_was_stopped_waits_for_no_build_where_it_ends(folder, monkeypatch, exits):
    """Also where the script catches the Ctrl-C, or the request to end, and goes on to its end."""
    from fullflow.Engine import interrupts, runtime

    monkeypatch.setattr(runtime, "COMPILED", False)
    network = Network("Stopped")
    part = Stopped("Part", network, level=State(1.0))
    solver = Transient(network)
    start = network.snapshot()
    part.stop = True
    with pytest.raises(KeyboardInterrupt):
        solver.solve(dt=0.05, t_final=1.0, history="tracked")
    assert interrupts.stopped
    done = []
    monkeypatch.setattr(jit.Library, "in_pieces", slow_pieces(4, 0.1, done))
    first = Asker()
    assert background.ask(first)
    assert wait_until(lambda: len(done) >= 1)
    exits()
    del done[:]
    second = Asker()
    assert background.ask(second)
    assert wait_until(lambda: len(done) >= 1)
    assert exits() == [second.library.name] and "made" not in done
    # A solve that ends as it should says nothing of the kind.
    part.stop = False
    network.restore(start)
    solver.solve(dt=0.05, t_final=1.0, history="tracked")
    assert not interrupts.stopped
