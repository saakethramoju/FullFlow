"""Compiled code is made from the text of a model's source files, and must follow the code that runs.

A program runs the code it loaded. A file can be edited afterwards: the text then
says something else than what runs, until the file is loaded again. A notebook's
autoreload goes further and gives the functions that are already there the new code.
In each case the compiled code has to give what Python gives.
"""

import importlib
import os
import sys
import time

import pytest

from fullflow import Network, State, Transient
from fullflow.Engine import runtime

SOURCE = '''from fullflow import Component


def gain(x, more=0.0):
    return GAIN * (1.0 + x) + more


class Part(Component):
    def __init__(self, name, network, x, x_dot=None, y=None):
        self.setup()

    def evaluate_states(self):
        self.y.value = gain(self.x.value)
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


class Closer(Part):
    """Reaches its base class, which the text of the method alone does not say how."""

    def evaluate_states(self):
        super().evaluate_states()
        self.y.value = self.y.value + OFFSET
'''


class Files:
    """A module of the model's own in a folder of its own, written again as an editor saves it."""

    def __init__(self, folder, name):
        self.path = folder / f"{name}.py"
        self.name = name
        self.saves = 0

    def write(self, gain, offset=0.0, above=""):
        text = above + SOURCE.replace("GAIN", repr(gain)).replace("OFFSET", repr(offset))
        self.path.write_text(text)
        # A save changes the file's time, also when two follow within a second.
        self.saves += 1
        stamp = time.time() + 10 * self.saves
        os.utime(self.path, (stamp, stamp))

    def load(self):
        sys.modules.pop(self.name, None)
        importlib.invalidate_caches()
        return importlib.import_module(self.name)


@pytest.fixture
def files(tmp_path, monkeypatch, request):
    monkeypatch.syspath_prepend(str(tmp_path))
    found = Files(tmp_path, f"model_{abs(hash(request.node.name)) % 10 ** 8}")
    yield found
    sys.modules.pop(found.name, None)


@pytest.fixture(params=["python", "compiled"])
def route(request, monkeypatch):
    if request.param == "compiled":
        pytest.importorskip("llvmlite")
    else:
        monkeypatch.setattr(runtime, "COMPILED", False)
    return request.param


def start(kind):
    network = Network("N")
    part = kind("P", network, x=State(0.0))
    network.track("y", part.y)
    return network, part, Transient(network)


def solve(network, part, solver):
    part.x.value, network.time.value = 0.0, 0.0
    return float(solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1])


def compiled_steps(solver):
    entry = solver._cache().__dict__.get("_compiled_transient")
    found = entry[1] if entry is not None else None
    return None if found is None else len(found.steps) - len(found.python_steps)


def test_a_file_edited_and_loaded_again_is_read_as_it_is_now(files, route):
    files.write(2.0)
    module = files.load()
    assert solve(*start(module.Part)) == pytest.approx(4.0)
    files.write(3.0)
    module = importlib.reload(module)
    model = start(module.Part)
    assert solve(*model) == pytest.approx(6.0)
    if route == "compiled":
        assert compiled_steps(model[2]) == 1


def test_a_file_edited_and_not_loaded_again_runs_what_was_loaded(files, route):
    files.write(2.0)
    module = files.load()
    model = start(module.Part)
    files.write(3.0)
    assert solve(*model) == pytest.approx(4.0)


def test_lines_added_above_a_function_do_not_change_what_runs(files, route):
    files.write(2.0)
    module = files.load()
    model = start(module.Part)
    files.write(2.0, above="# a note\n\n\n")
    assert solve(*model) == pytest.approx(4.0)


def test_a_function_given_new_code_in_place_is_read_again(files, route):
    """What a notebook's autoreload does with the functions of a file that was saved."""
    files.write(2.0)
    module = files.load()
    model = start(module.Part)
    assert solve(*model) == pytest.approx(4.0)
    files.write(3.0)
    new = {}
    exec(compile(files.path.read_text(), module.__file__, "exec"), new)
    module.gain.__code__ = new["gain"].__code__
    module.Part.evaluate_states.__code__ = new["Part"].evaluate_states.__code__
    assert solve(*model) == pytest.approx(6.0)
    if route == "compiled":
        assert compiled_steps(model[2]) == 1


def test_a_function_given_another_default_value_is_read_again(files, route):
    files.write(2.0)
    module = files.load()
    model = start(module.Part)
    assert solve(*model) == pytest.approx(4.0)
    module.gain.__defaults__ = (0.5,)
    assert solve(*model) == pytest.approx(4.5)
    if route == "compiled":
        assert compiled_steps(model[2]) == 1


def test_a_method_that_reaches_its_base_class_is_checked_against_its_whole_file(files, route):
    files.write(2.0, offset=0.25)
    module = files.load()
    model = start(module.Closer)
    assert solve(*model) == pytest.approx(4.25)
    files.write(2.0, offset=0.5)
    # Not loaded again: the program still adds 0.25.
    assert solve(*start(module.Closer)) == pytest.approx(4.25)
    module = importlib.reload(module)
    assert solve(*start(module.Closer)) == pytest.approx(4.5)


def test_the_same_text_saved_again_makes_no_new_code(files):
    pytest.importorskip("llvmlite")
    from fullflow.Engine.compiler import program as compiler

    files.write(2.0)
    module = files.load()
    model = start(module.Part)
    assert solve(*model) == pytest.approx(4.0)
    made = []
    original = compiler.CompiledTransient.__init__

    def counting(self, *arguments, **named):
        made.append(1)
        original(self, *arguments, **named)

    compiler.CompiledTransient.__init__ = counting
    try:
        files.write(2.0)
        new = {}
        exec(compile(files.path.read_text(), module.__file__, "exec"), new)
        module.gain.__code__ = new["gain"].__code__
        assert solve(*model) == pytest.approx(4.0)
    finally:
        compiler.CompiledTransient.__init__ = original
    assert not made
