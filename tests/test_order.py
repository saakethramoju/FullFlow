"""The order of the components that a model's code shows is kept, so that a later run reads the model once."""

import numpy as np
import pytest

pytest.importorskip("llvmlite")

from fullflow import Component, Network, State, Transient
from fullflow.Engine import runtime
from fullflow.Engine.compiler import cache as kept
from fullflow.Engine.compiler import program as compiler


class Late(Component):
    """Follows ``source`` once x has passed 0.5: a read that an evaluation at the start does not take."""

    def __init__(self, name, network, x, source, x_dot=None, y=None):
        self.setup()

    def evaluate_states(self):
        if self.x.value > 0.5:
            self.y.value = 2.0 * self.source.value
        else:
            self.y.value = 0.0
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


class Source(Component):
    """Gives what ``Late`` reads, and comes after it in the network."""

    def __init__(self, name, network, x, value=None):
        self.setup()

    def evaluate_states(self):
        self.value.value = 3.0 + self.x.value


def model():
    network = Network("Late")
    x, value = State(0.0), State(0.0)
    late = Late("Late", network, x=x, source=value)
    Source("Source", network, x=x, value=value)
    network.track("y", late.y)
    return network


def solve(network):
    return np.asarray(Transient(network).solve(dt=0.01, t_final=1.0, history="tracked")["tracked"]["y"]["values"])


@pytest.fixture
def reads(monkeypatch):
    """Each reading of a model that was given up because its code showed another order."""
    given_up = []
    original = compiler._compiled

    def counting(*arguments, **named):
        try:
            return original(*arguments, **named)
        except compiler.ScheduleMissed:
            given_up.append(1)
            raise

    monkeypatch.setattr(compiler, "_compiled", counting)
    return given_up


def test_a_later_run_of_a_model_reads_it_once(reads, monkeypatch):
    monkeypatch.setattr(runtime, "COMPILED", False)
    expected = solve(model())
    monkeypatch.setattr(runtime, "COMPILED", True)
    assert expected[-1] == pytest.approx(2.0 * (3.0 + 1.0), rel=1e-9)

    first = solve(model())
    assert first == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert len(reads) >= 1, "the order of this model is only seen in its code"

    del reads[:]
    again = solve(model())
    assert np.array_equal(again, first)
    assert not reads


def test_a_note_that_no_longer_fits_costs_time_and_nothing_else(reads, monkeypatch):
    first = solve(model())
    network = model()
    cache_key = None
    original = kept.note

    def spoiled(key):
        nonlocal cache_key
        if key.endswith("-order"):
            cache_key = key
            # Places that are not in this model, and an order that cannot be.
            return {"reads": {"1": [["x", 0], ["s", 10 ** 6]], "7": [["a", 9, "y"]]}, "writes": {"0": [["x", 0]]}}
        return original(key)

    monkeypatch.setattr(kept, "note", spoiled)
    assert np.array_equal(solve(network), first)
    assert cache_key is not None


def test_code_of_a_model_with_a_note_is_made_once_and_not_again_when_asked_for(monkeypatch):
    solve(model())
    made = []
    original = compiler.CompiledTransient.__init__

    def counting(self, *arguments, **named):
        made.append(1)
        original(self, *arguments, **named)

    monkeypatch.setattr(compiler.CompiledTransient, "__init__", counting)
    network = model()
    solver = Transient(network)
    solver.solve(dt=0.01, t_final=1.0, history="tracked")
    assert len(made) == 1
    cache = solver._cache()
    code = cache._compiled_transient[1]
    key = cache._engine_evaluation[0]
    # Asked for again, as every step asks that Python directs: the code at hand is given.
    assert runtime.built_program(cache, key[3], key[4]) is code
    assert len(made) == 1
