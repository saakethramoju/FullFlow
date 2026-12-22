"""A loop of compiled code is read once where the names it carries can be told beforehand.

The names a loop carries from one pass to the next, and the type of each, decide its code.
They are guessed from the loop's statements, and a pass that shows the guess wrong is read
again. Reading is most of what a first solve waits for.
"""

import ast

import pytest

pytest.importorskip("llvmlite")

from fullflow import Balance, Component, Network, Sequence, State, Transient
from fullflow.Engine.compiler import cache, emit, program
from fullflow.Engine.compiler.reader import _assigned


def carried(source):
    return _assigned(ast.parse(source).body[0])


def test_a_name_assigned_only_on_the_way_out_is_not_carried():
    assert carried("for i in r:\n a = 1\n if c:\n  b = 2\n  break\n d = 3") == {"i", "a", "d"}
    assert carried("for i in r:\n k = 1\n return k") == {"i"}
    assert carried("while (n := f()):\n if c:\n  raise E\n m = n") == {"n", "m"}
    assert carried("for i in r:\n if c:\n  a = 1\n  break\n else:\n  b = 2\n  break") == {"i"}


def test_a_name_assigned_before_going_round_is_carried():
    assert carried("for i in r:\n if c:\n  e = 1\n  continue\n f = 2") == {"i", "e", "f"}
    assert carried("for i in r:\n a = 1\n if c:\n  b = 2\n else:\n  break\n d = b") == {"i", "a", "b", "d"}
    assert carried("for i in r:\n with open(p) as h:\n  a = 1") == {"i", "h", "a"}


def test_an_inner_loop_keeps_its_break_to_itself():
    assert carried("for i in r:\n for j in s:\n  g = 1\n  break\n h = 2") == {"i", "j", "g", "h"}
    assert carried("for i in r:\n while c:\n  g = 1\n  continue\n h = 2") == {"i", "g", "h"}


def test_a_statement_that_may_leave_or_go_round_is_taken_to_do_either():
    assert carried("for i in r:\n a = 1\n try:\n  b = 2\n  break\n except E:\n  c = 3") == {"i", "a", "b", "c"}


class Sled(Component):
    def __init__(self, name, network, momentum, clock, command, force=None, one=None):
        self.setup()

    def evaluate_states(self):
        self.force.value = (1.0 + 0.5 * self.command.value) * (1.0 + 4.0 * self.clock.value)
        self.one.value = 1.0

    @property
    def dynamics(self):
        return [(self.momentum, self.force), (self.clock, self.one)]


class Boost:
    def __call__(self, t, clock, command):
        return 1.0 if clock > 0.27 else command


def test_the_loops_that_take_steps_are_read_once(monkeypatch):
    """A model with a located switch and a rate in a Balance: every loop of its step code."""
    monkeypatch.setattr(cache, "FOLDER", False)
    again = []
    made = []
    loop = emit.Emitter.loop
    entry = program.CompiledTransient.entry

    def watched_loop(self, names, carried, one_pass, check=False, guessed=False):
        result = loop(self, names, carried, one_pass, check, guessed)
        if isinstance(result, emit._Unsettled) and made and made[-1][1]:
            again.append((made[-1][0], sorted(result.carried)))
        return result

    def watched_entry(self, function, arguments, *more, **named):
        made.append([getattr(function, "__qualname__", ""), True])
        try:
            return entry(self, function, arguments, *more, **named)
        finally:
            made[-1][1] = False

    monkeypatch.setattr(emit.Emitter, "loop", watched_loop)
    monkeypatch.setattr(program.CompiledTransient, "entry", watched_entry)
    network = Network("Sled")
    momentum, clock, command, shift = State(1000.0), State(0.0), State(0.0), State(0.0)
    Sequence("Boost", network, target=command, inputs=[clock, command], function=Boost(), event=True)
    Sled("Sled", network, momentum=momentum, clock=clock, command=command)
    acceleration = (momentum + shift).derivative
    Balance("Shift", network, variable=shift,
            function=shift + 2.0e-4 * acceleration + 5.0e-5 * acceleration * acceleration)
    network.track("acceleration", acceleration)
    Transient(network).solve(dt=0.05, t_final=0.5, history="tracked")
    names = {name for name, _ in made}
    assert {"run", "attempt", "settle"} <= names
    assert again == []
