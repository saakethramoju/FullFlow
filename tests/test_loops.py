"""A loop of compiled code is read once where the names it carries can be told beforehand.

The names a loop carries from one pass to the next, and the type of each, decide its code.
They are guessed from the loop's statements, and a pass that shows the guess wrong is read
again. Reading is most of what a first solve waits for.
"""

import ast

import pytest

pytest.importorskip("llvmlite")

from fullflow.Engine.compiler import emit, kernel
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


def test_the_loops_that_take_steps_are_read_once(monkeypatch):
    """The step code, which is one program for every model: every loop of it."""
    again = []
    loop = emit.Emitter.loop

    def watched_loop(self, names, carried, one_pass, check=False, guessed=False):
        result = loop(self, names, carried, one_pass, check, guessed)
        if isinstance(result, emit._Unsettled):
            again.append((self.function.name, sorted(result.carried)))
        return result

    monkeypatch.setattr(emit.Emitter, "loop", watched_loop)
    text, _, _ = kernel.read()
    assert all(f'@"{name}"' in text for name in ("run", "attempt", "settle"))
    assert again == []
