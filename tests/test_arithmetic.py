"""Arithmetic on compiled code gives the numbers Python and NumPy give, and the same kinds of number.

Each expression is one small component, in a network of its own, so that an expression
the compiler does not take, or one whose code leaves at some values, is known for what
it is and does not hide the others. Python works every expression out by itself; the
network is solved for one step and must hold the same number, to the last bit and the
sign of a zero, and a number of the same kind: Python's or NumPy's, a float, a whole
number or a truth value.
"""

import importlib
import itertools
import math
import re
import sys
import warnings

import numpy as np
import pytest

pytest.importorskip("llvmlite")

from fullflow import Component, Network, State, Transient

HEAD = '''"""Written by tests/test_arithmetic.py: one component for each expression."""
import math

import numpy as np

from fullflow import Component


def _kind(r):
    return ((1.0 if isinstance(r, bool) else 0.0) + (2.0 if isinstance(r, int) else 0.0)
            + (4.0 if isinstance(r, float) else 0.0) + (8.0 if isinstance(r, np.generic) else 0.0)
            + (16.0 if isinstance(r, np.ndarray) else 0.0))

'''

# What an expression may name: Python's floats, whole numbers and truth values, NumPy's
# floats and truth values, and arrays of floats, truth values and whole numbers.
NAMES = {
    "a": "a = self.a.value", "b": "b = self.b.value",
    "i": "i = int(self.a.value)", "j": "j = int(self.b.value)",
    "p": "p = self.a.value > 0.5", "q": "q = self.b.value > 0.5",
    "u": "u = self.u.value", "v": "v = self.v.value",
    "x": "x = self.u.value[0]", "y": "y = self.v.value[1]",
    "m": "m = self.u.value > 0.5", "w": "w = self.v.value > 0.5",
    "g": "g = (self.u.value > 0.5)[0]", "h": "h = (self.v.value > 0.5)[1]",
    "n": "n = np.floor(self.u.value).astype(np.int64)", "k": "k = np.floor(self.v.value).astype(np.int64)",
}
SCALARS = ["a", "b", "i", "j", "p", "q", "x", "y", "g", "h"]
ARRAYS = ["u", "v", "m", "w", "n", "k"]
BINARY = ["+", "-", "*", "/", "//", "%", "**"]
COMPARE = ["<", "<=", ">", ">=", "==", "!="]
BITS = ["&", "|", "^"]
VALUES = [2.1, 0.7, -0.3, 0.01, 0.3, 3.0, -2.5, 1.0, 0.0, -0.0, 1e-300, 1e300, -1e300, 7.5, -7.5, 0.5, 2.0, -1.0,
          math.inf, -math.inf, math.nan, 5e-324, 1e16, 123456789.123, -0.999999999]
PAIRS = [(a, b) for a in VALUES for b in VALUES if (a, b) != (0.0, 0.0)][::3] + [
    (2.1, 0.7), (0.3, 0.01), (-2.5, 0.7), (7.5, -2.0), (-7.5, 2.0), (1e300, 1e300), (3.0, 2.0), (-1.0, math.inf),
    (1.0, -math.inf), (math.nan, 1.0), (0.0, -0.0), (-0.0, 0.0), (5.0, 3.0), (-5.0, 3.0), (5.0, -3.0), (-5.0, -3.0),
    (64.0, 63.0), (2.0, 70.0), (-2.0, 71.0), (10.0, 20.0), (10.0, -20.0)]


def every_expression():
    found = []
    for left, right in itertools.product(SCALARS, SCALARS):
        if left == right or (left, right) in (("b", "a"), ("j", "i"), ("q", "p"), ("y", "x"), ("h", "g")):
            continue
        found += [f"{left} {op} {right}" for op in BINARY + COMPARE]
    for left, right in (("i", "j"), ("p", "q"), ("g", "h"), ("p", "j"), ("i", "q"), ("g", "q"), ("p", "h"),
                        ("i", "h"), ("g", "j")):
        found += [f"{left} {op} {right}" for op in BITS]
    for name in SCALARS:
        found += [form.format(name) for form in (
            "-{0}", "+{0}", "abs({0})", "not {0}", "bool({0})", "float({0})", "int({0})", "round({0})",
            "{0} if {0} else 2.5", "min({0}, 1)", "max({0}, 0.5)", "divmod({0}, 0.7)[0]", "divmod({0}, 0.7)[1]",
            "{0} and 3.5", "{0} or 3.5", "math.floor({0})", "math.ceil({0})", "math.trunc({0})",
            "math.copysign(2.0, {0})", "math.fmod({0}, 0.7)", "math.isfinite({0})", "math.isnan({0})",
            "math.isinf({0})", "math.isclose({0}, 1.0)", "math.isclose({0}, math.inf)", "math.fabs({0})",
            "math.atan({0})", "math.tanh({0})", "math.sin({0})", "math.cos({0})", "math.atan2({0}, 0.5)",
            "math.hypot({0}, 0.5)", "np.sign({0})", "np.abs({0})", "np.floor({0})", "np.ceil({0})",
            "np.sqrt({0} * {0})", "np.exp(-abs({0}))", "np.isfinite({0})", "np.isnan({0})", "np.isclose({0}, 1.0)",
            "np.isclose({0}, np.inf)", "np.clip({0}, -0.5, 0.75)", "np.maximum({0}, 0.5)", "np.minimum({0}, 0.5)",
            "np.where({0} > 0.3, {0}, -1.0)", "np.float64({0})", "np.square({0})", "np.fmax({0}, 0.5)",
            "np.fmin({0}, 0.5)", "np.trunc({0})", "np.rint({0})", "np.round({0})", "np.fabs({0})", "np.arctan({0})",
            "np.tanh({0})", "np.cbrt({0})", "np.expm1(-abs({0}))", "np.log1p(abs({0}))", "np.hypot({0}, 0.5)",
            "np.arctan2({0}, 0.5)", "np.copysign(2.0, {0})",
            "np.interp({0}, [-1.0, 0.0, 0.5, 2.0], [3.0, 1.0, 4.0, 1.5])",
            "np.searchsorted(np.array([-1.0, 0.0, 0.5, 2.0]), {0})",
            "np.searchsorted(np.array([-1.0, 0.0, 0.5, 2.0]), {0}, side='right')")]
    found += ["~i", "~p", "~g"]
    for left, right in itertools.product(ARRAYS, ARRAYS + ["a", "i", "p", "x", "g"]):
        if left == right or (left, right) in (("v", "u"), ("w", "m"), ("k", "n")):
            continue
        found += [f"{left} {op} {right}" for op in BINARY + COMPARE]
    for left, right in (("m", "w"), ("n", "k"), ("m", "k"), ("n", "w"), ("m", "p"), ("m", "g"), ("n", "i"), ("n", "p")):
        found += [f"{left} {op} {right}" for op in BITS]
    for name in ARRAYS:
        found += [form.format(name) for form in (
            "-{0}", "abs({0})", "np.abs({0})", "{0}.sum()", "{0}.min()", "{0}.max()", "{0}.mean()", "np.sum({0})",
            "np.prod({0})", "np.cumsum({0})", "np.any({0})", "np.all({0})", "{0}.any()", "{0}.all()",
            "np.where({0}, 1.5, -2.5)", "np.where({0} > 0.3, {0}, -1.0)", "np.maximum({0}, 0.5)",
            "np.minimum({0}, 0.5)", "np.clip({0}, -0.5, 0.75)", "np.sign({0})", "np.floor({0})", "np.ceil({0})",
            "np.isfinite({0})", "np.isnan({0})", "np.isclose({0}, 1.0)", "np.isclose({0}, np.inf)",
            "np.allclose({0}, 1.0)", "np.square({0})", "np.dot({0}, {0})", "np.argmax({0})", "np.argmin({0})",
            "np.count_nonzero({0})", "np.logical_not({0})", "np.diff({0})", "np.mean({0})", "np.max({0})",
            "np.min({0})", "len({0})", "{0}[2]", "{0}[-1]", "np.trunc({0})", "np.rint({0})", "np.round({0})",
            "np.fabs({0})", "np.cumprod({0})", "{0}[::-1]", "{0}[1:3]", "np.sqrt({0} * {0})",
            "np.interp({0}, [-1.0, 0.0, 0.5, 2.0], [3.0, 1.0, 4.0, 1.5])",
            "np.searchsorted(np.array([-1.0, 0.0, 0.5, 2.0]), {0})", "np.logical_and({0}, True)",
            "np.logical_or({0}, False)")]
    found += ["~m", "~n"]
    found += [
        "sum([a, b, x])", "sum(u)", "sum([p, q, g])", "sum([i, j])", "max(u)", "min([a, b])", "max([i, a, x])",
        "[a, b][i % 2]", "(a, b)[p]", "len([a, b])", "any([p, q])", "all([p, g])", "abs(a - b)",
        "a + b * x - y / 2.5", "(a > b) + (x > y)", "(a > b) * (b > 0.3)", "(a > b) - (b > 0.3)",
        "(x > y) + (u > 0.5)", "(x > y) * (y > 0.3)", "-(a > b)", "~(a > b)", "~(x > y)", "+(x > y)",
        "(a > b) & (x > y)", "(a > b) | (x > y)", "(a > b) ^ (x > y)", "not (x > y)", "(x > y) == (a > b)",
        "int(a > b)", "float(x > y)", "bool(x) + bool(y)", "bool(u[0]) + bool(v[1])", "int(x) // 2", "int(x) % 3",
        "round(a)", "round(x)", "round(a + 0.5)", "round(i / 2)", "i / j", "i // 2", "-i // 2", "i % 3", "-i % 3",
        "i % -3", "a % -0.7", "-a % 0.7", "a // -0.7", "divmod(a, b)[0]", "divmod(a, b)[1]", "divmod(i, 3)[0]",
        "divmod(i, 3)[1]", "divmod(x, y)[0]", "pow(a, 2)", "pow(i, 2)", "pow(a, 0.5)", "a ** 2", "a ** 3",
        "a ** -1", "a ** 0.5", "i ** 2", "i ** 3", "i ** -1", "2 ** i", "2.0 ** a", "x ** 2", "x ** y", "a ** x",
        "u ** 2", "u ** 0.5", "u ** -1", "2.0 ** u", "n ** 2", "(-a) ** 2", "1 if a > b else 2.5",
        "x if a > b else y", "u if a > b else v", "(u > 0.5) if a > b else (v > 0.5)", "np.float64(a) / b",
        "np.float64(a) // b", "np.float64(a) % b", "np.int64(i) // j", "np.int64(i) % j", "np.int64(i) + j",
        "np.int64(i) * j", "u[i % 4]", "u[-(i % 4)]", "u[n[2] % 4]", "np.sum(u[1:])", "np.sum(u[::2])",
        "np.sum(u * (u > 0.5))", "u.dot(v)", "u @ v", "np.dot(u, v)", "np.sum(u * v)", "float(u[0]) / b",
        "u[0] / b", "u / b", "u / v", "u // v", "u % v", "a / b", "a // b", "a % b", "x / y", "x // y", "x % y",
        "math.log(abs(a) + 1.0)", "math.exp(-abs(a))", "math.sqrt(abs(a))", "math.pow(a, 2.0)", "math.degrees(a)",
        "math.radians(a)", "math.log10(abs(a) + 1.0)", "math.log2(abs(a) + 1.0)", "math.erf(a)",
        "math.cosh(min(a, 5.0))", "math.asinh(a)"]
    # Python adds its own floats with a correction of the rounding, from version 3.12 on.
    found += [
        "sum([a, b, a])", "sum([a, b, a, b, 0.1])", "sum((a, b, 0.1, 0.2, 0.3))", "sum([a, b, 1e16, -1e16])",
        "sum([a, b, a], 0.5)", "sum([a, b, a], 1)", "sum([a, i, b, a])", "sum([i, j, a, b, a])",
        "sum([a, b, x, a, b])", "sum([p, a, b, a])", "sum([a, b, a], x)", "sum([0.1, 0.2, 0.3, a, b])",
        "sum([a, b, -a])", "sum([a, b, a], -0.0)", "sum([a * b, a / 3.0, b * 0.1, 0.001])", "sum([a, True, b, 0.1])",
        "sum([i, True, j])", "sum([a, b, i, x, a])", "sum([x, y, x])", "sum([a, 1e300, b, -1e300])",
        "sum([a, b, a, b, a, b, a])", "sum([1e16, a, -1e16, b])", "sum([a, b]) + sum([b, a, 0.3])"]
    return list(dict.fromkeys(found))


def used(expression):
    return [name for name in NAMES if re.search(rf"(?<![\w.]){name}(?![\w(])", expression)]


def write(path, expressions):
    lines = [HEAD]
    for index, expression in enumerate(expressions):
        setup = [NAMES[name] for name in used(expression)]
        plain = [line.replace("self.a.value", "a").replace("self.b.value", "b").replace("self.u.value", "u")
                 .replace("self.v.value", "v") for line in setup if line[:1] not in "abuv"]
        lines.append(f"def f{index}(a, b, u, v):")
        lines += [f"    {line}" for line in plain]
        lines += [f"    r = {expression}", "    if isinstance(r, np.ndarray):",
                  "        return float(np.sum(r)), float(r[1]), _kind(r)", "    return float(r), float(r), _kind(r)",
                  "", ""]
        lines.append(f"class E{index}(Component):")
        lines.append("    def __init__(self, name, network, a, b, u, v, total=None, second=None, kind=None):")
        lines.append("        self.setup()")
        lines.append("")
        lines.append("    def evaluate_states(self):")
        lines += [f"        {line}" for line in setup]
        lines.append(f"        r = {expression}")
        lines.append("        if isinstance(r, np.ndarray):")
        lines.append("            self.total.value = float(np.sum(r))")
        lines.append("            self.second.value = float(r[1])")
        lines.append("        else:")
        lines.append("            self.total.value = float(r)")
        lines.append("            self.second.value = float(r)")
        lines.append("        self.kind.value = _kind(r)")
        lines += ["", ""]
    path.write_text("\n".join(lines))


class Clock(Component):
    def __init__(self, name, network, t, t_dot=None):
        self.setup()

    def evaluate_states(self):
        self.t_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.t, self.t_dot)]


def arrays(a, b):
    return np.array([a, b, 0.25, -1.5]), np.array([b, 0.7, a, 2.0])


def exact(expression, a, b):
    """Whether the values are ones the arrays of whole numbers hold as NumPy does: up to 2**53."""
    if not re.search(r"(?<![\w.])[nk](?![\w(])", expression):
        return True
    return all(math.isfinite(value) and abs(value) < 2.0**52 for value in (a, b))


def same(r, c, zeros):
    return (r == c and (zeros or math.copysign(1.0, r) == math.copysign(1.0, c))) or (r != r and c != c)


def left_for_python(solver):
    found = solver._cache().__dict__.get("_plain_steps")
    special = getattr(found[1] if found else None, "special", None)
    return sum(special.leaves.values()) if special is not None else 0


# The kind of a number that is one thing on one path and another on the other is the wider
# of the two on compiled code: 1 and 2.5 are both floats there. The numbers are the same.
EITHER = (" if ", " and ", " or ", "min(", "max(")
# Functions NumPy and the C library each work out their own way, to the last bit but one.
ROUNDED = ("np.", "math.", "**", "pow(")


def run(expressions, pairs, folder):
    path = folder / "arithmetic_cases.py"
    write(path, expressions)
    sys.path.insert(0, str(folder))
    try:
        sys.modules.pop("arithmetic_cases", None)
        model = importlib.import_module("arithmetic_cases")
    finally:
        sys.path.remove(str(folder))
    numbers, kinds, python, compared = [], [], [], 0
    for index, expression in enumerate(expressions):
        network = Network("Arithmetic")
        a, b = State(2.1), State(0.7)
        first = arrays(2.1, 0.7)
        u, v = State(first[0]), State(first[1])
        Clock("Clock", network, t=State(0.0))
        part = getattr(model, f"E{index}")(f"E{index}", network, a=a, b=b, u=u, v=v)
        solver = Transient(network)
        start, gone = None, 0
        rounded = any(word in expression for word in ROUNDED)
        # The least of zeros of both signs is either of them, also in NumPy.
        zeros = ".min()" in expression or ".max()" in expression or "np.min(" in expression or "np.max(" in expression
        for va, vb in pairs:
            if ("**" in expression or "pow(" in expression) and not (abs(va) <= 100 and abs(vb) <= 100):
                # Python itself would work for ever on a whole number of 1e300 digits.
                continue
            if not exact(expression, va, vb):
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    value = getattr(model, f"f{index}")(va, vb, *arrays(va, vb))
            except Exception:
                continue
            if start is not None:
                network.restore(start)
            a.value, b.value = va, vb
            u.value, v.value = arrays(va, vb)
            if start is None:
                start = network.snapshot()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                solver.solve(dt=1.0, t_final=1.0, history="tracked", verbose=False)
            entry = solver._cache().__dict__.get("_compiled_transient")
            program = entry[1] if entry is not None else None
            if program is None or program.python_steps:
                python.append(expression)
                break
            count = left_for_python(solver)
            if count > gone:
                # The code left at these values and Python took the step: nothing to compare.
                gone = count
                continue
            compared += 1
            got = (float(part.total.value), float(part.second.value), float(part.kind.value))
            if not all(same(r, c, zeros) or (rounded and r == r and c == c and abs(r - c) <= 4e-16 * abs(r))
                       for r, c in zip(value[:2], got[:2])):
                numbers.append((expression, (va, vb), value, got))
            elif value[2] != got[2] and not any(word in expression for word in EITHER):
                kinds.append((expression, (va, vb), value[2], got[2]))
    return numbers, kinds, python, compared


def check(expressions, pairs, folder):
    with np.errstate(all="ignore"):
        numbers, kinds, python, compared = run(expressions, pairs, folder)
    assert not numbers, f"{len(numbers)} numbers differ, the first: {numbers[0]}"
    assert not kinds, f"{len(kinds)} kinds of number differ, the first: {kinds[0]}"
    # Most of it runs on compiled code, and was compared there.
    assert len(python) <= 0.1 * len(expressions)
    assert compared >= 5 * len(expressions)
    return python


def test_a_tenth_of_the_expressions_at_a_sixth_of_the_values(tmp_path):
    expressions = every_expression()
    # Every expression that was wrong once, and every tenth of the others.
    once = ["m + p", "g + h", "p + g", "~m", "abs(p)", "i // g", "np.tanh(q)", "np.dot(w, w)", "pow(a, 0.5)",
            "m / a", "a // b", "u // 0.7" if "u // 0.7" in expressions else "u // a", "np.isclose(a, np.inf)",
            "math.isclose(a, math.inf)", "np.searchsorted(np.array([-1.0, 0.0, 0.5, 2.0]), a)", "bool(g)", "+q",
            "math.hypot(x, 0.5)", "[a, b][i % 2]", "np.round(j)", "h ** i", "n - k", "i // j", "i % j", "-i // 2",
            "sum([a, b, a])", "sum([a, b, 1e16, -1e16])", "sum([a, i, b, a])", "sum([a, b, x, a, b])"]
    chosen = list(dict.fromkeys([e for e in once if e in expressions] + expressions[::10]))
    check(chosen, PAIRS[::6], tmp_path)


@pytest.mark.slow
@pytest.mark.parametrize("part", range(8))
def test_every_expression_at_every_value(tmp_path, part):
    check(every_expression()[part::8], PAIRS, tmp_path)
