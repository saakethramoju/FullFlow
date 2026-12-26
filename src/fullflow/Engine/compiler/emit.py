"""Machine code for numbers and fixed-shape arrays.

Every runtime number may carry a tangent: its derivative along ``width``
directions at once, held as one vector. Arithmetic follows Python's rules,
including the errors Python raises, which end the evaluation with a status.
"""

from __future__ import annotations

import enum
import math
import operator

import numpy as np

from llvmlite import ir

from . import jit

# Operations a processor gives exactly: the same result however the code is built.
_EXACT = frozenset(("sqrt", "fabs", "floor", "ceil", "trunc", "roundeven", "copysign", "minnum", "maxnum"))
# Functions LLVM also has as its own; used where the C library's cannot be found.
_INTRINSICS = frozenset(("exp", "log", "sin", "cos", "pow", "log10", "log2", "exp2"))

D = ir.DoubleType()
I64 = ir.IntType(64)
I32 = ir.IntType(32)
I8 = ir.IntType(8)
I1 = ir.IntType(1)
DP = D.as_pointer()

# Arrays with at most this many elements are expanded into straight code.
UNROLL = 16
# Local arrays larger than this many numbers live in static storage instead of on the stack.
_STACK_DOUBLES = 8192


class Unsupported(Exception):
    """A construct the compiler does not cover; the code runs in Python instead."""


class Scalar:
    """A runtime number: kind 'f' (float), 'i' (int) or 'b' (bool).

    ``numpy`` says whether it is one of NumPy's numbers, which divide by zero without an
    error and whose truth values add as "or". It is None for a truth value that is NumPy's
    on one path of the code and Python's on another: arithmetic that differs between the
    two is not compiled for it.

    ``within`` is (low, high) for an integer known to stay in ``low <= value < high``,
    as the counter of a loop does inside its body; None when nothing is known.

    ``mixed`` holds the kinds the number may be in Python where the way the code took
    decides it, as a whole number on one side of a test and a float on the other. The
    code holds it as the widest of them, which gives the same numbers. What Python does
    differently for each kind, as ``isinstance`` answers, is not compiled for it. None
    for a number that is of its ``kind`` on every way.
    """

    __slots__ = ("kind", "value", "tangent", "numpy", "within", "mixed")

    def __init__(self, kind, value, tangent=None, numpy=False):
        self.kind = kind
        self.value = value
        self.tangent = tangent
        self.numpy = numpy
        self.within = None
        self.mixed = None

    def __repr__(self):
        return f"Scalar({self.kind}{', np' if self.numpy else ''})"


class Chosen:
    """One of a few known values, where only the code that runs knows which.

    A test on a value of the solve that gives one text or another leaves such a
    value: ``which`` is a whole number of the solve, the place in ``options`` of
    the value it stands for. Nothing can be done with it as it is. Whatever the
    code asks of it, the reader asks of each option in turn, on a way of its own,
    and joins what they give; see ``Reader.each``. Used as a value of Python it
    stops the reading, so that nothing takes it for the object it is not.
    """

    __slots__ = ("which", "options")

    def __init__(self, which, options):
        self.which = which
        self.options = options

    def __repr__(self):
        return f"Chosen({', '.join(map(repr, self.options))})"

    def _taken_as_a_value(self, *arguments, **named):
        raise Unsupported("a value that is one of several, which the code that runs decides, used as it is")

    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = __hash__ = __bool__ = _taken_as_a_value
    __len__ = __iter__ = __contains__ = __getitem__ = __call__ = _taken_as_a_value
    __str__ = __format__ = __bytes__ = __int__ = __float__ = __index__ = _taken_as_a_value
    __add__ = __radd__ = __mul__ = __rmul__ = __mod__ = __rmod__ = _taken_as_a_value


def nameable(value) -> bool:
    """Whether a known value can be one of the options of a ``Chosen``: a text, a number, None or a member of an Enum."""
    return type(value) in (str, bytes, bool, int, float, type(None)) or isinstance(value, enum.Enum)


def _same_option(first, second) -> bool:
    """Whether two known values are one option: equal, of one type, and for floats of one sign."""
    if type(first) is not type(second):
        return False
    if type(first) is float:
        # A value that is not a number is told from another such value by which object it is.
        return first is second or (first == second and math.copysign(1.0, first) == math.copysign(1.0, second))
    return first is second or first == second


def same_options(first, second) -> bool:
    return len(first) == len(second) and all(_same_option(a, b) for a, b in zip(first, second))


def _place(option, options):
    """Where ``option`` is among ``options``, or None; an equal value of another type is another option."""
    for place, other in enumerate(options):
        if _same_option(other, option):
            return place
    return None


def _options(values):
    """The options of a value that is one of ``values`` on each path, or None where that is not such a value."""
    options = []
    for value in values:
        if isinstance(value, Plan):
            if value.kind != "chosen":
                return None
            found = value.options
        elif isinstance(value, Chosen):
            found = value.options
        elif nameable(value):
            found = (value,)
        else:
            return None
        for option in found:
            if _place(option, options) is None:
                options.append(option)
    return tuple(options)


class Array:
    """A runtime array of fixed shape in contiguous C order.

    Elements are stored as doubles whatever ``dtype`` says ('f', 'i' or 'b').
    ``tangent`` points to ``size * width`` doubles, or is None for a constant.
    """

    __slots__ = ("dtype", "shape", "pointer", "tangent", "readonly")

    def __init__(self, dtype, shape, pointer, tangent=None, readonly=False):
        self.dtype = dtype
        self.shape = tuple(int(n) for n in shape)
        self.pointer = pointer
        self.tangent = tangent
        self.readonly = readonly

    @property
    def size(self):
        return math.prod(self.shape)

    @property
    def ndim(self):
        return len(self.shape)

    def __repr__(self):
        return f"Array({self.dtype}, {self.shape})"


class Table:
    """Numbers at a place, and of a length, that are known only when the code runs.

    ``pointer`` is where they lie. ``columns`` is the length of a row, as a 64-bit value, for
    numbers that are found by row and column, and None for a plain run of them. ``dtype`` is
    'f' for doubles and 'i' for whole numbers held in 64 bits. No index is checked: only the
    solver's own step code reads such tables, by the lengths it is told. See ``kernel``.
    """

    __slots__ = ("dtype", "pointer", "columns")

    def __init__(self, dtype, pointer, columns=None):
        self.dtype = dtype
        self.pointer = pointer
        self.columns = columns

    def __repr__(self):
        return f"Table({self.dtype}{', by rows' if self.columns is not None else ''})"


class Record:
    """What code that knows no model is told of one when it runs: numbers and tables, by name.

    ``base`` is where its cells start among those the code is given, a number or a 64-bit
    value. ``found`` holds what was read of it so far, and ``fields`` says what lies where.
    """

    __slots__ = ("fields", "base", "found", "owner")

    def __init__(self, fields, base, owner=None):
        self.fields = fields
        self.base = base
        self.found = {}
        self.owner = owner

    def __repr__(self):
        return "Record()"


class Callee:
    """Another compiled function that the code calls by ``name``, wherever it lies when the code runs."""

    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name


_ORDER = {"eq": operator.eq, "ne": operator.ne, "lt": operator.lt, "le": operator.le,
          "gt": operator.gt, "ge": operator.ge}
_SIGNS = {"==": "eq", "!=": "ne", "<": "lt", "<=": "le", ">": "gt", ">=": "ge"}


def _number(value):
    """The number a constant of the double type holds, or None."""
    if isinstance(value, ir.Constant) and isinstance(value.type, ir.DoubleType) \
            and type(value.constant) in (float, int):
        return float(value.constant)
    return None


def _whole(value, bits=64):
    """The number a constant of an integer type ``bits`` wide holds, or None."""
    if isinstance(value, ir.Constant) and isinstance(value.type, ir.IntType) and value.type.width == bits \
            and type(value.constant) in (int, bool):
        return int(value.constant)
    return None


def _wrapped(number):
    """``number`` as 64 bits hold it."""
    return (number + 2**63) % 2**64 - 2**63


class _Builder(ir.IRBuilder):
    """Works out here what known numbers give, in place of writing code for it.

    A quick build runs the code as it is written, so what is left for an optimizer to work
    out would be worked out again on every call there. Each result is the one the processor
    gives for the same operation."""

    def fadd(self, lhs, rhs, *more, **named):
        x, y = _number(lhs), _number(rhs)
        if x is None or y is None:
            return super().fadd(lhs, rhs, *more, **named)
        return D(x + y)

    def fsub(self, lhs, rhs, *more, **named):
        x, y = _number(lhs), _number(rhs)
        if x is None or y is None:
            return super().fsub(lhs, rhs, *more, **named)
        return D(x - y)

    def fmul(self, lhs, rhs, *more, **named):
        x, y = _number(lhs), _number(rhs)
        if x is None or y is None:
            return super().fmul(lhs, rhs, *more, **named)
        return D(x * y)

    def fdiv(self, lhs, rhs, *more, **named):
        x, y = _number(lhs), _number(rhs)
        if x is None or y is None or y == 0.0:
            return super().fdiv(lhs, rhs, *more, **named)
        return D(x / y)

    def fneg(self, arg, *more, **named):
        x = _number(arg)
        if x is None:
            return super().fneg(arg, *more, **named)
        return D(-x)

    def sitofp(self, value, typ, *more, **named):
        n = _whole(value)
        if n is None or not isinstance(typ, ir.DoubleType):
            return super().sitofp(value, typ, *more, **named)
        return D(float(n))

    def uitofp(self, value, typ, *more, **named):
        n = _whole(value, 1)
        if n is None or not isinstance(typ, ir.DoubleType):
            return super().uitofp(value, typ, *more, **named)
        return D(float(n))

    def zext(self, value, typ, *more, **named):
        n = _whole(value, 1)
        if n is None or typ != I64:
            return super().zext(value, typ, *more, **named)
        return I64(n)

    @staticmethod
    def _compared(cmpop, lhs, rhs, unordered):
        x, y = _number(lhs), _number(rhs)
        if x is None or y is None:
            return None
        apart = x != x or y != y
        op = _SIGNS.get(cmpop) or cmpop
        if op in ("ord", "uno"):
            return I1(int(apart == (op == "uno")))
        if op[:1] in ("o", "u") and op[1:] in _ORDER:
            unordered, op = op[0] == "u", op[1:]
        if op not in _ORDER:
            return None
        return I1(int(unordered if apart else _ORDER[op](x, y)))

    def fcmp_ordered(self, cmpop, lhs, rhs, *more, **named):
        known = self._compared(cmpop, lhs, rhs, False)
        return super().fcmp_ordered(cmpop, lhs, rhs, *more, **named) if known is None else known

    def fcmp_unordered(self, cmpop, lhs, rhs, *more, **named):
        known = self._compared(cmpop, lhs, rhs, True)
        return super().fcmp_unordered(cmpop, lhs, rhs, *more, **named) if known is None else known

    def icmp_signed(self, cmpop, lhs, rhs, *more, **named):
        x, y = _whole(lhs), _whole(rhs)
        if x is None or y is None or cmpop not in _SIGNS:
            return super().icmp_signed(cmpop, lhs, rhs, *more, **named)
        return I1(int(_ORDER[_SIGNS[cmpop]](x, y)))

    def add(self, lhs, rhs, *more, **named):
        x, y = _whole(lhs), _whole(rhs)
        if x is None or y is None:
            return super().add(lhs, rhs, *more, **named)
        return I64(_wrapped(x + y))

    def sub(self, lhs, rhs, *more, **named):
        x, y = _whole(lhs), _whole(rhs)
        if x is None or y is None:
            return super().sub(lhs, rhs, *more, **named)
        return I64(_wrapped(x - y))

    def mul(self, lhs, rhs, *more, **named):
        x, y = _whole(lhs), _whole(rhs)
        if x is None or y is None:
            return super().mul(lhs, rhs, *more, **named)
        return I64(_wrapped(x * y))

    def and_(self, lhs, rhs, *more, **named):
        x, y = _whole(lhs, 1), _whole(rhs, 1)
        if x is None or y is None:
            return super().and_(lhs, rhs, *more, **named)
        return I1(x & y)

    def or_(self, lhs, rhs, *more, **named):
        x, y = _whole(lhs, 1), _whole(rhs, 1)
        if x is None or y is None:
            return super().or_(lhs, rhs, *more, **named)
        return I1(x | y)

    def xor(self, lhs, rhs, *more, **named):
        x, y = _whole(lhs, 1), _whole(rhs, 1)
        if x is None or y is None:
            return super().xor(lhs, rhs, *more, **named)
        return I1(x ^ y)

    def not_(self, value, *more, **named):
        x = _whole(value, 1)
        if x is None:
            return super().not_(value, *more, **named)
        return I1(1 - x)

    def select(self, cond, lhs, rhs, *more, **named):
        chosen = _whole(cond, 1)
        if chosen is None:
            return super().select(cond, lhs, rhs, *more, **named)
        return lhs if chosen else rhs


def _exactly(name, numbers):
    """What the processor's operation ``name`` gives for ``numbers``, or None to leave it to the code."""
    x = numbers[0]
    if name == "sqrt":
        return math.sqrt(x) if x >= 0.0 else None
    if name == "fabs":
        return abs(x)
    if name == "copysign":
        return math.copysign(x, numbers[1])
    if name in ("floor", "ceil", "trunc"):
        return float(getattr(np, name)(np.float64(x)))
    if name == "roundeven":
        return float(np.rint(np.float64(x)))
    return None


def scrap(instructions):
    """Take instructions that are not used again apart.

    Instructions and the blocks they are in refer to each other in circles, so only the
    garbage collector could free them, by looking through every one. Apart, each is freed
    as it is let go.
    """
    for instruction in instructions:
        instruction.operands = ()
        if hasattr(instruction, "incomings"):
            instruction.incomings = ()


ERRORS = {
    "ZeroDivisionError": 2, "ValueError": 3, "OverflowError": 4, "IndexError": 5,
    "error": 6, "loop": 7, "python": 8,
}


class Emitter:
    """Builds code into one function, with an exit block for errors."""

    def __init__(self, function, width=0, scratch=None):
        self.function = function
        self.module = function.module
        self.width = width
        self.vector = ir.VectorType(D, width) if width else None
        self.entry = function.append_basic_block("entry")
        self.body = function.append_basic_block("body")
        self.builder = _Builder(self.body)
        self._tree = {self.body: (0, ())}
        self.error_block = function.append_basic_block("error")
        with self.builder.goto_block(self.entry):
            self.error_status = self.builder.alloca(I32)
        self._constants = {}
        self.scratch = scratch
        self._loop_types = {}
        # Set for the solver's own step code, whose whole numbers are counts and places in its
        # own tables: far from what 64 bits hold, so their sums and products are not looked at.
        self.small = False

    # ---- Blocks and storage -------------------------------------------------
    def block(self, name=""):
        return self.function.append_basic_block(name)

    def alloca(self, type_, count=1):
        """Storage in the entry block, so it is allocated once per call."""
        with self.builder.goto_block(self.entry):
            if count == 1:
                return self.builder.alloca(type_)
            return self.builder.alloca(type_, size=count)

    def doubles(self, count):
        """Pointer to ``count`` doubles of local storage."""
        count = max(int(count), 1)
        if self.scratch is not None and count > 64:
            return self.scratch(self, count)
        if count > _STACK_DOUBLES:
            # Large arrays would overflow the stack; compiled functions never call themselves.
            storage = ir.GlobalVariable(self.module, ir.ArrayType(D, count),
                                        name=self.module.get_unique_name("storage"))
            storage.linkage = "internal"
            storage.initializer = ir.Constant(ir.ArrayType(D, count), None)
            with self.builder.goto_block(self.entry):
                return self.builder.bitcast(storage, DP)
        with self.builder.goto_block(self.entry):
            storage = self.builder.alloca(ir.ArrayType(D, count))
            return self.builder.bitcast(storage, DP)

    def finish(self, status_ok=0):
        """Close the function: entry falls into the body; errors return a status."""
        with self.builder.goto_block(self.entry):
            self.builder.branch(self.body)
        if not self.builder.block.is_terminated:
            self.builder.ret(I32(status_ok))
        with self.builder.goto_block(self.error_block):
            self.builder.ret(self.builder.load(self.error_status))
        # Paths abandoned after an error or a return end here.
        for block in self.function.blocks:
            if not block.is_terminated:
                with self.builder.goto_block(block):
                    self.builder.unreachable()

    def fail(self, condition, kind="error"):
        """Leave with an error status when ``condition`` (an i1) is true."""
        if isinstance(condition, ir.Constant) and condition.constant == 0:
            return
        go = self.block("fail")
        stay = self.block("ok")
        self.dominated_by(stay, self.builder.block)
        self.builder.cbranch(condition, go, stay)
        with self.builder.goto_block(go):
            self.builder.store(I32(ERRORS[kind]), self.error_status)
            self.builder.branch(self.error_block)
        self.builder.position_at_end(stay)

    def fail_now(self, kind="error"):
        self.fail(I1(1), kind)

    def fail_with(self, status):
        """Leave with ``status``, a 32-bit value, unless it is zero: what a function that was called stopped with."""
        go = self.block("fail")
        stay = self.block("ok")
        self.dominated_by(stay, self.builder.block)
        self.builder.cbranch(self.builder.icmp_signed("!=", status, I32(0)), go, stay)
        with self.builder.goto_block(go):
            self.builder.store(status, self.error_status)
            self.builder.branch(self.error_block)
        self.builder.position_at_end(stay)

    # ---- Dominance ----------------------------------------------------------
    # Each block records the block that dominates it, with jumps of 1, 2, 4, ...
    # blocks up the tree, so the compiler can tell when a value computed
    # earlier may be used again.
    def dominated_by(self, block, parent):
        """Record that ``parent`` dominates ``block``; None starts a separate tree."""
        tree = self._tree
        if parent is None or parent not in tree:
            tree[block] = (0, ())
            return
        jumps = [parent]
        while True:
            above = tree[jumps[-1]][1]
            if len(above) < len(jumps):
                break
            jumps.append(above[len(jumps) - 1])
        tree[block] = (tree[parent][0] + 1, tuple(jumps))

    def _lift(self, block, distance):
        tree = self._tree
        k = 0
        while distance:
            if distance & 1:
                block = tree[block][1][k]
            distance >>= 1
            k += 1
        return block

    def dominates(self, block, other=None):
        """True when ``block`` dominates ``other`` (the current block by default)."""
        other = self.builder.block if other is None else other
        if block is other:
            return True
        tree = self._tree
        if block not in tree or other not in tree:
            return False
        distance = tree[other][0] - tree[block][0]
        return distance > 0 and self._lift(other, distance) is block

    def common_dominator(self, blocks):
        """The nearest block that dominates all of ``blocks``, or None."""
        tree = self._tree
        found = blocks[0]
        for block in blocks[1:]:
            if found not in tree or block not in tree:
                return None
            a, b = found, block
            da, db = tree[a][0], tree[b][0]
            if da > db:
                a = self._lift(a, da - db)
            elif db > da:
                b = self._lift(b, db - da)
            while a is not b:
                ups_a, ups_b = tree[a][1], tree[b][1]
                if not ups_a:
                    return None
                # Take the longest jump that keeps the two apart, else one step.
                k = len(ups_a) - 1
                while k > 0 and ups_a[k] is ups_b[k]:
                    k -= 1
                a, b = ups_a[k], ups_b[k]
            found = a
        return found

    # ---- Declarations -------------------------------------------------------
    def intrinsic(self, name, types):
        return self.module.declare_intrinsic(name, types)

    def libm(self, name, count=1):
        existing = self.module.globals.get(name)
        if existing is not None:
            return existing
        return ir.Function(self.module, ir.FunctionType(D, [D] * count), name)

    def routine(self, symbol, count):
        """The C library's routine that ``jit.routine`` named ``symbol``."""
        existing = self.module.globals.get(symbol)
        if existing is not None:
            return existing
        function = ir.Function(self.module, ir.FunctionType(D, [D] * count), symbol)
        # It changes nothing and always returns, so a call nobody reads can go, two calls with
        # the same number are one, and a call can move out of a loop. llvmlite checks names
        # against a list of its own that lacks the last two.
        for attribute in ("nounwind", "readnone", "willreturn", "speculatable"):
            set.add(function.attributes, attribute)
        return function

    def call_math(self, name, *args):
        numbers = [_number(arg) for arg in args]
        known = None not in numbers
        if name in _EXACT:
            value = _exactly(name, numbers) if known else None
            if value is not None:
                return D(value)
            # Said in full: for an operation of two numbers the short form declares one.
            kind = ir.FunctionType(D, [D] * len(args))
            return self.builder.call(self.module.declare_intrinsic(f"llvm.{name}", [D], kind), list(args))
        symbol = jit.routine(name)
        if symbol is not None:
            if known:
                # Known numbers get their value here, from the routine the code would call.
                return D(jit.math_value(name, *numbers))
            return self.builder.call(self.routine(symbol, len(args)), list(args))
        if name in _INTRINSICS:
            return self.builder.call(self.intrinsic(f"llvm.{name}", [D]), list(args))
        return self.builder.call(self.libm(name, len(args)), list(args))

    # ---- Constants and conversion -------------------------------------------
    def zero_tangent(self):
        return ir.Constant(self.vector, [0.0] * self.width) if self.width else None

    def constant(self, value, numpy=False):
        if isinstance(value, bool):
            return Scalar("b", I1(int(value)))
        if isinstance(value, int):
            if not -2**63 <= value < 2**63:
                raise Unsupported("integer too large")
            return Scalar("i", I64(value), numpy=numpy)
        return Scalar("f", D(float(value)), numpy=numpy)

    def as_float(self, a):
        if a.kind == "f":
            return a
        b = self.builder
        if a.kind == "i":
            return Scalar("f", b.sitofp(a.value, D), numpy=a.numpy)
        return Scalar("f", b.uitofp(a.value, D), numpy=a.numpy)

    def as_int(self, a):
        b = self.builder
        if a.kind == "i":
            return a
        if a.kind == "b":
            return Scalar("i", b.zext(a.value, I64))
        # int(x) truncates; it raises for NaN or infinity. A whole number that 64 bits do not
        # hold is one Python can still work with.
        size = self.call_math("fabs", a.value)
        self.fail(b.or_(b.fcmp_unordered("uno", a.value, a.value), b.fcmp_ordered("oeq", size, D(math.inf))),
                  "ValueError")
        self.fail(b.fcmp_ordered("oge", size, D(9.2e18)), "python")
        return Scalar("i", b.fptosi(a.value, I64))

    def truth(self, a):
        """Python truth value as an i1."""
        b = self.builder
        if a.kind == "b":
            return a.value
        if a.kind == "i":
            return b.icmp_signed("!=", a.value, I64(0))
        return b.fcmp_unordered("une", a.value, D(0.0))

    def tangent(self, a):
        if not self.width or a.kind != "f":
            return None
        return a.tangent

    def splat(self, value):
        vector = ir.Constant(self.vector, ir.Undefined)
        vector = self.builder.insert_element(vector, value, I32(0))
        return self.builder.shuffle_vector(vector, ir.Constant(self.vector, ir.Undefined),
                                           ir.Constant(ir.VectorType(I32, self.width), [0] * self.width))

    def _scale(self, t, factor):
        """tangent * factor, with None meaning zero."""
        if t is None:
            return None
        b = self.builder
        product = b.fmul(t, self.splat(factor))
        # No change in, no change out, even where the slope is infinite (sqrt at 0).
        zero = self.zero_tangent()
        return b.select(b.fcmp_ordered("oeq", t, zero), zero, product)

    def _add_t(self, a, c):
        if a is None:
            return c
        if c is None:
            return a
        return self.builder.fadd(a, c)

    def _sub_t(self, a, c):
        if c is None:
            return a
        if a is None:
            return self.builder.fneg(c)
        return self.builder.fsub(a, c)

    def floats(self, a, c):
        numpy = a.numpy or c.numpy
        a, c = self.as_float(a), self.as_float(c)
        return a, c, numpy

    # ---- Arithmetic -----------------------------------------------------------
    def _checked(self, name, x, y):
        """``x + y``, ``x - y`` or ``x * y`` of whole numbers, as long as 64 bits hold the result.

        Python's whole numbers have no largest one. Where the result does not fit, the code
        leaves with an error, and Python works the evaluation out.
        """
        b = self.builder
        known, other = _whole(x), _whole(y)
        if known is not None and other is not None:
            exact = known + other if name == "add" else known - other if name == "sub" else known * other
            if -2**63 <= exact < 2**63:
                return I64(exact)
            self.fail_now("python")
            return I64(0)
        if self.small:
            return getattr(b, name)(x, y)
        found = getattr(b, f"s{name}_with_overflow")(x, y)
        self.fail(b.extract_value(found, 1), "python")
        return b.extract_value(found, 0)

    def _least(self, x, y=None):
        """Leave where ``x`` is the least whole number of 64 bits (and ``y`` is -1): its negative does not fit."""
        b = self.builder
        least = b.icmp_signed("==", x, I64(-2**63))
        self.fail(least if y is None else b.and_(least, b.icmp_signed("==", y, I64(-1))), "python")

    def add(self, a, c):
        b = self.builder
        if a.kind != "f" and c.kind != "f":
            x, y = self.as_int(a), self.as_int(c)
            return Scalar("i", self._checked("add", x.value, y.value), numpy=a.numpy or c.numpy)
        a, c, numpy = self.floats(a, c)
        return Scalar("f", b.fadd(a.value, c.value), self._add_t(self.tangent(a), self.tangent(c)), numpy)

    def sub(self, a, c):
        b = self.builder
        if a.kind != "f" and c.kind != "f":
            x, y = self.as_int(a), self.as_int(c)
            return Scalar("i", self._checked("sub", x.value, y.value), numpy=a.numpy or c.numpy)
        a, c, numpy = self.floats(a, c)
        return Scalar("f", b.fsub(a.value, c.value), self._sub_t(self.tangent(a), self.tangent(c)), numpy)

    def mul(self, a, c):
        b = self.builder
        if a.kind != "f" and c.kind != "f":
            x, y = self.as_int(a), self.as_int(c)
            return Scalar("i", self._checked("mul", x.value, y.value), numpy=a.numpy or c.numpy)
        a, c, numpy = self.floats(a, c)
        t = self._add_t(self._scale(self.tangent(a), c.value), self._scale(self.tangent(c), a.value))
        return Scalar("f", b.fmul(a.value, c.value), t, numpy)

    def div(self, a, c):
        b = self.builder
        a, c, numpy = self.floats(a, c)
        if not numpy:
            self.fail(b.fcmp_ordered("oeq", c.value, D(0.0)), "ZeroDivisionError")
        value = b.fdiv(a.value, c.value)
        t = self._sub_t(self.tangent(a), self._scale(self.tangent(c), value))
        if t is not None:
            t = b.fdiv(t, self.splat(c.value))
        return Scalar("f", value, t, numpy)

    def floordiv(self, a, c):
        b = self.builder
        if a.kind != "f" and c.kind != "f":
            x, y = self.as_int(a).value, self.as_int(c).value
            self.fail(b.icmp_signed("==", y, I64(0)), "ZeroDivisionError")
            self._least(x, y)
            q = b.sdiv(x, y)
            r = b.srem(x, y)
            adjust = b.and_(b.icmp_signed("!=", r, I64(0)),
                            b.icmp_signed("!=", b.icmp_signed("<", r, I64(0)), b.icmp_signed("<", y, I64(0))))
            return Scalar("i", b.select(adjust, b.sub(q, I64(1)), q), numpy=a.numpy or c.numpy)
        a, c, numpy = self.floats(a, c)
        if not numpy:
            self.fail(b.fcmp_ordered("oeq", c.value, D(0.0)), "ZeroDivisionError")
        # As Python's and NumPy's own code has it, step for step: the quotient of what is left
        # when the remainder is taken away, one less where the remainder changes sign, and
        # then the whole number next to it, since that quotient can fall just short of one.
        x, y = a.value, c.value
        remainder = b.frem(x, y)
        quotient = b.fdiv(b.fsub(x, remainder), y)
        adjust = b.and_(b.fcmp_unordered("une", remainder, D(0.0)),
                        b.xor(b.fcmp_ordered("olt", y, D(0.0)), b.fcmp_ordered("olt", remainder, D(0.0))))
        quotient = b.select(adjust, b.fsub(quotient, D(1.0)), quotient)
        whole = self.call_math("floor", quotient)
        whole = b.select(b.fcmp_ordered("ogt", b.fsub(quotient, whole), D(0.5)), b.fadd(whole, D(1.0)), whole)
        # A quotient of zero has the sign of the true quotient.
        value = b.select(b.fcmp_unordered("une", quotient, D(0.0)), whole,
                         self.call_math("copysign", D(0.0), b.fdiv(x, y)))
        if numpy:
            # NumPy gives the plain quotient where the divisor is zero: infinite, or not a number.
            value = b.select(b.fcmp_ordered("oeq", y, D(0.0)), b.fdiv(x, y), value)
        return Scalar("f", value, None, numpy)

    def mod(self, a, c):
        b = self.builder
        if a.kind != "f" and c.kind != "f":
            x, y = self.as_int(a).value, self.as_int(c).value
            self.fail(b.icmp_signed("==", y, I64(0)), "ZeroDivisionError")
            self._least(x, y)
            r = b.srem(x, y)
            adjust = b.and_(b.icmp_signed("!=", r, I64(0)),
                            b.icmp_signed("!=", b.icmp_signed("<", r, I64(0)), b.icmp_signed("<", y, I64(0))))
            return Scalar("i", b.select(adjust, b.add(r, y), r), numpy=a.numpy or c.numpy)
        a, c, numpy = self.floats(a, c)
        if not numpy:
            self.fail(b.fcmp_ordered("oeq", c.value, D(0.0)), "ZeroDivisionError")
        r = b.frem(a.value, c.value)
        # Python's remainder takes the sign of the divisor.
        adjust = b.and_(b.fcmp_ordered("one", r, D(0.0)),
                        b.xor(b.fcmp_ordered("olt", r, D(0.0)), b.fcmp_ordered("olt", c.value, D(0.0))))
        value = b.select(adjust, b.fadd(r, c.value), r)
        zero = b.fcmp_ordered("oeq", r, D(0.0))
        value = b.select(zero, self.call_math("copysign", D(0.0), c.value), value)
        return Scalar("f", value, self.tangent(a), numpy)

    def neg(self, a):
        b = self.builder
        if a.kind != "f":
            x = self.as_int(a).value
            self._least(x)
            return Scalar("i", b.neg(x), numpy=a.numpy)
        t = self.tangent(a)
        return Scalar("f", b.fneg(a.value), None if t is None else b.fneg(t), a.numpy)

    def pow(self, a, c, constant_exponent=None):
        b = self.builder
        if a.kind != "f" and c.kind != "f" and constant_exponent is not None and constant_exponent >= 0:
            # Small integer powers of integers stay integers.
            result = self.constant(1)
            base = self.as_int(a)
            for _ in range(int(constant_exponent)):
                result = self.mul(result, base)
            return Scalar("i", result.value, numpy=bool(a.numpy or c.numpy))
        a, c, numpy = self.floats(a, c)
        x, y = a.value, c.value
        if constant_exponent is None:
            # A known exponent that reached here as a value, as for each number of an array.
            constant_exponent = _number(y)
        if constant_exponent == 2:
            value = b.fmul(x, x)
        elif constant_exponent == 1:
            value = x
        elif constant_exponent == 0.5 and not numpy:
            # The root, and zero for a negative zero, as the power gives it.
            value = b.fadd(self.call_math("sqrt", x), D(0.0))
            self.fail(b.fcmp_ordered("olt", x, D(0.0)), "ValueError")
        else:
            value = self.call_math("pow", x, y)
            if not numpy:
                # Python raises for a negative base with a fractional exponent,
                # for zero to a negative power, and on overflow.
                fractional = b.fcmp_ordered("one", self.call_math("floor", y), y)
                self.fail(b.and_(b.fcmp_ordered("olt", x, D(0.0)), fractional), "ValueError")
                self.fail(b.and_(b.fcmp_ordered("oeq", x, D(0.0)), b.fcmp_ordered("olt", y, D(0.0))),
                          "ZeroDivisionError")
                finite_inputs = b.and_(self._finite(x), self._finite(y))
                self.fail(b.and_(finite_inputs, b.not_(self._finite(value))), "OverflowError")
        ta, tc = self.tangent(a), self.tangent(c)
        t = None
        if ta is not None:
            if constant_exponent == 2:
                t = self._scale(ta, b.fmul(D(2.0), x))
            elif constant_exponent == 1:
                t = ta
            else:
                # d(x**y)/dx = y * x**(y-1), written to stay finite at x = 0 for y >= 1.
                slope = b.fmul(y, self.call_math("pow", x, b.fsub(y, D(1.0))))
                t = self._scale(ta, slope)
        if tc is not None:
            positive = b.fcmp_ordered("ogt", x, D(0.0))
            logx = self.call_math("log", b.select(positive, x, D(1.0)))
            t = self._add_t(t, self._scale(tc, b.select(positive, b.fmul(value, logx), D(0.0))))
        return Scalar("f", value, t, numpy)

    def _finite(self, x):
        b = self.builder
        return b.fcmp_ordered("olt", self.call_math("fabs", x), D(math.inf))

    # ---- Comparison and selection ---------------------------------------------
    def compare(self, op, a, c):
        b = self.builder
        if a.kind != "f" and c.kind != "f":
            x, y = self.as_int(a).value, self.as_int(c).value
            return Scalar("b", b.icmp_signed(op, x, y))
        a, c, _ = self.floats(a, c)
        if op == "!=":
            return Scalar("b", b.fcmp_unordered("!=", a.value, c.value))
        return Scalar("b", b.fcmp_ordered(op, a.value, c.value))

    def select(self, condition, a, c):
        """``a if condition else c`` for two numbers of any kind."""
        b = self.builder
        # One of NumPy's numbers only where both are: see ``merge_plan``.
        if a.numpy == c.numpy:
            numpy = a.numpy
        else:
            numpy = None if a.kind == "b" and c.kind == "b" else False
        if a.kind == c.kind and a.kind != "f":
            return Scalar(a.kind, b.select(condition, a.value, c.value), numpy=numpy)
        a, c, _ = self.floats(a, c)
        ta, tc = self.tangent(a), self.tangent(c)
        t = None
        if ta is not None or tc is not None:
            ta = ta if ta is not None else self.zero_tangent()
            tc = tc if tc is not None else self.zero_tangent()
            t = b.select(condition, ta, tc)
        return Scalar("f", b.select(condition, a.value, c.value), t, numpy)

    def logical_not(self, a):
        return Scalar("b", self.builder.not_(self.truth(a)))

    # ---- Functions of one or two numbers -------------------------------------
    def unary(self, name, a, numpy=False):
        """Math function ``name`` with Python's errors unless ``numpy``."""
        b = self.builder
        numpy = numpy or a.numpy
        a = self.as_float(a)
        x = a.value
        t = self.tangent(a)
        check = not numpy
        if name == "sqrt":
            v = self.call_math("sqrt", x)
            if check:
                self.fail(b.fcmp_ordered("olt", x, D(0.0)), "ValueError")
            d = None if t is None else b.fdiv(D(0.5), v)
        elif name == "exp":
            v = self.call_math("exp", x)
            if check:
                self.fail(b.and_(self._finite(x), b.not_(self._finite(v))), "OverflowError")
            d = v
        elif name == "expm1":
            v = self.call_math("expm1", x)
            if check:
                self.fail(b.and_(self._finite(x), b.not_(self._finite(v))), "OverflowError")
            d = None if t is None else b.fadd(v, D(1.0))
        elif name in ("log", "log10", "log2", "log1p"):
            v = self.call_math(name, x)
            limit = D(-1.0) if name == "log1p" else D(0.0)
            if check:
                self.fail(b.fcmp_unordered("ule", x, limit) if name != "log1p" else
                          b.fcmp_ordered("ole", x, limit), "ValueError")
            if t is None:
                d = None
            else:
                base = b.fadd(x, D(1.0)) if name == "log1p" else x
                factor = {"log": 1.0, "log1p": 1.0, "log10": 1.0 / math.log(10.0), "log2": 1.0 / math.log(2.0)}[name]
                d = b.fdiv(D(factor), base)
        elif name == "sin":
            v = self.call_math("sin", x)
            if check:
                self.fail(b.fcmp_ordered("oeq", self.call_math("fabs", x), D(math.inf)), "ValueError")
            d = None if t is None else self.call_math("cos", x)
        elif name == "cos":
            v = self.call_math("cos", x)
            if check:
                self.fail(b.fcmp_ordered("oeq", self.call_math("fabs", x), D(math.inf)), "ValueError")
            d = None if t is None else b.fneg(self.call_math("sin", x))
        elif name == "tan":
            v = self.call_math("tan", x)
            if check:
                self.fail(b.fcmp_ordered("oeq", self.call_math("fabs", x), D(math.inf)), "ValueError")
            d = None if t is None else b.fadd(D(1.0), b.fmul(v, v))
        elif name in ("asin", "acos"):
            v = self.call_math(name, x)
            if check:
                self.fail(b.fcmp_ordered("ogt", self.call_math("fabs", x), D(1.0)), "ValueError")
            if t is None:
                d = None
            else:
                root = self.call_math("sqrt", b.fsub(D(1.0), b.fmul(x, x)))
                d = b.fdiv(D(1.0 if name == "asin" else -1.0), root)
        elif name == "atan":
            v = self.call_math("atan", x)
            d = None if t is None else b.fdiv(D(1.0), b.fadd(D(1.0), b.fmul(x, x)))
        elif name == "sinh":
            v = self.call_math("sinh", x)
            if check:
                self.fail(b.and_(self._finite(x), b.not_(self._finite(v))), "OverflowError")
            d = None if t is None else self.call_math("cosh", x)
        elif name == "cosh":
            v = self.call_math("cosh", x)
            if check:
                self.fail(b.and_(self._finite(x), b.not_(self._finite(v))), "OverflowError")
            d = None if t is None else self.call_math("sinh", x)
        elif name == "tanh":
            v = self.call_math("tanh", x)
            d = None if t is None else b.fsub(D(1.0), b.fmul(v, v))
        elif name == "asinh":
            v = self.call_math("asinh", x)
            d = None if t is None else b.fdiv(D(1.0), self.call_math("sqrt", b.fadd(b.fmul(x, x), D(1.0))))
        elif name == "acosh":
            v = self.call_math("acosh", x)
            if check:
                self.fail(b.fcmp_ordered("olt", x, D(1.0)), "ValueError")
            d = None if t is None else b.fdiv(D(1.0), self.call_math("sqrt", b.fsub(b.fmul(x, x), D(1.0))))
        elif name == "atanh":
            v = self.call_math("atanh", x)
            if check:
                self.fail(b.fcmp_ordered("oge", self.call_math("fabs", x), D(1.0)), "ValueError")
            d = None if t is None else b.fdiv(D(1.0), b.fsub(D(1.0), b.fmul(x, x)))
        elif name == "erf":
            v = self.call_math("erf", x)
            d = None if t is None else b.fmul(D(2.0 / math.sqrt(math.pi)), self.call_math("exp", b.fneg(b.fmul(x, x))))
        elif name == "erfc":
            v = self.call_math("erfc", x)
            d = None if t is None else b.fmul(D(-2.0 / math.sqrt(math.pi)), self.call_math("exp", b.fneg(b.fmul(x, x))))
        elif name == "fabs":
            v = self.call_math("fabs", x)
            d = None if t is None else b.select(b.fcmp_ordered("olt", x, D(0.0)), D(-1.0), D(1.0))
        elif name == "degrees":
            v = b.fmul(x, D(180.0 / math.pi))
            d = D(180.0 / math.pi)
        elif name == "radians":
            v = b.fmul(x, D(math.pi / 180.0))
            d = D(math.pi / 180.0)
        elif name in ("floor", "ceil", "trunc", "roundeven"):
            v = self.call_math(name, x)
            d = None
        elif name == "sign":
            v = b.select(b.fcmp_ordered("ogt", x, D(0.0)), D(1.0),
                         b.select(b.fcmp_ordered("olt", x, D(0.0)), D(-1.0),
                                  b.select(b.fcmp_ordered("oeq", x, D(0.0)), D(0.0), x)))
            d = None
        elif name == "cbrt":
            v = self.call_math("cbrt", x)
            d = None if t is None else b.fdiv(D(1.0), b.fmul(D(3.0), b.fmul(v, v)))
        else:
            raise Unsupported(f"math function {name}")
        tangent = None if (t is None or d is None) else self._scale(t, d)
        return Scalar("f", v, tangent, numpy)

    def atan2(self, y, x, numpy=False):
        b = self.builder
        numpy = numpy or y.numpy or x.numpy
        y, x = self.as_float(y), self.as_float(x)
        v = self.call_math("atan2", y.value, x.value)
        ty, tx = self.tangent(y), self.tangent(x)
        t = None
        if ty is not None or tx is not None:
            r2 = b.fadd(b.fmul(x.value, x.value), b.fmul(y.value, y.value))
            safe = b.select(b.fcmp_ordered("oeq", r2, D(0.0)), D(1.0), r2)
            t = self._sub_t(self._scale(ty, b.fdiv(x.value, safe)), self._scale(tx, b.fdiv(y.value, safe)))
        return Scalar("f", v, t, numpy)

    def hypot(self, x, y, numpy=False):
        b = self.builder
        numpy = numpy or x.numpy or y.numpy
        x, y = self.as_float(x), self.as_float(y)
        v = self.call_math("hypot", x.value, y.value)
        tx, ty = self.tangent(x), self.tangent(y)
        t = None
        if tx is not None or ty is not None:
            safe = b.select(b.fcmp_ordered("oeq", v, D(0.0)), D(1.0), v)
            t = self._add_t(self._scale(tx, b.fdiv(x.value, safe)), self._scale(ty, b.fdiv(y.value, safe)))
        return Scalar("f", v, t, numpy)

    def copysign(self, x, y, numpy=False):
        b = self.builder
        x, y = self.as_float(x), self.as_float(y)
        v = self.call_math("copysign", x.value, y.value)
        t = self.tangent(x)
        if t is not None:
            same = b.fcmp_ordered("oeq", v, x.value)
            t = self._scale(t, b.select(same, D(1.0), D(-1.0)))
        return Scalar("f", v, t, numpy or x.numpy or y.numpy)

    def fmod(self, x, y, numpy=False):
        b = self.builder
        x, y = self.as_float(x), self.as_float(y)
        if not numpy:
            self.fail(b.fcmp_ordered("oeq", y.value, D(0.0)), "ValueError")
        return Scalar("f", b.frem(x.value, y.value), self.tangent(x), numpy or x.numpy or y.numpy)

    def python_max(self, a, c):
        """``max(a, c)``: the first argument unless the second is larger."""
        return self.select(self.compare(">", c, a).value, c, a)

    def python_min(self, a, c):
        return self.select(self.compare("<", c, a).value, c, a)

    def _integer_extreme(self, a, c, op):
        """max or min of two integers (or booleans), keeping the integer kind."""
        b = self.builder
        if a.kind == "b" and c.kind == "b":
            value = b.or_(a.value, c.value) if op == ">=" else b.and_(a.value, c.value)
            return Scalar("b", value, numpy=True)
        a, c = self.as_int(a), self.as_int(c)
        result = self.select(b.icmp_signed(op, a.value, c.value), a, c)
        result.numpy = True
        return result

    def numpy_maximum(self, a, c):
        """``np.maximum``: NaN wins."""
        if a.kind != "f" and c.kind != "f":
            return self._integer_extreme(a, c, ">=")
        b = self.builder
        a, c, _ = self.floats(a, c)
        isnan = b.fcmp_unordered("uno", a.value, a.value)
        pick = b.or_(isnan, b.fcmp_ordered("oge", a.value, c.value))
        result = self.select(pick, a, c)
        result.numpy = True
        return result

    def numpy_minimum(self, a, c):
        if a.kind != "f" and c.kind != "f":
            return self._integer_extreme(a, c, "<=")
        b = self.builder
        a, c, _ = self.floats(a, c)
        isnan = b.fcmp_unordered("uno", a.value, a.value)
        pick = b.or_(isnan, b.fcmp_ordered("ole", a.value, c.value))
        result = self.select(pick, a, c)
        result.numpy = True
        return result

    def isnan(self, a):
        if a.kind != "f":
            return Scalar("b", I1(0))
        return Scalar("b", self.builder.fcmp_unordered("uno", a.value, a.value))

    def isinf(self, a):
        if a.kind != "f":
            return Scalar("b", I1(0))
        return Scalar("b", self.builder.fcmp_ordered("oeq", self.call_math("fabs", a.value), D(math.inf)))

    def isfinite(self, a):
        if a.kind != "f":
            return Scalar("b", I1(1))
        return Scalar("b", self._finite(a.value))

    # ---- Memory ----------------------------------------------------------------
    def element_pointer(self, pointer, index):
        return self.builder.gep(pointer, [index if isinstance(index, ir.Value) else I64(index)])

    def load(self, array, index):
        """Element ``index`` (flat, int or i64) of an array as a Scalar."""
        b = self.builder
        value = b.load(self.element_pointer(array.pointer, index))
        t = None
        if self.width and array.tangent is not None and array.dtype == "f":
            t = self.load_tangent(array.tangent, index)
        if array.dtype == "f":
            return Scalar("f", value, t, numpy=True)
        if array.dtype == "i":
            return Scalar("i", b.fptosi(value, I64), numpy=True)
        return Scalar("b", b.fcmp_unordered("une", value, D(0.0)), numpy=True)

    def load_tangent(self, pointer, index):
        b = self.builder
        offset = b.mul(index, I64(self.width)) if isinstance(index, ir.Value) else I64(index * self.width)
        address = b.bitcast(b.gep(pointer, [offset]), self.vector.as_pointer())
        return b.load(address, align=8)

    def store_tangent(self, pointer, index, tangent):
        b = self.builder
        offset = b.mul(index, I64(self.width)) if isinstance(index, ir.Value) else I64(index * self.width)
        address = b.bitcast(b.gep(pointer, [offset]), self.vector.as_pointer())
        b.store(tangent if tangent is not None else self.zero_tangent(), address, align=8)

    def store(self, array, index, scalar):
        b = self.builder
        if array.dtype == "f":
            value = self.as_float(scalar).value
        elif array.dtype == "i":
            whole = self.as_int(scalar).value
            # Arrays hold their whole numbers as floats, which are exact up to 2**53. Beyond
            # that the code leaves, and Python works the evaluation out.
            self.fail(b.icmp_unsigned(">", b.add(whole, I64(2**53)), I64(2**54)), "python")
            value = b.sitofp(whole, D)
        else:
            value = b.uitofp(self.truth(scalar), D)
        b.store(value, self.element_pointer(array.pointer, index))
        if self.width and array.tangent is not None:
            self.store_tangent(array.tangent, index, self.tangent(self.as_float(scalar)) if array.dtype == "f" else None)

    def _place(self, table, index):
        """Where item ``index`` of a ``Table`` lies: a whole number, or (row, column)."""
        b = self.builder

        def whole(item):
            if isinstance(item, Scalar):
                return self.as_int(item).value
            return I64(operator.index(item))

        if isinstance(index, tuple):
            if len(index) != 2 or table.columns is None:
                raise Unsupported("a table of the step code is read by one index, or by row and column")
            row, column = whole(index[0]), whole(index[1])
            return b.gep(table.pointer, [b.add(b.mul(row, table.columns), column)])
        if table.columns is not None:
            raise Unsupported("a table of rows and columns read by one index")
        return b.gep(table.pointer, [whole(index)])

    def item(self, table, index):
        """Item ``index`` of a ``Table`` as a Scalar, as an array of NumPy gives its numbers."""
        value = self.builder.load(self._place(table, index))
        return Scalar(table.dtype, value, None, numpy=True)

    def set_item(self, table, index, scalar):
        if table.dtype != "f":
            raise Unsupported("storing into a table of whole numbers")
        self.builder.store(self.as_float(scalar).value, self._place(table, index))

    def clear(self, pointer, count):
        """Zeros in ``count`` doubles from ``pointer``; ``count`` is a 64-bit value."""
        b = self.builder
        function = self.intrinsic("llvm.memset", [I8.as_pointer(), I64])
        b.call(function, [b.bitcast(pointer, I8.as_pointer()), I8(0), b.mul(count, I64(8)), I1(0)])

    def new_array(self, dtype, shape, tangent=True):
        size = math.prod(shape) if shape else 1
        pointer = self.doubles(size)
        t = self.doubles(size * self.width) if (self.width and tangent and dtype == "f") else None
        return Array(dtype, shape, pointer, t)

    def copy_into(self, destination, source):
        """Copy ``source`` into ``destination`` (same size)."""
        b = self.builder
        size = destination.size
        self.memcpy(destination.pointer, source.pointer, size)
        if self.width and destination.tangent is not None:
            if source.tangent is not None:
                self.memcpy(destination.tangent, source.tangent, size * self.width)
            else:
                self.memset_zero(destination.tangent, size * self.width)

    def memcpy(self, destination, source, count):
        b = self.builder
        if count <= 0:
            return
        function = self.intrinsic("llvm.memcpy", [ir.IntType(8).as_pointer(), ir.IntType(8).as_pointer(), I64])
        b.call(function, [b.bitcast(destination, I8.as_pointer()), b.bitcast(source, I8.as_pointer()),
                          I64(8 * count), I1(0)])

    def memset_zero(self, destination, count):
        b = self.builder
        if count <= 0:
            return
        function = self.intrinsic("llvm.memset", [I8.as_pointer(), I64])
        b.call(function, [b.bitcast(destination, I8.as_pointer()), I8(0), I64(8 * count), I1(0)])

    # ---- Loops -----------------------------------------------------------------
    def count_loop(self, count, body):
        """Run ``body(index)`` for index in range(count); unrolled when small."""
        if isinstance(count, int) and count <= UNROLL:
            for i in range(count):
                body(i)
            return
        b = self.builder
        counter = self.alloca(I64)
        b.store(I64(0), counter)
        head = self.block("loop")
        inside = self.block("loop_body")
        after = self.block("loop_end")
        # Only library code runs in the body, so earlier values stay usable.
        self.dominated_by(head, b.block)
        self.dominated_by(inside, head)
        self.dominated_by(after, head)
        b.branch(head)
        b.position_at_end(head)
        index = b.load(counter)
        limit = count if isinstance(count, ir.Value) else I64(count)
        b.cbranch(b.icmp_signed("<", index, limit), inside, after)
        b.position_at_end(inside)
        body(index)
        b.store(b.add(index, I64(1)), counter)
        b.branch(head)
        b.position_at_end(after)

    # ---- Control flow for the reader -------------------------------------------
    symbolic = False

    def position(self):
        return self.builder.block

    def goto(self, block):
        self.builder.position_at_end(block)

    def branch(self, condition):
        """End the current block on ``condition``; return (then, else) blocks."""
        if isinstance(condition, Scalar):
            condition = self.truth(condition)
        then_block = self.block("then")
        else_block = self.block("else")
        self.dominated_by(then_block, self.builder.block)
        self.dominated_by(else_block, self.builder.block)
        self.builder.cbranch(condition, then_block, else_block)
        return then_block, else_block

    def raise_error(self):
        self.fail_now("error")

    def mark(self):
        block = self.builder.block
        return len(self.function.blocks), block, len(block.instructions), block.terminator

    def reset(self, mark):
        count, block, length, terminator = mark
        blocks = self.function.blocks
        for dropped in blocks[count:]:
            scrap(dropped.instructions)
            dropped.instructions = []
            dropped.terminator = None
        del blocks[count:]
        scrap(block.instructions[length:])
        del block.instructions[length:]
        block.terminator = terminator
        self.builder.position_at_end(block)

    def release(self):
        """Let go of everything, once the text of the function is written."""
        self.reader = self.builder = self.function = self.module = None
        self.entry = self.body = self.error_block = self.error_status = None
        self.context_hooks = self.scratch = None
        self._tree = {}
        self._constants = {}
        self._loop_types = {}

    def merge(self, paths, reader):
        """Join ``paths`` [(block, names)] into one new block; returns the names there."""
        if len(paths) == 1:
            block, names = paths[0]
            self.goto(block)
            return dict(names)
        keys = []
        for _, names in paths:
            for key in names:
                if key not in keys:
                    keys.append(key)
        plans = {key: merge_plan([names.get(key, MISSING) for _, names in paths], key) for key in keys}
        target = self.block("merge")
        incoming = {key: [] for key in keys}
        ends = []
        for block, names in paths:
            self.goto(block)
            for key in keys:
                plan = plans[key]
                if plan.kind in ("same", "unbound"):
                    continue
                incoming[key].append(self.conform(plan, names.get(key, MISSING), reader))
            end = self.builder.block
            ends.append(end)
            self.builder.branch(target)
            for key in keys:
                if plans[key].kind not in ("same", "unbound"):
                    incoming[key][-1] = (incoming[key][-1], end)
        self.dominated_by(target, self.common_dominator(ends))
        self.goto(target)
        result = {}
        for key in keys:
            plan = plans[key]
            if plan.kind == "same":
                result[key] = plan.value
            elif plan.kind == "unbound":
                result[key] = plan.value
            else:
                result[key] = self.join(plan, incoming[key])
                if plan.kind == "array":
                    # Whose numbers the joined array is: what the ways brought, where they agree.
                    reader.context.note_joined(result[key], [names.get(key, MISSING) for _, names in paths])
        return result

    def conform(self, plan, value, reader):
        """Convert ``value`` to the form ``plan`` describes, in the current block."""
        if plan.kind == "scalar":
            scalar = reader.as_scalar(value)
            if plan.scalar_kind == "f":
                scalar = self.as_float(scalar)
            elif plan.scalar_kind == "i":
                scalar = self.as_int(scalar)
            elif scalar.kind != "b":
                raise Unsupported("merge of bool with number")
            if plan.scalar_kind == "f" and self.width:
                t = scalar.tangent if scalar.tangent is not None else self.zero_tangent()
            else:
                t = None
            return (scalar.value, t)
        if plan.kind == "array":
            array = value if isinstance(value, Array) else reader.library.constant_array(reader, value)
            if array.shape != plan.shape:
                raise Unsupported("merge of arrays with different shapes")
            t = array.tangent
            if self.width and plan.dtype == "f" and t is None:
                t = self.zero_buffer(array.size * self.width)
            return (array.pointer, t)
        if plan.kind == "sequence":
            return tuple(None if part.kind in ("same", "unbound") else self.conform(part, item, reader)
                         for part, item in zip(plan.parts, value))
        if plan.kind == "chosen":
            return (self._chosen_place(plan, value), None)
        raise Unsupported(f"merge {plan.kind}")

    def _chosen_place(self, plan, value):
        """The place among the options of ``plan`` of what ``value`` stands for on this path, as a 64-bit value."""
        if not isinstance(value, Chosen):
            places = [_place(value, plan.options)]
        else:
            if same_options(value.options, plan.options):
                return value.which.value
            places = [_place(option, plan.options) for option in value.options]
        if None in places:
            raise Unsupported("a value that is none of the values it was taken to be one of")
        if not isinstance(value, Chosen):
            return I64(places[0])
        b = self.builder
        found = I64(places[-1])
        for place in range(len(places) - 2, -1, -1):
            found = b.select(b.icmp_signed("==", value.which.value, I64(place)), I64(places[place]), found)
        return found

    def join(self, plan, incoming):
        """Phi nodes for ``incoming`` [((value, tangent), block)]."""
        b = self.builder
        if plan.kind == "scalar":
            type_ = {"f": D, "i": I64, "b": I1}[plan.scalar_kind]
            phi = b.phi(type_)
            for (value, _), block in incoming:
                phi.add_incoming(value, block)
            t = None
            if plan.scalar_kind == "f" and self.width:
                t = b.phi(self.vector)
                for (_, tangent), block in incoming:
                    t.add_incoming(tangent, block)
            joined = Scalar(plan.scalar_kind, phi, t, plan.numpy)
            joined.mixed = plan.mixed
            return joined
        if plan.kind == "array":
            phi = b.phi(DP)
            for (pointer, _), block in incoming:
                phi.add_incoming(pointer, block)
            t = None
            if self.width and plan.dtype == "f":
                t = b.phi(DP)
                for (_, tangent), block in incoming:
                    t.add_incoming(tangent, block)
            return Array(plan.dtype, plan.shape, phi, t)
        if plan.kind == "sequence":
            items = []
            for index, part in enumerate(plan.parts):
                if part.kind in ("same", "unbound"):
                    items.append(part.value)
                else:
                    items.append(self.join(part, [(value[index], block) for value, block in incoming]))
            return plan.container(items)
        if plan.kind == "chosen":
            phi = b.phi(I64)
            for (value, _), block in incoming:
                phi.add_incoming(value, block)
            return Chosen(Scalar("i", phi), plan.options)
        raise Unsupported(f"join {plan.kind}")

    def zero_buffer(self, count):
        pointer = self.doubles(count)
        self.memset_zero(pointer, count)
        return pointer

    # ---- Loops on runtime tests --------------------------------------------------
    def settled_loop(self, names, one_pass, node=None, discard=None, assigned=None):
        """Emit the loop; returns the names after it.

        The names a loop body changes, and the type each must have, decide the loop's code.
        ``assigned`` gives the names its statements assign: a pass is made for those, and it
        is kept when it shows that they are the ones that change, with the types they came
        in with. Otherwise, and where no guess can be made, a pass whose code is discarded
        finds them, and the pass that is kept shows whether they are all of them; where it
        shows more, it is discarded too and made again with those. ``discard`` is called for
        each discarded pass. The answer depends only on the loop and the kinds of the names
        going in, so a loop read again inside an outer loop's passes reuses it.
        """
        key = None
        if node is not None:
            try:
                key = (id(node), tuple(sorted((name, _kind_key(value)) for name, value in names.items())))
                found = self._loop_types.get(key)
            except TypeError:
                key, found = None, None
        else:
            found = None
        settled = found is not None
        guessed = False
        if settled:
            carried = dict(found)
        else:
            # The names the loop's own statements assign, each with the type it comes in with,
            # are nearly always the answer: the pass made for them is then the one that is kept.
            carried = _guess(names, assigned)
            guessed = carried is not None
            if not guessed:
                carried = self._trial(names, one_pass, discard)
        for _ in range(7):
            start = self.mark()
            context_mark = self.reader_context_mark()
            result = self.loop(names, carried, one_pass, check=not settled, guessed=guessed)
            if not isinstance(result, _Unsettled):
                if key is not None:
                    self._loop_types[key] = dict(carried)
                return result
            self.reset(start)
            self.reader_context_reset(context_mark)
            if discard is not None:
                discard()
            carried = result.carried
            guessed = False
        raise Unsupported("loop variable types do not settle")

    def _trial(self, names, one_pass, discard):
        """The names one pass through a loop changes; its code is discarded."""
        start = self.mark()
        context_mark = self.reader_context_mark()
        self.goto(self.block("trial"))
        back, _ = one_pass(dict(names))
        self.reader_context_reset(context_mark)
        changed = _changes(names, {}, back)
        self.reset(start)
        if discard is not None:
            discard()
        return changed

    def reader_context_mark(self):
        return self.context_hooks[0]() if getattr(self, "context_hooks", None) else None

    def reader_context_reset(self, mark):
        if getattr(self, "context_hooks", None):
            self.context_hooks[1](mark)

    def placeholder(self, plan):
        if plan.kind == "scalar":
            type_ = {"f": D, "i": I64, "b": I1}[plan.scalar_kind]
            t = ir.Constant(self.vector, ir.Undefined) if (plan.scalar_kind == "f" and self.width) else None
            held = Scalar(plan.scalar_kind, ir.Constant(type_, ir.Undefined), t, plan.numpy)
            held.mixed = plan.mixed
            return held
        if plan.kind == "array":
            return self.new_array(plan.dtype, plan.shape)
        if plan.kind == "sequence":
            return plan.container([plan_value(part) if part.kind in ("same", "unbound") else self.placeholder(part)
                                   for part in plan.parts])
        if plan.kind == "chosen":
            return Chosen(Scalar("i", ir.Constant(I64, ir.Undefined)), plan.options)
        return plan.value

    def loop(self, names, carried, one_pass, check=False, guessed=False):
        """Emit the loop; returns the names after it.

        With ``check``, a pass that shows other names changing than ``carried`` stops
        there and returns them, for the caller to discard the pass. With ``guessed``, so
        does a pass that leaves one of ``carried`` as it came in: it is not carried then.
        """
        b = self.builder
        header = self.block("loop")
        entry_values = {}
        storages = {}
        for key, plan in carried.items():
            if plan.kind == "array":
                storage = self.new_array(plan.dtype, plan.shape)
                self.copy_into(storage, names[key] if isinstance(names.get(key), Array) else
                               self.reader.library.constant_array(self.reader, names[key]))
                storages[key] = storage
            elif plan.kind in ("scalar", "sequence", "chosen"):
                entry_values[key] = self.conform(plan, names[key], self.reader)
            else:
                raise Unsupported("loop variable")
        preheader = b.block
        # Values from before the loop are read again inside it: a later pass may change them.
        self.dominated_by(header, None)
        b.branch(header)
        self.goto(header)
        current = dict(names)
        phis = {}
        for key, plan in carried.items():
            if key in storages:
                current[key] = storages[key]
            else:
                value = self.join(plan, [(entry_values[key], preheader)])
                current[key] = value
                phis[key] = value
        back, exits = one_pass(current)
        if check:
            changed = _changes(names, carried, back)
            kept = [key for key in carried
                    if all(back_names.get(key, MISSING) is current[key] for _, back_names in back)] if guessed else ()
            if kept or not all(key in carried and same_plan(carried[key], plan) for key, plan in changed.items()):
                for key in kept:
                    changed.pop(key, None)
                return _Unsettled(changed)
        for block, back_names in back:
            self.goto(block)
            copies = []
            for key in storages:
                value = back_names[key]
                if value is not storages[key]:
                    temporary = self.new_array(storages[key].dtype, storages[key].shape)
                    self.copy_into(temporary, value if isinstance(value, Array)
                                   else self.reader.library.constant_array(self.reader, value))
                    copies.append((storages[key], temporary))
            for storage, temporary in copies:
                self.copy_into(storage, temporary)
            values = {key: self.conform(carried[key], back_names[key], self.reader) for key in phis}
            end = b.block
            b.branch(header)
            for key, phi in phis.items():
                add_incoming(phi, values[key], end)
        return self.merge(exits, self.reader)


def _type_plan(value):
    """The plan that carries a value of ``value``'s type through a loop; None where a pass must find it."""
    if isinstance(value, Scalar):
        return Plan("scalar", scalar_kind=value.kind, numpy=value.numpy, mixed=value.mixed)
    if isinstance(value, Array):
        return Plan("array", shape=value.shape, dtype=value.dtype)
    if type(value) in (bool, int, float):
        return Plan("scalar", scalar_kind=_scalar_kind(value), numpy=False)
    if isinstance(value, Chosen):
        return Plan("chosen", options=value.options)
    return None


def _guess(names, assigned):
    """What a loop that assigns ``assigned`` is taken to carry, or None when that cannot be guessed."""
    if assigned is None:
        return None
    carried = {}
    # In the order the names were first bound, which is the same at every run; a set of
    # names comes in another order each time, and the code would differ with it.
    for key, value in names.items():
        if key not in assigned:
            continue
        plan = _type_plan(value)
        if plan is None:
            return None
        carried[key] = plan
    return carried


class _Unsettled:
    """What a loop's pass showed changing, when that is other than the pass was made for."""

    def __init__(self, carried):
        self.carried = carried


def _changes(names, carried, back):
    """``carried`` with what the passes ending in ``back`` changed among ``names``."""
    changed = dict(carried)
    for _, back_names in back:
        for key, value in back_names.items():
            entry = names.get(key, MISSING)
            if key in changed:
                plan = merge_plan([plan_value(changed[key]), value], key)
            elif value is entry or key not in names:
                continue
            else:
                plan = merge_plan([entry, value], key)
                if plan.kind == "same":
                    continue
            changed[key] = plan
    return changed


def add_incoming(value, conformed, block):
    if isinstance(value, Scalar):
        value.value.add_incoming(conformed[0], block)
        if value.tangent is not None:
            value.tangent.add_incoming(conformed[1], block)
    elif isinstance(value, Array):
        value.pointer.add_incoming(conformed[0], block)
        if value.tangent is not None:
            value.tangent.add_incoming(conformed[1], block)
    elif isinstance(value, Chosen):
        value.which.value.add_incoming(conformed[0], block)
    elif isinstance(value, (tuple, list)):
        for item, part in zip(value, conformed):
            if isinstance(item, (Scalar, Array, Chosen, tuple, list)):
                add_incoming(item, part, block)


def _kind_key(value):
    """What a loop's types depend on in a value: its kind for runtime values, else the value."""
    if isinstance(value, Scalar):
        return ("scalar", value.kind, value.numpy, value.tangent is not None, value.mixed)
    if isinstance(value, Array):
        return ("array", value.dtype, value.shape, value.tangent is not None)
    if isinstance(value, Chosen):
        return ("chosen",) + tuple((type(option).__name__, option) for option in value.options)
    if isinstance(value, (tuple, list)):
        return (type(value).__name__,) + tuple(_kind_key(item) for item in value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return (type(value).__name__, value)
    return ("object", id(value))


class _Missing:
    pass


MISSING = _Missing()


class Plan:
    """How values from several paths are joined."""

    def __init__(self, kind, value=None, scalar_kind=None, numpy=False, shape=None, dtype=None,
                 parts=None, container=None, mixed=None, options=None):
        self.kind = kind
        self.options = options
        self.value = value
        self.scalar_kind = scalar_kind
        self.numpy = numpy
        self.mixed = mixed
        self.shape = shape
        self.dtype = dtype
        self.parts = parts
        self.container = container


def same_plan(a, b):
    if a.kind != b.kind:
        return False
    if a.kind == "scalar":
        return a.scalar_kind == b.scalar_kind and a.numpy == b.numpy and a.mixed == b.mixed
    if a.kind == "array":
        return a.shape == b.shape and a.dtype == b.dtype
    if a.kind == "sequence":
        return len(a.parts) == len(b.parts) and all(same_plan(x, y) for x, y in zip(a.parts, b.parts))
    if a.kind == "chosen":
        return same_options(a.options, b.options)
    return a.value is b.value


def plan_value(plan):
    """A value standing for ``plan`` when it is merged again."""
    if plan.kind in ("same", "unbound"):
        return plan.value
    return _PlanValue(plan)


class _PlanValue:
    def __init__(self, plan):
        self.plan = plan


_NUMBER = (bool, int, float, np.bool_, np.integer, np.floating)


def kinds_of(value):
    """The kinds of number ``value`` may be in Python where the code runs: some of "b", "i" and "f"; None for what is no number."""
    if isinstance(value, Scalar):
        return value.mixed or frozenset(value.kind)
    if isinstance(value, _NUMBER):
        return frozenset(_scalar_kind(value))
    return None


def of_two_kinds(value) -> bool:
    """Whether ``value`` is a number whose kind the way the code took decides; see ``Scalar.mixed``."""
    return isinstance(value, Scalar) and value.mixed is not None


# Why what Python does differently for each kind of number is not compiled for such a number.
TWO_KINDS = "a number that is a whole number, a float or a truth value depending on the way the code took"


def _scalar_kind(value):
    if isinstance(value, Scalar):
        return value.kind
    if isinstance(value, (bool, np.bool_)):
        return "b"
    if isinstance(value, (int, np.integer)):
        return "i"
    return "f"


def merge_plan(values, name=""):
    """Decide how to join ``values`` (one per path)."""
    from .reader import LocalList, Unbound

    if any(v is MISSING for v in values):
        return Plan("unbound", Unbound(name, "not set on every path"))
    unbound = [v for v in values if isinstance(v, Unbound)]
    if unbound:
        return Plan("unbound", unbound[0])
    first = values[0]
    if all(v is first for v in values):
        return Plan("same", first)
    resolved = []
    for v in values:
        resolved.append(v.plan if isinstance(v, _PlanValue) else v)
    if all(not isinstance(v, (Scalar, Array, Plan, tuple, list)) for v in resolved):
        try:
            if all(type(v) is type(first) and bool(np.all(v == first)) and np.shape(v) == np.shape(first)
                   for v in resolved):
                return Plan("same", first)
        except Exception:
            pass
    kinds = []
    for v in resolved:
        if isinstance(v, Plan):
            kinds.append(v.kind)
        elif isinstance(v, (Scalar,) + _NUMBER):
            kinds.append("scalar")
        elif isinstance(v, (Array, np.ndarray)):
            kinds.append("array")
        elif isinstance(v, (tuple, list)):
            kinds.append("sequence")
        else:
            kinds.append("other")
    if all(k == "scalar" for k in kinds):
        order = "bif"
        kind = "b"
        found = set()
        kinds_met = set()
        for v in resolved:
            k = v.scalar_kind if isinstance(v, Plan) else _scalar_kind(v)
            found.add(v.numpy if isinstance(v, (Plan, Scalar)) else isinstance(v, np.generic))
            # What Python holds on this way: a whole number, a float or a truth value.
            kinds_met.update(getattr(v, "mixed", None) or k)
            if order.index(k) > order.index(kind):
                kind = k
        if len(found) == 1:
            numpy = found.pop()
        else:
            # NumPy's on one path and Python's on another. A number is then taken as Python's,
            # whose errors send the evaluation to Python, where it is whichever it is. A truth
            # value is marked: what differs between the two kinds is not compiled for it.
            numpy = None if kind == "b" else False
        return Plan("scalar", scalar_kind=kind, numpy=numpy,
                    mixed=frozenset(kinds_met) if len(kinds_met) > 1 else None)
    if all(k == "array" for k in kinds):
        shapes = {tuple(v.shape) for v in resolved}
        if len(shapes) != 1:
            return Plan("unbound", Unbound(name, "arrays of different shapes"))
        dtypes = set()
        for v in resolved:
            if isinstance(v, Plan):
                dtypes.add(v.dtype)
            elif isinstance(v, Array):
                dtypes.add(v.dtype)
            else:
                dtypes.add({"b": "b", "i": "i", "u": "i"}.get(v.dtype.kind, "f"))
        dtype = dtypes.pop() if len(dtypes) == 1 else "f"
        return Plan("array", shape=shapes.pop(), dtype=dtype)
    if all(k == "sequence" for k in kinds):
        lengths = {len(v.parts) if isinstance(v, Plan) else len(v) for v in resolved}
        if len(lengths) != 1:
            return Plan("unbound", Unbound(name, "sequences of different lengths"))
        count = lengths.pop()
        parts = []
        for index in range(count):
            items = [plan_value(v.parts[index]) if isinstance(v, Plan) else v[index] for v in resolved]
            parts.append(merge_plan(items, f"{name}[{index}]"))
        container = tuple if all(isinstance(v, tuple) or (isinstance(v, Plan) and v.container is tuple)
                                 for v in resolved) else LocalList
        if all(p.kind == "same" for p in parts) and container is tuple:
            return Plan("same", tuple(p.value for p in parts))
        return Plan("sequence", parts=parts, container=container)
    # Texts and other names that differ from path to path: which one it is, is a number of the solve.
    options = _options(resolved)
    if options is not None and len(options) > 1:
        return Plan("chosen", options=options)
    return Plan("unbound", Unbound(name, "set to different objects on different paths"))
