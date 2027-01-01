"""Machine code made by LLVM from the evaluator's lists of operations, for long solves.

The evaluator runs a model at once. Where its solves are long, the same lists
are turned into machine code beside the solve, which goes on meanwhile, and the
library calls that code in their place once it is there. Each operation becomes
what ``engine.c`` does for it, in the same order, so that both give the same
numbers to the last bit. Arithmetic, comparisons and jumps are written out; the
other operations are handed to the library one at a time (``ready_one``), which
does for them what it always does. A model with arrays works most of its time on
arithmetic over many numbers (``MANY``): that is written out too, as a loop. A list with an operation that is not known
here leaves the model on the evaluator.
"""

from __future__ import annotations

import hashlib

import numpy as np

from . import ops

# Operations that are written out, and those that the library does one at a time.
_WRITTEN = {
    "HALT", "MOV", "ADD", "SUB", "MUL", "DIV", "NEG", "ROOT", "MAX2", "MIN2", "ABS",
    "LT", "LE", "GT", "GE", "EQ", "NE", "NOT", "JMP", "JZ", "JNZ", "FAIL",
    "TAKE", "GIVE", "ROW", "RATE", "SHIFT", "PAST", "KEEP", "OLDER", "SCALAR", "HELD", "CALL",
    "MOVE", "WORK_GET", "WORK_PUT", "NDIV", "NMAX2", "NMIN2", "LOAD", "PICK",
}
_HANDED = {
    "POW", "MATH", "INTERP", "CELL", "LERP", "LERPN", "SMOOTH", "STEP_SIZE", "RATE_ROW", "PYSTEP", "CLOSE",
    "ROW_HELD", "GIVE_HELD", "RATE_OF", "OUTSIDE", "RANGE", "RANGE_LOG", "NPOW", "NMATH", "SPECIAL",
    "PRIOR", "MANY", "ATAN2", "HYPOT", "SUM", "RUN", "SOLVE", "FETCH", "SEARCH", "PUT", "MOD",
    "EVERY", "SAME", "KEPT",
}
WRITTEN = frozenset(getattr(ops, name) for name in _WRITTEN)
HANDED = frozenset(getattr(ops, name) for name in _HANDED)
KNOWN = WRITTEN | HANDED

# The buffers a function is given, as in ``engine.c``.
_VALUES, _PREVIOUS, _SECOND, _X, _OUT, _SCALARS, _HELD_OUT, _WORK, _MODEL = 0, 2, 3, 4, 6, 8, 9, 13, 16
# The places of ``code``, ``step`` and ``calls`` in the library's ``Model``, in bytes: behind
# ``code`` are the step loop's ``CALLED`` functions and ``python``, behind ``step`` ``tables`` and ``lengths``.
CALLED = 15
_CODE, _STEP = 0, 8 + 8 * CALLED + 8
_TABLES, _CALLS = _STEP + 8, _STEP + 24
_STARTS = _CALLS + 8 * (6 + CALLED)

_COMPARE = {ops.LT: "olt", ops.LE: "ole", ops.GT: "ogt", ops.GE: "oge", ops.EQ: "oeq", ops.NE: "une"}
_ARITHMETIC = {ops.ADD: "fadd", ops.SUB: "fsub", ops.MUL: "fmul", ops.NDIV: "fdiv"}

# What is written out as a loop where ``MANY`` does it: one operation on ``y`` and ``z``.
_LOOPED = frozenset({ops.MOV, ops.ADD, ops.SUB, ops.MUL, ops.NDIV, ops.NEG, ops.ABS, ops.NOT, ops.PICK, *_COMPARE})
# Up to so many numbers, one after the other.
_SHORT = 4

HELPER = "ready_one_at"


def known(programs) -> bool:
    """Whether every operation of ``programs`` is one that code can be made from."""
    return all(np.isin(program[:, 0], tuple(KNOWN)).all() for program in programs)


def key(programs) -> str:
    """What decides the code of ``programs``: the operations themselves."""
    digest = hashlib.blake2b(digest_size=16)
    for program in programs:
        digest.update(len(program).to_bytes(8, "little"))
        digest.update(np.ascontiguousarray(program, dtype=np.int32).tobytes())
    return digest.hexdigest()


def name(number: int) -> str:
    return f"list{number}"


def text(programs, triple: str) -> str:
    """The module of ``programs``: one function ``list<n>(double **b)`` for each, which returns its status."""
    lines = [f'target triple = "{triple}"', "",
             f"@{HELPER} = global ptr null",
             "declare double @llvm.sqrt.f64(double)", "declare double @llvm.fabs.f64(double)",
             "declare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1)",
             "declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)", ""]
    for number, program in enumerate(programs):
        lines.extend(_function(number, program))
    return "\n".join(lines) + "\n"


def _function(number, program):
    rows = program.tolist()
    count = len(rows)
    out = [f"define i32 @{name(number)}(ptr %b) {{", "entry:"]
    for place, buffer in (("R", _VALUES), ("P", _PREVIOUS), ("S", _SECOND)):
        out.append(f"  %{place}.p = getelementptr ptr, ptr %b, i64 {buffer}")
        out.append(f"  %{place} = load ptr, ptr %{place}.p")
    out.append(f"  %M.p = getelementptr ptr, ptr %b, i64 {_MODEL}")
    out.append("  %M = load ptr, ptr %M.p")
    out.append("  br label %L0")
    # Where a status is returned: one block for each status that the list can stop with.
    statuses = set()

    def at(buffer, index, tag):
        """A pointer to number ``index`` of buffer ``buffer`` among those ``b`` points at."""
        out.append(f"  %{tag}.bp = getelementptr ptr, ptr %b, i64 {buffer}")
        out.append(f"  %{tag}.base = load ptr, ptr %{tag}.bp")
        out.append(f"  %{tag} = getelementptr double, ptr %{tag}.base, i64 {index}")
        return f"%{tag}"

    def load(base, index, tag):
        out.append(f"  %{tag}.q = getelementptr double, ptr %{base}, i64 {index}")
        out.append(f"  %{tag} = load double, ptr %{tag}.q")
        return f"%{tag}"

    def store(base, index, value, tag):
        out.append(f"  %{tag}.s = getelementptr double, ptr %{base}, i64 {index}")
        out.append(f"  store double {value}, ptr %{tag}.s")

    def stop(status, tag, condition):
        """Return ``status`` where ``condition`` holds, and go on otherwise."""
        statuses.add(status)
        out.append(f"  br i1 {condition}, label %stop{status}, label %{tag}.on")
        out.append(f"{tag}.on:")

    def label(index):
        return f"%L{index}" if index < count else "%end"

    def table(index, tag):
        """Where table ``index`` begins: among the values, or where the library keeps it."""
        out.append(f"  %{tag}.sp = getelementptr i8, ptr %M, i64 {_STARTS}")
        out.append(f"  %{tag}.sb = load ptr, ptr %{tag}.sp")
        out.append(f"  %{tag}.sq = getelementptr i64, ptr %{tag}.sb, i64 {index}")
        out.append(f"  %{tag}.st = load i64, ptr %{tag}.sq")
        out.append(f"  %{tag}.in = getelementptr double, ptr %R, i64 %{tag}.st")
        out.append(f"  %{tag}.tp = getelementptr i8, ptr %M, i64 {_TABLES}")
        out.append(f"  %{tag}.tb = load ptr, ptr %{tag}.tp")
        out.append(f"  %{tag}.tq = getelementptr ptr, ptr %{tag}.tb, i64 {index}")
        out.append(f"  %{tag}.to = load ptr, ptr %{tag}.tq")
        out.append(f"  %{tag}.is = icmp sge i64 %{tag}.st, 0")
        out.append(f"  %{tag} = select i1 %{tag}.is, ptr %{tag}.in, ptr %{tag}.to")

    # Where nothing that this list calls can move a table, each is looked up once, as the list begins.
    tables = {d for op, a, c, d, e in rows if op == ops.LOAD}
    once = not any(row[0] in (ops.PYSTEP, ops.OUTSIDE, ops.CALL) for row in rows)
    if once:
        here = out.pop()
        for index in sorted(tables):
            table(index, f"T{index}")
        out.append(here)

    # Blocks begin only where a jump leads, and after an operation that ends one.
    starts = {0}
    for i, (op, a, c, d, e) in enumerate(rows):
        if op == ops.JMP:
            starts.update((i + 1 + a, i + 1))
        elif op in (ops.JZ, ops.JNZ, ops.SAME):
            starts.update((i + 1 + c, i + 1))
        elif op in (ops.HALT, ops.FAIL):
            starts.add(i + 1)
    open_block = False

    many = False
    for i, (op, a, c, d, e) in enumerate(rows):
        if many:
            # The library did this one with the MANY or EVERY before it.
            many = False
            if i in starts:
                raise ValueError("a jump into the middle of an operation")
            continue
        many = op in (ops.MANY, ops.EVERY)
        t = f"o{i}"
        following = label(i + 1)
        if i in starts:
            if open_block:
                out.append(f"  br label %L{i}")
            out.append(f"L{i}:")
        open_block = True
        if op == ops.HALT:
            out.append("  ret i32 0")
            open_block = False
            continue
        if op == ops.MOV:
            store("R", a, load("R", c, f"{t}.c"), t)
        elif op in _ARITHMETIC:
            x, y = load("R", c, f"{t}.c"), load("R", d, f"{t}.d")
            out.append(f"  %{t}.v = {_ARITHMETIC[op]} double {x}, {y}")
            store("R", a, f"%{t}.v", t)
        elif op == ops.DIV:
            x, y = load("R", c, f"{t}.c"), load("R", d, f"{t}.d")
            out.append(f"  %{t}.z = fcmp oeq double {y}, 0.0")
            stop(ops.ZERO_DIVISION, t, f"%{t}.z")
            out.append(f"  %{t}.v = fdiv double {x}, {y}")
            store("R", a, f"%{t}.v", t)
        elif op == ops.NEG:
            out.append(f"  %{t}.v = fneg double {load('R', c, f'{t}.c')}")
            store("R", a, f"%{t}.v", t)
        elif op == ops.ROOT:
            x = load("R", c, f"{t}.c")
            out.append(f"  %{t}.n = fcmp olt double {x}, 0.0")
            stop(ops.VALUE_ERROR, t, f"%{t}.n")
            out.append(f"  %{t}.r = call double @llvm.sqrt.f64(double {x})")
            out.append(f"  %{t}.v = fadd double %{t}.r, 0.0")
            store("R", a, f"%{t}.v", t)
        elif op in (ops.MAX2, ops.MIN2):
            x, y = load("R", c, f"{t}.c"), load("R", d, f"{t}.d")
            out.append(f"  %{t}.k = fcmp {'ogt' if op == ops.MAX2 else 'olt'} double {y}, {x}")
            out.append(f"  %{t}.v = select i1 %{t}.k, double {y}, double {x}")
            store("R", a, f"%{t}.v", t)
        elif op in (ops.NMAX2, ops.NMIN2):
            x, y = load("R", c, f"{t}.c"), load("R", d, f"{t}.d")
            out.append(f"  %{t}.u = fcmp uno double {x}, {x}")
            compare = ("oge" if e == 3 else "ogt") if op == ops.NMAX2 else ("ole" if e == 3 else "olt")
            out.append(f"  %{t}.k = fcmp {compare} double {x}, {y}")
            pick = f"%{t}.k"
            if e in (1, 2):
                out.append(f"  %{t}.bits = bitcast double {x} to i64")
                out.append(f"  %{t}.sign = icmp {'sge' if e == 1 else 'slt'} i64 %{t}.bits, 0")
                out.append(f"  %{t}.eq = fcmp oeq double {x}, {y}")
                out.append(f"  %{t}.tie = and i1 %{t}.sign, %{t}.eq")
                out.append(f"  %{t}.pick = or i1 {pick}, %{t}.tie")
                pick = f"%{t}.pick"
            out.append(f"  %{t}.w = or i1 %{t}.u, {pick}")
            out.append(f"  %{t}.v = select i1 %{t}.w, double {x}, double {y}")
            store("R", a, f"%{t}.v", t)
        elif op == ops.ABS:
            out.append(f"  %{t}.v = call double @llvm.fabs.f64(double {load('R', c, f'{t}.c')})")
            store("R", a, f"%{t}.v", t)
        elif op in _COMPARE:
            x, y = load("R", c, f"{t}.c"), load("R", d, f"{t}.d")
            out.append(f"  %{t}.k = fcmp {_COMPARE[op]} double {x}, {y}")
            out.append(f"  %{t}.v = uitofp i1 %{t}.k to double")
            store("R", a, f"%{t}.v", t)
        elif op == ops.NOT:
            out.append(f"  %{t}.k = fcmp oeq double {load('R', c, f'{t}.c')}, 0.0")
            out.append(f"  %{t}.v = uitofp i1 %{t}.k to double")
            store("R", a, f"%{t}.v", t)
        elif op == ops.JMP:
            out.append(f"  br label {label(i + 1 + a)}")
            open_block = False
            continue
        elif op in (ops.JZ, ops.JNZ):
            out.append(f"  %{t}.k = fcmp {'oeq' if op == ops.JZ else 'une'} double {load('R', a, f'{t}.a')}, 0.0")
            out.append(f"  br i1 %{t}.k, label {label(i + 1 + c)}, label {following}")
            open_block = False
            continue
        elif op == ops.FAIL:
            out.append(f"  ret i32 {a}")
            open_block = False
            continue
        elif op == ops.TAKE:
            out.append(f"  %{t}.x = load double, ptr {at(_X, c, t + '.xp')}")
            store("R", a, f"%{t}.x", t)
        elif op == ops.GIVE:
            out.append(f"  store double {load('R', c, f'{t}.c')}, ptr {at(_OUT, a, t + '.op')}")
        elif op == ops.SCALAR:
            out.append(f"  %{t}.x = load double, ptr {at(_SCALARS, c, t + '.xp')}")
            store("R", a, f"%{t}.x", t)
        elif op == ops.HELD:
            out.append(f"  store double {load('R', c, f'{t}.c')}, ptr {at(_HELD_OUT, a, t + '.op')}")
        elif op == ops.WORK_GET:
            out.append(f"  %{t}.x = load double, ptr {at(_WORK, c, t + '.xp')}")
            store("R", a, f"%{t}.x", t)
        elif op == ops.WORK_PUT:
            out.append(f"  store double {load('R', c, f'{t}.c')}, ptr {at(_WORK, a, t + '.op')}")
        elif op == ops.PAST:
            store("R", a, load("P", c, f"{t}.c"), t)
        elif op == ops.KEEP:
            store("P", a, load("R", c, f"{t}.c"), t)
        elif op == ops.OLDER:
            store("R", a, load("S", c, f"{t}.c"), t)
        elif op == ops.SHIFT:
            store("S", e, load("P", d, f"{t}.d"), t + "a")
            store("P", d, load("R", c, f"{t}.c"), t + "b")
        elif op == ops.ROW:
            _row(out, t, a, c, d, e, load, at)
        elif op == ops.RATE:
            chosen = load("R", d + 2, f"{t}.f")
            out.append(f"  %{t}.k = fcmp une double {chosen}, 0.0")
            out.append(f"  br i1 %{t}.k, label %{t}.kept, label %{t}.over")
            out.append(f"{t}.kept:")
            store("R", a, load("R", d, f"{t}.r"), t + "a")
            out.append(f"  br label %{t}.join")
            out.append(f"{t}.over:")
            out.append(f"  %{t}.sp = getelementptr i8, ptr %M, i64 {_STEP}")
            out.append(f"  %{t}.si = load i64, ptr %{t}.sp")
            out.append(f"  %{t}.hq = getelementptr double, ptr %R, i64 %{t}.si")
            out.append(f"  %{t}.h = load double, ptr %{t}.hq")
            now, before = load("R", c, f"{t}.c"), load("R", d + 1, f"{t}.b")
            out.append(f"  %{t}.dv = fsub double {now}, {before}")
            out.append(f"  %{t}.v = fdiv double %{t}.dv, %{t}.h")
            store("R", a, f"%{t}.v", t + "b")
            out.append(f"  br label %{t}.join")
            out.append(f"{t}.join:")
        elif op == ops.MOVE:
            out.append(f"  %{t}.to = getelementptr double, ptr %R, i64 {a}")
            out.append(f"  %{t}.from = getelementptr double, ptr %R, i64 {c}")
            out.append(f"  call void @llvm.memmove.p0.p0.i64(ptr %{t}.to, ptr %{t}.from, i64 {8 * d}, i1 false)")
        elif op == ops.LOAD:
            if not once:
                table(d, f"{t}.T")
            source = f"T{d}" if once else f"{t}.T"
            if e == 1:
                store("R", a, load(source, c, f"{t}.c"), t)
            else:
                out.append(f"  %{t}.to = getelementptr double, ptr %R, i64 {a}")
                out.append(f"  %{t}.from = getelementptr double, ptr %{source}, i64 {c}")
                out.append(f"  call void @llvm.memcpy.p0.p0.i64(ptr %{t}.to, ptr %{t}.from, i64 {8 * e}, i1 false)")
        elif op == ops.PICK:
            out.append(f"  %{t}.k = fcmp une double {load('R', c, f'{t}.c')}, 0.0")
            out.append(f"  br i1 %{t}.k, label %{t}.yes, label %{t}.join")
            out.append(f"{t}.yes:")
            store("R", a, load("R", d, f"{t}.d"), t)
            out.append(f"  br label %{t}.join")
            out.append(f"{t}.join:")
        elif many and rows[i + 1][0] in _LOOPED:
            _loop(out, t, a, (c, d, e), rows[i + 1])
        elif op == ops.CALL:
            out.append(f"  %{t}.cp = getelementptr i8, ptr %M, i64 {_CALLS}")
            out.append(f"  %{t}.cb = load ptr, ptr %{t}.cp")
            out.append(f"  %{t}.cq = getelementptr i64, ptr %{t}.cb, i64 {a}")
            out.append(f"  %{t}.n = load i64, ptr %{t}.cq")
            out.append(f"  %{t}.n1 = add i64 %{t}.n, 1")
            out.append(f"  store i64 %{t}.n1, ptr %{t}.cq")
            out.append(f"  %{t}.st = call i32 @{name(a)}(ptr %b)")
            _returned(out, t)
        elif op == ops.SAME:
            # Where the block runs on the numbers it ran on last, the library has put back what it gave.
            _hand_over(out, t, number, i)
            out.append(f"  %{t}.out = icmp eq i32 %{t}.st, -1")
            out.append(f"  br i1 %{t}.out, label {label(i + 1 + c)}, label {following}")
            open_block = False
            continue
        elif op in HANDED:
            # The library does this one as it always does.
            _hand_over(out, t, number, i)
            _returned(out, t)
        else:
            raise ValueError(f"no code for operation {ops.NAMES[op]}")
    if open_block:
        out.append("  br label %end")
    out.append("end:")
    out.append("  ret i32 0")
    for status in sorted(statuses):
        out.append(f"stop{status}:")
        out.append(f"  ret i32 {status}")
    out.append("}")
    out.append("")
    return out


def _loop(out, t, times, apart, row):
    """``MANY`` of the operation ``row``, whose places are so far ``apart``: ``times`` numbers one after the other."""
    op, *places = row[:4]
    if op == ops.MOV and apart[0] == apart[1] == 1 and abs(places[0] - places[1]) >= times:
        for tag, place in (("to", places[0]), ("from", places[1])):
            out.append(f"  %{t}.{tag} = getelementptr double, ptr %R, i64 {place}")
        out.append(f"  call void @llvm.memcpy.p0.p0.i64(ptr %{t}.to, ptr %{t}.from, i64 {8 * times}, i1 false)")
        return

    def number(tag, which, at):
        """A pointer to place ``which`` of the operation, the time ``at``: a number, or the name of a counter."""
        if isinstance(at, int):
            where = places[which] + at * apart[which]
        else:
            out.append(f"  %{tag}.by = mul nsw i64 {at}, {apart[which]}")
            out.append(f"  %{tag}.at = add nsw i64 %{tag}.by, {places[which]}")
            where = f"%{tag}.at"
        out.append(f"  %{tag}.q = getelementptr double, ptr %R, i64 {where}")
        return f"%{tag}.q"

    def one(tag, at):
        def read(which, name):
            out.append(f"  %{tag}.{name} = load double, ptr {number(f'{tag}.{name}', which, at)}")
            return f"%{tag}.{name}"

        y = read(1, "y")
        if op == ops.MOV:
            value = y
        elif op == ops.PICK:
            # As the library reads it: the third number only where the second says so.
            into = number(f"{tag}.x", 0, at)
            out.append(f"  %{tag}.k = fcmp une double {y}, 0.0")
            z = read(2, "z")
            out.append(f"  %{tag}.old = load double, ptr {into}")
            out.append(f"  %{tag}.v = select i1 %{tag}.k, double {z}, double %{tag}.old")
            out.append(f"  store double %{tag}.v, ptr {into}")
            return
        elif op == ops.NEG:
            out.append(f"  %{tag}.v = fneg double {y}")
            value = f"%{tag}.v"
        elif op == ops.ABS:
            out.append(f"  %{tag}.v = call double @llvm.fabs.f64(double {y})")
            value = f"%{tag}.v"
        elif op == ops.NOT or op in _COMPARE:
            z = "0.0" if op == ops.NOT else read(2, "z")
            out.append(f"  %{tag}.k = fcmp {'oeq' if op == ops.NOT else _COMPARE[op]} double {y}, {z}")
            out.append(f"  %{tag}.v = uitofp i1 %{tag}.k to double")
            value = f"%{tag}.v"
        else:
            out.append(f"  %{tag}.v = {_ARITHMETIC[op]} double {y}, {read(2, 'z')}")
            value = f"%{tag}.v"
        out.append(f"  store double {value}, ptr {number(f'{tag}.x', 0, at)}")

    if times <= _SHORT:
        for at in range(times):
            one(f"{t}.{at}", at)
        return
    out.append(f"  br label %{t}.in")
    out.append(f"{t}.in:")
    out.append(f"  br label %{t}.loop")
    out.append(f"{t}.loop:")
    out.append(f"  %{t}.i = phi i64 [ 0, %{t}.in ], [ %{t}.next, %{t}.loop ]")
    one(f"{t}.l", f"%{t}.i")
    out.append(f"  %{t}.next = add nuw nsw i64 %{t}.i, 1")
    out.append(f"  %{t}.more = icmp slt i64 %{t}.next, {times}")
    out.append(f"  br i1 %{t}.more, label %{t}.loop, label %{t}.out")
    out.append(f"{t}.out:")


def _hand_over(out, t, number, i):
    """Have the library do operation ``i`` of list ``number`` where it lies; ``%t.st`` is what it gives back."""
    out.append(f"  %{t}.cp = getelementptr i8, ptr %M, i64 {_CODE}")
    out.append(f"  %{t}.lists = load ptr, ptr %{t}.cp")
    out.append(f"  %{t}.lp = getelementptr ptr, ptr %{t}.lists, i64 {number}")
    out.append(f"  %{t}.list = load ptr, ptr %{t}.lp")
    out.append(f"  %{t}.pc = getelementptr i32, ptr %{t}.list, i64 {5 * i}")
    out.append(f"  %{t}.f = load ptr, ptr @{HELPER}")
    out.append(f"  %{t}.st = call i32 %{t}.f(ptr %b, ptr %{t}.pc)")


def _returned(out, t):
    """Return the status in ``%t.st`` where it is not 0."""
    out.append(f"  %{t}.bad = icmp ne i32 %{t}.st, 0")
    out.append(f"  br i1 %{t}.bad, label %{t}.ret, label %{t}.on")
    out.append(f"{t}.ret:")
    out.append(f"  ret i32 %{t}.st")
    out.append(f"{t}.on:")


def _row(out, t, a, c, d, e, load, at):
    """The row of an integrated State, as ``ROW`` in ``engine.c``."""
    scalars = at(_SCALARS, 0, t + ".dp")
    out.append(f"  %{t}.dt0 = load double, ptr {scalars}")
    out.append(f"  %{t}.dz = fcmp oeq double %{t}.dt0, 0.0")
    out.append(f"  %{t}.dt = select i1 %{t}.dz, double 1.0, double %{t}.dt0")
    rate = load("R", e, f"{t}.e")
    target = at(_OUT, a, t + ".op")
    out.append(f"  %{t}.pos = fcmp ogt double %{t}.dt, 0.0")
    out.append(f"  br i1 %{t}.pos, label %{t}.step, label %{t}.none")
    out.append(f"{t}.none:")
    out.append(f"  store double {rate}, ptr {target}")
    out.append(f"  br label %{t}.done")
    out.append(f"{t}.step:")
    state, before = load("R", c, f"{t}.c"), load("P", d, f"{t}.d")
    out.append(f"  %{t}.flux = fmul double %{t}.dt, {rate}")
    out.append(f"  %{t}.s0 = call double @llvm.fabs.f64(double {state})")
    for step, value in (("1", before), ("2", f"%{t}.flux")):
        out.append(f"  %{t}.a{step} = call double @llvm.fabs.f64(double {value})")
        out.append(f"  %{t}.g{step} = fcmp ogt double %{t}.a{step}, %{t}.s{int(step) - 1}")
        out.append(f"  %{t}.s{step} = select i1 %{t}.g{step}, double %{t}.a{step}, double %{t}.s{int(step) - 1}")
    out.append(f"  %{t}.g3 = fcmp ogt double 1.0, %{t}.s2")
    out.append(f"  %{t}.s3 = select i1 %{t}.g3, double 1.0, double %{t}.s2")
    out.append(f"  %{t}.m1 = fsub double {state}, {before}")
    out.append(f"  %{t}.m2 = fsub double %{t}.m1, %{t}.flux")
    out.append(f"  %{t}.m3 = fdiv double %{t}.m2, %{t}.s3")
    out.append(f"  %{t}.m4 = fdiv double %{t}.m3, %{t}.dt")
    out.append(f"  store double %{t}.m4, ptr {target}")
    out.append(f"  br label %{t}.done")
    out.append(f"{t}.done:")


# Seconds that a model's lists run on the evaluator before their code is asked for: about what
# making it takes for a small model, so that code is made only for solves that are long. Code
# that an earlier run made for the same lists is asked for at once.
LONG = 0.05
# and after this many the folder is looked into for such code: a solve that is over sooner looks for none.
LOOK = 0.002
# Rows of this many operations or more are gone over for what they work out for nothing, see ``Code.shorten``.
# That takes 3 to 6 microseconds for each operation, and 14 where a model is all loops. So it is done where the
# evaluator has at least four times as long still to run, as the first steps tell after ``SOON`` for each, or where it has run for as long.
LARGE = 1000
SOON = 1e-6
WORTH = 6e-5
# False leaves every model on the evaluator.
MADE = True
# True asks for the code at the first call and waits for it: for tests, which compare it with the evaluator.
WAIT = False
# Lists of this many operations or more get their code from a process of its own, which the end of
# this one does not wait for: making it takes a second or more (3 s for 23,000), and a run that ends
# in the middle of LLVM's work on a thread has to wait for it. Fewer take a tenth of a second.
AWAY = 2000
# Seconds between two looks into the folder for the code that such a process makes.
LOOK_AWAY = 0.2
# The process of this one that makes code now, if any. One at a time: a script that solves many
# large models, one after another, would else have as many making code at once, each with a large
# share of the processor and of the memory, while it solves.
_making = None


def _busy():
    """Whether a process that this one started is still making code."""
    global _making
    if _making is not None and _making.poll() is not None:
        _making = None
    return _making is not None


class _Asked:
    """What a build on the thread of thorough builds asks of what it is for; see ``compiler.background``."""

    speed = "lists"

    def __init__(self, text, names):
        from fullflow.Engine.compiler import cache, jit

        self.library = _First(cache.name(text, f"{jit.identity()}|lists"), text)
        self._names = names
        self.ready = None

    def names(self):
        return self._names


class _Away:
    """The code of a model's lists, made by a process of its own and taken from the folder of kept code.

    Once the code is there, it is loaded as code that an earlier run made, on the thread of
    thorough builds: a short piece of work. Until then nothing of LLVM's runs in this process,
    so that its end waits for nothing.
    """

    def __init__(self, asked, process):
        self._asked = asked
        self._process = process
        self._next = 0.0
        self._handed = False

    @property
    def ready(self):
        if self._handed:
            return self._asked.ready
        import time

        from fullflow.Engine.compiler import background, cache

        now = time.monotonic()
        if now < self._next:
            return None
        self._next = now + LOOK_AWAY
        if cache.has(self._asked.library.name):
            self._handed = True
            if not background.ask(self._asked):
                self._asked.ready = False
            return self._asked.ready
        if self._process.poll() not in (None, 0):
            # It could not make the code: the lists stay on the evaluator.
            self._handed, self._asked.ready = True, False
            return False
        # Under way, here or in another process of the same study that claimed it.
        return None


def _make_away(asked, note):
    """Start a process that makes the code of ``asked`` and keeps it; None where none can be started."""
    import json
    import os
    import subprocess
    import sys
    import tempfile

    from fullflow.Engine.compiler import cache

    where = cache.folder()
    if where is None or not sys.executable or getattr(sys, "frozen", False):
        return None
    try:
        handle, path = tempfile.mkstemp(suffix=".ll", prefix="fullflow-")
        with os.fdopen(handle, "w") as file:
            file.write(asked.library.text)
        given = json.dumps({"path": path, "folder": str(where), "name": asked.library.name, "note": note,
                            "places": [place for place in sys.path if isinstance(place, str)]})
        # A process of its own, which neither Ctrl-C in a terminal nor the end of this one stops, and
        # which gives way to the solves.
        options = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
                                     | subprocess.BELOW_NORMAL_PRIORITY_CLASS}
                   if sys.platform == "win32" else {"start_new_session": True})
        return subprocess.Popen(
            [sys.executable, "-I", "-c", "import sys, json; given = json.loads(sys.argv[1]); "
             "sys.path[:] = given['places']; from fullflow.Engine.ready.native import _away; _away(given)", given],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **options)
    except (OSError, ValueError, AttributeError):
        return None


def _away(given):
    """In the process that ``_make_away`` started: make the code, keep it, and say so for later runs."""
    import os
    from pathlib import Path

    from fullflow.Engine.compiler import cache, jit

    if hasattr(os, "nice"):
        try:
            os.nice(10)
        except OSError:
            pass
    cache.FOLDER = given["folder"]
    try:
        text = Path(given["path"]).read_text()
    finally:
        os.remove(given["path"])
    name = given["name"]
    if cache.name(text, f"{jit.identity()}|lists") != name:
        # Made for another processor or another llvmlite: the code would be kept under another name.
        raise SystemExit(1)
    if cache.has(name) or not cache.claim(name):
        return
    try:
        _, pieces = jit.Library.in_pieces(text, (), "lists")
        for _ in pieces:
            cache.renew(name)
        if not cache.has(name):
            raise SystemExit(1)
        cache.save(given["note"], b"made")
    finally:
        cache.release(name)


class _First:
    """No first build: the evaluator runs until the code is there."""

    thorough = False

    def __init__(self, name, text):
        self.name = name
        self.text = text


class Native:
    """The machine code of one model's lists: asked for once they have run long enough, and used once it is there."""

    # The first calls into the library are timed, and then one in ``EVERY + 1``.
    FIRST = 64
    EVERY = 31

    def __init__(self, code):
        self.open = True            # False once the code is used, or where there is nothing left to do for the lists
        self._makes = True          # False where no code is made for them
        self.calls = 0              # calls into the library so far
        self.seconds = 0.0          # how long the lists ran on the evaluator
        self.asked = None
        self._count = 0             # how many lists the code is for
        self._key = None
        self._library = None
        self._native = None         # the function of each list, by its number
        self._code = code
        self._looked = False        # whether the folder was looked into for code that an earlier run made
        self._run = None            # the solve at hand: see ``begin``

    def spent(self, seconds):
        """Count ``seconds`` more on the evaluator, and take up the code where it is there."""
        self.seconds += seconds
        count = self._code.unshortened if self.asked is None else 0
        if count:
            ahead = self._ahead()
            if max(self.seconds, ahead or 0.0) >= WORTH * count:
                if self.seconds < SOON * count:
                    return
                self._code.shorten()
                self._looked = False
            elif ahead is None or self._run is None and not self._code.steady and self.seconds < LONG:
                # The next steps tell, or the first where none was taken yet. Code that is taken up before
                # that, even what an earlier run left, is that of the longer lists.
                return
        if not MADE or not self._makes:
            self.open = self._code.unshortened > 0
        elif self.asked is None:
            if WAIT:
                self._ask()
            elif self.seconds >= LONG:
                self._ask()
            elif not self._looked and self.seconds >= LOOK:
                self._looked = True
                if _kept(self._code._programs):
                    self._ask()
        else:
            self.look()

    def begin(self, t, t_final, now):
        """Steps from ``t`` to ``t_final`` begin, or go on after something else was done; ``now()`` is where they are."""
        run = self._run
        if run is None or run[1] != t_final or t < run[3]:
            run = (t, t_final, self.seconds, t, now, False)
        self._run = run[:3] + (t, now, run[5])

    def _ahead(self):
        """About how long the solve at hand still takes on the evaluator; None before its steps tell."""
        if self._run is None:
            return 0.0
        began, t_final, seconds, _, now, counted = self._run
        t = now()
        if not t > began:
            return None
        if not counted:
            # The first steps also build what the later ones use again: those after them tell.
            self._run = (t, t_final, self.seconds, self._run[3], now, True)
            return None
        return (self.seconds - seconds) * max(t_final - t, 0.0) / (t - began)

    @property
    def undecided(self):
        """Whether the lists may still be made shorter, once it is known how long the solve takes."""
        return self.open and self.asked is None and self._code.unshortened > 0

    def weight(self):
        """How many calls the one that was timed last stands for."""
        return 1 if self.calls <= self.FIRST else self.EVERY + 1

    def look(self):
        """Take up the code that was asked for, where it is there."""
        if self.asked.ready is not None:
            self._take()

    def _ask(self):
        global _making
        from fullflow.Engine.compiler import background, cache, jit

        code = self._code
        programs = list(code._programs)
        large = not WAIT and sum(map(len, programs)) >= AWAY
        if large and _busy():
            # Asked again once the process that makes code for another model is done.
            return
        if not jit.available() or not programs or not known(programs):
            self._makes = False
            self.open = code.unshortened > 0
            return
        self._count, self._key = len(programs), key(programs)
        names = [f"(){name(number)}" for number in range(len(programs))] + [HELPER]
        self.asked = _Asked(text(programs, jit.triple()), names)
        if large and not cache.has(self.asked.library.name):
            process = _make_away(self.asked, _note(programs))
            if process is not None:
                _making = process
                self.asked = _Away(self.asked, process)
                return
        if not background.ask(self.asked):
            self._makes = self.open = False
        elif WAIT:
            background.wait()
            self._take()

    def _take(self):
        import ctypes

        made, self.asked, self.open = self.asked.ready, None, False
        code = self._code
        if made is False or key(code._programs[:self._count]) != self._key:
            return
        made.set_pointer(HELPER, code.engine.one)
        self._library = made
        self._native = (ctypes.c_void_p * len(code._programs))(
            *(made._place(f"(){name(number)}") for number in range(self._count)))
        self.point(code._model)
        _keep_note(code._programs[:self._count])

    def point(self, model):
        """Point the library at the code, where it is there."""
        if self._native is None:
            return
        import ctypes

        model.native = ctypes.addressof(self._native)
        model.natives = self._count
        for place in range(CALLED):
            number = self._code._called.get(place)
            model.fast[place] = self._native[number] if number is not None and number < self._count else None


def _note(programs):
    """The name of the note that code for ``programs`` was made on this kind of computer.

    It is found without LLVM, which a solve that no code is made for does not load. Where the
    code itself was made for another processor, the build that the note asks for makes it again.
    """
    import sys

    return hashlib.sha256(f"lists|{ops.VERSION}|{key(programs)}|{sys.platform}|{sys.maxsize}".encode()).hexdigest()


def _kept(programs) -> bool:
    """Whether an earlier run made code for ``programs`` and left a note of it."""
    from fullflow.Engine.compiler import cache

    return bool(programs) and cache.has(_note(programs))


def _keep_note(programs) -> None:
    from fullflow.Engine.compiler import cache

    cache.save(_note(programs), b"made")
