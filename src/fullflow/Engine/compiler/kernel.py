"""One program of the step loop for every model.

The loop that takes steps is the same work whatever the model: it asks for the model's
rows, makes and solves matrices, and keeps what a step leaves. It is read once into a
program that knows no model. What the loop has to know of one, how many unknowns it has
and where each number lies, is in cells that the program reads as it runs, and the
model's own functions are called by name. A model then needs none of this read or
compiled for it: its cells are filled, and the program is pointed at its functions.

``Solvers.transient.stepping`` holds the loop and says what the cells are.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import zlib
from pathlib import Path

import numpy as np
from llvmlite import ir

from . import cache, drivers, jit
from .emit import D, DP, I1, I32, I64, Callee, Emitter, Record, Scalar, Table, Unsupported

# The two buffers the program reads besides a model's own: its cells, as whole numbers of
# 64 bits, and room for the arrays the loop makes for itself.
PLAN, SCRATCH = "plan", "scratch"
# The buffers a function of the step program is given, in their order; the last two are its own.
BUFFERS = ("values", "values_t", "previous", "second", "x", "x_t", "out", "out_t", "scalars",
           "held_out", "keep_values", "keep_previous", "keep_second", "work", PLAN, SCRATCH)
_I64P = I64.as_pointer()
I8P = ir.IntType(8).as_pointer()


class Cells:
    """Where each thing a plan holds lies among the cells, for the code that reads and for the code that fills."""

    def __init__(self, stepping):
        self.fields = {name: (kind, index) for index, (name, kind) in enumerate(stepping.FIELDS)}
        self.size = len(stepping.FIELDS)
        # The plans the loop is given, each of ``size`` cells, at the start of the cells.
        self.records = {name: (index + 1) * self.size for index, name in enumerate(stepping.RECORDS)}
        self.calls = frozenset(stepping.CALLS)
        # Then where each array the loop shares with Python starts, in the buffer of such arrays.
        self.work = (1 + len(stepping.RECORDS)) * self.size
        self.arrays = {name: (index, columns) for index, (name, columns) in enumerate(stepping.WORK)}
        # Then where each array of the loop's own starts, in the room for those; then the tables.
        self.sites = self.work + len(stepping.WORK)


class _Apart:
    """A function of the step code that is written once and called."""

    def __init__(self, function, kinds):
        self.function = function
        self.kinds = kinds
        self.result = None
        self.finished = False


class Kernel:
    """Reads the step code so that it fits every model."""

    def __init__(self, stepping, reader, buffers):
        self.cells = Cells(stepping)
        self.apart = frozenset(stepping.APART)
        self.reader = reader
        self.context = reader.context
        self.buffers = buffers                 # the names of the buffers a function is given, in their order
        self.functions = {}                    # function of the step code -> _Apart
        self.sites = []                        # the shape of each array the loop makes: numbers and names of fields
        self._site = {}                        # (function it is made in, line, column) -> its number
        self.symbols = {}                      # id of a 64-bit value -> the field it was read from
        self._kept = []                        # the values of ``symbols``, kept alive
        library = reader.library
        library.handlers[drivers.buffer] = self.buffer
        library.handlers[drivers.zeros] = self.zeros
        library.handlers[drivers.copy] = self.copy
        library.handlers[drivers.call] = self.called
        library.handlers[drivers.lu_factor] = self.lu_factor
        library.handlers[drivers.lu_solve] = self.lu_solve
        library.handlers[drivers.numbers] = lambda r, a, k: self.field(r, a[0], a[1])
        reader.kernel = self

    # ---- What a function is given ----------------------------------------------------------
    def pointer(self, code, name):
        """Where buffer ``name`` starts, read once where the function begins."""
        found = code.__dict__.setdefault("_buffers", {})
        if name not in found:
            b = code.builder
            with b.goto_block(code.entry):
                value = b.load(b.gep(code.function.args[0], [I64(self.buffers.index(name))]))
                if name == PLAN:
                    value = b.bitcast(value, _I64P)
            found[name] = value
        return found[name]

    def _cell(self, code, base, index):
        """The whole number in cell ``index`` of the cells that start at ``base``, read where the function begins."""
        b = code.builder
        with b.goto_block(code.entry):
            place = I64(base + index) if isinstance(base, int) else b.add(base, I64(index))
            return b.load(b.gep(self.pointer(code, PLAN), [place]))

    def field(self, reader, record, name):
        """What ``record`` holds under ``name``."""
        if not isinstance(record, Record):
            raise Unsupported("the step code reads the arrays it shares by their names")
        if name in record.found:
            return record.found[name]
        code = reader.code
        b = code.builder
        cells = self.cells
        if record.fields == "work":
            index, columns = cells.arrays[name]
            start = self._cell(code, cells.work, index)
            with b.goto_block(code.entry):
                pointer = b.gep(self.pointer(code, "work"), [start])
            width = None
            if columns is not None:
                owner = record.owner
                for part in columns.split("."):
                    owner = self.field(reader, owner, part)
                width = owner.value
            found = Table("f", pointer, width)
        elif name in cells.calls:
            found = Callee(name)
        elif name in cells.records:
            if not isinstance(record.base, int):
                raise Unsupported("a plan inside a plan that a function was given")
            found = Record("plan", record.base + cells.records[name])
        else:
            kind, index = cells.fields[name]
            value = self._cell(code, record.base, index)
            if kind == "i":
                found = Scalar("i", value)
                self.symbols[id(value)] = name
                self._kept.append(value)
            elif kind == "b":
                with b.goto_block(code.entry):
                    found = Scalar("b", b.icmp_signed("!=", value, I64(0)))
            elif kind == "f":
                with b.goto_block(code.entry):
                    found = Scalar("f", b.bitcast(value, D))
            else:
                # A table of whole numbers among the cells; ``kind`` names the length of its rows.
                with b.goto_block(code.entry):
                    pointer = b.gep(self.pointer(code, PLAN), [value])
                width = self.field(reader, record, kind[1:]).value if len(kind) > 1 else None
                found = Table("i", pointer, width)
        record.found[name] = found
        return found

    def buffer(self, reader, args, kwargs):
        """``drivers.buffer``: a whole buffer, of whatever length the model gives it."""
        return Table("f", self.pointer(reader.code, args[0]))

    def _room(self, reader, shape):
        """Room for an array of the loop's own: (where it starts, the 64-bit lengths of ``shape``).

        Each place in the code that makes one has room of its own, as large as the largest
        plan asks for: where it starts is a cell that is filled for the model.
        """
        code = reader.code
        b = code.builder
        node = self.context.node
        inside = reader.frames[-1].function
        if inside not in self.apart and inside.__name__ != code.function.name:
            # Written into its caller, its code may be there twice, and both would share the room.
            raise Unsupported(f"{inside.__name__} makes an array and is no function of its own")
        key = (code.function.name, getattr(node, "lineno", None), getattr(node, "col_offset", None), len(shape))
        names, lengths = [], []
        for item in shape:
            if isinstance(item, Scalar):
                name = self.symbols.get(id(item.value))
                if name is None:
                    raise Unsupported("an array of the step code whose length is no number of the plan")
                names.append(name)
                lengths.append(item.value)
            else:
                names.append(int(item))
                lengths.append(I64(int(item)))
        site = self._site.get(key)
        if site is None:
            site = self._site[key] = len(self.sites)
            self.sites.append(tuple(names))
        elif self.sites[site] != tuple(names):
            raise Unsupported("two arrays of the step code made at one place")
        start = self._cell(code, self.cells.sites, site)
        with b.goto_block(code.entry):
            pointer = b.gep(self.pointer(code, SCRATCH), [start])
        return pointer, lengths

    def zeros(self, reader, args, kwargs):
        """``drivers.zeros``: an array of the loop's own, of a length the plan gives."""
        shape = args[0] if isinstance(args[0], tuple) else (args[0],)
        if len(shape) > 2:
            raise Unsupported("an array of the step code with more than rows and columns")
        pointer, lengths = self._room(reader, shape)
        code = reader.code
        count = lengths[0] if len(lengths) == 1 else code.builder.mul(lengths[0], lengths[1])
        code.clear(pointer, count)
        return Table("f", pointer, lengths[1] if len(lengths) == 2 else None)

    def copy(self, reader, args, kwargs):
        """``drivers.copy``: a run of numbers from one table into another, as one move of memory."""
        target, source, start, stop = args
        if not isinstance(target, Table) or not isinstance(source, Table) or target.dtype != "f" or source.dtype != "f":
            raise Unsupported("a copy between two tables of numbers of the step code")
        code = reader.code
        b = code.builder

        def whole(value):
            return code.as_int(value).value if isinstance(value, Scalar) else I64(int(value))

        first, last = whole(start), whole(stop)
        count = b.sub(last, first)
        # Nothing where the run is empty, as a loop from ``start`` to ``stop`` does nothing.
        count = b.select(b.icmp_signed(">", count, I64(0)), count, I64(0))
        function = code.intrinsic("llvm.memcpy", [I8P, I8P, I64])
        b.call(function, [b.bitcast(b.gep(target.pointer, [first]), I8P), b.bitcast(b.gep(source.pointer, [first]), I8P),
                          b.mul(count, I64(8)), I1(0)])

    def called(self, reader, args, kwargs):
        """``drivers.call``: one of the model's functions, by the name the plan has for it."""
        (callee,) = args
        if not isinstance(callee, Callee):
            raise Unsupported("the step code calls the functions of a model by their names")
        code = reader.code
        b = code.builder
        kind = ir.FunctionType(I32, [DP.as_pointer()])
        status = b.call(self.context.linked(code, callee.name, 0, kind), [code.function.args[0]])
        return Scalar("i", b.sext(status, I64))

    def _square(self, reader, matrix):
        if not isinstance(matrix, Table) or matrix.columns is None or id(matrix.columns) not in self.symbols:
            raise Unsupported("LU of something that is no square table of the step code")
        return matrix.columns

    def _whole_numbers(self, reader, n):
        """Room for ``n`` whole numbers of 32 bits, which LAPACK counts in."""
        pointer, _ = self._room(reader, (Scalar("i", n),))
        return reader.code.builder.bitcast(pointer, I32.as_pointer())

    def lu_factor(self, reader, args, kwargs):
        from .library import _lapack

        matrix, pivots = args
        n = self._square(reader, matrix)
        code = reader.code
        b = code.builder
        whole = I32.as_pointer()
        size, info = code.alloca(I32), code.alloca(I32)
        b.store(b.trunc(n, I32), size)
        ipiv = self._whole_numbers(reader, n)
        kind = ir.FunctionType(ir.VoidType(), [whole, whole, DP, whole, whole, whole])
        b.call(self.context.linked(code, "lapack_dgetrf", _lapack("dgetrf"), kind),
               [size, size, matrix.pointer, size, ipiv, info])
        code.count_loop(n, lambda i: b.store(b.sitofp(b.sub(b.load(b.gep(ipiv, [i])), I32(1)), D),
                                             b.gep(pivots.pointer, [i])))
        return Scalar("i", b.sext(b.load(info), I64))

    def lu_solve(self, reader, args, kwargs):
        from .library import _lapack

        factors, pivots, rhs = args
        n = self._square(reader, factors)
        code = reader.code
        b = code.builder
        whole = I32.as_pointer()
        size, one, info = code.alloca(I32), code.alloca(I32), code.alloca(I32)
        b.store(b.trunc(n, I32), size)
        b.store(I32(1), one)
        ipiv = self._whole_numbers(reader, n)
        code.count_loop(n, lambda i: b.store(b.add(b.fptosi(b.load(b.gep(pivots.pointer, [i])), I32), I32(1)),
                                             b.gep(ipiv, [i])))
        trans = code.alloca(ir.IntType(8))
        b.store(ir.IntType(8)(ord("N")), trans)
        kind = ir.FunctionType(ir.VoidType(), [ir.IntType(8).as_pointer(), whole, whole, DP, whole, whole, DP,
                                               whole, whole])
        b.call(self.context.linked(code, "lapack_dgetrs", _lapack("dgetrs"), kind),
               [trans, size, one, factors.pointer, size, ipiv, rhs.pointer, size, info])
        return Scalar("i", b.sext(b.load(info), I64))

    # ---- Functions of their own ------------------------------------------------------------
    def takes(self, function):
        return function in self.apart

    def _kind(self, value):
        """What a function is given in ``value``'s place: it is written once, for values of these kinds."""
        if isinstance(value, Record):
            return ("r",)
        if isinstance(value, Table):
            if value.columns is None:
                return ("t", value.dtype, None)
            # A table of rows and columns goes with the length of its rows, and with the field
            # of the plan that length is: room of its own is made by that name.
            name = self.symbols.get(id(value.columns))
            if name is None:
                raise Unsupported("a table of rows and columns whose rows are no number of the plan")
            return ("t", value.dtype, name)
        if isinstance(value, Scalar):
            return (value.kind,)
        if isinstance(value, bool):
            return ("b",)
        if isinstance(value, int):
            return ("i",)
        if isinstance(value, float):
            return ("f",)
        raise Unsupported(f"a function of the step code is given a {type(value).__name__}")

    @staticmethod
    def _types(kind):
        if kind[0] == "r":
            return [I64]
        if kind[0] == "t":
            return [DP if kind[1] == "f" else _I64P] + ([I64] if kind[2] else [])
        return [{"f": D, "i": I64, "b": I1}[kind[0]]]

    def _given(self, code, value, kind):
        """``value`` as the 64-bit values, pointers and numbers a function is called with."""
        if kind[0] == "r":
            return [I64(value.base) if isinstance(value.base, int) else value.base]
        if kind[0] == "t":
            return [value.pointer] + ([value.columns] if kind[2] else [])
        if isinstance(value, Scalar):
            if kind[0] == "f":
                return [code.as_float(value).value]
            if kind[0] == "i":
                return [code.as_int(value).value]
            return [code.truth(value)]
        return [{"f": D, "i": I64, "b": I1}[kind[0]](value)]

    def call(self, reader, function, args, kwargs):
        """``function(*args)`` as a call of the one function that is made of it."""
        if kwargs:
            raise Unsupported("a function of the step code called with names")
        kinds = tuple(self._kind(value) for value in args)
        made = self.functions.get(function)
        if made is None:
            made = self._make(reader, function, kinds)
            if made.kinds != kinds:
                raise Unsupported(f"{function.__name__} was read for other kinds of values")
        elif not made.finished:
            raise Unsupported("a function of the step code that calls itself")
        elif made.kinds != kinds:
            raise Unsupported(f"{function.__name__} is called with other kinds of values than before")
        code = reader.code
        b = code.builder
        given = [code.function.args[0]]
        for value, kind in zip(args, kinds):
            given.extend(self._given(code, value, kind))
        result = code.__dict__.get("_result")
        if result is None:
            result = code._result = code.alloca(I64)
        code.fail_with(b.call(made.function, given + [result]))
        if made.result is None:
            return None
        kind, numpy = made.result
        value = b.load(result)
        if kind == "f":
            return Scalar("f", b.bitcast(value, D), None, numpy)
        if kind == "i":
            return Scalar("i", value, None, numpy)
        return Scalar("b", b.icmp_signed("!=", value, I64(0)), None, numpy)

    def _make(self, reader, function, kinds):
        """Write ``function`` for values of ``kinds``, as a function of the program's own."""
        outer = reader.code
        types = [DP.as_pointer()]
        for kind in kinds:
            types.extend(self._types(kind))
        made = ir.Function(outer.module, ir.FunctionType(I32, types + [_I64P]), "step" + function.__name__)
        made.linkage = "internal"
        code = Emitter(made, 0)
        code.small = True
        code.reader = reader
        code.context_hooks = outer.context_hooks
        entry = self.functions[function] = _Apart(made, kinds)
        values, place = [], 1
        for kind in kinds:
            if kind[0] == "r":
                values.append(Record("plan", made.args[place]))
            elif kind[0] == "t":
                columns = made.args[place + 1] if kind[2] else None
                if columns is not None:
                    self.symbols[id(columns)] = kind[2]
                    self._kept.append(columns)
                values.append(Table(kind[1], made.args[place], columns))
            else:
                # A number of Python: what divides by it looks for zero, as Python does.
                values.append(Scalar(kind[0], made.args[place]))
            place += len(self._types(kind))
        kept = reader.code, reader.frames, reader.merging, reader.masks, reader._tries
        reader.code, reader.frames, reader.merging, reader.masks, reader._tries = code, [], 0, (), []
        try:
            value = reader.read(function, values, {})
            b = code.builder
            if value is not None:
                if isinstance(value, Scalar):
                    entry.result = (value.kind, value.numpy)
                    stored = (b.bitcast(value.value, I64) if value.kind == "f"
                              else value.value if value.kind == "i" else b.zext(value.value, I64))
                elif isinstance(value, (bool, int, float)):
                    kind = "b" if isinstance(value, bool) else "i" if isinstance(value, int) else "f"
                    entry.result = (kind, False)
                    stored = I64(int(value)) if kind != "f" else b.bitcast(D(value), I64)
                else:
                    raise Unsupported(f"{function.__name__} gives a {type(value).__name__}")
                b.store(stored, made.args[-1])
            code.finish()
        finally:
            reader.code, reader.frames, reader.merging, reader.masks, reader._tries = kept
        entry.finished = True
        return entry


def read():
    """Read the step code into one program; (its text, the routines it calls by name, its arrays' shapes)."""
    from fullflow.Solvers.transient import stepping

    from .context import Context, Layout
    from .library import Library
    from .reader import Reader

    module = jit.new_module("fullflow")
    context = Context(Layout(), {})
    library = Library(context)
    kernel = None
    for name in stepping.ENTRIES:
        function = ir.Function(module, ir.FunctionType(I32, [DP.as_pointer()]), name)
        code = Emitter(function, 0)
        code.small = True
        if kernel is None:
            reader = Reader(code, context, library)
            kernel = Kernel(stepping, reader, BUFFERS)
        reader.code = code
        code.reader = reader
        code.context_hooks = (context.mark, context.reset)
        plan = Record("plan", 0)
        reader.call(getattr(stepping, name), [plan, Record("work", 0, plan)])
        code.finish()
    text = str(module)
    return text, tuple(context.links), tuple(kernel.sites)


_program = None
_cells = None
# What the kept program starts with, and what stands for the machine in it.
_MARK = b"fullflow step program 1\n"
_MACHINE = "the machine it runs on"
# Whether the program that comes with the package may be used; see ``refuse``.
_usable = True


def _files():
    """The files that decide the program: the step code, and the code that reads it."""
    import fullflow

    root = Path(fullflow.__file__).parent
    return sorted((root / "Engine" / "compiler").glob("*.py")) + [root / "Solvers" / "transient" / "stepping.py"]


def sources():
    """A digest of those files, the same whichever way a system ends their lines."""
    digest = hashlib.sha256()
    for path in _files():
        digest.update(path.name.encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def kept_file():
    """Where the program is kept with the package."""
    import fullflow

    return Path(fullflow.__file__).parent / "Solvers" / "transient" / "stepping.code"


def _whole(text, links, sites):
    """A digest of everything a kept program says: its text, what it calls and the shapes of its arrays."""
    said = json.dumps([list(links), [list(shape) for shape in sites]]).encode()
    return hashlib.sha256(said + b"\n" + text.encode()).hexdigest()


def _pack(found, digest):
    text, links, sites = found
    text = re.sub(r'^target triple = ".*"$', f'target triple = "{_MACHINE}"', text, count=1, flags=re.MULTILINE)
    head = json.dumps({"sources": digest, "links": list(links), "sites": [list(shape) for shape in sites],
                       "python": list(sys.version_info[:2]), "whole": _whole(text, links, sites)}).encode()
    return _MARK + head + b"\n" + zlib.compress(text.encode(), 9)


def _unpack(data, digest=None):
    """(text, links, sites) from ``_pack``; None for other bytes, or for a program of other files than ``digest``."""
    try:
        if not data or not data.startswith(_MARK):
            return None
        head, _, body = data[len(_MARK):].partition(b"\n")
        head = json.loads(head)
        if digest is not None and head["sources"] != digest:
            return None
        text = zlib.decompress(body).decode()
        links = tuple(str(link) for link in head["links"])
        sites = tuple(tuple(item if isinstance(item, int) else str(item) for item in shape) for shape in head["sites"])
        # The shapes say how much room the loop's own arrays get: one of them changed in the
        # file would let two arrays lie in the same place.
        if f'"{_MACHINE}"' not in text or head["whole"] != _whole(text, links, sites):
            return None
        return text.replace(f'"{_MACHINE}"', f'"{jit.triple()}"', 1), links, sites
    except (ValueError, KeyError, TypeError, zlib.error, UnicodeDecodeError, AttributeError):
        return None


def write():
    """Read the step code and keep its program with the package; where it was written.

    To be run after any change to the files of ``_files``. The program that is
    kept is used only while those files are the ones it was read from, so a
    change that is not followed by this costs a first solve the reading and
    nothing else.
    """
    path = kept_file()
    path.write_bytes(_pack(read(), sources()))
    return path


def program():
    """(the text of the step program, the routines it calls by name, the shapes of its own arrays).

    The program that comes with the package, where it was read from the files
    as they are now; else the one an earlier run read and kept in the folder
    of kept code; else it is read now, and kept there.
    """
    global _program
    if _program is None:
        digest = sources()
        found = None
        if _usable:
            try:
                found = _unpack(kept_file().read_bytes(), digest)
            except OSError:
                found = None
        if found is None:
            key = hashlib.sha256(f"step program 1 {digest} {jit.identity()}".encode()).hexdigest()
            found = _unpack(cache.load(key), digest)
            if found is None:
                found = read()
                cache.save(key, _pack(found, digest))
        _program = found
    return _program


def refuse():
    """Do without the program that comes with the package: LLVM, as it is here, cannot read its text."""
    global _program, _usable
    _program, _usable = None, False


def fill(plan, starts):
    """What the step program reads of a model: (its cells, how many numbers its own arrays take).

    ``starts`` says where each array the loop shares with Python starts in the
    buffer of such arrays. The cells hold ``plan`` and the plans it holds, then
    those starts, then where each array of the loop's own starts, then the
    tables of the plans.
    """
    global _cells
    from fullflow.Solvers.transient import stepping

    if _cells is None:
        _cells = Cells(stepping)
    cells = _cells
    sites = program()[2]
    records = [plan] + [getattr(plan, name, None) for name in stepping.RECORDS]
    head = [0] * (cells.sites + len(sites))
    tables = []
    position = len(head)
    for place, record in enumerate(records):
        if record is None:
            continue
        base = place * cells.size
        for name, (kind, index) in cells.fields.items():
            value = getattr(record, name, None)
            if value is None:
                continue
            if kind in ("i", "b"):
                head[base + index] = int(value)
            elif kind == "f":
                head[base + index] = int(np.array([value], dtype=np.float64).view(np.int64)[0])
            else:
                table = np.ascontiguousarray(value).astype(np.int64).ravel()
                head[base + index] = position
                tables.append(table)
                position += len(table)
    for name, (index, _) in cells.arrays.items():
        head[cells.work + index] = int(starts.get(name, 0))

    def largest(item):
        # An array of the loop's own serves every plan: it is as long as the longest asks for.
        if isinstance(item, int):
            return item
        return max(int(getattr(record, item, 0) or 0) for record in records if record is not None)

    room = 0
    for site, shape in enumerate(sites):
        head[cells.sites + site] = room
        room += max(math.prod(largest(item) for item in shape), 1)
    return np.concatenate([np.array(head, dtype=np.int64)] + tables), room
