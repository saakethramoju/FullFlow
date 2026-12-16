"""Compiled residuals and exact Jacobians for a scheduled network."""

from __future__ import annotations

import ctypes
import time

import numpy as np

from . import jit
from .context import Context, Layout
from .emit import DP, I32, I64, Array, Emitter, Scalar, Unsupported
from .library import Library
from .reader import Reader
from . import drivers

# Directions differentiated together in one call.
LANES = 8

_BUFFERS = ("values", "values_t", "previous", "second", "x", "x_t", "out", "out_t", "scalars")


class CompileFailure(Exception):
    """The network cannot be compiled; the reason names the place."""


def _steps(program):
    """(call, reassign) for each block of an ``EvaluationProgram``."""
    if program.unknown_writers:
        raise CompileFailure("a component writes a solver unknown")
    steps = []
    for number, block in enumerate(program.blocks):
        if block.cyclic:
            steps.append((program._namespace[f"b{number}"], False))
        else:
            steps.append((block.components[0].evaluate_states, False))
    return tuple(steps)


class Function:
    """One compiled function of the shared buffers."""

    def __init__(self, library, name, keep):
        self.library = library
        self.call = library.function(name, ctypes.c_int32, ctypes.c_void_p)
        self.keep = keep


class CompiledTransient:
    """Residual rows of an implicit step and their derivatives, as machine code."""

    def __init__(self, cache, program, rows):
        self.cache = cache
        self.program = program
        self.unknowns = tuple(program.unknowns)
        self.rows = rows
        self.steps = _steps(program)
        self.layout = Layout()
        self.lanes = max(1, min(LANES, len(self.unknowns)))
        started = time.perf_counter()
        self.plain, plain_context = self._build(0)
        if plain_context.known_reads & self.layout.written:
            # An attribute was read as fixed before the code was seen to change it.
            self.plain, plain_context = self._build(0)
        tangent_slots = set(self.layout.written)
        tangent_slots.update((id(state), "_value") for state in self.unknowns)
        self.derivative, derivative_context = self._build(self.lanes, tangent_slots)
        self.compile_seconds = time.perf_counter() - started
        self.contexts = (plain_context, derivative_context)
        self._allocate()

    # ---- Building ------------------------------------------------------------------
    def _build(self, width, tangent_slots=None):
        from llvmlite import ir

        module = jit.new_module("fullflow")
        function = ir.Function(module, ir.FunctionType(I32, [DP.as_pointer()]), "run")
        code = Emitter(function, width)
        b = code.builder
        pointers = {}
        for index, name in enumerate(_BUFFERS):
            with b.goto_block(code.entry):
                pointers[name] = b.load(b.gep(function.args[0], [I64(index)]))
        tangents = width > 0
        context = Context(self.layout, {
            "values": (pointers["values"], pointers["values_t"] if tangents else None),
            "previous": (pointers["previous"], None),
            "second": (pointers["second"], None),
        })
        context.tangent_slots = tangent_slots
        library = Library(context)
        reader = Reader(code, context, library)
        code.reader = reader
        code.context_hooks = (context.mark, context.reset)
        n = len(self.unknowns)
        x = Array("f", (n,), pointers["x"], pointers["x_t"] if tangents else None)
        out = Array("f", (self.rows,), pointers["out"], pointers["out_t"] if tangents else None)
        dt = code.load(Array("f", (1,), pointers["scalars"]), 0)
        dt.numpy = False
        try:
            reader.call(drivers.transient_residual,
                        [self.cache, self.steps, self.unknowns, x, dt, out])
        except Unsupported as error:
            raise CompileFailure(describe(error)) from None
        code.finish()
        library_code = jit.Library(module)
        for index, data in enumerate(context.constants):
            library_code.set_pointer(f"constant_{index}", data.ctypes.data)
        return Function(library_code, "run", context.constants), context

    def _allocate(self):
        sizes = self.layout.sizes
        n, m, k = len(self.unknowns), self.rows, self.lanes
        self.buffers = {
            "values": np.zeros(max(sizes["values"], 1)),
            "values_t": np.zeros(max(sizes["values"], 1) * k),
            "previous": np.zeros(max(sizes["previous"], 1)),
            "second": np.zeros(max(sizes["second"], 1)),
            "x": np.zeros(max(n, 1)),
            "x_t": np.zeros(max(n, 1) * k),
            "out": np.zeros(max(m, 1)),
            "out_t": np.zeros(max(m, 1) * k),
            "scalars": np.zeros(4),
        }
        self.pointers = (ctypes.c_void_p * len(_BUFFERS))(
            *(self.buffers[name].ctypes.data for name in _BUFFERS))
        self.address = ctypes.addressof(self.pointers)

    # ---- Running -----------------------------------------------------------------------
    def guards_hold(self):
        return all(context.guards_hold() for context in self.contexts)

    def load(self, dt):
        """Read the network's current values; False if the code no longer fits them."""
        if not self.guards_hold():
            return False
        self.buffers["scalars"][0] = dt
        return self.layout.gather(self.buffers)

    def residual(self, x):
        """Rows at ``x``, or None when Python must evaluate this point."""
        self.buffers["x"][:len(x)] = x
        if self.plain.call(self.address):
            return None
        return self.buffers["out"][:self.rows].copy()

    def jacobian(self, x):
        """(rows, d rows / d x) at ``x``, or None."""
        n, m, k = len(self.unknowns), self.rows, self.lanes
        buffers = self.buffers
        buffers["x"][:n] = x
        seeds = buffers["x_t"]
        jacobian = np.empty((m, n))
        rows = None
        for start in range(0, n, k):
            stop = min(start + k, n)
            seeds[:] = 0.0
            for j in range(start, stop):
                seeds[j * k + (j - start)] = 1.0
            buffers["values_t"][:] = 0.0
            if self.derivative.call(self.address):
                return None
            tangents = buffers["out_t"][:m * k].reshape(m, k)
            jacobian[:, start:stop] = tangents[:, :stop - start]
            if rows is None:
                rows = buffers["out"][:m].copy()
        return rows, jacobian

    def store(self):
        """Write the values of the last evaluation back into the States."""
        self.layout.scatter(self.buffers)


def describe(error):
    """Where compiling stopped, for the solver statistics."""
    where = getattr(error, "where", None)
    if where is None:
        return str(error)
    function, line = where
    code = function.__code__
    owner = getattr(function, "__qualname__", code.co_name)
    return f"{owner} ({code.co_filename.rsplit('/', 1)[-1]}, line {line}): {error}"


def compiled_transient(cache, program, rows):
    """The compiled residual for ``program``, or None; failures are remembered."""
    key = (id(program), rows)
    entry = cache.__dict__.get("_compiled_transient")
    if entry is not None and entry[0] == key:
        return entry[1]
    try:
        compiled = CompiledTransient(cache, program, rows)
        reason = None
    except CompileFailure as failure:
        compiled = None
        reason = str(failure)
    cache._compiled_transient = (key, compiled)
    cache._compiled_reason = reason
    return compiled
