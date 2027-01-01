"""The library of the evaluator and the step loop, loaded once for every model.

It is there before any model is: ``build`` makes it, and a release would
bring one for each system in its wheel. Loading it takes about a thousandth
of a second and needs no compiler.

``FULLFLOW_READY`` chooses how the trial runs: ``off`` leaves every model to
the code there was before, and ``llvmlite`` loads the same machine code
through ``llvmlite``, as a release without a library of its own would have to.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np

from fullflow.Engine.scipy_parts import lapack_address

HERE = Path(__file__).resolve().parent
# True leaves every model to the code that there was before, as ``FULLFLOW_READY=off`` does.
OFF = False
_engine = None
_missing = False


def name():
    """The file name of the library on this system."""
    return "ready" + {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")


_P, _I, _F = ctypes.c_void_p, ctypes.c_int64, ctypes.c_double
# The functions of ``director.c``: what each gives, and what it is given.
_DIRECTOR = {
    "director": (_P, (_I,) * 9), "director_begin": (None, (_P,)), "director_free": (None, (_P,)),
    "keep_settle": (None, (_P, _P, _P)), "recall_settle": (ctypes.c_int, (_P, _P, _P)),
    "keep_model": (None, (_P, _P, _P, _F)), "recall_model": (ctypes.c_int, (_P, _P, _P, _F)),
    "probe_recall": (None, (_P, _P, _P, ctypes.c_int, _F, _F)), "probe_keep": (None, (_P, _P, _P, ctypes.c_int, _F, _F)),
    "step": (ctypes.c_int, (_P,) * 6), "go": (ctypes.c_int, (_P,) * 9), "step_on": (ctypes.c_int, (_P,) * 5 + (ctypes.c_int,)),
    "matrices": (_I, ()),
}


class Engine:
    """The functions of the library: ``call`` runs a model's list of operations, ``loops`` are the step loop's."""

    def __init__(self, call, loops, sites, keep, address):
        self.call = call
        self.loops = loops
        self.sites = sites
        self._keep = keep
        # Where machine code that is made from the lists finds the operations it hands over; see ``native``.
        self.one = address("ready_one")
        for name, (gives, given) in _DIRECTOR.items():
            setattr(self, name, ctypes.CFUNCTYPE(gives, *given)(address("ready_" + name)))
        # Forward derivatives of a list of operations; None for a library built before they were there.
        try:
            where = address("ready_derive")
        except AttributeError:
            where = None
        self.derive = ctypes.CFUNCTYPE(ctypes.c_int, _P, _I, _P, _I)(where) if where else None


# The routines of the C library that the operations call, in the order of ``engine.c``.
_ROUTINES = ("pow", "exp", "expm1", "log", "log10", "log2", "log1p", "sin", "cos", "tan", "asin", "acos", "atan",
             "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "erf", "erfc", "cbrt", "atan2", "hypot")


def _routines():
    """Where each of them lies for Python, and for the code that is made for a model; 0 where it is not found."""
    from fullflow.Engine.routines import math_address

    return (ctypes.c_void_p * len(_ROUTINES))(*[math_address(name) or 0 for name in _ROUTINES])


def _tell_routines(tell):
    """Tell the library where the routines lie, where it was not linked with the library that Python calls.

    On Windows a library brings a copy of the C library of its own, whose power
    may round the last digit in another way. Elsewhere it is linked with the one
    library of the system, and looking the routines up would only take time.
    """
    import sys

    if sys.platform == "win32":
        tell(_routines())


def _same_version(version):
    """Leave a library that was built for other operations than this FullFlow writes: it would give other numbers."""
    from . import ops

    if version() != ops.VERSION:
        raise OSError("built for other operations")


def _own_library(path):
    library = ctypes.CDLL(str(path))
    _same_version(ctypes.CFUNCTYPE(ctypes.c_int64)(("ready_version", library)))
    library.ready_link()
    library.ready_lapack(ctypes.c_void_p(lapack_address("dgetrf")), ctypes.c_void_p(lapack_address("dgetrs")))
    _tell_routines(library.ready_math)
    kind = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
    call = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int64)(("ready_call", library))
    loops = {name: kind(("ready_" + name, library)) for name in ("run", "attempt", "settle", "staged")}
    return call, loops, library, lambda name: ctypes.cast(getattr(library, name), ctypes.c_void_p).value


def _through_llvmlite(path):
    """The same machine code, loaded as ``llvmlite`` loads code that was kept."""
    from llvmlite import binding as llvm

    llvm.initialize_native_target()
    llvm.initialize_native_asmprinter()
    machine = llvm.Target.from_default_triple().create_target_machine()
    engine = llvm.create_mcjit_compiler(llvm.parse_assembly(""), machine)
    engine.add_object_file(str(path))
    engine.finalize_object()
    if not engine.get_function_address("ready_version"):
        raise OSError("built for other operations")
    _same_version(ctypes.CFUNCTYPE(ctypes.c_int64)(engine.get_function_address("ready_version")))
    ctypes.CFUNCTYPE(None)(engine.get_function_address("ready_link"))()
    ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(engine.get_function_address("ready_lapack"))(
        lapack_address("dgetrf"), lapack_address("dgetrs"))
    _tell_routines(ctypes.CFUNCTYPE(None, ctypes.c_void_p)(engine.get_function_address("ready_math")))
    kind = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
    call = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int64)(engine.get_function_address("ready_call"))
    loops = {name: kind(engine.get_function_address("ready_" + name)) for name in ("run", "attempt", "settle", "staged")}
    return call, loops, (engine, machine), engine.get_function_address


def engine():
    """The loaded library, or None where there is none for this system or the trial is switched off."""
    global _engine, _missing
    if OFF:
        return None
    if _engine is None and not _missing:
        way = os.environ.get("FULLFLOW_READY", "")
        try:
            if way == "off":
                raise OSError("switched off")
            said = json.loads((HERE / "ready.json").read_text())
            if way == "llvmlite":
                call, loops, keep, address = _through_llvmlite(HERE / "ready.o")
            else:
                call, loops, keep, address = _own_library(HERE / name())
            sites = tuple(tuple(item if isinstance(item, int) else str(item) for item in shape)
                          for shape in said["sites"])
            _engine = Engine(call, loops, sites, keep, address)
        except (OSError, ValueError, KeyError, AttributeError, ImportError):
            _missing = True
            if way != "off":
                warnings.warn("FullFlow's compiled library is missing or does not match its code, so models solve many "
                              "times slower. In a copy of the source, build it after each update with "
                              "\"python -m fullflow.Engine.ready.build\".", RuntimeWarning, stacklevel=2)
    return _engine


_cells = None


def fill(stepping, plan, starts):
    """What the step loop reads of a model: (its cells, how many numbers its own arrays take).

    The same cells as ``compiler.kernel.fill`` gives, with the shapes of the
    loop's own arrays as the library was built with them.
    """
    global _cells
    if _cells is None:
        size = len(stepping.FIELDS)
        fields = {name: (kind, index) for index, (name, kind) in enumerate(stepping.FIELDS)}
        work = (1 + len(stepping.RECORDS)) * size
        _cells = (size, fields, work, work + len(stepping.WORK))
    size, fields, work, first_site = _cells
    sites = engine().sites
    records = [plan] + [getattr(plan, name, None) for name in stepping.RECORDS]
    head = [0] * (first_site + len(sites))
    tables = []
    position = len(head)
    for place, record in enumerate(records):
        if record is None:
            continue
        base = place * size
        for name, (kind, index) in fields.items():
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
    for index, (name, _) in enumerate(stepping.WORK):
        head[work + index] = int(starts.get(name, 0))

    def largest(item):
        if isinstance(item, int):
            return item
        return max(int(getattr(record, item, 0) or 0) for record in records if record is not None)

    room = 0
    for site, shape in enumerate(sites):
        head[first_site + site] = room
        room += max(math.prod(largest(item) for item in shape), 1)
    return np.concatenate([np.array(head, dtype=np.int64)] + tables), room
