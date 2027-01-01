"""The parts of SciPy that solvers use, each loaded the first time that something of it is asked for.

Loading all of them takes longer than many a script, and most solves need few.
"""

import ctypes
import importlib._bootstrap
import importlib.util
import os
import sys
import threading
from contextlib import contextmanager, nullcontext
from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES

import numpy as np

_loading = threading.RLock()
# Whether another thread that imports a package while it is being imported waits for the package
# that is there at the end. An older Python gives it the module it found first: the stand-in.
_WAITS = sys.version_info >= (3, 13)


def _alone(name):
    """The compiled module ``name`` of ``scipy.linalg``, without the rest of that package.

    LAPACK is in two files that load in 3 ms. Importing them the usual way brings in the
    package around them, and with it much of NumPy and SciPy, in about 100 ms. SciPy finds
    the file where it is when the package is imported later.
    """
    full = f"scipy.linalg.{name}"
    if full in sys.modules or "scipy.linalg" in sys.modules:
        return import_module(full)
    found = importlib.util.find_spec("scipy")
    folder = found and found.submodule_search_locations and found.submodule_search_locations[0]
    if not folder:
        return import_module(full)
    try:
        if "scipy" not in sys.modules and _WAITS:
            # Even the package itself takes 4 ms, for what the files do not need.
            with _stand_in(found):
                return _load(full, os.path.join(folder, "linalg"), name, folder)
    except Exception:
        # A SciPy whose files need its package first, as on Windows, where it says where its libraries are.
        sys.modules.pop(full, None)
    import scipy  # noqa: F401
    try:
        return _load(full, os.path.join(folder, "linalg"), name, folder)
    except Exception:
        # A SciPy that is built another way.
        sys.modules.pop(full, None)
        return import_module(full)


def _load(full, folder, name, top):
    """The compiled module ``full`` from ``folder``, with SciPy's shared part of Cython before it."""
    if "scipy._cyutility" not in sys.modules and _path(top, "_cyutility"):
        _from_file("scipy._cyutility", _path(top, "_cyutility"))
    path = _path(folder, name)
    if path is None:
        raise ImportError(full)
    return _from_file(full, path)


def _path(folder, name):
    return next((path for path in (os.path.join(folder, name + suffix) for suffix in EXTENSION_SUFFIXES)
                 if os.path.exists(path)), None)


def _from_file(full, path):
    spec = importlib.util.spec_from_file_location(full, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(full, None)
        raise
    return module


@contextmanager
def _stand_in(found):
    """An empty ``scipy`` for the files to find while they load, which is gone after.

    Cython's files ask for the package around their shared part. Another thread that
    imports SciPy meanwhile waits, as for any package that is being imported.
    """
    stand_in = importlib.util.module_from_spec(found)
    stand_in.__spec__._initializing = True
    lock = getattr(importlib._bootstrap, "_ModuleLockManager", None)
    with lock("scipy") if lock else nullcontext():
        if "scipy" in sys.modules:
            raise ImportError("scipy is being imported")
        sys.modules["scipy"] = stand_in
        try:
            yield
        finally:
            if sys.modules.get("scipy") is stand_in:
                del sys.modules["scipy"]


def lapack_address(name):
    """Address of SciPy's LAPACK routine ``name``, the one ``scipy.linalg`` calls."""
    with _loading:
        return capsule_address(_alone("cython_lapack").__pyx_capi__[name])


def capsule_name(capsule):
    """The C declaration of the routine in ``capsule``."""
    get = ctypes.pythonapi.PyCapsule_GetName
    get.restype, get.argtypes = ctypes.c_char_p, [ctypes.py_object]
    return get(capsule)


def capsule_address(capsule):
    """Where the routine in ``capsule`` lies."""
    get = ctypes.pythonapi.PyCapsule_GetPointer
    get.restype, get.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    return get(capsule, capsule_name(capsule))


class _Part:
    """Stands for a module, and gets what is asked of it from there."""

    def __init__(self, module, find=import_module):
        self.__dict__.update(_module=module, _find=find)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        with _loading:
            value = getattr(self._find(self._module), name)
        self.__dict__[name] = value
        return value


linalg = _Part("scipy.linalg")
lapack = _Part("_flapack", _alone)
sparse = _Part("scipy.sparse")
sparse_linalg = _Part("scipy.sparse.linalg")
optimize = _Part("scipy.optimize")
differences = _Part("scipy.optimize._numdiff")


def lu_factor(matrix, check_finite=True):
    """(factors, pivots) of a matrix of floats, as ``scipy.linalg.lu_factor`` gives them, and whether a pivot is zero."""
    matrix = np.asarray(matrix, dtype=float)
    if check_finite and not np.isfinite(matrix).all():
        raise ValueError("array must not contain infs or NaNs")
    if not matrix.size:
        return (np.empty_like(matrix), np.arange(0, dtype=np.int32)), False
    factors, pivots, info = lapack.dgetrf(matrix)
    if info < 0:
        raise ValueError(f"illegal value in argument {-info} of LAPACK's dgetrf")
    return (factors, pivots), info > 0


def lu_solve(factors, right):
    """The solution for ``right`` from what ``lu_factor`` gave first."""
    right = np.asarray(right, dtype=float)
    if not right.size:
        return np.empty_like(right)
    found, info = lapack.dgetrs(*factors, right)
    if info:
        raise ValueError(f"illegal value in argument {-info} of LAPACK's dgetrs")
    return found


def is_sparse(matrix) -> bool:
    """Whether ``matrix`` is one of SciPy's sparse ones."""
    return not isinstance(matrix, np.ndarray) and sparse.issparse(matrix)


class Solution(dict):
    """What a solver found, with names for its values, as SciPy's ``OptimizeResult`` has them."""

    __setattr__ = dict.__setitem__

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None
