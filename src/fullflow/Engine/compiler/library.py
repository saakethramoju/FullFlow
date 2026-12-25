"""Builtins, ``math`` and NumPy over runtime numbers and arrays.

Each handler takes the reader, the positional and the keyword arguments and
returns a runtime value or a known Python object. Known arguments are run in
Python. Results follow Python and NumPy rules, including NumPy broadcasting
and the difference between views and copies.
"""

from __future__ import annotations

import array
import ast
import bisect
import builtins
import cmath
import collections
import ctypes
import functools
import math
import numbers
import operator
import sys
import types
import warnings

import numpy as np
from llvmlite import ir

from .emit import (TWO_KINDS, D, DP, I1, I32, I64, Array, Record, Scalar, Table, Unsupported, kinds_of,
                   of_two_kinds)
from .context import _same, followed, one_of_many, pin, value_kind
from .reader import (OPAQUE, LocalDict, LocalList, LocalOnce, LocalView, Unbound, _is_installed, change,
                     contains_runtime, runtime)
from .reader import _regions


def reader_region():
    """The region of code that is being read; see ``reader._regions``."""
    return _regions[-1]
from . import formulas, outside
from fullflow.System.State import State as _State


_PLAIN = (type(None), bool, int, float, complex, str, bytes, np.generic, np.ndarray, range, slice,
          types.FunctionType, types.BuiltinFunctionType, types.ModuleType, type, np.ufunc, np.dtype,
          type(Ellipsis))


# NumPy functions that write into an argument.
_CHANGES_ARGUMENTS = frozenset(
    function for function in (getattr(np, name, None) for name in (
        "copyto", "put", "place", "putmask", "fill_diagonal", "put_along_axis"))
    if function is not None)


def plain(value, depth=0):
    """True when Python can work on ``value`` without reading any State."""
    if isinstance(value, _PLAIN):
        if isinstance(value, np.ndarray):
            return value.dtype != object
        return True
    if depth < 6 and type(value) in (tuple, list, LocalList, frozenset, set):
        return all(plain(item, depth + 1) for item in value)
    if depth < 6 and type(value) in (dict, LocalDict):
        return all(plain(k, depth + 1) and plain(v, depth + 1) for k, v in value.items())
    return False


# What ``Library.made_formula`` gives for a function that makes no formula here.
_UNMADE = object()


def _written(value, name):
    """The function that a class of the model's own wrote for ``type(value).name``; None for a built-in
    one and for one of an installed package, which Python may call itself."""
    function = python_method(value, name)
    if function is None or _is_installed(function.__code__.co_filename):
        return None
    return function


def _falls_through(value, name) -> bool:
    """Whether ``type(value).name`` is the one that ``object`` gives every class."""
    for klass in type(value).__mro__:
        if name in klass.__dict__:
            return klass is object
    return True


def python_method(value, name):
    """The Python function behind ``type(value).name``, or None if it is built in."""
    for klass in type(value).__mro__:
        if name in klass.__dict__:
            attribute = klass.__dict__[name]
            if isinstance(attribute, types.FunctionType):
                return attribute
            return None
    return None


def seen_type(value):
    """``type(value)`` as the model's code sees it: a list or a dictionary it made is one of the reader's own classes."""
    kind = type(value)
    if kind is LocalList:
        return list
    if kind is LocalDict:
        return dict
    return kind


# What ``Library._asked`` gives where no class answers a comparison itself.
_NO_ANSWER = object()

# A number of Python's of each kind a runtime number may be.
_OF_KIND = {"b": True, "i": 1, "f": 1.0}


def representative(value):
    """A Python object of the same type as a runtime value."""
    if isinstance(value, Array):
        return np.zeros(value.shape, dtype={"f": float, "i": np.int64, "b": bool}[value.dtype])
    if value.kind == "f":
        return np.float64(0.0) if value.numpy else 0.0
    if value.kind == "i":
        return np.int64(0) if value.numpy else 0
    return np.bool_(False) if value.numpy else False


_BINARY_NAMES = {
    ast.Add: ("__add__", "__radd__"), ast.Sub: ("__sub__", "__rsub__"),
    ast.Mult: ("__mul__", "__rmul__"), ast.Div: ("__truediv__", "__rtruediv__"),
    ast.FloorDiv: ("__floordiv__", "__rfloordiv__"), ast.Mod: ("__mod__", "__rmod__"),
    ast.Pow: ("__pow__", "__rpow__"), ast.MatMult: ("__matmul__", "__rmatmul__"),
    ast.BitAnd: ("__and__", "__rand__"), ast.BitOr: ("__or__", "__ror__"),
    ast.BitXor: ("__xor__", "__rxor__"),
}
_OPERATOR_AST = {
    operator.add: ast.Add, operator.sub: ast.Sub, operator.mul: ast.Mult, operator.truediv: ast.Div,
    operator.floordiv: ast.FloorDiv, operator.mod: ast.Mod, operator.pow: ast.Pow,
    operator.matmul: ast.MatMult, operator.and_: ast.BitAnd, operator.or_: ast.BitOr,
    operator.xor: ast.BitXor,
}
_COMPARE_NAMES = {
    operator.lt: ("__lt__", "__gt__"), operator.le: ("__le__", "__ge__"),
    operator.gt: ("__gt__", "__lt__"), operator.ge: ("__ge__", "__le__"),
    operator.eq: ("__eq__", "__eq__"), operator.ne: ("__ne__", "__ne__"),
}
_COMPARE_SYMBOL = {operator.lt: "<", operator.le: "<=", operator.gt: ">", operator.ge: ">=",
                   operator.eq: "==", operator.ne: "!="}
_SYMBOL_OPERATOR = {v: k for k, v in _COMPARE_SYMBOL.items()}
_UNARY_NAMES = {ast.USub: "__neg__", ast.UAdd: "__pos__", ast.Invert: "__invert__"}

# A call of something that is not written in Python cannot be read: it is made while the code
# is made, with the values known then, and its result becomes part of the code. That is right
# only for a call that changes nothing and gives the same answer whenever it is made. These
# are the calls known to be so; any other is not compiled, and is made by Python when it is due.

# Functions of modules, beside those of ``math`` and NumPy, which ``known_result`` takes.
_RUNS_NOW = frozenset(
    [ord, chr, bin, hex, oct, ascii]
    + [getattr(operator, name) for name in (
        "add", "sub", "mul", "truediv", "floordiv", "mod", "pow", "neg", "pos", "abs", "eq", "ne", "lt", "le",
        "gt", "ge", "not_", "truth", "and_", "or_", "xor", "invert", "lshift", "rshift", "index", "getitem",
        "contains", "countOf", "indexOf", "concat", "is_", "is_not", "matmul")]
    + [getattr(bisect, name) for name in ("bisect", "bisect_left", "bisect_right")]
    + [function for function in vars(cmath).values() if isinstance(function, types.BuiltinFunctionType)])
# Kinds of value that cannot change: every method of theirs only reads.
_VALUE_KINDS = (str, bytes, int, float, complex, bool, tuple, frozenset, range, slice, type(None), np.generic, np.dtype)
# Builtin kinds whose class methods make a new value from their arguments.
_MAKES_VALUES = (dict, float, int, str, bytes, tuple, frozenset, complex)
# Methods that read a container and leave it as it is.
_SEQUENCE_READS = frozenset(("index", "count", "copy", "__getitem__", "__len__", "__contains__", "__iter__",
                             "__reversed__"))
_MAPPING_READS = frozenset(("get", "keys", "values", "items", "copy", "__getitem__", "__len__", "__contains__",
                            "__iter__", "__reversed__"))
_READS = (
    (np.ndarray, frozenset((
        "all", "any", "argmax", "argmin", "argsort", "astype", "clip", "compress", "conj", "conjugate", "copy",
        "cumprod", "cumsum", "diagonal", "dot", "flatten", "item", "max", "mean", "min", "nonzero", "prod",
        "ravel", "repeat", "reshape", "round", "searchsorted", "squeeze", "std", "sum", "swapaxes", "take",
        "tobytes", "tolist", "trace", "transpose", "var", "view", "__getitem__", "__len__", "__contains__",
        "__iter__", "__array__", "__float__", "__int__", "__bool__", "__index__"))),
    (list, _SEQUENCE_READS),
    (collections.deque, _SEQUENCE_READS),
    (dict, _MAPPING_READS),
    (types.MappingProxyType, _MAPPING_READS),
    ((set, frozenset), frozenset(("copy", "union", "intersection", "difference", "symmetric_difference",
                                  "issubset", "issuperset", "isdisjoint", "__contains__", "__len__", "__iter__"))),
    (array.array, frozenset(("index", "count", "tolist", "tobytes", "__getitem__", "__len__", "__contains__",
                             "__iter__"))),
    (bytearray, frozenset(("index", "count", "find", "rfind", "startswith", "endswith", "decode", "hex", "copy",
                           "__getitem__", "__len__", "__contains__", "__iter__"))),
)
# Functions of NumPy that write into an argument, change how NumPy works from then on, or
# read and write files: not for a call made while the code is made.
_NUMPY_NOT_NOW = frozenset((
    "copyto", "put", "place", "putmask", "fill_diagonal", "put_along_axis", "seterr", "geterr", "seterrcall",
    "geterrcall", "setbufsize", "getbufsize", "set_printoptions", "get_printoptions", "printoptions",
    "save", "savez", "savez_compressed", "savetxt", "load", "loadtxt", "genfromtxt", "fromfile", "fromregex",
    "memmap", "shuffle", "seed", "show_config", "info", "lookfor", "source", "empty", "empty_like"))


def _own_equality(value):
    """Whether the class of ``value`` says in Python when two of its objects are equal, or where one is filed."""
    return python_method(value, "__eq__") is not None or python_method(value, "__hash__") is not None


def runs_now(function):
    """Why a call of ``function``, which is not written in Python, is not made while the code is made; None where it is."""
    name = getattr(function, "__name__", "") or type(function).__name__
    owner = getattr(function, "__self__", None)
    if isinstance(function, functools._lru_cache_wrapper):
        wrapped = getattr(function, "__wrapped__", None)
        code = getattr(wrapped, "__code__", None)
        if code is not None and _is_installed(code.co_filename):
            # A helper of FullFlow or of an installed package that keeps its answers.
            return None
        return f"{name}, a function that keeps its answers: what it gives depends on what it was asked before"
    if owner is None or isinstance(owner, types.ModuleType):
        try:
            known = function in _RUNS_NOW
        except TypeError:
            known = False
        if known or isinstance(function, (np.ufunc, operator.itemgetter)):
            return None
        return f"call of {name}, which is not written in Python and not known to change nothing"
    if isinstance(owner, type):
        if owner in _MAKES_VALUES:
            return None
        return f"call of {owner.__name__}.{name}, which is not written in Python"
    if isinstance(owner, np.ufunc):
        return None if name in ("reduce", "accumulate", "outer", "reduceat") else f"{name} of a NumPy function"
    if isinstance(owner, _VALUE_KINDS):
        if isinstance(owner, (tuple, frozenset)) and name in _LOOKS_AT_VALUES and not plain(owner):
            return f"{name} of a {type(owner).__name__} of objects, which compares them by their own code"
        return None
    for kinds, names in _READS:
        if isinstance(owner, kinds):
            if name not in names:
                return f"{name} of a {type(owner).__name__}, which changes it or is not known to leave it as it is"
            if name in _LOOKS_AT_VALUES and not isinstance(owner, np.ndarray) and not plain(
                    list(owner) if not isinstance(owner, (dict, types.MappingProxyType)) else list(owner.keys())):
                return f"{name} of a {type(owner).__name__} of objects, which compares them by their own code"
            return None
    return f"{name} of a {type(owner).__name__}, which is not written in Python"

# Methods that only lay out what a list or a dictionary holds, whatever that is.
_LAYS_OUT = frozenset(("keys", "values", "items", "copy", "__len__", "__iter__", "__reversed__"))
# Methods of lists, tuples, dictionaries and sets that find a value by comparing it with others,
_COMPARES_ITEMS = frozenset(("count", "index", "remove", "sort", "__contains__"))
# and those that look a value up or take one as a key.
_LOOKS_AT_VALUES = _COMPARES_ITEMS | frozenset((
    "get", "setdefault", "pop", "add", "discard", "issubset", "issuperset", "union", "intersection",
    "difference", "symmetric_difference", "isdisjoint", "__getitem__", "fromkeys"))

# Element-wise NumPy functions of one argument and the emitter operation for each.
_UFUNC1 = {
    np.sqrt: "sqrt", np.exp: "exp", np.expm1: "expm1", np.log: "log", np.log10: "log10",
    np.log2: "log2", np.log1p: "log1p", np.sin: "sin", np.cos: "cos", np.tan: "tan",
    np.arcsin: "asin", np.arccos: "acos", np.arctan: "atan", np.sinh: "sinh", np.cosh: "cosh",
    np.tanh: "tanh", np.arcsinh: "asinh", np.arccosh: "acosh", np.arctanh: "atanh",
    np.floor: "floor", np.ceil: "ceil", np.trunc: "trunc", np.rint: "roundeven",
    np.degrees: "degrees", np.radians: "radians", np.rad2deg: "degrees", np.deg2rad: "radians",
    np.sign: "sign", np.cbrt: "cbrt", np.fabs: "fabs",
}
_MATH1 = {
    math.sqrt: "sqrt", math.exp: "exp", math.expm1: "expm1", math.log10: "log10", math.log2: "log2",
    math.log1p: "log1p", math.sin: "sin", math.cos: "cos", math.tan: "tan", math.asin: "asin",
    math.acos: "acos", math.atan: "atan", math.sinh: "sinh", math.cosh: "cosh", math.tanh: "tanh",
    math.asinh: "asinh", math.acosh: "acosh", math.atanh: "atanh", math.erf: "erf",
    math.erfc: "erfc", math.fabs: "fabs", math.degrees: "degrees", math.radians: "radians",
}
if hasattr(math, "cbrt"):
    _MATH1[math.cbrt] = "cbrt"


_NUMPY_KINDS = {np.dtype(np.float64): "f", np.dtype(np.int64): "i", np.dtype(np.bool_): "b"}


class Library:
    """Handlers for functions, operators, indexing and iteration."""

    def __init__(self, context):
        self.context = context
        self.handlers = {}
        self.component_drivers = {}     # id(component) -> (function, arguments) run for evaluate_states
        self._saved_tangents = {}       # (id(code), id(block)) -> derivatives after the last pass
        self.accepted_rates = False     # derivatives read what an accepted step stored
        self.fresh = {}                 # id -> fixed arrays the code made itself, which nothing else holds
        self._ufunc_kinds = {}          # (ufunc, kinds of its operands) -> the kind NumPy gives, None for another
        self._iterators = {}            # id -> (an iterator the code made with ``iter``, the region it was made in)
        self._made = {}                 # id -> (an object the code made by calling its class, the region it was made in)
        self._register()

    def mark_fresh(self, result, *sources):
        """Note ``result`` as a new array when it is not one of ``sources`` and owns its data."""
        if isinstance(result, np.ndarray) and result.base is None and not any(result is x for x in sources):
            self.fresh[id(result)] = result
        return result

    def is_fresh(self, array):
        return self.fresh.get(id(array)) is array

    def runtime_copy(self, reader, array):
        """A runtime array starting with the values of a fixed one."""
        if array.dtype.kind not in "biuf":
            raise Unsupported(f"array of {array.dtype}")
        code = reader.code
        result = code.new_array({"b": "b", "i": "i", "u": "i", "f": "f"}[array.dtype.kind], array.shape)
        code.copy_into(result, self.constant_array(reader, array))
        return result

    # ---- Dispatch ------------------------------------------------------------
    def handler(self, function):
        try:
            found = self.handlers.get(function)
        except TypeError:
            return None
        if found is None and isinstance(function, np.ufunc) and _is_special(function):
            found = self.handlers[function] = self._special(function)
        return found

    def known_result(self, function, args, kwargs):
        """``function(*args)`` computed now, for NumPy and math functions of known values.

        NotImplemented when the call needs runtime values or may change an argument.
        """
        module = getattr(function, "__module__", None) or ""
        if not (module == "math" or module == "numpy" or module.startswith("numpy.")):
            return NotImplemented
        bound = getattr(function, "__self__", None)
        if bound is not None and not isinstance(bound, (types.ModuleType, np.ndarray, np.generic, type)):
            # A method of an object, such as a polynomial: what it gives depends on what the object
            # holds, which is read through the method's own code or not at all.
            return NotImplemented
        try:
            changes = function in _CHANGES_ARGUMENTS
        except TypeError:
            # An object that is called and cannot be looked up, such as a polynomial of NumPy.
            return NotImplemented
        if changes or "out" in kwargs or getattr(function, "__name__", "") in _NUMPY_NOT_NOW:
            return NotImplemented
        if not (plain(list(args)) and plain(kwargs)):
            return NotImplemented
        return self.mark_fresh(function(*args, **kwargs), *args, *kwargs.values())

    def _register(self):
        h = self.handlers
        for function, name in _MATH1.items():
            h[function] = self._math1(name)
        for function, name in _UFUNC1.items():
            h[function] = self._ufunc1(name)
        h[math.log] = self.math_log
        h[math.floor] = self._math_round("floor")
        h[math.ceil] = self._math_round("ceil")
        h[math.trunc] = self._math_round("trunc")
        h[math.atan2] = lambda r, a, k: self.scalar2(r, a, k, lambda c, x, y: c.atan2(x, y))
        h[math.hypot] = self.math_hypot
        h[math.copysign] = lambda r, a, k: self.scalar2(r, a, k, lambda c, x, y: c.copysign(x, y))
        h[math.fmod] = lambda r, a, k: self.scalar2(r, a, k, lambda c, x, y: c.fmod(x, y))
        h[math.pow] = self.math_pow
        h[math.isnan] = lambda r, a, k: r.code.isnan(self.number(r, a[0]))
        h[math.isinf] = lambda r, a, k: r.code.isinf(self.number(r, a[0]))
        h[math.isfinite] = lambda r, a, k: r.code.isfinite(self.number(r, a[0]))
        h[math.isclose] = self.math_isclose
        h[np.arctan2] = self._ufunc2(lambda c, x, y: c.atan2(x, y, numpy=True))
        h[np.hypot] = self._ufunc2(lambda c, x, y: c.hypot(x, y, numpy=True))
        h[np.copysign] = self._ufunc2(lambda c, x, y: c.copysign(x, y, numpy=True))
        h[np.fmod] = self._ufunc2(lambda c, x, y: c.fmod(x, y, numpy=True))
        h[np.maximum] = self._ufunc2(lambda c, x, y: c.numpy_maximum(x, y))
        h[np.minimum] = self._ufunc2(lambda c, x, y: c.numpy_minimum(x, y))
        h[np.fmax] = self._ufunc2(self._fmax)
        h[np.fmin] = self._ufunc2(self._fmin)
        h[np.power] = self._ufunc2(lambda c, x, y: self._numpy_pow(c, x, y))
        h[np.add] = self._ufunc2(lambda c, x, y: self._numpy_scalar(c.add(x, y)))
        h[np.subtract] = self._ufunc2(lambda c, x, y: self._numpy_scalar(c.sub(x, y)))
        h[np.multiply] = self._ufunc2(lambda c, x, y: self._numpy_scalar(c.mul(x, y)))
        h[np.divide] = self._ufunc2(lambda c, x, y: c.div(self._np(x), self._np(y)))
        h[np.true_divide] = h[np.divide]
        h[np.square] = self._ufunc1_function(lambda c, x: self._numpy_scalar(c.mul(x, x)))
        h[np.negative] = self._ufunc1_function(lambda c, x: self._numpy_scalar(c.neg(x)))
        h[np.abs] = self._ufunc1_function(self._numpy_abs)
        h[np.absolute] = h[np.abs]
        h[np.isnan] = self._ufunc1_function(lambda c, x: self._numpy_bool(c.isnan(x)))
        h[np.isinf] = self._ufunc1_function(lambda c, x: self._numpy_bool(c.isinf(x)))
        h[np.isfinite] = self._ufunc1_function(lambda c, x: self._numpy_bool(c.isfinite(x)))
        h[np.logical_not] = self._ufunc1_function(lambda c, x: self._numpy_bool(c.logical_not(x)))
        h[np.logical_and] = self._ufunc2(lambda c, x, y: self._numpy_bool(
            Scalar("b", c.builder.and_(c.truth(x), c.truth(y)))))
        h[np.logical_or] = self._ufunc2(lambda c, x, y: self._numpy_bool(
            Scalar("b", c.builder.or_(c.truth(x), c.truth(y)))))
        for function, handler in h.items():
            if isinstance(function, np.ufunc) and hasattr(handler, "ufunc"):
                handler.ufunc = function
        h[np.clip] = self.np_clip
        h[np.where] = self.np_where
        h[np.array] = lambda r, a, k: self.np_array(r, a, k, copy=k.pop("copy", True))
        h[np.asarray] = lambda r, a, k: self.np_array(r, a, k, copy=False)
        h[np.asanyarray] = h[np.asarray]
        h[np.ascontiguousarray] = h[np.asarray]
        h[np.atleast_1d] = self.np_atleast_1d
        h[np.copy] = lambda r, a, k: self.copy(r, self.as_array(r, a[0]))
        h[np.zeros] = self._filled(0.0)
        h[np.ones] = self._filled(1.0)
        h[np.empty] = self._filled(0.0)
        h[np.full] = self.np_full
        h[np.zeros_like] = self._filled_like(0.0)
        h[np.ones_like] = self._filled_like(1.0)
        h[np.empty_like] = self._filled_like(0.0)
        h[np.full_like] = self.np_full_like
        h[np.float64] = self.np_float64
        h[np.int64] = self.np_int64
        h[np.bool_] = self.np_bool
        h[np.sum] = self._reduction("sum")
        h[np.prod] = self._reduction("prod")
        h[np.max] = self._reduction("max")
        h[np.amax] = h[np.max]
        h[np.min] = self._reduction("min")
        h[np.amin] = h[np.min]
        h[np.mean] = self._reduction("mean")
        h[np.all] = self._reduction("all")
        h[np.any] = self._reduction("any")
        h[np.argmax] = self._reduction("argmax")
        h[np.argmin] = self._reduction("argmin")
        h[np.cumsum] = self.np_cumsum
        h[np.diff] = self.np_diff
        h[np.dot] = lambda r, a, k: self.dot(r, a[0], a[1])
        h[np.matmul] = lambda r, a, k: self.matmul(r, a[0], a[1])
        h[np.inner] = lambda r, a, k: self.dot(r, a[0], a[1])
        h[np.vdot] = lambda r, a, k: self.dot(r, self.ravel(r, a[0]), self.ravel(r, a[1]))
        h[np.outer] = self.np_outer
        h[np.cross] = self.np_cross
        h[np.array_equal] = self.np_array_equal
        h[np.linalg.norm] = self.np_norm
        h[np.linalg.solve] = self.np_solve
        h[np.linalg.inv] = self.np_inv
        h[np.linalg.det] = self.np_det
        h[np.trace] = self.np_trace
        h[np.transpose] = lambda r, a, k: self.transpose(r, self.as_array(r, a[0]))
        h[np.reshape] = lambda r, a, k: self.reshape(r, self.as_array(r, a[0]), a[1] if len(a) > 1 else k["newshape"])
        h[np.ravel] = lambda r, a, k: self.ravel(r, a[0])
        h[np.concatenate] = self.np_concatenate
        h[np.split] = lambda r, a, k: self.np_split(r, a, k, equal=True)
        h[np.array_split] = lambda r, a, k: self.np_split(r, a, k, equal=False)
        h[np.hstack] = self.np_hstack
        h[np.vstack] = self.np_vstack
        h[np.stack] = self.np_stack
        h[np.column_stack] = self.np_column_stack
        h[np.block] = self.np_block
        h[np.interp] = self.np_interp
        h[np.polyval] = self.np_polyval
        h[np.searchsorted] = self.np_searchsorted
        h[np.diag] = self.np_diag
        h[np.isclose] = self.np_isclose
        h[np.allclose] = self.np_allclose
        h[np.round] = self.np_round
        h[np.around] = self.np_round
        h[np.shape] = lambda r, a, k: self.as_array(r, a[0]).shape if contains_runtime(a[0]) else np.shape(a[0])
        h[np.size] = lambda r, a, k: self.as_array(r, a[0]).size if contains_runtime(a[0]) else np.size(a[0])
        h[np.ndim] = lambda r, a, k: self.as_array(r, a[0]).ndim if contains_runtime(a[0]) else np.ndim(a[0])
        h[abs] = self.builtin_abs
        h[min] = self._builtin_extreme("min")
        h[max] = self._builtin_extreme("max")
        h[float] = self.builtin_float
        h[int] = self.builtin_int
        h[bool] = self.builtin_bool
        h[len] = self.builtin_len
        h[range] = self.builtin_range
        h[enumerate] = self.builtin_enumerate
        h[zip] = self.builtin_zip
        h[sum] = self.builtin_sum
        h[round] = self.builtin_round
        h[isinstance] = self.builtin_isinstance
        h[issubclass] = lambda r, a, k: issubclass(*a)
        h[type] = self.builtin_type
        h[getattr] = self.builtin_getattr
        h[hasattr] = self.builtin_hasattr
        h[any] = self._builtin_any_all(any)
        h[all] = self._builtin_any_all(all)
        h[list] = lambda r, a, k: LocalList(r.iterate(a[0]) if a else [])
        h[tuple] = lambda r, a, k: tuple(r.iterate(a[0]) if a else ())
        h[dict] = self.builtin_dict
        h[reversed] = self.builtin_reversed
        h[sorted] = self.builtin_sorted
        h[divmod] = lambda r, a, k: (r.binary(ast.FloorDiv, a[0], a[1]), r.binary(ast.Mod, a[0], a[1]))
        h[pow] = self.builtin_pow
        h[id] = self.builtin_id
        h[callable] = lambda r, a, k: callable(a[0]) if not runtime(a[0]) else False
        h[repr] = lambda r, a, k: self.text_of(r, a[0], "repr")
        h[str] = lambda r, a, k: self.text_of(r, a[0], "str") if len(a) == 1 and not k else (
            OPAQUE if contains_runtime((a, k)) else str(*a, **k))
        h[format] = lambda r, a, k: self.formatted(r, *a) if 1 <= len(a) <= 2 and not k else (
            OPAQUE if contains_runtime((a, k)) else format(*a, **k))
        h[iter] = self.builtin_iter
        h[next] = self.builtin_next
        h[map] = self.builtin_map
        h[filter] = self.builtin_filter
        for function, node in _OPERATOR_AST.items():
            h[function] = (lambda node: lambda r, a, k: r.binary(node, a[0], a[1]))(node)
        for function in _COMPARE_SYMBOL:
            h[function] = (lambda function: lambda r, a, k: self.compare_values(r, function, a[0], a[1]))(function)
        h[operator.neg] = lambda r, a, k: r.e_unary_value(ast.USub, a[0])
        h[operator.abs] = self.builtin_abs
        h[operator.getitem] = lambda r, a, k: self.getitem(r, a[0], a[1])
        h[operator.not_] = lambda r, a, k: r.logical_not(a[0])
        h[operator.truth] = self.builtin_bool
        h[object.__setattr__] = lambda r, a, k: self.context.set_attribute(r, a[0], a[1], a[2], direct=True)
        h[object.__getattribute__] = lambda r, a, k: self.context.get_attribute(r, a[0], a[1])
        h[bisect.bisect_right] = self._bisect("right")
        h[bisect.bisect] = h[bisect.bisect_right]
        h[bisect.bisect_left] = self._bisect("left")
        from fullflow.Solvers.rates import RateContext
        h[RateContext.rate] = self.state_rate
        from . import drivers
        from fullflow.Engine import tables
        h[drivers.number] = lambda r, a, k: self.context.attribute_slot(r, a[0], a[1])
        h[drivers.numbers] = lambda r, a, k: self.context.attribute_slot(r, a[0], a[1], arrays=True)
        h[drivers.optional] = lambda r, a, k: self.context.optional_slot(r, a[0], a[1])
        h[tables.table] = lambda r, a, k: self.context.table(r, *a)
        h[setattr] = lambda r, a, k: self.builtin_setattr(r, a)
        h[drivers.shift_history] = self.shift_history
        h[drivers.shift_histories] = self.shift_histories
        h[drivers.measure_rate] = self.measure_rate
        h[drivers.keep_rate] = self.keep_rate
        h[drivers.restart_rate] = self.restart_rate
        h[drivers.end_trial] = self.end_trial
        from fullflow.System.Components.Lookup import Lookup
        h[drivers.lookup_step] = self.lookup_step
        h[drivers.lookup_value] = self.lookup_value
        h[Lookup._extract_output_value] = self.lookup_output
        h[drivers.record] = self.record
        h[drivers.start_derivatives] = self.start_derivatives
        h[drivers.derivative_change] = self.derivative_change
        h[drivers.buffer] = self.whole_buffer
        h[drivers.call] = self.compiled_call
        h[drivers.lu_factor] = self.lu_factor
        h[drivers.lu_solve] = self.lu_solve
        h[drivers.zeros] = self.new_zeros
        h[drivers.zero] = lambda r, a, k: Scalar("f", D(0.0), numpy=True)
        h[drivers.passes] = lambda r, a, k: _RuntimeRange(0, self._loop_bound(r, a[0]), 1)
        h[drivers.span] = lambda r, a, k: _RuntimeRange(self._loop_bound(r, a[0]), self._loop_bound(r, a[1]), 1)

    def state_rate(self, reader, args, kwargs):
        """``quantity.derivative`` in a transient step, with its history and step as runtime values."""
        from .rates import rate_view
        from fullflow.Solvers import rates as module

        context, node = args
        view = rate_view(context)
        key = id(node)
        name = f"{'accepted' if self.accepted_rates else 'case'}_{key}"
        case = getattr(view, name)
        self.context._guard(view, name, case)
        if case[0] == "value":
            return case[1]
        source = node.source
        if case[0] == "zero":
            return reader.call(module._zero_like, [reader.call(module._current, [source])])
        if case[0] == "direct":
            item = context.direct[id(source)]
            return reader.call(module._numeric, [reader.call(context.cache._derivative_value, [item])])
        if case[0] == "held":
            return self.context.attribute_slot(reader, view, f"known_{key}", arrays=True)
        if case[0] == "runtime":
            mode = self.context.attribute_slot(reader, view, f"mode_{key}")
            known = self.context.attribute_slot(reader, view, f"known_{key}", arrays=True)
            current = reader.call(module._current, [source])
            history = self.context.attribute_slot(reader, view, f"history_{key}", arrays=True)
            step = self.context.attribute_slot(reader, view, "h")
            # Without the division check of Python floats: the difference may go unused.
            difference = reader.call(np.divide, [reader.binary(ast.Sub, current, history), step])
            if np.shape(known) != np.shape(difference):
                raise Unsupported("a stored rate of another shape")
            stored = reader.compare(ast.NotEq, mode, 0.0)
            return self.np_where(reader, [stored, known, difference], {})
        raise Unsupported(f"a derivative read in {case[0]}")

    def builtin_pow(self, reader, args, kwargs):
        if kwargs or len(args) not in (2, 3):
            raise Unsupported("pow with other arguments")
        if len(args) == 3 and args[2] is not None:
            # With a modulus: whole numbers only.
            return self._known_only("pow with a modulus", pow, args)
        return reader.binary(ast.Pow, args[0], args[1])

    def builtin_id(self, reader, args, kwargs):
        if contains_runtime(args):
            raise Unsupported("id of a runtime value")
        if id(args[0]) in self.context.stand_ins:
            raise Unsupported("asking which object a settings object is whose numbers change between solves")
        # No equal copy has this number, and no other process has it for this object. FullFlow's
        # own code asks for such numbers to find things by, and for nothing else; a model's code
        # may work with them.
        pin(args[0])
        frame = reader.frames[-1] if reader.frames else None
        if not (getattr(getattr(frame, "function", None), "__module__", None) or "").startswith("fullflow."):
            self.context.numbered = True
        return id(args[0])

    def _known_only(self, name, function, args):
        if contains_runtime(args):
            raise Unsupported(f"{name} of a runtime value")
        return function(*args)

    # ---- Converting arguments --------------------------------------------------
    def value_of(self, reader, value):
        """A State-like object read for its value; others unchanged."""
        if runtime(value) or plain(value):
            return value
        if getattr(type(value), "_fullflow_state_like", False) or getattr(type(value), "_fullflow_state_array", False):
            return reader.attribute(value, "value")
        function = python_method(value, "__array__")
        if function is not None:
            return reader.inline(function, [value], {})
        return value

    def number(self, reader, value):
        """A Scalar, or a known Python number, from a number-like argument."""
        value = self.value_of(reader, value)
        if isinstance(value, Scalar):
            return value
        if isinstance(value, Array):
            if value.size != 1:
                raise TypeError("only length-1 arrays can be converted to Python scalars")
            return reader.code.load(value, 0)
        if isinstance(value, (bool, int, float, np.number, np.bool_)):
            return self.scalar_constant(reader, value)
        function = python_method(value, "__float__")
        if function is not None:
            return self.number(reader, reader.inline(function, [value], {}))
        raise Unsupported(f"expected a number, got {type(value).__name__}")

    def scalar_constant(self, reader, value):
        if isinstance(value, (np.bool_, bool)):
            scalar = reader.code.constant(bool(value))
            scalar.numpy = isinstance(value, np.bool_)
            return scalar
        if isinstance(value, (np.integer, int)):
            return reader.code.constant(int(value), numpy=isinstance(value, np.integer))
        if isinstance(value, (np.floating, float)):
            return reader.code.constant(float(value), numpy=isinstance(value, np.floating))
        raise Unsupported(f"constant of type {type(value).__name__}")

    def constant_array(self, reader, value):
        return self.context.constant_array(reader, np.asarray(value))

    def as_array(self, reader, value):
        """An Array from an array-like argument (runtime or known)."""
        value = self.value_of(reader, value)
        if isinstance(value, Array):
            return value
        if isinstance(value, Scalar):
            array = reader.code.new_array(value.kind, ())
            reader.code.store(array, 0, value)
            return array
        if isinstance(value, (list, tuple)) and contains_runtime(value):
            return self.array_from_nested(reader, value)
        if isinstance(value, (list, tuple)):
            value = [self.value_of(reader, item) for item in value]
            if contains_runtime(value):
                return self.array_from_nested(reader, value)
        known = np.asarray(value)
        if known.dtype == object or known.dtype.kind not in "biuf":
            raise Unsupported(f"array of {known.dtype}")
        return self.constant_array(reader, known)

    def operand(self, reader, value):
        """Scalar, Array or known number for element-wise work."""
        value = self.value_of(reader, value)
        if runtime(value):
            return value
        if isinstance(value, (bool, int, float, np.number, np.bool_)):
            return value
        if isinstance(value, np.ndarray) and value.ndim == 0:
            return value[()]
        return self.as_array(reader, value)

    def array_from_nested(self, reader, value):
        """``np.array`` of nested lists of numbers, Scalars and Arrays."""
        code = reader.code

        def shape_of(item):
            item = self.value_of(reader, item)
            if isinstance(item, Array):
                return item.shape
            if isinstance(item, (list, tuple)):
                shapes = [shape_of(x) for x in item]
                if any(s != shapes[0] for s in shapes):
                    raise Unsupported("ragged array")
                return (len(item),) + (shapes[0] if shapes else ())
            if isinstance(item, np.ndarray):
                return item.shape
            return ()

        def kinds(item, out):
            item = self.value_of(reader, item)
            if isinstance(item, Array):
                out.add(item.dtype)
            elif isinstance(item, Scalar):
                out.add(item.kind)
            elif isinstance(item, (list, tuple)):
                for x in item:
                    kinds(x, out)
            else:
                kind = np.asarray(item).dtype.kind
                out.add({"b": "b", "i": "i", "u": "i", "f": "f"}.get(kind, "?"))
            return out

        shape = shape_of(value)
        found = kinds(value, set())
        if "?" in found:
            raise Unsupported("array of non-numbers")
        dtype = "f" if "f" in found else ("i" if "i" in found else "b")
        result = code.new_array(dtype, shape)
        flat = []

        def collect(item):
            item = self.value_of(reader, item)
            if isinstance(item, Array):
                for i in range(item.size):
                    flat.append((item, i))
            elif isinstance(item, (list, tuple)):
                for x in item:
                    collect(x)
            elif isinstance(item, np.ndarray):
                for x in item.ravel():
                    flat.append(x.item())
            else:
                flat.append(item)

        collect(value)
        for index, item in enumerate(flat):
            if isinstance(item, tuple):
                scalar = code.load(item[0], item[1])
            else:
                scalar = item if isinstance(item, Scalar) else self.scalar_constant(reader, item)
            code.store(result, index, scalar)
        return result

    # ---- Element-wise work -----------------------------------------------------
    def elementwise(self, reader, function, operands, dtype=None):
        """Apply ``function(code, *scalars)`` element by element with broadcasting."""
        code = reader.code
        operands = [self.operand(reader, item) for item in operands]
        arrays = [item for item in operands if isinstance(item, Array)]
        if not arrays:
            scalars = [item if isinstance(item, Scalar) else self.scalar_constant(reader, item) for item in operands]
            return function(code, *scalars)
        try:
            shape = np.broadcast_shapes(*(item.shape for item in arrays))
        except ValueError as error:
            raise ValueError(str(error)) from None
        size = math.prod(shape)
        constants = [None if isinstance(item, (Array, Scalar)) else self.scalar_constant(reader, item)
                     for item in operands]
        if dtype is None:
            # The result type is found from the first element.
            probe = self._element_kinds(reader, function, operands, constants)
            dtype = probe
        result = code.new_array(dtype, shape)

        def body(index):
            scalars = []
            for item, constant in zip(operands, constants):
                if isinstance(item, Array):
                    scalars.append(code.load(item, self._broadcast_index(code, index, item.shape, shape)))
                elif isinstance(item, Scalar):
                    scalars.append(item)
                else:
                    scalars.append(constant)
            code.store(result, index, function(code, *scalars))

        code.count_loop(size, body)
        return result

    def _element_kinds(self, reader, function, operands, constants):
        """Kind of ``function``'s result, from a throwaway call on the element types."""
        code = reader.code
        mark = code.mark()
        try:
            scalars = []
            for item, constant in zip(operands, constants):
                if isinstance(item, Array):
                    zero = {"f": D(0.0), "i": I64(0), "b": I1(0)}[item.dtype]
                    scalars.append(Scalar(item.dtype, zero, numpy=True))
                elif isinstance(item, Scalar):
                    scalars.append(item)
                else:
                    scalars.append(constant)
            kind = function(code, *scalars).kind
        finally:
            code.reset(mark)
        return kind

    @staticmethod
    def _broadcast_index(code, index, shape, full):
        """Flat index into an operand of ``shape`` broadcast to ``full``."""
        if tuple(shape) == tuple(full):
            return index
        size = math.prod(shape)
        if size == 1:
            return 0
        offset = len(full) - len(shape)
        strides = []
        stride = 1
        for n in reversed(shape):
            strides.append(stride)
            stride *= n
        strides.reverse()
        full_strides = []
        stride = 1
        for n in reversed(full):
            full_strides.append(stride)
            stride *= n
        full_strides.reverse()
        if isinstance(index, int):
            total = 0
            for axis, n in enumerate(shape):
                if n == 1:
                    continue
                coordinate = (index // full_strides[axis + offset]) % full[axis + offset]
                total += coordinate * strides[axis]
            return total
        b = code.builder
        total = I64(0)
        for axis, n in enumerate(shape):
            if n == 1:
                continue
            coordinate = b.urem(b.udiv(index, I64(full_strides[axis + offset])), I64(full[axis + offset]))
            total = b.add(total, b.mul(coordinate, I64(strides[axis])))
        return total

    @staticmethod
    def _np(scalar):
        return Scalar(scalar.kind, scalar.value, scalar.tangent, numpy=True)

    @staticmethod
    def _numpy_scalar(scalar):
        scalar.numpy = True
        return scalar

    @staticmethod
    def _numpy_bool(scalar):
        scalar.numpy = True
        return scalar

    def _numpy_abs(self, code, x):
        if x.kind == "f":
            return code.unary("fabs", x, numpy=True)
        if x.kind == "b":
            return x
        b = code.builder
        value = code.as_int(x).value
        code._least(value)
        return Scalar("i", b.select(b.icmp_signed("<", value, I64(0)), b.neg(value), value), numpy=True)

    def _numpy_pow(self, code, x, y):
        if x.kind != "f" and y.kind != "f":
            raise Unsupported("integer power of arrays")
        return code.pow(self._np(x), self._np(y))

    def _fmax(self, code, x, y):
        b = code.builder
        x, y, _ = code.floats(x, y)
        pick = b.or_(b.fcmp_unordered("uno", y.value, y.value), b.fcmp_ordered("oge", x.value, y.value))
        return self._numpy_scalar(code.select(pick, x, y))

    def _fmin(self, code, x, y):
        b = code.builder
        x, y, _ = code.floats(x, y)
        pick = b.or_(b.fcmp_unordered("uno", y.value, y.value), b.fcmp_ordered("ole", x.value, y.value))
        return self._numpy_scalar(code.select(pick, x, y))

    def _math1(self, name):
        def handler(reader, args, kwargs):
            value = self.number(reader, args[0])
            return reader.code.unary(name, Scalar(value.kind, value.value, value.tangent, False))
        return handler

    def _math_round(self, name):
        def handler(reader, args, kwargs):
            value = self.number(reader, args[0])
            if value.kind != "f":
                return reader.code.as_int(value)
            result = reader.code.unary(name, value)
            return reader.code.as_int(result)
        return handler

    def math_log(self, reader, args, kwargs):
        x = self.number(reader, args[0])
        result = reader.code.unary("log", Scalar(x.kind, x.value, x.tangent, False))
        if len(args) > 1:
            base = reader.code.unary("log", Scalar(*self._parts(self.number(reader, args[1]))))
            result = reader.code.div(result, base)
        return result

    @staticmethod
    def _parts(scalar):
        return scalar.kind, scalar.value, scalar.tangent, False

    def math_hypot(self, reader, args, kwargs):
        code = reader.code
        values = [self.number(reader, a) for a in args]
        values = [Scalar(*self._parts(value)) for value in values]
        if len(values) == 2:
            return code.hypot(values[0], values[1])
        total = code.constant(0.0)
        for value in values:
            total = code.add(total, code.mul(value, value))
        return code.unary("sqrt", total)

    def math_pow(self, reader, args, kwargs):
        code = reader.code
        x = code.as_float(self.number(reader, args[0]))
        y = code.as_float(self.number(reader, args[1]))
        exponent = args[1] if isinstance(args[1], (int, float)) else None
        return code.pow(Scalar(*self._parts(x)), Scalar(*self._parts(y)), exponent)

    def math_isclose(self, reader, args, kwargs):
        code = reader.code
        a, c = self.number(reader, args[0]), self.number(reader, args[1])
        rel = self.number(reader, kwargs.get("rel_tol", 1e-9))
        absolute = self.number(reader, kwargs.get("abs_tol", 0.0))
        b = code.builder
        # Python refuses a tolerance below zero.
        code.fail(b.or_(code.compare("<", rel, code.constant(0.0)).value,
                        code.compare("<", absolute, code.constant(0.0)).value), "ValueError")
        a, c = code.as_float(a), code.as_float(c)
        difference = code.unary("fabs", code.sub(c, a))
        scale = code.python_max(code.unary("fabs", a), code.unary("fabs", c))
        limit = code.python_max(code.mul(rel, scale), absolute)
        equal = code.compare("==", a, c).value
        # An infinite number is close to itself alone, whatever the tolerances.
        finite = b.and_(code._finite(a.value), code._finite(c.value))
        close = b.and_(finite, code.compare("<=", difference, limit).value)
        return Scalar("b", b.or_(equal, close))

    def scalar2(self, reader, args, kwargs, function):
        x, y = self.number(reader, args[0]), self.number(reader, args[1])
        return function(reader.code, Scalar(*self._parts(x)), Scalar(*self._parts(y)))

    def _ufunc1(self, name):
        def one(code, x):
            if x.kind != "f" and name in ("floor", "ceil", "trunc", "roundeven"):
                # A whole number is its own floor; NumPy says what kind of number it comes back as.
                return x
            return code.unary(name, x, numpy=True)

        def handler(reader, args, kwargs):
            self._no_out(kwargs)
            return self.elementwise(reader, self._as_numpy_types(handler, one), [args[0]], dtype=None)
        handler.ufunc = None
        return handler

    def _ufunc1_function(self, function):
        def handler(reader, args, kwargs):
            self._no_out(kwargs)
            return self.elementwise(reader, self._as_numpy_types(handler, function), [args[0]])
        handler.ufunc = None
        return handler

    def _ufunc2(self, function):
        def handler(reader, args, kwargs):
            self._no_out(kwargs)
            return self.elementwise(reader, self._as_numpy_types(handler, function), [args[0], args[1]])
        handler.ufunc = None
        return handler

    def _as_numpy_types(self, handler, function):
        """``function`` with its result made the kind of number NumPy gives for operands of those kinds.

        NumPy decides the type of a result from the types that go in, not the same way
        in every version: the floor of a whole number is a whole number in one and a float
        in another, and a function of truth values is worked out in half precision. NumPy
        itself is asked, once for each combination of kinds. Where its answer is none of
        the three kinds of number the code has, the call is not compiled.
        """
        ufunc = handler.ufunc
        if ufunc is None:
            return function

        def typed(code, *operands):
            result = function(code, *operands)
            key = (ufunc, tuple((x.kind, bool(x.numpy)) for x in operands))
            if key not in self._ufunc_kinds:
                try:
                    with np.errstate(all="ignore"), warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        found = np.asarray(ufunc(*[representative(x) for x in operands])).dtype
                    self._ufunc_kinds[key] = _NUMPY_KINDS.get(found)
                except Exception:
                    self._ufunc_kinds[key] = None
            kind = self._ufunc_kinds[key]
            if kind is None:
                raise Unsupported(f"{ufunc.__name__} of numbers that NumPy does not work out as 64-bit numbers")
            if result.kind == kind:
                return self._np(result)
            if kind == "f":
                return self._np(code.as_float(result))
            if kind == "i":
                return self._np(code.as_int(result))
            return Scalar("b", code.truth(result), numpy=True)

        return typed

    @staticmethod
    def _no_out(kwargs):
        if kwargs:
            raise Unsupported(f"NumPy keyword arguments {sorted(kwargs)}")

    # ---- Operators ---------------------------------------------------------------
    def known_binary(self, reader, function, left, right):
        if plain(left) and plain(right):
            return self.mark_fresh(function(left, right), left, right)
        if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
            return self.binary(reader, _OPERATOR_AST[function], left, right)
        return self.dispatch_binary(reader, _OPERATOR_AST[function], left, right)

    def dispatch_binary(self, reader, op, left, right):
        """Python's operator protocol for objects that define it in Python."""
        name, reflected = _BINARY_NAMES[op]
        right_first = (type(right) is not type(left) and isinstance(right, type(left))
                       and python_method(right, reflected) is not None)
        attempts = [(right, reflected, left), (left, name, right)] if right_first else \
            [(left, name, right), (right, reflected, left)]
        for owner, method, other in attempts:
            if runtime(owner) or plain(owner):
                continue
            function = python_method(owner, method)
            if function is None:
                continue
            # Arithmetic of States is done where the code is read; see ``made_formula``.
            result = reader.inline(function, [owner, other], {})
            if result is not NotImplemented:
                return result
        raise Unsupported(f"operator {name} for {type(left).__name__} and {type(right).__name__}")

    unmade = _UNMADE

    def made_formula(self, reader, function, args, kwargs):
        """The State that ``function`` makes of ``args`` where it is one that makes a formula; ``_UNMADE`` otherwise.

        Arithmetic of States, and the methods of a State that give a live value,
        make a State that follows a formula. Nothing of that State depends on
        what the States hold now, so it is made here, as Python makes it at every
        evaluation of a property that writes such a formula.
        """
        maker = formulas.makers().get(function)
        if maker is None:
            return _UNMADE
        if maker[1] in formulas.PICKS and maker[0] != "State" and not (
                len(args) == 2 and not kwargs and type(args[1]) in (slice, tuple)):
            # One State of a group is the State itself, found by reading; a part of the group
            # is a group of its own, made here.
            return _UNMADE
        try:
            given = [self._operand(value) for value in args]
            named = {name: self._operand(value) for name, value in kwargs.items()}
            if maker[1] not in ("maximum", "minimum") and not (given and formulas.is_state(given[0][0])):
                # A method of a State, called on something else.
                return _UNMADE
            # A number or an array that is known only when the code runs: a State of the code's
            # own stands for it, and is given it here, before anything reads the formula.
            given = [self._placed(reader, found) for found in given]
            named = {name: self._placed(reader, found) for name, found in named.items()}
            made = formulas.make(function, [value for value, _ in given],
                                 {name: value for name, (value, _) in named.items()})
            for _, record in given + list(named.values()):
                if record[0] == "a":
                    # In Python the State holds this very array, and sees what is written into
                    # it afterwards; here it holds a copy. The array is the code's own no longer:
                    # code that goes on to write into it is left to Python.
                    self.fresh.pop(id(record[1]), None)
        except formulas.NotMade:
            # A State of a class of the model's own may do anything, and what cannot be given
            # here is no part of a formula made here: the function is read.
            return _UNMADE
        if made is not NotImplemented and not any(made is value for value, _ in given):
            self.context.formulas.append((made, function, [record for _, record in given],
                                          {name: record for name, (_, record) in named.items()}))
        return made

    def _operand(self, value):
        """(what a function that makes a formula is given for ``value``, what tells of it); see ``_placed``."""
        if not runtime(value):
            return formulas.operand(value, self._tied)
        if len(_regions) != 1:
            # Code that may or may not run, or runs several times, would give the State that
            # stands for the value now and then: Python makes a State of its own each time.
            raise formulas.NotMade("a formula of a value of the solve in code that may or may not run")
        if isinstance(value, Array):
            if value.dtype != "f" or not value.shape or value.size > formulas.PLACED:
                raise formulas.NotMade("a formula of an array of another kind")
        elif of_two_kinds(value) or value.kind not in ("f", "i"):
            raise formulas.NotMade("a formula of a value of another kind")
        return value, None

    def _placed(self, reader, found):
        value, record = found
        if record is not None:
            return found
        state, record = formulas.placed(value.shape if isinstance(value, Array) else ())
        # A State takes a whole number as a float.
        self.context.store_state(reader, state, value if isinstance(value, Array) or value.kind == "f"
                                 else reader.code.as_float(value))
        return state, record

    def _tied(self, array) -> bool:
        """Whether the code is made for the numbers that the fixed ``array`` holds.

        It is for an array the code made itself, for one that the code assumes
        the numbers of, by itself or inside a list, a tuple or a dictionary, and
        for a part of such an array, which holds what the whole holds there.
        """
        if self.is_fresh(array):
            return True
        whole = array
        while isinstance(whole.base, np.ndarray):
            whole = whole.base

        def holds(value, depth=0):
            if value is array or value is whole:
                return True
            if depth < 4 and type(value) in (list, tuple):
                return any(holds(item, depth + 1) for item in value)
            if depth < 4 and type(value) is dict:
                return any(holds(item, depth + 1) for item in value.values())
            return False

        return any(guard.digest is not None and holds(guard.value) for guard in self.context.guards.values())

    def binary(self, reader, op, left, right):
        if not runtime(left) and not plain(left) and not isinstance(left, (list, tuple)):
            return self.dispatch_binary(reader, op, left, right)
        if not runtime(right) and not plain(right) and not isinstance(right, (list, tuple)):
            return self.dispatch_binary(reader, op, left, right)
        if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)) or \
                (isinstance(left, (list, tuple)) and isinstance(right, int)) or \
                (isinstance(right, (list, tuple)) and isinstance(left, int)):
            result = _OPERATOR_FUNCTIONS[op](left, right)
            return LocalList(result) if isinstance(result, list) else result
        code = reader.code
        if op is ast.MatMult:
            return self.matmul(reader, left, right)
        for sequence, other in ((left, right), (right, left)):
            if isinstance(sequence, (list, tuple)) and isinstance(other, Scalar) and not other.numpy:
                # Python repeats a list by a whole number and refuses a float; only NumPy's numbers
                # take a list item by item.
                raise Unsupported("a list in one operation with a number that is known when the code runs")
        if isinstance(left, Array) or isinstance(right, Array) or \
                isinstance(left, (np.ndarray, list, tuple)) or isinstance(right, (np.ndarray, list, tuple)):
            return self.elementwise(reader, lambda c, x, y: self.scalar_binary(c, op, self._np(x), self._np(y)),
                                    [left, right])
        x = self.number(reader, left)
        y = self.number(reader, right)
        return self.scalar_binary(code, op, x, y, exponent=right if isinstance(right, (int, float)) else None)

    def scalar_binary(self, code, op, x, y, exponent=None):
        if x.kind == "b" and y.kind == "b" and op in (ast.Add, ast.Mult, ast.Sub) \
                and not (x.numpy or y.numpy) and (x.numpy is None or y.numpy is None):
            raise Unsupported("arithmetic of truth values that are NumPy's on one path and Python's on another")
        if x.kind == "b" and y.kind == "b" and (x.numpy or y.numpy) and op in (ast.Add, ast.Mult, ast.Sub):
            # Between truth values of which one is NumPy's, + is "or" and * is "and".
            if op is ast.Sub:
                raise TypeError("numpy boolean subtract, the `-` operator, is not supported")
            b = code.builder
            return Scalar("b", (b.or_ if op is ast.Add else b.and_)(x.value, y.value), numpy=True)
        if op is ast.Add:
            return code.add(x, y)
        if op is ast.Sub:
            return code.sub(x, y)
        if op is ast.Mult:
            return code.mul(x, y)
        if op is ast.Div:
            return code.div(x, y)
        if op is ast.FloorDiv:
            return code.floordiv(x, y)
        if op is ast.Mod:
            return code.mod(x, y)
        if op is ast.Pow:
            if x.kind != "f" and y.kind != "f" and exponent is None:
                raise Unsupported("integer power with a runtime exponent")
            if x.kind != "f" and y.kind != "f" and exponent is not None and exponent < 0:
                x = code.as_float(x)
            return code.pow(x, y, exponent)
        if op in (ast.BitAnd, ast.BitOr, ast.BitXor):
            b = code.builder
            numpy = x.numpy or y.numpy
            if x.kind == "b" and y.kind == "b":
                function = {ast.BitAnd: b.and_, ast.BitOr: b.or_, ast.BitXor: b.xor}[op]
                return Scalar("b", function(x.value, y.value), numpy=numpy)
            if "f" in (x.kind, y.kind):
                raise TypeError("unsupported operand type(s) for bitwise operation on floats")
            xi, yi = code.as_int(x), code.as_int(y)
            function = {ast.BitAnd: b.and_, ast.BitOr: b.or_, ast.BitXor: b.xor}[op]
            return Scalar("i", function(xi.value, yi.value), numpy=numpy)
        raise Unsupported(f"operator {op.__name__}")

    def known_unary(self, reader, op, operand):
        if plain(operand):
            return {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Not: operator.not_,
                    ast.Invert: operator.invert}[op](operand)
        if op is ast.Not:
            return reader.logical_not(operand)
        function = python_method(operand, _UNARY_NAMES[op])
        if function is None:
            raise Unsupported(f"unary {op.__name__} of {type(operand).__name__}")
        return reader.inline(function, [operand], {})

    def unary(self, reader, op, operand):
        code = reader.code
        if op is ast.UAdd:
            if isinstance(operand, Scalar) and operand.kind == "b":
                if operand.numpy is not False:
                    raise Unsupported("+ of one of NumPy's truth values")
                # Of a Python truth value it is the whole number 0 or 1.
                return code.as_int(operand)
            if isinstance(operand, Array) and operand.dtype == "b":
                raise Unsupported("+ of an array of truth values")
            return operand
        if op is ast.USub:
            if isinstance(operand, Array):
                if operand.dtype == "b":
                    raise TypeError("The numpy boolean negative, the `-` operator, is not supported")
                return self.elementwise(reader, lambda c, x: c.neg(x), [operand])
            number = self.number(reader, operand)
            if number.kind == "b" and number.numpy:
                raise TypeError("The numpy boolean negative, the `-` operator, is not supported")
            if number.kind == "b" and number.numpy is None:
                raise Unsupported("the negative of a truth value that is NumPy's on one path and Python's on another")
            return code.neg(number)
        if op is ast.Invert:
            if isinstance(operand, Array):
                return self.elementwise(reader, lambda c, x: self._invert(c, x), [operand])
            return self._invert(code, operand)
        raise Unsupported(f"unary {op.__name__}")

    @staticmethod
    def _invert(code, x):
        if x.kind == "b":
            if x.numpy is None:
                raise Unsupported("~ of a truth value that is NumPy's on one path and Python's on another")
            if x.numpy:
                return Scalar("b", code.builder.not_(x.value), numpy=True)
            return Scalar("i", code.builder.sub(I64(-1), code.builder.zext(x.value, I64)))
        if x.kind == "i":
            return Scalar("i", code.builder.not_(x.value), numpy=x.numpy)
        raise TypeError("bad operand type for unary ~: 'float'")

    def told_apart(self, value, *others):
        """The code asked whether ``value`` is one of ``others``: no equal copy stands for any of them from now on.

        Nothing is kept where the others are None, numbers or classes: a copy of
        ``value`` is as little one of those as ``value`` is.
        """
        if not one_of_many(value):
            return
        others = [other for other in others if one_of_many(other)]
        if not others:
            return
        stand_ins = self.context.stand_ins
        if stand_ins and any(id(item) in stand_ins for item in (value, *others)):
            # What the reader holds is a stand-in for an object whose numbers change, not the object.
            raise Unsupported("asking which object a settings object is whose numbers change between solves")
        held = self.context.state_objects
        mine = id(value) in held
        for other in others:
            theirs = id(other) in held
            if value is other or mine == theirs:
                pin(value)
                pin(other)
            else:
                # One of the two is what a State holds, and it is not the other object. No copy
                # that a restore puts into the State will be: only the other object itself would.
                pin(value if theirs else other)

    def known_compare(self, reader, function, left, right):
        if function in (operator.is_, operator.is_not):
            if left is not None and right is not None:
                self.told_apart(left, right)
            return function(left, right)
        if function in (operator.contains, ) or function.__name__ == "<lambda>":
            return self.contains_known(reader, function, left, right)
        if plain(left) and plain(right):
            if function in (operator.eq, operator.ne) and isinstance(left, types.FunctionType) \
                    and isinstance(right, types.FunctionType):
                # Two functions are equal when they are one function.
                self.told_apart(left, right)
            return function(left, right)
        return self.compare_values(reader, function, left, right)

    def contains_known(self, reader, function, left, right):
        if plain(left) and plain(right):
            if isinstance(left, types.FunctionType) and isinstance(right, (list, tuple, set, frozenset, dict)):
                self.told_apart(left, *(item for item in right if isinstance(item, types.FunctionType)))
            return function(left, right)
        negate = function(0, (1,))
        return self.contains(reader, left, right, negate)

    def _asked(self, reader, function, left, right):
        """What the classes of ``left`` and ``right`` answer to the comparison themselves; ``_NO_ANSWER`` when neither does."""
        for owner, other, name in ((left, right, _COMPARE_NAMES[function][0]),
                                   (right, left, _COMPARE_NAMES[function][1])):
            if runtime(owner) or plain(owner):
                continue
            method = python_method(owner, name)
            if method is None:
                if function is operator.ne and python_method(owner, "__eq__") is not None:
                    # A class that says when two of its objects are equal and leaves ``!=`` to
                    # Python: Python answers with what ``==`` says, the other way round.
                    result = reader.inline(python_method(owner, "__eq__"), [owner, other], {})
                    if result is not NotImplemented:
                        return reader.logical_not(result)
                continue
            result = reader.inline(method, [owner, other], {})
            if result is not NotImplemented:
                return result
        return _NO_ANSWER

    @staticmethod
    def _compares_itself(value) -> bool:
        """Whether ``value`` is an object of a class that writes a comparison of its own in Python.

        A State and anything that gives an array are read for their values, and a number
        of a class made from float or int compares as that number.
        """
        if runtime(value) or plain(value) or isinstance(value, (bool, int, float, complex, np.generic, list, tuple)):
            return False
        kind = type(value)
        if getattr(kind, "_fullflow_state_like", False) or getattr(kind, "_fullflow_state_array", False) \
                or python_method(value, "__array__") is not None:
            return False
        return any(python_method(value, name) is not None
                   for name in ("__lt__", "__le__", "__gt__", "__ge__", "__eq__", "__ne__"))

    def compare_values(self, reader, function, left, right):
        """Comparison following Python's protocol, for runtime or object operands."""
        found = self._asked(reader, function, left, right)
        if found is not _NO_ANSWER:
            return found
        if not contains_runtime(left) and not contains_runtime(right):
            if plain(left) and plain(right):
                return function(left, right)
            if function in (operator.eq, operator.ne):
                return function(self._equal(reader, left, right), True)
            raise Unsupported(f"comparison of {type(left).__name__}")
        return self.compare(reader, _COMPARE_SYMBOL[function], left, right)

    def _equal(self, reader, left, right):
        """``left == right`` for two known values of which one is not a plain number, name or list.

        Python asks the two kinds. A kind without a comparison of its own takes two values
        for equal when they are one object. Lists, tuples, dictionaries, sets, deques and
        simple namespaces, and the kinds made from them, compare what they hold; a date,
        a decimal number and other values that cannot change say it themselves. The answer
        has to be known while the code is made: True or False.
        """
        if left is right:
            return True
        if type(left).__eq__ is object.__eq__ and type(right).__eq__ is object.__eq__:
            # Objects without a comparison of their own are equal when they are one object.
            self.told_apart(left, right)
            return False
        for base in (list, tuple, collections.deque):
            if isinstance(left, base) or isinstance(right, base):
                if not (isinstance(left, base) and isinstance(right, base)) or len(left) != len(right):
                    return False
                # Item by item, as Python compares two lists.
                return all(self._known_equal(reader, x, y) for x, y in zip(left, right))
        if isinstance(left, (dict, types.MappingProxyType)) or isinstance(right, (dict, types.MappingProxyType)):
            if not (isinstance(left, (dict, types.MappingProxyType)) and isinstance(right, (dict, types.MappingProxyType))):
                return False
            if not plain(list(left)) or not plain(list(right)):
                raise Unsupported("comparing dictionaries whose keys are objects")
            if len(left) != len(right) or any(key not in right for key in left):
                return False
            if isinstance(left, collections.OrderedDict) and isinstance(right, collections.OrderedDict) \
                    and list(left) != list(right):
                # Two ordered dictionaries are equal only in the same order.
                return False
            return all(self._known_equal(reader, value, right[key]) for key, value in left.items())
        if isinstance(left, (set, frozenset)) or isinstance(right, (set, frozenset)):
            if not (isinstance(left, (set, frozenset)) and isinstance(right, (set, frozenset))):
                return False
            if not plain(list(left)) or not plain(list(right)):
                raise Unsupported("comparing sets of objects")
            return set(left) == set(right)
        if isinstance(left, types.SimpleNamespace) or isinstance(right, types.SimpleNamespace):
            if not (isinstance(left, types.SimpleNamespace) and isinstance(right, types.SimpleNamespace)):
                return False
            names = list(vars(left))
            if set(names) != set(vars(right)):
                return False
            # Each attribute is read as the code reads one, so that a change of it is seen.
            return all(self._known_equal(reader, reader.attribute(left, name), reader.attribute(right, name))
                       for name in names)
        # What is left is of kinds that are not written in Python and that hold nothing the code
        # reads apart from them: a name, a date, a decimal number, an object without a comparison
        # of its own against one of these. The two kinds answer as Python asks them.
        try:
            same = left == right
        except Exception:
            raise Unsupported(f"comparison of a {type(left).__name__} with a {type(right).__name__}") from None
        if type(same) not in (bool, np.bool_):
            raise Unsupported(f"comparison of a {type(left).__name__} with a {type(right).__name__}")
        return bool(same)

    def _known_equal(self, reader, x, y):
        if x is y:
            return True
        same = self.compare_values(reader, operator.eq, x, y)
        if runtime(same) or type(same) not in (bool, np.bool_):
            raise Unsupported("comparing lists that hold values of the solve")
        return bool(same)

    def compare(self, reader, symbol, left, right):
        code = reader.code
        if left is None or right is None or isinstance(left, str) or isinstance(right, str):
            # A number never equals None or a string.
            if symbol in ("==", "!="):
                return symbol == "!="
            raise TypeError("comparison with None")
        if self._compares_itself(left) or self._compares_itself(right):
            # Python asks the class that writes the comparison, not the number the object
            # would give as a float: the two need not say the same.
            found = self._asked(reader, _SYMBOL_OPERATOR[symbol], left, right)
            if found is not _NO_ANSWER:
                return found
            if contains_runtime((left, right)):
                if symbol in ("==", "!="):
                    # Neither says when the two are equal: they are not the same object.
                    return symbol == "!="
                raise TypeError(f"'{symbol}' not supported between instances of "
                                f"'{type(left).__name__}' and '{type(right).__name__}'")
        left = self.value_of(reader, left)
        right = self.value_of(reader, right)
        if not runtime(left) and not runtime(right) and not contains_runtime((left, right)):
            return self.compare_values(reader, _SYMBOL_OPERATOR[symbol], left, right)
        if isinstance(left, Array) or isinstance(right, Array) or isinstance(left, np.ndarray) \
                or isinstance(right, np.ndarray):
            return self.elementwise(reader, lambda c, x, y: self._numpy_bool(c.compare(symbol, x, y)),
                                    [left, right], dtype="b")
        if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
            if symbol in ("==", "!=") and isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
                if len(left) != len(right) or isinstance(left, tuple) != isinstance(right, tuple):
                    # A tuple is never equal to a list, whatever the two hold.
                    return symbol == "!="
                result = True
                for a, c in zip(left, right):
                    result = self.logical_and(reader, result, self.compare(reader, "==", a, c))
                return result if symbol == "==" else reader.logical_not(result)
            raise Unsupported("ordering of sequences with runtime items")
        x, y = self.number(reader, left), self.number(reader, right)
        result = code.compare(symbol, x, y)
        result.numpy = x.numpy or y.numpy
        return result

    def logical_and(self, reader, a, c):
        if not runtime(a):
            return c if a else a
        if not runtime(c):
            return a if c else c
        code = reader.code
        return Scalar("b", code.builder.and_(reader.truth(a), reader.truth(c)))

    def contains(self, reader, item, container, negate):
        code = reader.code
        if isinstance(container, (list, tuple, set, frozenset)):
            result = False
            if not runtime(item) and not plain(item):
                if contains_runtime(item) or item is OPAQUE:
                    raise Unsupported("looking for something that holds values of the solve")
                # Found among the others by which object it is, or by a comparison of its own.
                self.told_apart(item, *(candidate for candidate in container
                                        if not runtime(candidate) and not plain(candidate)))
            if isinstance(container, (set, frozenset)) and (runtime(item) or contains_runtime(list(container))):
                raise Unsupported("looking in a set for a value of the solve")
            for candidate in container:
                if not runtime(candidate) and not plain(candidate) and contains_runtime(candidate):
                    raise Unsupported("looking among things that hold values of the solve")
            if isinstance(container, (set, frozenset)) and not runtime(item) and _own_equality(item):
                raise Unsupported("looking in a set for an object that says itself what it is equal to")
            for candidate in container:
                if runtime(item) or runtime(candidate):
                    equal = self.compare(reader, "==", item, candidate)
                else:
                    # As Python looks: the same object, or an equal one by the comparison the two have,
                    # which is read where it is written in Python.
                    equal = item is candidate or self.compare_values(reader, operator.eq, item, candidate)
                    if not runtime(equal):
                        equal = bool(equal)
                if not runtime(equal) and equal:
                    result = True
                    break
                if runtime(equal):
                    result = equal if result is False else Scalar(
                        "b", code.builder.or_(reader.truth(result), reader.truth(equal)))
            return reader.logical_not(result) if negate else result
        if isinstance(container, (dict, LocalDict)):
            if contains_runtime(item) or item is OPAQUE or contains_runtime(list(container)):
                raise Unsupported("looking in a dictionary for a value of the solve")
            if not plain(item):
                if _own_equality(item) or any(_own_equality(key) for key in container if not plain(key)):
                    raise Unsupported("looking in a dictionary for an object that says itself what it is equal to")
                self.told_apart(item, *(key for key in container if not plain(key)))
            return (item not in container) if negate else (item in container)
        function = python_method(container, "__contains__")
        if function is not None:
            result = reader.inline(function, [container, item], {})
            return reader.logical_not(result) if negate else reader.boolean(result)
        raise Unsupported("membership test")

    # ---- Calls of known functions ------------------------------------------------
    def known_call(self, reader, function, args, kwargs):
        if not plain(list(args)) or not plain(dict(kwargs)):
            raise Unsupported(f"call of {getattr(function, '__name__', function)!r} with objects")
        why = runs_now(function)
        if why is not None or "out" in kwargs:
            raise Unsupported(why or "a call that writes into one of its arguments")
        bound = getattr(function, "__self__", None)
        if isinstance(bound, (list, tuple, dict, set, frozenset)):
            # A method of a list or a dictionary that holds values of the solve may only lay them
            # out or take one by its place: Python would compare the values themselves.
            name = getattr(function, "__name__", "")
            if isinstance(bound, dict):
                unknown = contains_runtime(list(bound)) or (name in _COMPARES_ITEMS and contains_runtime(list(bound.values())))
                allowed = _LAYS_OUT if contains_runtime(list(bound)) else _LAYS_OUT | {"get", "__getitem__"}
            else:
                unknown = contains_runtime(list(bound))
                allowed = _LAYS_OUT | {"__getitem__"}
            if unknown and name not in allowed:
                raise Unsupported(f"{name or 'a method'} of a {type(bound).__name__} that holds values of the solve")
        result = function(*args, **kwargs)
        owner = getattr(function, "__self__", None)
        if isinstance(owner, np.ndarray):
            # Array methods such as copy make arrays nothing else holds.
            return self.mark_fresh(result, owner, *args, *kwargs.values())
        return result

    def construct(self, reader, cls, args, kwargs):
        if issubclass(cls, BaseException):
            return OPAQUE
        if not contains_runtime(list(args)) and not contains_runtime(dict(kwargs)) \
                and plain(list(args)) and plain(dict(kwargs)):
            # Made now where no code of the model's own runs to make it.
            if (cls.__init__ is object.__init__ or not isinstance(cls.__init__, types.FunctionType)) \
                    and not isinstance(cls.__new__, types.FunctionType) and cls is not np.ndarray:
                made = cls(*args, **kwargs)
                if len(self._made) > 4096:
                    self._made.clear()
                # Kept with the region it was made in; see ``reader._regions``.
                self._made[id(made)] = (made, reader_region())
                return made
        raise Unsupported(f"creating a {cls.__name__} while evaluating")

    def made_elsewhere(self, owner) -> bool:
        """Whether the function made the object ``owner`` in another stretch of code than the one being read.

        What is given to it here would be given at every evaluation that gets here and
        stay with it at those that do not: the object is made once, when the code is read.
        """
        made = self._made.get(id(owner))
        return made is not None and made[0] is owner and made[1] != reader_region()

    def known_method(self, reader, owner, name, args, kwargs):
        if isinstance(owner, LocalList):
            if name == "append":
                change(owner)
                owner.append(args[0])
                return None
            if name == "extend":
                items = reader.iterate(args[0])
                change(owner)
                owner.extend(items)
                return None
            if name == "insert":
                change(owner)
                owner.insert(args[0], args[1])
                return None
            if name == "pop":
                change(owner)
                return owner.pop(*args)
            if name == "copy":
                return LocalList(owner)
            if name == "index" and not contains_runtime(args):
                return owner.index(*args)
        if isinstance(owner, (dict, list, tuple, set, frozenset)) and name in _LOOKS_AT_VALUES \
                and (contains_runtime(args) or any(a is OPAQUE for a in args)
                     or (name in _COMPARES_ITEMS and contains_runtime(list(owner) + list(owner.values())
                                                                      if isinstance(owner, dict) else list(owner)))):
            # Python would look for the value itself, which is known only when the code runs.
            raise Unsupported(f"{name} of a {type(owner).__name__} with a value of the solve")
        if isinstance(owner, (dict, set, frozenset)) and name in _LOOKS_AT_VALUES and any(
                not plain(a) and not runtime(a) and _own_equality(a) for a in args):
            raise Unsupported(f"{name} of a {type(owner).__name__} with an object that says itself what it is equal to")
        if isinstance(owner, LocalDict):
            if name in ("get", "keys", "values", "items", "setdefault", "pop", "update", "copy"):
                if name in ("update", "setdefault", "pop"):
                    change(owner)
                if name == "update":
                    owner.update(*args, **kwargs)
                    return None
                if name in ("keys", "values", "items"):
                    return LocalView(owner, name)
                result = getattr(owner, name)(*args, **kwargs)
                if name == "copy":
                    return LocalDict(result)
                return result
        if isinstance(owner, (list, dict, set)) and name in (
                "append", "extend", "insert", "pop", "remove", "clear", "update", "setdefault", "add",
                "discard", "sort", "reverse"):
            if not contains_runtime(args):
                return self.context.mutate_known(reader, owner, name, args, kwargs)
            self.context.refuse(owner, f"changing a {type(owner).__name__} with runtime values")
        if isinstance(owner, np.ndarray) and contains_runtime((args, kwargs)):
            return self.runtime_method(reader, self.constant_array(reader, owner), name, args, kwargs)
        if isinstance(owner, str) and name == "format" and contains_runtime((args, kwargs)):
            return OPAQUE
        return NotImplemented

    # ---- Attributes and methods of runtime values ----------------------------------
    def runtime_attribute(self, reader, owner, name):
        if isinstance(owner, Record):
            return reader.kernel.field(reader, owner, name)
        if isinstance(owner, Array):
            if name == "shape":
                return owner.shape
            if name == "size":
                return owner.size
            if name == "ndim":
                return owner.ndim
            if name == "T":
                return self.transpose(reader, owner)
            if name == "dtype":
                return representative(owner).dtype
            if name == "real":
                return owner
            if name == "flat":
                return self.ravel(reader, owner)
        if isinstance(owner, Scalar):
            if name == "real":
                return owner
            if name == "imag":
                return reader.code.constant(0.0)
            if name in ("shape", "ndim", "size") and owner.numpy:
                return {"shape": (), "ndim": 0, "size": 1}[name]
        raise Unsupported(f"attribute {name} of a runtime value")

    def runtime_method(self, reader, owner, name, args, kwargs):
        code = reader.code
        if isinstance(owner, Scalar):
            if name == "is_integer":
                x = code.as_float(owner)
                return code.compare("==", code.unary("floor", Scalar("f", x.value, None, True)), x)
            if name in ("item", "__float__", "conjugate"):
                return Scalar(owner.kind, owner.value, owner.tangent, False) if name != "__float__" \
                    else code.as_float(owner)
            if name == "copy":
                return owner
            if name in ("sum", "max", "min", "mean", "prod", "all", "any") and owner.numpy:
                return owner
            raise Unsupported(f"method {name} of a number")
        array = owner
        if name in ("sum", "prod", "max", "min", "mean", "all", "any", "argmax", "argmin"):
            return self.reduce(reader, name, array, *args, **kwargs)
        if name == "dot":
            return self.dot(reader, array, args[0])
        if name == "copy":
            return self.copy(reader, array)
        if name == "reshape":
            shape = args[0] if len(args) == 1 else tuple(args)
            return self.reshape(reader, array, shape)
        if name == "ravel":
            return self.ravel(reader, array)
        if name == "flatten":
            return self.copy(reader, self.ravel(reader, array))
        if name == "astype":
            kind = np.dtype(args[0]).kind
            dtype = {"f": "f", "i": "i", "u": "i", "b": "b"}.get(kind)
            if dtype is None:
                raise Unsupported(f"astype {args[0]}")
            return self.elementwise(reader, lambda c, x: self._convert(c, x, dtype), [array], dtype=dtype)
        if name == "item":
            if args:
                return self.getitem(reader, self.ravel(reader, array), args[0])
            if array.size != 1:
                raise ValueError("can only convert an array of size 1 to a Python scalar")
            scalar = code.load(array, 0)
            return Scalar(scalar.kind, scalar.value, scalar.tangent, False)
        if name == "tolist":
            if array.ndim == 0:
                return self.runtime_method(reader, array, "item", (), {})
            return LocalList(self.runtime_method(reader, item, "tolist", (), {}) if isinstance(item, Array)
                             else Scalar(item.kind, item.value, item.tangent, False)
                             for item in reader.iterate(array))
        if name == "transpose":
            return self.transpose(reader, array)
        if name == "clip":
            return self.np_clip(reader, [array] + list(args), kwargs)
        if name == "cumsum":
            return self.np_cumsum(reader, [array] + list(args), kwargs)
        if name == "fill":
            value = self.number(reader, args[0])
            if array.readonly:
                raise Unsupported("writing to a read-only array")
            code.count_loop(array.size, lambda i: code.store(array, i, value))
            self.context.wrote_array(reader, array)
            return None
        if name == "trace":
            return self.np_trace(reader, [array], {})
        if name == "nonzero":
            raise Unsupported("nonzero of a runtime array")
        raise Unsupported(f"array method {name}")

    @staticmethod
    def _convert(code, x, dtype):
        if dtype == "f":
            return Library._np(code.as_float(x))
        if dtype == "i":
            if x.kind == "f":
                # astype(int) truncates toward zero. Where the number is not one that 64 bits
                # hold, NumPy gives what the processor leaves: Python works that out.
                return Library._np(code.as_int(x))
            return Library._np(code.as_int(x))
        return Scalar("b", code.truth(x), numpy=True)

    # ---- Indexing --------------------------------------------------------------------
    def getitem(self, reader, owner, index):
        code = reader.code
        if isinstance(owner, Unbound):
            raise Unsupported(f"name {owner.name} is {owner.reason}")
        if isinstance(owner, Table):
            return code.item(owner, index)
        if owner is np.r_ and contains_runtime(index):
            return self.concatenate_r(reader, index)
        if not runtime(owner):
            if not contains_runtime(index) and (plain(owner) or isinstance(owner, (list, tuple, dict))) \
                    and plain(index):
                if isinstance(owner, (list, LocalList)) and isinstance(index, slice):
                    return LocalList(owner[index])
                if isinstance(index, types.FunctionType) and isinstance(owner, dict):
                    # A function as a key is found by which function it is.
                    self.told_apart(index, *(key for key in owner if isinstance(key, types.FunctionType)))
                if isinstance(owner, dict) and not plain(index) and (
                        _own_equality(index) or any(_own_equality(key) for key in owner if not plain(key))):
                    raise Unsupported("looking in a dictionary for an object that says itself what it is equal to")
                if isinstance(owner, dict) and getattr(type(owner), "__missing__", None) is not None \
                        and not dict.__contains__(owner, index):
                    # A defaultdict would put the key in, here and now and on every way.
                    self.context.refuse(owner, f"reading a key that a {type(owner).__name__} puts in when it is read")
                return owner[index]
            if isinstance(owner, np.ndarray) and owner.dtype.hasobject:
                if not contains_runtime(index) and plain(index):
                    return owner[index]
                if isinstance(index, Scalar) and owner.ndim == 1:
                    return self.select_item(reader, list(owner), index)
                raise Unsupported("runtime index into an array of objects")
            if not plain(owner) and not isinstance(owner, (list, tuple, dict)):
                function = python_method(owner, "__getitem__")
                if function is not None:
                    return reader.inline(function, [owner, index], {})
                if getattr(type(owner), "__class_getitem__", None) and isinstance(owner, type):
                    return owner[index]
                raise Unsupported(f"indexing a {type(owner).__name__}")
            if isinstance(owner, (list, tuple)):
                if isinstance(index, Scalar):
                    items = [self.value_of(reader, item) for item in owner]
                    if all(isinstance(item, (Scalar, bool, int, float, np.number)) for item in items):
                        found = self.getitem(reader, self.array_from_nested(reader, items), index)
                        if isinstance(found, Scalar):
                            # One of NumPy's numbers only where every item is; see ``merge_plan``.
                            kinds = {bool(item.numpy) if isinstance(item, Scalar) else isinstance(item, np.generic)
                                     for item in items}
                            numpy = kinds.pop() if len(kinds) == 1 else (None if found.kind == "b" else False)
                            found = Scalar(found.kind, found.value, found.tangent, numpy)
                        return found
                    return self.select_item(reader, owner, index)
                raise Unsupported("index into a list")
            if isinstance(owner, dict):
                raise Unsupported("dictionary lookup with a runtime key")
            if isinstance(owner, np.ndarray):
                owner = self.constant_array(reader, owner)
            else:
                raise Unsupported(f"indexing a {type(owner).__name__} with a runtime index")
        if isinstance(owner, Scalar):
            raise TypeError("a number cannot be indexed")
        return self.array_index(reader, owner, index)

    def select_item(self, reader, items, index):
        """``items[index]`` for a known sequence and a runtime index, by branches."""
        code = reader.code
        index = code.as_int(index)
        n = len(items)
        b = code.builder
        position = b.select(b.icmp_signed("<", index.value, I64(0)), b.add(index.value, I64(n)), index.value)
        code.fail(b.or_(b.icmp_signed("<", position, I64(0)), b.icmp_signed(">=", position, I64(n))), "IndexError")
        paths = []
        for k, item in enumerate(items):
            go, rest = code.branch(b.icmp_signed("==", position, I64(k)))
            code.goto(go)
            paths.append((code.position(), {"value": item}))
            code.goto(rest)
        code.fail_now("IndexError")
        merged = code.merge(paths, reader)["value"]
        if isinstance(merged, Unbound):
            raise Unsupported("items of different kinds chosen at runtime")
        return merged

    def _index_parts(self, reader, array, index):
        """Split an index into a known NumPy index and runtime integer offsets."""
        if not isinstance(index, tuple):
            index = (index,)
        index = tuple(self.value_of(reader, item) if not isinstance(item, (slice, type(None), type(Ellipsis)))
                      else item for item in index)
        known = []
        offsets = []
        axis = 0
        ellipsis_seen = False
        for item in index:
            if item is Ellipsis:
                ellipsis_seen = True
                consumed = sum(1 for x in index if x is not None and x is not Ellipsis
                               and not (isinstance(x, (Array, np.ndarray)) and getattr(x, "dtype", None) in ("b", np.bool_)))
                axis = array.ndim - (consumed - sum(1 for x in known if x is not None and x is not Ellipsis))
                known.append(Ellipsis)
                continue
            if isinstance(item, Scalar):
                if axis >= array.ndim:
                    raise IndexError("too many indices for array")
                offsets.append((axis, item))
                known.append(0)
                axis += 1
                continue
            if isinstance(item, Array):
                raise Unsupported("indexing with a runtime array")
            if isinstance(item, (list, tuple)) and contains_runtime(item):
                raise Unsupported("indexing with runtime values")
            known.append(item)
            if item is not None:
                axis += 1
        del ellipsis_seen
        return tuple(known), offsets

    def array_index(self, reader, array, index):
        code = reader.code
        if isinstance(index, Array) and index.dtype == "i" and len(array.shape) == 1 and index.size <= 16:
            # Gathering a few elements at runtime positions, one at a time.
            items = [self.array_index(reader, array, code.as_int(code.load(index, i))) for i in range(index.size)]
            gathered = code.new_array(array.dtype, index.shape, tangent=array.tangent is not None)
            for i, item in enumerate(items):
                code.store(gathered, i, item)
            return gathered
        known, offsets = self._index_parts(reader, array, index)
        if array.size == 0 and offsets:
            # Any runtime index is out of range; the code is read but never reached.
            if len(array.shape) != 1:
                raise Unsupported("a runtime index into an empty array")
            code.fail_now("IndexError")
            return self.scalar_constant(reader, {"f": 0.0, "i": 0, "b": False}[array.dtype])
        positions = np.arange(array.size, dtype=np.int64).reshape(array.shape)
        selected = positions[known if len(known) != 1 else known[0]]
        advanced = any(isinstance(item, (list, np.ndarray)) for item in known)
        offset = self._runtime_offset(code, array, offsets)
        if np.ndim(selected) == 0:
            flat = int(selected)
            where = flat if offset is None else code.builder.add(offset, I64(flat))
            return code.load(array, where)
        selected = np.asarray(selected)
        flat = selected.ravel()
        contiguous = flat.size == 0 or bool(np.all(np.diff(flat) == 1))
        if contiguous and not advanced:
            start = int(flat[0]) if flat.size else 0
            return self.view(code, array, start, selected.shape, offset)
        result = code.new_array(array.dtype, selected.shape, tangent=array.tangent is not None)
        self._gather(code, array, flat, offset, result)
        if not advanced:
            # A strided view in NumPy: reading is exact, writing through it is not.
            result.readonly = True
        return result

    def _runtime_offset(self, code, array, offsets):
        if not offsets:
            return None
        b = code.builder
        strides = []
        stride = 1
        for n in reversed(array.shape):
            strides.append(stride)
            stride *= n
        strides.reverse()
        total = I64(0)
        for axis, scalar in offsets:
            n = array.shape[axis]
            value = code.as_int(scalar).value if scalar.kind != "b" else None
            if value is None:
                raise Unsupported("boolean index")
            within = scalar.within if scalar.kind == "i" else None
            if within is not None and within[1] <= n:
                # A loop's counter that stays inside this axis: no index to wrap and none to refuse.
                position = value
            else:
                position = b.select(b.icmp_signed("<", value, I64(0)), b.add(value, I64(n)), value)
                code.fail(b.or_(b.icmp_signed("<", position, I64(0)), b.icmp_signed(">=", position, I64(n))),
                          "IndexError")
            total = b.add(total, b.mul(position, I64(strides[axis])))
        return total

    def view(self, code, array, start, shape, offset=None):
        b = code.builder
        where = I64(start) if offset is None else b.add(offset, I64(start))
        pointer = b.gep(array.pointer, [where]) if (offset is not None or start) else array.pointer
        tangent = None
        if array.tangent is not None and code.width:
            if offset is None and not start:
                tangent = array.tangent
            else:
                tangent = b.gep(array.tangent, [b.mul(where, I64(code.width))])
        result = Array(array.dtype, shape, pointer, tangent, array.readonly)
        self.context.note_view(array, result)
        return result

    def _gather(self, code, array, flat, offset, result):
        b = code.builder
        if flat.size <= 64 or offset is not None and flat.size <= 256:
            for k, position in enumerate(flat):
                where = int(position) if offset is None else b.add(offset, I64(int(position)))
                code.store(result, k, code.load(array, where))
            return
        table = self.context.index_table(code, flat)

        def body(k):
            position = b.load(b.gep(table, [k]))
            where = position if offset is None else b.add(offset, position)
            code.store(result, k, code.load(array, where))

        code.count_loop(flat.size, body)

    def setitem(self, reader, owner, index, value):
        code = reader.code
        if isinstance(owner, Table):
            code.set_item(owner, index, value if isinstance(value, Scalar) else self.scalar_constant(reader, value))
            return
        if isinstance(owner, (LocalList, LocalDict)) and not contains_runtime(index):
            change(owner)
            owner[index] = value
            return
        if not runtime(owner):
            if not plain(owner) and not isinstance(owner, (list, dict, tuple)):
                function = python_method(owner, "__setitem__")
                if function is not None:
                    reader.inline(function, [owner, index, value], {})
                    return
            if not contains_runtime(index) and not contains_runtime(value) and plain(value):
                self.context.mutate_known(reader, owner, "__setitem__", (index, value), {})
                return
            self.context.refuse(owner, f"assigning into a {type(owner).__name__}")
        if isinstance(owner, Scalar):
            raise TypeError("a number does not support item assignment")
        array = owner
        if array.readonly:
            raise Unsupported("writing through a strided view or into a constant")
        known, offsets = self._index_parts(reader, array, index)
        if array.size == 0 and offsets:
            # Any runtime index is out of range; the code is read but never reached.
            if len(array.shape) != 1:
                raise Unsupported("a runtime index into an empty array")
            code.fail_now("IndexError")
            return self.scalar_constant(reader, {"f": 0.0, "i": 0, "b": False}[array.dtype])
        positions = np.arange(array.size, dtype=np.int64).reshape(array.shape)
        selected = np.asarray(positions[known if len(known) != 1 else known[0]])
        offset = self._runtime_offset(code, array, offsets)
        flat = selected.ravel()
        value = self.operand(reader, value)
        b = code.builder
        if isinstance(value, Array):
            if value.size != flat.size or value.shape != selected.shape:
                try:
                    np.broadcast_shapes(value.shape, selected.shape)
                except ValueError:
                    raise ValueError("could not broadcast input array") from None
            if value.pointer is array.pointer or self.context.may_overlap(value, array):
                value = self.copy(reader, value)
        elif not isinstance(value, Scalar):
            value = self.scalar_constant(reader, value)
        if flat.size <= 64:
            for k, position in enumerate(flat):
                where = int(position) if offset is None else b.add(offset, I64(int(position)))
                item = value if isinstance(value, Scalar) else code.load(
                    value, self._broadcast_index(code, k, value.shape, selected.shape))
                code.store(array, where, item)
        else:
            contiguous = bool(np.all(np.diff(flat) == 1))
            table = None if contiguous else self.context.index_table(code, flat)
            first = int(flat[0])

            def body(k):
                if contiguous:
                    position = b.add(k, I64(first)) if isinstance(k, ir.Value) else I64(int(k) + first)
                else:
                    position = b.load(b.gep(table, [k]))
                where = position if offset is None else b.add(offset, position)
                item = value if isinstance(value, Scalar) else code.load(
                    value, self._broadcast_index(code, k, value.shape, selected.shape))
                code.store(array, where, item)

            code.count_loop(flat.size, body)
        self.context.wrote_array(reader, array)

    def assign_into(self, reader, target, value):
        """``target[...] = value`` for in-place operators."""
        if target is value:
            return
        self.setitem(reader, target, Ellipsis, value)

    # ---- Iteration ------------------------------------------------------------------
    def items(self, reader, value):
        if isinstance(value, (list, tuple, LocalList)):
            return list(value)
        if type(value) is LocalOnce:
            return list(value.take())
        if isinstance(value, (dict, LocalDict)):
            return list(value)
        if isinstance(value, (range, set, frozenset, str, bytes, np.ndarray, type({}.items()),
                              type({}.keys()), type({}.values()))):
            return list(value)
        if isinstance(value, types.GeneratorType):
            raise Unsupported("generator")
        if plain(value):
            return list(value)
        function = python_method(value, "__iter__")
        if function is not None:
            iterator = reader.inline(function, [value], {})
            if isinstance(iterator, types.GeneratorType) or not plain(iterator) and not hasattr(iterator, "__next__"):
                raise Unsupported("iteration through a generator")
            return list(iterator)
        if hasattr(type(value), "__iter__"):
            if not followed(value) and not isinstance(value, np.flatiter):
                # An iterator would be used up, and a container of a kind that is not followed
                # could change without the code being made again.
                raise Unsupported(f"going through a {type(value).__name__}, whose changes are not followed")
            return list(value)
        function = python_method(value, "__getitem__")
        if function is not None:
            raise Unsupported("iteration through __getitem__")
        raise TypeError(f"'{type(value).__name__}' object is not iterable")

    # ---- Cyclic blocks ------------------------------------------------------------------
    def _block_tangents(self, reader, block):
        """(tangent pointer, count) for each output of ``block`` that carries derivatives."""
        context = self.context
        pointer, tangents = context.buffers["values"]
        width = reader.code.width
        found = []
        states = []
        for state in block.writes:
            members = getattr(state, "_members", None)
            states.extend(members.flat if members is not None else (state,))
        for state in states:
            slot = context.layout.find(state, "_value")
            if slot is None or slot.kind != "f" or tangents is None or not context._has_tangent(slot):
                continue
            count = (math.prod(slot.shape) if slot.shape else 1) * width
            where = reader.code.builder.gep(tangents, [I64(slot.offset * width)]) if slot.offset else tangents
            found.append((where, count))
        return found

    def start_derivatives(self, reader, args, kwargs):
        code = reader.code
        if not code.width:
            return None
        parts = self._block_tangents(reader, args[0])
        total = sum(count for _, count in parts)
        saved = code.doubles(total)
        self._saved_tangents[(id(code), id(args[0]))] = saved
        code.memset_zero(saved, total)
        for where, count in parts:
            code.memset_zero(where, count)
        return None

    def derivative_change(self, reader, args, kwargs):
        code = reader.code
        if not code.width:
            return 0.0
        saved = self._saved_tangents.get((id(code), id(args[0])))
        if saved is None:
            raise Unsupported("derivatives of a cyclic block")
        b = code.builder
        largest = code.alloca(D)
        b.store(D(0.0), largest)
        offset = 0
        for where, count in self._block_tangents(reader, args[0]):
            start = offset

            def body(index, where=where, start=start):
                new = b.load(b.gep(where, [index if isinstance(index, ir.Value) else I64(index)]))
                at = b.gep(saved, [b.add(index, I64(start)) if isinstance(index, ir.Value) else I64(index + start)])
                old = b.load(at)
                b.store(new, at)
                size = b.call(code.intrinsic("llvm.fabs", [D]), [new])
                size = b.select(b.fcmp_ordered(">", size, D(1.0)), size, D(1.0))
                difference = b.call(code.intrinsic("llvm.fabs", [D]), [b.fsub(new, old)])
                # NaN counts as unsettled.
                ratio = b.fdiv(difference, size)
                current = b.load(largest)
                bigger = b.fcmp_unordered("uge", ratio, current)
                b.store(b.select(bigger, ratio, current), largest)

            code.count_loop(count, body)
            offset += count
        return Scalar("f", b.load(largest), None)

    def runtime_range(self, value):
        """(start, stop, step, element) for loops kept at runtime, or None."""
        if isinstance(value, _RuntimeRange):
            return value.start, value.stop, value.step, lambda reader, i: i
        if isinstance(value, range) and len(value) > 8:
            return value.start, value.stop, value.step, lambda reader, i: \
                i if runtime(i) else i
        if isinstance(value, Array) and value.ndim >= 1 and value.shape[0] > 8:
            return 0, value.shape[0], 1, lambda reader, i: self.getitem(reader, value, i)
        if isinstance(value, _RuntimeEnumerate):
            inner = self.runtime_range(value.iterable)
            if inner is None:
                return None
            start, stop, step, element = inner
            if not runtime(start) and not runtime(step) and start == 0 and step == 1:
                return start, stop, step, lambda reader, i: (i, element(reader, i))

            def numbered(reader, i):
                # The place of ``i`` in the range, which need not start at zero or go up by one.
                place = reader.binary(ast.FloorDiv, reader.binary(ast.Sub, i, start), step)
                return place, element(reader, i)

            return start, stop, step, numbered
        return None

    def harmless_context(self, manager):
        if isinstance(manager, np.errstate):
            # Harmless while it does not make NumPy raise: that is an error in Python where the
            # code would give NaN and go on. What it sets is asked of NumPy itself.
            try:
                with manager:
                    state = np.geterr()
            except Exception:
                return False
            return not any(state.get(kind) in ("raise", "call") for kind in ("divide", "over", "under", "invalid"))
        return type(manager).__name__ == "catch_warnings" and type(manager).__module__ == "warnings"

    # ---- Builtins -----------------------------------------------------------------------
    def builtin_abs(self, reader, args, kwargs):
        if formulas.is_state(args[0]):
            # Of a State it is what the State's own ``__abs__`` gives: a State that follows a formula.
            return reader.inline(python_method(args[0], "__abs__"), [args[0]], {})
        value = self.value_of(reader, args[0])
        if isinstance(value, Array):
            return self.elementwise(reader, self._numpy_abs, [value])
        if not runtime(value):
            if plain(value):
                return abs(value)
            function = python_method(value, "__abs__")
            if function is None:
                raise Unsupported("abs of an object")
            return reader.inline(function, [value], {})
        if of_two_kinds(value):
            if value.kind != "f" or value.numpy:
                raise Unsupported(f"abs of {TWO_KINDS}")
            result = reader.code.unary("fabs", value)
            kinds = frozenset("i" if kind == "b" else kind for kind in value.mixed)
            result.mixed = kinds if len(kinds) > 1 else None
            return result
        if value.kind == "f":
            return reader.code.unary("fabs", value)
        if value.numpy:
            return self._numpy_abs(reader.code, value)
        if value.kind == "b" and value.numpy is None:
            raise Unsupported("abs of a truth value that is NumPy's on one path and Python's on another")
        # Of a Python truth value it is the whole number 0 or 1.
        return Scalar("i", self._numpy_abs(reader.code, reader.code.as_int(value)).value)

    def _builtin_extreme(self, which):
        def handler(reader, args, kwargs):
            if kwargs.get("key") is not None:
                raise Unsupported(f"{which} with a key")
            items = list(args)
            if len(items) == 1:
                items = reader.iterate(items[0])
            if not items:
                if "default" in kwargs:
                    return kwargs["default"]
                raise ValueError(f"{which}() arg is an empty sequence")
            if not contains_runtime(items) and plain(items):
                return (min if which == "min" else max)(items)
            result = items[0]
            for item in items[1:]:
                # Python keeps the first item unless a later one is strictly better.
                better = self.compare(reader, "<" if which == "min" else ">", item, result)
                if not runtime(better):
                    result = item if better else result
                    continue
                result = self.choose(reader, better, item, result)
            return result
        return handler

    def choose(self, reader, condition, a, c):
        """``a if condition else c`` for two numbers or two same-shape arrays."""
        code = reader.code
        a, c = self.value_of(reader, a), self.value_of(reader, c)
        if isinstance(a, Array) or isinstance(c, Array):
            return self.np_where(reader, [condition, a, c], {})
        x = a if isinstance(a, Scalar) else self.scalar_constant(reader, a)
        y = c if isinstance(c, Scalar) else self.scalar_constant(reader, c)
        if x.kind != y.kind and "f" not in (x.kind, y.kind):
            x, y = code.as_int(x), code.as_int(y)
        result = code.select(reader.truth(condition), x, y)
        # Python gives the one or the other as it is: of the kind that one has.
        kinds = kinds_of(a) | kinds_of(c)
        result.mixed = kinds if len(kinds) > 1 else None
        return result

    def builtin_float(self, reader, args, kwargs):
        if not args:
            return 0.0
        value = self.value_of(reader, args[0])
        if not runtime(value):
            if plain(value):
                return float(value)
            function = python_method(value, "__float__")
            if function is None:
                raise Unsupported("float of an object")
            return self.builtin_float(reader, [reader.inline(function, [value], {})], {})
        scalar = self.number(reader, value)
        result = reader.code.as_float(scalar)
        return Scalar("f", result.value, result.tangent, False)

    def builtin_int(self, reader, args, kwargs):
        if not args:
            return 0
        value = self.value_of(reader, args[0])
        if not runtime(value):
            if plain(value):
                return int(*args)
            function = python_method(value, "__int__") or python_method(value, "__index__")
            if function is None:
                raise Unsupported("int of an object")
            return self.builtin_int(reader, [reader.inline(function, [value], {})], {})
        scalar = self.number(reader, value)
        if scalar.kind == "f":
            truncated = reader.code.unary("trunc", scalar)
            return Scalar("i", reader.code.as_int(truncated).value)
        return Scalar("i", reader.code.as_int(scalar).value)

    def builtin_bool(self, reader, args, kwargs):
        if not args:
            return False
        truth = reader.boolean(args[0])
        # Python's own truth value, also of one of NumPy's.
        return Scalar("b", truth.value) if isinstance(truth, Scalar) and truth.numpy else truth

    def builtin_len(self, reader, args, kwargs):
        value = args[0]
        if isinstance(value, Array):
            if not value.shape:
                raise TypeError("len() of unsized object")
            return value.shape[0]
        if isinstance(value, Scalar):
            raise TypeError("object of type 'float' has no len()")
        if plain(value) or isinstance(value, (list, tuple, dict, LocalList, LocalDict)):
            return len(value)
        function = python_method(value, "__len__")
        if function is not None:
            return reader.inline(function, [value], {})
        if not followed(value):
            raise Unsupported(f"the length of a {type(value).__name__}, whose changes are not followed")
        return len(value)

    def builtin_range(self, reader, args, kwargs):
        if not contains_runtime(args):
            return range(*[self._known_int(reader, a) for a in args])
        values = [reader.code.as_int(self.number(reader, a)) for a in args]
        if len(values) == 1:
            return _RuntimeRange(0, values[0], 1)
        if len(values) == 2:
            return _RuntimeRange(values[0], values[1], 1)
        if runtime(args[2]):
            raise Unsupported("range with a runtime step")
        step = operator.index(args[2])
        if step == 0:
            raise ValueError("range() arg 3 must not be zero")
        return _RuntimeRange(values[0], values[1], step)

    def _loop_bound(self, reader, value):
        """An integer loop bound as a runtime value, so the loop is kept."""
        value = self.value_of(reader, value)
        if not runtime(value):
            value = self.scalar_constant(reader, operator.index(value))
        return reader.code.as_int(value)

    def _known_int(self, reader, value):
        value = self.value_of(reader, value)
        if runtime(value):
            raise Unsupported("runtime integer")
        return operator.index(value)

    def builtin_enumerate(self, reader, args, kwargs):
        start = args[1] if len(args) > 1 else kwargs.get("start", 0)
        iterable = args[0]
        if self.runtime_range(iterable) is not None and start == 0:
            if isinstance(iterable, _RuntimeRange) or (isinstance(iterable, Array) and iterable.shape[0] > 8):
                return _RuntimeEnumerate(iterable)
        return LocalOnce(lambda: enumerate(reader.lazily(iterable), start))

    def builtin_zip(self, reader, args, kwargs):
        return LocalOnce(lambda: zip(*[reader.lazily(a) for a in args], **kwargs))

    def builtin_reversed(self, reader, args, kwargs):
        if type(args[0]) is LocalOnce:
            raise TypeError(f"'{type(args[0]).__name__}' object is not reversible")
        return LocalOnce(lambda: list(reversed(reader.iterate(args[0]))))

    def builtin_sum(self, reader, args, kwargs):
        total = args[1] if len(args) > 1 else kwargs.get("start", 0)
        array = self.value_of(reader, args[0])
        if isinstance(array, Array) and array.ndim == 1 and array.size > 16 and array.dtype in "fi":
            code = reader.code
            b = code.builder
            first = reader.binary(ast.Add, total, code.load(array, 0))
            running = code.new_array(first.kind if first.kind in "fi" else "f", ())
            code.store(running, 0, first)
            code.count_loop(array.size - 1, lambda i: code.store(
                running, 0, code.add(code.load(running, 0), code.load(array, _add(b, i, 1)))))
            return code.load(running, 0)
        items = reader.iterate(args[0])
        if sys.version_info < (3, 12):
            for item in items:
                total = reader.binary(ast.Add, total, item)
            return total
        # From version 3.12 on Python adds its own floats with a running correction of the
        # rounding. It starts on its whole numbers and goes over to that at the first float;
        # anything else, as one of NumPy's numbers, ends it for the rest of the items.
        # A whole number among the floats is added as it is up to version 3.13.
        way = "whole" if self._python_number(total, (int,), exact=True) else None
        if way is None:
            way = "floats" if self._python_number(total, (float,), exact=True) else "others"
        error = 0.0
        for item in items:
            item = self.value_of(reader, item)
            if way == "floats":
                if self._python_number(item, (float,), exact=True):
                    total, error = self._corrected(reader, total, error, item)
                    continue
                if self._python_number(item, (int,)):
                    if sys.version_info >= (3, 14):
                        # A whole number among them is added as a float, with the correction.
                        total, error = self._corrected(reader, total, error, self.builtin_float(reader, [item], {}))
                    else:
                        total = reader.binary(ast.Add, total, item)
                    continue
                total, way = self._with_correction(reader, total, error), "others"
            elif way == "whole" and not (self._python_number(item, (int,), exact=True)
                                         or self._python_number(item, (bool,))):
                total = reader.binary(ast.Add, total, item)
                way = "floats" if self._python_number(total, (float,), exact=True) else "others"
                continue
            total = reader.binary(ast.Add, total, item)
        if way == "floats":
            total = self._with_correction(reader, total, error)
        return total

    @staticmethod
    def _python_number(value, kinds, exact=False):
        """Whether ``value`` is one of Python's own numbers of ``kinds``: of exactly that kind with ``exact``."""
        if isinstance(value, Scalar):
            letters = "".join({int: "i", float: "f", bool: "b"}[kind] for kind in kinds)
            if not exact and int in kinds:
                # A truth value of Python is one of its whole numbers.
                letters += "b"
            if value.kind not in letters:
                return False
            if value.numpy is None:
                raise Unsupported("sum of a number that is NumPy's on one way and Python's on another")
            return not value.numpy
        if runtime(value):
            return False
        return type(value) in kinds if exact else isinstance(value, kinds) and not isinstance(value, np.generic)

    def _corrected(self, reader, total, error, item):
        """One step of the sum Python makes of its floats: (the sum, what its additions have rounded away)."""
        moved = reader.binary(ast.Add, total, item)
        larger = reader.compare(ast.GtE, self.builtin_abs(reader, [total], {}), self.builtin_abs(reader, [item], {}))
        lost = self._either(reader, larger,
                            reader.binary(ast.Add, reader.binary(ast.Sub, total, moved), item),
                            reader.binary(ast.Add, reader.binary(ast.Sub, item, moved), total))
        return moved, reader.binary(ast.Add, error, lost)

    def _with_correction(self, reader, total, error):
        """The sum with what its additions rounded away, as Python adds it at the end."""
        if not runtime(error):
            # Adding zero would lose the sign of a negative zero, and a correction that is not a number would spoil an infinite sum.
            return reader.binary(ast.Add, total, error) if error and math.isfinite(error) else total
        code = reader.code
        counts = reader.binary(ast.BitAnd, reader.compare(ast.NotEq, error, 0.0), code.isfinite(error))
        return self._either(reader, counts, reader.binary(ast.Add, total, error), total)

    def _either(self, reader, test, one, other):
        """``one if test else other`` for numbers that may be known or of the solve."""
        if not runtime(test):
            return one if test else other
        one = one if runtime(one) else self.scalar_constant(reader, one)
        other = other if runtime(other) else self.scalar_constant(reader, other)
        return reader.code.select(reader.truth(test), one, other)

    def builtin_round(self, reader, args, kwargs):
        value = self.value_of(reader, args[0])
        digits = args[1] if len(args) > 1 else kwargs.get("ndigits")
        if not runtime(value):
            if plain(value) and not runtime(digits):
                return round(value, digits) if digits is not None else round(value)
            function = python_method(value, "__round__")
            if function is None:
                raise Unsupported("round of an object")
            return reader.inline(function, [value] + ([digits] if digits is not None else []), {})
        if isinstance(value, Array):
            return self.np_round(reader, [value] + ([digits] if digits is not None else []), {})
        code = reader.code
        if digits is not None:
            raise Unsupported("round to digits at runtime")
        if value.kind != "f":
            return code.as_int(value)
        return Scalar("i", code.as_int(code.unary("roundeven", value)).value)

    def builtin_isinstance(self, reader, args, kwargs):
        value, kind = args
        if runtime(value):
            if of_two_kinds(value):
                # Python answers for the kind it holds on the way it took. The answer is the same
                # for all of them where none of the kinds asked for is a number's.
                answers = {isinstance(_OF_KIND[letter], kind) for letter in value.mixed}
                if len(answers) > 1:
                    raise Unsupported(f"the kind of {TWO_KINDS}")
                return answers.pop()
            return isinstance(representative(value), kind)
        self._asked_class(value)
        return isinstance(value, kind)

    def _asked_class(self, value) -> None:
        """The code asked what class ``value`` is of: an object of the model's own can be given another."""
        if not plain(value) and not isinstance(value, (type, types.ModuleType, types.FunctionType, LocalList,
                                                       LocalDict, LocalOnce, LocalView)):
            try:
                self.context._of_its_class(value, type(value))
            except Exception:  # noqa: BLE001 - an object that cannot say: it is asked as before
                pass

    def builtin_type(self, reader, args, kwargs):
        if len(args) != 1:
            raise Unsupported("type() with three arguments")
        if runtime(args[0]):
            if of_two_kinds(args[0]):
                raise Unsupported(f"the kind of {TWO_KINDS}")
            return type(representative(args[0]))
        self._asked_class(args[0])
        return seen_type(args[0])

    def builtin_getattr(self, reader, args, kwargs):
        owner, name = args[0], args[1]
        if runtime(name):
            raise Unsupported("runtime attribute name")
        if len(args) > 2:
            try:
                return reader.attribute(owner, name)
            except AttributeError:
                return args[2]
        return reader.attribute(owner, name)

    def builtin_setattr(self, reader, args):
        owner, name, value = args
        if runtime(name):
            raise Unsupported("runtime attribute name")
        reader.set_attribute(owner, name, value)

    def _history_slot(self, reader, state, name, found):
        """The slot for ``state.<name>``, a history value of the kind ``found``."""
        layout = self.context.layout
        slot = layout.find(state, name)
        if slot is None:
            held = getattr(state, name)
            # Before two accepted steps there is no second previous value yet; the slot waits for it.
            if value_kind(held) != found and not (held is None and name == "_second_previous"):
                kind = value_kind(held)
                if not (found[0] == "f" and (id(state), "_value") in layout.any_number
                        and kind is not None and kind[1] == found[1]):
                    raise Unsupported("a State history that is not a number like its value")
                # A step in Python gives this State whole numbers and fractions in turn: its
                # history holds floats, as its value does.
                layout.any_number.add((id(state), name))
            slot = layout.slot(state, name, *found)
        if (slot.kind, slot.shape) != found:
            raise Unsupported("a State history changes type")
        return slot

    def _slot_array(self, reader, slot):
        pointer, _ = self.context.buffers[slot.buffer]
        b = reader.code.builder
        where = b.gep(pointer, [I64(slot.offset)]) if slot.offset else pointer
        return Array(slot.kind, slot.shape, where)

    def shift_history(self, reader, args, kwargs):
        """``State.store_previous`` into the history slots; States without a number are left to Python."""
        state = args[0]
        assigned = reader.attribute(state, "is_assigned")
        if runtime(assigned):
            raise Unsupported("whether a State has a value is known only at runtime")
        if not assigned:
            return None
        value = reader.attribute(state, "value")
        if runtime(value):
            found = (value.dtype, value.shape) if isinstance(value, Array) else (value.kind, ())
        else:
            found = value_kind(value)
            if found is None:
                return None
            value = self.constant_array(reader, np.asarray(value)) if found[1] else self.scalar_constant(reader, value)
        previous = self._history_slot(reader, state, "_previous", found)
        second = self._history_slot(reader, state, "_second_previous", found)
        code = reader.code
        target, source = self._slot_array(reader, second), self._slot_array(reader, previous)
        if target.size > 4:
            code.copy_into(target, source)
        else:
            for i in range(target.size):
                code.store(target, i, code.load(source, i))
        if isinstance(value, Array):
            if value.size > 4 and value.pointer is not source.pointer:
                code.copy_into(source, value)
            else:
                for i in range(source.size):
                    code.store(source, i, code.load(value, i))
        else:
            code.store(source, 0, value)
        self.context.layout.write(previous)
        self.context.layout.write(second)
        return None

    def shift_histories(self, reader, args, kwargs):
        """``shift_history`` of every State in ``args[0]``, in their order.

        A State that holds a number or an array of numbers in the buffers has its
        history moved as memory: what its value, its previous value and the one
        before occupy is copied, run by run, in one loop over a table of where they
        lie. The code is then as long for six thousand States as for sixty. A State
        that follows a formula, or holds what is not in the buffers, is written out
        by itself where it comes in the order, as before.
        """
        from fullflow.System.State import State

        layout = self.context.layout
        runs = []

        def flush():
            if runs:
                self._move_histories(reader, runs)
                del runs[:]

        for state in self.iterate_states(reader, args[0]):
            slot = layout.find(state, "_value") if type(state) is State and state._expr is None else None
            if slot is None or slot.buffer != "values" or id(state) in layout.outside_outputs:
                flush()
                self.shift_history(reader, [state], {})
                continue
            # The code is made for a State that holds a number of its own, as its other readers have it.
            if reader.attribute(state, "_expr") is not None:
                raise Unsupported("a State that follows a formula while its history is moved")
            found = (slot.kind, slot.shape)
            previous = self._history_slot(reader, state, "_previous", found)
            second = self._history_slot(reader, state, "_second_previous", found)
            if previous.buffer != "previous" or second.buffer != "second":
                flush()
                self.shift_history(reader, [state], {})
                continue
            last = runs[-1] if runs else None
            if last is not None and (last[0] + last[3], last[1] + last[3], last[2] + last[3]) == (
                    slot.offset, previous.offset, second.offset):
                last[3] += slot.size
            else:
                runs.append([slot.offset, previous.offset, second.offset, slot.size])
            layout.write(previous)
            layout.write(second)
        flush()
        return None

    @staticmethod
    def iterate_states(reader, states):
        return states if isinstance(states, (list, tuple)) else reader.iterate(states)

    def _move_histories(self, reader, runs):
        """Copy ``previous`` to ``second`` and ``values`` to ``previous`` for each (value, previous, second, count)."""
        code = reader.code
        b = code.builder
        values, previous, second = (self.context.buffers[name][0] for name in ("values", "previous", "second"))
        bytes_ = ir.IntType(8).as_pointer()
        copy = code.intrinsic("llvm.memcpy", [bytes_, bytes_, I64])

        def move(target, source, count):
            b.call(copy, [b.bitcast(target, bytes_), b.bitcast(source, bytes_), count, I1(0)])

        if len(runs) <= 4:
            for value, before, older, count in runs:
                move(b.gep(second, [I64(older)]), b.gep(previous, [I64(before)]), I64(8 * count))
                move(b.gep(previous, [I64(before)]), b.gep(values, [I64(value)]), I64(8 * count))
            return
        table = self.context.index_table(code, [number for run in runs for number in run])

        def body(index):
            first = b.mul(index, I64(4)) if isinstance(index, ir.Value) else I64(4 * index)
            value, before, older, count = (b.load(b.gep(table, [b.add(first, I64(k))])) for k in range(4))
            size = b.mul(count, I64(8))
            move(b.gep(second, [older]), b.gep(previous, [before]), size)
            move(b.gep(previous, [before]), b.gep(values, [value]), size)

        code.count_loop(len(runs), body)

    def end_trial(self, reader, args, kwargs):
        """From here on, derivatives read the rates stored at the accepted point."""
        self.accepted_rates = True
        return None

    def measure_rate(self, reader, args, kwargs):
        """``RateContext.accept`` for one node, before anything is stored: its rate here and its quantity."""
        from fullflow.Solvers import rates as module

        context, node = args
        rate = self.state_rate(reader, [context, node], {})
        value = reader.call(module._current, [node.source])
        # Numbers of their own: what the next node stores must not reach them.
        return self._kept(reader, rate), self._kept(reader, value)

    def _kept(self, reader, value):
        if isinstance(value, Array):
            return self.copy(reader, value)
        return value

    def keep_rate(self, reader, args, kwargs):
        """``RateContext.accept`` for one node: its rate, and its quantity as the new history."""
        from .rates import rate_view

        context, node, found = args
        rate, value = found
        view = rate_view(context)
        key = id(node)
        # Slots of the view; its __setattr__ writes them back into the context.
        self.context.set_attribute(reader, view, f"known_{key}", rate, direct=True)
        self.context.set_attribute(reader, view, f"history_{key}", value, direct=True)
        return None

    def restart_rate(self, reader, args, kwargs):
        """``RateContext.restart`` for one node: its history is its quantity at this point."""
        from .rates import rate_view
        from fullflow.Solvers import rates as module

        context, node = args
        self.context.set_attribute(reader, rate_view(context), f"history_{id(node)}",
                                   reader.call(module._current, [node.source]), direct=True)
        return None

    # ---- SciPy special functions ----------------------------------------------------------
    def _special(self, function):
        """A ``scipy.special`` function of real numbers, computed by SciPy's own routine."""
        name = function.__name__

        def handler(reader, args, kwargs):
            if kwargs or not any(runtime(value) for value in args):
                return self.known_call(reader, function, args, kwargs)
            if any(isinstance(value, Array) for value in args):
                raise Unsupported(f"{name} of an array")
            address = _special_address(name, len(args))
            if address is None:
                raise Unsupported(f"call of {name!r}")
            code = reader.code
            b = code.builder
            values = [code.as_float(self.number(reader, value)) for value in args]
            kind = ir.FunctionType(D, [D] * len(values) + [I32])
            routine = self.context.linked(code, f"special_{name}_{len(values)}", address, kind)

            def call(numbers):
                return b.call(routine, list(numbers) + [I32(0)])

            numbers = [value.value for value in values]
            result = call(numbers)
            tangent = None
            for index, value in enumerate(values):
                moving = code.tangent(value)
                if moving is None:
                    continue
                if name == "wrightomega":
                    # w + log(w) = z gives dw/dz = w / (1 + w).
                    slope = b.fdiv(result, b.fadd(result, D(1.0)))
                else:
                    # SciPy gives no derivative: a centred difference in this argument.
                    size = code.call_math("maxnum", code.call_math("fabs", numbers[index]), D(1.0))
                    step = b.fmul(D(_SPECIAL_STEP), size)
                    above, below = list(numbers), list(numbers)
                    above[index] = b.fadd(numbers[index], step)
                    below[index] = b.fsub(numbers[index], step)
                    slope = b.fdiv(b.fsub(call(above), call(below)), b.fsub(above[index], below[index]))
                tangent = code._add_t(tangent, code._scale(moving, slope))
            return Scalar("f", result, tangent, numpy=True)

        return handler

    # ---- Lookups ------------------------------------------------------------------------
    def lookup_step(self, reader, args, kwargs):
        """A Lookup at its place among the components; see ``drivers.lookup_step``."""
        from . import drivers

        (component,) = args
        code, context = reader.code, self.context
        mark, context_mark = code.mark(), context.mark()
        reader.call(drivers.lookup, [component])
        if id(component.output) in context.layout.outside_outputs and not component._output_states:
            # Readers call the function where they read it; nothing here needs it.
            code.reset(mark)
            context.reset(context_mark)
        return None

    def lookup_value(self, reader, args, kwargs):
        """What a Lookup's function gives for its inputs; see ``drivers.lookup_value``."""
        from . import drivers

        (component,) = args
        code, context = reader.code, self.context
        layout = context.layout
        keys = set()
        context.reading.append(keys)
        try:
            call_args, call_kwargs = reader.call(drivers.lookup_inputs, [component])
        finally:
            context.reading.pop()
        for outer in context.reading:
            outer.update(keys)
        if id(component.output) not in layout.outside_outputs:
            mark, context_mark = code.mark(), context.mark()
            guards = len(context.guards)
            try:
                result = reader.call(component.callable, list(call_args), dict(call_kwargs))
                if runtime(result) or (not contains_runtime(result) and (
                        value_kind(result) is not None or _same(component.output._value, result))):
                    return result
                reason = "its function returns an object, not a number"
            except Unsupported as error:
                reason = str(error)
            if not component._plain_inputs():
                raise Unsupported(f"{reason}, in a Lookup with input priorities")
            code.reset(mark)
            context.reset(context_mark)
            # What the function itself reads is Python's business from here on.
            for key in list(context.guards)[guards:]:
                del context.guards[key]
            layout.outside_reasons[id(component)] = reason
        try:
            return outside.evaluate(self, reader, component, call_args, call_kwargs, keys)
        except outside.NetworkReader as error:
            # Python runs it as a step of its own, with every State holding its value.
            layout.network_readers.add(id(component))
            layout.outside_outputs.pop(id(component.output), None)
            raise Unsupported(f"{layout.outside_reasons.get(id(component), 'its function runs in Python')}, "
                              f"and {error}") from None

    def lookup_output(self, reader, args, kwargs):
        """``Lookup._extract_output_value``: a function that runs in Python keeps its outputs by name."""
        from fullflow.System.Components.Lookup import Lookup

        if len(args) == 3 and not kwargs and type(args[1]) is outside.Result:
            return outside.output(self.context, reader, args[1], args[2])
        return reader.inline(Lookup._extract_output_value, list(args), kwargs)

    def record(self, reader, args, kwargs):
        """One tracked value into its slot on the recorder."""
        recorder, index, source = args
        value = reader.attribute(source, "value") if hasattr(source, "value") else source
        reader.set_attribute(recorder, f"value_{index}", value)
        return None

    # ---- Compiled step loops ---------------------------------------------------------
    def whole_buffer(self, reader, args, kwargs):
        name, size = args
        return Array("f", (int(size),), self.pointers[name])

    def compiled_call(self, reader, args, kwargs):
        """A call of another compiled function with this one's buffers."""
        (function,) = args
        b = reader.code.builder
        kind = ir.FunctionType(ir.IntType(32), [DP.as_pointer()])
        address = ctypes.cast(function.call, ctypes.c_void_p).value
        # Numbered in the order the code first calls them.
        names = self.context.entry_names
        name = names.setdefault(address, f"entry_{len(names)}")
        status = b.call(self.context.linked(reader.code, name, address, kind), [reader.code.function.args[0]])
        # The other function may store to anything.
        self.context.forget_values()
        return Scalar("i", b.sext(status, I64))

    def new_zeros(self, reader, args, kwargs):
        shape = args[0]
        shape = (int(shape),) if isinstance(shape, (int, np.integer)) else tuple(int(n) for n in shape)
        array = reader.code.new_array("f", shape, tangent=False)
        reader.code.memset_zero(array.pointer, array.size)
        return array

    def _lapack_square(self, matrix):
        if not isinstance(matrix, Array) or len(matrix.shape) != 2 or matrix.shape[0] != matrix.shape[1]:
            raise Unsupported("LU of a matrix that is not a runtime square array")
        if matrix.readonly or matrix.tangent is not None:
            raise Unsupported("LU of a view or of values with derivatives")
        return matrix.shape[0]

    def _integers(self, code, values):
        i32 = ir.IntType(32)
        cells = []
        for value in values:
            cell = code.alloca(i32)
            code.builder.store(i32(value), cell)
            cells.append(cell)
        return cells

    def lu_factor(self, reader, args, kwargs):
        matrix, pivots = args
        n = self._lapack_square(matrix)
        code = reader.code
        b = code.builder
        i32 = ir.IntType(32)
        pointer = i32.as_pointer()
        size, = self._integers(code, [n])
        ipiv = code.alloca(i32, max(n, 1))
        info = code.alloca(i32)
        kind = ir.FunctionType(ir.VoidType(), [pointer, pointer, DP, pointer, pointer, pointer])
        b.call(self.context.linked(code, "lapack_dgetrf", _lapack("dgetrf"), kind),
               [size, size, matrix.pointer, size, ipiv, info])

        def store(i):
            index = I64(i) if isinstance(i, int) else i
            value = b.sitofp(b.sub(b.load(b.gep(ipiv, [index])), i32(1)), D)
            b.store(value, b.gep(pivots.pointer, [index]))

        code.count_loop(n, store)
        return Scalar("i", b.sext(b.load(info), I64))

    def lu_solve(self, reader, args, kwargs):
        factors, pivots, rhs = args
        n = self._lapack_square(factors)
        if not isinstance(rhs, Array) or rhs.shape != (n,) or rhs.readonly or rhs.tangent is not None:
            raise Unsupported("LU solve of a vector that is not a runtime array")
        code = reader.code
        b = code.builder
        i32 = ir.IntType(32)
        pointer = i32.as_pointer()
        size, one = self._integers(code, [n, 1])
        ipiv = code.alloca(i32, max(n, 1))
        info = code.alloca(i32)

        def load(i):
            index = I64(i) if isinstance(i, int) else i
            value = b.add(b.fptosi(b.load(b.gep(pivots.pointer, [index])), i32), i32(1))
            b.store(value, b.gep(ipiv, [index]))

        code.count_loop(n, load)
        trans = code.alloca(ir.IntType(8))
        b.store(ir.IntType(8)(ord("N")), trans)
        kind = ir.FunctionType(ir.VoidType(), [ir.IntType(8).as_pointer(), pointer, pointer, DP, pointer,
                                               pointer, DP, pointer, pointer])
        b.call(self.context.linked(code, "lapack_dgetrs", _lapack("dgetrs"), kind),
               [trans, size, one, factors.pointer, size, ipiv, rhs.pointer, size, info])
        return Scalar("i", b.sext(b.load(info), I64))

    def builtin_hasattr(self, reader, args, kwargs):
        try:
            reader.attribute(args[0], args[1])
            return True
        except AttributeError:
            return False

    def _builtin_any_all(self, function):
        def handler(reader, args, kwargs):
            items = reader.iterate(args[0]) if not isinstance(args[0], Array) else None
            if items is None:
                return self.reduce(reader, function.__name__, args[0])
            result = function is all
            for item in items:
                truth = reader.boolean(item)
                if not runtime(truth):
                    if truth != (function is all):
                        return truth
                    continue
                result = truth if result in (True, False) else Scalar(
                    "b", (reader.code.builder.and_ if function is all else reader.code.builder.or_)(
                        reader.truth(result), reader.truth(truth)))
            return result
        return handler

    def builtin_dict(self, reader, args, kwargs):
        result = LocalDict()
        if args:
            source = args[0]
            if isinstance(source, dict):
                result.update(source)
            else:
                for key, value in reader.iterate(source):
                    result[key] = value
        result.update(kwargs)
        return result

    def builtin_sorted(self, reader, args, kwargs):
        items = reader.iterate(args[0])
        if contains_runtime(items):
            raise Unsupported("sorting runtime values")
        named = dict(kwargs)
        key, reverse = named.pop("key", None), named.pop("reverse", False)
        if named:
            raise TypeError(f"sort() got an unexpected keyword argument '{next(iter(named))}'")
        if runtime(reverse):
            raise Unsupported("sorting in an order that a value of the solve decides")
        # What each item is sorted by is worked out by the reader, so that what a function of the
        # model's own reads for it is followed: Python's own ``sorted`` would call it unseen.
        keys = items if key is None else [reader.call(key, [item]) for item in items]
        if contains_runtime(keys):
            raise Unsupported("sorting by values of the solve")
        if not plain(keys):
            raise Unsupported("sorting objects, which say themselves which of two comes first")
        order = sorted(range(len(items)), key=keys.__getitem__, reverse=bool(reverse))
        return LocalList(items[place] for place in order)

    def text_of(self, reader, value, how="str"):
        """``str(value)`` or ``repr(value)``.

        A ``__str__`` or a ``__repr__`` that a class of the model's own writes is read by
        the reader, so that what it reads is followed; Python calling it would not be seen.
        """
        if contains_runtime(value):
            return OPAQUE
        if not plain(value):
            for name in (("__str__", "__repr__") if how == "str" else ("__repr__",)):
                function = _written(value, name)
                if function is not None:
                    text = reader.inline(function, [value], {})
                    if contains_runtime(text):
                        return OPAQUE
                    if type(text) is not str:
                        raise TypeError(f"{name} returned non-string (type {type(text).__name__})")
                    return text
                if name == "__str__" and not _falls_through(value, "__str__"):
                    break
            if isinstance(value, (list, tuple, dict, set, frozenset)) and any(
                    _written(item, "__repr__") is not None
                    for item in (list(value.values()) + list(value) if isinstance(value, dict) else value)):
                raise Unsupported("the text of a list of objects that write their own")
        return str(value) if how == "str" else repr(value)

    def formatted(self, reader, value, spec=""):
        """``format(value, spec)``, with a ``__format__`` of the model's own read as ``text_of`` reads ``__str__``."""
        if contains_runtime(value) or contains_runtime(spec):
            return OPAQUE
        if value is OPAQUE or spec is OPAQUE:
            return OPAQUE
        if not plain(value):
            function = _written(value, "__format__")
            if function is not None:
                text = reader.inline(function, [value, spec], {})
                if contains_runtime(text):
                    return OPAQUE
                if type(text) is not str:
                    raise TypeError(f"__format__ must return a str, not {type(text).__name__}")
                return text
            if _falls_through(value, "__format__") and spec == "":
                # ``object.__format__`` gives ``str(value)``.
                return self.text_of(reader, value, "str")
        return format(value, spec)

    def builtin_iter(self, reader, args, kwargs):
        found = iter(reader.lazily(args[0]))
        if len(self._iterators) > 4096:
            self._iterators.clear()
        # Kept with the region it was made in; see ``reader._regions``.
        self._iterators[id(found)] = (found, reader_region())
        return found

    def builtin_next(self, reader, args, kwargs):
        iterator = args[0]
        if contains_runtime(iterator):
            raise Unsupported("next of a runtime value")
        made = self._iterators.get(id(iterator))
        if made is None or made[0] is not iterator:
            # One that the model holds would be used up while the code is made.
            raise Unsupported("next of an iterator that the function did not make itself")
        if made[1] != reader_region():
            raise Unsupported("next of an iterator on one side of a test on a value of the solve, or in a loop, "
                              "that was made before it")
        try:
            return next(iterator)
        except StopIteration:
            if len(args) > 1:
                return args[1]
            raise

    def builtin_map(self, reader, args, kwargs):
        function = args[0]
        return LocalOnce(lambda: (reader.call(function, list(items))
                                  for items in zip(*[reader.lazily(a) for a in args[1:]])))

    def builtin_filter(self, reader, args, kwargs):
        function = args[0]

        def kept():
            for item in reader.lazily(args[1]):
                keep = reader.boolean(item if function is None else reader.call(function, [item]))
                if runtime(keep):
                    raise Unsupported("filter on runtime values")
                if keep:
                    yield item

        return LocalOnce(kept)

    # ---- NumPy constructors ----------------------------------------------------------
    @staticmethod
    def _dtype(dtype, default="f"):
        if dtype is None:
            return default
        kind = np.dtype(dtype).kind
        result = {"f": "f", "i": "i", "u": "i", "b": "b"}.get(kind)
        if result is None:
            raise Unsupported(f"dtype {dtype}")
        return result

    def _filled(self, fill):
        def handler(reader, args, kwargs):
            shape = args[0] if args else kwargs["shape"]
            dtype = args[1] if len(args) > 1 else kwargs.get("dtype")
            if contains_runtime(shape):
                raise Unsupported("array with a runtime shape")
            shape = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
            return self.full(reader, shape, fill, self._dtype(dtype))
        return handler

    def full(self, reader, shape, fill, dtype):
        code = reader.code
        array = code.new_array(dtype, shape)
        value = fill if isinstance(fill, Scalar) else self.scalar_constant(
            reader, {"f": float, "i": int, "b": bool}[dtype](fill))
        if math.prod(shape) > 16 and not isinstance(fill, Scalar) and float(fill) == 0.0:
            code.memset_zero(array.pointer, math.prod(shape))
            if array.tangent is not None:
                code.memset_zero(array.tangent, math.prod(shape) * code.width)
        else:
            code.count_loop(math.prod(shape), lambda i: code.store(array, i, value))
        return array

    def np_full(self, reader, args, kwargs):
        shape = args[0]
        fill = self.operand(reader, args[1] if len(args) > 1 else kwargs["fill_value"])
        dtype = args[2] if len(args) > 2 else kwargs.get("dtype")
        shape = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
        if isinstance(fill, Array):
            raise Unsupported("np.full with an array")
        kind = self._dtype(dtype, fill.kind if isinstance(fill, Scalar) else np.asarray(fill).dtype.kind
                           .replace("u", "i"))
        return self.full(reader, shape, fill, kind)

    def _filled_like(self, fill):
        def handler(reader, args, kwargs):
            like = self.operand(reader, args[0])
            dtype = kwargs.get("dtype", args[1] if len(args) > 1 else None)
            if isinstance(like, Array):
                shape, kind = like.shape, like.dtype
            elif isinstance(like, Scalar):
                shape, kind = (), like.kind
            else:
                known = np.asarray(like)
                shape, kind = known.shape, {"u": "i"}.get(known.dtype.kind, known.dtype.kind)
            return self.full(reader, shape, fill, self._dtype(dtype, kind))
        return handler

    def np_full_like(self, reader, args, kwargs):
        like = self.operand(reader, args[0])
        fill = self.operand(reader, args[1])
        shape = like.shape if isinstance(like, Array) else np.shape(like)
        kind = like.dtype if isinstance(like, Array) else "f"
        return self.full(reader, shape, fill, self._dtype(kwargs.get("dtype"), kind))

    def np_array(self, reader, args, kwargs, copy):
        value = self.value_of(reader, args[0])
        dtype = kwargs.get("dtype", args[1] if len(args) > 1 else None)
        if not contains_runtime(value):
            if plain(value):
                return np.array(value, dtype=dtype) if dtype is not None else np.array(value)
            value = [self.value_of(reader, item) for item in reader.iterate(value)]
            if not contains_runtime(value):
                return np.array(value, dtype=dtype)
        if isinstance(value, Scalar):
            array = self.as_array(reader, value)
        elif isinstance(value, Array):
            array = value
        else:
            array = self.array_from_nested(reader, value)
        if dtype is not None:
            kind = self._dtype(dtype)
            if kind != array.dtype:
                return self.elementwise(reader, lambda c, x: self._convert(c, x, kind), [array], dtype=kind)
        if isinstance(value, Array):
            # np.array copies; np.asarray returns the same array.
            return self.copy(reader, array) if copy else array
        return array

    def np_atleast_1d(self, reader, args, kwargs):
        array = self.as_array(reader, args[0])
        if array.ndim == 0:
            return Array(array.dtype, (1,), array.pointer, array.tangent, array.readonly)
        return array

    def np_float64(self, reader, args, kwargs):
        if not args:
            return np.float64(0.0)
        value = self.value_of(reader, args[0])
        if not runtime(value):
            return np.float64(value)
        if isinstance(value, Array):
            return self.elementwise(reader, lambda c, x: self._np(c.as_float(x)), [value], dtype="f")
        result = reader.code.as_float(value)
        return Scalar("f", result.value, result.tangent, True)

    def np_int64(self, reader, args, kwargs):
        value = self.value_of(reader, args[0])
        if not runtime(value):
            return np.int64(value)
        if isinstance(value, Array):
            return self.elementwise(reader, lambda c, x: self._convert(c, x, "i"), [value], dtype="i")
        return self._convert(reader.code, value, "i")

    def np_bool(self, reader, args, kwargs):
        value = self.value_of(reader, args[0])
        if not runtime(value):
            return np.bool_(value)
        return Scalar("b", reader.truth(value), numpy=True)

    # ---- Array shape work ---------------------------------------------------------------
    def copy(self, reader, array):
        code = reader.code
        result = code.new_array(array.dtype, array.shape, tangent=array.tangent is not None)
        if array.size <= 16:
            for i in range(array.size):
                code.store(result, i, code.load(array, i))
        else:
            code.copy_into(result, array)
        return result

    def reshape(self, reader, array, shape):
        if contains_runtime(shape):
            raise Unsupported("reshape to a runtime shape")
        shape = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
        if -1 in shape:
            known = math.prod(n for n in shape if n != -1)
            shape = tuple(array.size // known if n == -1 else n for n in shape)
        if math.prod(shape) != array.size:
            raise ValueError(f"cannot reshape array of size {array.size} into shape {shape}")
        result = Array(array.dtype, shape, array.pointer, array.tangent, array.readonly)
        self.context.note_view(array, result)
        return result

    def ravel(self, reader, value):
        array = self.as_array(reader, value)
        return self.reshape(reader, array, (array.size,))

    def transpose(self, reader, array):
        if array.ndim < 2:
            return array
        positions = np.arange(array.size).reshape(array.shape).T
        result = reader.code.new_array(array.dtype, positions.shape, tangent=array.tangent is not None)
        self._gather(reader.code, array, positions.ravel(), None, result)
        # A transposed view: reading is exact, writing through it is not.
        result.readonly = True
        return result

    def _join(self, reader, arrays, axis):
        code = reader.code
        arrays = [self.as_array(reader, a) for a in arrays]
        shapes = [a.shape for a in arrays]
        dtype = "f" if any(a.dtype == "f" for a in arrays) else ("i" if any(a.dtype == "i" for a in arrays) else "b")
        try:
            layout = np.concatenate([np.full(s, k, dtype=np.int64) for k, s in enumerate(shapes)], axis=axis)
            within = np.concatenate([np.arange(math.prod(s), dtype=np.int64).reshape(s) for s in shapes], axis=axis)
        except ValueError as error:
            raise ValueError(str(error)) from None
        result = code.new_array(dtype, layout.shape)
        sources, positions = layout.ravel(), within.ravel()
        if result.size <= 64:
            for k, (source, position) in enumerate(zip(sources, positions)):
                code.store(result, k, code.load(arrays[int(source)], int(position)))
            return result
        b = code.builder
        for k, array in enumerate(arrays):
            if array.size == 0:
                continue
            # Where each element of this piece goes in the result.
            places = np.empty(array.size, dtype=np.int64)
            places[positions[sources == k]] = np.flatnonzero(sources == k)
            if np.all(np.diff(places) == 1):
                first = int(places[0])
                code.count_loop(array.size, lambda i, array=array, first=first: code.store(
                    result, _add(b, i, first), code.load(array, i)))
            else:
                table = self.context.index_table(code, places)
                code.count_loop(array.size, lambda i, array=array, table=table: code.store(
                    result, b.load(b.gep(table, [i if isinstance(i, ir.Value) else I64(i)])), code.load(array, i)))
        return result

    def np_concatenate(self, reader, args, kwargs):
        axis = args[1] if len(args) > 1 else kwargs.get("axis", 0)
        return self._join(reader, reader.iterate(args[0]), axis)

    def np_split(self, reader, args, kwargs, equal):
        sections = args[1] if len(args) > 1 else kwargs.get("indices_or_sections")
        axis = args[2] if len(args) > 2 else kwargs.get("axis", 0)
        if contains_runtime(sections) or contains_runtime(axis):
            raise Unsupported("split at runtime positions")
        array = self.as_array(reader, args[0])
        axis = axis + array.ndim if axis < 0 else axis
        # Where NumPy cuts, found on a stand-in of the same length.
        positions = np.arange(array.shape[axis])
        pieces = (np.split if equal else np.array_split)(positions, sections)
        result = []
        for piece in pieces:
            start = int(piece[0]) if len(piece) else 0
            index = (slice(None),) * axis + (slice(start, start + len(piece)),)
            result.append(self.getitem(reader, array, index))
        return LocalList(result)

    def concatenate_r(self, reader, index):
        """``np.r_[a, b, ...]`` for numbers and arrays."""
        items = index if isinstance(index, tuple) else (index,)
        if any(isinstance(item, (slice, str)) for item in items):
            raise Unsupported("np.r_ with ranges or options")
        arrays = []
        for item in items:
            array = self.as_array(reader, item)
            arrays.append(Array(array.dtype, (1,), array.pointer, array.tangent, array.readonly)
                          if array.ndim == 0 else array)
        return self._join(reader, arrays, 0)

    def np_hstack(self, reader, args, kwargs):
        arrays = [self.as_array(reader, a) for a in reader.iterate(args[0])]
        arrays = [Array(a.dtype, (1,), a.pointer, a.tangent, a.readonly) if a.ndim == 0 else a for a in arrays]
        return self._join(reader, arrays, 0 if arrays[0].ndim == 1 else 1)

    def np_vstack(self, reader, args, kwargs):
        arrays = [self.as_array(reader, a) for a in reader.iterate(args[0])]
        arrays = [Array(a.dtype, (1,) + a.shape if a.ndim < 2 else a.shape, a.pointer, a.tangent, a.readonly)
                  for a in arrays]
        return self._join(reader, arrays, 0)

    def np_stack(self, reader, args, kwargs):
        axis = args[1] if len(args) > 1 else kwargs.get("axis", 0)
        arrays = [self.as_array(reader, a) for a in reader.iterate(args[0])]
        ndim = arrays[0].ndim + 1
        axis = axis + ndim if axis < 0 else axis
        expanded = [Array(a.dtype, a.shape[:axis] + (1,) + a.shape[axis:], a.pointer, a.tangent, a.readonly)
                    for a in arrays]
        return self._join(reader, expanded, axis)

    def np_column_stack(self, reader, args, kwargs):
        arrays = [self.as_array(reader, a) for a in reader.iterate(args[0])]
        arrays = [Array(a.dtype, (a.size, 1), a.pointer, a.tangent, a.readonly) if a.ndim < 2 else a for a in arrays]
        return self._join(reader, arrays, 1)

    def np_block(self, reader, args, kwargs):
        def depth(item):
            return 1 + depth(item[0]) if isinstance(item, (list, LocalList)) else 0

        nested = args[0]
        levels = depth(nested)

        def build(item, level):
            if not isinstance(item, (list, LocalList)):
                array = self.as_array(reader, item)
                while array.ndim < levels:
                    array = Array(array.dtype, (1,) + array.shape, array.pointer, array.tangent, array.readonly)
                return array
            parts = [build(x, level + 1) for x in item]
            return self._join(reader, parts, -(levels - level))

        return build(nested, 0)

    def np_diag(self, reader, args, kwargs):
        array = self.as_array(reader, args[0])
        code = reader.code
        if array.ndim == 1:
            n = array.shape[0]
            result = self.full(reader, (n, n), 0.0, array.dtype)
            for i in range(n):
                code.store(result, i * n + i, code.load(array, i))
            return result
        n = min(array.shape)
        result = code.new_array(array.dtype, (n,))
        for i in range(n):
            code.store(result, i, code.load(array, i * array.shape[1] + i))
        return result

    # ---- Reductions --------------------------------------------------------------------
    def _reduction(self, name):
        def handler(reader, args, kwargs):
            value = self.operand(reader, args[0])
            if not runtime(value):
                return getattr(np, name)(*args, **kwargs)
            if isinstance(value, Scalar):
                value = self.as_array(reader, value)
            return self.reduce(reader, name, value, *args[1:], **kwargs)
        return handler

    def reduce(self, reader, name, array, axis=None, **kwargs):
        code = reader.code
        initial = kwargs.pop("initial", None)
        if initial is not None and name in ("max", "min") and not contains_runtime(initial):
            # The extreme of the starting value and the elements.
            if array.size == 0 and axis is None:
                return self.scalar_constant(reader, np.float64(initial))
            if array.size:
                result = self.reduce(reader, name, array, axis, **kwargs)
                pick = code.numpy_maximum if name == "max" else code.numpy_minimum
                start = self._np(code.as_float(self.scalar_constant(reader, float(initial))))
                return self.elementwise(reader, lambda c, x: pick(start, self._np(c.as_float(x))), [result])
        if kwargs.get("keepdims") or kwargs.get("out") is not None or initial is not None \
                or kwargs.get("where") is not None or kwargs.get("dtype") is not None:
            raise Unsupported(f"{name} with options")
        if isinstance(axis, tuple):
            raise Unsupported(f"{name} over several axes")
        if axis is None:
            groups = [np.arange(array.size)]
            shape = ()
        else:
            axis = axis + array.ndim if axis < 0 else axis
            if array.shape[axis] == 0 and name in ("max", "min", "argmax", "argmin"):
                raise ValueError(f"zero-size array to reduction operation {name}")
            looped = self._reduce_rows(reader, name, array, axis)
            if looped is not None:
                return looped
            positions = np.moveaxis(np.arange(array.size).reshape(array.shape), axis, -1)
            shape = positions.shape[:-1]
            groups = list(positions.reshape(-1, positions.shape[-1]))
        if any(len(g) == 0 for g in groups) and name in ("max", "min", "argmax", "argmin"):
            raise ValueError(f"zero-size array to reduction operation {name}")
        results = [self._reduce_group(reader, name, array, group) for group in groups]
        if not shape:
            return results[0]
        out = code.new_array(results[0].kind, shape)
        for k, scalar in enumerate(results):
            code.store(out, k, scalar)
        return out

    @staticmethod
    def _reduce_kind(name, dtype):
        if name in ("all", "any"):
            return "b"
        if name in ("argmax", "argmin"):
            return "i"
        if name == "mean":
            return "f"
        if name in ("sum", "prod"):
            return "f" if dtype == "f" else "i"
        return dtype

    def _reduce_rows(self, reader, name, array, axis):
        """A reduction along ``axis`` of a long array as loops, or None to write it out."""
        code = reader.code
        b = code.builder
        length = array.shape[axis]
        shape = array.shape[:axis] + array.shape[axis + 1:]
        count = math.prod(shape)
        if count == 0 or length == 0:
            return None
        if axis == array.ndim - 1:
            if count <= 16:
                return None
            # One reduction per row.
            out = code.new_array(self._reduce_kind(name, array.dtype), shape)
            looped = length > 16 and name in ("sum", "mean", "prod", "max", "min", "all", "any", "argmax", "argmin")

            def row(g):
                if looped:
                    value = self._reduce_loop(reader, name, array, _offset(b, g, length, 0), length)
                else:
                    value = self._reduce_group(reader, name, array, [_offset(b, g, length, t) for t in range(length)])
                code.store(out, g, value)

            code.count_loop(count, row)
            return out
        if name not in ("sum", "mean", "prod", "max", "min") or array.dtype != "f" or count * length <= 16:
            return None
        # Along any other axis NumPy combines the rows one after another.
        inner = math.prod(array.shape[axis + 1:])
        out = code.new_array("f", shape)

        def start(g):
            outer, j = _divide(b, g, inner)
            code.store(out, g, code.load(array, _add(b, _offset(b, outer, length * inner, 0), j)))

        code.count_loop(count, start)
        combine = {"sum": code.add, "mean": code.add, "prod": code.mul,
                   "max": code.numpy_maximum, "min": code.numpy_minimum}[name]

        def step(i):
            def element(g):
                outer, j = _divide(b, g, inner)
                where = _add(b, _add(b, _offset(b, outer, length * inner, 0), _offset(b, i, inner, inner)), j)
                code.store(out, g, combine(self._np(code.load(out, g)), self._np(code.load(array, where))))

            code.count_loop(count, element)

        code.count_loop(length - 1, step)
        if name == "mean":
            divisor = code.constant(float(length), numpy=True)
            code.count_loop(count, lambda g: code.store(out, g, code.div(self._np(code.load(out, g)), divisor)))
        return out

    def _reduce_group(self, reader, name, array, group):
        code = reader.code
        b = code.builder
        if isinstance(group, np.ndarray):
            contiguous = len(group) > 16 and bool(np.all(np.diff(group) == 1))
            strided = len(group) > 1 and not bool(np.all(np.diff(group) == 1))
        else:
            # Runtime positions come from rows of a C-ordered array: one contiguous run.
            contiguous = False
            strided = not any(isinstance(i, ir.Value) for i in group) and \
                not all(group[k + 1] == group[k] + 1 for k in range(len(group) - 1))
        if contiguous and name in ("sum", "mean", "prod", "max", "min", "all", "any", "argmax", "argmin"):
            return self._reduce_loop(reader, name, array, int(group[0]), len(group))
        items = [code.load(array, i if isinstance(i, ir.Value) else int(i)) for i in group]
        if name in ("sum", "mean"):
            if array.dtype == "b":
                items = [Scalar("i", b.zext(x.value, I64), numpy=True) for x in items]
            if strided and items:
                # NumPy adds a strided run element after element.
                total = items[0]
                for x in items[1:]:
                    total = code.add(total, x)
            else:
                total = self._pairwise_sum(code, items) if items else self.scalar_constant(
                    reader, np.float64(0.0) if array.dtype == "f" else np.int64(0))
            if array.dtype == "f":
                total = self._from_zero(code, total)
            if name == "mean":
                total = code.div(self._np(code.as_float(total)), code.constant(float(len(items)), numpy=True))
            return self._np(total)
        if name == "prod":
            total = self.scalar_constant(reader, np.float64(1.0) if array.dtype == "f" else np.int64(1))
            for x in items:
                total = code.mul(total, x)
            return self._np(total)
        if name in ("max", "min"):
            pick = code.numpy_maximum if name == "max" else code.numpy_minimum
            result = items[0]
            for x in items[1:]:
                result = pick(result, x) if array.dtype == "f" else code.select(
                    code.compare(">" if name == "max" else "<", x, result).value, x, result)
            return self._np(result)
        if name in ("all", "any"):
            truth = I1(1 if name == "all" else 0)
            for x in items:
                truth = (b.and_ if name == "all" else b.or_)(truth, code.truth(x))
            return Scalar("b", truth, numpy=True)
        if name in ("argmax", "argmin"):
            best = items[0]
            index = I64(0)
            found_nan = code.isnan(best).value if array.dtype == "f" else I1(0)
            for k, x in enumerate(items[1:], 1):
                better = code.compare(">" if name == "argmax" else "<", x, best).value
                if array.dtype == "f":
                    nan = code.isnan(x).value
                    better = b.and_(b.not_(found_nan), b.or_(better, nan))
                    found_nan = b.or_(found_nan, nan)
                best = code.select(better, x, best)
                index = b.select(better, I64(k), index)
            return Scalar("i", index, numpy=True)
        raise Unsupported(f"reduction {name}")

    @staticmethod
    def _from_zero(code, total):
        """A sum as NumPy starts it, from zero: a sum of nothing but negative zeros is then zero."""
        return Scalar("f", code.builder.fadd(D(0.0), total.value), total.tangent, numpy=True)

    def _long_pairwise_sum(self, code, array, start, count):
        """NumPy's pairwise sum of a long run, as loops driven by tables of blocks and joins."""
        leaves = []
        joins = []

        def split(first, n):
            if n <= 128:
                leaves.append((first, n))
                return ("leaf", len(leaves) - 1)
            half = n // 2
            half -= half % 8
            left = split(first, half)
            right = split(first + half, n - half)
            joins.append((left, right))
            return ("join", len(joins) - 1)

        split(0, count)
        size = len(leaves)
        slot = lambda node: node[1] if node[0] == "leaf" else size + node[1]
        b = code.builder
        blocks = self.context.index_table(code, [x for leaf in leaves for x in leaf])
        pairs = self.context.index_table(code, [slot(x) for pair in joins for x in pair])
        sums = code.new_array("f", (size + len(joins),))
        partial = code.new_array("f", (8,))
        running = code.new_array("f", (1,))

        def entry(table, i):
            return b.load(b.gep(table, [i if isinstance(i, ir.Value) else I64(i)]))

        def leaf(k):
            k = k if isinstance(k, ir.Value) else I64(k)
            first = b.add(entry(blocks, b.mul(k, I64(2))), start if isinstance(start, ir.Value) else I64(start))
            n = entry(blocks, b.add(b.mul(k, I64(2)), I64(1)))
            chunks = b.udiv(n, I64(8))
            for j in range(8):
                code.store(partial, j, code.load(array, b.add(first, I64(j))))

            def chunk(c):
                base = b.add(first, b.mul(b.add(c if isinstance(c, ir.Value) else I64(c), I64(1)), I64(8)))
                for j in range(8):
                    code.store(partial, j, code.add(code.load(partial, j), code.load(array, b.add(base, I64(j)))))

            code.count_loop(b.sub(chunks, I64(1)), chunk)
            r = [code.load(partial, j) for j in range(8)]
            code.store(running, 0, code.add(code.add(code.add(r[0], r[1]), code.add(r[2], r[3])),
                                            code.add(code.add(r[4], r[5]), code.add(r[6], r[7]))))
            tail = b.add(first, b.mul(chunks, I64(8)))

            def rest(t):
                code.store(running, 0, code.add(code.load(running, 0), code.load(array, b.add(tail, t))))

            code.count_loop(b.urem(n, I64(8)), rest)
            code.store(sums, k, code.load(running, 0))

        def join(m):
            m = m if isinstance(m, ir.Value) else I64(m)
            left = entry(pairs, b.mul(m, I64(2)))
            right = entry(pairs, b.add(b.mul(m, I64(2)), I64(1)))
            code.store(sums, b.add(m, I64(size)), code.add(code.load(sums, left), code.load(sums, right)))

        code.count_loop(I64(size), leaf)
        code.count_loop(I64(len(joins)), join)
        return self._np(code.load(sums, size + len(joins) - 1))

    def _pairwise_sum(self, code, items):
        """Sum in NumPy's order: blocks of eight partial sums below 128 items."""
        n = len(items)
        if n < 8:
            total = items[0]
            for x in items[1:]:
                total = code.add(total, x)
            return total
        if n <= 128:
            partial = list(items[:8])
            for i in range(8, n - n % 8, 8):
                for j in range(8):
                    partial[j] = code.add(partial[j], items[i + j])
            total = code.add(code.add(code.add(partial[0], partial[1]), code.add(partial[2], partial[3])),
                             code.add(code.add(partial[4], partial[5]), code.add(partial[6], partial[7])))
            for x in items[n - n % 8:]:
                total = code.add(total, x)
            return total
        half = n // 2
        half -= half % 8
        return code.add(self._pairwise_sum(code, items[:half]), self._pairwise_sum(code, items[half:]))

    def _reduce_loop(self, reader, name, array, start, count):
        """Reductions over a contiguous run, as loops; ``start`` may be known only when the code runs."""
        code = reader.code
        b = code.builder
        if name in ("sum", "mean") and array.dtype == "f":
            if count <= 512:
                items = [code.load(array, _add(b, start, i)) for i in range(count)]
                total = self._np(self._pairwise_sum(code, items))
            else:
                total = self._long_pairwise_sum(code, array, start, count)
            total = self._from_zero(code, total)
            if name == "mean":
                total = code.div(total, code.constant(float(count), numpy=True))
            return total
        if name in ("argmax", "argmin"):
            return self._arg_loop(code, name, array, start, count)
        accumulator = code.new_array("f" if array.dtype == "f" or name in ("mean",) else
                                     ("b" if name in ("all", "any") else "i"), ())
        if name in ("sum", "mean"):
            initial = self.scalar_constant(reader, np.int64(0))
        elif name == "prod":
            initial = self.scalar_constant(reader, np.float64(1.0) if array.dtype == "f" else np.int64(1))
        elif name in ("max", "min"):
            initial = code.load(array, start)
        else:
            initial = self.scalar_constant(reader, np.bool_(name == "all"))
        code.store(accumulator, 0, initial)

        def body(i):
            x = code.load(array, _add(b, i, start))
            current = code.load(accumulator, 0)
            if name in ("sum", "mean"):
                new = code.add(current, x if x.kind != "b" else Scalar("i", b.zext(x.value, I64)))
            elif name == "prod":
                new = code.mul(current, x)
            elif name == "max":
                new = code.numpy_maximum(current, x) if x.kind == "f" else code.select(
                    code.compare(">", x, current).value, x, current)
            elif name == "min":
                new = code.numpy_minimum(current, x) if x.kind == "f" else code.select(
                    code.compare("<", x, current).value, x, current)
            elif name == "all":
                new = Scalar("b", b.and_(code.truth(current), code.truth(x)))
            else:
                new = Scalar("b", b.or_(code.truth(current), code.truth(x)))
            code.store(accumulator, 0, new)

        code.count_loop(count, body)
        result = self._np(code.load(accumulator, 0))
        if name == "mean":
            result = code.div(self._np(code.as_float(result)), code.constant(float(count), numpy=True))
        return result

    def _arg_loop(self, code, name, array, start, count):
        """Position of the first largest or smallest element, or of the first NaN, as a loop."""
        b = code.builder
        best = code.new_array(array.dtype, (), tangent=False)
        index = code.new_array("i", (), tangent=False)
        nan = code.new_array("b", (), tangent=False)
        first = code.load(array, start)
        code.store(best, 0, first)
        code.store(index, 0, Scalar("i", I64(0)))
        code.store(nan, 0, code.isnan(first) if array.dtype == "f" else Scalar("b", I1(0)))

        def body(i):
            k = _add(b, i, 1)
            x = code.load(array, _add(b, k, start))
            current = code.load(best, 0)
            better = code.compare(">" if name == "argmax" else "<", x, current).value
            if array.dtype == "f":
                found = code.truth(code.load(nan, 0))
                is_nan = code.isnan(x).value
                better = b.and_(b.not_(found), b.or_(better, is_nan))
                code.store(nan, 0, Scalar("b", b.or_(found, is_nan)))
            code.store(best, 0, code.select(better, x, current))
            code.store(index, 0, Scalar("i", b.select(better, k if isinstance(k, ir.Value) else I64(k),
                                                      code.load(index, 0).value)))

        code.count_loop(count - 1, body)
        return self._np(code.load(index, 0))

    def np_cumsum(self, reader, args, kwargs):
        array = self.ravel(reader, self.as_array(reader, args[0]))
        if (len(args) > 1 and args[1] is not None) or kwargs.get("axis") is not None:
            raise Unsupported("cumsum along an axis")
        code = reader.code
        b = code.builder
        result = code.new_array(array.dtype if array.dtype != "b" else "i", array.shape)
        if array.size == 0:
            return result
        code.store(result, 0, code.load(array, 0))

        def step(i):
            k = _add(b, i, 1)
            code.store(result, k, code.add(code.load(result, _add(b, i, 0)), code.load(array, k)))

        code.count_loop(array.size - 1, step)
        return result

    def np_diff(self, reader, args, kwargs):
        array = self.as_array(reader, args[0])
        if array.ndim != 1 or len(args) > 1 or kwargs:
            raise Unsupported("diff with options")
        code = reader.code
        b = code.builder
        result = code.new_array(array.dtype, (array.size - 1,))
        code.count_loop(array.size - 1, lambda i: code.store(
            result, i, code.sub(code.load(array, _add(b, i, 1)), code.load(array, i))))
        return result

    # ---- Linear algebra -----------------------------------------------------------------
    def dot(self, reader, left, right):
        a, c = self.operand(reader, left), self.operand(reader, right)
        if not isinstance(a, Array) or not isinstance(c, Array):
            return self.binary(reader, ast.Mult, a, c)
        if a.dtype == "b" and c.dtype == "b":
            # NumPy answers with one truth value, "or" of the "and"s, not with a count.
            raise Unsupported("a product of two arrays of truth values")
        if a.ndim == 1 and c.ndim == 1:
            if a.size != c.size:
                raise ValueError("shapes not aligned")
            return self._sum_products(reader, [(a, i, c, i) for i in range(a.size)])
        return self.matmul(reader, a, c)

    def _sum_products(self, reader, terms):
        code = reader.code
        if not terms:
            return code.constant(0.0, numpy=True)
        run = _evenly_spaced(terms)
        if run is not None and len(terms) > 64:
            return self._dot_loop(code, *run, len(terms))
        # NumPy's dot of short vectors adds products in order.
        total = None
        for a, i, c, j in terms:
            product = code.mul(code.load(a, i), code.load(c, j))
            total = product if total is None else code.add(total, product)
        return self._np(total)

    def _dot_loop(self, code, a, a_start, a_step, c, c_start, c_step, count):
        """Sum of a[a_start + p*a_step] * c[c_start + p*c_step], added pairwise like a NumPy sum."""
        b = code.builder
        products = code.new_array("f" if "f" in (a.dtype, c.dtype) else "i", (count,))
        code.count_loop(count, lambda p: code.store(products, p, code.mul(
            code.load(a, _add(b, a_start, _offset(b, p, a_step, 0))),
            code.load(c, _add(b, c_start, _offset(b, p, c_step, 0))))))
        if products.dtype != "f":
            return self._reduce_loop(code.reader, "sum", products, 0, count)
        if count <= 512:
            return self._np(self._pairwise_sum(code, [code.load(products, p) for p in range(count)]))
        return self._long_pairwise_sum(code, products, 0, count)

    def matmul(self, reader, left, right):
        code = reader.code
        a, c = self.as_array(reader, left), self.as_array(reader, right)
        if a.ndim == 0 or c.ndim == 0:
            raise ValueError("matmul: Input operand does not have enough dimensions")
        if a.dtype == "b" and c.dtype == "b":
            raise Unsupported("a product of two arrays of truth values")
        if a.ndim > 2 or c.ndim > 2:
            raise Unsupported("matmul of stacks")
        a_shape = a.shape if a.ndim == 2 else (1,) + a.shape
        c_shape = c.shape if c.ndim == 2 else c.shape + (1,)
        n, k = a_shape
        k2, m = c_shape
        if k != k2:
            raise ValueError("matmul: Input operand 1 has a mismatch in its core dimension")
        out_shape = ((n,) if a.ndim == 2 else ()) + ((m,) if c.ndim == 2 else ())
        dtype = "f" if "f" in (a.dtype, c.dtype) else "i"
        result = code.new_array(dtype, out_shape)
        b = code.builder

        def entry(i, j):
            if k > 64:
                value = self._dot_loop(code, a, _offset(b, i, k, 0), 1, c, j, m, k)
            else:
                value = self._sum_products(reader, [(a, _offset(b, i, k, p), c, _add(b, _offset(b, p, m, 0), j))
                                                    for p in range(k)])
            code.store(result, _add(b, _offset(b, i, m, 0), j), value)

        def row(i):
            code.count_loop(m, lambda j: entry(i, j))

        code.count_loop(n, row)
        if not out_shape:
            return code.load(result, 0)
        return result

    def np_outer(self, reader, args, kwargs):
        a = self.ravel(reader, args[0])
        c = self.ravel(reader, args[1])
        code = reader.code
        b = code.builder
        result = code.new_array("f", (a.size, c.size))

        def row(i):
            x = code.load(a, i)
            code.count_loop(c.size, lambda j: code.store(result, _add(b, _offset(b, i, c.size, 0), j),
                                                         code.mul(x, code.load(c, j))))

        code.count_loop(a.size, row)
        return result

    def np_array_equal(self, reader, args, kwargs):
        first = args[0]
        second = args[1] if len(args) > 1 else kwargs.get("a2")
        equal_nan = kwargs.get("equal_nan", args[2] if len(args) > 2 else False)
        if not contains_runtime([first, second]):
            return np.array_equal(first, second, equal_nan=equal_nan)
        if first is None or second is None:
            return False
        a, c = self.as_array(reader, first), self.as_array(reader, second)
        if a.shape != c.shape:
            return False
        if equal_nan:
            def same_or_nan(code, x, y):
                if x.kind != "f" and y.kind != "f":
                    return code.compare("==", x, y)
                x, y = code.as_float(x), code.as_float(y)
                b = code.builder
                equal = b.fcmp_ordered("oeq", x.value, y.value)
                both = b.and_(b.fcmp_unordered("uno", x.value, x.value), b.fcmp_unordered("uno", y.value, y.value))
                return Scalar("b", b.or_(equal, both))
            same = self.elementwise(reader, same_or_nan, [a, c], dtype="b")
        else:
            same = self.compare_values(reader, operator.eq, a, c)
        if isinstance(same, Scalar):
            return Scalar("b", same.value)
        return Scalar("b", self.reduce(reader, "all", same).value)

    def np_cross(self, reader, args, kwargs):
        if kwargs:
            raise Unsupported("cross with options")
        a, c = self.as_array(reader, args[0]), self.as_array(reader, args[1])
        code = reader.code
        if a.ndim != 1 or c.ndim != 1:
            if a.shape[-1] != 3 or c.shape[-1] != 3:
                raise Unsupported("cross of stacked vectors of length 2")
            # Stacked 3-vectors: broadcast the leading axes as NumPy does.
            lead = np.broadcast_shapes(a.shape[:-1], c.shape[:-1])
            result = code.new_array("f" if "f" in (a.dtype, c.dtype) else "i", lead + (3,))
            rows = math.prod(lead)
            a_rows, c_rows = a.size // 3, c.size // 3
            if rows > 16 and a_rows in (1, rows) and c_rows in (1, rows):
                b = code.builder

                def row(r):
                    x = [code.load(a, _offset(b, r, 3, i) if a_rows > 1 else i) for i in range(3)]
                    y = [code.load(c, _offset(b, r, 3, i) if c_rows > 1 else i) for i in range(3)]
                    for i in range(3):
                        j, k = (i + 1) % 3, (i + 2) % 3
                        code.store(result, _offset(b, r, 3, i), code.sub(code.mul(x[j], y[k]), code.mul(x[k], y[j])))

                code.count_loop(rows, row)
                return result
            ia = np.broadcast_to(np.arange(a.size).reshape(a.shape), lead + (3,)).reshape(-1, 3)
            ic = np.broadcast_to(np.arange(c.size).reshape(c.shape), lead + (3,)).reshape(-1, 3)
            for row in range(ia.shape[0]):
                x = [code.load(a, int(i)) for i in ia[row]]
                y = [code.load(c, int(i)) for i in ic[row]]
                for i in range(3):
                    j, k = (i + 1) % 3, (i + 2) % 3
                    code.store(result, row * 3 + i, code.sub(code.mul(x[j], y[k]), code.mul(x[k], y[j])))
            return result
        if a.size == 3 and c.size == 3:
            x = [code.load(a, i) for i in range(3)]
            y = [code.load(c, i) for i in range(3)]
            result = code.new_array("f" if "f" in (a.dtype, c.dtype) else "i", (3,))
            for i in range(3):
                j, k = (i + 1) % 3, (i + 2) % 3
                code.store(result, i, code.sub(code.mul(x[j], y[k]), code.mul(x[k], y[j])))
            return result
        if a.size == 2 and c.size == 2:
            x = [code.load(a, i) for i in range(2)]
            y = [code.load(c, i) for i in range(2)]
            return self._np(code.sub(code.mul(x[0], y[1]), code.mul(x[1], y[0])))
        raise ValueError("incompatible dimensions for cross product")

    def np_norm(self, reader, args, kwargs):
        array = self.as_array(reader, args[0])
        order = args[1] if len(args) > 1 else kwargs.get("ord")
        axis = args[2] if len(args) > 2 else kwargs.get("axis")
        code = reader.code
        if isinstance(axis, int) and not kwargs.get("keepdims") and order in (None, 2) and array.ndim > 1:
            # NumPy: sqrt(add.reduce(x * x, axis)).
            squares = self.elementwise(reader, lambda c, x, y: c.mul(self._np(x), self._np(y)), [array, array])
            sums = self.reduce(reader, "sum", squares, axis=axis)
            return self.elementwise(reader, lambda c, x: c.unary("sqrt", self._np(c.as_float(x)), numpy=True),
                                    [sums])
        if axis is not None and not (array.ndim == 1 and axis in (0, -1)) or kwargs.get("keepdims"):
            raise Unsupported("norm along an axis")
        if order is None or (order == 2 and array.ndim == 1) or (order == "fro"):
            # NumPy forms the sum of squares with a dot product.
            if array.dtype == "f" or array.size > 512:
                squares = self._sum_products(reader, [(array, i, array, i) for i in range(array.size)])
            else:
                squares = self._pairwise_sum(code, [code.mul(x, x) for x in (code.load(array, i)
                                                                             for i in range(array.size))])
            return code.unary("sqrt", self._np(code.as_float(squares)), numpy=True)
        if array.ndim == 1 and order in (1, np.inf, -np.inf):
            items = [code.unary("fabs", self._np(code.as_float(code.load(array, i))), numpy=True)
                     for i in range(array.size)]
            if order == 1:
                return self._np(self._pairwise_sum(code, items))
            pick = code.numpy_maximum if order == np.inf else code.numpy_minimum
            result = items[0]
            for x in items[1:]:
                result = pick(result, x)
            return result
        raise Unsupported(f"norm of order {order}")

    def np_trace(self, reader, args, kwargs):
        array = self.as_array(reader, args[0])
        code = reader.code
        n = min(array.shape)
        total = None
        for i in range(n):
            x = code.load(array, i * array.shape[1] + i)
            total = x if total is None else code.add(total, x)
        return self._np(total)

    def _lu(self, reader, matrix):
        """Partial-pivot elimination of a small square matrix, as straight code."""
        code = reader.code
        b = code.builder
        n = matrix.shape[0]
        if matrix.ndim != 2 or matrix.shape[1] != n:
            raise Unsupported("non-square solve")
        if n > 12:
            raise Unsupported("solve of a large system")
        a = [[code.as_float(code.load(matrix, i * n + j)) for j in range(n)] for i in range(n)]
        order = [I64(i) for i in range(n)]
        singular = I1(0)
        swaps = I1(0)
        for k in range(n):
            # Pick the largest pivot below the diagonal, as LAPACK does.
            best = code.unary("fabs", a[k][k])
            row = I64(k)
            for i in range(k + 1, n):
                size = code.unary("fabs", a[i][k])
                better = b.fcmp_ordered("ogt", size.value, best.value)
                best = code.select(better, size, best)
                row = b.select(better, I64(i), row)
            # Swap rows k and the chosen one with selects.
            for i in range(k + 1, n):
                chosen = b.icmp_signed("==", row, I64(i))
                for j in range(n):
                    upper, lower = a[k][j], a[i][j]
                    a[k][j] = code.select(chosen, lower, upper)
                    a[i][j] = code.select(chosen, upper, lower)
                order_k, order_i = order[k], order[i]
                order[k] = b.select(chosen, order_i, order_k)
                order[i] = b.select(chosen, order_k, order_i)
                swaps = b.xor(swaps, chosen)
            pivot = a[k][k]
            singular = b.or_(singular, b.fcmp_ordered("oeq", pivot.value, D(0.0)))
            for i in range(k + 1, n):
                factor = code.div(self._np(a[i][k]), self._np(pivot))
                a[i][k] = factor
                for j in range(k + 1, n):
                    a[i][j] = code.sub(a[i][j], code.mul(factor, a[k][j]))
        return a, order, singular, swaps

    def np_solve(self, reader, args, kwargs):
        code = reader.code
        b = code.builder
        matrix = self.as_array(reader, args[0])
        rhs = self.as_array(reader, args[1])
        n = matrix.shape[0]
        a, order, singular, _ = self._lu(reader, matrix)
        code.fail(singular, "error")
        columns = 1 if rhs.ndim == 1 else rhs.shape[1]
        if rhs.shape[0] != n:
            raise ValueError("solve: dimension mismatch")
        result = code.new_array("f", rhs.shape)
        for column in range(columns):
            values = [code.as_float(code.load(rhs, i * columns + column)) for i in range(n)]
            # Apply the row order: entry i of the permuted vector is values[order[i]].
            permuted = []
            for i in range(n):
                entry = values[0]
                for j in range(1, n):
                    entry = code.select(b.icmp_signed("==", order[i], I64(j)), values[j], entry)
                permuted.append(entry)
            y = []
            for i in range(n):
                total = permuted[i]
                for j in range(i):
                    total = code.sub(total, code.mul(a[i][j], y[j]))
                y.append(total)
            x = [None] * n
            for i in reversed(range(n)):
                total = y[i]
                for j in range(i + 1, n):
                    total = code.sub(total, code.mul(a[i][j], x[j]))
                x[i] = code.div(self._np(total), self._np(a[i][i]))
            for i in range(n):
                code.store(result, i * columns + column, x[i])
        return result

    def np_inv(self, reader, args, kwargs):
        matrix = self.as_array(reader, args[0])
        n = matrix.shape[0]
        identity = self.constant_array(reader, np.eye(n))
        return self.np_solve(reader, [matrix, identity], {})

    def np_det(self, reader, args, kwargs):
        code = reader.code
        matrix = self.as_array(reader, args[0])
        a, _, _, swaps = self._lu(reader, matrix)
        total = a[0][0]
        for i in range(1, matrix.shape[0]):
            total = code.mul(total, a[i][i])
        negated = code.neg(total)
        return self._np(code.select(swaps, negated, total))

    # ---- Other NumPy functions ------------------------------------------------------------
    def np_clip(self, reader, args, kwargs):
        value = args[0]
        lower = args[1] if len(args) > 1 else kwargs.get("a_min", kwargs.get("min"))
        upper = args[2] if len(args) > 2 else kwargs.get("a_max", kwargs.get("max"))

        def clip(code, x, *bounds):
            bounds = list(bounds)
            result = x
            if lower is not None:
                result = code.numpy_maximum(result, bounds.pop(0)) if "f" in (result.kind, ) or True else result
            if upper is not None:
                result = code.numpy_minimum(result, bounds.pop(0))
            return result

        operands = [value] + [bound for bound in (lower, upper) if bound is not None]
        return self.elementwise(reader, clip, operands)

    def np_where(self, reader, args, kwargs):
        if len(args) != 3:
            raise Unsupported("np.where with one argument")
        condition, a, c = args

        def where(code, test, x, y):
            if x.kind != y.kind and "f" not in (x.kind, y.kind):
                x, y = code.as_int(x), code.as_int(y)
            result = code.select(code.truth(test), x, y)
            result.numpy = True
            return result

        return self.elementwise(reader, where, [condition, a, c])

    def np_isclose(self, reader, args, kwargs):
        rtol = kwargs.get("rtol", args[2] if len(args) > 2 else 1e-5)
        atol = kwargs.get("atol", args[3] if len(args) > 3 else 1e-8)
        equal_nan = kwargs.get("equal_nan", args[4] if len(args) > 4 else False)
        if runtime(equal_nan):
            raise Unsupported("isclose with equal_nan known only as the code runs")

        def close(code, x, y, r, t):
            b = code.builder
            x, y = code.as_float(x), code.as_float(y)
            difference = code.unary("fabs", code.sub(x, y), numpy=True)
            limit = code.add(t, code.mul(r, code.unary("fabs", y, numpy=True)))
            # Within the tolerance of a finite second number, or the same number: an infinite
            # one is close to itself alone.
            inside = b.and_(code.compare("<=", difference, limit).value, code._finite(y.value))
            same = code.compare("==", x, y).value
            found = b.or_(inside, same)
            if equal_nan:
                found = b.or_(found, b.and_(b.fcmp_unordered("uno", x.value, x.value),
                                            b.fcmp_unordered("uno", y.value, y.value)))
            return Scalar("b", found, numpy=True)

        return self.elementwise(reader, close, [args[0], args[1], rtol, atol], dtype="b")

    def np_allclose(self, reader, args, kwargs):
        close = self.np_isclose(reader, args, kwargs)
        if isinstance(close, Scalar):
            return Scalar("b", close.value)
        result = self.reduce(reader, "all", close)
        return Scalar("b", result.value)

    def np_round(self, reader, args, kwargs):
        decimals = args[1] if len(args) > 1 else kwargs.get("decimals", 0)
        if decimals != 0:
            raise Unsupported("rounding to decimals at runtime")
        # NumPy's own number comes back, also for a whole number of Python's.
        return self.elementwise(reader, lambda c, x: c.unary("roundeven", x, numpy=True) if x.kind == "f"
                                else self._np(x), [args[0]])

    def np_polyval(self, reader, args, kwargs):
        """A polynomial at a number or an array, coefficient by coefficient as NumPy works it out."""
        names = dict(zip(("p", "x"), args))
        names.update(kwargs)
        if set(names) != {"p", "x"}:
            raise Unsupported("polyval with other arguments")
        coefficients = self.as_array(reader, names["p"])
        if coefficients.ndim != 1 or coefficients.dtype != "f":
            raise Unsupported("polynomial coefficients that are not one row of floats")
        count = coefficients.size

        def horner(code, value):
            value = code.as_float(value)
            total = code.constant(0.0, numpy=True)
            for index in range(count):
                total = code.add(code.mul(total, value), code.load(coefficients, index))
            total.numpy = True
            return total

        return self.elementwise(reader, horner, [names["x"]], dtype="f")

    def np_interp(self, reader, args, kwargs):
        if kwargs.get("period") is not None:
            raise Unsupported("periodic interpolation")
        x, xp, fp = args[0], args[1], args[2]
        left = args[3] if len(args) > 3 else kwargs.get("left")
        right = args[4] if len(args) > 4 else kwargs.get("right")
        xp_array = self.as_array(reader, xp)
        fp_array = self.as_array(reader, fp)
        if xp_array.ndim != 1 or fp_array.shape != xp_array.shape:
            raise ValueError("fp and xp are not of the same length")
        operands = [x] + [bound for bound in (left, right) if bound is not None]

        def interp(code, value, *bounds):
            bounds = list(bounds)
            low = bounds.pop(0) if left is not None else None
            high = bounds.pop(0) if right is not None else None
            return self._interp1(reader, code.as_float(value), xp_array, fp_array, low, high)

        return self.elementwise(reader, interp, operands, dtype="f")

    def _interp1(self, reader, x, xp, fp, left, right):
        """NumPy's interpolation of one value, with its rules at the ends and at nodes."""
        code = reader.code
        b = code.builder
        n = xp.size
        first_x, last_x = code.load(xp, 0), code.load(xp, n - 1)
        first_f, last_f = code.load(fp, 0), code.load(fp, n - 1)
        left = first_f if left is None else code.as_float(left)
        right = last_f if right is None else code.as_float(right)
        if n == 1:
            below = code.compare("<", x, first_x).value
            above = code.compare(">", x, first_x).value
            return self._np(code.select(below, left, code.select(above, right, first_f)))
        j = self._search(reader, xp, x, "right")
        j = Scalar("i", b.sub(j.value, I64(1)))
        # Keep j within [0, n - 2] for the formula; the ends are chosen below.
        jj = b.select(b.icmp_signed("<", j.value, I64(0)), I64(0), j.value)
        jj = b.select(b.icmp_signed(">", jj, I64(n - 2)), I64(n - 2), jj)
        x0, x1 = code.load(xp, jj), code.load(xp, b.add(jj, I64(1)))
        f0, f1 = code.load(fp, jj), code.load(fp, b.add(jj, I64(1)))
        slope = code.div(self._np(code.sub(f1, f0)), self._np(code.sub(x1, x0)))
        value = code.add(code.mul(slope, code.sub(x, x0)), f0)
        nan = code.isnan(value).value
        other = code.add(code.mul(slope, code.sub(x, x1)), f1)
        value = code.select(nan, other, value)
        flat = b.and_(code.isnan(value).value, code.compare("==", f0, f1).value)
        value = code.select(flat, f0, value)
        exact = code.compare("==", x0, x).value
        value = code.select(exact, f0, value)
        value = code.select(code.compare("==", x, last_x).value, last_f, value)
        value = code.select(code.compare("<", x, first_x).value, left, value)
        value = code.select(code.compare(">", x, last_x).value, right, value)
        return self._np(value)

    def _search(self, reader, array, x, side):
        """Index where ``x`` would be inserted in the sorted 1-d ``array``."""
        code = reader.code
        b = code.builder
        n = array.size
        x = code.as_float(x)
        if n <= 8:
            count = I64(0)
            missing = b.fcmp_unordered("uno", x.value, x.value)
            for i in range(n):
                element = code.as_float(code.load(array, i))
                before = code.compare("<" if side == "left" else "<=", element, x).value
                # NaN sorts last: a NaN value is inserted after every number.
                if side == "left":
                    before = b.or_(before, b.and_(missing, b.fcmp_ordered("ord", element.value, element.value)))
                else:
                    before = b.or_(before, missing)
                count = b.add(count, b.zext(before, I64))
            return Scalar("i", count, numpy=True)
        low = code.alloca(I64)
        high = code.alloca(I64)
        b.store(I64(0), low)
        b.store(I64(n), high)
        head, body, done = code.block("search"), code.block("search_step"), code.block("search_end")
        code.dominated_by(head, b.block)
        code.dominated_by(body, head)
        code.dominated_by(done, head)
        b.branch(head)
        b.position_at_end(head)
        lo, hi = b.load(low), b.load(high)
        b.cbranch(b.icmp_signed("<", lo, hi), body, done)
        b.position_at_end(body)
        middle = b.lshr(b.add(lo, hi), I64(1))
        element = b.load(b.gep(array.pointer, [middle]))
        before = b.fcmp_ordered("olt" if side == "left" else "ole", element, x.value)
        if side == "left":
            # NaN sorts last: a NaN value is inserted after every number.
            before = b.or_(before, b.and_(b.fcmp_unordered("uno", x.value, x.value),
                                          b.fcmp_ordered("ord", element, element)))
        else:
            before = b.or_(before, b.fcmp_unordered("uno", x.value, x.value))
        b.store(b.select(before, b.add(middle, I64(1)), lo), low)
        b.store(b.select(before, hi, middle), high)
        b.branch(head)
        b.position_at_end(done)
        return Scalar("i", b.load(low), numpy=True)

    def np_searchsorted(self, reader, args, kwargs):
        array = self.as_array(reader, args[0])
        side = kwargs.get("side", args[2] if len(args) > 2 else "left")
        if kwargs.get("sorter") is not None:
            raise Unsupported("searchsorted with a sorter")
        return self.elementwise(reader, lambda c, v: self._search(reader, array, v, side), [args[1]], dtype="i")


    def _bisect(self, side):
        def handler(reader, args, kwargs):
            items, value = args[0], args[1]
            if len(args) > 2 or kwargs:
                raise Unsupported("bisect with bounds")
            if not contains_runtime([items, value]):
                return (bisect.bisect_right if side == "right" else bisect.bisect_left)(items, value)
            array = self.as_array(reader, items)
            result = self._search(reader, array, self.number(reader, value), side)
            return Scalar("i", result.value)
        return handler


class _RuntimeRange:
    def __init__(self, start, stop, step):
        self.start, self.stop, self.step = start, stop, step


class _RuntimeEnumerate:
    def __init__(self, iterable):
        self.iterable = iterable


_OPERATOR_FUNCTIONS = {ast.Add: operator.add, ast.Mult: operator.mul, ast.Sub: operator.sub}


def _offset(builder, row, stride, offset):
    """``row * stride + offset`` for a known or runtime row."""
    if not isinstance(row, ir.Value):
        return row * stride + offset
    value = builder.mul(row, I64(stride)) if stride != 1 else row
    return builder.add(value, I64(offset)) if offset else value


def _evenly_spaced(terms):
    """(a, a_start, a_step, c, c_start, c_step) when product terms step evenly through two arrays."""
    a, i0, c, j0 = terms[0]
    if any(isinstance(x, ir.Value) for t in terms for x in (t[1], t[3])):
        return None
    di = terms[1][1] - i0 if len(terms) > 1 else 1
    dj = terms[1][3] - j0 if len(terms) > 1 else 1
    for p, (x, i, y, j) in enumerate(terms):
        if x is not a or y is not c or i != i0 + p * di or j != j0 + p * dj:
            return None
    return a, i0, di, c, j0, dj


def _add(builder, a, c):
    if not isinstance(a, ir.Value) and not isinstance(c, ir.Value):
        return a + c
    return builder.add(a if isinstance(a, ir.Value) else I64(a), c if isinstance(c, ir.Value) else I64(c))


def _divide(builder, index, size):
    """(index // size, index % size) for a known or runtime index."""
    if not isinstance(index, ir.Value):
        return divmod(index, size)
    if size == 1:
        return index, 0
    return builder.udiv(index, I64(size)), builder.urem(index, I64(size))


_LAPACK = {}
_SPECIAL = {}
# Relative step of a centred difference of a special function.
_SPECIAL_STEP = 2.220446049250313e-16 ** (1.0 / 3.0)


def _is_special(function):
    """True for a function of ``scipy.special``."""
    try:
        from scipy import special
    except ImportError:
        return False
    return getattr(special, getattr(function, "__name__", ""), None) is function


def _capsule_names():
    api = ctypes.pythonapi
    api.PyCapsule_GetName.restype = ctypes.c_char_p
    api.PyCapsule_GetName.argtypes = [ctypes.py_object]
    api.PyCapsule_GetPointer.restype = ctypes.c_void_p
    api.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    return api


def _special_address(name, count):
    """Address of SciPy's routine for special function ``name`` of ``count`` real numbers, or None."""
    key = (name, count)
    if key not in _SPECIAL:
        address = None
        try:
            from scipy.special import cython_special
            routines = cython_special.__pyx_capi__
        except (ImportError, AttributeError):
            routines = {}
        api = _capsule_names()
        wanted = "double (" + "double, " * count + "int __pyx_skip_dispatch)"
        for candidate in [name] + [f"__pyx_fuse_{index}{name}" for index in range(8)]:
            capsule = routines.get(candidate)
            if capsule is not None and api.PyCapsule_GetName(capsule).decode() == wanted:
                address = api.PyCapsule_GetPointer(capsule, api.PyCapsule_GetName(capsule))
                break
        _SPECIAL[key] = address
    return _SPECIAL[key]


def _lapack(name):
    """Address of SciPy's LAPACK routine ``name``, the one ``scipy.linalg`` calls."""
    address = _LAPACK.get(name)
    if address is None:
        from scipy.linalg import cython_lapack

        capsule = cython_lapack.__pyx_capi__[name]
        api = _capsule_names()
        address = _LAPACK[name] = api.PyCapsule_GetPointer(capsule, api.PyCapsule_GetName(capsule))
    return address
