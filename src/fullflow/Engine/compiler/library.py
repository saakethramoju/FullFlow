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
import collections
import math
import operator
import types

import numpy as np
from llvmlite import ir

from .emit import (TWO_KINDS, D, I64, Array, Chosen, Record, Scalar, Table, Unsupported, kinds_of,
                   nameable, of_two_kinds)
from .context import followed, value_kind
from .reader import OPAQUE, LocalDict, LocalList, LocalOnce, LocalView, Unbound, change, contains_runtime, runtime


from fullflow.Engine.scipy_parts import lapack_address
from fullflow.Engine.special import _is_special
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


def python_method(value, name):
    """The Python function behind ``type(value).name``, or None if it is built in."""
    for klass in type(value).__mro__:
        if name in klass.__dict__:
            attribute = klass.__dict__[name]
            if isinstance(attribute, types.FunctionType):
                return attribute
            return None
    return None


# What ``Library._asked`` gives where no class answers a comparison itself.
_NO_ANSWER = object()


def representative(value):
    """A Python object of the same type as a runtime value."""
    if isinstance(value, Array):
        return np.zeros(value.shape, dtype={"f": float, "i": np.int64, "b": bool}[value.dtype])
    if value.kind == "f":
        return np.float64(0.0) if value.numpy else 0.0
    if value.kind == "i":
        return np.int64(0) if value.numpy else 0
    return np.bool_(False) if value.numpy else False


_OPERATOR_AST = {
    operator.add: ast.Add, operator.sub: ast.Sub, operator.mul: ast.Mult, operator.truediv: ast.Div,
    operator.floordiv: ast.FloorDiv, operator.mod: ast.Mod, operator.pow: ast.Pow,
    operator.matmul: ast.MatMult, operator.and_: ast.BitAnd, operator.or_: ast.BitOr,
    operator.xor: ast.BitXor,
}
_COMPARE_SYMBOL = {operator.lt: "<", operator.le: "<=", operator.gt: ">", operator.ge: ">=",
                   operator.eq: "==", operator.ne: "!="}
_SYMBOL_OPERATOR = {v: k for k, v in _COMPARE_SYMBOL.items()}
_SYMBOL_NODE = {"<": ast.Lt, "<=": ast.LtE, ">": ast.Gt, ">=": ast.GtE, "==": ast.Eq, "!=": ast.NotEq}
_UNARY_NAMES = {ast.USub: "__neg__", ast.UAdd: "__pos__", ast.Invert: "__invert__"}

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


class Library:
    """Handlers for functions, operators, indexing and iteration."""

    def __init__(self, context):
        self.context = context
        self.handlers = {}
        self.component_drivers = {}     # id(component) -> (function, arguments) run for evaluate_states
        self.fresh = {}                 # id -> fixed arrays the code made itself, which nothing else holds
        self.became = {}                # id -> (what one of them holds since it was changed, the region where)
        self.parted = {}                # id -> those that another object of the code may stand for
        self._made = {}                 # id -> (an object the code made by calling its class, the region it was made in)
        self._register()

    def mark_fresh(self, result, *sources):
        """Note ``result`` as a new array when it is not one of ``sources`` and owns its data."""
        if isinstance(result, np.ndarray) and result.base is None and not any(result is x for x in sources):
            self.fresh[id(result)] = result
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
        h[math.copysign] = lambda r, a, k: self.scalar2(r, a, k, lambda c, x, y: c.copysign(x, y))
        h[math.fmod] = lambda r, a, k: self.scalar2(r, a, k, lambda c, x, y: c.fmod(x, y))
        h[math.isnan] = lambda r, a, k: r.code.isnan(self.number(r, a[0]))
        h[math.isinf] = lambda r, a, k: r.code.isinf(self.number(r, a[0]))
        h[math.isfinite] = lambda r, a, k: r.code.isfinite(self.number(r, a[0]))
        h[np.arctan2] = self._ufunc2(lambda c, x, y: c.atan2(x, y, numpy=True))
        h[np.hypot] = self._ufunc2(lambda c, x, y: c.hypot(x, y, numpy=True))
        h[np.copysign] = self._ufunc2(lambda c, x, y: c.copysign(x, y, numpy=True))
        h[np.fmod] = self._ufunc2(lambda c, x, y: c.fmod(x, y, numpy=True))
        h[np.maximum] = self._ufunc2(lambda c, x, y: c.numpy_maximum(x, y, scalar=True))
        h[np.minimum] = self._ufunc2(lambda c, x, y: c.numpy_minimum(x, y, scalar=True))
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
        h[np.where] = lambda reader, args, kwargs: self.as_array(reader, self.np_where(reader, args, kwargs))
        h[np.array] = lambda r, a, k: self.np_array(r, a, k, copy=k.pop("copy", True))
        h[np.asarray] = lambda r, a, k: self.np_array(r, a, k, copy=False)
        h[np.asanyarray] = h[np.asarray]
        h[np.ascontiguousarray] = h[np.asarray]
        h[np.copy] = lambda r, a, k: self.copy(r, self.as_array(r, a[0]))
        h[np.zeros] = self._filled(0.0)
        h[np.ones] = self._filled(1.0)
        h[np.empty] = self._filled(0.0)
        h[np.zeros_like] = self._filled_like(0.0)
        h[np.ones_like] = self._filled_like(1.0)
        h[np.empty_like] = self._filled_like(0.0)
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
        h[np.dot] = lambda r, a, k: self.dot(r, a[0], a[1])
        h[np.matmul] = lambda r, a, k: self.matmul(r, a[0], a[1])
        h[np.inner] = lambda r, a, k: self.dot(r, a[0], a[1])
        h[np.vdot] = lambda r, a, k: self.dot(r, self.ravel(r, a[0]), self.ravel(r, a[1]))
        h[np.transpose] = lambda r, a, k: self.transpose(r, self.as_array(r, a[0]))
        h[np.reshape] = lambda r, a, k: self.reshape(r, self.as_array(r, a[0]), a[1] if len(a) > 1 else k["newshape"])
        h[np.ravel] = lambda r, a, k: self.ravel(r, a[0])
        h[np.split] = lambda r, a, k: self.np_split(r, a, k, equal=True)
        h[np.array_split] = lambda r, a, k: self.np_split(r, a, k, equal=False)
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
        h[issubclass] = lambda r, a, k: issubclass(*a)
        h[any] = self._builtin_any_all(any)
        h[all] = self._builtin_any_all(all)
        h[list] = lambda r, a, k: LocalList(r.iterate(a[0]) if a else [])
        h[tuple] = lambda r, a, k: tuple(r.iterate(a[0]) if a else ())
        h[divmod] = lambda r, a, k: (r.binary(ast.FloorDiv, a[0], a[1]), r.binary(ast.Mod, a[0], a[1]))
        h[callable] = lambda r, a, k: callable(a[0]) if not runtime(a[0]) else False
        h[repr] = lambda r, a, k: self.text_of(r, a[0], "repr")
        h[str] = lambda r, a, k: self.text_of(r, a[0], "str") if len(a) == 1 and not k else (
            OPAQUE if contains_runtime((a, k)) else str(*a, **k))
        h[format] = lambda r, a, k: self.formatted(r, *a) if 1 <= len(a) <= 2 and not k else (
            OPAQUE if contains_runtime((a, k)) else format(*a, **k))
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
        from . import drivers
        from fullflow.Engine import tables
        h[drivers.number] = lambda r, a, k: self.context.attribute_slot(r, a[0], a[1])
        h[drivers.numbers] = lambda r, a, k: self.context.attribute_slot(r, a[0], a[1], arrays=True)
        h[drivers.optional] = lambda r, a, k: self.context.optional_slot(r, a[0], a[1])
        h[tables.table] = lambda r, a, k: self.context.table(r, *a)
        h[setattr] = lambda r, a, k: self.builtin_setattr(r, a)
        from fullflow.System.Components.Lookup import Lookup
        h[drivers.zero] = lambda r, a, k: Scalar("f", D(0.0), numpy=True)
        h[drivers.passes] = lambda r, a, k: _RuntimeRange(0, self._loop_bound(r, a[0]), 1)
        h[drivers.span] = lambda r, a, k: _RuntimeRange(self._loop_bound(r, a[0]), self._loop_bound(r, a[1]), 1)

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

    def _numpy_abs(self, code, x):
        if x.kind == "f":
            return code.unary("fabs", x, numpy=True)
        if x.kind == "b":
            return x
        b = code.builder
        value = code.as_int(x).value
        code._least(value)
        return Scalar("i", b.select(b.icmp_signed("<", value, I64(0)), b.neg(value), value), numpy=True)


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

    # ---- Operators ---------------------------------------------------------------
    def known_binary(self, reader, function, left, right):
        if plain(left) and plain(right):
            return self.mark_fresh(function(left, right), left, right)
        if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
            return self.binary(reader, _OPERATOR_AST[function], left, right)
        return self.dispatch_binary(reader, _OPERATOR_AST[function], left, right)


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
        if op is ast.Pow and isinstance(left, Array) and left.ndim and left.dtype == "f" \
                and type(right) in (int, float) and right in (0.5, -1):
            # NumPy takes the root of an array, and one over it, where the code names these two exponents.
            return self.handlers[np.sqrt](reader, [left], {}) if right == 0.5 \
                else self.binary(reader, ast.Div, 1.0, left)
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

    def compare(self, reader, symbol, left, right):
        code = reader.code
        if isinstance(left, Chosen) or isinstance(right, Chosen):
            # One of several known values, as an item of a list that is compared: each of them in turn.
            return reader.compare(_SYMBOL_NODE[symbol], left, right)
        if left is None or right is None or isinstance(left, str) or isinstance(right, str):
            if not runtime(left) and not runtime(right):
                # Two known values, as two lists hold them at one place beside values of the solve.
                return self.compare_values(reader, _SYMBOL_OPERATOR[symbol], left, right)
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
            if offset is None and self.context.mixes(array, selected, value):
                raise Unsupported("a part of an array that is given another part of it which it shares numbers with")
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


    # ---- Builtins -----------------------------------------------------------------------
    def builtin_abs(self, reader, args, kwargs):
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

    def _kept(self, reader, value):
        if isinstance(value, Array):
            return self.copy(reader, value)
        return value

    def record(self, reader, args, kwargs):
        """One tracked value into its slot on the recorder."""
        recorder, index, source = args
        value = reader.attribute(source, "value") if hasattr(source, "value") else source
        if isinstance(value, Chosen) and isinstance(source, _State):
            # A text is not kept by the code: the State holds it, the same through the steps.
            self.context.keeps_to(reader, source, value)
            return None
        reader.set_attribute(recorder, f"value_{index}", value)
        if nameable(value) and value_kind(value) is None and isinstance(source, _State):
            # A text that is known while the code is read: the State holds it at every step.
            self.context.layout.held.add(id(source))
        return None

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

    def _filled(self, fill):
        def handler(reader, args, kwargs):
            shape = args[0] if args else kwargs["shape"]
            dtype = args[1] if len(args) > 1 else kwargs.get("dtype")
            if contains_runtime(shape):
                raise Unsupported("array with a runtime shape")
            shape = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
            return self.full(reader, shape, fill, self._dtype(dtype))
        return handler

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
        if array.ndim > 1 and shape != array.shape:
            # NumPy copies an array that it holds column by column, as what it works out from a turned one.
            result.readonly = True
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
        self.context.note_apart(array, result)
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
    pass


_OPERATOR_FUNCTIONS = {ast.Add: operator.add, ast.Mult: operator.mul, ast.Sub: operator.sub}


def _offset(builder, row, stride, offset):
    """``row * stride + offset`` for a known or runtime row."""
    if not isinstance(row, ir.Value):
        return row * stride + offset
    value = builder.mul(row, I64(stride)) if stride != 1 else row
    return builder.add(value, I64(offset)) if offset else value


def _add(builder, a, c):
    if not isinstance(a, ir.Value) and not isinstance(c, ir.Value):
        return a + c
    return builder.add(a if isinstance(a, ir.Value) else I64(a), c if isinstance(c, ir.Value) else I64(c))


_LAPACK = {}


def _lapack(name):
    """Address of SciPy's LAPACK routine ``name``, the one ``scipy.linalg`` calls."""
    address = _LAPACK.get(name)
    if address is None:
        address = _LAPACK[name] = lapack_address(name)
    return address
