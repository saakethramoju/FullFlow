"""Native evaluation of the derived-State expression graph.

Derived States read by components are traced once with tracer values into a
CasADi SX function of their scalar leaf States. During an evaluation pass the
function answers those reads; outside a pass, and whenever a guard recorded
during tracing no longer holds, reads take the Python path. Every accepted
point compares native values with the Python path, so results never depend on
the native kernel.
"""

from __future__ import annotations

import builtins
import importlib.util
import contextlib
import math
import operator
import threading

import numpy as np

from fullflow.System.State import State, NATIVE_MISS
from fullflow.System.StateArray import StateArray, WHOLE_ARRAY_DERIVED
import fullflow.Engine.expressions as expressions

_ca = None
_import_failed = False
_real_float = float


def _load() -> bool:
    """Import CasADi on first use; False when it cannot be imported."""
    global _ca, _import_failed
    if _ca is None and not _import_failed:
        try:
            import casadi
        except Exception:
            _import_failed = True
        else:
            _ca = casadi
    return _ca is not None


# Evaluations of one program before its native parts are built: ACTIVATE_AFTER plus
# ACTIVATE_WORK divided by the component count. Tracing costs a few hundred evaluations
# of the program, and a small program's evaluation is cheap, so short solves and small
# networks stay in Python.
ACTIVATE_AFTER = 400
ACTIVATE_WORK = 4000


def activation_point(component_count: int) -> int:
    return ACTIVATE_AFTER + ACTIVATE_WORK // max(1, component_count)
# Private, for tests: None selects automatically, True builds at the first evaluation, False never.
_FORCE = None


def available() -> bool:
    if _import_failed or _FORCE is False:
        return False
    if _ca is not None:
        return True
    try:
        return importlib.util.find_spec("casadi") is not None
    except (ImportError, ValueError):
        return False


class GraphBreak(BaseException):
    """A traced operation has no native form.

    Derived from BaseException so that ``except Exception`` in traced code cannot
    hide it and continue on a fallback branch."""


class NativeMismatch(Exception):
    """Native values differ from the Python path at an accepted point."""


def _sx(x):
    return x.s if type(x) is Tracer else x


def _val(x):
    return x.v if type(x) is Tracer else x


class Tracer:
    """Scalar carrying a concrete float and its SX expression."""

    __slots__ = ("v", "s")
    guards: list = []
    budget = [0]
    guard_cap = [1 << 30]

    def __init__(self, v, s):
        budget = Tracer.budget
        budget[0] -= 1
        if budget[0] < 0:
            raise GraphBreak("expression exceeds the trace budget")
        if len(Tracer.guards) > Tracer.guard_cap[0]:
            raise GraphBreak("too many branch conditions")
        self.v = float(v)
        self.s = s

    def _binary(self, other, op, reflected=False):
        if isinstance(other, np.ndarray):
            return NotImplemented
        if type(other) is not Tracer:
            if isinstance(other, (bool, np.bool_)) or not isinstance(other, (int, float, np.floating, np.integer)):
                return NotImplemented
            other = float(other)
        a, b = (other, self) if reflected else (self, other)
        try:
            value = op(_val(a), _val(b))
        except (ArithmeticError, ValueError):
            # Code that catches the error continues on a branch valid only at this point.
            if op is operator.pow:
                for operand in (a, b):
                    if type(operand) is Tracer:
                        Tracer.guards.append(("eq", operand.s - operand.v, True))
            elif type(b) is Tracer:
                Tracer.guards.append(("eq", b.s, True))
            raise
        if type(value) is complex:
            raise GraphBreak("complex result")
        # Where Python raises, the native result must not be used instead.
        if op is operator.truediv and type(b) is Tracer:
            Tracer.guards.append(("ne", b.s, True))
        elif op is operator.pow:
            _power_guards(a, b)
        return Tracer(value, op(_sx(a), _sx(b)))

    def __add__(self, o): return self._binary(o, operator.add)
    def __radd__(self, o): return self._binary(o, operator.add, True)
    def __sub__(self, o): return self._binary(o, operator.sub)
    def __rsub__(self, o): return self._binary(o, operator.sub, True)
    def __mul__(self, o): return self._binary(o, operator.mul)
    def __rmul__(self, o): return self._binary(o, operator.mul, True)
    def __truediv__(self, o): return self._binary(o, operator.truediv)
    def __rtruediv__(self, o): return self._binary(o, operator.truediv, True)
    def __pow__(self, o): return self._binary(o, operator.pow)
    def __rpow__(self, o): return self._binary(o, operator.pow, True)
    def __neg__(self): return Tracer(-self.v, -self.s)
    def __pos__(self): return self
    def __abs__(self): return Tracer(abs(self.v), _ca.fabs(self.s))

    def _compare(self, other, op):
        if type(other) is not Tracer and not isinstance(other, (int, float, np.floating, np.integer)):
            raise GraphBreak("comparison with a non-numeric value")
        if isinstance(other, (bool, np.bool_)):
            raise GraphBreak("comparison with a bool")
        result = bool(op(self.v, _val(other)))
        Tracer.guards.append((op.__name__, self.s - _sx(other), result))
        return result

    def __lt__(self, o): return self._compare(o, operator.lt)
    def __le__(self, o): return self._compare(o, operator.le)
    def __gt__(self, o): return self._compare(o, operator.gt)
    def __ge__(self, o): return self._compare(o, operator.ge)

    def __eq__(self, o): return self._compare(o, operator.eq)
    def __ne__(self, o): return self._compare(o, operator.ne)

    __hash__ = None

    def __bool__(self):
        result = self.v != 0.0
        Tracer.guards.append(("ne", self.s, result))
        return result

    def __float__(self):
        raise GraphBreak("float() of a traced value")

    def __int__(self):
        raise GraphBreak("int() of a traced value")

    def __index__(self):
        raise GraphBreak("index from a traced value")

    def __round__(self, *args):
        raise GraphBreak("round() of a traced value")

    # Object-dtype NumPy ufunc loops call these methods.
    def sqrt(self): return Tracer(math.sqrt(self.v), _ca.sqrt(self.s))
    def exp(self): return Tracer(math.exp(self.v), _ca.exp(self.s))
    def log(self): return Tracer(math.log(self.v), _ca.log(self.s))
    def sin(self): return Tracer(math.sin(self.v), _ca.sin(self.s))
    def cos(self): return Tracer(math.cos(self.v), _ca.cos(self.s))
    def tan(self): return Tracer(math.tan(self.v), _ca.tan(self.s))
    def arcsin(self): return Tracer(math.asin(self.v), _ca.asin(self.s))
    def arccos(self): return Tracer(math.acos(self.v), _ca.acos(self.s))
    def arctan(self): return Tracer(math.atan(self.v), _ca.atan(self.s))
    def sinh(self): return Tracer(math.sinh(self.v), _ca.sinh(self.s))
    def cosh(self): return Tracer(math.cosh(self.v), _ca.cosh(self.s))
    def tanh(self): return Tracer(math.tanh(self.v), _ca.tanh(self.s))
    def log10(self): return Tracer(math.log10(self.v), _ca.log10(self.s))
    def arctan2(self, o): return _binary_function(self, o, math.atan2, _ca.atan2)
    def hypot(self, o): return _binary_function(self, o, math.hypot, lambda a, b: _ca.sqrt(a * a + b * b))
    def conjugate(self): return self


_COMPARE = {"ge": operator.ge, "gt": operator.gt, "le": operator.le, "lt": operator.lt}


def _power_guards(base, exponent):
    if type(exponent) is Tracer:
        if type(base) is Tracer:
            Tracer.guards.append(("gt", base.s, True))
        return
    if type(base) is not Tracer:
        return
    if float(exponent).is_integer():
        if exponent < 0:
            Tracer.guards.append(("ne", base.s, True))
    elif exponent > 0:
        Tracer.guards.append(("ge", base.s, True))
    else:
        Tracer.guards.append(("gt", base.s, True))


def _numeric_operand(x) -> bool:
    return type(x) is Tracer or (isinstance(x, (int, float, np.floating, np.integer))
                                 and not isinstance(x, (bool, np.bool_)))


def _binary_function(a, b, concrete, symbolic):
    if not (_numeric_operand(a) and _numeric_operand(b)):
        raise GraphBreak(f"{concrete.__name__} with a non-numeric operand")
    return Tracer(concrete(float(_val(a)), float(_val(b))), symbolic(_sx(a), _sx(b)))


def _math_unary(name, symbolic, domain=()):
    original = getattr(math, name)

    def call(x, *args):
        if type(x) is Tracer and not args:
            for op, bound in domain:
                Tracer.guards.append((op, x.s - bound, _COMPARE[op](x.v - bound, 0.0)))
            return Tracer(original(x.v), symbolic(x.s))
        return original(x, *args)
    call.__name__ = name
    return call


def _math_log(x, *base):
    if type(x) is Tracer or (base and type(base[0]) is Tracer):
        if len(base) > 1:
            return _real["math.log"](x, *base)
        if not base:
            Tracer.guards.append(("gt", x.s, x.v > 0.0))
            return Tracer(_real["math.log"](x.v), _ca.log(x.s))
        return _binary_function(x, base[0], _real["math.log"], lambda a, b: _ca.log(a) / _ca.log(b))
    return _real["math.log"](x, *base)


def _math_binary(name, symbolic):
    original = getattr(math, name)

    def call(a, b):
        if type(a) is Tracer or type(b) is Tracer:
            return _binary_function(a, b, original, symbolic)
        return original(a, b)
    call.__name__ = name
    return call


def _math_predicate(name, symbolic_op):
    original = getattr(math, name)

    def call(x):
        if type(x) is Tracer:
            result = original(x.v)
            Tracer.guards.append((symbolic_op, x.s, result))
            return result
        return original(x)
    call.__name__ = name
    return call


def _math_functions():
    ca = _ca
    unary = {
        "sqrt": ca.sqrt, "exp": ca.exp, "log10": ca.log10, "sin": ca.sin, "cos": ca.cos,
        "tan": ca.tan, "asin": ca.asin, "acos": ca.acos, "atan": ca.atan, "sinh": ca.sinh,
        "cosh": ca.cosh, "tanh": ca.tanh, "fabs": ca.fabs, "expm1": lambda s: ca.exp(s) - 1.0,
        "log1p": lambda s: ca.log(1.0 + s),
    }
    domains = {"sqrt": (("ge", 0.0),), "log10": (("gt", 0.0),), "asin": (("ge", -1.0), ("le", 1.0)),
               "acos": (("ge", -1.0), ("le", 1.0)), "log1p": (("gt", -1.0),)}
    functions = {name: _math_unary(name, symbolic, domains.get(name, ()))
                 for name, symbolic in unary.items()}
    functions["log"] = _math_log
    functions["atan2"] = _math_binary("atan2", ca.atan2)
    functions["pow"] = _math_binary("pow", lambda a, b: a ** b)
    functions["hypot"] = _math_binary("hypot", lambda a, b: ca.sqrt(a * a + b * b))
    functions["isfinite"] = _math_predicate("isfinite", "isfinite")
    functions["isnan"] = _math_predicate("isnan", "isnan")
    return functions


def _contains_tracer(value) -> bool:
    if type(value) is Tracer:
        return True
    if isinstance(value, np.ndarray):
        return value.dtype == object and any(type(x) is Tracer for x in value.flat)
    if isinstance(value, (list, tuple)):
        return any(_contains_tracer(x) for x in value)
    return False


_real: dict = {"math.log": math.log}
_lock = threading.RLock()


def _asarray(a, dtype=None, *args, **kwargs):
    if _contains_tracer(a):
        if dtype not in (None, float, np.float64, object):
            raise GraphBreak(f"asarray to {dtype}")
        return a if isinstance(a, np.ndarray) else _real["array"](a, dtype=object)
    return _real["asarray"](a, dtype, *args, **kwargs)


def _array(a, dtype=None, *args, **kwargs):
    if _contains_tracer(a):
        if dtype not in (None, float, np.float64, object):
            raise GraphBreak(f"array to {dtype}")
        return _real["array"](a, dtype=object)
    return _real["array"](a, dtype, *args, **kwargs)


def _isfinite(a, *args, **kwargs):
    if type(a) is Tracer:
        result = math.isfinite(a.v)
        Tracer.guards.append(("isfinite", a.s, result))
        return result
    if _contains_tracer(a):
        raise GraphBreak("isfinite on a traced array")
    return _real["isfinite"](a, *args, **kwargs)


class _FloatMeta(type):
    def __instancecheck__(cls, obj):
        return isinstance(obj, _real_float)

    def __subclasscheck__(cls, sub):
        return issubclass(sub, _real_float)


class _TracingFloat(_real_float, metaclass=_FloatMeta):
    """Stands in for ``float`` while tracing so that ``float(x)`` keeps a traced value."""

    dtype = np.dtype(np.float64)

    def __new__(cls, x=0.0):
        if type(x) is Tracer:
            return x
        if type(x) is not _real_float and not isinstance(x, (str, bytes)):
            convert = getattr(type(x), "__float__", None)
            if convert is not None:
                value = convert(x)
                if type(value) is Tracer:
                    return value
                return _real_float(value)
        return _real_float(x)


def _object_constructor(name):
    original = getattr(np, name)

    def call(*args, **kwargs):
        dtype = kwargs.get("dtype")
        if dtype is None and name in ("full", "zeros", "ones", "empty", "eye", "identity") and len(args) > 1 + (name == "full"):
            dtype = args[1 + (name == "full")]
        like = name.endswith("_like")
        if like and dtype is None:
            source = args[0] if args else kwargs.get("a")
            if not (isinstance(source, np.ndarray) and source.dtype in (np.float64, object)) and not _contains_tracer(source):
                return original(*args, **kwargs)
        if dtype not in (None, float, _real_float, np.float64, "float", "float64", "f8", "d"):
            return original(*args, **kwargs)
        kwargs.pop("dtype", None)
        if not like and len(args) > 1 + (name == "full"):
            args = args[:1 + (name == "full")]
        out = original(*args, **kwargs, dtype=np.float64)
        if name == "empty" or name == "empty_like":
            out.fill(0.0)
        if name in ("full", "full_like"):
            fill = args[1] if len(args) > 1 else kwargs.get("fill_value")
            if type(fill) is Tracer:
                result = _real["array"]([fill] * out.size, dtype=object).reshape(out.shape)
                return result
        return out.astype(object)
    call.__name__ = name
    return call


_CONSTRUCTORS = ("zeros", "ones", "empty", "full", "zeros_like", "ones_like", "empty_like",
                 "full_like", "eye", "identity")


def _sx_matrix(a):
    a = _real["asarray"](a, dtype=object) if not isinstance(a, np.ndarray) else a
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if a.ndim != 2:
        raise GraphBreak("linear algebra on arrays with more than two dimensions")
    rows = []
    for row in a:
        for item in row:
            if type(item) is not Tracer and (isinstance(item, (bool, np.bool_))
                                             or not isinstance(item, (int, float, np.floating, np.integer))):
                raise GraphBreak("linear algebra on non-numeric values")
        rows.append(_ca.horzcat(*[_sx(item) if type(item) is Tracer else _ca.SX(_real_float(item)) for item in row]))
    concrete = np.array([[_real_float(_val(item)) for item in row] for row in a])
    return _ca.vertcat(*rows), concrete


def _tracers(sx, concrete, shape):
    out = np.empty(concrete.size, dtype=object)
    flat = concrete.ravel(order="F") if concrete.ndim == 2 else concrete.ravel()
    for k in range(concrete.size):
        out[k] = Tracer(flat[k], sx[k])
    if concrete.ndim == 2:
        return out.reshape(concrete.shape, order="F").reshape(shape)
    return out.reshape(shape)


def _solve(a, b):
    if not (_contains_tracer(a) or _contains_tracer(b)):
        return _real["solve"](a, b)
    A, a_concrete = _sx_matrix(a)
    B, b_concrete = _sx_matrix(b)
    if a_concrete.shape[0] != a_concrete.shape[1] or a_concrete.shape[0] > 12:
        raise GraphBreak("numpy.linalg.solve beyond small square systems")
    b_shape = np.shape(b)
    value = _real["solve"](a_concrete, b_concrete.reshape(b_shape))
    x = _ca.solve(A, B)
    return _tracers(x, np.asarray(value).reshape(b_concrete.shape), b_shape)


def _inv(a):
    if not _contains_tracer(a):
        return _real["inv"](a)
    A, concrete = _sx_matrix(a)
    if concrete.shape[0] != concrete.shape[1] or concrete.shape[0] > 6:
        raise GraphBreak("numpy.linalg.inv beyond small square matrices")
    value = _real["inv"](concrete)
    return _tracers(_ca.inv(A), value, value.shape)


_INTERPOLANTS: dict = {}


def _interp(x, xp, fp, left=None, right=None, period=None):
    if not _contains_tracer(x):
        if _contains_tracer(xp) or _contains_tracer(fp) or _contains_tracer(left) or _contains_tracer(right):
            raise GraphBreak("numpy.interp with traced sample points")
        return _real["interp"](x, xp, fp, left, right, period)
    if period is not None or _contains_tracer(xp) or _contains_tracer(fp):
        raise GraphBreak("numpy.interp with traced sample points or a period")
    xp = _real["asarray"](xp, dtype=np.float64)
    fp = _real["asarray"](fp, dtype=np.float64)
    if xp.ndim != 1 or xp.shape != fp.shape or xp.size < 2 or not np.all(np.diff(xp) > 0):
        raise GraphBreak("numpy.interp outside strictly increasing one-dimensional samples")
    for bound in (left, right):
        if bound is not None and not _numeric_operand(bound):
            raise GraphBreak("numpy.interp with a non-numeric bound")
    key = (xp.tobytes(), fp.tobytes())
    function = _INTERPOLANTS.get(key)
    if function is None:
        function = _INTERPOLANTS[key] = _ca.interpolant("interp", "linear", [xp], fp)
    low = fp[0] if left is None else _real_float(_val(left))
    high = fp[-1] if right is None else _real_float(_val(right))

    def one(item):
        if type(item) is not Tracer:
            return _real["interp"](item, xp, fp, left, right)
        value = _real["interp"](item.v, xp, fp, left, right)
        clipped = _ca.fmin(_ca.fmax(item.s, xp[0]), xp[-1])
        inside = function(clipped)
        symbol = _ca.if_else(item.s < xp[0], low, _ca.if_else(item.s > xp[-1], high, inside))
        return Tracer(value, symbol)

    if isinstance(x, np.ndarray):
        out = np.empty(x.shape, dtype=object)
        for index in np.ndindex(x.shape):
            out[index] = one(x[index])
        return out
    return one(x)


def _isnan(a, *args, **kwargs):
    if type(a) is Tracer:
        result = math.isnan(a.v)
        Tracer.guards.append(("isnan", a.s, result))
        return result
    if _contains_tracer(a):
        raise GraphBreak("isnan on a traced array")
    return _real["isnan"](a, *args, **kwargs)


def _unsupported(name):
    original = _real[name]

    def call(*args, **kwargs):
        if any(_contains_tracer(a) for a in args) or any(_contains_tracer(v) for v in kwargs.values()):
            raise GraphBreak(f"numpy.{name} on traced values")
        return original(*args, **kwargs)
    return call


def _select(name, pick):
    original = getattr(builtins, name)

    def call(*args, **kwargs):
        items = args
        if len(args) == 1 and type(args[0]) in (list, tuple):
            items = args[0]
        if (len(items) >= 2 and not kwargs and type(items) in (list, tuple)
                and any(type(item) is Tracer for item in items)):
            for operand in items:
                if type(operand) is not Tracer and (
                        isinstance(operand, (bool, np.bool_))
                        or not isinstance(operand, (int, float, np.floating, np.integer))):
                    raise GraphBreak(f"{name}() with a non-numeric operand")
            # Python keeps the current item unless the next one is strictly preferred, also for NaN.
            current = items[0]
            for item in items[1:]:
                if type(current) is not Tracer and type(item) is not Tracer:
                    current = item if pick(item, current) else current
                    continue
                value = _val(item) if pick(_val(item), _val(current)) else _val(current)
                symbol = _ca.if_else(pick(_sx(item), _sx(current)), _sx(item), _sx(current))
                current = Tracer(value, symbol)
            return current
        return original(*args, **kwargs)
    return call


_MATH = None
_LOOKUP_ENTRIES = ("get_output", "evaluate_states", "_call_new")


def _lookup_break(*args, **kwargs):
    raise GraphBreak("Lookup evaluates in Python")


def _numeric_value(value):
    """``value`` as a float, a Tracer or an array; GraphBreak for anything else."""
    if type(value) is Tracer:
        return value
    if isinstance(value, (bool, np.bool_)):
        raise GraphBreak("assigns a bool")
    if isinstance(value, (int, float, np.floating, np.integer)):
        return float(value)
    if isinstance(value, np.ndarray) and value.dtype.kind in "fiuO":
        return value
    raise GraphBreak(f"assigns a value of type {type(value).__name__}")


class Constant:
    """A non-numeric value assigned while tracing; fixed for the traced variant."""

    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value


class Writes:
    """States and component attributes assigned while tracing, in assignment order:
    key -> ((kind, owner, attribute name), value)."""

    def __init__(self, attribute_leaf, slot_leaf):
        self.entries = {}
        self.attribute_leaf = attribute_leaf
        self.slot_leaf = slot_leaf


@contextlib.contextmanager
def tracing(leaf_for, members, writes=None, derivative_for=None):
    """State reads return tracers inside the block; ``leaf_for`` maps leaf States to tracers.

    With ``writes``, State and StateArray assignments and plain numeric component
    attributes are captured instead of applied. ``derivative_for(state, node)`` traces
    reads of derivative States; without it they have no native form.
    """
    global _MATH
    from fullflow.System.Component import Component
    from fullflow.System.Components.Lookup import Lookup

    memo = {}
    derived_keys = []
    saved = (State.value, State._math_value, State.numeric_value, StateArray.value,
             StateArray._math_value, expressions.ScalarExpression.__call__)
    numpy_saved = (np.asarray, np.array, np.isfinite, np.linalg.solve, np.linalg.inv, np.isnan)
    if _MATH is None:
        _MATH = _math_functions()
    math_saved = {name: getattr(math, name) for name in _MATH}

    def state_value(self):
        key = id(self)
        hit = memo.get(key)
        if hit is not None:
            Tracer.guards.extend(hit[1])
            return hit[0]
        start = len(Tracer.guards)
        expr = self._expr
        if expr is None:
            out = leaf_for(self)
        elif getattr(expr, "_fullflow_derivative", False):
            if derivative_for is None:
                raise GraphBreak("derivative node")
            out = derivative_for(self, expr)
            derived_keys.append(key)
        elif (type(self) is not State or self._lower_bound != -math.inf
              or self._upper_bound != math.inf or self._keep_feasible):
            raise GraphBreak("derived State with bounds")
        else:
            entry = members.get(key)
            if entry is not None and entry[2] is expr:
                array, index, _ = entry
                whole_key = ("whole", id(array))
                hit = memo.get(whole_key)
                if hit is not None:
                    Tracer.guards.extend(hit[1])
                    whole = hit[0]
                else:
                    whole_start = len(Tracer.guards)
                    whole = array._whole_array_source.value
                    memo[whole_key] = (whole, Tracer.guards[whole_start:])
                    derived_keys.append(whole_key)
                out = whole[index]
            else:
                out = expr()
            if self._array_shape is not None and np.shape(out) != self._array_shape:
                raise GraphBreak("derived array changes shape")
            derived_keys.append(key)
        if isinstance(out, np.ndarray) and out.dtype != object:
            out = out.copy()
        memo[key] = (out, Tracer.guards[start:])
        return out

    def array_value(self):
        values = [member.value for member in self._flat_members]
        return _real["array"](values, dtype=object).reshape(self.shape)

    def record(key, entry, value):
        writes.entries.pop(key, None)
        writes.entries[key] = (entry, value)
        for derived in derived_keys:
            memo.pop(derived, None)
        derived_keys.clear()
        memo[key] = (value, [])

    def state_assign(self, value):
        if self._expr is not None:
            raise GraphBreak("assigns a derived State")
        if type(self) is not State:
            raise GraphBreak(f"assigns a {type(self).__name__}")
        if self._keep_feasible:
            raise GraphBreak("assigns a State with keep_feasible")
        if type(value) is bool and self._array_shape is None:
            # A flag set on one side of a guarded branch is constant within the variant.
            record(id(self), ("state", self, None), Constant(value))
            memo[id(self)] = (value, [])
            return
        value = _numeric_value(value)
        if isinstance(value, np.ndarray):
            if self._array_shape is None or value.shape != self._array_shape:
                raise GraphBreak("assigns an array of another shape")
            if value.dtype != object:
                value = value.astype(float)
        elif self._array_shape is not None:
            raise GraphBreak("assigns a scalar to an array State")
        if type(value) is _real_float:
            if self._lower_bound != -math.inf or self._upper_bound != math.inf:
                raise GraphBreak("assigns a constant to a bounded State")
        elif self._lower_bound != -math.inf or self._upper_bound != math.inf:
            if type(value) is not Tracer:
                raise GraphBreak("assigns an array to a bounded State")
            # Python validates bounds on assignment; the native path requires them to hold.
            Tracer.guards.append(("ge", value.s - self._lower_bound, True))
            Tracer.guards.append(("le", value.s - self._upper_bound, True))
        record(id(self), ("state", self, None), value)

    def array_assign(self, value):
        values = value if isinstance(value, np.ndarray) and value.dtype == object else _real["asarray"](value)
        if values.shape != self.shape:
            raise GraphBreak("assigns a StateArray of another shape")
        seen = {}
        for state, number in zip(self._members.flat, values.flat):
            if id(state) in seen:
                raise GraphBreak("assigns repeated StateArray members")
            seen[id(state)] = True
            state_assign(state, number)

    def history(slot, label):
        def read(self):
            if type(self) is not State:
                raise GraphBreak(f"reads {label} of a {type(self).__name__}")
            if getattr(self, slot) is None:
                writes.slot_leaf(self, slot)
                raise ValueError(f"State has no {label}")
            return writes.slot_leaf(self, slot)
        return property(read)

    def component_getattribute(self, name):
        value = object.__getattribute__(self, name)
        if (type(value) is _real_float or type(value) is np.float64) and name in object.__getattribute__(self, "__dict__"):
            key = ("attribute", id(self), name)
            hit = memo.get(key)
            if hit is not None:
                return hit[0]
            tracer = writes.attribute_leaf(self, name, value)
            memo[key] = (tracer, [])
            return tracer
        return value

    def component_setattr(self, name, value):
        if type(value) is not Tracer and (isinstance(value, (bool, np.bool_))
                                          or not isinstance(value, (int, float, np.floating))):
            raise GraphBreak(f"assigns attribute {name!r} of type {type(value).__name__}")
        record(("attribute", id(self), name), ("attribute", self, name),
               value if type(value) is Tracer else float(value))

    with _lock:
        _real.update(asarray=np.asarray, array=np.array, isfinite=np.isfinite,
                     solve=np.linalg.solve, inv=np.linalg.inv, isnan=np.isnan, interp=np.interp)
        interp_saved = np.interp
        np.interp = _interp
        if writes is None:
            State.value = property(state_value)
            StateArray.value = property(array_value)
        else:
            State.value = property(state_value, state_assign)
            StateArray.value = property(array_value, array_assign)
            component_saved = (Component.__dict__.get("__getattribute__"), Component.__dict__.get("__setattr__"))
            history_saved = (State.previous, State.second_previous)
            State.previous = history("_previous", "previous")
            State.second_previous = history("_second_previous", "second_previous")
            Component.__getattribute__ = component_getattribute
            Component.__setattr__ = component_setattr
        State._math_value = state_value
        State.numeric_value = property(state_value)
        StateArray._math_value = array_value
        expressions.ScalarExpression.__call__ = expressions.BinaryExpression.__call__
        builtins_saved = (builtins.max, builtins.min)
        builtins.max, builtins.min = _select("max", operator.gt), _select("min", operator.lt)
        np.asarray, np.array, np.isfinite = _asarray, _array, _isfinite
        np.linalg.solve, np.linalg.inv, np.isnan = _solve, _inv, _isnan
        constructors_saved = {name: getattr(np, name) for name in _CONSTRUCTORS}
        if writes is not None:
            for name in _CONSTRUCTORS:
                setattr(np, name, _object_constructor(name))
        builtins.float = _TracingFloat
        lookup_saved = {name: Lookup.__dict__[name] for name in _LOOKUP_ENTRIES if name in Lookup.__dict__}
        for name in lookup_saved:
            setattr(Lookup, name, _lookup_break)
        for name, function in _MATH.items():
            setattr(math, name, function)
        Tracer.guards = []
        try:
            yield memo
        finally:
            (State.value, State._math_value, State.numeric_value, StateArray.value,
             StateArray._math_value, expressions.ScalarExpression.__call__) = saved
            np.asarray, np.array, np.isfinite, np.linalg.solve, np.linalg.inv, np.isnan = numpy_saved
            builtins.max, builtins.min = builtins_saved
            builtins.float = _real_float
            for name, function in lookup_saved.items():
                setattr(Lookup, name, function)
            np.interp = interp_saved
            for name, function in constructors_saved.items():
                setattr(np, name, function)
            for name, function in math_saved.items():
                setattr(math, name, function)
            if writes is not None:
                State.previous, State.second_previous = history_saved
                for attribute, original in zip(("__getattribute__", "__setattr__"), component_saved):
                    if original is None:
                        delattr(Component, attribute)
                    else:
                        setattr(Component, attribute, original)


def _flatten(out):
    """Traced output -> (SX list, concrete list, shape, scalar kind)."""
    if type(out) is Tracer:
        return [out.s], [out.v], None
    if isinstance(out, np.ndarray):
        sx, values = [], []
        for item in out.flat:
            if type(item) is Tracer:
                sx.append(item.s)
                values.append(item.v)
            elif isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, float, np.floating, np.integer)):
                raise GraphBreak("non-numeric array element")
            else:
                sx.append(_ca.SX(float(item)))
                values.append(float(item))
        return sx, values, out.shape
    raise GraphBreak(f"output of type {type(out).__name__}")


def _whole_array_members(roots):
    """Members of StateArrays derived as a whole, reachable from the roots' StateArrays."""
    members = {}
    seen = set()

    def visit(array):
        if id(array) in seen:
            return
        seen.add(id(array))
        if array._whole_array_source is None:
            return
        for index, member, expression in zip(np.ndindex(array.shape), array._flat_members,
                                             array._whole_array_expressions):
            members[id(member)] = (array, index, expression)
    for owner in list(WHOLE_ARRAY_DERIVED):
        visit(owner)
    return members


def _none():
    return None


class _Untraceable:
    """Marks a derived State whose expression has no native form."""

    __slots__ = ()

    def read(self, state):
        return NATIVE_MISS

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        return (_untraceable, ())


UNTRACEABLE = _Untraceable()


def _untraceable():
    return UNTRACEABLE


_ROUNDING = 1e-12
# Traced operations per root; SX construction costs about 10 microseconds each.
_TRACE_BUDGET = 300


class _Group:
    """One native function over the leaves that a set of roots depends on."""

    __slots__ = ("function", "input", "output", "evaluate", "gather", "dirty", "leaf_ids",
                 "guard", "evaluations", "buffer")

    def __init__(self, leaf_entries, outputs, guard):
        symbols = [symbol for _, symbols_, _ in leaf_entries for symbol in symbols_]
        x = _ca.vertcat(*symbols)
        y = _ca.vertcat(*outputs, guard)
        self.function = _ca.Function("derived", [x], [y])
        self.input = np.zeros(len(symbols))
        self.output = np.zeros(y.shape[0])
        self.buffer, self.evaluate = self.function.buffer()
        self.buffer.set_arg(0, memoryview(self.input))
        self.buffer.set_res(0, memoryview(self.output))
        self.guard = y.shape[0] - 1
        self.leaf_ids = frozenset(id(state) for state, _, _ in leaf_entries)
        namespace = {}
        parts = []
        for i, (state, _, is_array) in enumerate(leaf_entries):
            namespace[f"l{i}"] = state
            parts.append(f"*l{i}._value.ravel()" if is_array else f"l{i}._value")
        source = "def gather():\n    return (" + ", ".join(parts) + ",)\n"
        exec(compile(source, "<fullflow-native-gather>", "exec"), namespace)
        self.gather = namespace["gather"]
        self.dirty = True
        self.evaluations = 0

    def refresh(self) -> int:
        """1 when the guards hold, 0 when they do not, -1 when a leaf is not numeric."""
        try:
            self.input[:] = self.gather()
        except (TypeError, ValueError):
            return -1
        self.evaluate()
        self.evaluations += 1
        if self.output[self.guard] != 1.0:
            return 0
        self.dirty = False
        return 1


def _guard_condition(op, d, result):
    if op == "isfinite":
        condition = _ca.fabs(d) < _ca.inf
    elif op == "isnan":
        condition = d != d
    elif op == "eq":
        condition = d == 0
    elif op == "ne":
        condition = d != 0
    elif op == "lt":
        condition = d < 0
    elif op == "le":
        condition = d <= 0
    elif op == "gt":
        condition = d > 0
    else:
        condition = d >= 0
    return condition if result else _ca.logic_not(condition)


_suspended = [0]


@contextlib.contextmanager
def suspended():
    """Derived reads take the Python path inside the block."""
    _suspended[0] += 1
    try:
        yield
    finally:
        _suspended[0] -= 1


class DerivedKernel:
    """Native values for a set of derived States read during evaluation passes."""

    def __init__(self, roots):
        self.slots = {}
        self.breaks = {}
        self.active = False
        self.disabled = None
        self.groups = ()
        self.roots = ()
        self.leaf_states = ()
        if not _load():
            self.disabled = "casadi could not be imported"
            return
        members = _whole_array_members(roots)
        leaf_entries = []
        leaf_index = {}

        def leaf_for(state):
            key = id(state)
            if key in leaf_index:
                return leaf_index[key][1]
            value = state._value
            if (type(state) is not State or state._lower_bound != -math.inf
                    or state._upper_bound != math.inf or state._keep_feasible):
                raise GraphBreak("leaf State has bounds")
            if type(value) is _real_float and state._array_shape is None:
                symbol = _ca.SX.sym(f"x{len(leaf_entries)}")
                tracer = Tracer(value, symbol)
                entry = (state, [symbol], False)
            elif (type(value) is np.ndarray and value.dtype == np.float64 and value.ndim > 0
                  and state._array_shape == value.shape):
                symbols, tracer = [], np.empty(value.shape, dtype=object)
                for index in np.ndindex(value.shape):
                    symbol = _ca.SX.sym(f"x{len(leaf_entries)}_{len(symbols)}")
                    symbols.append(symbol)
                    tracer[index] = Tracer(value[index], symbol)
                entry = (state, symbols, True)
            else:
                raise GraphBreak("leaf State is not a float or float array")
            leaf_index[key] = (len(leaf_entries), tracer)
            leaf_entries.append(entry)
            return tracer

        references = [root.value for root in roots]
        traced_roots = []
        with tracing(leaf_for, members):
            for root in roots:
                Tracer.guards = []
                Tracer.budget[0] = _TRACE_BUDGET
                try:
                    traced = root.value
                    traced_roots.append((root, _flatten(traced), list(Tracer.guards)))
                except GraphBreak as error:
                    self._break(str(error))
                    root._native = UNTRACEABLE
                except Exception as error:
                    self._break(f"{type(error).__name__} while tracing")
                    root._native = UNTRACEABLE
        reference_of = {id(root): value for root, value in zip(roots, references)}
        served = []
        for root, (sx, concrete, shape), root_guards in traced_roots:
            reference = reference_of[id(root)]
            reference_flat = np.ravel(np.asarray(reference, dtype=float))
            if reference_flat.shape != (len(sx),) or not np.allclose(
                    concrete, reference_flat, rtol=_ROUNDING, atol=_ROUNDING):
                self._break("traced value differs from the Python path")
                continue
            present = {symbol.element_hash() for symbol in _ca.symvar(
                _ca.vertcat(*sx, *(expr for _, expr, _ in root_guards), _ca.SX(0.0)))}
            used = [k for k, (_, symbols, _) in enumerate(leaf_entries)
                    if any(symbol.element_hash() in present for symbol in symbols)]
            if not used:
                self._break("result does not depend on any State")
                continue
            kind = type(reference) if shape is None else None
            served.append((root, sx, root_guards, tuple(used), shape, kind, reference_flat))

        self.leaf_states = tuple(entry[0] for entry in leaf_entries)
        self.roots = tuple(entry[0] for entry in served)
        if not served:
            return
        by_leaves = {}
        for entry in served:
            by_leaves.setdefault(entry[3], []).append(entry)
        groups = []
        for used, entries in by_leaves.items():
            outputs, conditions, layout = [], [], []
            for root, sx, root_guards, _, shape, kind, _ in entries:
                layout.append((root, len(outputs), len(sx), shape, kind))
                outputs.extend(sx)
                conditions.extend(_guard_condition(op, expr, result) for op, expr, result in root_guards)
            guard = _ca.SX(1.0)
            for condition in conditions:
                guard = _ca.logic_and(guard, condition)
            group = _Group([leaf_entries[k] for k in used], outputs, guard)
            for root, offset, size, shape, kind in layout:
                self.slots[id(root)] = (group, offset, size, shape, kind)
            groups.append(group)
        self.groups = tuple(groups)
        for root in self.roots:
            root._native = self
        # The values at the build point must agree with the Python path.
        self.begin()
        try:
            for root, _, _, _, _, _, reference_flat in served:
                value = self.read(root)
                if value is NATIVE_MISS or not np.allclose(
                        np.ravel(np.asarray(value, dtype=float)), reference_flat,
                        rtol=_ROUNDING, atol=_ROUNDING):
                    self.disable("native value differs from the Python path at build")
                    break
        finally:
            self.end()

    def _break(self, reason):
        self.breaks[reason] = self.breaks.get(reason, 0) + 1

    def __deepcopy__(self, memo):
        return None

    def __reduce__(self):
        return (_none, ())

    @property
    def evaluations(self) -> int:
        return sum(group.evaluations for group in self.groups)

    def begin(self):
        if self.groups and self.disabled is None:
            self.active = True
            for group in self.groups:
                group.dirty = True

    def end(self):
        self.active = False

    def disable(self, reason):
        self.disabled = reason
        self.active = False
        for root in self.roots:
            if root._native is self:
                root._native = None

    def read(self, state):
        if not self.active or _suspended[0]:
            return NATIVE_MISS
        slot = self.slots.get(id(state))
        if slot is None:
            return NATIVE_MISS
        group, offset, size, shape, kind = slot
        if group.dirty:
            status = group.refresh()
            if status != 1:
                if status == 0:
                    self.disable(f"a guard of {state._diagnostic_name()} changed")
                return NATIVE_MISS
        if shape is None:
            value = group.output[offset]
            return float(value) if kind is _real_float else kind(value) if kind is not None else value
        return group.output[offset:offset + size].reshape(shape).copy()

    def verify(self) -> None:
        """Compare native values with the Python path at the current point."""
        if not self.groups or self.disabled is not None:
            return
        native = {}
        self.begin()
        try:
            for root in self.roots:
                value = self.read(root)
                if value is NATIVE_MISS:
                    return
                native[id(root)] = np.ravel(np.asarray(value, dtype=float))
        finally:
            self.end()
        for root in self.roots:
            try:
                python = np.ravel(np.asarray(root.value, dtype=float))
            except Exception:
                self.disable("Python path raised at an accepted point")
                raise NativeMismatch(root._diagnostic_name())
            mine = native[id(root)]
            if not np.all(np.abs(mine - python) <= 1e-10 * np.maximum(np.abs(python), 1.0)):
                self.disable("native value differs from the Python path")
                raise NativeMismatch(root._diagnostic_name())

    @property
    def statistics(self) -> dict:
        return {
            "native_roots": len(self.roots),
            "native_groups": len(self.groups),
            "native_leaves": len(self.leaf_states),
            "native_instructions": sum(int(g.function.n_instructions()) for g in self.groups),
            "native_evaluations": self.evaluations,
            "native_disabled": self.disabled,
            "graph_breaks": dict(self.breaks),
        }


# Minimum Python-path work of a served read, and of all served reads in one pass, below
# which a kernel does not pay for itself, counted in State reads made while computing it
# (a native read costs about as much as two Python State reads).
_ROOT_MIN_READS = 4
_PASS_MIN_READS = 40


def discover_roots(program, xs) -> list:
    """Derived States read at top level by components during one pass at ``xs``,
    restricted to those whose Python evaluation is worth replacing."""
    getter = State.value.fget
    work = {}
    depth = [0]
    reads = [0]

    def value(self):
        if depth[0]:
            reads[0] += 1
            return getter(self)
        if self._expr is None:
            return getter(self)
        depth[0] += 1
        start = reads[0]
        try:
            return getter(self)
        finally:
            depth[0] -= 1
            entry = work.get(id(self))
            if entry is None:
                work[id(self)] = [self, reads[0] - start, 1]
            else:
                entry[1] += reads[0] - start
                entry[2] += 1

    with _lock:
        State.value = property(value, State.value.fset)
        try:
            program.evaluate(xs)
        finally:
            State.value = property(getter, State.value.fset)
    roots = [(state, total) for state, total, count in work.values()
             if not getattr(state._expr, "_fullflow_derivative", False)
             and state._native is not UNTRACEABLE
             and total >= _ROOT_MIN_READS * count]
    if sum(total for _, total in roots) < _PASS_MIN_READS:
        return []
    program._native_root_reads = {id(state): total for state, total in roots}
    return [state for state, _ in roots]
