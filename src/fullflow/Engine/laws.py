"""What the law of a sampled controller can change besides the number it gives.

A law is a function of the model's own, called in Python at each sample. It
may do more than work out a command: a valve that fails, or a gain that is
scheduled, is a law that gives an attribute of a component another value. Code
takes the steps on numbers of its own and takes much of the model as fixed, so
it would go on with what was there before.

The law is therefore read here, once, from its text. Where all it does is work
with numbers, keep numbers on an object that the code does not read, and call
functions that are known to change nothing, its samples are taken where the
steps are. Where it gives a value to something that the code reads, or does
what cannot be seen through, Python takes the step of each of its samples, as
it takes every step without code, and the code is asked afterwards whether it
still fits.

Two things are taken for granted. An operator, the reading of an attribute or
an item, going through something, and making a number or a text of something
change nothing. And what a law is handed with each call, the time, what it
measures and its ``memory``, is its own.
"""

from __future__ import annotations

import ast
import builtins
import collections
import math
import opcode
import random
import types

import numpy as np

from . import sources

# Functions that give a result and change nothing they are given.
_QUIET = {abs, all, any, bool, dict, divmod, enumerate, float, frozenset, int, isinstance, len, list, max, min,
          pow, print, range, repr, reversed, round, set, sorted, str, sum, tuple, type, zip}
_QUIET.update(value for value in vars(math).values() if isinstance(value, types.BuiltinFunctionType))
_QUIET.update(getattr(np, name) for name in (
    "amax", "amin", "arange", "argmax", "argmin", "array", "asarray", "atleast_1d", "clip", "concatenate", "cross",
    "cumsum", "diff", "dot", "eye", "full", "hstack", "inner", "interp", "linspace", "max", "mean", "min", "ones",
    "outer", "prod", "round", "stack", "sum", "vstack", "where", "zeros") if hasattr(np, name))
_QUIET.update((np.linalg.norm, np.linalg.solve, np.linalg.inv, np.linalg.det, np.float64, np.int64, np.bool_))
# Many functions of NumPy take an array to write their result into, also without its name: how many
# values each may be given before that one. A function that is not named here may be given two.
_GIVEN = {np.clip: 3, np.interp: 6, np.where: 3, np.arange: 3, np.linspace: 3, np.sum: 2, np.mean: 2,
          np.prod: 2, np.cumsum: 2, np.array: 2, np.asarray: 2, np.full: 2, np.eye: 3, np.zeros: 1, np.ones: 1,
          np.diff: 3, np.linalg.norm: 3}
# What these give is a new object each time, and not one that something else holds as well.
_NEW = {"abs", "bool", "dict", "divmod", "float", "int", "len", "list", "pow", "range", "round", "sorted", "str",
        "sum", "tuple"}
# These functions of NumPy make a new array of what they are given, where no name but ``dtype`` is given.
_MADE = ("arange", "array", "concatenate", "cross", "empty", "eye", "full", "full_like", "hstack", "identity",
         "linspace", "ones", "ones_like", "outer", "stack", "vstack", "zeros", "zeros_like")
_MAKERS = {getattr(np, name) for name in _MADE}
_QUIET.update(getattr(np, name) for name in ("empty", "full_like", "identity", "ones_like", "zeros_like"))
_GIVEN.update({np.empty: 1, np.full_like: 2, np.identity: 1, np.ones_like: 1, np.zeros_like: 1})
# How many values these may be given, where the name that they ask for is written out.
_ASKS = {hasattr: 2, getattr: 3}
# Methods of the values that Python and NumPy bring, which leave the value as it is: each with how many
# values it may be given. A method of an array takes an array to write into after them.
_METHODS = {
    np.ndarray: {"all": 1, "any": 1, "argmax": 1, "argmin": 1, "astype": 3, "clip": 2, "conj": 0, "copy": 1,
                 "cumsum": 1, "dot": 1, "flatten": 1, "item": 2, "max": 1, "mean": 1, "min": 1, "nonzero": 0,
                 "prod": 1, "ravel": 1, "reshape": 8, "round": 1, "squeeze": 1, "std": 1, "sum": 1, "tolist": 0,
                 "trace": 3, "transpose": 8, "var": 1},
    dict: dict.fromkeys(("copy", "get", "items", "keys", "values"), 8),
    list: dict.fromkeys(("copy", "count", "index"), 8),
}
# What a law may fill, empty or write into where the code does not hold it,
_FILLED = (list, dict, set, collections.deque, np.ndarray)
# and what changes only itself whatever is called of it.
_APART = (random.Random, np.random.Generator, np.random.RandomState)
_NUMBERS = (float, int, bool, np.floating, np.integer, np.bool_)
_FIXED = (float, int, bool, complex, str, bytes, tuple, frozenset, np.generic)
# How deep the functions that a law calls are read.
_DEEP = 8


class _Reading:
    """What reading one function left: why it cannot be seen through, or what it gives values to and calls."""

    __slots__ = ("why", "stores", "numbers", "calls", "methods", "items", "makers", "asks")

    def __init__(self):
        self.why = None
        self.stores = []        # (path, name): it gives the attribute ``name`` of what lies at ``path`` a value
        self.numbers = []       # (path, name) of those that it changes in place: they must hold numbers
        self.calls = []         # (path, how many values it is given, None where that is not known) of what it calls
        self.methods = []       # (path, name) of the methods it calls of what lies at ``path``
        self.items = []         # (path, whether in place) of what it gives an item of a value
        self.makers = []        # the paths of what must be functions that make an array: see ``_MAKERS``
        self.asks = []          # (path, how many values it is given) of what must be one of ``_ASKS``


class _Unseen(Exception):
    """The function does something that is not seen through; the message says what."""


class _Reader:
    """Reads the syntax tree of one function. ``own`` says that its first argument is the object it belongs to."""

    def __init__(self, tree, own, handed):
        self.found = _Reading()
        arguments = tree.args
        names = [argument.arg for argument in arguments.posonlyargs + arguments.args + arguments.kwonlyargs]
        names += [argument.arg for argument in (arguments.vararg, arguments.kwarg) if argument is not None]
        self.own = names[0] if own and names else None
        # What the law itself is handed is its own. What a function that it calls is handed may be anything,
        # and so is what an argument holds when it is left out: the solver hands a law none of those.
        plain = arguments.posonlyargs + arguments.args
        kept = {argument.arg for argument in plain[len(plain) - len(arguments.defaults):]}
        kept.update(argument.arg for argument, value in zip(arguments.kwonlyargs, arguments.kw_defaults)
                    if value is not None)
        self.handed = {name for name in names if name != self.own and name not in kept} if handed else set()
        self.unknown = set(names) - self.handed
        self.given = {}         # local name -> the expressions it is given, None for one that is not known
        self.outside = set()
        self.in_place = set()
        body = tree.body if isinstance(tree.body, list) else [ast.Return(tree.body)]
        for node in ast.walk(tree):
            if type(node) is ast.Global:
                self.outside.update(node.names)
            elif type(node) is ast.Nonlocal:
                raise _Unseen("it gives a name of the function around it another value")
        self.locals = {node.id for node in ast.walk(tree) if type(node) is ast.Name
                       and type(node.ctx) is not ast.Load} - self.outside
        if self.own in self.locals:
            raise _Unseen(f"it gives {self.own}, the object it belongs to, another value")
        self.locals.update(name for name in names if name != self.own)
        self.plain = {}         # (path, name) -> whether every value it is given outright is a new one
        # Twice: what a loop gives a name at its end is what its next pass finds there.
        for statement in body * 2:
            self.statement(statement)
        for name in self.in_place:
            if not self.new(ast.Name(name, ast.Load())):
                raise _Unseen(f"it changes {name} in place, which may be something that the model holds")
        for key in self.found.numbers:
            if not self.plain.get(key, True):
                raise _Unseen(f"it changes {key[1]} in place, which may be something that the model holds")

    # ---- Statements --------------------------------------------------------------------------------
    def statement(self, node):
        kind = type(node)
        if kind in (ast.Return, ast.Expr):
            if node.value is not None:
                self.expression(node.value)
        elif kind is ast.Assign:
            self.expression(node.value)
            for target in node.targets:
                self.store(target, node.value)
        elif kind is ast.AugAssign:
            self.expression(node.value)
            self.store(node.target, node.value, True)
        elif kind is ast.AnnAssign:
            if node.value is not None:
                self.expression(node.value)
                self.store(node.target, node.value)
        elif kind in (ast.If, ast.While):
            self.expression(node.test)
            self.block(node.body + node.orelse)
        elif kind is ast.For:
            self.expression(node.iter)
            self.store(node.target, node.iter, False, True)
            self.block(node.body + node.orelse)
        elif kind is ast.Try:
            self.block(node.body + node.orelse + node.finalbody)
            for handler in node.handlers:
                if handler.type is not None:
                    self.expression(handler.type)
                self.block(handler.body)
        elif kind is ast.Assert:
            self.expression(node.test)
        elif kind is ast.Raise:
            for part in (node.exc, node.cause):
                if part is not None:
                    self.expression(part)
        elif kind not in (ast.Pass, ast.Break, ast.Continue, ast.Global):
            raise _Unseen(f"it has a statement that is not read ({kind.__name__.lower()})")

    def block(self, statements):
        for statement in statements:
            self.statement(statement)

    # ---- What is given a value -----------------------------------------------------------------------
    def store(self, target, value, in_place=False, part=False):
        """``target`` is given ``value``, or with ``part`` an item of it; None is a value that is not known."""
        kind = type(target)
        if kind is ast.Name:
            if target.id in self.outside:
                raise _Unseen(f"it gives {target.id}, a name of its module, a value")
            if in_place:
                self.in_place.add(target.id)
            else:
                self.given.setdefault(target.id, []).append((value, part))
        elif kind in (ast.Tuple, ast.List):
            # ``a, b = x, y`` gives each name a value of its own.
            pairs = (not part and type(value) in (ast.Tuple, ast.List) and len(value.elts) == len(target.elts)
                     and not any(type(item) is ast.Starred for item in target.elts + value.elts))
            for i, item in enumerate(target.elts):
                self.store(item, value.elts[i] if pairs else value, False, not pairs)
        elif kind is ast.Starred:
            self.store(target.value, value, False, True)
        elif kind is ast.Attribute:
            if self.mine(target.value):
                return
            path = self.path(target.value)
            if path is None:
                raise _Unseen(f"it gives {target.attr} of {self.told(target.value)} a value")
            key = (path, target.attr)
            if key not in self.found.stores:
                self.found.stores.append(key)
            if in_place:
                if key not in self.found.numbers:
                    self.found.numbers.append(key)
            else:
                self.plain[key] = self.plain.get(key, True) and value is not None and self.new(value)
        elif kind is ast.Subscript:
            self.expression(target.slice)
            if not self.mine(target.value):
                path = self.path(target.value)
                if path is None:
                    raise _Unseen(f"it gives an item of {self.told(target.value)} a value")
                if (path, in_place) not in self.found.items:
                    self.found.items.append((path, in_place))
        else:
            raise _Unseen("it gives a value in a way that is not read")

    def path(self, node):
        """The names that lead to ``node`` from a name around the function, or None for anything else."""
        names = []
        while type(node) is ast.Attribute:
            if node.attr[:2] == "__":
                # As ``__dict__``, through which an attribute is given a value as an item is.
                raise _Unseen(f"it reaches {node.attr} of something")
            names.append(node.attr)
            node = node.value
        if type(node) is not ast.Name or (node.id in self.locals and node.id != self.own):
            return None
        return (node.id,) + tuple(reversed(names))

    @staticmethod
    def told(node):
        """How a message names what ``node`` gives, which is found only while the law runs."""
        while type(node) is ast.Attribute:
            node = node.value
        if type(node) is ast.Name:
            return f"{node.id}, which is known only as the law runs,"
        return "something that is known only as the law runs"

    def mine(self, node):
        """Whether ``node`` is, or is part of, what only this call of the law holds."""
        part = False
        while type(node) in (ast.Attribute, ast.Subscript):
            node, part = node.value, True
        return self.whole(node) if part else self.new(node)

    def new(self, node, seen=()):
        """Whether ``node`` gives an object that nothing but this call of the law holds.

        What it holds in turn may be the model's: see ``whole``.
        """
        kind = type(node)
        if kind in (ast.Constant, ast.BinOp, ast.UnaryOp, ast.Compare, ast.JoinedStr, ast.Tuple, ast.List,
                    ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp):
            return True
        if kind is ast.Call:
            called = node.func
            if type(called) is ast.Name and called.id in _NEW and called.id not in self.locals \
                    and called.id != self.own:
                return True
            if type(called) is ast.Attribute and called.attr in _MADE \
                    and all(keyword.arg == "dtype" for keyword in node.keywords):
                path = self.path(called)
                if path is not None:
                    if path not in self.found.makers:
                        self.found.makers.append(path)
                    return True
        if kind is ast.Name and node.id in self.locals and node.id not in self.unknown:
            if node.id in seen:
                # Given what it held before: the other values that it is given say what it is.
                return True
            values = self.given.get(node.id)
            if values is None:
                return node.id in self.handed
            return all(value is not None and (self.whole if part else self.new)(value, seen + (node.id,))
                       for value, part in values)
        return self.whole(node, seen)

    def whole(self, node, seen=()):
        """Whether ``node`` gives an object that, with all it holds, nothing but this call of the law holds."""
        kind = type(node)
        if kind in (ast.Constant, ast.Compare, ast.JoinedStr):
            return True
        if kind is ast.BinOp:
            return self.whole(node.left, seen) and self.whole(node.right, seen)
        if kind is ast.UnaryOp:
            return self.whole(node.operand, seen)
        if kind in (ast.Tuple, ast.List, ast.Set):
            return all(self.whole(item, seen) for item in node.elts)
        if kind is ast.Dict:
            return all(item is not None and self.whole(item, seen) for item in node.keys + node.values)
        if kind is ast.IfExp:
            return self.whole(node.body, seen) and self.whole(node.orelse, seen)
        if kind is ast.BoolOp:
            return all(self.whole(value, seen) for value in node.values)
        if kind is ast.NamedExpr:
            return self.whole(node.value, seen)
        if kind in (ast.Subscript, ast.Attribute, ast.Starred):
            return self.whole(node.value, seen)
        if kind is ast.Call:
            called = node.func
            if type(called) is not ast.Name or called.id in self.locals or called.id == self.own \
                    or node.keywords:
                return False
            if called.id in ("abs", "bool", "divmod", "float", "int", "len", "pow", "round", "str", "sum"):
                return True
            return called.id in ("dict", "list", "max", "min", "sorted", "tuple") and all(
                self.whole(argument, seen) for argument in node.args)
        if kind is ast.Name:
            name = node.id
            if name not in self.locals or name in self.unknown:
                return False
            if name in seen:
                return True
            values = self.given.get(name)
            if values is None:
                return name in self.handed
            return all(value is not None and self.whole(value, seen + (name,)) for value, _ in values)
        return False

    # ---- Expressions ---------------------------------------------------------------------------------
    def expression(self, node):
        for part in ast.walk(node):
            kind = type(part)
            if kind is ast.Call:
                self.call(part)
            elif kind is ast.NamedExpr:
                self.given.setdefault(part.target.id, []).append((part.value, False))
            elif kind is ast.comprehension:
                self.store(part.target, part.iter, False, True)
            elif kind in (ast.Lambda, ast.Yield, ast.YieldFrom, ast.Await):
                raise _Unseen("it makes a function of its own")

    def call(self, node):
        for keyword in node.keywords:
            if keyword.arg in ("out", "where"):
                raise _Unseen("it has a function write into an array that it is given")
            if keyword.arg in ("key", None):
                raise _Unseen("it hands a function something to call, or values that are known only as it runs")
        given = None if any(type(argument) is ast.Starred for argument in node.args) else len(node.args)
        called = node.func
        if type(called) is ast.Name:
            if called.id in self.locals and called.id != self.own:
                raise _Unseen(f"it calls {called.id}, which it holds only as it runs")
            if called.id in ("hasattr", "getattr") and given and given > 1 and type(node.args[1]) is ast.Constant \
                    and type(node.args[1].value) is str and node.args[1].value[:2] != "__":
                # No more than reading the attribute where it is written out.
                self.found.asks.append(((called.id,), given))
                return
            self.found.calls.append(((called.id,), given))
        elif type(called) is ast.Attribute:
            if called.attr[:2] == "__":
                raise _Unseen(f"it calls {called.attr} of something")
            if self.mine(called.value):
                return
            path = self.path(called.value)
            if path is None:
                raise _Unseen(f"it calls {called.attr} of {self.told(called.value)}")
            self.found.methods.append((path, called.attr, given))
        else:
            raise _Unseen("it calls something that it works out")


# The operations by which code gives a name of its module a value, or brings in another module.
_OUTSIDE = frozenset(opcode.opmap[name] for name in ("STORE_GLOBAL", "DELETE_GLOBAL", "STORE_NAME", "DELETE_NAME",
                                                      "IMPORT_NAME") if name in opcode.opmap)
# code of a function -> the names it uses, where it can reach nothing but them and what it is handed
_reach = {}


def _only_handed(function):
    """Whether ``function`` can reach nothing but what it is handed, numbers of its module and quiet functions.

    Such a law, as ``lambda t, x: -0.01 * x`` or one that calls ``min`` and
    ``max``, changes nothing whatever it does, and its text need not be found.
    Its code names nothing else, keeps no name of a function around it, makes
    no function of its own and gives no name of its module a value.
    """
    code = function.__code__
    names = _reach.get(code)
    if names is None:
        if len(_reach) > 512:
            _reach.clear()
        plain = not code.co_freevars and not any(isinstance(constant, types.CodeType) for constant in code.co_consts) \
            and _OUTSIDE.isdisjoint(code.co_code[::2])
        names = _reach[code] = code.co_names if plain else False
    if names is False or function.__defaults__ or function.__kwdefaults__:
        return False
    held = function.__globals__
    for name in names:
        value = held[name] if name in held else getattr(builtins, name, _MISSING)
        if type(value) in (float, int, bool, str):
            continue
        try:
            if value not in _QUIET:
                return False
        except TypeError:
            return False
    return True


# code of a function -> {whether it is read as a method, whether as the law itself: what reading it left}
_readings = {}


def _reading(function, own, handed):
    code = function.__code__
    kept = _readings.setdefault(code, {})
    found = kept.get((own, handed))
    if found is None:
        if len(_readings) > 512:
            _readings.clear()
            kept = _readings.setdefault(code, {})
        try:
            found = _Reader(sources.function_tree(function), own, handed).found
        except sources.NoSource as reason:
            found = _Reading()
            found.why = f"its text is not at hand ({reason})"
        except _Unseen as reason:
            found = _Reading()
            found.why = str(reason)
        except RecursionError:
            found = _Reading()
            found.why = "it is too deep to read"
        kept[(own, handed)] = found
    return found


_MISSING = object()


def _at(function, own, path, first):
    """What lies at ``path``: from the object the function belongs to, a name around it, or a name of its module."""
    name = path[0]
    code = function.__code__
    if own is not _MISSING and name == first:
        held = own
    elif name in code.co_freevars:
        try:
            held = function.__closure__[code.co_freevars.index(name)].cell_contents
        except (ValueError, IndexError, TypeError):
            return _MISSING
    elif name in function.__globals__:
        held = function.__globals__[name]
    else:
        held = getattr(builtins, name, _MISSING)
    for name in path[1:]:
        if held is _MISSING:
            break
        try:
            held = getattr(held, name, _MISSING)
        except Exception:
            return _MISSING
    return held


def _defined(kind, name):
    for base in kind.__mro__:
        if name in base.__dict__:
            return base.__dict__[name]
    return _MISSING


def _unwrap(law):
    """(the function of Python behind ``law``, the object it belongs to or ``_MISSING``), or None."""
    if isinstance(law, types.FunctionType):
        return law, _MISSING
    if isinstance(law, types.MethodType) and isinstance(law.__func__, types.FunctionType):
        return law.__func__, law.__self__
    if not isinstance(law, (type, types.BuiltinFunctionType)):
        call = _defined(type(law), "__call__")
        if isinstance(call, types.FunctionType):
            return call, law
    return None


def changes(law, reads):
    """Why the samples of ``law`` need Python while code takes the steps, or None where they do not.

    ``reads(owner, name, law)`` says whether the code reads the attribute
    ``name`` of ``owner`` in any way, and with no name whether it holds
    ``owner``, a list or an array, for its items. ``law`` is true where
    ``owner`` is the law itself, an object that keeps numbers of its own.
    """
    found = _unwrap(law)
    if found is None:
        return _called(law, _MISSING, getattr(law, "__name__", "it"), 0, reads, ())
    try:
        if found[1] is _MISSING and _only_handed(found[0]):
            return None
        return _changes(found[0], found[1], reads, True, ())
    except Exception as error:      # noqa: BLE001 - an object of the model's own failed when it was asked
        return f"its law could not be read ({type(error).__name__})"


def _changes(function, own, reads, handed, seen):
    from fullflow.System.Component import Component
    from fullflow.System.State import is_state_like

    if function in seen or len(seen) >= _DEEP:
        return f"its law calls {function.__name__}, which calls itself or too many others"
    method = own is not _MISSING
    reading = _reading(function, method, handed)
    if reading.why is not None:
        return reading.why
    first = function.__code__.co_varnames[0] if method and function.__code__.co_argcount else None
    for path in reading.makers:
        if not any(_at(function, own, path, first) is maker for maker in _MAKERS):
            return f"it changes what {'.'.join(path)} gives, which may be something that the model holds"
    for path, given in reading.asks:
        if given > next((count for ask, count in _ASKS.items() if ask is _at(function, own, path, first)), 0):
            return f"it calls {path[-1]}, which is not known to leave the model alone"
    for path, name in reading.stores:
        owner = _at(function, own, path, first)
        if owner is _MISSING:
            return f"it gives {name} of {'.'.join(path)} a value, which is not found"
        if isinstance(owner, Component):
            return f"it gives {name} of the component {owner.name} a value"
        if is_state_like(owner) or getattr(type(owner), "_fullflow_state_array", False):
            return "it gives a State a value"
        if isinstance(owner, (type, types.ModuleType)):
            return f"it gives {name} of a class or a module a value"
        kind = type(owner)
        if not isinstance(_defined(kind, "__setattr__"), types.WrapperDescriptorType) \
                or hasattr(_defined(kind, name), "__set__"):
            return f"it gives {name} a value through code of the {kind.__name__}'s own"
        if reads(owner, name, owner is own):
            return f"it gives {name} of a {kind.__name__} a value, which the components read"
    for path, name in reading.numbers:
        held = getattr(_at(function, own, path, first), name, 0.0)
        if not isinstance(held, _NUMBERS):
            return f"it changes {name} in place, which holds no number"
    for path, in_place in reading.items:
        owner = _at(function, own, path, first)
        if not isinstance(owner, _FILLED) or reads(owner, None):
            return f"it gives an item of {'.'.join(path)} a value, which the components may read"
        if in_place and not _numbers(owner):
            return f"it changes an item of {'.'.join(path)} in place, which holds no number"
    for path, given in reading.calls:
        called = _at(function, own, path, first)
        why = _called(called, _MISSING, path[-1], given, reads, seen + (function,))
        if why is not None:
            return why
    for path, name, given in reading.methods:
        owner = _at(function, own, path, first)
        if owner is _MISSING:
            return f"it calls {name} of {'.'.join(path)}, which is not found"
        if isinstance(owner, types.ModuleType):
            why = _called(getattr(owner, name, _MISSING), _MISSING, name, given, reads, seen + (function,))
        elif method and path == (first,):
            why = _called(_defined(type(own), name), own, name, given, reads, seen + (function,))
        elif isinstance(owner, _FIXED + _APART) or (given is not None and given <= next(
                (names for kind, names in _METHODS.items() if isinstance(owner, kind)), {}).get(name, -1)):
            why = None
        elif isinstance(owner, _FILLED) and not reads(owner, None) and (
                not isinstance(owner, np.ndarray) or (given is not None and given <= (2 if name == "clip" else 1))):
            # Filled or emptied, it is still not what a component reads. A method of an array
            # may write into another array, which it is given after its other values.
            why = None
        else:
            why = f"it calls {name} of a {type(owner).__name__}"
        if why is not None:
            return why
    return None


def _numbers(held):
    """Whether everything that ``held`` holds is a number."""
    if isinstance(held, np.ndarray):
        return held.dtype.kind in "fiub"
    return all(isinstance(item, _NUMBERS) for item in (held.values() if isinstance(held, dict) else held))


def _called(called, own, name, given, reads, seen):
    """Why calling ``called`` with ``given`` values may change what the code reads, or None."""
    if isinstance(called, np.ufunc):
        # More values than it takes in are arrays for it to write into.
        return None if given is not None and given <= called.nin else \
            f"it may have {name} write into an array that it is given"
    try:
        quiet = called in _QUIET
    except TypeError:
        quiet = False
    if quiet:
        if getattr(called, "__module__", None) in (None, "builtins", "math") or (
                given is not None and given <= _GIVEN.get(called, 2)):
            return None
        return f"it may have {name} write into an array that it is given"
    if isinstance(called, types.FunctionType):
        return _changes(called, own, reads, False, seen)
    return f"it calls {name}, which is not known to leave the model alone"
