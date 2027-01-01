"""Methods of components that the evaluator cannot read: what each reads and gives, from its source.

Such a method runs in Python by itself, called from the operations where its
inputs are new, while the rest of the model stays on the evaluator. That needs
every State it can read or give to be known before it runs, whatever way its
code takes: they are found in its text and in that of the component's own
methods it calls. One that reaches anything else is left as it was.
"""

from __future__ import annotations

import ast
import builtins
import functools
import types

import numpy as np

from fullflow.Engine import sources
from fullflow.Engine.compiler.layout import RUNTIME_ATTRIBUTES
from fullflow.Engine.compiler.reach import _holds_network, reads_alone
from fullflow.System.State import State
from fullflow.System.StateArray import StateArray

# Plain attributes that a component may hold and read: they stay as they are while it runs.
_PLAIN = (int, float, bool, str, complex, type(None))
# Python's own functions through which code reaches what its text does not show.
_BLIND = ("globals", "locals", "vars", "exec", "eval", "setattr", "delattr", "__import__", "super")
# What a State gives without being changed, where an equation names the State itself.
_LIVE = ("sqrt", "exp", "log", "log10", "sin", "cos", "tan", "tanh", "clip", "dot", "cross", "norm", "sum", "mean", "T")
# What it was, or how fast it moves: the solver keeps both, and the State alone does not show them.
_PAST = ("derivative", "previous")
# Packages that hold no State of a model.
_KNOWN = ("math", "numpy", "scipy", "random")
_SHAPE = ("shape", "size", "ndim")
# How deep the component's own methods are followed.
_DEEP = 6


class Unfit(Exception):
    """The method reaches something that the evaluator cannot give it or take from it."""


class Parts:
    """What a method reads and gives."""

    def __init__(self):
        self.reads = {}         # id -> a State that holds a number or an array of its own
        self.formulas = {}      # id -> a State that follows a formula
        self.gives = {}         # id -> a State that it gives a value
        self.rates = {}         # id -> a State whose rate it reads
        self.attributes = set()     # the names of the plain values of its own that it reads
        self.arrays = set()     # those of the arrays of its own
        self.fixed = {}         # id -> a State that holds something other than a number, which it reads
        self.kept = []          # (owner, name, value) of what else decided this
        self.held = set()       # the names under which it holds the States that were looked at
        self.kept_on = {}       # id -> a State that it gives on some ways only


def _plain(value):
    if type(value) in _PLAIN:
        return True
    return type(value) is tuple and all(_plain(item) for item in value)


def _held(value):
    """Whether ``value`` holds a State or a component somewhere a function could reach it."""
    from fullflow.System.Component import Component
    from fullflow.System.Network import Network

    return isinstance(value, (State, StateArray, Component, Network)) or (
        type(value) in (list, tuple, dict, set) and any(_held(item) for item in (
            value.values() if type(value) is dict else value)))


def _table(value):
    """Whether ``value`` is an object of SciPy that looks numbers up and keeps nothing of a call."""
    return type(value).__module__.startswith("scipy.interpolate")


def _constant(node):
    """The number, or the row of them, that ``node`` writes out; None for any other."""
    try:
        found = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        return None
    if type(found) is int:
        return found
    return found if type(found) is tuple and found and all(type(item) is int for item in found) else None


class _Text:
    """The text of one method, and what it does with the component."""

    def __init__(self, component, function, found, equations, seen):
        self.component, self.function, self.found = component, function, found
        self.equations, self.seen = equations, seen
        self.called = {}        # id of a call of a method of its own -> the text of that method
        try:
            method = sources.function_tree(function)
        except sources.NoSource:
            raise Unfit("no source") from None
        if type(method) is not ast.FunctionDef:
            raise Unfit("a method that is not written as one")
        arguments = method.args
        if not arguments.args or arguments.posonlyargs or arguments.vararg or arguments.kwonlyargs or arguments.kwarg \
                or arguments.defaults or not seen and len(arguments.args) != 1:
            raise Unfit("a method that takes more than the component")
        for cell in function.__closure__ or ():
            try:
                held = cell.cell_contents
            except ValueError:
                raise Unfit("a name that holds nothing yet") from None
            if _held(held):
                raise Unfit("a closure that holds a State or a component")
        found.kept.append((function, "__code__", function.__code__))
        self.me = arguments.args[0].arg
        self.parents = {child: node for node in ast.walk(method) for child in ast.iter_child_nodes(node)}
        # Names that the method gives a value to itself; the others are of the module or are built in.
        self.local = {node.id for node in ast.walk(method)
                      if type(node) is ast.Name and type(node.ctx) is not ast.Load}
        self.local |= {node.arg for node in ast.walk(method) if type(node) is ast.arg}
        # Those that an ``except`` or a ``match`` gives one to.
        self.local |= {name for node in ast.walk(method) for name in (getattr(node, "name", None), getattr(node, "rest", None))
                       if type(node) in (ast.ExceptHandler, ast.MatchAs, ast.MatchStar, ast.MatchMapping) and name}
        # What a statement of the method itself gave before any other could read it.
        self.given = set()
        # Names that may stand for an array of the component's own.
        self.others = set()
        for statement in method.body:
            for node in ast.walk(statement):
                self.node(method, node)
            if type(statement) is ast.Assign and len(statement.targets) == 1:
                state = self.named(statement.targets[0])
                if state is not None:
                    self.given.add(id(state))
        if self.others:
            self.unchanged(method)
        # The States that it gives a value on every way to its end, and at each ``return``.
        self.ends = []
        last = self.always(method.body, frozenset())
        if last is not None:
            self.ends.append(last)
        self.sure = frozenset.intersection(*self.ends) if self.ends else frozenset()

    def always(self, statements, given):
        """The States that are given a value on every way through ``statements``, after those of ``given``.

        None where no way leads past them. What a loop, a ``with`` or a ``try`` gives is given on
        some ways only: each can be left before its end.
        """
        for statement in statements:
            kind = type(statement)
            if kind is ast.Return:
                self.ends.append(given)
                return None
            if kind is ast.Raise:
                return None
            if kind is ast.If:
                ways = [self.always(statement.body, given), self.always(statement.orelse, given)]
                ways = [way for way in ways if way is not None]
                if not ways:
                    return None
                given = ways[0] & ways[-1]
            elif kind in (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr) and statement.value is not None:
                called = self.called.get(id(statement.value))
                if called is not None:
                    # A method of its own, called for what it does.
                    given = given | called.sure
                for target in statement.targets if kind is ast.Assign else [getattr(statement, "target", None)]:
                    given = given | self.set_by(target)
            else:
                # Left before its end, it gives nothing more; a ``return`` in it is an end as any other.
                parts = [getattr(statement, name, None) for name in ("body", "orelse", "finalbody")]
                parts += [part.body for name in ("handlers", "cases") for part in getattr(statement, name, ())]
                for part in parts:
                    self.always(part or [], given)
        return given

    def set_by(self, target):
        """The States that an assignment to ``target`` gives a value: those of ``me.name.value``."""
        if type(target) in (ast.Tuple, ast.List):
            return frozenset().union(*(self.set_by(item) for item in target.elts))
        if type(target) is not ast.Attribute or target.attr != "value":
            return frozenset()
        chosen = None
        if type(target.value) is ast.Subscript:
            chosen, target = _constant(target.value.slice), target.value
            if chosen is None:
                return frozenset()
        owner = target.value
        if type(owner) is not ast.Attribute or type(owner.value) is not ast.Name or owner.value.id != self.me:
            return frozenset()
        held = self.component.__dict__.get(owner.attr, getattr(type(self.component), owner.attr, None))
        if type(held) is State and chosen is None:
            return frozenset((id(held),))
        if type(held) is not StateArray:
            return frozenset()
        if chosen is None:
            return frozenset(map(id, held._flat_members))
        try:
            found = held._members[chosen]
        except IndexError:
            return frozenset()
        return frozenset(map(id, found.flat)) if isinstance(found, np.ndarray) else frozenset((id(found),))

    def unchanged(self, method):
        """Refuse a method that changes an array of its own under another name: it could not be written into."""
        for node in ast.walk(method):
            kind = type(node)
            if kind is ast.Try:
                raise Unfit("it goes on after an error, with an array of its own")
            target = node.target if kind is ast.AugAssign else \
                node if kind is ast.Subscript and type(node.ctx) is ast.Store else None
            while type(target) is ast.Subscript:
                target = target.value
            if type(target) is ast.Name and target.id in self.others:
                raise Unfit(f"it changes {target.id}, which is an array of its own")

    def named(self, target):
        """The State that ``target`` is the value of, where it is ``me.name.value``."""
        if type(target) is ast.Attribute and target.attr == "value" and type(target.value) is ast.Attribute \
                and type(target.value.value) is ast.Name and target.value.value.id == self.me:
            held = self.component.__dict__.get(target.value.attr)
            return held if type(held) is State else None
        return None

    def node(self, method, node):
        kind = type(node)
        if kind in (ast.Global, ast.Nonlocal, ast.Yield, ast.YieldFrom, ast.Await, ast.Lambda, ast.FunctionDef,
                    ast.AsyncFunctionDef, ast.ClassDef, ast.Delete, ast.Import, ast.ImportFrom):
            raise Unfit(f"a {kind.__name__} in it")
        if kind in (ast.Attribute, ast.Subscript) and type(node.ctx) is not ast.Load:
            # Only what is its own: a name of the method's, or the value of one of its States.
            root = node.value
            while type(root) in (ast.Attribute, ast.Subscript):
                root = root.value
            if type(root) is not ast.Name or (root.id != self.me and root.id not in self.local) \
                    or root.id == self.me and kind is ast.Subscript or self.equations and kind is ast.Attribute:
                raise Unfit("it changes something that is not its own")
        if self.equations and kind is ast.Attribute and node.attr in _PAST and not self.mine(node):
            raise Unfit(f"the {node.attr} of something that only the run tells")
        if kind is ast.Attribute and type(node.value) is ast.Name and node.value.id not in self.local:
            module = self.function.__globals__.get(node.value.id)
            if isinstance(module, types.ModuleType) and module.__name__.partition(".")[0] not in _KNOWN:
                self.member(module, node)
        if kind is ast.Name:
            if node.id == self.me:
                self.own(node)
            elif node.id not in self.local:
                self.outside(node.id)

    def mine(self, node):
        """Whether ``node`` is reached from the component by names alone: ``own`` looks at it then."""
        while type(node) is ast.Attribute:
            node = node.value
        return type(node) is ast.Name and node.id == self.me

    def member(self, module, node):
        """``module.name``: a function, a class or a plain value, which then must stay as it is."""
        name, held = f"{node.value.id}.{node.attr}", vars(module).get(node.attr)
        above = self.parents.get(node)
        while isinstance(held, types.ModuleType) and type(above) is ast.Attribute and above.value is node:
            # A module of the module: what is taken from that.
            if held.__name__.partition(".")[0] in _KNOWN:
                return
            module, node, above = held, above, self.parents.get(above)
            name, held = f"{name}.{node.attr}", vars(module).get(node.attr)
        if _holds_network(held) or isinstance(held, (types.FunctionType, types.MethodType, functools.partial)) \
                and reads_alone(held):
            raise Unfit(f"{name}, which reads the network on its own")
        if node.attr in vars(module) and _plain(held):
            self.found.kept.append((vars(module), node.attr, held))
        elif not isinstance(held, (types.FunctionType, types.BuiltinFunctionType, types.ModuleType, type, np.ufunc)):
            raise Unfit(f"{name}, which can change while it runs")

    def outside(self, name):
        """A name of the module or of a function around this one, or one that is built in."""
        names, free = self.function.__globals__, self.function.__code__.co_freevars
        if name in free:
            # What the function around this one holds under the name: looked at as a name of the module is.
            names, name = self.function.__closure__[free.index(name)], None
            try:
                found = names.cell_contents
            except ValueError:
                raise Unfit("a name that holds nothing yet") from None
        elif name in names:
            found = names[name]
        elif name in _BLIND:
            raise Unfit(f"{name}, which reaches what its text does not show")
        elif hasattr(builtins, name):
            return
        else:
            raise Unfit(f"{name}, which its text does not show")
        if isinstance(found, (types.FunctionType, types.MethodType, functools.partial)) and reads_alone(found):
            raise Unfit(f"{name or 'a function around it'}, which reads the network on its own")
        if _table(found):
            self.found.kept.append((names, name, found))
        elif not (isinstance(found, types.ModuleType) or _plain(found)
                  or type(found) in (types.FunctionType, types.BuiltinFunctionType, np.ufunc)
                  or callable(found) and name is not None and getattr(np, name, None) is found
                  or isinstance(found, type) and found.__module__ == "builtins"):
            raise Unfit(f"{name or 'a name of a function around it'}, which can change while it runs")

    def own(self, node):
        """A use of the component itself: ``me.name``, and what follows it."""
        parent = self.parents.get(node)
        if type(parent) is not ast.Attribute:
            raise Unfit("the component is handed on")
        name, above, component = parent.attr, self.parents.get(parent), self.component
        if name == "network":
            # ``me.network.time.value``, read
            top = self.parents.get(above)
            if type(above) is not ast.Attribute or above.attr != "time" or type(top) is not ast.Attribute \
                    or top.attr != "value" or type(top.ctx) is not ast.Load:
                raise Unfit("the network, other than its time")
            self.found.reads[id(component.network.time)] = component.network.time
            return
        if name in RUNTIME_ATTRIBUTES:
            raise Unfit("the size of the step, which is no State")
        inside = name in component.__dict__
        value = component.__dict__[name] if inside else getattr(type(component), name, Unfit)
        if type(value) in (State, StateArray):
            if name not in self.found.held:
                # Given another one in its place, it is another method that was looked at.
                self.found.held.add(name)
                self.found.kept.append((component, name, value))
            return self.state(name, value, parent, above) if type(value) is State else \
                self.states(name, value, parent, above)
        if type(parent.ctx) is not ast.Load:
            if name == "warning":
                return
            # What it would keep from one evaluation to the next.
            raise Unfit(f"it keeps {name} from one evaluation to the next")
        if not inside and type(value) in (types.FunctionType, property):
            return self.method(name, value, above, parent)
        if _plain(value):
            self.found.attributes.add(name)
        elif inside and type(value) is np.ndarray and value.dtype.kind in "fiub":
            self.array(name, parent)
        elif inside and _table(value) and type(above) is ast.Call and above.func is parent:
            self.found.attributes.add(name)
        else:
            raise Unfit(f"{name}, which is no State and no plain number of its own")

    def array(self, name, node):
        """An array of its own, which it reads: it cannot be written into while the method runs."""
        above = self.parents.get(node)
        while type(above) in (ast.Attribute, ast.Subscript) and above.value is node:
            if type(above.ctx) is not ast.Load:
                raise Unfit(f"it changes {name}")
            node, above = above, self.parents.get(above)
        self.found.arrays.add(name)
        # Whatever a statement that names it leaves may be the array itself.
        while above is not None and not isinstance(above, ast.stmt):
            above = self.parents.get(above)
        for target in getattr(above, "targets", None) or [getattr(above, "target", None)]:
            if type(target) is not type(None):
                self.others |= {part.id for part in ast.walk(target) if type(part) is ast.Name and part.id != self.me}

    def method(self, name, value, above, node):
        """Another method of the component, or a property: what that reads is read here."""
        if type(value) is property:
            function = value.fget
        else:
            function = value
            if type(above) is not ast.Call or above.func is not node:
                raise Unfit(f"{name}, a method that is handed on")
            if isinstance(_defined(type(self.component), name), staticmethod):
                if reads_alone(value):
                    raise Unfit(f"{name}, which reads the network on its own")
                self.found.kept.append((type(self.component), name, value))
                return
        if type(function) is not types.FunctionType or len(self.seen) >= _DEEP or function in self.seen:
            raise Unfit(f"{name}, a method that is not followed")
        self.found.kept.append((type(self.component), name, value))
        # Called where the call stands, or the property where it is named.
        self.called[id(node if type(value) is property else above)] = _Text(
            self.component, function, self.found, self.equations, self.seen + (function,))

    def live(self, node, above):
        """Whether an equation uses the State at ``node`` itself, in a way that leaves it as it is."""
        if not self.equations:
            return False
        if type(above) in (ast.Tuple, ast.List, ast.BinOp, ast.UnaryOp, ast.Compare, ast.IfExp):
            return True
        if type(above) in (ast.For, ast.comprehension):
            return above.iter is node
        if type(above) is ast.Attribute and above.value is node:
            return type(above.ctx) is ast.Load and above.attr in _LIVE
        return type(above) is ast.Call and node in above.args and type(above.func) is ast.Name \
            and above.func.id in ("abs", "enumerate", "float", "len", "max", "min", "range", "zip") and above.func.id not in self.local

    def read(self, state):
        """A State whose value is read."""
        if state._expr is not None:
            self.found.formulas[id(state)] = state
            return
        kind = type(state._value)
        if kind in (float, bool) or state._array_shape and kind is np.ndarray and state._value.dtype == np.float64:
            if id(state) not in self.given or id(state) not in self.found.gives:
                self.found.reads[id(state)] = state
        elif _plain(state._value) and state._value is not None:
            self.found.fixed[id(state)] = state
        else:
            raise Unfit("a State that holds no number")

    def give(self, state, name):
        if state._expr is not None or type(state._value) not in (float, bool, type(None)) and not (
                state._array_shape and type(state._value) is np.ndarray and state._value.dtype == np.float64):
            raise Unfit(f"{name}, a State that holds no number of its own")
        self.found.gives[id(state)] = state

    def state(self, name, value, parent, above):
        """``me.name`` is a State: its value read or given, or its rate read."""
        if type(parent.ctx) is not ast.Load:
            raise Unfit(f"{name} given another State")
        if self.live(parent, above):
            return self.read(value)
        if type(above) is ast.Attribute and above.attr == "derivative" and type(above.ctx) is ast.Load:
            # ``me.name.derivative.value``, read
            top = self.parents.get(above)
            if self.equations or type(top) is not ast.Attribute or top.attr != "value" or type(top.ctx) is not ast.Load \
                    or value._expr is not None:
                raise Unfit(f"the rate of {name}, used other than by its value")
            self.found.rates[id(value)] = value
            return
        if type(above) is not ast.Attribute or above.attr != "value":
            raise Unfit(f"{name}, a State used other than by its value")
        self.valued(name, (value,), above)

    def states(self, name, value, parent, above):
        """``me.name`` is a ``StateArray``: all of its values, or one of its States by its place."""
        if type(parent.ctx) is not ast.Load:
            raise Unfit(f"{name} given another State")
        members = tuple(value._flat_members)
        if self.live(parent, above):
            for state in members:
                self.read(state)
            return
        if type(above) is ast.Attribute and above.attr in _SHAPE:
            return
        if type(above) is ast.Subscript and above.value is parent:
            index = _constant(above.slice)
            if index is not None:
                try:
                    chosen = value._members[index]
                except IndexError:
                    raise Unfit(f"an item that {name} does not have") from None
                members = tuple(chosen.flat) if isinstance(chosen, np.ndarray) else (chosen,)
            top = self.parents.get(above)
            if self.live(above, top):
                for state in members:
                    self.read(state)
                return
            if type(top) is not ast.Attribute or top.attr != "value" or index is None and type(top.ctx) is not ast.Load:
                raise Unfit(f"{name}, whose States are used other than by their values")
            return self.valued(name, members, top)
        if type(above) is not ast.Attribute or above.attr != "value":
            raise Unfit(f"{name}, whose States are used other than by their values")
        self.valued(name, members, above)

    def valued(self, name, states, node):
        """``node`` is the value of ``states``: read, or given in an assignment."""
        top = self.parents.get(node)
        if type(node.ctx) is ast.Load:
            for state in states:
                self.read(state)
        elif type(top) is ast.AugAssign:
            for state in states:
                self.read(state)
                self.give(state, name)
        elif type(top) in (ast.Assign, ast.AnnAssign) or (
                type(top) in (ast.Tuple, ast.List) and type(self.parents.get(top)) is ast.Assign):
            for state in states:
                self.give(state, name)
        else:
            raise Unfit(f"{name} given a value in a way that is not an assignment")


def _defined(kind, name):
    for base in kind.__mro__:
        if name in base.__dict__:
            return base.__dict__[name]
    return None


def parts(component, function, equations=False):
    """What ``function``, a method of ``component``, reads and gives: ``Parts``.

    ``equations`` for a ``dynamics`` or ``balances``, which gives no State a
    value and may name a State itself. Raises ``Unfit`` where it reaches more
    than the States and the plain values it holds as attributes, and the time.
    """
    found = Parts()
    text = _Text(component, function, found, equations, ())
    if equations and found.gives:
        raise Unfit("equations that give a State a value")
    if not equations and not found.gives:
        raise Unfit("an evaluation that gives nothing")
    # Given on some ways only, a State keeps on the others what the run holds for it: that is read too.
    found.kept_on = {key: state for key, state in found.gives.items() if key not in text.sure}
    if any(id(state) in found.fixed for state in found.gives.values()):
        raise Unfit("it gives a number to a State that holds none")
    return found
