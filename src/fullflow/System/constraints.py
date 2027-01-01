"""Constraints of a component: equations of position that FullFlow holds together with their rates.

A component gives ``constraints`` as ``[(unknown, g)]``, where ``g`` reads the
States that its own ``dynamics`` integrates and is zero when the constraint
holds. FullFlow then solves what a rigid rod is solved best with:

- the rate of ``g`` along the user's rates is held by ``unknown``,
- ``g`` itself is held by a correction ``c`` of its own, which moves each
  State ``s`` that ``g`` reads by ``c * dg/ds`` and stays near zero.

Both are divided by the length of the gradient of ``g``, so that a constraint
is held as a distance, whatever its scale: ``x**2 + y**2 - 1`` is solved as
``0.5 * (x**2 + y**2 - 1)`` is.

The changes of ``g`` with each State are taken by central differences. Where
``g`` reads those States as ``self.name.value``, both equations are written out
as plain code, which reads ``g`` again with the States as arguments: Python and
the evaluator then run the same code. Elsewhere ``evaluate_states`` is run again
at each changed value, in Python.
"""

from __future__ import annotations

import ast
import builtins
import copy
import math
import types

import numpy as np

from .State import State

# The central difference with the smallest error for a smooth constraint: about eps**(1/3).
_STEP = 6e-6


def _error(text):
    from fullflow.Exceptions import FullFlowConfigurationError

    return FullFlowConfigurationError(text)


_OWN = (" A property called constraints is FullFlow's: a list of (State, residual) pairs that hold the model on"
        " a surface. If this one is a property of your own, give it another name.")


def _entries(component, raw) -> list[tuple]:
    """The constraints as ``(unknown, residual)`` pairs, checked."""
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise _error(f"{component.name}: constraints must return a list or tuple, not {type(raw).__name__}.{_OWN}")
    for index, entry in enumerate(raw):
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise _error(f"{component.name}: constraints[{index}] must be (variable, residual).{_OWN}")
        variable = entry[0]
        if type(variable) is State:
            variable._let_go()
        if type(variable) is not State or variable.is_derived or variable._array_shape is not None:
            raise _error(f"{component.name}: constraints[{index}] variable must be an assignable scalar State.")
    return list(raw)


def _number(value) -> float:
    return float(value.value) if isinstance(value, State) else float(value)


def corrections(component, count: int) -> tuple:
    """The correction unknown of each constraint, made once for a component."""
    found = component.__dict__.get("_constraint_corrections")
    if found is None or len(found) != count:
        old = found or ()
        found = tuple(old[i] if i < len(old) else State(0.0) for i in range(count))
        component.__dict__["_constraint_corrections"] = found
    return found


def _state_of(entry):
    """The integrated scalar State of a dynamics entry, or None."""
    from fullflow.System.StateArray import StateArray

    if not isinstance(entry, tuple) or len(entry) not in (2, 3) or isinstance(entry[0], StateArray):
        return None
    state = entry[0] if len(entry) == 2 else entry[1]
    if type(state) is State and state._expr is None and state._array_shape is None:
        return state
    return None


def _integrated(entries) -> list:
    """The scalar States that the user's dynamics integrates, with their rates, in order."""
    found = {}
    for entry in entries:
        state = _state_of(entry)
        if state is not None:
            found[id(state)] = (state, entry[-1])
    return list(found.values())


class _Plain:
    """While held, the ``dynamics`` and ``balances`` of a component give what its class wrote.

    A subclass that returns ``super().dynamics`` then gets its parent's own
    equations, and the constraints are added once, at the outside.
    """

    def __init__(self, component):
        self.component = component

    def __enter__(self):
        inside = self.component.__dict__.get("_constraints_plain", 0)
        self.component.__dict__["_constraints_plain"] = inside + 1
        return inside

    def __exit__(self, *_):
        self.component.__dict__["_constraints_plain"] -= 1


def _evaluator(component):
    """``evaluate_states`` of the component when its class has one, else None."""
    from .Component import Component

    if getattr(type(component), "evaluate_states", None) is Component.evaluate_states:
        return None
    return component.evaluate_states


class _Moved:
    """Give a State another value for a while, with what the component computes from it."""

    def __init__(self, component, state):
        self.evaluate = _evaluator(component)
        self.state, self.held = state, state._value

    def to(self, value):
        self.state._value = value
        if self.evaluate is not None:
            self.evaluate()

    def back(self):
        self.state._value = self.held
        if self.evaluate is not None:
            self.evaluate()


def _residuals(component, getter) -> list[float]:
    return [_number(entry[1]) for entry in getter(component)]


def _changes(component, getter, states) -> tuple[list[float], list[list[float]]]:
    """Each residual, and its change with each State, by central differences."""
    values = [_number(g) for _, g in _entries(component, getter(component))]
    gradients = [[0.0] * len(states) for _ in values]
    for j, state in enumerate(states):
        moved = _Moved(component, state)
        x = float(moved.held)
        step = _STEP * max(1.0, abs(x))
        try:
            moved.to(x + step)
            ahead = _residuals(component, getter)
            moved.to(x - step)
            behind = _residuals(component, getter)
        finally:
            moved.back()
        for i in range(len(values)):
            gradients[i][j] = (ahead[i] - behind[i]) / (2.0 * step)
    return values, gradients


def _size(gradient) -> float:
    """The length of a gradient, so that a constraint is held as a distance whatever its scale."""
    size = math.sqrt(math.fsum(d * d for d in gradient))
    return size if size > 0.0 and math.isfinite(size) else 1.0


def constrained_dynamics(component, dynamics_getter, constraints_getter) -> list[tuple]:
    """The user's dynamics, with the correction of each constraint added to the States it reads."""
    entries = list(dynamics_getter(component) or [])
    count = len(_entries(component, constraints_getter(component)))
    if not count:
        return entries
    states = [state for state, _ in _integrated(entries)]
    _, gradients = _changes(component, constraints_getter, states)
    held = [c.value / _size(gradient) for c, gradient in zip(corrections(component, count), gradients)]
    shift = {}
    for j, state in enumerate(states):
        if any(gradients[i][j] != 0.0 for i in range(count)):
            shift[id(state)] = math.fsum(held[i] * gradients[i][j] for i in range(count))
    out = []
    for entry in entries:
        state = _state_of(entry)
        if state is not None and id(state) in shift:
            entry = entry[:-1] + (_number(entry[-1]) + shift[id(state)],)
        out.append(entry)
    return out


def constrained_balances(component, balances_getter, dynamics_getter, constraints_getter) -> list[tuple]:
    """The user's balances, then for each constraint: its rate, held by its unknown, and itself, held by its correction."""
    entries = list(balances_getter(component) or [])
    constraints = _entries(component, constraints_getter(component))
    if not constraints:
        return entries
    integrated = _integrated(list(dynamics_getter(component) or []))
    states = [state for state, _ in integrated]
    rates = [_number(rate) for _, rate in integrated]
    values, gradients = _changes(component, constraints_getter, states)
    own = corrections(component, len(constraints))
    for (unknown, _), value, gradient, correction in zip(constraints, values, gradients, own):
        size = _size(gradient)
        entries.append((unknown, math.fsum(d * r for d, r in zip(gradient, rates) if d != 0.0) / size))
        entries.append((correction, value / size))
    return entries


def install(cls) -> None:
    """Make the ``dynamics`` and ``balances`` of a class with ``constraints`` hold them."""
    constraints_getter = cls.constraints.fget
    plain_dynamics = getattr(cls.dynamics, "_plain", cls.dynamics)
    plain_balances = getattr(cls.balances, "_plain", cls.balances)
    dynamics_getter, balances_getter = plain_dynamics.fget, plain_balances.fget

    def held_dynamics(self):
        with _Plain(self) as inside:
            if inside:
                return dynamics_getter(self)
            way = _way(self, dynamics_getter, balances_getter, constraints_getter)
            if way is not None and way.dynamics is not None:
                return way.dynamics(self)
            return constrained_dynamics(self, dynamics_getter, constraints_getter)

    def held_balances(self):
        with _Plain(self) as inside:
            if inside:
                return balances_getter(self)
            way = _way(self, dynamics_getter, balances_getter, constraints_getter)
            if way is not None and way.dynamics is not None:
                return way.balances(self)
            return constrained_balances(self, balances_getter, dynamics_getter, constraints_getter)

    cls.dynamics = _Held(held_dynamics, plain_dynamics)
    cls.balances = _Held(held_balances, plain_balances)


class _Held(property):
    """A ``dynamics`` or ``balances`` that also holds the constraints of its class."""

    def __init__(self, getter, plain):
        super().__init__(getter, doc=plain.__doc__)
        self._plain = plain


def _label(owners, state, component) -> str:
    if state is getattr(component.__dict__.get("network"), "time", None):
        return "the time"
    for owner in owners:
        for key, value in owner.__dict__.items():
            if value is state:
                return key if owner is component else f"{owner.name}.{key}"
    return "an unknown of the model"


def _unknowns(owners):
    """Every scalar State that the dynamics and balances of the model integrate or solve for."""
    from fullflow.System.StateArray import StateArray

    found = {}
    for owner in owners:
        for kind in ("dynamics", "balances"):
            for entry in (getattr(owner, kind, ()) or ()):
                if not isinstance(entry, tuple) or not entry:
                    continue
                for item in entry[:2] if kind == "dynamics" and len(entry) == 3 else entry[:1]:
                    members = item._members.flat if isinstance(item, StateArray) else (item,)
                    for member in members:
                        if type(member) is State and member._expr is None and member._array_shape is None:
                            found[id(member)] = member
    return list(found.values())


def _moves(component, state, read) -> list[bool]:
    """Whether each value that ``read`` gives changes at all when ``state`` is moved a little either way."""
    moved = _Moved(component, state)
    x = moved.held
    if not isinstance(x, (int, float)) or isinstance(x, bool):
        return [False] * len(read())
    step = _STEP * max(1.0, abs(float(x)))
    try:
        base = read()
        moved.to(float(x) + step)
        ahead = read()
        moved.to(float(x) - step)
        behind = read()
    finally:
        moved.back()
    return [a != b or c != b for a, b, c in zip(ahead, base, behind)]


def _given_elsewhere(component, owners, constraints, states, unknowns, constraint_values) -> None:
    """Refuse a constraint that reads what another component gives and what changes during a solve.

    Such a value, as a pivot that a ``Sequence`` moves, changes the constraint
    with a rate that the constraint does not know, and it would be held wrongly.
    """
    from fullflow.Engine import trace
    from fullflow.Engine.program import trace_components

    from .Component import Component

    parts = [owner for owner in owners if isinstance(owner, Component)]
    if component not in parts:
        parts.append(component)
    found = trace_components(parts, passes=1)
    # What changes during a solve: the unknowns, the time, and what is worked out from them.
    varying = {id(state) for state in unknowns} | {id(state) for state in states}
    varying |= {id(state) for state in corrections(component, len(constraints))}
    varying |= {id(item) for item in found.writes.get(id(component), ())}
    left = [part for part in parts if part is not component]
    grown = True
    while grown:
        grown = False
        for part in left:
            writes = found.writes.get(id(part), ())
            if any(id(item) not in varying for item in writes) \
                    and any(id(item) in varying for item in found.reads.get(id(part), ())):
                varying |= {id(item) for item in writes}
                grown = True
    with trace.instrumented():
        reads = trace.read_set(constraint_values)
    reads = {id(item) for item in reads} | {id(item) for item in found.reads.get(id(component), ())}
    for part in left:
        for item in found.writes.get(id(part), ()):
            if id(item) not in varying or id(item) not in reads:
                continue
            held = item._value if isinstance(item, State) else None
            if isinstance(held, (int, float)) and not isinstance(held, bool):
                moved = _moves(component, item, constraint_values)
                if not any(moved):
                    continue
                index, what = moved.index(True), _label((component,), item, component)
                if what == "an unknown of the model":
                    what = f"a value that {part.name} gives"
            elif isinstance(item, State):
                # What it holds is no number to move a little, as the outputs of a Lookup: it is read.
                index, what = 0, f"a value that {part.name} gives"
            else:
                index, what = 0, f"{part.name}.{item.name}"
            raise _error(
                f"{component.name}: constraints[{index}] reads {what}, which {part.name} works out from "
                f"what changes during a solve. The constraint would be held without the rate of {what}, and so "
                "wrongly. A constraint may read only the States that the component integrates, and values "
                "that stay as they are during a solve: let the component integrate what moves.")


def check(component, owners=()) -> None:
    """Say which constraint cannot be held, before a solve begins.

    An unknown holds the rate of its constraint through the rates that it
    changes. One that changes no rate the constraint reads, nor the rates of
    those, has no effect on it. A constraint that reads the time, or what
    another part of the model solves for, would be held without the rate of
    that, and so is refused.
    """
    held = type(component).dynamics
    if not isinstance(held, _Held):
        return
    dynamics_getter = held._plain.fget
    constraints_getter = type(component).constraints.fget
    with _Plain(component):
        constraints = _entries(component, constraints_getter(component))
        if not constraints:
            return
        states = [state for state, _ in _integrated(list(dynamics_getter(component) or []))]

        def constraint_values():
            return _residuals(component, constraints_getter)

        def rates():
            return [_number(rate) for _, rate in _integrated(list(dynamics_getter(component) or []))]

        def constraint_rates():
            integrated = _integrated(list(dynamics_getter(component) or []))
            _, gradients = _changes(component, constraints_getter, [state for state, _ in integrated])
            return [math.fsum(d * _number(r) for d, (_, r) in zip(gradient, integrated)) for gradient in gradients]

        reads = [_moves(component, state, constraint_values) for state in states]
        for index, (unknown, _) in enumerate(constraints):
            if not any(row[index] for row in reads):
                raise _error(
                    f"{component.name}: constraints[{index}] does not change with any State that the dynamics "
                    f"integrates, so {_label(owners, unknown, component)} cannot hold it. A constraint is an "
                    "equation of the States that the component integrates, such as positions.")

        own = {id(state) for state in states} | {id(c) for c in corrections(component, len(constraints))}
        network = component.__dict__.get("network")
        others = [s for s in _unknowns(owners) if id(s) not in own]
        if isinstance(getattr(network, "time", None), State):
            others.append(network.time)
        for state in others:
            moved = _moves(component, state, constraint_values)
            if any(moved):
                index = moved.index(True)
                raise _error(
                    f"{component.name}: constraints[{index}] changes with {_label(owners, state, component)}, "
                    "which is not a State that the dynamics of the component integrates. A constraint may "
                    "read only those, and values that stay as they are during a solve.")

        _given_elsewhere(component, owners, constraints, states, others, constraint_values)

        # Which rates each unknown changes, and which States the rate of each constraint changes with.
        effects = [_moves(component, unknown, rates) for unknown, _ in constraints]
        direct = [_moves(component, unknown, constraint_rates) for unknown, _ in constraints]
        slopes = [_moves(component, state, constraint_rates) for state in states]
    for index, (unknown, _) in enumerate(constraints):
        def reaches(i, j):
            return direct[j][i] or any(effects[j][k] and slopes[k][i] for k in range(len(states)))

        if not any(reaches(index, j) for j in range(len(constraints))) \
                or not any(reaches(i, index) for i in range(len(constraints))):
            raise _error(
                f"{component.name}: {_label(owners, unknown, component)} has no effect on its constraint, "
                f"constraints[{index}]. It changes no rate that the constraint reads, nor the rates of those, "
                "so it cannot hold the constraint. Give it a place in the rates of what the constraint "
                "holds, as the pull of a rod has in the rates of the velocities it turns.")


# ---- The same equations written out, which the evaluator reads -------------------------------
# For a component whose constraints read the States it integrates as ``self.name.value``, the
# held ``dynamics`` and ``balances`` are written out as plain code: the constraints are read
# again with those States as arguments, so that the central differences need no State moved.
# Python and the evaluator then run the same code. Any other component keeps the general way.

# What a constraint may read of its component as it is, besides the States it integrates.
_FIXED = (int, float, bool, str, type(None), np.generic)


class _Way:
    """The written-out ``dynamics`` and ``balances`` of one arrangement of a component."""

    def __init__(self, key, dynamics, balances, why=None):
        self.key, self.dynamics, self.balances, self.why = key, dynamics, balances, why


class _Form:
    """What the text of a ``constraints`` property reads of its component, or why it cannot be written out."""

    def __init__(self, getter):
        self.why, self.tree, self.values, self.bare, self.ways = None, None, set(), set(), {}
        try:
            self._read(getter)
        except _Unfit as reason:
            self.why = str(reason)

    def _read(self, getter):
        from fullflow.Engine import sources

        try:
            tree = sources.function_tree(getter)
        except sources.NoSource as reason:
            raise _Unfit(str(reason)) from None
        if type(tree) is not ast.FunctionDef:
            raise _Unfit("constraints that are no plain method")
        given = tree.args
        if given.posonlyargs or given.vararg or given.kwonlyargs or given.kwarg or len(given.args) != 1:
            raise _Unfit("constraints that take more than the component")
        own = given.args[0].arg
        above = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                above[child] = node
        for node in ast.walk(tree):
            if node is not tree and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,
                                                      ast.ClassDef, ast.Global, ast.Nonlocal)):
                raise _Unfit("constraints with a function of their own")
            if isinstance(node, (ast.Yield, ast.YieldFrom, ast.Await)):
                raise _Unfit("constraints that give their values one by one")
            if isinstance(node, (ast.Attribute, ast.Name)) and _private(getattr(node, "attr", None) or node.id):
                # Python gave such a name the name of the class; written out again, it would not have it.
                raise _Unfit("constraints that read a name of the class's own")
            if type(node) is not ast.Name or node.id not in (own, "super", "__class__"):
                continue
            if node.id != own:
                raise _Unfit("constraints that ask the parent class")
            outer = above.get(node)
            if type(outer) is not ast.Attribute or type(outer.ctx) is not ast.Load:
                raise _Unfit("constraints that hand the component on, or change it")
            value = above.get(outer)
            if type(value) is ast.Attribute and value.attr == "value" and type(value.ctx) is ast.Load:
                self.values.add(outer.attr)
            else:
                self.bare.add(outer.attr)
        if getter.__closure__:
            raise _Unfit("constraints that read names of the function that their class is written in")
        # On every way through them, not only the one taken where they are first met.
        _only_known(tree, getter.__globals__, {own}, 0)
        self.tree, self.own = tree, own


# What code that is written out may call besides its own: what cannot reach a State.
_REACHING = {"eval", "exec", "globals", "locals", "vars", "getattr", "__import__", "compile", "open", "input",
             "breakpoint", "setattr", "delattr"}


def _only_known(tree, names, given, depth) -> None:
    """Refuse code that reads anything but its arguments, numbers, and functions of Python, math and NumPy."""
    own = set(given) | {item.arg for item in ast.walk(tree) if type(item) is ast.arg}
    own |= {node.id for node in ast.walk(tree) if type(node) is ast.Name and type(node.ctx) is not ast.Load}
    for node in ast.walk(tree):
        if type(node) is not ast.Name or type(node.ctx) is not ast.Load or node.id in own:
            continue
        if node.id in names:
            _known(names[node.id], node.id, depth)
        elif not hasattr(builtins, node.id) or node.id in _REACHING:
            raise _Unfit(f"constraints that call {node.id}")


def _known(held, name, depth) -> None:
    from fullflow.Engine import sources

    if isinstance(held, _FIXED) or isinstance(held, (complex, np.ufunc)):
        return
    if isinstance(held, types.ModuleType):
        if held.__name__ in ("math", "cmath", "numpy") or held.__name__.startswith("numpy."):
            return
        raise _Unfit(f"constraints that read the module {name}")
    if isinstance(held, (types.FunctionType, types.BuiltinFunctionType)):
        module = getattr(held, "__module__", None) or ""
        if module in ("math", "cmath", "builtins", "numpy") or module.startswith("numpy."):
            return
    if type(held) is types.FunctionType and depth < 8:
        defaults = tuple(held.__defaults__ or ()) + tuple((held.__kwdefaults__ or {}).values())
        if held.__closure__ or any(not isinstance(item, _FIXED) for item in defaults):
            raise _Unfit(f"constraints that call {name}, a function with values of its own")
        try:
            tree = sources.function_tree(held)
        except sources.NoSource as reason:
            raise _Unfit(str(reason)) from None
        if type(tree) is not ast.FunctionDef or any(
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef, ast.Global,
                                  ast.Nonlocal, ast.Yield, ast.YieldFrom, ast.Await))
                for node in ast.walk(tree) if node is not tree):
            raise _Unfit(f"constraints that call {name}, which is no plain function")
        _only_known(tree, held.__globals__, (), depth + 1)
        return
    raise _Unfit(f"the name {name}, which is no number, function of math or NumPy, or plain function")


def _private(name) -> bool:
    return name.startswith("__") and not name.endswith("__")


class _Unfit(Exception):
    """Why the constraints of a component cannot be written out."""


_forms = {}


def _form(getter):
    found = _forms.get(getter)
    if found is None:
        found = _forms[getter] = _Form(getter)
    return found


def _arrangement(component, form, entries, count):
    """What the written-out code depends on: where each integrated State that the constraints read lies."""
    places = {}
    for index, entry in enumerate(entries):
        state = _state_of(entry)
        if state is not None:
            places[id(state)] = index
    moved = []
    for name in sorted(form.values):
        held = getattr(component, name, None)
        if id(held) in places:
            index = places[id(held)]
            entry = entries[index]
            moved.append((index, name, len(entry), isinstance(entry[-1], State)))
    return len(entries), count, tuple(sorted(moved))


def _source(form, key, plain_balances):
    """The text of the written-out ``dynamics`` and ``balances``."""
    size, count, moved = key
    names = [f"s_{j}" for j in range(len(moved))]
    lines = [f"    {names[j]} = float(self.{name}.value)" for j, (_, name, _, _) in enumerate(moved)]
    for j, (_, name, _, _) in enumerate(moved):
        ahead = ", ".join(f"{n} + h_{j}" if k == j else n for k, n in enumerate(names))
        behind = ", ".join(f"{n} - h_{j}" if k == j else n for k, n in enumerate(names))
        lines += [f"    h_{j} = {_STEP!r} * max(1.0, abs({names[j]}))",
                  f"    ahead = _values(self, {ahead})",
                  f"    behind = _values(self, {behind})"]
        lines += [f"    d_{i}_{j} = (float(ahead[{i}][1]) - float(behind[{i}][1])) / (2.0 * h_{j})"
                  for i in range(count)]
    for i in range(count):
        squares = " + ".join(f"d_{i}_{j} * d_{i}_{j}" for j in range(len(moved))) or "0.0"
        lines += [f"    n_{i} = math.sqrt({squares})",
                  f"    n_{i} = n_{i} if n_{i} > 0.0 and n_{i} < _INF else 1.0"]
    gradient = "\n".join(lines)

    def rate(index, length, is_state, of="entries"):
        found = f"{of}[{index}][{length - 1}]"
        return f"float({found}.value)" if is_state else f"float({found})"

    out = []
    at = {index: (j, length, is_state) for j, (index, _, length, is_state) in enumerate(moved)}
    for index in range(size):
        if index not in at:
            out.append(f"entries[{index}]")
            continue
        j, length, is_state = at[index]
        shift = " + ".join(f"k_{i} * d_{i}_{j}" for i in range(count))
        heads = ", ".join(f"entries[{index}][{part}]" for part in range(length - 1))
        out.append(f"({heads}, {rate(index, length, is_state)} + ({shift}))")
    held = "\n".join(f"    k_{i} = self._constraint_corrections[{i}].value / n_{i}" for i in range(count))
    dynamics = (f"def dynamics(self):\n    entries = _dynamics(self)\n{gradient}\n{held}\n"
                f"    return [{', '.join(out)}]\n")

    rates = "\n".join(f"    r_{j} = {rate(index, length, is_state, 'rates')}"
                      for j, (index, _, length, is_state) in enumerate(moved))
    pairs = []
    for i in range(count):
        along = " + ".join(f"d_{i}_{j} * r_{j}" for j in range(len(moved))) or "0.0"
        pairs += [f"(found[{i}][0], ({along}) / n_{i})",
                  f"(self._constraint_corrections[{i}], float(found[{i}][1]) / n_{i})"]
    start = "_balances(self)" if plain_balances else "[]"
    balances = (f"def balances(self):\n    entries = {start}\n    rates = _dynamics(self)\n{gradient}\n{rates}\n"
                f"    found = _values(self, {', '.join(names)})\n    return entries + [{', '.join(pairs)}]\n")
    return dynamics, balances


def _written(form, key, constraints_getter, dynamics_getter, balances_getter, plain_balances, label):
    """The written-out functions for one arrangement, with their texts given to the reader."""
    from fullflow.Engine import sources

    moved = key[2]
    tree = copy.deepcopy(form.tree)
    taken = {node.id for node in ast.walk(tree) if type(node) is ast.Name} | {a.arg for a in ast.walk(tree)
                                                                               if type(a) is ast.arg}
    arguments = {}
    for j, (_, name, _, _) in enumerate(moved):
        given = f"_held_{name}"
        while given in taken:
            given += "_"
        taken.add(given)
        arguments[name] = given

    class Put(ast.NodeTransformer):
        def visit_Attribute(self, node):
            inner = node.value
            if node.attr == "value" and type(inner) is ast.Attribute and type(inner.value) is ast.Name \
                    and inner.value.id == form.own and inner.attr in arguments:
                return ast.copy_location(ast.Name(arguments[inner.attr], ast.Load()), node)
            return self.generic_visit(node)

    tree = Put().visit(tree)
    tree.decorator_list = []
    tree.args.args = tree.args.args[:1] + [ast.arg(arguments[name]) for _, name, _, _ in moved]
    ast.fix_missing_locations(tree)
    module = compile(ast.Module([tree], []), f"<constraints of {label}>", "exec")
    code = next(item for item in module.co_consts if isinstance(item, types.CodeType))
    values = types.FunctionType(code, constraints_getter.__globals__, tree.name)
    values.__qualname__ = constraints_getter.__qualname__
    sources.made(values, tree)

    dynamics_text, balances_text = _source(form, key, plain_balances)
    names = {"__builtins__": builtins, "math": math, "_INF": math.inf, "_values": values,
             "_dynamics": dynamics_getter, "_balances": balances_getter}
    text = dynamics_text + "\n\n" + balances_text
    filename = f"<held equations of {label}>"
    exec(compile(text, filename, "exec"), names)
    for node in ast.parse(text).body:
        names[node.name].__qualname__ = f"{label}.{node.name}"
        sources.made(names[node.name], node)
    return names["dynamics"], names["balances"], values


def _close(a, b) -> bool:
    return a == b or abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def _agrees(component, way, dynamics_getter, balances_getter, constraints_getter) -> bool:
    """Whether the written-out equations give what the general way gives, now."""
    general = constrained_dynamics(component, dynamics_getter, constraints_getter)
    written = way.dynamics(component)
    general_balances = constrained_balances(component, balances_getter, dynamics_getter, constraints_getter)
    written_balances = way.balances(component)
    for one, other in ((general, written), (general_balances, written_balances)):
        if len(one) != len(other):
            return False
        for a, b in zip(one, other):
            if len(a) != len(b) or any(x is not y for x, y in zip(a[:-1], b[:-1])):
                return False
            if _number(a[-1]) != _number(b[-1]) and not _close(_number(a[-1]), _number(b[-1])):
                return False
    return True


def _reads_held(component, values, key, count, dynamics_getter):
    """Whether the constraints, read with the integrated States as arguments, still read what they move."""
    from fullflow.Engine import trace

    moved = key[2]
    held = [float(getattr(component, name).value) for _, name, _, _ in moved]
    own = {id(state) for state, _ in _integrated(list(dynamics_getter(component) or []))}
    own |= {id(state) for state in corrections(component, count)}
    with trace.instrumented():
        given = set()
        evaluate = _evaluator(component)
        if evaluate is not None:
            found = trace.Trace()
            trace.traced_call(found, 0, evaluate)
            given = {id(item) for item in found.writes.get(0, ())}
        reads = trace.read_set(values, component, *held)
    return any(id(item) in own or id(item) in given for item in reads)


def _way(component, dynamics_getter, balances_getter, constraints_getter):
    """The written-out equations for ``component`` as it is now, whose ``why`` says why there are none.

    None where its dynamics or constraints are no list.

    Called with the plain equations in force (``_Plain``).
    """
    from .Component import Component

    form = _form(constraints_getter)
    if form.why is not None:
        return None
    entries = dynamics_getter(component)
    raw = constraints_getter(component)
    if not isinstance(entries, (list, tuple)) or not isinstance(raw, (list, tuple)) or not raw:
        return None
    key = _arrangement(component, form, entries, len(raw))
    kept = component.__dict__.get("_constraint_way")
    if kept is not None and kept.key == key:
        return kept
    # The class's own equations are part of the code: a subclass has ways of its own.
    way = form.ways.get((key, dynamics_getter, balances_getter))
    if way is None:
        plain_balances = balances_getter is not Component.balances.fget
        way = form.ways[key, dynamics_getter, balances_getter] = _Way(
            key, None, None, _unfit(component, form, key, raw, plain_balances, balances_getter))
        if way.why is None:
            try:
                way.dynamics, way.balances, way.values = _written(
                    form, key, constraints_getter, dynamics_getter, balances_getter, plain_balances,
                    type(component).__qualname__)
            except (SyntaxError, ValueError, TypeError) as error:
                way.why = f"they cannot be written out ({error})"
    if way.dynamics is not None:
        try:
            reads = _reads_held(component, way.values, key, len(raw), dynamics_getter)
            agrees = not reads and _agrees(component, way, dynamics_getter, balances_getter, constraints_getter)
        except Exception as error:
            reads, agrees = False, False
            why = f"written out, they stop with {type(error).__name__}: {error}"
        else:
            why = "written out, they give other numbers"
        if reads:
            way = _Way(key, None, None, "they read the States that the component integrates in another way "
                                        "than as self.name.value, or what it works out from them")
        elif not agrees:
            way = _Way(key, None, None, why)
    component.__dict__["_constraint_way"] = way
    return way


def _unfit(component, form, key, raw, plain_balances, balances_getter):
    """Why what the constraints read of the component cannot be written out for this arrangement, or None."""
    if plain_balances and not isinstance(balances_getter(component), list):
        return "the balances of the class are no list"
    if any(isinstance(g, State) for _, g in raw):
        return "a constraint that is a State"
    moved = {name for _, name, _, _ in key[2]}
    if _evaluator(component) is not None and (form.values - moved or form.bare):
        # On some way through it, it may give what they read.
        return "they read values of a component that has an evaluate_states, besides the States it integrates"
    for name in sorted(form.values - moved):
        held = getattr(component, name, None)
        if type(held) is not State or held._expr is not None or held._array_shape is not None:
            return f"they read {name}, which is worked out from other States, or holds an array"
    for name in sorted(form.bare):
        held = getattr(component, name, None)
        if name in moved:
            return f"they read {name} as a State, not as its value"
        if type(held) is State:
            if held._expr is not None or held._array_shape is not None:
                return f"they read {name}, which is worked out from other States, or holds an array"
        elif isinstance(held, np.ndarray):
            if held.dtype.kind not in "biuf":
                return f"they read {name}, an array that holds no numbers"
        elif not isinstance(held, _FIXED):
            return f"they read {name}, which is no number, array or State"
    return None


def written_out(component):
    """The written-out ``dynamics`` and ``balances`` functions of ``component``, or why there are none."""
    held = type(component).dynamics
    if not isinstance(held, _Held):
        return "constraints of a class that its subclass replaced"
    dynamics_getter = held._plain.fget
    balances_getter = type(component).balances._plain.fget
    constraints_getter = type(component).constraints.fget
    form = _form(constraints_getter)
    if form.why is not None:
        return f"constraints, which Python holds: {form.why}"
    with _Plain(component):
        way = _way(component, dynamics_getter, balances_getter, constraints_getter)
    if way is None:
        return "constraints, which Python holds: their dynamics or constraints are no list"
    if way.dynamics is None:
        return f"constraints, which Python holds: {way.why}"
    return way.dynamics, way.balances
