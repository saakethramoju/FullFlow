"""What a component says about the point where a solve ends.

A component that had to take the nearest value that makes sense says so in
``evaluate_states``, with ``self.warning = "..."``. Compiled code leaves that line
out. When a solve ends, each component that can say something is evaluated once
more in Python at the points that were kept, and what it says there is told once.
Points that were only tried say nothing.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
import warnings

import numpy as np

from fullflow.System.State import State, is_state_like
from fullflow.System.StateArray import StateArray

NAME = "warning"
_SAYS: dict[type, bool] = {}


def says(component) -> bool:
    """Whether ``component`` gives ``self.warning`` a text somewhere, and has no input of that name."""
    kind = type(component)
    found = _SAYS.get(kind)
    if found is None:
        found = _SAYS[kind] = _gives_text(kind)
    return found


def _gives_text(kind) -> bool:
    from fullflow.System.Component import Component

    try:
        if NAME in kind._setup_parameters()[0]:
            # A component of its own with an input of that name: it means what it meant.
            return False
    except (TypeError, ValueError):
        return False
    for owner in kind.__mro__:
        if owner is Component or owner is object:
            continue
        for value in vars(owner).values():
            if isinstance(value, property):
                functions = (value.fget, value.fset)
            else:
                functions = (getattr(value, "__func__", value),)
            for function in functions:
                code = getattr(function, "__code__", None)
                # The names that a function's code uses are a quick first look; its text is read only then.
                if code is not None and _names(code) and _text_in(function):
                    return True
    return False


def _names(code) -> bool:
    """Whether ``code``, or code inside it, uses the name ``warning``."""
    return NAME in code.co_names or any(
        type(constant) is type(code) and _names(constant) for constant in code.co_consts)


def _text_in(function) -> bool:
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    except (OSError, TypeError, SyntaxError):
        return False
    return any(text_given(node) for node in ast.walk(tree))


def text_given(node) -> bool:
    """Whether the statement ``node`` is ``name.warning = <a text, or None>``."""
    if type(node) is not ast.Assign or len(node.targets) != 1:
        return False
    target, value = node.targets[0], node.value
    if type(target) is not ast.Attribute or target.attr != NAME or type(target.value) is not ast.Name:
        return False
    return type(value) is ast.JoinedStr or (
        type(value) is ast.Constant and (value.value is None or type(value.value) is str))


def at_end(network, stacklevel=2):
    """Tell what the components say at the point that ``network`` holds: the end of a steady solve."""
    found = {}
    for component in network.component_list:
        if says(component):
            text = _heard(component, (), keep=True)
            if text:
                found[component] = {text: None}
    _tell(found, stacklevel + 1)


def over_run(network, result, stacklevel=2):
    """Tell what the components say at any point that the run ``result`` kept, with the first and last time."""
    speakers = [component for component in network.component_list if says(component)]
    if not speakers:
        return
    clock = network.time
    times = result.get("time") if isinstance(result, dict) else None
    records = result.get("components", {}) if isinstance(result, dict) else {}
    end = float(clock.value)
    found = {}
    for component in speakers:
        heard = {}
        columns = _columns(component, records.get(component.name), times)
        if columns is None:
            # Its history was not kept: the last point is what there is.
            text = _heard(component, (), keep=True)
            if text:
                heard[text] = [end, end]
        else:
            moments = np.asarray(times, dtype=float)
            for moment, text in zip(moments, _replayed(component, columns + [(clock, moments)], len(moments))):
                if text:
                    heard.setdefault(text, [float(moment), float(moment)])[1] = float(moment)
            # What it holds afterwards is what it says at the point the network holds.
            _heard(component, (), keep=True)
        if heard:
            found[component] = heard
    _tell(found, stacklevel + 1)


def _columns(component, record, times):
    """(State or name of a number, values at each kept point) for what ``component`` holds, or None."""
    if times is None or record is None or len(times) == 0:
        return None
    columns = []
    for name, value in component.__dict__.items():
        if type(value) is State:
            if not value.is_assigned:
                continue
            kept = record.get(name)
            values = None if kept is None else kept.get("values")
            if value._array_shape is not None and type(values) is list:
                # An array at each point.
                values = np.array(values, dtype=float) if all(
                    np.shape(item) == value._array_shape for item in values) else None
            shape = np.shape(times) + (value._array_shape or ())
            if type(values) is not np.ndarray or values.dtype.kind not in "fb" or values.shape != shape:
                return None
            columns.append((value, values))
        elif type(value) is float:
            # A number that the component keeps for itself, as its records keep it.
            kept = record.get(name)
            values = None if kept is None else kept.get("values")
            if type(values) is np.ndarray and values.dtype.kind == "f" and values.shape == np.shape(times):
                columns.append((name, values))
        elif type(value) is StateArray:
            kept = record.get(name)
            values = None if kept is None else kept.get("values")
            members = value._flat_members
            try:
                values = np.array(values, dtype=float).reshape(len(times), len(members))
            except (TypeError, ValueError):
                return None
            for index, member in enumerate(members):
                if type(member) is not State or member._array_shape is not None:
                    return None
                columns.append((member, values[:, index]))
        elif is_state_like(value):
            # Something else that holds States: its values at the earlier points are not put back.
            return None
    return columns


def _replayed(component, columns, count):
    """What ``component`` says at each of ``count`` kept points, with ``columns`` put back at each.

    Everything it holds is as it was afterwards.
    """
    held = dict(component.__dict__)
    states = [value for value in held.values() if type(value) is State]
    states += [key for key, _ in columns if type(key) is State and key not in states]
    before = [(state._value, state._expr) for state in states]
    own = component.__dict__
    told = []
    try:
        for state in states:
            state._expr = None
        evaluate = component.evaluate_states
        # Numbers as Python holds them, and an array of its own at each point.
        scalars = [(key, values.tolist()) for key, values in columns if values.ndim == 1]
        arrays = [(key, values) for key, values in columns if values.ndim > 1]
        for index in range(count):
            for key, values in scalars:
                if type(key) is str:
                    own[key] = values[index]
                else:
                    key._value = values[index]
            for key, values in arrays:
                key._value = np.array(values[index])
            own.pop(NAME, None)
            try:
                evaluate()
            except Exception:
                told.append(None)
                continue
            text = own.get(NAME)
            told.append(text if isinstance(text, str) and text else None)
    finally:
        for state, (value, expr) in zip(states, before):
            state._value, state._expr = value, expr
        own.clear()
        own.update(held)
    return told


def _heard(component, values, keep=False):
    """What ``component`` says when evaluated with each State or number of ``values`` at its value.

    Nothing that it holds changes, but for ``warning`` where ``keep`` is True.
    """
    held = dict(component.__dict__)
    states = [value for value in held.values() if type(value) is State]
    states += [key for key, _ in values if type(key) is State and key not in states]
    before = [(state._value, state._expr) for state in states]
    try:
        for key, value in values:
            value = value.item() if np.ndim(value) == 0 else np.array(value)
            if type(key) is str:
                component.__dict__[key] = value
            else:
                key._expr, key._value = None, value
        component.__dict__.pop(NAME, None)
        try:
            component.evaluate_states()
        except Exception:
            text = None
        else:
            text = component.__dict__.get(NAME)
            text = text if isinstance(text, str) and text else None
    finally:
        for state, (value, expr) in zip(states, before):
            state._value, state._expr = value, expr
        component.__dict__.clear()
        component.__dict__.update(held)
    if keep:
        component.__dict__.pop(NAME, None)
        if text is not None:
            component.__dict__[NAME] = text
    return text


def _tell(found, stacklevel):
    for component, heard in found.items():
        for text, span in heard.items():
            where = ""
            if span is not None:
                first, last = span
                where = f" At t = {first:.6g} s." if first == last else f" From t = {first:.6g} s to {last:.6g} s."
            warnings.warn(f"{component.name}: {text}{where}", RuntimeWarning, stacklevel=stacklevel)
