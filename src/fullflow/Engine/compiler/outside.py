"""Lookups whose function runs in Python while everything around it runs compiled.

A function from another package cannot be read. Compiled code still works out
its inputs, and a small memo beside the other buffers keeps the outputs of the
last few different inputs. Python is called only for inputs that are not in
the memo, and the outputs are read from the memo by name.
"""

from __future__ import annotations

import functools
import math
import types

import numpy as np
from llvmlite import ir

from .emit import D, DP, I1, I32, I64, Array, Chosen, Scalar, Unsupported
from .reader import LocalDict, LocalList

# Rows of each memo: the point being solved, and one moved point of a difference.
ROWS = 2
# Numbers of the calls into Python from here on are outside calls: FIRST + number * ROWS + row.
FIRST = 1 << 40
# Arrays with more numbers than this are not passed to a function that runs in Python.
_LARGEST = 64

_ATOMS = (float, int, bool, str, bytes, type(None))


class NoDerivatives(Unsupported):
    """Derivatives through a function that runs in Python are taken by differences of the rows."""


class NetworkReader(Unsupported):
    """The function can read the network on its own, so its inputs do not decide its result."""


def _holds_network(value, depth=0):
    """True when ``value`` is, or holds, a State, a Component or a Network."""
    from fullflow.System.Component import Component
    from fullflow.System.Network import Network
    from fullflow.System.State import is_state_like

    if isinstance(value, (Component, Network)) or is_state_like(value):
        return True
    kind = type(value)
    if kind in _ATOMS or depth >= 3 or isinstance(value, (
            np.ndarray, np.generic, types.ModuleType, types.FunctionType, types.BuiltinFunctionType, type)):
        return False
    if kind in (list, tuple, set, frozenset):
        return any(_holds_network(item, depth + 1) for item in value)
    if kind is dict:
        return any(_holds_network(item, depth + 1) for item in value.values())
    held = getattr(value, "__dict__", None)
    if type(held) is dict and depth < 2:
        return any(_holds_network(item, depth + 1) for item in held.values())
    return False


def _names(code):
    """Every name the code object and the functions written inside it refer to."""
    names = set(code.co_names)
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType):
            names |= _names(constant)
    return names


_READERS = {}


def reads_network(function, depth=0, seen=None):
    """True when ``function`` can reach a State without being given it.

    A State, Component or Network in one of its globals or closure cells, or in
    those of the functions and classes it names, is one it may read whenever it
    runs. Functions without Python code have none.
    """
    seen = set() if seen is None else seen
    if id(function) in seen or depth > 3:
        return False
    seen.add(id(function))
    if isinstance(function, functools.partial):
        return (_holds_network(function.args) or _holds_network(function.keywords)
                or reads_network(function.func, depth, seen))
    if isinstance(function, types.MethodType):
        return _holds_network(function.__self__) or reads_network(function.__func__, depth, seen)
    if isinstance(function, type):
        for klass in function.__mro__:
            if klass is object:
                continue
            for member in vars(klass).values():
                if isinstance(member, property):
                    member = member.fget
                elif isinstance(member, (staticmethod, classmethod)):
                    member = member.__func__
                if isinstance(member, types.FunctionType) and reads_network(member, depth + 1, seen):
                    return True
        return False
    if not isinstance(function, types.FunctionType):
        call = getattr(type(function), "__call__", None)
        if isinstance(call, types.FunctionType):
            return _holds_network(function) or reads_network(call, depth, seen)
        return False
    for cell in function.__closure__ or ():
        try:
            held = cell.cell_contents
        except ValueError:
            continue
        if _holds_network(held):
            return True
        if isinstance(held, (types.FunctionType, types.MethodType, functools.partial, type)) \
                and reads_network(held, depth + 1, seen):
            return True
    names = _names(function.__code__)
    scope = function.__globals__
    for name in names:
        if name not in scope:
            continue
        held = scope[name]
        if _holds_network(held):
            return True
        if isinstance(held, types.ModuleType):
            members = vars(held)
            if any(other in members and _holds_network(members[other]) for other in names):
                return True
        elif isinstance(held, (types.FunctionType, types.MethodType, functools.partial, type)) \
                and reads_network(held, depth + 1, seen):
            return True
    return False


def reads_alone(function):
    """``reads_network(function)``, found once for each function."""
    try:
        return _READERS[function]
    except (KeyError, TypeError):
        pass
    found = reads_network(function)
    try:
        if len(_READERS) > 1024:
            _READERS.clear()
        _READERS[function] = found
    except TypeError:
        pass
    return found


class Outside:
    """One Lookup called in Python, and what its memo holds."""

    _holds_no_states = True

    def __init__(self, component, number, plan, count):
        self.component = component
        self.number = number
        self.plan = plan            # how Python builds the arguments from the numbers
        self.count = count          # how many numbers the compiled code gives
        self.outputs = {}           # name -> (how its numbers are laid out, how many) for each output read
        self.calls = 0              # times Python ran for it
        self._places = None

    # ---- Python side ---------------------------------------------------------------
    def run(self, numbers, position=0):
        """Evaluate the Lookup for ``numbers``; (what its function returned, next position)."""
        component = self.component
        start = position
        args, position = _build(self.plan[0], numbers, position)
        # Positional inputs that hold no number of the code cannot have changed.
        fixed = position == start
        kwargs, position = _build(self.plan[1], numbers, position)
        if component._is_evaluating:
            raise RuntimeError(f"{component.name} is evaluated while it is being evaluated.")
        object.__setattr__(component, "_is_evaluating", True)
        try:
            # The memo of the code has found these inputs new: the result is updated at once.
            if not (fixed and component._update_again(kwargs)):
                component._evaluate_resolved(True, args, kwargs)
        finally:
            object.__setattr__(component, "_is_evaluating", False)
        self.calls += 1
        return component.output.value, position

    def fill(self, layout, buffers, row):
        """Run for the inputs of memo row ``row`` and keep the outputs there."""
        work = buffers["work"]
        inputs = layout.find(self, "inputs")
        start = inputs.offset + row * self.count
        result, _ = self.run(work[start:start + self.count].tolist())
        places = self._places
        if places is None or places[0] != (len(self.outputs), len(layout.slots)):
            found = []
            for name, (plan, count) in self.outputs.items():
                if plan is None:
                    continue
                slot = layout.find(self, ("output", name))
                if slot is not None:
                    found.append((name, plan, slot.offset, count))
                elif not count:
                    # A name or None, which the code holds as it was read: it must still be that.
                    found.append((name, plan, None, 0))
            places = self._places = ((len(self.outputs), len(layout.slots)), tuple(found))
        extract = self.component._extract_output_value
        for name, plan, offset, count in places[1]:
            value = result if name == ITSELF else extract(result, name)
            if plan == _NUMBER and type(value) is float:
                work[offset + row] = value
            else:
                numbers = []
                _flatten(plan, value, numbers, self.component, name or "value")
                if count:
                    work[offset + row * count:offset + (row + 1) * count] = numbers

    def forget(self, layout, buffers):
        """Empty the memo."""
        stamps = layout.find(self, "stamps")
        if stamps is not None and buffers is not None and stamps.offset + ROWS <= len(buffers["work"]):
            buffers["work"][stamps.offset:stamps.offset + ROWS] = 0.0


class Result:
    """What a Lookup's function returned for the inputs the code just worked out; read by name."""

    __slots__ = ("outside", "numbers", "row")

    def __init__(self, outside, numbers, row):
        self.outside = outside
        self.numbers = numbers      # the inputs, as the code holds them here
        self.row = row              # the memo row holding the outputs


_NUMBER = ("f",)
# The name under which the value a function returned is kept itself, where it is a number or an array.
ITSELF = ""


def _layout(value, depth=0):
    """(plan, count): how a value a function returned is kept as ``count`` numbers.

    Names and None are part of the plan: they must stay as they are. Numbers,
    arrays, and tuples, lists and dictionaries of them are kept number by number.
    """
    from .context import value_kind

    kind = type(value)
    if kind in (str, bytes, type(None)):
        return ("k", value), 0
    found = value_kind(value)
    if found is not None:
        if not found[1]:
            return (found[0],), 1
        size = math.prod(found[1])
        if size > _LARGEST:
            raise Unsupported("a large array returned by a function that runs in Python")
        return ("a", found[0], tuple(found[1]), size), size
    if depth < 4 and kind in (tuple, list):
        parts = [_layout(item, depth + 1) for item in value]
        return ("t" if kind is tuple else "l", tuple(part[0] for part in parts)), sum(part[1] for part in parts)
    if depth < 4 and kind is dict and all(type(name) in _ATOMS for name in value):
        parts = [(name, _layout(item, depth + 1)) for name, item in value.items()]
        return ("d", tuple((name, part[0]) for name, part in parts)), sum(part[1] for _, part in parts)
    raise Unsupported("a value that is not made of numbers")


def _flatten(plan, value, numbers, component, name):
    """Add the numbers of ``value`` to ``numbers``; an error when it is no longer laid out as ``plan``."""
    kind = plan[0]
    if kind == "f":
        if type(value) is not float and not isinstance(value, np.floating):
            # A truth value or a whole number where the code reads a float: Python tells them apart.
            raise ValueError(f"{component.name}.{name} changed type.")
        numbers.append(float(value))
    elif kind == "i":
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
            raise ValueError(f"{component.name}.{name} changed type.")
        numbers.append(float(value))
    elif kind == "b":
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{component.name}.{name} changed type.")
        numbers.append(float(value))
    elif kind == "k":
        if type(value) is not type(plan[1]) or value != plan[1]:
            raise ValueError(f"{component.name}.{name} changed.")
    elif kind == "a":
        if not isinstance(value, np.ndarray) or value.dtype.kind not in "biuf" \
                or {"b": "b", "i": "i", "u": "i", "f": "f"}[value.dtype.kind] != plan[1]:
            raise ValueError(f"{component.name}.{name} changed type.")
        array = np.asarray(value, dtype=float)
        if array.shape != plan[2]:
            raise ValueError(f"{component.name}.{name} changed shape.")
        numbers.extend(array.ravel().tolist())
    elif kind == "d":
        if type(value) is not dict or tuple(value) != tuple(key for key, _ in plan[1]):
            raise ValueError(f"{component.name}.{name} changed.")
        for key, part in plan[1]:
            _flatten(part, value[key], numbers, component, name)
    else:
        if type(value) is not (tuple if kind == "t" else list) or len(value) != len(plan[1]):
            raise ValueError(f"{component.name}.{name} changed.")
        for part, item in zip(plan[1], value):
            _flatten(part, item, numbers, component, name)


def _read(code, plan, where, position):
    """The value ``plan`` describes, read from the numbers at ``where``; (value, next position)."""
    b = code.builder
    kind = plan[0]
    if kind == "k":
        return plan[1], position
    if kind in ("f", "i", "b"):
        number = b.load(b.gep(where, [I64(position)]) if position else where)
        if kind == "f":
            return Scalar("f", number), position + 1
        if kind == "i":
            return Scalar("i", b.fptosi(number, I64)), position + 1
        return Scalar("b", b.fcmp_unordered("!=", number, D(0.0))), position + 1
    if kind == "a":
        pointer = b.gep(where, [I64(position)]) if position else where
        return Array(plan[1], plan[2], pointer, None, readonly=True), position + plan[3]
    if kind == "d":
        result = LocalDict()
        for name, part in plan[1]:
            result[name], position = _read(code, part, where, position)
        return result, position
    items = []
    for part in plan[1]:
        value, position = _read(code, part, where, position)
        items.append(value)
    return (tuple(items) if kind == "t" else LocalList(items)), position


def _build(plan, numbers, position):
    """The Python value ``plan`` describes, from ``numbers`` starting at ``position``."""
    kind = plan[0]
    if kind == "k":
        return plan[1], position
    if kind == "f":
        return numbers[position], position + 1
    if kind == "i":
        return int(numbers[position]), position + 1
    if kind == "b":
        return bool(numbers[position]), position + 1
    if kind == "a":
        _, dtype, shape, size = plan
        value = np.array(numbers[position:position + size], dtype=float).reshape(shape)
        if dtype != "f":
            value = value.astype(np.int64 if dtype == "i" else bool)
        return value, position + size
    if kind == "o":
        return plan[1].run(numbers, position)
    if kind == "c":
        # One of several texts: the number says which.
        return plan[1][int(numbers[position])], position + 1
    if kind == "d":
        result = {}
        for name, part in plan[1]:
            result[name], position = _build(part, numbers, position)
        return result, position
    items = []
    for part in plan[1]:
        value, position = _build(part, numbers, position)
        items.append(value)
    return (tuple(items) if kind == "t" else items), position


def _plan(code, value, numbers):
    """(plan, key) for ``value``; the numbers compiled code must give are added to ``numbers``.

    Two values with the same key are built the same way from their numbers.
    """
    if isinstance(value, Scalar):
        numbers.append(code.as_float(value).value)
        return (value.kind,), value.kind
    if isinstance(value, Array):
        if value.size > _LARGEST:
            raise Unsupported("a large array passed to a function that runs in Python")
        for index in range(value.size):
            numbers.append(code.as_float(code.load(value, index)).value)
        plan = ("a", value.dtype, value.shape, value.size)
        return plan, plan
    if isinstance(value, Result):
        numbers.extend(value.numbers)
        return ("o", value.outside), ("o", value.outside.number)
    if isinstance(value, Chosen):
        # The code gives the place of the option, and Python takes the option at that place.
        numbers.append(code.as_float(value.which).value)
        return ("c", value.options), ("c", tuple((type(option), option) for option in value.options))
    kind = type(value)
    if kind in (list, LocalList, tuple):
        parts = [_plan(code, item, numbers) for item in value]
        tag = "t" if kind is tuple else "l"
        return (tag, tuple(part[0] for part in parts)), (tag, tuple(part[1] for part in parts))
    if kind in (dict, LocalDict):
        parts = []
        for name, item in value.items():
            if isinstance(name, (Scalar, Array, Result)):
                raise Unsupported("a name that is only known when the code runs")
            parts.append((name, _plan(code, item, numbers)))
        return (("d", tuple((name, part[0]) for name, part in parts)),
                ("d", tuple((name, part[1]) for name, part in parts)))
    if kind in _ATOMS:
        return ("k", value), ("k", kind, value)
    if _holds_network(value):
        # The function would read it where the code's values are not: Python must run this step.
        raise NetworkReader("one of its arguments holds a State or a Component")
    return ("k", value), ("k", id(value))


def _python_step(module):
    """The pointer through which compiled code calls Python, set when the code is loaded."""
    kind = ir.FunctionType(I32, [I64, DP.as_pointer()])
    try:
        return module.get_global("python_step")
    except KeyError:
        variable = ir.GlobalVariable(module, kind.as_pointer(), "python_step")
        variable.initializer = ir.Constant(kind.as_pointer(), None)
        return variable


def _memo_function(code, layout, record, work_index):
    """The function that finds the memo row for given inputs, calling Python when no row has them.

    It returns the row, or -1 when Python could not evaluate the inputs.
    """
    module = code.module
    name = f"outside_{record.number}"
    try:
        return module.get_global(name)
    except KeyError:
        pass
    count = record.count
    # Other functions of the same program use the same memo, also when this code is discarded.
    inputs = layout.slot(record, "inputs", "f", (ROWS, count), buffer="work", kept=True)
    stamps = layout.slot(record, "stamps", "f", (ROWS,), buffer="work", kept=True)
    clock = layout.slot(record, "clock", "f", (1,), buffer="work", kept=True)
    function = ir.Function(module, ir.FunctionType(I64, [DP.as_pointer()] + [D] * count), name)
    function.linkage = "internal"
    b = ir.IRBuilder(function.append_basic_block("entry"))
    work = b.load(b.gep(function.args[0], [I64(work_index)]))
    values = function.args[1:]

    def at(offset):
        return b.gep(work, [offset if isinstance(offset, ir.Value) else I64(offset)])

    done = function.append_basic_block("done")
    found = []
    for row in range(ROWS):
        # A row holds these inputs when it is filled and every number is the same.
        same = b.fcmp_ordered("!=", b.load(at(stamps.offset + row)), D(0.0))
        for index, value in enumerate(values):
            held = b.load(at(inputs.offset + row * count + index))
            same = b.and_(same, b.fcmp_ordered("==", held, value))
        hit = function.append_basic_block(f"row{row}")
        miss = function.append_basic_block(f"not{row}")
        b.cbranch(same, hit, miss)
        b.position_at_end(hit)
        b.branch(done)
        found.append((I64(row), hit))
        b.position_at_end(miss)
    # No row has them: the row used longest ago is filled by Python. An empty row has stamp 0.
    oldest = I64(0)
    least = b.load(at(stamps.offset))
    for row in range(1, ROWS):
        stamp = b.load(at(stamps.offset + row))
        older = b.fcmp_ordered("<", stamp, least)
        oldest = b.select(older, I64(row), oldest)
        least = b.select(older, stamp, least)
    for index, value in enumerate(values):
        b.store(value, at(b.add(I64(inputs.offset + index), b.mul(oldest, I64(count)))))
    # Empty until Python has filled it.
    b.store(D(0.0), at(b.add(I64(stamps.offset), oldest)))
    call = b.load(_python_step(module))
    status = b.call(call, [b.add(I64(FIRST + record.number * ROWS), oldest), function.args[0]])
    failed = function.append_basic_block("failed")
    filled = function.append_basic_block("filled")
    # 1 says that the function ran; see ``CompiledTransient._run_python_step``.
    b.cbranch(b.icmp_signed("!=", status, I32(1)), failed, filled)
    b.position_at_end(failed)
    b.ret(I64(-1))
    b.position_at_end(filled)
    b.branch(done)
    found.append((oldest, filled))
    b.position_at_end(done)
    row = b.phi(I64)
    for value, block in found:
        row.add_incoming(value, block)
    now = b.fadd(b.load(at(clock.offset)), D(1.0))
    b.store(now, at(clock.offset))
    b.store(now, at(b.add(I64(stamps.offset), row)))
    b.ret(row)
    return function


def evaluate(library, reader, component, args, kwargs, keys):
    """Find the memo row of ``component`` for these inputs, as code; the Result read from it.

    ``keys`` are the slots the inputs were worked out from: while none of them is
    stored to, the Result is still the current one.
    """
    code, context = reader.code, library.context
    layout = context.layout
    if code.width:
        raise NoDerivatives("derivatives through a function that runs in Python")
    if reads_alone(component.callable):
        raise NetworkReader("its function can read a State that is not among its inputs")
    numbers = []
    plan_args, key_args = _plan(code, list(args), numbers)
    plan_kwargs, key_kwargs = _plan(code, dict(kwargs), numbers)
    key = (id(component), key_args, key_kwargs)
    record = layout.outside.get(key)
    if record is None:
        record = Outside(component, len(layout.outside_list), (plan_args, plan_kwargs), len(numbers))
        layout.outside[key] = record
        layout.outside_list.append(record)
    layout.outside_outputs[id(component.output)] = component
    function = _memo_function(code, layout, record, library.work_index)
    b = code.builder
    row = b.call(function, [code.function.args[0]] + numbers)
    code.fail(b.icmp_signed("<", row, I64(0)), "python")
    result = Result(record, numbers, row)
    keys = tuple(keys)
    writes = layout.writes
    context.outside_done[id(component)] = (
        keys, tuple(writes.get(slot, 0) for slot in keys), context.array_writes, b.block, result)
    return result


def current(context, reader, component):
    """The Result of ``component`` for its inputs at this place in the code, evaluated if need be."""
    from . import drivers

    found = _done(context, reader.code, component)
    if found is None:
        reader.call(drivers.lookup, [component])
        found = _done(context, reader.code, component)
        if found is None:
            raise Unsupported(f"{component.name} gives no value here")
    return found


def _done(context, code, component):
    entry = context.outside_done.get(id(component))
    if entry is None:
        return None
    keys, counts, arrays, block, result = entry
    writes = context.layout.writes
    if (arrays == context.array_writes and code.dominates(block)
            and all(writes.get(key, 0) == count for key, count in zip(keys, counts))):
        for found in context.reading:
            found.update(keys)
        if context.read_log is not None:
            context.read_log.update(key for key in keys if key not in context.layout.step_log)
        return result
    return None


def itself(context, reader, result):
    """The number or the array that the function of ``result`` returned; ``result`` where it returned anything else.

    A function that returns a number is read by ``lookup.value`` and ``lookup.output``, and
    what reads it works with a number. Anything else is read by the names of its outputs.
    """
    record = result.outside
    component = record.component
    if component._output_states:
        return result
    found = record.outputs.get(ITSELF)
    if found is None:
        state = component.output
        if state._value is None:
            component.evaluate_states()
        try:
            found = _layout(state.value)
        except Unsupported:
            found = (None, 0)
        if found[0] is not None and found[0][0] not in ("f", "i", "b", "a"):
            found = (None, 0)
        record.outputs[ITSELF] = found
        if found[0] is not None:
            # Rows filled before now do not hold it.
            context.layout.forget_outside(record)
    if found[0] is None:
        return result
    return output(context, reader, result, ITSELF)


def output(context, reader, result, name):
    """Output ``name`` of ``result``, read from the memo."""
    if not isinstance(name, str):
        raise Unsupported("an output whose name is only known when the code runs")
    record = result.outside
    layout = context.layout
    found = record.outputs.get(name)
    if found is None:
        # Python says what the name gives; a missing name raises here as it does there.
        component = record.component
        state = component.output
        if state._value is None:
            component.evaluate_states()
        try:
            found = _layout(component._extract_output_value(state.value, name))
        except Unsupported as error:
            raise Unsupported(f"{component.name}.{name} is {error}") from None
        record.outputs[name] = found
        # Rows filled before now do not hold this output.
        layout.forget_outside(record)
    plan, count = found
    if not count:
        return _read(reader.code, plan, None, 0)[0]
    slot = layout.slot(record, ("output", name), "f", (ROWS, count), buffer="work", kept=True)
    b = reader.code.builder
    work = context.buffers["work"][0]
    row = result.row if count == 1 else b.mul(result.row, I64(count))
    where = b.gep(work, [b.add(I64(slot.offset), row)])
    return _read(reader.code, plan, where, 0)[0]
