"""Native evaluation of traceable component evaluations.

Consecutive components of the schedule whose ``evaluate_states`` traces
cleanly are fused into one CasADi function of the States and numeric component
attributes they read, returning everything they assign plus one guard value.
A call uses the first variant whose guards hold and whose fixed inputs are
unchanged; otherwise the components run in Python and a new variant is traced
at that point. A few recent variants are kept; a segment whose guards change
too often is split around the components responsible or left to Python. Accepted points compare native outputs with
a Python pass, and a block that disagrees runs in Python from then on.
"""

from __future__ import annotations

import math

import numpy as np

from fullflow.System.State import State
from . import native as nv

_float = float
_VARIANT_LIMIT = 4
_RETRACE_LIMIT = 4
_RETRACE_WINDOW = 200
_GUARD_LIMIT = 64
_TRACE_BUDGET = 20_000
_ROUNDING = 1e-12
_PERTURBATION = 1e-6
_PERTURBED_TOLERANCE = 1e-8
_VERIFY_TOLERANCE = 1e-10


class _Stale(Exception):
    """A fixed input changed since tracing."""


class _Skip(_Stale):
    """The variant does not apply to this call only (a derivative that is not a difference quotient)."""


def _rate_terms(node):
    """History and step size of a derivative read as ``(value - history) / h``; _Skip otherwise."""
    from fullflow.Solvers import rates

    context = node.context
    try:
        if context is None:
            context = rates._locate(node)
        terms = context.difference_terms(node)
    except Exception:
        raise _Skip from None
    if terms is None:
        raise _Skip
    history, h = terms
    if type(history) is not _float:
        raise _Skip
    return history, h


def _signature(value):
    """Shape of a container input: numeric items by kind and shape, others by identity."""
    kind = type(value)
    if kind is _float:
        return ("f",)
    if kind is np.ndarray and value.dtype == np.float64 and value.ndim > 0:
        return ("a", value.shape)
    if kind is list or kind is tuple:
        return (kind, tuple(_signature(item) for item in value))
    if kind is dict:
        return (dict, tuple((key, _signature(item)) for key, item in value.items()))
    if value is None or kind in (bool, int, str):
        return ("v", kind, value)
    return ("o", id(value))


class _Structure:
    """List, tuple or dict input whose numeric items are traced inputs; the rest is fixed.

    The same container object passes at once; a replaced
    container (for example after a restore) passes if its shape matches and then
    becomes the reference. Contents changed in place are caught by the comparison
    with Python at accepted points."""

    __slots__ = ("container", "length", "signature")

    def __init__(self, container):
        self.container = container
        self.length = len(container)
        self.signature = _signature(container)

    def same(self, now) -> bool:
        if now is self.container and len(now) == self.length:
            return True
        if _signature(now) != self.signature:
            return False
        self.container = now
        return True


class _Leaves:
    """Inputs created while tracing one block."""

    def __init__(self):
        self.entries = []      # (kind, owner, name, symbols, shape)
        self.tracers = {}
        self.fixed = []        # (owner, slot, value)
        self.fixed_owners = []
        self.current = 0

    def _symbols(self, count):
        base = len(self.entries)
        return [nv._ca.SX.sym(f"x{base}_{i}") for i in range(count)]

    def state(self, state, slot="_value"):
        key = id(state) if slot == "_value" else (id(state), slot)
        if key in self.tracers:
            return self.tracers[key]
        if type(state) is not State:
            raise nv.GraphBreak(f"reads a {type(state).__name__}")
        value = getattr(state, slot)
        if type(value) is _float and state._array_shape is None:
            symbols = self._symbols(1)
            tracer = nv.Tracer(value, symbols[0])
            self.entries.append(("state", state, slot, symbols, None))
        elif (type(value) is np.ndarray and value.dtype == np.float64 and value.ndim > 0
              and state._array_shape == value.shape):
            symbols = self._symbols(value.size)
            tracer = np.empty(value.shape, dtype=object)
            for symbol, index in zip(symbols, np.ndindex(value.shape)):
                tracer[index] = nv.Tracer(value[index], symbol)
            self.entries.append(("array", state, slot, symbols, value.shape))
        elif value is None or isinstance(value, (bool, int, str, np.bool_)):
            self.fixed.append((state, slot, value))
            self.fixed_owners.append(self.current)
            tracer = value
        elif type(value) in (list, tuple, dict):
            # Structure (for example a list of connected States and positions).
            self.fixed.append((state, slot, _Structure(value)))
            self.fixed_owners.append(self.current)
            tracer = self._traced_items(state, slot, value, "")
        else:
            raise nv.GraphBreak(f"reads a State holding {type(value).__name__}")
        self.tracers[key] = tracer
        return tracer

    def _traced_items(self, state, slot, value, path):
        kind = type(value)
        if kind is _float:
            symbols = self._symbols(1)
            self.entries.append(("path", state, slot + path, symbols, None))
            return nv.Tracer(value, symbols[0])
        if kind is np.ndarray and value.dtype == np.float64 and value.ndim > 0:
            symbols = self._symbols(value.size)
            tracer = np.empty(value.shape, dtype=object)
            for symbol, index in zip(symbols, np.ndindex(value.shape)):
                tracer[index] = nv.Tracer(value[index], symbol)
            self.entries.append(("path_array", state, slot + path, symbols, value.shape))
            return tracer
        if kind is list or kind is tuple:
            return kind(self._traced_items(state, slot, item, f"{path}[{k}]") for k, item in enumerate(value))
        if kind is dict:
            return {key: self._traced_items(state, slot, item, f"{path}[{key!r}]") for key, item in value.items()}
        return value

    def rate(self, state, node):
        """Derivative read traced as ``(value - history) / h`` with history and h as inputs."""
        if type(state) is not State or state._array_shape is not None:
            raise nv.GraphBreak("derivative of a non-scalar State")
        try:
            history, h = _rate_terms(node)
        except _Skip:
            raise nv.GraphBreak("derivative not a difference quotient when traced") from None
        value = node.source.value
        if type(value) is not nv.Tracer and type(value) is not _float:
            raise nv.GraphBreak("derivative of a non-numeric value")
        symbols = self._symbols(2)
        self.entries.append(("rate", node, None, symbols, None))
        return (value - nv.Tracer(history, symbols[0])) / nv.Tracer(h, symbols[1])

    def attribute(self, owner, name, value):
        key = ("attribute", id(owner), name)
        if key in self.tracers:
            return self.tracers[key]
        symbols = self._symbols(1)
        tracer = nv.Tracer(value, symbols[0])
        self.entries.append(("attribute", owner, name, symbols, None))
        self.tracers[key] = tracer
        return tracer

    def keys(self):
        out = set()
        for kind, owner, name, _, _ in self.entries:
            if kind == "attribute":
                out.add(("attribute", id(owner), name))
            elif name == "_value":
                out.add(id(owner))
        return out


def _custom_attribute_access(component) -> bool:
    from fullflow.System.Component import Component

    for cls in type(component).__mro__:
        if cls is Component or cls is object:
            return False
        if "__setattr__" in cls.__dict__ or "__getattribute__" in cls.__dict__ or "__slots__" in cls.__dict__:
            return True
    return False


def _container_snapshot(component):
    out = {}
    for key, value in component.__dict__.items():
        if isinstance(value, np.ndarray):
            out[key] = (value, value.copy())
        elif isinstance(value, (list, dict, set)):
            out[key] = (value, value.copy())
        else:
            out[key] = (value, None)
    return out


def _container_changed(component, snapshot) -> str | None:
    current = component.__dict__
    if current.keys() != snapshot.keys():
        return "adds or removes an attribute"
    for key, (value, copy) in snapshot.items():
        now = current[key]
        if now is not value:
            return f"replaces attribute {key!r}"
        if copy is None:
            continue
        if isinstance(value, np.ndarray):
            if not np.array_equal(value, copy, equal_nan=value.dtype.kind in "fc"):
                return f"modifies attribute {key!r} in place"
        elif value != copy:
            return f"modifies attribute {key!r} in place"
    return None


def _output_value(entry):
    kind, owner, name = entry
    if kind == "attribute":
        return owner.__dict__.get(name)
    return owner._value


def _flat(value):
    if isinstance(value, np.ndarray):
        return np.ravel(value).astype(float)
    return np.array([float(value)])


def _agree(mine, python, tolerance) -> bool:
    with np.errstate(invalid="ignore", over="ignore"):
        close = np.abs(mine - python) <= tolerance * np.maximum(np.abs(python), 1.0)
    return bool(np.all(close | (mine == python) | (np.isnan(mine) & np.isnan(python))))


class Variant:
    """One traced function of a block, valid while its guards hold."""

    def __init__(self, leaves, writes, guards, owners=()):
        ca = nv._ca
        outputs, layout = [], []
        constants = []
        for entry, value in writes:
            if type(value) is nv.Constant:
                constants.append((entry, value.value))
                continue
            if isinstance(value, np.ndarray):
                sx, _, shape = nv._flatten(value)
            else:
                sx, shape = [value.s if type(value) is nv.Tracer else ca.SX(float(value))], None
            layout.append((entry, len(outputs), len(sx), shape))
            outputs.extend(sx)
        conditions = [nv._guard_condition(op, expr, result) for op, expr, result in guards]
        guard = ca.SX(1.0)
        for condition in conditions:
            guard = ca.logic_and(guard, condition)
        symbols = [symbol for entry in leaves.entries for symbol in entry[3]]
        x = ca.vertcat(*symbols) if symbols else ca.SX(0, 1)
        self._x = x
        self._conditions = conditions
        self.owners = tuple(owners)
        self._condition_function = None
        y = ca.vertcat(*outputs, guard)
        self.function = ca.Function("block", [x], [y])
        self.instructions = int(self.function.n_instructions())
        self.input = np.zeros(len(symbols))
        self.output = np.zeros(y.shape[0])
        self.guard = y.shape[0] - 1
        self.buffer, self.evaluate = self.function.buffer()
        self.buffer.set_arg(0, memoryview(self.input))
        self.buffer.set_res(0, memoryview(self.output))
        self.layout = layout
        self.leaf_count = len(leaves.entries)
        self.entries = tuple(leaves.entries)
        self.gather = self._gather(leaves)
        self.fixed = tuple(zip(leaves.fixed, leaves.fixed_owners))
        self.constants = constants
        self.scatter = self._scatter(layout, constants)
        self.written = self._written(layout)
        self.uses = 0

    @staticmethod
    def _gather(leaves):
        namespace = {"_Stale": _Stale, "_equal": np.array_equal, "_rate_terms": _rate_terms}
        lines = ["def gather():"]
        # Rate terms first: a call they do not apply to is skipped, never a stale guard.
        for k, (kind, owner, _, _, _) in enumerate(leaves.entries):
            if kind == "rate":
                namespace[f"l{k}"] = owner
                lines.append(f"    r{k} = _rate_terms(l{k})")
        for k, (state, slot, value) in enumerate(leaves.fixed):
            namespace[f"f{k}"] = state
            namespace[f"v{k}"] = value
            if type(value) is _Structure:
                lines.append(f"    if f{k}.{slot} is not v{k}.container and not v{k}.same(f{k}.{slot}): raise _Stale")
            else:
                lines.append(f"    if f{k}.{slot} is not v{k} and f{k}.{slot} != v{k}: raise _Stale")
        parts = []
        for k, (kind, owner, name, _, _) in enumerate(leaves.entries):
            namespace[f"l{k}"] = owner
            if kind in ("state", "path"):
                parts.append(f"l{k}.{name}")
            elif kind in ("array", "path_array"):
                parts.append(f"*l{k}.{name}.ravel()")
            elif kind == "rate":
                parts.append(f"*r{k}")
            else:
                parts.append(f"l{k}.__dict__[{name!r}]")
        lines.append("    return (" + "".join(part + ", " for part in parts) + ")")
        exec(compile("\n".join(lines), "<fullflow-native-gather>", "exec"), namespace)
        return namespace["gather"]

    @staticmethod
    def _scatter(layout, constants):
        namespace = {"_array": np.array}
        lines = ["def scatter(o):"]
        for k, ((_, owner, _), value) in enumerate(constants):
            namespace[f"k{k}"] = owner
            namespace[f"c{k}"] = value
            lines.append(f"    k{k}._value = c{k}")
        for k, ((kind, owner, name), offset, size, shape) in enumerate(layout):
            namespace[f"w{k}"] = owner
            if shape is not None:
                namespace[f"s{k}"] = shape
                value = f"_array(o[{offset}:{offset + size}]).reshape(s{k})"
            else:
                value = f"o[{offset}]"
            if kind == "attribute":
                lines.append(f"    w{k}.__dict__[{name!r}] = {value}")
            else:
                lines.append(f"    w{k}._value = {value}")
        lines.append("    return None")
        exec(compile("\n".join(lines), "<fullflow-native-scatter>", "exec"), namespace)
        return namespace["scatter"]

    @staticmethod
    def _written(layout):
        namespace = {"_ravel": np.ravel}
        parts = []
        for k, ((kind, owner, name), _, _, shape) in enumerate(layout):
            namespace[f"w{k}"] = owner
            value = f"w{k}.__dict__[{name!r}]" if kind == "attribute" else f"w{k}._value"
            parts.append(value if shape is None else f"*_ravel({value})")
        source = "def written():\n    return (" + "".join(part + ", " for part in parts) + ")"
        exec(compile(source, "<fullflow-native-written>", "exec"), namespace)
        return namespace["written"]

    def run(self):
        """True when served; None when the variant does not apply to this call only."""
        try:
            self.input[:] = self.gather()
        except _Skip:
            return None
        except (_Stale, TypeError, ValueError, KeyError, AttributeError):
            return False
        self.evaluate()
        if self.output[self.guard] != 1.0:
            return False
        self.scatter(self.output.tolist())
        self.uses += 1
        return True

    def failing(self) -> set:
        """Indices of the traced components whose guards fail at the current inputs."""
        stale = {owner for (state, slot, value), owner in self.fixed
                 if not (value.same(getattr(state, slot)) if type(value) is _Structure
                         else getattr(state, slot) is value or getattr(state, slot) == value)}
        if stale or not self._conditions:
            return stale
        try:
            self.input[:] = self.gather()
        except (_Stale, TypeError, ValueError, KeyError, AttributeError):
            return set()
        if self._condition_function is None:
            self._condition_function = nv._ca.Function(
                "conditions", [self._x], [nv._ca.vertcat(*[nv._ca.if_else(c, 1.0, 0.0) for c in self._conditions])])
        held = np.asarray(self._condition_function(self.input)).ravel()
        return {self.owners[k] for k in np.flatnonzero(held != 1.0)}

    def values(self) -> list:
        """Outputs at the current inputs, or None if the variant does not apply."""
        try:
            self.input[:] = self.gather()
        except (_Stale, TypeError, ValueError, KeyError, AttributeError):
            return None
        self.evaluate()
        if self.output[self.guard] != 1.0:
            return None
        out = self.output
        return [out[offset:offset + size].copy() for _, offset, size, _ in self.layout]

    def flat_values(self):
        """All outputs at the current inputs as one vector, or None if the variant does not apply."""
        try:
            self.input[:] = self.gather()
        except (_Stale, TypeError, ValueError, KeyError, AttributeError):
            return None
        self.evaluate()
        if self.output[self.guard] != 1.0:
            return None
        return self.output[:self.guard].copy()


def trace_block(components):
    """Variant for ``components`` at the current point; GraphBreak if any part has no native form."""
    with nv.suspended():
        return _trace_block(components)


def _trace_block(components):
    if not nv._load():
        raise nv.GraphBreak("casadi could not be imported")
    for component in components:
        if _custom_attribute_access(component):
            raise nv.GraphBreak("defines custom attribute access")
    leaves = _Leaves()
    writes = nv.Writes(leaves.attribute, leaves.state)
    members = nv._whole_array_members(())
    snapshots = [(component, _container_snapshot(component)) for component in components]
    nv.Tracer.budget[0] = _TRACE_BUDGET
    owners = []
    with nv.tracing(leaves.state, members, writes, leaves.rate):
        try:
            for index, component in enumerate(components):
                start = len(nv.Tracer.guards)
                nv.Tracer.guard_cap[0] = start + _GUARD_LIMIT
                leaves.current = index
                if _plain_map(component):
                    _trace_map(component)
                else:
                    component.evaluate_states()
                if len(nv.Tracer.guards) - start > _GUARD_LIMIT:
                    raise nv.GraphBreak(f"more than {_GUARD_LIMIT} branch conditions")
                owners.extend([index] * (len(nv.Tracer.guards) - start))
        except nv.GraphBreak as error:
            if str(error) == "too many branch conditions":
                raise nv.GraphBreak(f"more than {_GUARD_LIMIT} branch conditions") from None
            raise
        except RecursionError:
            raise nv.GraphBreak("recursion while tracing")
        except Exception as error:
            raise nv.GraphBreak(f"{type(error).__name__} while tracing")
        finally:
            nv.Tracer.guard_cap[0] = 1 << 30
        guards = list(nv.Tracer.guards)
    operations = _TRACE_BUDGET - nv.Tracer.budget[0]
    for component, snapshot in snapshots:
        reason = _container_changed(component, snapshot)
        if reason is not None:
            raise nv.GraphBreak(reason)
    if leaves.keys() & set(writes.entries):
        raise nv.GraphBreak("reads a value before assigning it")
    if not writes.entries:
        raise nv.GraphBreak("assigns nothing")
    entries = list(writes.entries.values())
    # Traced values must reproduce the Python results held at this point.
    for entry, value in entries:
        if type(value) is nv.Constant:
            if _output_value(entry) is not value.value:
                raise nv.GraphBreak("traced value differs from the Python path")
            continue
        concrete = value.v if type(value) is nv.Tracer else value
        if isinstance(value, np.ndarray):
            concrete = np.array([item.v if type(item) is nv.Tracer else item for item in value.flat], dtype=float)
        try:
            current = _flat(_output_value(entry))
        except (TypeError, ValueError):
            raise nv.GraphBreak("assigns a non-numeric value") from None
        if current.shape != np.shape(np.ravel(concrete)) or not np.allclose(
                np.ravel(concrete), current, rtol=_ROUNDING, atol=_ROUNDING, equal_nan=True):
            raise nv.GraphBreak("traced value differs from the Python path")
    variant = Variant(leaves, entries, guards, owners)
    variant.operations = operations
    _perturbation_check(components, variant, leaves)
    return variant


def _perturbation_check(components, variant, leaves):
    """Compare native and Python outputs at a nearby point; catches values that escaped the trace."""
    if not variant.leaf_count:
        return
    base = variant.gather()
    rng = np.random.default_rng(len(base))
    signs = rng.choice((-1.0, 1.0), size=len(base))
    k = 0
    for kind, _, _, symbols, _ in leaves.entries:
        if kind.startswith("path") or kind == "rate":
            # Items inside containers are read in place and derivative terms come from
            # the rate context; they keep their values here.
            signs[k:k + len(symbols)] = 0.0
        k += len(symbols)
    saved_outputs = [(entry, _output_value(entry)) for entry, _, _, _ in variant.layout]
    saved_outputs += [(entry, _output_value(entry)) for entry, _ in variant.constants]
    saved_inputs = [(kind, owner, name, owner.__dict__[name] if kind == "attribute" else getattr(owner, name))
                    for kind, owner, name, _, _ in leaves.entries
                    if not kind.startswith("path") and kind != "rate"]

    def set_inputs(values):
        k = 0
        for kind, owner, name, symbols, shape in leaves.entries:
            if kind.startswith("path") or kind == "rate":
                pass
            elif kind == "attribute":
                owner.__dict__[name] = float(values[k])
            elif kind == "array":
                setattr(owner, name, np.array(values[k:k + len(symbols)], dtype=float).reshape(shape))
            else:
                setattr(owner, name, float(values[k]))
            k += len(symbols)

    def restore():
        for kind, owner, name, value in saved_inputs:
            if kind == "attribute":
                owner.__dict__[name] = value
            else:
                setattr(owner, name, value)
        for (kind, owner, name), value in saved_outputs:
            if kind == "attribute":
                owner.__dict__[name] = value
            else:
                owner._value = value

    try:
        scale = _PERTURBATION
        for _ in range(3):
            point = [x + s * scale * (abs(x) + 1e-3) for x, s in zip(base, signs)]
            set_inputs(point)
            native = variant.values()
            if native is None:
                scale *= 0.1
                continue
            try:
                for component in components:
                    component.evaluate_states()
            except Exception:
                return
            if any(_output_value(entry) is not value for entry, value in variant.constants):
                raise nv.GraphBreak("a flag escaped the trace")
            for ((entry, _, _, _), mine) in zip(variant.layout, native):
                try:
                    python = _flat(_output_value(entry))
                except (TypeError, ValueError):
                    raise nv.GraphBreak("assigns a non-numeric value at a nearby point") from None
                if python.shape != mine.shape or not _agree(mine, python, _PERTURBED_TOLERANCE):
                    raise nv.GraphBreak("a value escaped the trace")
            return
    finally:
        restore()


class _Segment:
    """Consecutive components with their native variants; Python once ``disabled`` is set."""

    def __init__(self, components, variant=None, reason=None):
        self.components = tuple(components)
        self.calls = tuple(component.evaluate_states for component in self.components)
        self.variants = [variant] if variant is not None else []
        self.disabled = reason if variant is None else None
        self.misses = 0
        self.count = 0
        self.retraces = []

    def run(self) -> bool:
        self.count += 1
        skipped = False
        if self.disabled is None:
            variants = self.variants
            for k, variant in enumerate(variants):
                served = variant.run()
                if served:
                    if k:
                        variants.insert(0, variants.pop(k))
                    return True
                if served is None:
                    skipped = True
                    break
            if not skipped:
                self.misses += 1
        for call in self.calls:
            call()
        return skipped or self.disabled is not None


def _segment(components):
    try:
        return _Segment(components, trace_block(components))
    except nv.GraphBreak as error:
        return _Segment(components, reason=f"retrace failed: {error}")


class NativeBlock:
    """Consecutive components evaluated by native segments, with Python fallback.

    A segment whose guards stop holding gets a new variant traced at that point. When
    a segment reaches the variant limit it is split around the components whose
    guards failed; a single component at the limit runs in Python from then on.
    """

    def __init__(self, components, variant):
        self.components = tuple(components)
        self.calls = tuple(component.evaluate_states for component in self.components)
        self.segments = [_Segment(self.components, variant)]
        # Derived-kernel groups whose leaves the block writes; later segments must not read them stale.
        self.dirty_groups = ()

    def __call__(self):
        groups = self.dirty_groups
        for segment in tuple(self.segments):
            if not segment.run():
                self._adapt(segment)
            for group in groups:
                group.dirty = True
        return None

    def _adapt(self, segment):
        failing = segment.variants[0].failing() if segment.variants else set()
        split = len(segment.components) > 1 and failing and len(failing) < len(segment.components)
        segment.retraces = [count for count in segment.retraces if segment.count - count < _RETRACE_WINDOW]
        if not split and len(segment.retraces) < _RETRACE_LIMIT:
            try:
                segment.variants.insert(0, trace_block(segment.components))
            except nv.GraphBreak as error:
                segment.disabled = f"retrace failed: {error}"
                return
            del segment.variants[_VARIANT_LIMIT:]
            segment.retraces.append(segment.count)
            return
        for variant in segment.variants[1:]:
            failing |= variant.failing()
        if len(segment.components) == 1 or not failing:
            segment.disabled = "guards change too often"
            return
        parts, run = [], []
        for index, component in enumerate(segment.components):
            if index in failing:
                if run:
                    parts.append(_segment(run))
                    run = []
                parts.append(_segment([component]))
            else:
                run.append(component)
        if run:
            parts.append(_segment(run))
        position = self.segments.index(segment)
        self.segments[position:position + 1] = parts

    @property
    def variants(self):
        return [variant for segment in self.segments for variant in segment.variants]

    @property
    def disabled(self):
        reasons = {segment.disabled for segment in self.segments}
        return None if None in reasons else "; ".join(sorted(reasons))

    @property
    def misses(self) -> int:
        return sum(segment.misses for segment in self.segments)

    @property
    def native_components(self):
        return [c for segment in self.segments if segment.disabled is None for c in segment.components]

    @property
    def python_segments(self):
        return [segment for segment in self.segments if segment.disabled is not None]

    def disable(self, reason):
        for segment in self.segments:
            if segment.disabled is None:
                segment.disabled = reason

    def mismatch(self) -> bool:
        """Disable every segment whose native outputs disagree with the outputs Python just wrote."""
        found = False
        for segment in self.segments:
            if segment.disabled is None and _segment_mismatch(segment):
                segment.disabled = "native outputs differ from the Python path"
                found = True
        return found

    @property
    def instructions(self) -> int:
        return sum(variant.instructions for variant in self.variants)

    def __deepcopy__(self, memo):
        return None

    def __reduce__(self):
        return (nv._none, ())


def _segment_mismatch(segment) -> bool:
    for variant in segment.variants:
        native = variant.flat_values()
        if native is None:
            continue
        if any(_output_value(entry) is not value for entry, value in variant.constants):
            return True
        try:
            python = np.array(variant.written(), dtype=float)
        except (TypeError, ValueError, KeyError, AttributeError):
            return True
        return python.shape != native.shape or not _agree(native, python, _VERIFY_TOLERANCE)
    return False


_MAP_INTERPOLANTS: dict = {}


def _plain_map(component) -> bool:
    from fullflow.System.Components.Maps import Map

    return isinstance(component, Map) and type(component).evaluate_states is Map.evaluate_states


def _trace_map(component):
    """Map evaluation as linear interpolants of its grid, with the input checks of the Python path."""
    ca = nv._ca
    inputs = component.inputs.value
    extrapolate = component.extrapolate.value
    symbols, concrete = [], []
    for name, lower, upper, logarithmic in component._point_metadata:
        value = inputs[name].value
        if type(value) is not nv.Tracer:
            value = nv.Tracer(float(value), ca.SX(float(value)))
        if not math.isfinite(value.v):
            raise nv.GraphBreak("map input is not finite")
        nv.Tracer.guards.append(("isfinite", value.s, True))
        if not extrapolate:
            if value.v < lower or value.v > upper:
                raise nv.GraphBreak("map input outside its range")
            nv.Tracer.guards.append(("ge", value.s - lower, True))
            nv.Tracer.guards.append(("le", value.s - upper, True))
        if logarithmic:
            if value.v <= 0.0:
                raise nv.GraphBreak("log-spaced map input is not positive")
            nv.Tracer.guards.append(("gt", value.s, True))
            value = nv.Tracer(float(np.log(value.v)), ca.log(value.s))
        symbols.append(value.s)
        concrete.append(value.v)
    grids = [np.asarray(component.axis_interpolation_values[name], dtype=float) for name in component.input_names]
    if any(grid.size < 2 for grid in grids):
        raise nv.GraphBreak("map axis with fewer than two points")
    values = np.asarray(component._combined_interpolator.values, dtype=float)
    results = component._interpolate(tuple(concrete))
    point = ca.vertcat(*symbols)
    for k, output_name in enumerate(component._combined_output_names):
        table = values[..., k]
        key = (id(component), k, table.tobytes())
        function = _MAP_INTERPOLANTS.get(key)
        if function is None:
            function = _MAP_INTERPOLANTS[key] = ca.interpolant(
                "map", "linear", [list(grid) for grid in grids], table.ravel(order="F"))
        getattr(component, output_name).value = nv.Tracer(float(results[k]), function(point))


def _event_component(component) -> bool:
    from fullflow.System.Components.Sequence import Sequence
    from fullflow.System.Components.Sensor import Sensor
    from fullflow.System.Components.Lookup import Lookup

    return isinstance(component, (Sequence, Sensor, Lookup))


def build_blocks(runs):
    """NativeBlocks for runs of consecutive schedule components; reasons for those left in Python."""
    blocks, breaks = [], {}
    if not nv._load():
        return blocks, {"casadi could not be imported": 1}
    for run in runs:
        traceable = []
        for component in run:
            try:
                if _event_component(component):
                    raise nv.GraphBreak("Sequence, Sensor and Lookup evaluate in Python")
                variant = trace_block([component])
            except nv.GraphBreak as error:
                reason = str(error)
                breaks.setdefault(reason, []).append(component)
                if traceable:
                    blocks.append(traceable)
                traceable = []
                continue
            traceable.append((component, variant))
        if traceable:
            blocks.append(traceable)
    out = []
    for group in blocks:
        components = [component for component, _ in group]
        if len(group) == 1:
            out.append(NativeBlock(components, group[0][1]))
            continue
        try:
            out.append(NativeBlock(components, trace_block(components)))
        except nv.GraphBreak:
            out.extend(NativeBlock([component], variant) for component, variant in group)
    return out, breaks


def worthwhile(block) -> bool:
    """Deterministic cost model (microseconds, fitted to measured calls): Python pays per
    State read or written, per traced operation and per kernel instruction it stands for;
    a native call pays a fixed cost (with its dispatch), a cost per value gathered or
    scattered, and a cost per instruction."""
    variant = block.segments[0].variants[0]
    values = variant.leaf_count + len(variant.layout)
    python = 0.15 + 0.1 * values + 0.05 * variant.operations + 0.03 * variant.instructions
    native = 0.8 + 0.03 * values + 0.002 * variant.instructions
    return native < python
