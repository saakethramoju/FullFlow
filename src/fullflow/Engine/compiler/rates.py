"""What compiled code needs to know about ``quantity.derivative``."""

from __future__ import annotations

import weakref

import numpy as np

_views = weakref.WeakKeyDictionary()


def rate_view(context):
    view = _views.get(context)
    if view is None:
        view = _views[context] = RateView(context)
    return view


def rate_case(context, key):
    """Which formula ``context.rate`` uses for the derivative node with id ``key``."""
    from fullflow.Solvers.rates import _source_of

    node = next((node for node in context.nodes if id(node) == key), None)
    if node is None or node.context is not context or context.linear is not None:
        return ("other",)
    source = node.source
    if source is context.time:
        return ("value", 1.0)
    inner = _source_of(source)
    if inner is not None and inner.source is context.time:
        return ("value", 0.0)
    if context.mode == "steady":
        return ("zero",)
    item = context.direct.get(id(source))
    if item is not None:
        return ("zero",) if item.force_steady else ("direct", id(item))
    # A stored rate or a backward difference, chosen by ``mode_<id>`` when the code runs.
    return ("runtime",)


def rate_mode(context, key):
    """1.0 when the derivative ``key`` reads its stored rate, 0.0 for a backward difference.

    Raises AttributeError where Python must read it: the value it would give is not stored.
    """
    if context.trial:
        if key in context.hold and key in context.known:
            return 1.0
        if key not in context.hold and key in context.history and context.h:
            return 0.0
    elif context.solving and key in context.known:
        return 1.0
    raise AttributeError(f"mode_{key}")


def _node(context, key):
    return next((node for node in context.nodes if id(node) == key), None)


def accepted_case(context, key):
    """``rate_case`` once a step is accepted: rates read what the step stored."""
    from fullflow.Solvers.rates import _source_of

    node = next((node for node in context.nodes if id(node) == key), None)
    if node is None or node.context is not context or context.linear is not None:
        return ("other",)
    source = node.source
    if source is context.time:
        return ("value", 1.0)
    inner = _source_of(source)
    if inner is not None and inner.source is context.time:
        return ("value", 0.0)
    if context.mode == "steady":
        return ("zero",)
    item = context.direct.get(id(source))
    if item is not None:
        return ("zero",) if item.force_steady else ("direct", id(item))
    if key not in context.known:
        return ("other",)
    return ("held",)


class RateView:
    """Attributes for the reader: ``case_<id>``, ``history_<id>``, ``known_<id>`` and ``h``."""

    _holds_no_states = True

    def __init__(self, context):
        object.__setattr__(self, "_context", weakref.ref(context))

    def __setattr__(self, name, value):
        # Compiled code writes accepted histories and rates back through here.
        context = self._context()
        kind, _, key = name.partition("_")
        if context is None or kind not in ("history", "known"):
            raise AttributeError(name)
        key = int(key)
        if kind == "history" and context.over is not None and key in context.known and key in context.history:
            # Code read the start of a longer difference in this place (``__getattr__``). Given
            # back unchanged, it is not a history: the history stays what it is.
            start = context._start(key, context.history[key])
            if np.array_equal(np.asarray(value), np.asarray(start)):
                return
        getattr(context, kind)[key] = value

    def __getattr__(self, name):
        context = self._context()
        if context is None or name.startswith("__"):
            raise AttributeError(name)
        if name == "h":
            if context.h is None:
                return float("nan")
            # The time a difference is taken over, which ``long_step`` can make longer than the step.
            return context.h if context.over is None else context.over
        kind, _, key = name.partition("_")
        if kind == "case":
            return rate_case(context, int(key))
        if kind == "accepted":
            return accepted_case(context, int(key))
        if kind == "mode":
            return rate_mode(context, int(key))
        if kind in ("history", "known"):
            try:
                value = getattr(context, kind)[int(key)]
            except KeyError:
                pass
            else:
                if kind == "history" and context.over is not None and int(key) in context.known:
                    return context._start(int(key), value)
                return value
            node = _node(context, int(key))
            if node is None:
                raise AttributeError(name)
            # An unused input of the code: NaN of the quantity's shape.
            from fullflow.Solvers.rates import _current
            shape = np.shape(_current(node.source))
            return np.full(shape, np.nan) if shape else float("nan")
        raise AttributeError(name)
