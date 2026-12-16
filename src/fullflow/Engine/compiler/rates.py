"""What compiled code needs to know about ``quantity.derivative``."""

from __future__ import annotations

import weakref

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
    if not context.trial:
        return ("other",)
    if key in context.hold:
        return ("held",)
    if key not in context.history:
        return ("other",)
    return ("difference",)


class RateView:
    """Attributes for the reader: ``case_<id>``, ``history_<id>``, ``known_<id>`` and ``h``."""

    _holds_no_states = True

    def __init__(self, context):
        self._context = weakref.ref(context)

    def __getattr__(self, name):
        context = self._context()
        if context is None or name.startswith("__"):
            raise AttributeError(name)
        if name == "h":
            return context.h
        kind, _, key = name.partition("_")
        if kind == "case":
            return rate_case(context, int(key))
        if kind == "history":
            return context.history[int(key)]
        if kind == "known":
            return context.known[int(key)]
        raise AttributeError(name)
