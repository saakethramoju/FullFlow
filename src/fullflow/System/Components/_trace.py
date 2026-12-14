"""Instance checks against ``fullplot.Trace`` without importing FullPlot."""

import sys


class _TraceCheck(type):
    def __instancecheck__(cls, value):
        module = sys.modules.get("fullplot")
        return module is not None and isinstance(value, module.Trace)


class TraceType(metaclass=_TraceCheck):
    """Matches ``fullplot.Trace`` instances; a Trace exists only once FullPlot is imported."""
