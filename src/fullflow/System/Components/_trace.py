"""Instance checks against ``Trace`` without importing the module that has it."""

import sys


class _TraceCheck(type):
    def __instancecheck__(cls, value):
        # A Trace exists only once its module is imported.
        kind = getattr(sys.modules.get("fullflow.plotting.traces"), "Trace", None)
        return kind is not None and isinstance(value, kind)


class TraceType(metaclass=_TraceCheck):
    """Matches every ``Trace``."""
