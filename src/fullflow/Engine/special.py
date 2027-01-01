"""SciPy's own routines for its special functions, called where they lie.

``scipy.special`` gives a function of single numbers twice: as the function
that Python calls, and as a routine in C that other compiled code may call.
Code that is made or kept for a model calls the routine, which gives the very
number that the function gives in Python.
"""

from __future__ import annotations

from .scipy_parts import capsule_address, capsule_name

_SPECIAL = {}


def _is_special(function):
    """True for a function of ``scipy.special``."""
    try:
        from scipy import special
    except ImportError:
        return False
    return getattr(special, getattr(function, "__name__", ""), None) is function


def _special_address(name, count):
    """Address of SciPy's routine for special function ``name`` of ``count`` real numbers, or None."""
    key = (name, count)
    if key not in _SPECIAL:
        address = None
        try:
            from scipy.special import cython_special
            routines = cython_special.__pyx_capi__
        except (ImportError, AttributeError):
            routines = {}
        wanted = "double (" + "double, " * count + "int __pyx_skip_dispatch)"
        for candidate in [name] + [f"__pyx_fuse_{index}{name}" for index in range(8)]:
            capsule = routines.get(candidate)
            if capsule is not None and capsule_name(capsule).decode() == wanted:
                address = capsule_address(capsule)
                break
        _SPECIAL[key] = address
    return _SPECIAL[key]


is_special, address = _is_special, _special_address
