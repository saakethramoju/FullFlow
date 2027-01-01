"""Where the math routines lie that Python itself calls.

Code that is made for a model and the evaluator both give the numbers of
Python. A power or a sine is worked out by a routine of the C library, and two
copies of that library need not round the last digit alike. So both call the
routine at the address found here, which is the one that Python calls.
"""

from __future__ import annotations

import ctypes
import math
from functools import lru_cache

_addresses = {}
_loaded = []


@lru_cache(maxsize=2)
def numpy_zero_ties(function):
    """Bits 0 and 1 select the first operand on a tie when it is +0.0 and -0.0, respectively."""
    # The sign chosen by NumPy's scalar loop depends on how NumPy was built.
    positive = math.copysign(1.0, function(0.0, -0.0)) > 0.0
    negative = math.copysign(1.0, function(-0.0, 0.0)) < 0.0
    return int(positive) + 2 * int(negative)


def _libraries():
    """The C libraries that hold the math routines Python itself calls, each loaded when the ones before lack a name."""
    import sys

    yield from _loaded
    for place in range(len(_loaded), 2):
        if sys.platform == "win32":
            name = ("ucrtbase", "msvcrt")[place]
        elif place == 0:
            # The program itself, which was linked with the library.
            name = None
        else:
            from ctypes.util import find_library

            name = find_library("m")
        try:
            _loaded.append(ctypes.CDLL(name))
        except (OSError, TypeError):
            _loaded.append(None)
        yield _loaded[-1]


def math_address(name):
    """Address of the C library's ``name`` for numbers, or None."""
    if name not in _addresses:
        address = None
        for library in _libraries():
            try:
                address = ctypes.cast(getattr(library, name), ctypes.c_void_p).value
            except (AttributeError, TypeError):
                continue
            if address:
                break
        _addresses[name] = address or None
    return _addresses[name]
