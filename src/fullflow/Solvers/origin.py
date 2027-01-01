"""Which error of the model's own code a solve met, and where it was raised.

A solve that tries a step again and again ends with an error of its own. What
the model's code raised first is what its author has to change, so the message
begins with that, and with the line that raised it.
"""

from __future__ import annotations

import os
import sys
import sysconfig
import traceback

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LIBRARIES = tuple(path for path in {sysconfig.get_paths().get(name) for name in ("stdlib", "platstdlib", "purelib",
                                                                                    "platlib")} if path)


_LOOKUP = os.path.join("Components", "Lookup.py")


def _ours(filename: str) -> bool:
    return filename.startswith(_HERE) or filename.startswith("<fullflow")


def _library(filename: str) -> bool:
    return filename.startswith(_LIBRARIES) or filename.startswith("<frozen")


def _chain(error):
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        yield error
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)


def raised_by_model(error) -> tuple | None:
    """(the error, the frame that raised it) of the model's own code in the chain of ``error``, or None.

    The model's own code is a file of its author's, or a package that a Lookup called: what
    FullFlow itself calls in NumPy or SciPy is not. Of the deepest error of the chain that such code
    raised, the line is the last one of the author's files, or else the last one in the package.
    """
    found = None
    for item in _chain(error):
        frames = traceback.extract_tb(item.__traceback__)
        for index, frame in enumerate(frames):
            if _ours(frame.filename):
                continue
            caller = frames[index - 1].filename if index else ""
            if _library(frame.filename) and not caller.endswith(_LOOKUP):
                continue
            rest = [other for other in frames[index:] if not _ours(other.filename)]
            own = [other for other in rest if not _library(other.filename)]
            found = (item, (own or rest)[-1])
            break
    return found


def first_lines(found) -> str:
    """The error and its line, as the first lines of a message."""
    error, frame = found
    text = f"{type(error).__name__}: {error}".rstrip()
    line = f'  File "{frame.filename}", line {frame.lineno}, in {frame.name}'
    if frame.line:
        line += f"\n    {frame.line.strip()}"
    return f"{text}\n{line}"


def at_once(error, where: str) -> None:
    """Mark ``error``, raised by the model's own code, as one that no shorter step can mend."""
    error._fullflow_at_once = True
    if sys.version_info >= (3, 11):
        error.add_note(f"FullFlow: raised {where}. A shorter step would not help, so the solve stopped here.")


def marked(error):
    """The error of the chain of ``error`` that ``at_once`` marked, or None."""
    return next((item for item in _chain(error) if getattr(item, "_fullflow_at_once", False)), None)
