"""Machine code kept between runs.

Compiling a program takes far longer than loading it. Finished code is kept in
the user's cache folder under a name made from everything that decides it: the
program's text, the compiler and the processor. A folder that is missing,
damaged or cannot be written only means the code is compiled again.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

# Tests point this at a folder of their own. False keeps no code between runs.
FOLDER = None
# The most the folder may hold. Past it, the files used longest ago are removed.
LIMIT = 256 * 1024 * 1024

_MARK = b"fullflow code 1\n"
_DIGEST = 32
_pruned = False
# How many programs this process loaded from the folder and saved to it.
loaded = 0
saved = 0


def folder():
    """Where code is kept, or None when nothing is kept."""
    if FOLDER is False:
        return None
    if FOLDER is not None:
        return Path(FOLDER)
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
    elif sys.platform == "darwin":
        base = os.path.join(os.path.expanduser("~"), "Library", "Caches")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    if not base or not os.path.isabs(base):
        return None
    return Path(base) / "fullflow" / "code"


def name(text, machine):
    """The file name for the program ``text`` compiled for ``machine``."""
    digest = hashlib.sha256()
    digest.update(_MARK)
    digest.update(machine.encode())
    digest.update(b"\n")
    digest.update(text.encode())
    return digest.hexdigest()


def load(key):
    """The code saved as ``key``, or None."""
    global loaded
    where = folder()
    if where is None:
        return None
    path = where / key[:2] / key
    try:
        data = path.read_bytes()
    except OSError:
        return None
    start = len(_MARK) + _DIGEST
    code = data[start:]
    if data[:len(_MARK)] != _MARK or hashlib.sha256(code).digest() != data[len(_MARK):start] or not code:
        # Cut short or changed on disk: compile again and write it anew.
        try:
            path.unlink()
        except OSError:
            pass
        return None
    try:
        os.utime(path)
    except OSError:
        pass
    loaded += 1
    return code


def save(key, code):
    """Keep ``code`` as ``key``. Failing to is not an error."""
    global saved
    where = folder()
    if where is None or not code:
        return
    directory = where / key[:2]
    temporary = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=directory, prefix=".new-")
        with os.fdopen(handle, "wb") as file:
            file.write(_MARK)
            file.write(hashlib.sha256(code).digest())
            file.write(code)
        # Another process may write the same file; whole files replace each other.
        os.replace(temporary, directory / key)
        temporary = None
        saved += 1
    except OSError:
        pass
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass
    _prune(where)


def remove(key):
    """Stop keeping the code saved as ``key``."""
    where = folder()
    if where is None:
        return
    try:
        (where / key[:2] / key).unlink()
    except OSError:
        pass


def _prune(where):
    """Once per process, remove the files used longest ago when the folder is over its limit."""
    global _pruned
    if _pruned:
        return
    _pruned = True
    try:
        files = []
        for directory in where.iterdir():
            if not directory.is_dir():
                continue
            for path in directory.iterdir():
                status = path.stat()
                files.append((status.st_mtime, status.st_size, path))
        total = sum(size for _, size, _ in files)
        if total <= LIMIT:
            return
        for _, size, path in sorted(files):
            path.unlink()
            total -= size
            if total <= LIMIT // 2:
                break
    except OSError:
        pass


# ---- Whole programs ---------------------------------------------------------------------
# Code that is made only from numbers known before it is read can skip the reading
# too: its text is kept under a name made from those numbers.

def sources(paths):
    """A digest of the files ``paths``: the code that reads and the code that is read."""
    digest = hashlib.sha256()
    for path in sorted(str(path) for path in paths):
        digest.update(path.rsplit(os.sep, 1)[-1].encode())
        with open(path, "rb") as file:
            digest.update(file.read())
    return digest.hexdigest()


def pack(text, constants, links):
    """A program's text, the arrays it reads and the routines it calls, as bytes."""
    parts = [zlib.compress(text.encode(), 1)] + [np.ascontiguousarray(data, dtype=float).tobytes()
                                                 for data in constants]
    head = json.dumps({"links": list(links), "shapes": [list(data.shape) for data in constants],
                       "sizes": [len(part) for part in parts]}).encode()
    return struct.pack("<I", len(head)) + head + b"".join(parts)


def unpack(data):
    """(text, constants, links) from ``pack``; None when the bytes are not what it wrote."""
    try:
        (size,) = struct.unpack_from("<I", data)
        head = json.loads(data[4:4 + size])
        position = 4 + size
        parts = []
        for length in head["sizes"]:
            parts.append(data[position:position + length])
            position += length
        if position != len(data) or len(parts) != len(head["shapes"]) + 1:
            return None
        text = zlib.decompress(parts[0]).decode()
        constants = []
        for shape, part in zip(head["shapes"], parts[1:]):
            array = np.frombuffer(part, dtype=float).reshape(shape).copy()
            array.setflags(write=False)
            constants.append(array)
        return text, constants, [str(link) for link in head["links"]]
    except (ValueError, KeyError, TypeError, struct.error, zlib.error, UnicodeDecodeError):
        return None
