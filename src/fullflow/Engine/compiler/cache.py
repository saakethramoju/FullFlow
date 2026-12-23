"""Machine code kept between runs.

Compiling a program takes far longer than loading it. Finished code is kept in
one folder, ``fullflow_cache`` in the directory Python was started from, under
a name made from everything that decides it: the program's text, the compiler
and the processor. A folder that is missing, damaged or cannot be written only
means the code is compiled again.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np

# Tests point this at a folder of their own. False keeps no code between runs.
FOLDER = None
# The folder's name, in the directory Python was started from.
NAME = "fullflow_cache"
# What the folder says about itself, so that it is found, left out of version control
# and backups, and deleted without worry.
_NOTES = {
    "README.txt": "Compiled code that FullFlow keeps between runs, so that a model is compiled once.\n"
                  "It is safe to delete this folder at any time; it is made again when needed.\n",
    ".gitignore": "*\n",
    "CACHEDIR.TAG": "Signature: 8a477f597d28d172789f06886806bc55\n"
                    "# This folder holds compiled code that FullFlow can make again.\n",
}
_started = None
# The most the folder may hold. Past it, the files used longest ago are removed.
LIMIT = 256 * 1024 * 1024

# How long a process's word that it is making some code holds. An older one was left by a
# process that ended before it was done.
_CLAIMED = 120.0

_MARK = b"fullflow code 1\n"
_DIGEST = 32
_pruned = False
# How many programs this process loaded from the folder and saved to it.
loaded = 0
saved = 0


def folder():
    """Where code is kept, or None when nothing is kept."""
    global _started
    if FOLDER is False:
        return None
    if FOLDER is not None:
        return Path(FOLDER)
    if _started is None:
        # Where Python was when code was first asked for: a script that moves on keeps one folder.
        try:
            _started = Path.cwd() / NAME
        except OSError:
            return None
    return _started


def name(text, machine):
    """The file name for the program ``text`` compiled for ``machine``."""
    digest = hashlib.sha256()
    digest.update(_MARK)
    digest.update(machine.encode())
    digest.update(b"\n")
    digest.update(text.encode())
    return digest.hexdigest()


def _seal(key, code):
    """What a file holds ahead of its code: a digest of the name it is kept under and of the code.

    A file that is whole but lies under another file's name, as after a sync or a
    restore, is then not taken for that one's code.
    """
    return hashlib.sha256(key.encode() + b"\n" + code).digest()


def _begin(where):
    """Make the folder ``where``, with what it says about itself, if it is not there."""
    if not where.is_dir():
        where.mkdir(parents=True, exist_ok=True)
        for name, words in _NOTES.items():
            (where / name).write_text(words)


def has(key):
    """Whether code is saved as ``key``."""
    where = folder()
    return where is not None and (where / key[:2] / key).is_file()


def claim(key):
    """Say that this process is making the code ``key``. False when another said so not long ago.

    Several processes of one study come to want the same code at the same time. One
    of them makes it, and the others take it from the folder when it is there.
    """
    where = folder()
    if where is None:
        return True
    path = where / "claims" / key
    try:
        _begin(where)
        path.parent.mkdir(exist_ok=True)
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        try:
            if time.time() - path.stat().st_mtime <= _CLAIMED:
                return False
            # Left by a process that ended: this one takes it over.
            os.utime(path)
        except OSError:
            pass
        return True
    except OSError:
        # Nothing can be written here, so nothing is to be gained by waiting for another.
        return True


def release(key):
    """Take back what ``claim`` said."""
    where = folder()
    if where is None:
        return
    try:
        (where / "claims" / key).unlink()
    except OSError:
        pass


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
    if data[:len(_MARK)] != _MARK or not code or _seal(key, code) != data[len(_MARK):start]:
        # Cut short, changed on disk or another file's: compile again and write it anew.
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
        _begin(where)
        directory.mkdir(exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=directory, prefix=".new-")
        with os.fdopen(handle, "wb") as file:
            file.write(_MARK)
            file.write(_seal(key, code))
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


def note(key):
    """What ``keep_note`` kept under ``key``: a dictionary, or None.

    The file may be anything: cut short, another tool's, or a note of another make
    under the same name. Whoever reads a note takes from it only what is of the kind
    it expects, and does without the rest.
    """
    where = folder()
    if where is None:
        return None
    try:
        found = json.loads((where / "notes" / key).read_text())
    except (OSError, ValueError, RecursionError):
        return None
    return found if isinstance(found, dict) else None


def number(record, name):
    """``record[name]`` where it is a number that is finite and not negative; None otherwise."""
    value = record.get(name)
    if type(value) not in (int, float) or not 0.0 <= value < math.inf:
        return None
    return float(value)


def keep_note(key, record):
    """Keep the small dictionary ``record`` under ``key``. Failing to is not an error."""
    where = folder()
    if where is None:
        return
    directory = where / "notes"
    temporary = None
    try:
        _begin(where)
        directory.mkdir(exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=directory, prefix=".new-")
        with os.fdopen(handle, "w") as file:
            json.dump(record, file)
        os.replace(temporary, directory / key)
        temporary = None
    except OSError:
        pass
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass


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
