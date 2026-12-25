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
import re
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

# How long a process's word that it is making some code holds without being said again. The
# one that makes the code says it again between the pieces of that work; an older word was
# left by a process that ended before it was done. A word from further ahead than the clocks
# of two computers differ by counts as left behind too.
_CLAIMED = 20.0
_AHEAD = 5.0

_MARK = b"fullflow code 1\n"
_DIGEST = 32
_pruned = False
# The bytes this process saved since it last looked at how much the folder holds.
_since = 0
# How many programs this process loaded from the folder and saved to it.
loaded = 0
saved = 0


def folder():
    """Where code is kept, or None when nothing is kept."""
    global _started
    if FOLDER is False or LIMIT <= 0:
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
    try:
        return where is not None and (where / key[:2] / key).is_file()
    except OSError:
        # A folder that may not be looked into holds nothing for this process.
        return False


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
        handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            os.write(handle, _me().encode())
        finally:
            os.close(handle)
        _mine.add(key)
        return True
    except FileExistsError:
        try:
            age = time.time() - path.stat().st_mtime
            if -_AHEAD <= age <= _CLAIMED and _at_work(path, key):
                return False
            # Left by a process that ended: this one takes it over.
            path.write_text(_me())
        except OSError:
            pass
        _mine.add(key)
        return True
    except OSError:
        # Nothing can be written here, so nothing is to be gained by waiting for another.
        return True


def renew(key):
    """Say again what ``claim`` said: the code is still being made."""
    where = folder()
    if where is None:
        return
    try:
        os.utime(where / "claims" / key)
    except OSError:
        pass


def release(key):
    """Take back what ``claim`` said."""
    _mine.discard(key)
    where = folder()
    if where is None:
        return
    try:
        (where / "claims" / key).unlink()
    except OSError:
        pass


# The claims this process holds.
_mine = set()


def _me():
    """This process, as a claim names it: its number, its computer and, where the system tells, when it began."""
    return f"{os.getpid()} {_computer()} {_began(os.getpid())}".rstrip()


def _computer():
    global _host
    if _host is None:
        try:
            import socket

            _host = socket.gethostname().replace(" ", "_") or "?"
        except Exception:
            _host = "?"
    return _host


_host = None


def _status(number):
    """(the state, when it began) of the process ``number`` as Linux tells it, or None."""
    try:
        with open(f"/proc/{number}/stat", "rb") as file:
            text = file.read().decode("ascii", "replace")
    except OSError:
        return None
    # The name of the program stands in brackets and may hold anything; the rest are plain words.
    words = text[text.rfind(")") + 1:].split()
    if len(words) < 20:
        return None
    return words[0], words[19]


def _began(number) -> str:
    """When the process ``number`` began, as far as the system tells; the same for as long as it runs."""
    found = _status(number)
    return found[1] if found is not None else ""


def _at_work(path, key) -> bool:
    """Whether the process that wrote the claim at ``path`` may still be at work.

    Only a process of this computer can be looked for. One that is gone, as a
    worker that was ended in the middle of a build is, left the claim behind,
    and so did an earlier process that had the number this one has now.
    """
    try:
        words = path.read_text().split()
        number = int(words[0])
    except (OSError, ValueError, IndexError):
        # Written this moment, or by something else: its age decides.
        return True
    if len(words) < 2 or words[1] != _computer():
        return True
    if number == os.getpid():
        return key in _mine
    if not running(number):
        return False
    # Another process may have that number by now.
    return len(words) < 3 or words[2] == _began(number)


def running(number) -> bool:
    """Whether a process with the number ``number`` runs on this computer; True where that cannot be told."""
    if number <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.OpenProcess.restype = wintypes.HANDLE
            kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
            kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
            kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
            # PROCESS_QUERY_LIMITED_INFORMATION
            handle = kernel.OpenProcess(0x1000, False, number)
            if not handle:
                # 87: no such process. Anything else, as a process that may not be asked about, runs.
                return ctypes.get_last_error() != 87
            try:
                code = wintypes.DWORD()
                if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return True
                # STILL_ACTIVE
                return code.value == 259
            finally:
                kernel.CloseHandle(handle)
        except Exception:
            return True
    try:
        os.kill(number, 0)
    except ProcessLookupError:
        return False
    except OSError:
        # It is there and belongs to someone else.
        return True
    # One that has ended and waits for its parent to take note of it runs no more.
    found = _status(number)
    return found is None or found[0] != "Z"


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


def save(key, code) -> bool:
    """Keep ``code`` as ``key``; whether it is kept. Failing to is not an error."""
    global saved
    where = folder()
    if where is None or not code:
        return False
    if len(code) > LIMIT:
        # More than the folder may hold.
        _prune(where)
        return False
    directory = where / key[:2]
    temporary = None
    kept = False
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
        kept = True
    except OSError:
        pass
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass
    _prune(where, len(code) if kept else 0, directory / key)
    return kept


def note(key):
    """What ``keep_note`` kept under ``key``: a dictionary, or None.

    The file may be anything: cut short, another tool's, or a note of another make
    under the same name. Whoever reads a note takes from it only what is of the kind
    it expects, and does without the rest.
    """
    where = folder()
    if where is None:
        return None
    path = where / "notes" / key
    try:
        found = json.loads(path.read_text())
    except (OSError, ValueError, RecursionError):
        return None
    try:
        # Read is used: the notes go with the code, the ones used longest ago first.
        os.utime(path)
    except OSError:
        pass
    return found if isinstance(found, dict) else None


def number(record, name):
    """``record[name]`` where it is a number that is finite and not negative; None otherwise."""
    value = record.get(name)
    if type(value) not in (int, float) or not 0.0 <= value < math.inf:
        return None
    try:
        return float(value)
    except OverflowError:
        # A whole number of more digits than a float holds.
        return None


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


def forget_note(key):
    """Remove the note kept under ``key``, if there is one."""
    where = folder()
    if where is None:
        return
    try:
        (where / "notes" / key).unlink()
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


_HEX = frozenset("0123456789abcdef")
# The name of a file while it is written; see ``save`` and ``keep_note``.
_HALF = re.compile(r"\.new-[a-z0-9_]{8}\Z")
# How long a file that was being written, or a word that some code is being made, may lie
# untouched before it counts as left behind by a process that ended, in seconds.
_LEFT = 3600.0


def _code_named(name) -> bool:
    """Whether ``name`` is one that kept code is given: 64 letters of 0-9a-f."""
    return len(name) == 64 and _HEX.issuperset(name)


def _note_named(name) -> bool:
    """Whether ``name`` is one that a note is given: 40 to 64 such letters, and a word after a dash or none."""
    head, _, word = name.partition("-")
    return 40 <= len(head) <= 64 and _HEX.issuperset(head) and (word.isalpha() if word else "-" not in name)


def _listed(directory):
    """What the folder ``directory`` itself holds: nothing where it is a link, or cannot be read."""
    try:
        if os.path.islink(directory) or not os.path.isdir(directory):
            return []
        with os.scandir(directory) as entries:
            return list(entries)
    except OSError:
        return []


def _prune(where, added=0, newest=None):
    """Remove the files used longest ago when the folder is over its limit.

    The folder is looked at with the first file a process saves, and again
    whenever the process has saved an eighth of the limit since: a study over
    many models in one process stays near the limit too. Only what FullFlow
    put there is counted and removed: kept code, by its name, in the folders
    named by its first two letters, and the notes. Whatever else the folder
    holds is left as it is. The file ``newest``, the one just saved, stays.
    """
    global _pruned, _since
    _since += added
    if _pruned and _since < LIMIT // 8:
        return
    _pruned, _since = True, 0
    now = time.time()
    files = []
    try:
        # The folder itself may be a link to where the code is kept; nothing inside it is followed.
        top = os.path.realpath(where)
    except OSError:
        return
    for directory in _listed(top):
        kind = directory.name
        if kind not in ("notes", "claims") and not (len(kind) == 2 and _HEX.issuperset(kind)):
            continue
        for entry in _listed(directory.path):
            try:
                if not entry.is_file(follow_symlinks=False):
                    continue
                status = entry.stat(follow_symlinks=False)
            except OSError:
                # Another process removed it meanwhile.
                continue
            if kind == "claims" or entry.name.startswith(".new-"):
                # A word that code is being made, or a file half written: left behind by a
                # process that ended once nothing has touched it for this long.
                left = _code_named(entry.name) if kind == "claims" else _HALF.match(entry.name) is not None
                if left and now - status.st_mtime > _LEFT:
                    _unlink(entry.path)
                continue
            if not (_note_named(entry.name) if kind == "notes" else _code_named(entry.name)):
                continue
            files.append((status.st_mtime_ns, status.st_size, entry.path, kind == "notes"))
    total = sum(size for _, size, _, _ in files)
    if total <= LIMIT:
        return
    newest = None if newest is None else os.path.join(top, os.path.relpath(str(newest), str(where)))
    for _, size, path, note in sorted(files):
        if path == newest:
            continue
        if not _written_here(path, note):
            # A file of someone else's under a name like FullFlow's: it stays, and counts no more.
            total -= size
            continue
        # Gone already, or one that may not be removed: either way it is no reason to remove
        # more of the others.
        _unlink(path)
        total -= size
        if total <= LIMIT // 2:
            break


def _written_here(path, note) -> bool:
    """Whether the file ``path`` begins as kept code does, or as a note does: only such a file is removed."""
    try:
        with open(path, "rb") as file:
            start = file.read(len(_MARK))
    except OSError:
        # It cannot be read: whether it can be removed is for the system to say.
        return True
    return start[:1] == b"{" if note else start == _MARK


def _unlink(path) -> None:
    try:
        os.unlink(path)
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
