"""Tables that ``Map.from_function`` keeps, and what tells whether one still holds."""

from __future__ import annotations

from collections import namedtuple
from functools import _lru_cache_wrapper, lru_cache, partial
from importlib import metadata
from pathlib import Path
from types import (BuiltinFunctionType, CodeType, FunctionType, MappingProxyType, MemberDescriptorType,
                   MethodDescriptorType, MethodType, ModuleType, WrapperDescriptorType)
import glob
import hashlib
import json
import os
import re
import struct
import sys
import sysconfig
import tempfile
import warnings

import h5py
import numpy as np

from fullflow.Engine.workers import names_read
from fullflow.System.Network import Network
from fullflow.System.State import is_state_like

from .HDF5 import safe_group_name, writing
from .maps import MapGenerationError, _axes, _json_default, generate_map

_GROUP = "table"
# How far a Map is off between the points of the table, for each way that it is drawn.
_DIFFERENCES = {"linear": "differences", "smooth": "differences_smooth"}
# How many tables of one Map are kept: a function that is edited leaves its earlier ones behind.
_KEPT = 5
# The attribute that holds the digest of a table's numbers.
_CONTENTS = "contents"
_FIELDS = (MemberDescriptorType, type(namedtuple("_Pair", "a").a))
_PLAIN = frozenset((type(None), bool, int, float, complex, str, bytes, bytearray, range, slice, type(...), type(NotImplemented)))
_PLACES = tuple({os.path.normcase(Path(sysconfig.get_path(name)).resolve())
                 for name in ("stdlib", "platstdlib", "purelib", "platlib")})
# FullFlow's own folder. Where it is not installed, as a clone or an editable install, its files stand for it.
_OWN = Path(__file__).resolve().parents[1]
_CLASS_NOTES = {"__dict__", "__weakref__", "__doc__", "__module__", "__firstlineno__", "__static_attributes__",
                "__annotations__", "__annotate__", "__annotate_func__", "__annotations_cache__"}


def _comes_from(item, module) -> bool:
    """Whether a function or class is found in an installed module, under the name it gives itself."""
    if module is None or not _installed(module):
        return False
    for name in getattr(item, "__qualname__", item.__name__).split("."):
        module = getattr(module, name, None)
    return module is item


class _Unknown(Exception):
    """Something whose changes cannot be seen."""


def _installed(module) -> bool:
    """Whether a module comes with Python or was installed, so that its version stands for it."""
    if module is sys.modules.get("__main__"):
        # A tool that runs a script, or tests, is installed, and what it runs is not.
        return False
    file = getattr(module, "__file__", None)
    if file is None:
        return True
    path = Path(file).resolve()
    return _in_place(path) or _OWN in path.parents


def _in_place(path) -> bool:
    return os.path.normcase(path).startswith(_PLACES) or not {"site-packages", "dist-packages"}.isdisjoint(path.parts)


@lru_cache(maxsize=None)
def _own_files() -> str:
    """A digest of FullFlow's own files, which change in a clone without a new version."""
    digest = hashlib.sha256()
    for file in sorted(_OWN.rglob("*")):
        if file.suffix in (".py", ".c", ".h", ".code", ".json") and "__pycache__" not in file.parts:
            digest.update(file.relative_to(_OWN).as_posix().encode() + b"\0" + file.read_bytes() + b"\1")
    return digest.hexdigest()


class _Mark:
    """A digest of everything that decides what a function gives."""

    def __init__(self):
        self.digest = hashlib.sha256()
        self.seen = {}
        self.packages = set()

    def write(self, *parts):
        self.digest.update("\0".join(map(str, parts)).encode() + b"\1")

    def package(self, name):
        """The version of an installed package, and of the ones it needs."""
        name = re.split(r"[^\w.-]", name)[0]
        key = name.lower().replace("-", "_").replace(".", "_")
        if key in self.packages or name in sys.stdlib_module_names:
            return
        self.packages.add(key)
        if key == "fullflow" and not _in_place(_OWN):
            return self.write("package", key, _own_files())
        try:
            found = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            self.write("package", key, getattr(sys.modules.get(name), "__version__", ""))
            return
        self.write("package", key, found.version)
        for needed in sorted(found.requires or ()):
            if "extra ==" not in needed:
                self.package(needed)

    def add(self, item, where):
        if type(item) in _PLAIN:
            return self.write(type(item).__name__, repr(item))
        if id(item) in self.seen:
            return self.write("again", self.seen[id(item)][0])
        self.seen[id(item)] = len(self.seen), item
        if isinstance(item, (list, tuple, dict, set, frozenset, np.ndarray)) and type(item).__module__ not in ("builtins", "numpy"):
            # A list or a table of a class of its own, with what that class adds.
            self.add(type(item), where)
            self.add(getattr(item, "__dict__", None), where)
        if isinstance(item, np.generic):
            self.write("number", item.dtype.str, item.tobytes().hex())
        elif isinstance(item, np.ndarray) and not item.dtype.hasobject:
            self.write("array", item.dtype.str, item.shape)
            self.digest.update(np.ascontiguousarray(item).tobytes())
        elif isinstance(item, Network) or isinstance(getattr(item, "network", None), Network):
            raise _Unknown(where)
        elif is_state_like(item):
            self.write("State")
            self.add(item.value if item.is_assigned else None, where)
        elif isinstance(item, (list, tuple, np.ndarray)):
            self.write(type(item).__name__, len(item))
            for part in item:
                self.add(part, where)
        elif isinstance(item, (set, frozenset)):
            self.write("set", *sorted(map(repr, item)))
        elif isinstance(item, (dict, MappingProxyType)):
            self.write("dict", len(item))
            for key, value in item.items():
                self.add(key, where)
                self.add(value, f"{where}[{key!r}]")
        elif isinstance(item, partial):
            for part in (item.func, item.args, item.keywords):
                self.add(part, where)
        elif isinstance(item, MethodType):
            self.add(item.__func__, where)
            self.add(item.__self__, where)
        elif isinstance(item, CodeType):
            self.write("code", item.co_code.hex(), item.co_names, item.co_varnames, item.co_freevars)
            for part in item.co_consts:
                self.add(part, where)
        elif isinstance(item, ModuleType):
            if _installed(item):
                self.write("module", item.__name__)
                self.package(item.__name__.partition(".")[0])
            else:
                raise _Unknown(where)
        elif isinstance(item, np.ufunc):
            # One that was made from a function of Python has no home, and does not show the function.
            home = next((module for module in (np, sys.modules.get("scipy.special"))
                         if getattr(module, item.__name__, None) is item), None)
            if home is None:
                raise _Unknown(where)
            self.write("ufunc", item.__name__)
            self.package(home.__name__.partition(".")[0])
        elif isinstance(item, (FunctionType, type, BuiltinFunctionType)):
            self.named(item, where)
        elif isinstance(item, (property, staticmethod, classmethod)):
            for name in ("fget", "fset", "__func__"):
                self.add(getattr(item, name, None), where)
        elif isinstance(item, _lru_cache_wrapper):
            self.add(item.__wrapped__, where)
        elif isinstance(item, (MethodDescriptorType, WrapperDescriptorType)):
            self.write("method", item.__qualname__)
        elif isinstance(item, _FIELDS):
            # The field of a class with __slots__ or of a named tuple. What an object has in it is looked at there.
            self.write("field", item.__reduce__()[1] if isinstance(item, _FIELDS[1]) else item.__name__)
        elif type(item).__module__ != "builtins" and not _hides(type(item)):
            self.add(type(item), where)
            for name, value in _held(item):
                self.write(name)
                self.add(value, f"{where}.{name}")
        else:
            raise _Unknown(where)

    def named(self, item, where):
        """A function or a class: by its name and package where it was installed, else by what it does."""
        held = getattr(item, "__self__", None)
        if isinstance(item, BuiltinFunctionType) and held is not None and not isinstance(held, ModuleType):
            self.add(held, where)
        owner = getattr(item, "__module__", None) or getattr(held, "__name__", None) or type(item).__module__
        module = sys.modules.get(owner)
        # The workers of a study run the script as "__mp_main__": the same function as in "__main__".
        self.write(type(item).__name__, "__main__" if owner == "__mp_main__" else owner, getattr(item, "__qualname__", getattr(item, "__name__", "")))
        if owner == "builtins" or isinstance(item, BuiltinFunctionType) or _comes_from(item, module):
            self.package(owner.partition(".")[0])
        elif isinstance(item, FunctionType):
            self.add(item.__code__, where)
            self.add(item.__defaults__, where)
            self.add(item.__kwdefaults__, where)
            for name, cell in zip(item.__code__.co_freevars, item.__closure__ or ()):
                self.add(cell.cell_contents, name)
            self.names(item)
        elif isinstance(item, type):
            for base in item.__bases__:
                self.add(base, where)
            for name, value in sorted(vars(item).items()):
                if name not in _CLASS_NOTES:
                    self.write(name)
                    self.add(value, f"{where}.{name}")
        else:
            raise _Unknown(where)

    def names(self, function):
        """What a function finds under the names it uses outside of itself."""
        read = sorted(names_read(function.__code__))
        for name in read:
            if name not in function.__globals__:
                continue
            value = function.__globals__[name]
            self.write("name", name)
            if isinstance(value, ModuleType) and not _installed(value):
                # A file of the user's own: what the function takes from it.
                for inner in read:
                    if inner in vars(value):
                        self.write(inner)
                        self.add(vars(value)[inner], f"{name}.{inner}")
            else:
                self.add(value, name)


def _held(item):
    """The names and values that an object holds, those in ``__slots__`` too."""
    yield from getattr(item, "__dict__", {}).items()
    for base in type(item).__mro__:
        slots = vars(base).get("__slots__", ())
        for name in (slots,) if isinstance(slots, str) else slots:
            if name.startswith("__") and not name.endswith("__"):
                name = f"_{base.__name__.lstrip('_')}{name}"
            if name not in ("__dict__", "__weakref__") and hasattr(item, name):
                yield name, getattr(item, name)


def _hides(kind) -> bool:
    """Whether objects of a class are larger than what Python can see in them: a part made in C."""
    seen = 0
    for base in kind.__mro__[:-1]:
        inside = vars(base)
        slots = inside.get("__slots__", ())
        seen += (1 if isinstance(slots, str) else len(slots)) + ("__dict__" in inside) + ("__weakref__" in inside)
    return kind.__basicsize__ - object.__basicsize__ > seen * struct.calcsize("P")


def mark_of(function, axes, outputs, constants) -> str:
    """A name for a table that is another one as soon as anything that decides its numbers is."""
    mark = _Mark()
    mark.write("map 1", sys.version_info[:2], outputs, json.dumps(constants, default=_json_default))
    for axis in axes:
        mark.write(axis.name, axis.spacing == "log", np.asarray(axis.values, dtype=float).tobytes().hex())
    mark.add(function, getattr(function, "__name__", "the function"))
    return mark.digest.hexdigest()


def _folder() -> Path:
    from fullflow.Engine.compiler import cache

    kept = cache.folder()
    try:
        cache._begin(kept)
        folder = kept / "maps"
        folder.mkdir(exist_ok=True)
    except (OSError, TypeError):
        # Nothing can be kept where Python was started.
        folder = Path(tempfile.gettempdir()) / "fullflow_maps"
        folder.mkdir(exist_ok=True)
    return folder


def kept_table(name, function, axes, outputs, constants, log, workers):
    """The file and group of the table of ``function``, and the file it was just made in, or None.

    A table that was made before is taken as long as nothing that decides its numbers has changed.
    One that is made now is in a file of its own until ``publish`` puts it in its place.
    """
    axes = _axes(axes, log)
    outputs = None if outputs is None else [outputs] if isinstance(outputs, str) else list(outputs)
    stem, again = safe_group_name(name), False
    try:
        mark = mark_of(function, axes, outputs, constants)
    except _Unknown as unknown:
        warnings.warn(
            f"{name}: FullFlow cannot see whether '{unknown}', which the function uses, has changed, so the table "
            "is made again at every run. To keep it, make what the function needs inside the function.",
            stacklevel=3,
        )
        mark, again = "again", True
    folder = _folder()
    if again:
        # Never taken again, so each process makes its own, and none reads a file that another one writes.
        mark = f"again{os.getpid()}"
    path = folder / f"{stem}_{mark[:20]}.h5"
    if not again and path.exists():
        if _whole(path):
            path.touch()
            return path, _GROUP, None
        # A file that cannot be read, or whose numbers are not those it was made with: made again.
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
    _forget_unfinished(folder, stem)
    # Made in a file of this process's own, and put in its place only when done: two scripts, or the
    # workers of a study that run the script again, may make the same table at the same time.
    work = folder / f".{path.stem}.{os.getpid()}.part.h5"
    try:
        generate_map(work, axes, function, group=_GROUP, outputs=outputs, constants=constants, workers=workers,
                     overwrite=True, compression=None)
        with h5py.File(work, "a") as file:
            file[_GROUP].attrs[_CONTENTS] = _contents(file[_GROUP])
            failed = np.argwhere(~file[_GROUP]["status/success"][()])
            if len(failed):
                point = ", ".join(f"{axis.name}={axis.values[i]:g}" for axis, i in zip(axes, failed[0]))
                why = file[_GROUP]["status/message"].asstr()[tuple(failed[0])]
                raise MapGenerationError(f"{name}: the function failed at {len(failed)} points of the table. "
                                         f"The first one is at {point}: {why}")
    except BaseException:
        work.unlink(missing_ok=True)
        raise
    return path, _GROUP, work


def _contents(group) -> str:
    """A digest of every number of a table, so that a file changed since it was made is not taken."""
    digest = hashlib.sha256()

    def add(name, item):
        if isinstance(item, h5py.Dataset):
            value = np.asarray(item[()])
            digest.update(f"{name}\0{value.dtype.str}\0{value.shape}\1".encode())
            digest.update(np.ascontiguousarray(value).tobytes())

    group.visititems(add)
    return digest.hexdigest()


def _whole(path) -> bool:
    """Whether a kept table can be read, has its differences, and holds the numbers it was made with."""
    try:
        with h5py.File(path, "r") as file:
            group = file.get(_GROUP)
            return (isinstance(group, h5py.Group) and any(name in group.attrs for name in _DIFFERENCES.values())
                    and group.attrs.get(_CONTENTS) == _contents(group))
    except Exception:
        return False


def publish(work, path):
    """Put a table that was just made, with its differences, where the next runs look for it."""
    try:
        os.replace(work, path)
    except OSError:
        # Windows does not replace a file that another process reads: that one holds the same table.
        work.unlink(missing_ok=True)
        if not path.exists():
            raise
    stem = path.stem.rsplit("_", 1)[0]
    for old in sorted(path.parent.glob(f"{glob.escape(stem)}_*.h5"), key=lambda file: file.stat().st_mtime)[:-_KEPT]:
        if re.fullmatch(re.escape(stem) + r"_(again\d*|[0-9a-f]{20})", old.stem):
            try:
                old.unlink(missing_ok=True)
            except OSError:
                pass  # still open in another process


def _forget_unfinished(folder, stem):
    """Files of tables that a process which has ended was making."""
    from fullflow.Engine.compiler.cache import running

    for left in folder.glob(f".{glob.escape(stem)}_*.part.h5"):
        number = left.name.rsplit(".", 3)[-3]
        if number.isdigit() and int(number) != os.getpid() and not running(int(number)):
            try:
                left.unlink(missing_ok=True)
            except OSError:
                pass


def compare(table, function, constants):
    """The largest difference of a Map from its function between the points of the table, for each output.

    A share of the value there, or of a thousandth of the largest value where that is more.
    Up to a twentieth as many points as the table has are looked at, each in the middle of a cell.
    """
    axes = [table._axes[i] for i in range(len(table.input_names))]
    cells = [len(axis) - 1 for axis in axes]
    count = int(min(np.prod(cells, dtype=float), max(10, min(100, table._table[..., 0].size // 20))))
    chosen = np.random.default_rng(0).choice(int(np.prod(cells)), size=count, replace=False)
    largest = {name: float(np.abs(values).max()) for name, values in table.output_maps.items()}
    worst = {name: (0.0, None) for name in table.output_maps}
    for index in zip(*np.unravel_index(np.sort(chosen), cells)):
        point = [0.5 * (axis[i] + axis[i + 1]) for axis, i in zip(axes, index)]
        inputs = {name: float(np.exp(value)) if log else float(value)
                  for name, value, log in zip(table.input_names, point, table._logarithmic)}
        try:
            exact = function(**constants, **inputs)
        except Exception:
            continue
        for name, value in zip(table._combined_output_names, table._interpolate(point)):
            scale = max(abs(float(exact[name])), 1e-3 * largest[name])
            off = abs(float(value) - float(exact[name])) / scale if scale else 0.0
            if off > worst[name][0]:
                worst[name] = off, inputs
    return worst


def keep_differences(path, group, differences, interpolation="linear"):
    # A table just made is in a file that only this process knows of.
    with h5py.File(path, "a") if Path(path).name.endswith(".part.h5") else writing(path) as file:
        file[group].attrs[_DIFFERENCES[interpolation]] = json.dumps(differences)


def kept_differences(path, group, interpolation="linear"):
    with h5py.File(path, "r") as file:
        found = file[group].attrs.get(_DIFFERENCES[interpolation])
    return None if found is None else json.loads(found)
