"""Simple HDF5 export helpers for FullFlow."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any
from functools import lru_cache
import datetime as _datetime
import errno
import hashlib
import json
import math
import os
import re
import tempfile
import threading
import time

import h5py
from h5py import h5a, h5d, h5p, h5s, h5t
import numpy as np


HDF5_EXTENSIONS = {".h5", ".hdf5"}
_STRING_DTYPE = h5py.string_dtype(encoding="utf-8")
_TEXT_FILE_TYPE = h5t.py_create(_STRING_DTYPE, logical=True)
_TEXT_MEMORY_TYPE = h5t.py_create(_STRING_DTYPE)
# What ``create_dataset`` gives a dataset with no options: no times kept, the attributes in
# the order of their names.
_CREATION = h5p.create(h5p.DATASET_CREATE)
_CREATION.set_obj_track_times(False)
_CREATION.set_attr_creation_order(0)
_NUMBER_FILE_TYPES = {}
# One dataspace of a single value, which HDF5 copies into each attribute or dataset made with it.
_SCALAR = h5s.create_simple(())
_FORMAT = "fullflow-simple-hdf5"
_SCHEMA_VERSION = 8
# What a solver says in words about how a solve went; the rest are numbers.
_SOLVER_TEXT = frozenset({"stop_reason", "message"})


@dataclass(frozen=True, slots=True)
class HDF5Target:
    """Internal target describing a group inside one HDF5 export file."""

    filename: str | Path
    group_path: str


def hdf5_path(filename: str | Path) -> Path:
    """Return an HDF5 path, adding ``.h5`` when the suffix is omitted."""
    path = Path(filename)

    if path.suffix == "":
        path = path.with_suffix(".h5")
    elif path.suffix.lower() not in HDF5_EXTENSIONS:
        raise ValueError(
            "FullFlow only exports HDF5 files. Use a filename with no extension, "
            ".h5, or .hdf5."
        )

    if path.parent != Path(""):
        path.parent.mkdir(parents=True, exist_ok=True)

    return path


def hdf5_filename(filename: str | Path) -> str:
    """Return an HDF5 filename string, adding ``.h5`` when omitted."""
    return str(hdf5_path(filename))


def dataset_names(group: h5py.Group, excluded: set[str] | None = None) -> list[str]:
    """Return direct child dataset names, excluding any requested names."""
    excluded = set() if excluded is None else set(excluded)
    return [
        name
        for name, item in group.items()
        if name not in excluded and isinstance(item, h5py.Dataset)
    ]


def hdf5_target(filename: str | Path | HDF5Target, group_path: str) -> HDF5Target:
    """Return an export target, preserving an existing target filename."""
    if isinstance(filename, HDF5Target):
        return HDF5Target(filename.filename, group_path)
    return HDF5Target(filename, group_path)


def safe_group_name(name: Any) -> str:
    """Return a compact HDF5-safe group/dataset name."""
    return _safe_name(str(name))


@lru_cache(maxsize=65536)
def _safe_name(text: str) -> str:
    text = text.strip()
    text = re.sub(r"[\\/\x00]", "_", text)
    text = re.sub(r"\s+", "_", text)
    return text or "unnamed"


# Each group of a time history holds the clock as ``time``: an attribute of that name is written beside it.
_ATTRIBUTE_TIME = "time_(attribute)"


def history_name(attribute: Any) -> str:
    """The name ``attribute`` of a component is written under in a time history."""
    return _ATTRIBUTE_TIME if safe_group_name(attribute) == "time" else attribute


def _set_text_attribute(obj: Any, key: str, text: str) -> None:
    """``obj.attrs[key] = text`` for an ASCII key and a ``str`` value."""
    name = key.encode("ascii")
    if h5a.exists(obj.id, name):
        h5a.delete(obj.id, name)
    data = np.asarray(text, order="C", dtype=_STRING_DTYPE).view(dtype=_STRING_DTYPE)
    attribute = h5a.create(obj.id, name, _TEXT_FILE_TYPE, _SCALAR)
    try:
        attribute.write(data, mtype=_TEXT_MEMORY_TYPE)
    except BaseException:
        attribute.close()
        h5a.delete(obj.id, name)
        raise
    attribute.close()


_NUMBER_TYPES = {}


def _set_new_attribute(obj: Any, key: str, value: Any) -> None:
    """``obj.attrs[key] = value`` for an attribute ``obj`` does not have yet: text, a number or a truth value."""
    kind = type(value)
    if kind is str and key.isascii():
        data = np.asarray(value, order="C", dtype=_STRING_DTYPE).view(dtype=_STRING_DTYPE)
        _new_attribute(obj, key, _TEXT_FILE_TYPE, data, _TEXT_MEMORY_TYPE)
        return
    dtype = np.dtype(bool if kind in (bool, np.bool_) else np.int64 if kind in (int, np.int64) else float) \
        if kind in (bool, np.bool_, int, np.int64, float, np.float64) and key.isascii() else None
    if dtype is None or kind is int and not -2 ** 63 <= value < 2 ** 63:
        # h5py chooses the type of a whole number too large for 64 bits with a sign.
        obj.attrs[key] = value
        return
    found = _NUMBER_TYPES.get(dtype)
    if found is None:
        found = _NUMBER_TYPES[dtype] = h5t.py_create(dtype, logical=True)
    _new_attribute(obj, key, found, np.asarray(value, dtype=dtype), None)


def _new_attribute(obj, key, kind, data, memory) -> None:
    """A new attribute of one value; none is left where its value cannot be written, as with ``attrs[key]``."""
    name = key.encode("ascii")
    attribute = h5a.create(obj.id, name, kind, _SCALAR)
    try:
        attribute.write(data, mtype=memory)
    except BaseException:
        attribute.close()
        h5a.delete(obj.id, name)
        raise
    attribute.close()


def object_path(name: Any) -> str:
    """Return the top-level group path for a named FullFlow object."""
    return "/" + safe_group_name(name)


def _now() -> str:
    return _datetime.datetime.now(_datetime.UTC).isoformat()


# One writer at a time for each file: the threads of this process, and other processes.
_turns: dict[str, list] = {}
_turns_guard = threading.Lock()
_BUSY = (errno.EACCES, errno.EAGAIN, getattr(errno, "EDEADLOCK", errno.EDEADLK), errno.EDEADLK)


def _take_turn(key: str):
    """Hold the lock that goes with the file ``key``; None where no lock can be had."""
    folder = Path(tempfile.gettempdir()) / "fullflow_locks"
    try:
        folder.mkdir(exist_ok=True)
        handle = os.open(folder / (hashlib.sha256(key.encode()).hexdigest()[:32] + ".lock"),
                         os.O_RDWR | os.O_CREAT, 0o666)
    except OSError:
        return None
    try:
        if os.name == "nt":
            import msvcrt

            wait = 0.001
            while True:
                try:
                    os.lseek(handle, 0, os.SEEK_SET)
                    msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno not in _BUSY:
                        raise
                    time.sleep(wait)
                    wait = min(2.0 * wait, 0.05)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX)
    except Exception:
        # A file system without locks: the file is written as it always was.
        os.close(handle)
        return None
    return handle


def _give_turn(handle) -> None:
    if handle is None:
        return
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(handle, 0, os.SEEK_SET)
            msvcrt.locking(handle, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_UN)
    except Exception:
        pass
    finally:
        os.close(handle)


def opened(path: str | Path, mode: str, wait: float = 10.0) -> h5py.File:
    """The file at ``path``, once no other program has it open in a way that locks it.

    A program that reads a file keeps others from writing it, and the other way round. ``wait``
    is how many seconds to try for.
    """
    until, pause = time.monotonic() + wait, 0.001
    while True:
        try:
            return h5py.File(path, mode)
        except OSError as error:
            if "unable to lock file" not in str(error):
                raise
            if time.monotonic() >= until:
                raise type(error)(error.errno, f"Another program has '{path}' open. Close it there and try "
                                               f"again. ({error})") from error
        time.sleep(pause)
        pause = min(2.0 * pause, 0.005)


@contextmanager
def writing(path: str | Path, wait: float = 10.0):
    """The file at ``path`` open for adding to it, once nobody else is writing or reading it.

    Solves in several processes may save to one file: each waits here for its turn.
    """
    key = os.path.normcase(str(Path(path).resolve()))
    with _turns_guard:
        turn = _turns.get(key)
        if turn is None:
            turn = _turns[key] = [threading.RLock(), 0, None]
    with turn[0]:
        if turn[1] == 0:
            turn[2] = _take_turn(key)
        turn[1] += 1
        try:
            with opened(path, "a", wait) as h5:
                yield h5
        finally:
            turn[1] -= 1
            if turn[1] == 0:
                handle, turn[2] = turn[2], None
                _give_turn(handle)


def _initialize_file(h5: h5py.File) -> None:
    h5.attrs["fullflow_format"] = _FORMAT
    h5.attrs["fullflow_schema_version"] = _SCHEMA_VERSION
    if "created_utc" not in h5.attrs:
        h5.attrs["created_utc"] = _now()
    h5.attrs["updated_utc"] = _now()


_PLAIN_SCALARS = frozenset((str, int, float, bool, type(None)))
_STR_TYPE = frozenset((str,))
_FLOAT_TYPE = frozenset((float,))
_NUMERIC_TYPES = frozenset((float, int, bool, type(None)))


def _plain(value: Any) -> Any:
    if type(value) in _PLAIN_SCALARS:
        return value

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, dict):
        return {str(_plain(key)): _plain(item) for key, item in tuple(value.items())}

    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in tuple(value)]

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return str(value)


def _as_text(value: Any) -> str:
    kind = type(value)
    if kind is str:
        return value
    if kind is float or kind is int or kind is bool:
        return str(value)
    value = _plain(value)

    if isinstance(value, str):
        return value

    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, default=str)

    if value is None:
        return ""

    return str(value)


def _as_float(value: Any) -> float:
    try:
        number = float(value)
    except Exception:
        return math.nan
    return number


def _is_numeric_column(values: list[Any]) -> bool:
    if not values:
        return False

    for value in values:
        kind = type(value)
        if kind is float or kind is int or kind is bool or value is None:
            continue
        if isinstance(value, np.bool_):
            continue
        if isinstance(value, Real):
            continue
        try:
            float(value)
        except Exception:
            return False

    return True


def _columns(rows: list[dict[str, Any]]) -> list[str]:
    columns: list[str] = []
    seen: set[str] = set()

    for row in rows:
        for column in row:
            column = str(column)
            if column in seen:
                continue
            seen.add(column)
            columns.append(column)

    return columns


def _replace_group(parent: h5py.Group, name: str) -> h5py.Group:
    name = safe_group_name(name)
    if name in parent:
        del parent[name]
    return parent.create_group(name)


def _require_object_group(h5: h5py.File, name: str, kind: str) -> h5py.Group:
    group = h5.require_group(safe_group_name(name))
    group.attrs["kind"] = kind
    group.attrs["name"] = str(name)
    group.attrs["updated_utc"] = _now()
    if "created_utc" not in group.attrs:
        group.attrs["created_utc"] = group.attrs["updated_utc"]
    return group


def run_group_path(
    solve_type: str,
    *,
    run_name: str = "base",
    group: str | None = None,
) -> str:
    """Return the canonical network-relative HDF5 path for one solver run."""
    solve_type = safe_group_name(solve_type)

    path = solve_type if run_name == "base" else f"{solve_type}/{safe_group_name(run_name)}"
    if group is None:
        return path
    parts = [part.strip() for part in str(group).strip("/").split("/")]
    if any(not part.strip() or part in (".", "..") for part in parts):
        raise ValueError("group must contain non-empty HDF5 group names.")
    parts = [safe_group_name(part) for part in parts]
    if parts[0] in ("steady_state", "transient", "linearization"):
        raise ValueError("group must not start with a reserved solver group name.")
    return "/".join(parts + [path])


def _solution_group_path(group_path: str, default: str) -> str:
    parts = str(group_path).strip("/").split("/")
    if len(parts) >= 3 and parts[0] in ("steady_state", "transient") and parts[1] == "runs":
        parts = parts[:1] + (parts[3:] if parts[2] == "base" else parts[2:])
    return "/".join(parts) or default


def _metadata_rows(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"key": str(key), "value": _plain(value)}
        for key, value in metadata.items()
    ]


def _write_metadata(parent: h5py.Group, metadata: dict[str, Any] | None = None) -> h5py.Group:
    metadata = {} if metadata is None else dict(metadata)
    metadata.setdefault("updated_utc", _now())
    return _write_table(parent, "metadata", _metadata_rows(metadata))


def _write_dataset(parent: h5py.Group, name: str, value: Any, attrs: dict[str, Any] | None = None,
                   *, absent: bool = False) -> h5py.Dataset:
    name = safe_group_name(name)
    if not absent and name in parent:
        del parent[name]

    if not isinstance(value, np.ndarray):
        value = _plain(value)
    attrs = {} if attrs is None else dict(attrs)
    # The ways ``create_dataset`` takes in Python, that the file does not show, are left out where they
    # do nothing: a name that is no path, and attributes kept in the order of their names.
    plain = "/" not in name and not h5py.get_config().track_order

    if isinstance(value, (str, dict, list)) and not isinstance(value, (list, tuple)):
        if plain:
            return _new_text(parent, name, _as_text(value), attrs)
        dataset = parent.create_dataset(name, data=_as_text(value), dtype=_STRING_DTYPE)
    elif value is None:
        if plain:
            return _new_text(parent, name, "", attrs)
        dataset = parent.create_dataset(name, data="", dtype=_STRING_DTYPE)
    else:
        try:
            array = np.asarray(value)
        except ValueError:
            array = np.asarray(_as_text(value))
        if array.dtype.kind in {"U", "S", "O"}:
            data = np.array([_as_text(item) for item in array.ravel()], dtype=object).reshape(array.shape)
            dataset = parent.create_dataset(name, data=data, dtype=_STRING_DTYPE)
        elif array.dtype.kind in "fiub" and array.dtype.metadata is None and plain:
            array = np.asarray(array, order="C")
            kind = _NUMBER_FILE_TYPES.get(array.dtype)
            if kind is None:
                kind = _NUMBER_FILE_TYPES[array.dtype] = h5t.py_create(array.dtype, logical=1)
            space = _SCALAR if array.ndim == 0 else h5s.create_simple(array.shape)
            return _new_dataset(parent, name, kind, space, array, None, attrs)
        else:
            dataset = parent.create_dataset(name, data=array)

    for key, item in attrs.items():
        if type(item) is str and type(key) is str and key.isascii():
            _set_text_attribute(dataset, key, item)
        else:
            dataset.attrs[key] = _as_text(item) if isinstance(item, (dict, list, tuple)) else item

    return dataset


def _new_text(parent: h5py.Group, name: str, text: str, attrs: dict[str, Any]) -> h5py.Dataset:
    """``parent.create_dataset(name, data=text, dtype=_STRING_DTYPE)`` with ``attrs``, the same in the file."""
    data = np.asarray(text, order="C", dtype=_STRING_DTYPE).view(dtype=_STRING_DTYPE)
    return _new_dataset(parent, name, _TEXT_FILE_TYPE, _SCALAR, data, _TEXT_MEMORY_TYPE, attrs)


def _new_dataset(parent, name, kind, space, data, memory, attrs) -> h5py.Dataset:
    """A dataset as ``create_dataset`` makes it with no options, and its new attributes as ``attrs[key] = item``."""
    made = h5d.create(parent.id, name.encode("utf-8"), kind, space, dcpl=_CREATION)
    made.write(h5s.ALL, h5s.ALL, data, mtype=memory)
    dataset = h5py.Dataset(made)
    for key, item in attrs.items():
        if type(key) is str and type(item) in (str, float, int, bool):
            _set_new_attribute(dataset, key, item)
        else:
            dataset.attrs[key] = _as_text(item) if isinstance(item, (dict, list, tuple)) else item
    return dataset


class Columns(dict):
    """A table as its columns: the values of every row under the name of each column.

    A column is a list, an array of floats where every row holds one, or an array
    of the text of every row. A table of many rows is written from these without
    a dictionary for each row.
    """

    def __init__(self, columns=(), rows: int = 0):
        super().__init__(columns)
        self.rows = rows


def _write_table(parent: h5py.Group, name: str, rows: list[dict[str, Any]] | Columns) -> h5py.Group:
    group = _replace_group(parent, name)
    group.attrs["kind"] = "table"
    by_column = type(rows) is Columns
    count = rows.rows if by_column else len(rows)
    group.attrs["row_count"] = count

    if not count:
        group.attrs["columns"] = []
        return group

    columns = list(rows) if by_column else _columns(rows)
    group.attrs["columns"] = columns

    for column in columns:
        values = rows[column] if by_column else [row.get(column) for row in rows]
        if type(values) is np.ndarray:
            # A float in every row, or the text of every row.
            if values.dtype == object:
                group.create_dataset(safe_group_name(column), data=values, dtype=_STRING_DTYPE)
            else:
                group.create_dataset(safe_group_name(column), data=values)
            continue

        kinds = set(map(type, values))
        if kinds <= _NUMERIC_TYPES or _is_numeric_column(values):
            if kinds <= _FLOAT_TYPE:
                data = np.array(values, dtype=float)
            else:
                data = np.array(
                    [value if type(value) is float else _as_float(value) for value in values], dtype=float)
            group.create_dataset(safe_group_name(column), data=data)
        else:
            # An array that says it holds text: h5py does not look at every item to find that out.
            data = np.empty(len(values), dtype=_STRING_DTYPE)
            data[:] = values if kinds <= _STR_TYPE else [_as_text(value) for value in values]
            group.create_dataset(safe_group_name(column), data=data, dtype=_STRING_DTYPE)

    return group


def _numeric_value(value: Any) -> float | None:
    if isinstance(value, np.ndarray) and value.ndim:
        return None
    try:
        number = float(value)
    except Exception:
        return None
    return number


class _SolutionRow(dict):
    """A record already normalized by :func:`solution_records`."""

    __slots__ = ()


def solution_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return solution records with a numeric helper column for plotting."""
    normalized: list[dict[str, Any]] = []
    plain_scalars = _PLAIN_SCALARS

    plain_keys = _STR_TYPE
    for record in records:
        if type(record) is _SolutionRow:
            normalized.append(record)
            continue
        if plain_scalars.issuperset(map(type, record.values())) and plain_keys.issuperset(map(type, record)):
            row = _SolutionRow(record)
            if "value" in row and "numeric_value" not in row:
                value = row["value"]
                row["numeric_value"] = value if type(value) is float else _numeric_value(value)
            normalized.append(row)
            continue
        for key, value in record.items():
            if type(key) is not str or (
                    type(value) not in plain_scalars and not isinstance(value, np.ndarray)):
                row = _SolutionRow()
                for key, value in record.items():
                    if type(value) not in plain_scalars and not isinstance(value, np.ndarray):
                        value = _plain(value)
                    row[key if type(key) is str else str(key)] = value
                break
        else:
            row = _SolutionRow(record)
        if "value" in row and "numeric_value" not in row:
            value = row["value"]
            row["numeric_value"] = value if type(value) is float else _numeric_value(value)
        normalized.append(row)

    return normalized


def _records_without_tracks(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in records
        if row.get("component_type") not in {"TrackedState", "Sensor"}
    ]


def _write_component_values(parent: h5py.Group, records: list[dict[str, Any]]) -> h5py.Group:
    components_group = _replace_group(parent, "components")
    components_group.attrs["kind"] = "components"

    groups = {}
    written = set()
    for row in _records_without_tracks(solution_records(records)):
        component_name = row.get("component_name", "<unknown>")
        component_type = row.get("component_type", "<unknown>")
        attribute = row.get("attribute", "value")
        value = row.get("value")
        numeric_value = row.get("numeric_value")

        group_name = safe_group_name(component_name)
        labels = (str(component_name), str(component_type))
        known = groups.get(group_name)
        if known is None or known[1] != labels:
            component_group = components_group.require_group(group_name)
            _set_text_attribute(component_group, "name", labels[0])
            _set_text_attribute(component_group, "type", labels[1])
            groups[group_name] = (component_group, labels)
        else:
            component_group = known[0]

        if numeric_value is not None and math.isfinite(_as_float(numeric_value)):
            dataset_value = float(numeric_value)
        else:
            dataset_value = value

        dataset_name = (group_name, safe_group_name(str(attribute)))
        _write_dataset(
            component_group,
            str(attribute),
            dataset_value,
            attrs={
                "attribute": str(attribute),
                "component_name": str(component_name),
                "component_type": str(component_type),
            },
            absent=dataset_name not in written,
        )
        written.add(dataset_name)

    return components_group


def _ordered_times(rows: list[dict[str, Any]]) -> np.ndarray:
    times: list[float] = []
    seen: set[float] = set()
    for row in rows:
        if "time" not in row:
            continue
        time_value = float(row["time"])
        if time_value in seen:
            continue
        seen.add(time_value)
        times.append(time_value)
    return np.asarray(times, dtype=float)


def _time_places(time_values):
    """The places in ``time_values`` of each time: more than one where values jumped at an instant."""
    places: dict[float, list[int]] = {}
    for index, value in enumerate(time_values):
        places.setdefault(float(value), []).append(index)
    return places


def _placed(items, places):
    """(place, row) of the rows ``items`` of one record.

    Several rows of one time go to its places in their order. Where a record has fewer of them than
    the time has places, it begins at the later ones.
    """
    several: dict[float, list] = {}
    for row in items:
        value = float(row["time"])
        found = places.get(value)
        if found is None:
            continue
        if len(found) == 1:
            yield found[0], row
        else:
            several.setdefault(value, []).append(row)
    for value, rows in several.items():
        found = places[value]
        first = max(len(found) - len(rows), 0)
        for count, row in enumerate(rows):
            yield found[min(first + count, len(found) - 1)], row


def _float_history(items, time_values):
    """Values of one float sample per output time, in order; None otherwise."""
    if not items or len(items) != len(time_values):
        return None
    values = []
    for row, time_value in zip(items, time_values):
        value = row.get("value")
        if type(value) is not float or float(row["time"]) != time_value:
            return None
        values.append(value)
    return np.array(values, dtype=float)


def _history_data(items, time_values, places=None):
    """Stack fixed-shape numeric samples; retain JSON for irregular values."""
    data = _float_history(items, time_values)
    if data is not None:
        return data
    places = _time_places(time_values) if places is None else places
    present = [row.get("value") for row in items if row.get("value") is not None]
    arrays = []
    for value in present:
        try:
            array = np.asarray(value)
        except (TypeError, ValueError):
            break
        if array.dtype.kind not in "biufc":
            break
        arrays.append(array)
    numeric = bool(arrays) and len(arrays) == len(present)
    if numeric:
        numeric = all(array.shape == arrays[0].shape for array in arrays)
    if numeric:
        dtype = np.result_type(*(array.dtype for array in arrays))
        given = {index: row["value"] for index, row in _placed(items, places) if row.get("value") is not None}
        missing = len(given) < len(time_values)
        if missing:
            dtype = np.result_type(dtype, float)
        data = np.empty((len(time_values),) + arrays[0].shape, dtype=dtype)
        data.fill(np.nan if dtype.kind in "fc" else 0)
        for index, value in given.items():
            data[index] = value
        return data
    # Retain scalar numeric-string compatibility.
    if present and all(_numeric_value(value) is not None for value in present):
        data = np.full(len(time_values), np.nan)
        for index, row in _placed(items, places):
            data[index] = _as_float(row.get("value"))
        return data
    data = np.full(len(time_values), "", dtype=object)
    for index, row in _placed(items, places):
        data[index] = _as_text(row.get("value"))
    return data


def _history_dimensions(dataset, parent):
    dataset.dims[0].label = "time"
    dataset.attrs["time_axis"] = 0
    dataset.attrs["time_dataset"] = parent["time"].name
    if dataset.dtype.kind in "OSU":
        dataset.attrs["encoding"] = "text_or_json"


def _write_component_history(parent: h5py.Group, rows: list[dict[str, Any]], time_values: np.ndarray,
                             left_out=frozenset()) -> h5py.Group:
    components_group = _replace_group(parent, "components")
    components_group.attrs["kind"] = "component_histories"

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

    for row in _records_without_tracks(solution_records(rows)):
        key = (
            str(row.get("component_name", "<unknown>")),
            str(row.get("component_type", "<unknown>")),
            str(row.get("attribute", "value")),
        )
        grouped.setdefault(key, []).append(row)

    places = _time_places(time_values)
    written = set()
    for (component_name, component_type, attribute), items in grouped.items():

        group_name = safe_group_name(component_name)
        component_group = components_group.require_group(group_name)
        _set_text_attribute(component_group, "name", component_name)
        _set_text_attribute(component_group, "type", component_type)

        if (component_name, attribute) in left_out:
            _left_out(component_group, attribute)
            continue
        data = _history_data(items, time_values, places)

        dataset_name = (group_name, safe_group_name(history_name(attribute)))
        dataset = _write_dataset(
            component_group,
            history_name(attribute),
            data,
            attrs={
                "attribute": attribute,
                "component_name": component_name,
                "component_type": component_type,
            },
            absent=dataset_name not in written,
        )
        written.add(dataset_name)

        _history_dimensions(dataset, parent)

    return components_group


# The most numbers that one State of a component holds for its history to be kept at every
# output time without being asked for: a vector, a quaternion or a matrix of 4 by 4. A larger
# array is kept at the end of the run, and at every output time only where it is tracked.
LARGEST_KEPT = 16


def left_out(network, integrated=frozenset()) -> frozenset:
    """(component, attribute) of each State that holds more than ``LARGEST_KEPT`` numbers.

    A ``StateArray`` is kept whole, as every State of it is, and so is a State whose id is
    in ``integrated``: a run goes on from it.
    """
    from fullflow.System.State import State

    return frozenset(
        (component.name, name) for component in network.component_list
        for name, value in component.__dict__.items()
        if type(value) is State and value._array_shape is not None and math.prod(value._array_shape) > LARGEST_KEPT
        and id(value) not in integrated)


def _left_out(group, attribute):
    """Say in ``group`` that the history of ``attribute`` is kept only at the end, in ``final``."""
    names = [name for name in str(group.attrs.get("kept_at_the_end", "")).split(", ") if name]
    if attribute not in names:
        _set_text_attribute(group, "kept_at_the_end", ", ".join(names + [attribute]))


_ROW = ("component_name", "component_type", "attribute", "value", "time")
_APART = ("TrackedState", "Sensor")
_NAMED = frozenset((str, bool, int, type(None)))


class History:
    """A full history a column at a time: what each record of a point holds at every output time.

    Steps that compiled code took are kept as columns, and the file holds a
    history as columns again. Written from these, nothing is taken apart into a
    row for each value and put together again.
    """

    def __init__(self, keys, times, columns):
        self.keys = keys            # (component name, component type, attribute) of each record of a point
        self.times = times          # the output times
        self.columns = columns      # for each record: an array of floats, or the list of what its rows would hold

    def numbers(self, j):
        """What the rows of record ``j`` hold as ``numeric_value``: an array of floats, or a list with None in it."""
        column = self.columns[j]
        if type(column) is np.ndarray:
            return column
        found = {}
        numbers = []
        for value in column:
            kind = type(value)
            if kind is float:
                numbers.append(value)
            elif kind in _NAMED:
                # A word or a flag is the same number wherever it stands.
                number = found.get((kind, value), _NAMED)
                if number is _NAMED:
                    number = found[(kind, value)] = _numeric_value(value)
                numbers.append(number)
            else:
                numbers.append(_numeric_value(value))
        return numbers

    def data(self, j, places):
        """What ``_history_data`` makes of the rows of record ``j``."""
        column = self.columns[j]
        if type(column) is np.ndarray:
            return column
        kinds = set(map(type, column))
        if kinds == {bool}:
            return np.array(column, dtype=bool)
        if kinds == {str} and any(_numeric_value(value) is None for value in set(column)):
            # Words, and not numbers that are written as text.
            data = np.empty(len(column), dtype=object)
            data[:] = column
            return data
        rows = [{"value": value, "time": time_value} for value, time_value in zip(column, self.times.tolist())]
        return _history_data(rows, self.times, places)


def _row_value(value):
    """A value as ``solution_records`` leaves it in a row."""
    if type(value) in _PLAIN_SCALARS or isinstance(value, np.ndarray):
        return value
    return _plain(value)


def _key(row):
    return row["component_name"], row["component_type"], row["attribute"]


def history_columns(records, time_values) -> History | None:
    """The full history ``records`` as a ``History``; None where it is written from its rows, as it always was.

    That is where the points do not all hold the same records in the same
    order, where they are not one for each output time, or where two records
    are written to one place of the file.
    """
    segments = getattr(records, "segments", None)
    if segments is None or time_values is None:
        return None
    parts = [part for part in segments() if not isinstance(part, list) or part]
    if not parts:
        return None
    first = parts[0]
    if isinstance(first, list):
        # The records of the first point: the rows of its time.
        if type(first[0]) is not dict or tuple(first[0]) != _ROW:
            return None
        keys = []
        for row in first:
            if type(row) is not dict or tuple(row) != _ROW or row["time"] != first[0]["time"]:
                break
            keys.append(_key(row))
    else:
        if getattr(first, "rows", None) is None or not hasattr(first, "column"):
            return None
        keys = [_key(row) for row in first.rows]
    if not keys or any(type(name) is not str for key in keys for name in key):
        return None
    # What a track, a Sensor reading and a component's value are each written under.
    places = [(attribute,) if kind == "TrackedState" else (name, attribute) if kind == "Sensor"
              else (safe_group_name(name), safe_group_name(history_name(attribute))) for name, kind, attribute in keys]
    if len(set(zip((key[1] if key[1] in _APART else "" for key in keys), places))) != len(keys):
        return None
    owners = {key[:2] for key in keys if key[1] not in _APART}
    if len({safe_group_name(name) for name, _ in owners}) != len(owners):
        # Two components under one name in the file.
        return None
    count = len(keys)
    times = []
    pieces = [[] for _ in keys]
    for part in parts:
        if isinstance(part, list):
            if len(part) % count:
                return None
            stamps = []
            values = [[] for _ in keys]
            for start in range(0, len(part), count):
                point = part[start:start + count]
                stamp = point[0]["time"] if type(point[0]) is dict and tuple(point[0]) == _ROW else None
                if type(stamp) is not float:
                    return None
                for row, key, column in zip(point, keys, values):
                    if type(row) is not dict or tuple(row) != _ROW or row["time"] != stamp or _key(row) != key:
                        return None
                    column.append(row["value"])
                stamps.append(stamp)
            times.append(np.array(stamps, dtype=float))
            for column, kept in zip(values, pieces):
                kept.append(np.array(column, dtype=float) if _FLOAT_TYPE.issuperset(map(type, column)) else column)
            continue
        rows = getattr(part, "rows", None)
        if rows is None or not hasattr(part, "column") or len(rows) != count or any(
                _key(row) != key for row, key in zip(rows, keys)):
            return None
        for j, kept in enumerate(pieces):
            column = part.column(j)
            if type(column) is np.ndarray and (column.ndim != 1 or column.dtype != float):
                # An array of every step: the rows hold one of its rows each.
                column = list(column)
            kept.append(column)
        times.append(np.asarray(part.times, dtype=float))
    whole = np.concatenate(times)
    time_values = np.asarray(time_values, dtype=float)
    if whole.shape != time_values.shape or not np.array_equal(whole, time_values):
        return None
    columns = []
    for kept in pieces:
        if all(type(piece) is np.ndarray for piece in kept):
            columns.append(np.concatenate(kept))
            continue
        values = []
        for piece in kept:
            if type(piece) is np.ndarray:
                values.extend(piece.tolist())
            else:
                values.extend(_row_value(value) for value in piece)
        columns.append(values)
    return History(keys, whole, columns)


def _write_history_components(parent: h5py.Group, history: History, left_out=frozenset()) -> h5py.Group:
    """``_write_component_history`` from columns."""
    components_group = _replace_group(parent, "components")
    components_group.attrs["kind"] = "component_histories"
    places = _time_places(history.times)
    known = {}
    for j, (component_name, component_type, attribute) in enumerate(history.keys):
        if component_type in _APART:
            continue
        group_name = safe_group_name(component_name)
        component_group = known.get(group_name)
        if component_group is None:
            component_group = known[group_name] = components_group.require_group(group_name)
            _set_text_attribute(component_group, "name", component_name)
            _set_text_attribute(component_group, "type", component_type)
        if (component_name, attribute) in left_out:
            _left_out(component_group, attribute)
            continue
        dataset = _write_dataset(
            component_group, history_name(attribute), history.data(j, places),
            attrs={"attribute": attribute, "component_name": component_name, "component_type": component_type},
            absent=True,
        )
        _history_dimensions(dataset, parent)
    return components_group


def _write_history_tracks(parent: h5py.Group, history: History) -> h5py.Group:
    """``_write_tracks`` from columns."""
    tracks_group = _replace_group(parent, "tracks")
    tracks_group.attrs["kind"] = "tracked_histories"
    places = _time_places(history.times)
    for j, (_, component_type, track_name) in enumerate(history.keys):
        if component_type == "TrackedState":
            dataset = _write_dataset(tracks_group, track_name, history.data(j, places), attrs={"name": track_name})
            _history_dimensions(dataset, parent)
    return tracks_group


def _write_history_sensors(parent: h5py.Group, history: History) -> h5py.Group:
    """``_write_sensors`` from columns."""
    sensors_group = _replace_group(parent, "sensors")
    sensors_group.attrs["kind"] = "sensor_histories"
    for j, (sensor_name, component_type, attribute) in enumerate(history.keys):
        if component_type != "Sensor":
            continue
        numbers = history.numbers(j)
        if type(numbers) is np.ndarray:
            numeric = bool(np.isfinite(numbers).any())
            data = numbers
        else:
            data = np.array([_as_float(value) for value in numbers], dtype=float)
            numeric = bool(np.isfinite(data).any())
        if not numeric:
            column = history.columns[j]
            data = np.full(len(history.times), "", dtype=object)
            data[:] = [_as_text(value) for value in (column.tolist() if type(column) is np.ndarray else column)]
        sensor_group = sensors_group.require_group(safe_group_name(sensor_name))
        sensor_group.attrs["name"] = sensor_name
        _write_dataset(sensor_group, attribute, data, attrs={"name": sensor_name, "attribute": attribute})
    return sensors_group


def _stacked(values):
    """The array ``_history_data`` makes of the samples ``values``, one for each time; None where it makes no such array.

    One float at every time gives an array of floats. Numbers or arrays of
    numbers that all have one shape are stacked, in the kind that holds them all.
    Complex numbers are left to the rows, which write them as they always did.
    """
    if type(values) is np.ndarray:
        return values if values.dtype.kind in "biuf" else None
    if not values:
        return None
    if _FLOAT_TYPE.issuperset(map(type, values)):
        return np.array(values, dtype=float)
    arrays = []
    for value in values:
        if value is None:
            return None
        try:
            array = np.asarray(value)
        except (TypeError, ValueError):
            return None
        if array.dtype.kind not in "biuf" or (arrays and array.shape != arrays[0].shape):
            return None
        arrays.append(array)
    data = np.empty((len(arrays),) + arrays[0].shape, dtype=np.result_type(*(array.dtype for array in arrays)))
    for index, array in enumerate(arrays):
        data[index] = array
    return data


def track_columns(records, time_values) -> dict[str, np.ndarray] | None:
    """Each tracked history of ``records`` as the array the file holds of it, where every one of them is one.

    Steps that compiled code took are kept a column at a time, and a column is what
    the file holds of a track: nothing has to be taken apart into rows and put
    together again. None where a track is anything but numbers of one shape at
    every output time, in the order of the times; the rows are then written as
    they always were.
    """
    segments = getattr(records, "segments", None)
    if segments is None or not getattr(records, "blocks", None):
        return None
    times, parts = [], {}
    for part in segments():
        if isinstance(part, list):
            if not part:
                continue
            # Rows of single steps between the runs: the rows of each time, track after track.
            values: dict[str, list] = {}
            stamps: dict[str, list] = {}
            for row in part:
                if not isinstance(row, dict) or row.get("component_type") != "TrackedState":
                    return None
                name = str(row.get("attribute", "track"))
                values.setdefault(name, []).append(row.get("value"))
                stamps.setdefault(name, []).append(float(row["time"]))
            own = None
            for name, column in values.items():
                if own is None:
                    own = stamps[name]
                elif stamps[name] != own:
                    return None
                parts.setdefault(name, []).append(column)
            times.append(np.array(own, dtype=float))
            continue
        rows, columns = getattr(part, "rows", None), getattr(part, "columns", None)
        if rows is None or not isinstance(columns, (list, tuple)) or len(columns) != len(rows):
            return None
        for row, column in zip(rows, columns):
            if row.get("component_type") != "TrackedState":
                return None
            parts.setdefault(str(row.get("attribute", "track")), []).append(column)
        times.append(np.asarray(part.times, dtype=float))
    if not times:
        return None
    whole = np.concatenate(times)
    if whole.shape != np.shape(time_values) or not np.array_equal(whole, np.asarray(time_values, dtype=float)):
        return None
    found = {}
    for name, columns in parts.items():
        if len(columns) != len(times):
            # Not at every time, or two tracks of one name.
            return None
        stacked = [_stacked(column) for column in columns]
        if any(data is None or len(data) != len(stamp) for data, stamp in zip(stacked, times)):
            return None
        if any(data.shape[1:] != stacked[0].shape[1:] for data in stacked):
            return None
        found[name] = np.concatenate(stacked).astype(np.result_type(*(data.dtype for data in stacked)), copy=False)
    return found


def _write_tracks(parent: h5py.Group, rows: list[dict[str, Any]], time_values: np.ndarray,
                  columns: dict[str, np.ndarray] | None = None) -> h5py.Group:
    tracks_group = _replace_group(parent, "tracks")
    tracks_group.attrs["kind"] = "tracked_histories"

    if columns is not None:
        for track_name, data in columns.items():
            dataset = _write_dataset(tracks_group, track_name, data, attrs={"name": track_name})
            _history_dimensions(dataset, parent)
        return tracks_group

    grouped: dict[str, list[dict[str, Any]]] = {}

    for row in solution_records(rows):
        track_name = str(row.get("attribute", "track"))
        grouped.setdefault(track_name, []).append(row)

    places = _time_places(time_values)
    for track_name, items in grouped.items():

        data = _history_data(items, time_values, places)

        dataset = _write_dataset(tracks_group, track_name, data, attrs={"name": track_name})
        _history_dimensions(dataset, parent)

    return tracks_group


def _static_track_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in solution_records(rows) if row.get("component_type") == "TrackedState"]


def _write_static_tracks(parent: h5py.Group, rows: list[dict[str, Any]]) -> h5py.Group:
    tracks_group = _replace_group(parent, "tracks")
    tracks_group.attrs["kind"] = "tracked_values"

    for row in _static_track_rows(rows):
        track_name = str(row.get("attribute", "track"))
        value = row.get("numeric_value")

        if value is not None and math.isfinite(_as_float(value)):
            dataset_value = float(value)
        else:
            dataset_value = row.get("value")

        _write_dataset(tracks_group, track_name, dataset_value, attrs={"name": track_name})

    return tracks_group


def _sensor_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in solution_records(rows) if row.get("component_type") == "Sensor"]


def _sensor_dataset_value(row: dict[str, Any]) -> Any:
    value = row.get("numeric_value")

    if value is not None and math.isfinite(_as_float(value)):
        return float(value)

    return row.get("value")


def _write_static_sensors(parent: h5py.Group, rows: list[dict[str, Any]]) -> h5py.Group:
    sensors_group = _replace_group(parent, "sensors")
    sensors_group.attrs["kind"] = "sensor_values"

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in _sensor_rows(rows):
        sensor_name = str(row.get("component_name", "sensor"))
        grouped.setdefault(sensor_name, []).append(row)

    for sensor_name, items in grouped.items():
        sensor_group = sensors_group.require_group(safe_group_name(sensor_name))
        sensor_group.attrs["name"] = sensor_name

        for row in items:
            attribute = str(row.get("attribute", "reading"))
            _write_dataset(
                sensor_group,
                attribute,
                _sensor_dataset_value(row),
                attrs={"name": sensor_name, "attribute": attribute},
            )

    return sensors_group


def _write_sensors(parent: h5py.Group, rows: list[dict[str, Any]], time_values: np.ndarray) -> h5py.Group:
    sensors_group = _replace_group(parent, "sensors")
    sensors_group.attrs["kind"] = "sensor_histories"

    places = _time_places(time_values)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for row in _sensor_rows(rows):
        sensor_name = str(row.get("component_name", "sensor"))
        attribute = str(row.get("attribute", "reading"))
        grouped.setdefault((sensor_name, attribute), []).append(row)

    for (sensor_name, attribute), items in grouped.items():
        numeric_values = [_as_float(row.get("numeric_value")) for row in items]
        numeric = any(math.isfinite(value) for value in numeric_values)

        sensor_group = sensors_group.require_group(safe_group_name(sensor_name))
        sensor_group.attrs["name"] = sensor_name

        if numeric:
            data = np.full(len(time_values), np.nan, dtype=float)
            for i, row in _placed(items, places):
                data[i] = _as_float(row.get("numeric_value"))
        else:
            data = np.full(len(time_values), "", dtype=object)
            for i, row in _placed(items, places):
                data[i] = _as_text(row.get("value"))

        _write_dataset(
            sensor_group,
            attribute,
            data,
            attrs={"name": sensor_name, "attribute": attribute},
        )

    return sensors_group


def _write_sensor_conditions(parent: h5py.Group, rows: list[dict[str, Any]]) -> None:
    """Write condition traces attached to Sensors."""
    if not rows:
        return

    sensors_group = parent.require_group("sensors")
    sensors_group.attrs.setdefault("kind", "sensor_histories")

    for row in rows:
        sensor_name = str(row.get("sensor", "sensor"))
        trace_name = str(row.get("trace", "condition"))
        role = str(row.get("role", ""))
        action = str(row.get("action", ""))
        trigger_all = bool(row.get("trigger_all", False))

        sensor_group = sensors_group.require_group(safe_group_name(sensor_name))
        sensor_group.attrs["name"] = sensor_name
        conditions_group = sensor_group.require_group("conditions")
        conditions_group.attrs["kind"] = "sensor_condition_traces"

        trace_group = _replace_group(conditions_group, trace_name)
        trace_group.attrs["name"] = trace_name
        trace_group.attrs["role"] = role
        trace_group.attrs["action"] = action
        trace_group.attrs["trigger_all"] = trigger_all
        trace_group.attrs["kind"] = "trace"

        _write_dataset(trace_group, "time", row.get("x", []), attrs={"name": "time"})
        _write_dataset(
            trace_group,
            "value",
            row.get("y", []),
            attrs={"name": trace_name, "role": role, "action": action, "trigger_all": trigger_all},
        )


def _write_sensor_events(parent: h5py.Group, rows: list[dict[str, Any]]) -> h5py.Group:
    """Write sparse Sensor condition events for one run."""
    events_group = _write_table(parent, "events", rows)
    events_group.attrs["kind"] = "sensor_events"
    return events_group


def _write_sequence_commands(parent: h5py.Group, rows: list[dict[str, Any]]) -> h5py.Group | None:
    """Write command traces attached to Sequences."""
    if not rows:
        return None

    sequences_group = _replace_group(parent, "sequences")
    sequences_group.attrs["kind"] = "sequences"

    used_names: dict[tuple[str, str], int] = {}

    for row in rows:
        sequence_name = str(row.get("sequence", "sequence"))
        trace_name = str(row.get("trace", "command"))
        role = str(row.get("role", "command"))
        target = str(row.get("target", ""))
        missing = str(row.get("missing", "hold"))
        condition = str(row.get("condition", "immediate"))
        condition_sensor = str(row.get("condition_sensor", ""))
        condition_name = str(row.get("condition_name", ""))
        activation_time = row.get("activation_time", float("nan"))
        scale = row.get("scale", 1.0)
        offset = row.get("offset", 0.0)

        sequence_group = sequences_group.require_group(safe_group_name(sequence_name))
        sequence_group.attrs["name"] = sequence_name
        sequence_group.attrs["kind"] = "sequence"
        commands_group = sequence_group.require_group("commands")
        commands_group.attrs["kind"] = "sequence_command_traces"

        key = (sequence_name, safe_group_name(trace_name))
        used_names[key] = used_names.get(key, 0) + 1
        group_name = trace_name if used_names[key] == 1 else f"{trace_name}_{used_names[key]}"

        trace_group = _replace_group(commands_group, group_name)
        trace_group.attrs["name"] = trace_name
        trace_group.attrs["role"] = role
        trace_group.attrs["target"] = target
        trace_group.attrs["missing"] = missing
        trace_group.attrs["condition"] = condition
        trace_group.attrs["condition_sensor"] = condition_sensor
        trace_group.attrs["condition_name"] = condition_name
        trace_group.attrs["activation_time"] = activation_time
        trace_group.attrs["scale"] = scale
        trace_group.attrs["offset"] = offset
        trace_group.attrs["has_transform"] = bool(row.get("has_transform", False))
        trace_group.attrs["kind"] = "trace"

        _write_dataset(trace_group, "time", row.get("x", []), attrs={"name": "time"})
        _write_dataset(
            trace_group,
            "value",
            row.get("y", []),
            attrs={
                "name": trace_name,
                "role": role,
                "target": target,
                "missing": missing,
                "condition": condition,
                "condition_sensor": condition_sensor,
                "condition_name": condition_name,
                "activation_time": activation_time,
                "scale": scale,
                "offset": offset,
            },
        )

    return sequences_group


def _link_time_dataset(group: h5py.Group, time_dataset: h5py.Dataset) -> None:
    """Add a local hard link named ``time`` to a time-history group."""
    if "time" in group:
        return
    group["time"] = time_dataset


def _link_time_to_time_history_groups(run_group: h5py.Group) -> None:
    """Expose run-level time inside time-dependent child groups."""
    if "time" not in run_group:
        return

    time_dataset = run_group["time"]

    for section_name in ("components", "tracks", "sensors"):
        if section_name not in run_group:
            continue

        section_group = run_group[section_name]

        if not isinstance(section_group, h5py.Group):
            continue

        _link_time_dataset(section_group, time_dataset)

        for child in section_group.values():
            if isinstance(child, h5py.Group):
                _link_time_dataset(child, time_dataset)


def write_solution(
    target: str | Path | HDF5Target,
    records: list[dict[str, Any]],
    *,
    network_name: str | None = None,
    group_path: str = "steady_state",
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write one exported network solution to HDF5."""
    if isinstance(target, HDF5Target):
        path = hdf5_path(target.filename)
        section = target.group_path.strip("/") or group_path.strip("/")
    else:
        path = hdf5_path(target)
        section = group_path.strip("/") or "steady_state"

    section = _solution_group_path(section, "steady_state")
    if network_name is None:
        network_name = "network"

    rows = solution_records(records)

    with writing(path) as h5:
        _initialize_file(h5)
        network_group = _require_object_group(h5, network_name, "network")

        if section in network_group:
            del network_group[section]
        section_group = network_group.create_group(section)
        section_group.attrs["kind"] = section.rsplit("/", 1)[-1]
        section_group.attrs["updated_utc"] = _now()

        metadata = {} if metadata is None else dict(metadata)
        metadata.setdefault("solve_type", section.split("/", 1)[0] if "/" in section else "steady_state")
        metadata.setdefault("run_path", section)
        _write_metadata(section_group, metadata)

        _write_component_values(section_group, rows)
        _write_static_tracks(section_group, rows)
        _write_static_sensors(section_group, rows)

    return path


def write_transient_solution(
    filename: str | Path,
    *,
    network_name: str,
    history_records: list[dict[str, Any]],
    track_records: list[dict[str, Any]] | None,
    step_rows: list[dict[str, Any]] | Columns,
    final_records: list[dict[str, Any]],
    output_times: list[float] | None = None,
    sensor_event_rows: list[dict[str, Any]] | None = None,
    sensor_condition_trace_rows: list[dict[str, Any]] | None = None,
    sequence_command_trace_rows: list[dict[str, Any]] | None = None,
    group_path: str = "transient",
    metadata: dict[str, Any] | None = None,
    left_out=frozenset(),
) -> Path:
    """Write one time-history run for a network.

    ``left_out`` names the (component, attribute) whose history is kept only at the end; see ``left_out()``.
    """
    return _write_transient(filename, network_name, history_records, track_records, step_rows, final_records,
                            output_times, sensor_event_rows, sensor_condition_trace_rows,
                            sequence_command_trace_rows, group_path, metadata, left_out)


def _write_transient(filename, network_name, history_records, track_records, step_rows, final_records,
                     output_times, sensor_event_rows, sensor_condition_trace_rows, sequence_command_trace_rows,
                     group_path, metadata, left_out, run_memory=None):
    """``write_transient_solution``; ``run_memory`` is what the Sensors and Sequences had done, see ``run_memory``."""
    path = hdf5_path(filename)
    # A full history whose points all hold the same records is written from its columns.
    history = history_columns(history_records, output_times) if track_records is None else None
    history_rows = solution_records(history_records) if history is None else []
    if track_records is None:
        # The tracks of a full history are among its records.
        track_records = [row for row in history_rows if row.get("component_type") == "TrackedState"]
    # Tracks that are one float at every output time are written from their columns.
    columns = track_columns(track_records, output_times) if output_times is not None else None
    track_rows = solution_records(track_records) if columns is None else []
    final_rows = solution_records(final_records)
    if output_times is None:
        time_values = _ordered_times(history_rows + track_rows)
    else:
        time_values = np.asarray(output_times, dtype=float)

    group_path = _solution_group_path(group_path, "transient")
    if group_path.startswith("runs/") and not group_path.endswith(("/transient", "/steady_state")):
        group_path = _solution_group_path(f"transient/{group_path}", "transient")
    sections = [part for part in group_path.split("/") if part in ("transient", "steady_state")]
    if not sections:
        group_path = f"transient/{group_path}"
    solve_section = sections[-1] if sections else "transient"

    with writing(path) as h5:
        _initialize_file(h5)
        network_group = _require_object_group(h5, network_name, "network")
        if group_path in network_group:
            del network_group[group_path]
        run_group = network_group.create_group(group_path)
        run_group.attrs["kind"] = solve_section
        run_group.attrs["updated_utc"] = _now()
        if run_memory is not None:
            _set_text_attribute(run_group, "run_memory", run_memory)

        metadata = {} if metadata is None else dict(metadata)
        metadata.setdefault("solve_type", solve_section)
        metadata.setdefault("run_path", group_path)
        _write_metadata(run_group, metadata)

        _write_dataset(run_group, "time", time_values, attrs={"name": "time"})
        if history is None:
            _write_component_history(run_group, history_rows, time_values, left_out)
            _write_tracks(run_group, track_rows, time_values, columns)
            _write_sensors(run_group, history_rows, time_values)
        else:
            _write_history_components(run_group, history, left_out)
            _write_history_tracks(run_group, history)
            _write_history_sensors(run_group, history)
        _write_sensor_conditions(run_group, sensor_condition_trace_rows or [])
        _write_sequence_commands(run_group, sequence_command_trace_rows or [])
        _link_time_to_time_history_groups(run_group)
        _write_table(run_group, "diagnostics", step_rows)
        _write_sensor_events(run_group, sensor_event_rows or [])

        final_group = run_group.create_group("final")
        final_group.attrs["kind"] = "final"
        _write_metadata(
            final_group,
            {
                "solve_type": f"{metadata.get('solve_type', solve_section)}_final",
                "run_path": f"{group_path}/final",
            },
        )
        _write_component_values(final_group, final_rows)
        _write_static_tracks(final_group, final_rows)
        _write_static_sensors(final_group, final_rows)

    return path


def write_tables(
    target: str | Path | HDF5Target,
    tables: dict[str, list[dict[str, Any]]],
    *,
    group_path: str = "statistics/current",
) -> Path:
    """Write a dictionary of row tables to HDF5."""
    if isinstance(target, HDF5Target):
        path = hdf5_path(target.filename)
        group_path = target.group_path.strip("/")
    else:
        path = hdf5_path(target)
        group_path = group_path.strip("/")

    with writing(path) as h5:
        _initialize_file(h5)
        parent = h5.require_group(group_path)
        parent.attrs["updated_utc"] = _now()

        for name, rows in tables.items():
            _write_table(parent, name, rows)

    return path


def write_minimal_solution(
    filename: str | Path,
    *,
    network_name: str,
    entries: list[tuple[tuple[str, ...], str, str, Any]],
    times: Any = None,
    solver: dict[str, Any] | None = None,
    group_path: str = "transient",
    metadata: dict[str, Any] | None = None,
    run_memory: str | None = None,
) -> Path:
    """Store only the values a solve was asked to keep, each in the group it was given.

    ``entries`` holds ``(group names, name, word, value)`` for each of them, and
    ``times`` the solve's saved times when a whole trace is among them. How the
    solve went is kept as attributes of the run's group: a file of many runs
    stays small and is quick to look through.
    """
    path = hdf5_path(filename)
    section = "steady_state" if str(group_path).strip("/").rsplit("/", 1)[-1] == "steady_state" else "transient"
    group_path = _solution_group_path(group_path, section)
    with writing(path) as h5:
        _initialize_file(h5)
        network_group = _require_object_group(h5, network_name, "network")
        if group_path in network_group:
            del network_group[group_path]
        run = network_group.create_group(group_path)
        _set_new_attribute(run, "kind", section)
        _set_new_attribute(run, "history", "minimal")
        _set_new_attribute(run, "solve_type", str((metadata or {}).get("solve_type", section)))
        _set_new_attribute(run, "updated_utc", _now())
        if run_memory is not None:
            _set_text_attribute(run, "run_memory", run_memory)
        for key, value in (solver or {}).items():
            if value is None:
                value = "" if key in _SOLVER_TEXT else math.nan
            if type(value) in (bool, int, float, str) or isinstance(value, (np.bool_, np.integer, np.floating)):
                _set_new_attribute(run, str(key), value)
        time_dataset = None
        if times is not None:
            time_dataset = _write_dataset(run, "time", np.asarray(times, dtype=float), attrs={"name": "time"})
        for groups, name, word, value in entries:
            parent = run
            for part in groups:
                safe = safe_group_name(part)
                if safe in parent:
                    parent = parent[safe]
                else:
                    parent = parent.create_group(safe)
                    _set_new_attribute(parent, "kind", "stored")
                    _set_new_attribute(parent, "name", str(part))
            dataset = _write_dataset(parent, name, value, attrs={"name": name, "statistic": word})
            if word == "trace" and time_dataset is not None:
                dataset.attrs["time_axis"] = 0
                dataset.attrs["time_dataset"] = time_dataset.name
                if dataset.dtype.kind in "OSU":
                    dataset.attrs["encoding"] = "text_or_json"
    return path
