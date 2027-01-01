"""Read the linearizations that a solver saved."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose
from typing import Any

import h5py
import numpy as np

from fullflow.Solvers.linearization.analysis import LinearModel

from .errors import LinearizationError


@dataclass
class Linearization(LinearModel):
    """One saved continuous-time state-space model and its operating point."""

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    x0: np.ndarray
    xdot0: np.ndarray
    u0: np.ndarray
    y0: np.ndarray
    states: tuple[str, ...]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    time: float
    diagnostics: dict[str, Any]
    model_options: dict[str, Any]
    solver: str
    run: str
    network: str
    path: str

    def __str__(self) -> str:
        """Return a compact summary suitable for interactive printing."""
        nx = len(self.states)
        nu = len(self.inputs)
        ny = len(self.outputs)
        identity = " / ".join(
            item for item in (self.network, self.solver, self.run) if item
        )
        title = "Linearization" if not identity else f"Linearization: {identity}"
        dimensions = ", ".join((
            f"{nx} state{'s' if nx != 1 else ''}",
            f"{nu} input{'s' if nu != 1 else ''}",
            f"{ny} output{'s' if ny != 1 else ''}",
        ))
        return "\n".join((
            title,
            f"  Time: {self.time:g} s",
            f"  Dimensions: {dimensions}",
            f"  Matrices: A{self.A.shape}, B{self.B.shape}, "
            f"C{self.C.shape}, D{self.D.shape}",
            f"  Path: {self.path}",
        ))


def _decode(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return _decode(value.item())
    if isinstance(value, np.ndarray):
        return [_decode(item) for item in value.tolist()]
    return value


def _labels(group: h5py.Group, name: str) -> tuple[str, ...]:
    if name not in group or not isinstance(group[name], h5py.Dataset):
        raise LinearizationError(f"Missing {name!r} labels in {group.name}.")
    values = group[name][()]
    if np.asarray(values).ndim != 1:
        raise LinearizationError(f"{group.name}/{name} must be a 1D label array.")
    decoded = tuple(_decode(value) for value in values)
    if any(not isinstance(value, str) for value in decoded):
        raise LinearizationError(f"{group.name}/{name} contains non-string labels.")
    return decoded


def _array(group: h5py.Group, name: str, shape: tuple[int, ...]) -> np.ndarray:
    if name not in group or not isinstance(group[name], h5py.Dataset):
        raise LinearizationError(f"Missing dataset {group.name}/{name}.")
    value = np.asarray(group[name][()])
    if value.shape != shape or not np.issubdtype(value.dtype, np.number):
        raise LinearizationError(
            f"{group.name}/{name} must be a numeric array with shape {shape}; "
            f"found {value.shape}."
        )
    return value.copy()


def _metadata(group: h5py.Group, name: str) -> dict[str, Any]:
    if name not in group:
        return {}
    node = group[name]
    if not isinstance(node, h5py.Group):
        raise LinearizationError(f"{group.name}/{name} must be a group.")
    result = {key: _decode(value) for key, value in node.attrs.items()}
    for key, item in node.items():
        if isinstance(item, h5py.Dataset):
            result[key] = _decode(item[()])
        elif name == "model_options" and isinstance(item, h5py.Group):
            option_name = _decode(item.attrs.get("name", key))
            selected = _decode(item.attrs.get("option", ""))
            result[option_name] = selected or None
    return result


def _identity(path: str) -> tuple[str, str, str]:
    segments = path.strip("/").split("/")
    if "linearization" not in segments:
        return "", "", ""
    i = segments.index("linearization")
    network = "/".join(segments[:i])
    solver = segments[i + 1] if i + 1 < len(segments) else ""
    run = ""
    if "runs" in segments:
        j = segments.index("runs") + 1
        end = segments.index("points") if "points" in segments else len(segments)
        run = "/".join(segments[j:end])
    return network, solver, run


def _is_result(group: h5py.Group) -> bool:
    return isinstance(group, h5py.Group) and all(name in group for name in ("A", "B", "C", "D"))


def _read_result(group: h5py.Group) -> Linearization:
    if not _is_result(group):
        raise LinearizationError(
            f"No base linearization is stored in {group.name}. "
            "Specify time= or times= to read saved transient points."
        )
    network, solver, run = _identity(group.name)
    states = _labels(group, "states")
    inputs = _labels(group, "inputs")
    outputs = _labels(group, "outputs")
    nx, nu, ny = len(states), len(inputs), len(outputs)
    if "time" not in group or not isinstance(group["time"], h5py.Dataset):
        raise LinearizationError(f"Missing operating time in {group.name}.")
    time_value = np.asarray(group["time"][()])
    if time_value.shape != () or not np.issubdtype(time_value.dtype, np.number):
        raise LinearizationError(f"{group.name}/time must be numeric and scalar.")
    return Linearization(
        A=_array(group, "A", (nx, nx)),
        B=_array(group, "B", (nx, nu)),
        C=_array(group, "C", (ny, nx)),
        D=_array(group, "D", (ny, nu)),
        x0=_array(group, "x0", (nx,)),
        xdot0=_array(group, "xdot0", (nx,)),
        u0=_array(group, "u0", (nu,)),
        y0=_array(group, "y0", (ny,)),
        states=states,
        inputs=inputs,
        outputs=outputs,
        time=float(time_value),
        diagnostics=_metadata(group, "diagnostics"),
        model_options=_metadata(group, "model_options"),
        solver=solver,
        run=run,
        network=network,
        path=group.name,
    )


def _has_points(group: h5py.Group) -> bool:
    if not isinstance(group, h5py.Group):
        return False
    points = group.get("points")
    return isinstance(points, h5py.Group) and any(
        _is_result(item) for item in points.values() if isinstance(item, h5py.Group)
    )


def _runs(root: h5py.Group) -> list[h5py.Group]:
    if (_is_result(root) or _has_points(root)) and "/points/" not in root.name:
        return [root]
    found: list[h5py.Group] = []

    def visit(name: str, item: h5py.Group | h5py.Dataset):
        if not (_is_result(item) or _has_points(item)):
            return
        path = item.name
        if "/linearization/" in path and "/points/" not in path:
            found.append(item)

    root.visititems(visit)
    return sorted(found, key=lambda group: group.name)


def _missing_scoped_run(root: h5py.Group, solver: str | None):
    raise LinearizationError(f"Scoped linearization {root.name} does not match solver={solver!r}.")


def _select_run(root: h5py.Group, solver: str | None, run: str) -> h5py.Group:
    runs = [group for group in _runs(root) if (not solver or _identity(group.name)[1] == solver)]
    if (_is_result(root) or _has_points(root)) and "/points/" not in root.name:
        return runs[0] if runs else _missing_scoped_run(root, solver)
    # Files of earlier versions have a group for each run, and the ones of today have none.
    matching = [group for group in runs if (_identity(group.name)[2] or "base") == run]
    if not matching and run == "base" and len(runs) == 1:
        matching = runs
    runs = matching
    if not runs:
        raise LinearizationError(
            f"No linearization for solver={solver!r}, run={run!r} under {root.name}. "
            "Call linearizations() to inspect available results."
        )
    if len(runs) != 1:
        paths = ", ".join(group.name for group in runs)
        raise LinearizationError(f"Multiple linearizations match; use .at() to select one: {paths}")
    return runs[0]


def _point(run: h5py.Group, time: float) -> h5py.Group:
    points = run.get("points")
    matches: list[h5py.Group] = []
    available: list[float] = []
    if isinstance(points, h5py.Group):
        for item in points.values():
            if not isinstance(item, h5py.Group) or "time" not in item:
                continue
            value = float(item["time"][()])
            available.append(value)
            if isclose(value, time, rel_tol=1e-10, abs_tol=1e-12):
                matches.append(item)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise LinearizationError(f"Multiple saved points match t={time:g} under {run.name}.")
    formatted = ", ".join(f"{value:g}" for value in sorted(available)) or "none"
    raise LinearizationError(f"No linearization saved at t={time:g}. Available point times: {formatted}.")
