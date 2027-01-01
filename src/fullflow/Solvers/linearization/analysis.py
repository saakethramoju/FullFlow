"""What the matrices of a linearization say: modes, gains and frequency response."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from rich import box
from rich.console import Console
from rich.table import Table

from fullflow.Engine.scipy_parts import linalg


@dataclass(frozen=True)
class Mode:
    """One way in which the model moves by itself after a small push."""

    eigenvalue: complex         # [1/s]
    frequency: float            # undamped natural frequency [Hz], 0 where it does not swing
    damping: float              # damping ratio: 1 does not swing, 0 swings on for ever, below 0 grows
    time_constant: float        # time to fall to 37% [s], below 0 where it grows
    states: dict[str, float]    # share of each State, the largest first


class Modes(tuple):
    """The modes of a linearization, the least stable first. Prints as a table."""

    def __str__(self):
        table = Table(title="Modes", box=box.SIMPLE_HEAVY, header_style="bold")
        table.add_column("", justify="right", style="dim")
        for name in ("Frequency [Hz]", "Damping", "Time constant [s]"):
            table.add_column(name, justify="right", no_wrap=True)
        table.add_column("States")
        for index, mode in enumerate(self):
            shares = [f"{name} {share:.0%}" for name, share in mode.states.items() if share >= 0.05]
            table.add_row(
                str(index),
                f"{mode.frequency:.6g}" if mode.frequency else "-",
                "-" if math.isnan(mode.damping) else f"{mode.damping:.4g}",
                f"{mode.time_constant:.6g}",
                ", ".join(shares),
            )
        console = Console()
        with console.capture() as text:
            console.print(table)
        return text.get()


def _modes(result):
    """The modes of ``result.A``. A pair that swings together is one mode."""
    if not len(result.A):
        return Modes()
    values, left, right = linalg.eig(result.A, left=True, right=True)
    # What a State has in a mode, whatever its unit.
    shares = np.abs(left * right)
    found = []
    for index in np.argsort(-values.real, kind="stable"):
        value = complex(values[index])
        if value.imag < 0:
            continue
        size = abs(value)
        part = shares[:, index] / shares[:, index].sum()
        order = np.argsort(-part, kind="stable")
        found.append(Mode(
            eigenvalue=value,
            frequency=size / (2 * math.pi) if value.imag else 0.0,
            damping=-value.real / size if size else math.nan,
            time_constant=-1 / value.real if value.real else math.inf,
            states={result.states[i]: float(part[i]) for i in order},
        ))
    return Modes(found)


def _balanced(A, B, C):
    """The same model with its States in units that bring the sizes in ``A`` together."""
    if not len(A):
        return A, B, C
    A, (scale, _) = linalg.matrix_balance(A, permute=False, separate=True)
    return A, B / scale[:, None], C * scale


def _sensitivity(result):
    """Percent of each output for a percent of each input, once the model has settled."""
    from .solver import LinearizationError

    # A State that no output reads, directly or through others, does not have to settle.
    seen = np.any(result.C != 0, axis=0)
    while True:
        more = seen | np.any(result.A[seen] != 0, axis=0)
        if np.array_equal(more, seen):
            break
        seen = more
    A, B, C = _balanced(result.A[np.ix_(seen, seen)], result.B[seen], result.C[:, seen])
    gain = result.D
    if len(A):
        values = np.linalg.eigvals(A)
        if values.real.max() >= -1e-12 * np.abs(A).max():
            names = [name for name, used in zip(result.states, seen) if used]
            worst = np.argmax(np.abs(linalg.eig(A)[1][:, np.argmax(values.real)]))
            raise LinearizationError(
                f"The outputs do not settle after a change of an input: {names[worst]} keeps moving. "
                "D has the immediate effect, and modes() shows what does not settle."
            )
        gain = gain - C @ np.linalg.solve(A, B)
    with np.errstate(divide="ignore", invalid="ignore"):
        percent = gain * result.u0 / result.y0[:, None]
    # There is no percent of zero.
    percent[result.y0 == 0, :] = np.nan
    percent[:, result.u0 == 0] = np.nan
    return percent


def _response(result, frequencies):
    """Outputs for each input that swings at ``frequencies`` [Hz], as complex numbers."""
    from .solver import LinearizationError

    frequencies = np.atleast_1d(np.asarray(frequencies, dtype=float))
    if frequencies.ndim != 1 or not np.isfinite(frequencies).all():
        raise ValueError("frequencies must be a list of finite numbers in Hz.")
    A, B, C = _balanced(result.A, result.B, result.C)
    found = np.empty((len(frequencies), *result.D.shape), dtype=complex)
    for index, frequency in enumerate(frequencies):
        try:
            found[index] = result.D + C @ np.linalg.solve(2j * math.pi * frequency * np.eye(len(A)) - A, B)
        except np.linalg.LinAlgError:
            raise LinearizationError(
                f"There is no response at {frequency:g} Hz: a mode without damping swings at it."
            ) from None
    return found


class LinearModel:
    """What the matrices ``A``, ``B``, ``C`` and ``D`` of a linearization, new or read from a file, can say."""

    def modes(self):
        """Frequency, damping and States of each mode. Print it for a table."""
        return _modes(self)

    @property
    def sensitivity(self):
        """Percent of each output (row) for a percent of each input (column), once the model has settled."""
        return _sensitivity(self)

    def response(self, frequencies):
        """Complex gain at ``frequencies`` [Hz], as an array of (frequency, output, input)."""
        return _response(self, frequencies)

    def to_scipy(self):
        """The model as a ``scipy.signal.StateSpace``."""
        from scipy.signal import StateSpace
        return StateSpace(self.A, self.B, self.C, self.D)
