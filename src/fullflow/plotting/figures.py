"""How lines, scales and figures are drawn."""

from __future__ import annotations

from dataclasses import dataclass
import builtins
import itertools

import numpy as np

from .errors import PlotDataError
from .themes import apply_theme, check_theme, grid_kwargs, style_legend, theme_colors
from .traces import _normalize_trace_role


@dataclass
class LineSeries:
    """Internal description of one plotted line series."""

    data: np.ndarray
    label: str
    length: int
    x: np.ndarray | None = None
    role: str = "data"


def _omit_nonfinite_xy(x, y, name: str) -> tuple[np.ndarray, np.ndarray]:
    x_array = np.asarray(x, dtype=float)
    y_array = np.asarray(y, dtype=float)

    if x_array.ndim != 1 or y_array.ndim != 1:
        raise PlotDataError(f"{name} must be one-dimensional after selection.")

    if x_array.shape != y_array.shape:
        raise PlotDataError(
            f"{name} has mismatched x and y lengths: "
            f"{len(x_array)} and {len(y_array)}."
        )

    # Non-finite time values are invalid, but non-finite y values are useful
    # information for engineering test data. Preserve NaN y samples so
    # Matplotlib draws visible gaps instead of connecting through dropout
    # regions.
    mask = np.isfinite(x_array)

    if not np.any(mask):
        raise PlotDataError(f"{name} has no finite x values to plot.")

    return x_array[mask], y_array[mask]


def _role_color(role: str, theme: str):
    role = str(role or "data").lower().strip()
    theme = check_theme(theme)

    role_colors = {
        "dark": {
            "redline": "#ff7a7a",
            "blueline": "#7ab8ff",
            "yellowline": "#ffd36a",
            "greenline": "#6aff9a",
        },
        "light": {
            "redline": "#7f1d1d",
            "blueline": "#245a9a",
            "yellowline": "#a87900",
            "greenline": "#1c6b3f",
        },
    }

    return role_colors[theme].get(role)


def _line_style_for_role(role: str, theme: str, color, linewidth: float) -> dict:
    role = _normalize_trace_role(role)
    line_color = _role_color(role, theme)

    if role == "command":
        return {
            "color": color,
            "linestyle": "-.",
            "linewidth": linewidth,
            "drawstyle": "steps-post",
        }

    if role in {"redline", "blueline", "yellowline", "greenline"}:
        return {
            "color": line_color,
            "linestyle": "--",
            "linewidth": 1.15 * linewidth,
            "alpha": 0.95,
        }

    return {
        "color": color,
        "linestyle": "-",
        "linewidth": linewidth,
    }


def _check_scale(scale: str) -> str:
    scale = str(scale).lower().strip()

    if scale not in ("linear", "log"):
        raise ValueError("scale must be either 'linear' or 'log'.")

    return scale


def _check_log_positive(values, name: str):
    values = np.asarray(values)

    if values.size == 0:
        raise PlotDataError(f"{name} is empty and cannot be plotted on a log scale.")

    finite_values = values[np.isfinite(values)]

    if finite_values.size == 0:
        raise PlotDataError(f"{name} has no finite values and cannot be plotted on a log scale.")

    if np.any(finite_values <= 0.0):
        raise PlotDataError(f"{name} contains zero or negative values and cannot be plotted on a log scale.")


def _apply_plot_scales(ax, ax2, x_array, left_series, right_series, xscale, yscale, y2scale):
    xscale = _check_scale(xscale)
    yscale = _check_scale(yscale)
    y2scale = _check_scale(y2scale)

    all_series = builtins.list(left_series) + builtins.list(right_series)

    if xscale == "log":
        if x_array is not None:
            _check_log_positive(x_array, "x")

        for series in all_series:
            if series.x is not None:
                _check_log_positive(series.x, f"x for {series.label}")

    if yscale == "log":
        for series in left_series:
            _check_log_positive(series.data, series.label)

    if y2scale == "log":
        for series in right_series:
            _check_log_positive(series.data, series.label)

    ax.set_xscale(xscale)
    ax.set_yscale(yscale)

    if ax2 is not None:
        ax2.set_yscale(y2scale)


def _save_and_show(fig, save, dpi: int, show: bool):
    if save is not None:
        fig.savefig(save, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    if show:
        import matplotlib.pyplot as plt

        plt.show()


def _chosen(names, all_names, what):
    """The places of ``names``, or of all, among the inputs or outputs of a linearization."""
    if names is None:
        return range(len(all_names))
    names = [names] if isinstance(names, str) else builtins.list(names)
    missing = [name for name in names if name not in all_names]
    if missing:
        raise PlotDataError(f"The linearization has no {what} {missing}. It has {builtins.list(all_names)}.")
    return [all_names.index(name) for name in names]


def bode(result, frequencies=None, *, inputs=None, outputs=None, title: str | None = None, theme: str = "dark",
         save=None, dpi: int = 200, show: bool = False, figsize=(9, 7), linewidth: float = 1.6):
    """Plot how the outputs of a linearization follow inputs that swing: the gain in dB and the phase.

    ``frequencies`` are in Hz. Without them, they reach from a tenth of the slowest mode
    to ten times the fastest. ``inputs`` and ``outputs`` are names, and all where left out.
    """
    import matplotlib.pyplot as plt

    theme = check_theme(theme)
    columns, rows = _chosen(inputs, result.inputs, "input"), _chosen(outputs, result.outputs, "output")
    if not len(columns) or not len(rows):
        raise PlotDataError("A Bode plot needs a linearization with an input and an output.")
    if frequencies is None:
        sizes = [abs(mode.eigenvalue) / (2 * np.pi) for mode in result.modes() if mode.eigenvalue]
        low, high = (min(sizes) / 10, max(sizes) * 10) if sizes else (0.1, 100.0)
        frequencies = np.geomspace(low, high, 500)
    frequencies = np.asarray(frequencies, dtype=float)
    _check_log_positive(frequencies, "frequencies")
    found = result.response(frequencies)

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=figsize)
    apply_theme(fig, builtins.list(axes), theme)
    colors = itertools.cycle(theme_colors(theme))
    for row in rows:
        for column in columns:
            curve, color = found[:, row, column], next(colors)
            with np.errstate(divide="ignore"):
                gain = np.where(curve != 0, 20 * np.log10(np.abs(curve)), np.nan)
            phase = np.where(curve != 0, np.degrees(np.unwrap(np.angle(curve))), np.nan)
            label = f"{result.outputs[row]} / {result.inputs[column]}"
            axes[0].semilogx(frequencies, gain, color=color, linewidth=linewidth, label=label)
            axes[1].semilogx(frequencies, phase, color=color, linewidth=linewidth)
    axes[0].set_ylabel("Gain [dB]")
    axes[1].set_ylabel("Phase [deg]")
    axes[1].set_xlabel("Frequency [Hz]")
    for ax in axes:
        ax.grid(True, **grid_kwargs(theme))
    style_legend(axes[0].legend(loc="best"), theme)
    if title is not None:
        axes[0].set_title(title)
    fig.tight_layout()
    _save_and_show(fig, save, dpi, show)
    return fig, tuple(axes)
