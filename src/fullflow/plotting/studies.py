"""Read a study of many runs and draw it."""

from __future__ import annotations

from collections.abc import Mapping

import h5py
import numpy as np

from fullflow.Exports.HDF5 import opened

from .errors import PlotDataError
from .figures import _save_and_show
from .themes import apply_theme, check_theme, grid_kwargs, style_legend, theme_colors

# The parts of the runs that the plots mark, in percent.
_HALF, _MOST = 50.0, 95.0


class _Columns(Mapping):
    """What was drawn, or what was kept, by name: an array with a value or a row for each run."""

    def __init__(self, study, part):
        self._study, self._part, self._read = study, part, {}
        with study._open() as group:
            self._where = {data.attrs["name"]: key for key, data in group[part].items()}

    def __getitem__(self, name):
        if name not in self._read:
            with self._study._open() as group:
                data = group[self._part][self._where[name]]
                self._read[name] = data.asstr()[()] if h5py.check_string_dtype(data.dtype) else data[()]
        return self._read[name]

    def __iter__(self):
        return iter(self._where)

    def __len__(self):
        return len(self._where)

    def __repr__(self):
        return f"{self._part}: {', '.join(self._where)}"


class Study:
    """The runs of a study: ``inputs`` and ``outputs`` by name, with a value for each run, and plots of them.

    The first run has nothing changed. The plots and the table leave it out and mark it on its own.
    A run that failed has no numbers in ``outputs``, and its message is in ``failed``.
    """

    def __init__(self, source, group):
        self._source, self._group = source, group
        self.inputs = _Columns(self, "inputs")
        self.outputs = _Columns(self, "outputs")
        with self._open() as study:
            success, messages = study["status/success"][()], study["status/message"].asstr()[()]
        self.failed = {int(run): messages[run] for run in np.flatnonzero(~success) if messages[run]}
        self._done = success

    def _open(self):
        return _Group(self._source, self._group)

    def __len__(self) -> int:
        """How many runs there are."""
        return len(self._done)

    def __str__(self) -> str:
        """A table of the outputs that have one number for each run."""
        lines = [f"Study of {self._counted()}", ""]
        names = [name for name in self.outputs if self._is_number(name)]
        if names:
            width = max(map(len, names))
            heads = ("Nominal", "Mean", "Std dev", "5 %", "Median", "95 %")
            lines.append(" " * width + "".join(f"{head:>12}" for head in heads))
            for name in names:
                values = self._numbers(name)
                row = ((values.mean(), values.std(ddof=1) if len(values) > 1 else np.nan,
                        *np.percentile(values, [5, 50, 95])) if len(values) else (np.nan,) * 5)
                lines.append(name.ljust(width) + "".join(f"{x:>12.5g}" for x in (self.outputs[name][0], *row)))
        return "\n".join(lines)

    def _counted(self):
        done = int(self._done[1:].sum())
        text = f"{done} run{'s' * (done != 1)} and the nominal one"
        waiting = len(self) - int(self._done.sum()) - len(self.failed)
        return text + f", {len(self.failed)} failed" * bool(self.failed) + f", {waiting} not made yet" * bool(waiting)

    def _column(self, name):
        for part in (self.outputs, self.inputs):
            if name in part:
                return part[name]
        raise PlotDataError(f"The study has no {name!r}. It has {[*self.inputs, *self.outputs]}.")

    def _is_number(self, name):
        column = self._column(name)
        return column.ndim == 1 and column.dtype.kind == "f"

    def _numbers(self, *names):
        """The values of the runs that worked, but for the first, where each of ``names`` has a number."""
        for name in names:
            if not self._is_number(name):
                raise PlotDataError(f"{name!r} does not have one number for each run.")
        columns = np.array([self._column(name) for name in names])
        good = self._done & np.isfinite(columns).all(axis=0)
        good[0] = False
        return columns[0, good] if len(names) == 1 else columns[:, good]

    def _figure(self, title, theme, figsize):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=figsize)
        apply_theme(fig, [ax], check_theme(theme))
        ax.grid(True, **grid_kwargs(theme))
        ax.set_axisbelow(True)
        ax.set_title(self._counted() if title is None else title)
        return fig, ax, theme_colors(theme)

    def histogram(self, name: str, *, bins="auto", title: str | None = None, theme: str = "dark", save=None,
                  dpi: int = 200, show: bool = False, figsize=(9, 5)):
        """Plot how often each value of ``name`` came up, with the middle and where 95 % of the runs lie."""
        values = self._numbers(name)
        self._need(values, 1)
        fig, ax, colors = self._figure(title, theme, figsize)
        ax.hist(values, bins=bins, color=colors[0], alpha=0.55, edgecolor=colors[0])
        low, middle, high = np.percentile(values, [50 - _MOST / 2, 50, 50 + _MOST / 2])
        ax.axvline(middle, color=colors[0], label=f"Median {middle:.5g}")
        ax.axvline(low, color=colors[0], linestyle=":", label=f"{_MOST:g} % from {low:.5g} to {high:.5g}")
        ax.axvline(high, color=colors[0], linestyle=":")
        self._mark(ax.axvline, colors, self._column(name)[0], label=f"Nominal {self._column(name)[0]:.5g}",
                   linestyle="--")
        ax.set_xlabel(name)
        ax.set_ylabel("Runs")
        return self._finish(fig, ax, theme, save, dpi, show)

    def scatter(self, x: str, y: str, *, title: str | None = None, theme: str = "dark", save=None, dpi: int = 200,
                show: bool = False, figsize=(9, 5)):
        """Plot a point for each run. ``x`` and ``y`` are inputs or outputs."""
        fig, ax, colors = self._figure(title, theme, figsize)
        self._points(ax, colors, x, y, self._numbers(x, y))
        return self._finish(fig, ax, theme, save, dpi, show)

    def ellipse(self, x: str, y: str, *, title: str | None = None, theme: str = "dark", save=None, dpi: int = 200,
                show: bool = False, figsize=(7, 7)):
        """Plot a point for each run, and the ellipses that 50 % and 95 % of the runs would lie in.

        They hold for runs that are spread like a normal distribution in both directions.
        Both axes have the same scale.
        """
        found = self._numbers(x, y)
        self._need(found[0], 3)
        fig, ax, colors = self._figure(title, theme, figsize)
        self._points(ax, colors, x, y, found)
        sizes, directions = np.linalg.eigh(np.cov(found))
        angle = np.linspace(0, 2 * np.pi, 361)
        circle = np.array([np.cos(angle), np.sin(angle)])
        for part, style in ((_HALF, "-"), (_MOST, "--")):
            reach = np.sqrt(-2 * np.log(1 - part / 100) * np.clip(sizes, 0, None))
            line = found.mean(axis=1)[:, None] + directions @ (reach[:, None] * circle)
            ax.plot(*line, color=colors[2], linestyle=style, label=f"{part:g} % ellipse")
        ax.set_aspect("equal", adjustable="datalim")
        return self._finish(fig, ax, theme, save, dpi, show)

    def bands(self, name: str, *, title: str | None = None, theme: str = "dark", save=None, dpi: int = 200,
              show: bool = False, figsize=(9, 5)):
        """Plot a trace that was kept: the middle, and where 50 % and 95 % of the runs lie at each time.

        A run that ended earlier is left out from there on.
        """
        values = self._column(name)
        times = self.outputs.get("time")
        if times is None or values.shape != times.shape:
            raise PlotDataError(f"{name!r} is not a trace of one number. Keep it with the word 'trace' in store.")
        runs = np.flatnonzero(self._done)
        ends = np.array([np.nanmax(times[run]) for run in runs])
        grid = times[runs[ends.argmax()]]
        grid = np.unique(grid[~np.isnan(grid)])
        lines = np.array([self._on(grid, times[run], values[run]) for run in runs])
        others = lines[runs != 0]
        self._need(others, 1)
        fig, ax, colors = self._figure(title, theme, figsize)
        some = ~np.isnan(others).all(axis=0)
        grid, others = grid[some], others[:, some]
        for part, alpha in ((_MOST, 0.2), (_HALF, 0.35)):
            low, high = np.nanpercentile(others, [50 - part / 2, 50 + part / 2], axis=0)
            ax.fill_between(grid, low, high, color=colors[0], alpha=alpha, linewidth=0, label=f"{part:g} % of the runs")
        ax.plot(grid, np.nanmedian(others, axis=0), color=colors[0], label="Median")
        if self._done[0]:
            ax.plot(grid, lines[0][some], color=colors[1], linestyle="--", label="Nominal")
        ax.set_xlabel("time")
        ax.set_ylabel(name)
        return self._finish(fig, ax, theme, save, dpi, show)

    @staticmethod
    def _on(grid, times, values):
        kept = ~np.isnan(times)
        return np.interp(grid, times[kept], values[kept], left=np.nan, right=np.nan)

    def influence(self, name: str, *, title: str | None = None, theme: str = "dark", save=None, dpi: int = 200,
                  show: bool = False, figsize=(9, 5)):
        """Plot how closely ``name`` follows each input, from -1 to 1, with the closest at the top.

        It is the rank correlation: 1 where ``name`` always rises with the input, and near 0 where
        the input does not matter, or where ``name`` first rises and then falls with it. An input that
        is a text has no direction, and goes from 0 to 1.
        """
        values = self._numbers(name)
        self._need(values, 3)
        good = self._done & np.isfinite(self._column(name))
        good[0] = False
        found = {each: _follows(self.inputs[each][good], values) for each in self.inputs}
        order = sorted(found, key=lambda each: abs(found[each]))
        fig, ax, colors = self._figure(title, theme, figsize)
        ax.barh(order, [found[each] for each in order],
                color=[colors[0] if found[each] >= 0 else colors[1] for each in order])
        ax.axvline(0.0, color=ax.xaxis.label.get_color(), linewidth=0.8)
        ax.set_xlim(-1.05, 1.05)
        ax.set_xlabel(f"Rank correlation with {name}")
        fig.tight_layout()
        _save_and_show(fig, save, dpi, show)
        return fig, ax

    @staticmethod
    def _need(values, count):
        if len(values) < count:
            raise PlotDataError(f"This plot needs {count} runs or more that worked, beside the first.")

    @staticmethod
    def _mark(draw, colors, *where, **options):
        if np.isfinite(where).all():
            draw(*where, color=colors[1], **options)

    def _points(self, ax, colors, x, y, found):
        self._need(found[0], 1)
        ax.scatter(*found, s=14, color=colors[0], alpha=0.6, linewidths=0)
        self._mark(ax.scatter, colors, self._column(x)[0], self._column(y)[0], s=70, marker="D", label="Nominal",
                   zorder=3)
        ax.set_xlabel(x)
        ax.set_ylabel(y)

    @staticmethod
    def _finish(fig, ax, theme, save, dpi, show):
        if ax.get_legend_handles_labels()[0]:
            style_legend(ax.legend(loc="best"), theme)
        fig.tight_layout()
        _save_and_show(fig, save, dpi, show)
        return fig, ax


class _Group:
    """The group of a study, from a file that is opened for it or from one that is open."""

    def __init__(self, source, group):
        self.source, self.group = source, group

    def __enter__(self):
        self.file = self.source if isinstance(self.source, h5py.File) else opened(self.source, "r")
        return self.file[self.group]

    def __exit__(self, *_):
        if self.file is not self.source:
            self.file.close()


def _ranks(values):
    """The place of each value in the order of all, with the mean place where some are the same."""
    _, which, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[which]


def _follows(given, values):
    ranks = _ranks(values)
    ranks = ranks - ranks.mean()
    whole = (ranks ** 2).sum()
    if not whole:
        return 0.0
    if given.dtype.kind != "f":
        groups = [ranks[given == each] for each in np.unique(given)]
        return float(np.sqrt(sum(len(group) * group.mean() ** 2 for group in groups) / whole))
    others = _ranks(given)
    others = others - others.mean()
    size = (others ** 2).sum()
    return float((ranks * others).sum() / np.sqrt(whole * size)) if size else 0.0
