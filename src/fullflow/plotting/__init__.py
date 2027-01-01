"""Plots, traces and map files.

    import fullflow.plotting as fplt

    run = fplt.open("Hotfire.h5")
    run.plot(x="time", y="Chamber Pressure")
    fplt.show()
"""

from fullflow import __version__
from fullflow.Exports.maps import Axis, MapGenerationError, MapOutputError, generate_map

from .command import main
from .errors import (AmbiguousDatasetError, DatasetNotFoundError, PlotError, LinearizationError,
                     PlotDataError)
from .figures import bode
from .files import H5File, list, map, open, plot, read, show, time, trace, tree, values, write_traces
from .linearizations import Linearization
from .studies import Study
from .traces import VALID_TRACE_ROLES, TimeAxis, Trace

__all__ = [
    "__version__",
    "PlotError",
    "DatasetNotFoundError",
    "AmbiguousDatasetError",
    "PlotDataError",
    "LinearizationError",
    "Linearization",
    "TimeAxis",
    "Trace",
    "VALID_TRACE_ROLES",
    "H5File",
    "Study",
    "open",
    "tree",
    "list",
    "read",
    "values",
    "time",
    "trace",
    "plot",
    "map",
    "bode",
    "write_traces",
    "show",
    "Axis",
    "MapGenerationError",
    "MapOutputError",
    "generate_map",
    "main",
]
