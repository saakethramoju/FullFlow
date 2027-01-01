"""What can go wrong when a file is read or drawn."""

from fullflow.Exceptions import FullFlowError


class PlotError(FullFlowError):
    """Base of the errors of reading and plotting."""


class DatasetNotFoundError(PlotError):
    """Raised when a dataset or group cannot be found."""


class AmbiguousDatasetError(PlotError):
    """Raised when a short dataset or group name matches more than one object."""


class PlotDataError(PlotError):
    """Raised when selected data cannot be plotted."""


class LinearizationError(PlotError):
    """A saved linearization is missing, ambiguous or malformed."""
