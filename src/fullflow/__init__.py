"""
FullFlow: fluid, thermal, and propulsion network simulation.
"""

__version__ = "5.0.0"

from fullflow.System import *
from fullflow.Solvers import *
from fullflow.Exports import *
from fullflow.Exceptions import *


def __getattr__(name):
    # Re-exported names whose modules are slow to import, loaded on first use.
    if name == "Trace":
        from fullplot import Trace
        return Trace
    if name == "RegularGridInterpolator":
        from scipy.interpolate import RegularGridInterpolator
        return RegularGridInterpolator
    if name == "wrightomega":
        from scipy.special import wrightomega
        return wrightomega
    raise AttributeError(f"module 'fullflow' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | {"Trace", "RegularGridInterpolator", "wrightomega"})


def main() -> None:
    """Run the FullFlow command-line entry point."""
    print("FullFlow")
