"""
FullFlow: fluid, thermal, and propulsion network simulation.
"""

__version__ = "6.0.0"

from types import ModuleType as _ModuleType

from fullflow.System import *
from fullflow.Solvers import *
from fullflow.Exports import *
from fullflow.Exceptions import *
from fullflow.plotting.traces import Trace
from fullflow.Studies import *

# Helpers that only the package needs. They stay in their modules.
_HELPERS = (
    "safe_group_name", "write_solution", "write_tables", "write_transient_solution", "dataset_names",
    "hdf5_filename", "hdf5_path", "hdf5_target", "run_group_path", "object_path", "follow_groups",
    "resolve_value", "resolve_numeric", "is_state_like", "is_assignable_state_like", "label_state_refs",
    "CallableLookup", "LookupAttribute", "CallableLookupAttribute", "SequenceAbort", "SequenceCommand",
    "SequenceCondition", "SequenceJump", "SensorCondition", "SensorDataStop", "SensorEvent",
)
_MOVED = {_name: globals()[_name].__module__ for _name in _HELPERS if _name in globals()}

# What ``from fullflow import *`` gives: FullFlow's own classes, and no other
# package, module or constant.
__all__ = sorted(
    _name for _name, _value in globals().items()
    if not _name.startswith("_") and _name not in _MOVED and not isinstance(_value, _ModuleType)
    and isinstance(_value, type) and _value.__module__.startswith("fullflow")
)
for _name in [_name for _name, _value in globals().items()
              if not _name.startswith("_") and _name not in __all__
              and not (isinstance(_value, _ModuleType) and _value.__name__ == "fullflow." + _name)]:
    del globals()[_name]


# What 5.0.1 had and 6.0.0 has not, and the way that takes its place (see the CHANGELOG).
_GONE = {
    "Actuator": "is gone: a model defines the actuator it needs, in a few lines. The CHANGELOG of 6.0.0 has one "
                "that gives the same positions",
    "NaturalConvection": "is gone: use VerticalPlateConvection for a plate that stands upright, or "
                         "HorizontalPlateConvection for one that lies flat",
    "ChurchillChu": "is gone: VerticalPlateConvection gives its numbers, with gravitational_acceleration for gravity",
    "RegularGridInterpolator": "is SciPy's: from scipy.interpolate import RegularGridInterpolator",
    "wrightomega": "is SciPy's: from scipy.special import wrightomega",
}


def __getattr__(name):
    if name in _MOVED:
        raise AttributeError(f"fullflow.{name} is for FullFlow itself: it is in {_MOVED[name]}.")
    if name in _GONE:
        raise AttributeError(f"fullflow.{name} {_GONE[name]}.")
    raise AttributeError(f"module 'fullflow' has no attribute {name!r}")


def _main() -> None:
    """Run the FullFlow command-line entry point."""
    print("FullFlow")
