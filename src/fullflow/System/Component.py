from __future__ import annotations

import builtins
import inspect
import sys
import typing
from collections.abc import Mapping
from functools import wraps
from types import UnionType
from typing import TYPE_CHECKING, Annotated, Any, Union, get_args, get_origin

from .State import State, label_state_refs
from .StateArray import StateArray

if TYPE_CHECKING:
    from fullflow.System import Network

try:
    # Names that are only there for type checking are then left as they are written
    from annotationlib import Format
    _ANNOTATIONS = {"annotation_format": Format.FORWARDREF}
except ImportError:
    _ANNOTATIONS = {}


class _Unknown:
    """A name in an annotation that cannot be found, such as one imported for type checking only."""

    def __class_getitem__(cls, item):
        return cls


class _AnnotationNames:
    """Names for an annotation kept as text: the module's own, then FullFlow's and typing's."""

    def __init__(self, namespace: dict[str, Any]) -> None:
        self.namespace = namespace

    def __getitem__(self, name: str) -> Any:
        if name in self.namespace:
            return self.namespace[name]
        if hasattr(builtins, name):
            return getattr(builtins, name)
        if name == "StateArray":
            return StateArray
        return getattr(typing, name, _Unknown)


# Inputs that 6.0.0 renamed: a model that gives the old name is told the new one.
_RENAMED_INPUTS = {
    "VerticalPlateConvection": {"gravity": "gravitational_acceleration"},
    "HorizontalPlateConvection": {"gravity": "gravitational_acceleration"},
    "GasTurbine": {"downstream_pressure": "discharge_pressure"},
    "Bartz": {"chamber_specific_heat_cp": "chamber_specific_heat"},  # the old name
    "CavitatingVenturi": {"is_cavitating": "cavitating"},  # the old name
}


class Component:
    # Transient-only components retain their current output during steady state.
    """Base class for all physical, empirical, control, and helper components."""
    _TRANSIENT_ONLY = False

    _iteration_variable_names: tuple[str, ...] = ()
    _fullflow_setup_cache: tuple[tuple[str, ...], dict[str, Any], dict[str, tuple | None]] | None = None

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        # A ``constraints`` property: the dynamics and balances of the class then hold it too.
        if isinstance(getattr(cls, "constraints", None), property):
            from .constraints import install

            install(cls)
        constructor = cls.__dict__.get("__init__")
        if constructor is None:
            return

        @wraps(constructor)
        def registered_init(self, *args, **kwargs):
            try:
                constructor(self, *args, **kwargs)
            except Exception as error:
                network = self.__dict__.get("network")
                if network is not None and self in network.component_list:
                    network._remove_component(self)
                renamed = _RENAMED_INPUTS.get(cls.__name__, {}) if cls.__module__.startswith("fullflow.") else {}
                old = next((name for name in kwargs if name in renamed), None)
                if isinstance(error, TypeError) and old is not None:
                    raise TypeError(f"{cls.__name__}: {old} is called {renamed[old]} now.") from None
                raise

        cls.__init__ = registered_init

    def __init__(self, name: str, network: Network) -> None:
        self.setup()

    @staticmethod
    def _array_annotation(annotation: Any, namespace: dict[str, Any]) -> tuple | None:
        """Size of an input written as a StateArray, in a tuple. The size is None when none is written."""
        text = annotation if isinstance(annotation, str) else getattr(annotation, "__forward_arg__", None)
        if isinstance(text, str):
            # Annotations are text in a file that starts with `from __future__ import annotations`
            if "StateArray" not in text:
                return None
            try:
                annotation = eval(text, namespace, _AnnotationNames(namespace))
            except Exception:
                return None
            if isinstance(annotation, str):
                # Written in quotes as well
                return None if annotation == text else Component._array_annotation(annotation, namespace)

        origin = get_origin(annotation)
        if annotation is StateArray:
            return (None,)
        if origin is StateArray:
            size = get_args(annotation)
            if not all(type(length) is int and length >= 0 for length in size):
                raise TypeError("has a size that is not whole numbers. Write it as StateArray[3] or StateArray[3, 3].")
            return (size,)
        if origin is Annotated:
            return Component._array_annotation(get_args(annotation)[0], namespace)
        if origin in (Union, UnionType):
            for choice in get_args(annotation):
                array = Component._array_annotation(choice, namespace)
                if array is not None:
                    return array
        return None

    @classmethod
    def _setup_parameters(cls) -> tuple[tuple[str, ...], dict[str, Any], dict[str, tuple | None]]:
        cache = cls.__dict__.get("_fullflow_setup_cache")
        if cache is not None:
            return cache

        signature = inspect.signature(cls.__init__, **_ANNOTATIONS)
        names: list[str] = []
        defaults: dict[str, Any] = {}
        arrays: dict[str, tuple | None] = {}
        namespace = getattr(inspect.unwrap(cls.__init__), "__globals__", {})

        for name, parameter in signature.parameters.items():
            if name in {"self", "name", "network"}:
                continue

            if parameter.kind not in {
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            }:
                continue

            names.append(name)
            if parameter.default is not inspect.Parameter.empty:
                defaults[name] = parameter.default

            try:
                array = cls._array_annotation(parameter.annotation, namespace)
            except TypeError as exc:
                raise TypeError(f"{cls.__name__}: {name} {exc}") from exc
            if array is not None:
                arrays[name] = array[0]

        cache = (tuple(names), defaults, arrays)
        cls._fullflow_setup_cache = cache
        return cache

    def setup(self) -> None:
        """Initialize a subclass instance from its constructor arguments."""
        frame = sys._getframe(1)
        local_vars = frame.f_locals

        try:
            name = local_vars["name"]
            network = local_vars["network"]
        except KeyError as exc:
            raise RuntimeError(
                "Component.setup() must be called directly from a constructor "
                "with `name` and `network` parameters."
            ) from exc

        self._initialize_component(name, network)

        parameters, defaults, arrays = self._setup_parameters()
        for attr_name in parameters:
            if attr_name not in local_vars:
                continue

            value = local_vars[attr_name]
            is_default_value = (
                attr_name in defaults
                and value is defaults[attr_name]
            )
            if attr_name in arrays:
                shape = arrays[attr_name]
                # Left out with no size written, it stays one empty State
                if value is not None or shape is not None:
                    try:
                        value = StateArray.from_input(value, shape)
                    except (TypeError, ValueError) as exc:
                        error = TypeError if isinstance(exc, TypeError) else ValueError
                        raise error(f"{self.name}: {attr_name} {exc}") from exc
            attribute = self._initialize_attribute(value, is_default_value)
            label_state_refs(attribute, f"{self.name}:{attr_name}")
            if isinstance(local_vars[attr_name], State) and attribute is not local_vars[attr_name]:
                # A State that is followed is named in messages as it was before
                local_vars[attr_name]._add_label(f"{self.name}:{attr_name}")
            setattr(self, attr_name, attribute)

    @staticmethod
    def _component_references(value: Any, seen: set[int] | None = None):
        if isinstance(value, Component):
            yield value
            return
        if seen is None:
            seen = set()
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, State):
            if value._expr is None:
                yield from Component._component_references(value._value, seen)
        elif isinstance(value, Mapping):
            for key, item in tuple(value.items()):
                yield from Component._component_references(key, seen)
                yield from Component._component_references(item, seen)
        elif isinstance(value, (list, tuple, set, frozenset)):
            for item in tuple(value):
                yield from Component._component_references(item, seen)

    def _validate_component_reference(
        self, reference: "Component", attribute: str, registered_ids: set[int] | None = None,
    ) -> None:
        if reference.network is not self.network:
            raise ValueError(
                f"{self.name}.{attribute} references {reference.name!r} from another Network. "
                "Referenced Components must belong to the same Network."
            )
        registered = (
            id(reference) in registered_ids
            if registered_ids is not None
            else any(item is reference for item in self.network.component_list)
        )
        if not registered:
            raise ValueError(
                f"{self.name}.{attribute} references {reference.name!r}, "
                "which is no longer registered in this Network."
            )

    def _initialize_attribute(
        self,
        value: Any = None,
        is_default_value: bool = False,
    ) -> Any:
        """Convert numerical inputs to States while retaining Component references."""
        references = tuple(self._component_references(value))
        for reference in references:
            self._validate_component_reference(reference, "constructor input")

        if isinstance(value, Component) or (
            references and isinstance(value, (Mapping, list, tuple, set, frozenset))
        ):
            return value
        if isinstance(value, State) or getattr(type(value), "_fullflow_state_array", False):
            return value

        as_state = getattr(type(value), "as_state", None)
        if callable(as_state):
            return as_state(value)
        return State(value)

    def _initialize_component(self, name: str, network: Network) -> None:
        """Store component identity and register the component with a network."""
        self.name = name
        self.network = network
        self._transient_dt = 0.0
        self.network._add_component(self)


    def _active_in_solver(self, solve_mode: str) -> bool:
        """Return whether this component should run in the requested solver."""
        if bool(getattr(self, "_TRANSIENT_ONLY", False)):
            return solve_mode == "transient"
        return True

    def pre_evaluation(self) -> None:
        """Run pre-residual bookkeeping before component evaluation."""
        pass

    def evaluate_states(self) -> None:
        """Update the component outputs from the current input States."""
        pass

    @property
    def dynamics(self) -> list[tuple]:
        """Dynamic equations owned by this component."""
        return []

    @property
    def balances(self) -> list[tuple]:
        """Algebraic equations owned by this component."""
        return []

    def set_transient_context(self, *, dt: float) -> None:
        """Receive timestep context from the transient solver."""
        self._transient_dt = float(dt)

    @property
    def dt(self) -> float:
        """Most recent transient timestep supplied by the solver."""
        return self._transient_dt

    @property
    def ignored_export_attributes(self) -> set[str]:
        """Attribute names to omit from HDF5/record exports for this component."""
        return set()

    @property
    def _export_attributes(self) -> dict[str, Any]:
        """Additional attributes to include in solution exports."""
        return {}

    def _printed_attributes(self) -> dict[str, Any]:
        """The attributes that print() writes out: the ones a result holds for the component."""
        from fullflow.Solvers.said import NAME, says

        hidden = {"name", "network"} | self.ignored_export_attributes
        if says(self):
            hidden.add(NAME)
        printed = dict(self.__dict__)
        for name, value in dict(self._export_attributes).items():
            printed.setdefault(str(name), value)
        return {
            name: value for name, value in printed.items()
            if not name.startswith("_") and name not in hidden
        }

    def __str__(self) -> str:
        from .Display import text

        return text(self)

    def __rich__(self):
        from rich.text import Text

        from .Display import table

        # A component that writes itself out its own way is printed that way
        return table(self) if type(self).__str__ is Component.__str__ else Text(str(self))

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"
