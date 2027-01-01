from __future__ import annotations

from collections.abc import Mapping
from operator import attrgetter
from typing import TYPE_CHECKING, Any

from .State import State, is_state_like, label_state_refs
from .Component import Component
from fullflow.Solvers import clock as _clock
from fullflow.Exports.HDF5 import safe_group_name, write_solution

_name_of = attrgetter("name")

if TYPE_CHECKING:
    from fullflow.System import Balance, Component, State


_PLAIN_EXPORT_TYPES = frozenset((float, int, str, bool, type(None)))
_KEPT_KINDS = frozenset((list, tuple, dict))


class _NetworkSnapshot:
    """Reusable initial operating point for one unchanged Network."""

    def __init__(self, network, cache=None):
        """``cache``, a runtime cache of ``network`` that is current, knows its States: they are not looked for again."""
        from fullflow.Solvers.linearization.checkpoints import OperatingCheckpoint
        from fullflow.Solvers.linearization.checkpoints import _copy, _field_names

        network._validate_component_references()
        self.network = network
        self.version = network._version
        self.components = tuple(network.component_list)
        self.balances = tuple(network.balance_list)
        self.operating_point = OperatingCheckpoint(network, cache, capture_signature=False)
        self.state_references = []
        self.runtime_attributes = []
        for obj, captured in self.operating_point.attributes:
            names = set(_field_names(obj))
            if hasattr(obj, "__dict__"):
                names.update(vars(obj))
            references = {}
            for name in names:
                try:
                    value = getattr(obj, name)
                except Exception:
                    continue
                if is_state_like(value) and not isinstance(value, Component):
                    self.state_references.append((obj, name, value))
                elif name not in captured and value is not network:
                    references[name] = value
            self.runtime_attributes.append((obj, frozenset(names), references))
        self.state_configuration = {
            state: (state._expr, state._lower_bound, state._upper_bound, state._keep_feasible)
            for state in self.operating_point.states.states if isinstance(state, State)
        }
        self.sensor_events = _copy(network.sensor_event_list)
        # Where the run that the Sensors and Sequences remember ended: see ``Network.went_on``.
        self.run_ended = network.__dict__.get("_run_ended")
        # The rates of its last step, which a run that goes on from here starts from: see ``RateContext.ending``.
        context = network.__dict__.get("_rate_context")
        self.rates = None if context is None else (context.ending(), context.equations)

    def restore(self, network):
        from fullflow.Solvers.linearization.checkpoints import _copy, _field_names

        if network is not self.network:
            raise ValueError("A Network snapshot can only restore its original Network.")
        if (network._version != self.version
                or any(a is not b for a, b in zip(network.component_list, self.components))
                or len(network.component_list) != len(self.components)
                or any(a is not b for a, b in zip(network.balance_list, self.balances))
                or len(network.balance_list) != len(self.balances)):
            raise ValueError("Cannot restore after changing Network structure.")
        self.operating_point.restore()
        for obj, names, references in reversed(self.runtime_attributes):
            current = vars(obj) if hasattr(obj, "__dict__") else {}
            current_names = set(_field_names(obj)) | set(current)
            # The grouped-equation cache follows the structure, which a restore keeps.
            for name in current_names - names - {"_fullflow_equation_layouts"}:
                if name in current:
                    del current[name]
                else:
                    delattr(obj, name)
            frozen = bool(getattr(getattr(type(obj), "__dataclass_params__", None), "frozen", False))
            for name, value in references.items():
                if getattr(obj, name, None) is not value:
                    if frozen:
                        object.__setattr__(obj, name, value)
                    else:
                        setattr(obj, name, value)
        for owner, name, state in self.state_references:
            if getattr(owner, name, None) is not state:
                object.__setattr__(owner, name, state)
        for state, (expression, lower, upper, feasible) in self.state_configuration.items():
            state._expr = expression
            state._lower_bound = lower
            state._upper_bound = upper
            state._keep_feasible = feasible
        network.sensor_event_list = _copy(self.sensor_events)
        if self.run_ended is None:
            network.__dict__.pop("_run_ended", None)
        else:
            network._run_ended = self.run_ended
        self._refresh_uncopied_results(network)
        network._validate_component_references()

    def _refresh_uncopied_results(self, network):
        """Have each Lookup whose result could not be copied work it out again.

        A snapshot holds such a result as the object itself, so the object is as
        its last update left it, while the Lookup's restored memory says it holds
        what the restored inputs gave. Marked as moved, it is updated to them.
        """
        from fullflow.Solvers.state_copy import _deep_copied

        values = self.operating_point.states.values
        for component in network.component_list:
            moved = getattr(type(component), "_result_moved", None)
            output = component.__dict__.get("output")
            if moved is None or not isinstance(output, State):
                continue
            kept = values.get(output)
            if kept is not None and kept[0] is output._value and _deep_copied(kept[0]):
                moved(component)


class Network:
    """Container for a complete FullFlow simulation model."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.time = State(0.0)
        self.time._add_label(f"{self.name}:time")
        self.component_list: list[Component] = []
        self.balance_list: list[Balance] = []
        self.tracked_state_list: list[dict[str, Any]] = []
        self.sensor_event_list: list[Any] = []
        self._version = 0

    def check(self) -> None:
        """Print problems found in the equations near the current operating point."""
        from fullflow.Solvers.check import check

        check(self)

    def snapshot(self):
        """Capture a reusable initial operating point, including Component runtime state."""
        return _NetworkSnapshot(self)

    def restore(self, snapshot) -> None:
        """Restore a snapshot without replacing registered Components or States."""
        if not isinstance(snapshot, _NetworkSnapshot):
            raise TypeError("Network.restore() expects a snapshot from Network.snapshot().")
        snapshot.restore(self)
        rates = self.__dict__.get("_rate_context")
        if rates is not None:
            rates.invalidate()
            if snapshot.rates is not None and snapshot.rates[0] is not None:
                rates.go_on(snapshot.rates[0])
                rates.equations = snapshot.rates[1]

    def _mark_structure_changed(self) -> None:
        self._version += 1

    def _add_unique(self, item: Any, item_list: list[Any]) -> None:
        if item not in item_list:
            name = safe_group_name(item.name)
            names = self._owner_names()
            if name in names:
                names = self._owner_names(again=True)
                if name in names:
                    raise ValueError(f"{self.name}: duplicate {type(item).__name__} name {item.name!r}.")
            item_list.append(item)
            names.add(name)
            held = self.__dict__["_names_held"]
            held[0 if item_list is self.component_list else 1].append(item.name)
            self._mark_structure_changed()

    def _owner_names(self, again: bool = False) -> set[str]:
        """The export names of the components and balances, kept between additions.

        Kept while every one has the name it had, so that a large network is made in a time
        that grows with its size. A name found there is looked for ``again`` before it is refused.
        """
        held = self.__dict__.get("_names_held")
        components = list(map(_name_of, self.component_list))
        balances = list(map(_name_of, self.balance_list))
        if again or held is None or held[0] != components or held[1] != balances:
            held = self.__dict__["_names_held"] = [
                components, balances, set(map(safe_group_name, components + balances))]
        return held[2]

    def _add_component(self, component: Component) -> None:
        self._add_unique(component, self.component_list)

    def _remove_component(self, component: Component) -> None:
        if component not in self.component_list:
            raise ValueError(
                f"Component {component.name!r} is not registered with network {self.name!r}."
            )
        self.component_list.remove(component)
        self._mark_structure_changed()

    def _validate_export_names(self) -> None:
        checked = (
            [owner.name for owner in self.component_list + self.balance_list],
            [track["name"] for track in self.tracked_state_list],
        )
        if checked == self.__dict__.get("_valid_export_names"):
            return
        for names in checked:
            seen = set()
            for name in names:
                key = safe_group_name(name)
                if key in seen:
                    raise ValueError(f"{self.name}: duplicate export name {name!r}.")
                seen.add(key)
        self._valid_export_names = checked

    def _validate_component_references(self) -> None:
        """Reject cross-network or stale Component references before solving."""
        self._validate_export_names()
        registered_ids = {id(component) for component in self.component_list}
        for owner in self.component_list:
            for name, value in tuple(owner.__dict__.items()):
                if name in ("name", "network"):
                    continue
                for reference in Component._component_references(value):
                    owner._validate_component_reference(reference, name, registered_ids)

    def _add_balance(self, balance: Balance) -> None:
        self._add_unique(balance, self.balance_list)


    def _sensor_components(self) -> list[Any]:
        """Return registered Sensor-like components without touching dynamic instance attributes."""
        return [
            component
            for component in self.component_list
            if callable(getattr(type(component), "_check_conditions", None))
        ]

    def _goes_on(self) -> bool:
        """Whether a transient run starts where the last one ended, so that it goes on as one run does.

        What the Sensors saw and the Sequences did is then the run's own: a valve that a Sensor
        closed stays closed. A run that starts at another time, as after the time was set back,
        starts without it. A snapshot keeps where its run had ended, with what it remembered.
        """
        return self.__dict__.get("_run_ended") == (float(self.time.value), self._version)

    def _ended_run(self, ended: bool, began: float | None = None) -> None:
        """Note where a transient run ended, so that the next one can go on from there.

        A solve that failed on its way ended where it stopped, with what its Sensors and
        Sequences had seen until then. One that failed before it moved, as on its
        arguments, leaves the note as it was.
        """
        if ended or began is None or float(self.time.value) != began:
            self._run_ended = (float(self.time.value), self._version)

    def _reset_sensor_events(self) -> None:
        """Clear transient sensor events before a new run."""
        self.sensor_event_list = []

    def _initialize_sensor_conditions(self, time_value: float | None = None) -> None:
        """Prime Sensor condition crossing memory without logging events."""
        if time_value is None:
            time_value = float(self.time.value)

        for sensor in self._sensor_components():
            reset = getattr(type(sensor), "_reset_condition_history", None)
            if callable(reset):
                reset(sensor, float(time_value))

    def _check_sensor_conditions(self, time_value: float | None = None) -> list[Any]:
        """Check all Sensor condition traces and append any new events."""
        if time_value is None:
            time_value = float(self.time.value)

        events: list[Any] = []
        for sensor in self._sensor_components():
            check = getattr(type(sensor), "_check_conditions", None)
            if not callable(check):
                continue
            sensor_events = list(check(sensor, float(time_value)) or [])
            events.extend(sensor_events)

        self.sensor_event_list.extend(events)
        return events

    def _sensor_event_records(self) -> list[dict[str, Any]]:
        """Return sparse Sensor condition events for HDF5 export."""
        rows: list[dict[str, Any]] = []
        for event in self.sensor_event_list:
            as_record = getattr(event, "as_record", None)
            if callable(as_record):
                rows.append(dict(as_record()))
            elif isinstance(event, dict):
                rows.append(dict(event))
            else:
                rows.append({"event": str(event)})
        return rows

    def _sensor_condition_trace_records(self) -> list[dict[str, Any]]:
        """Return Sensor condition trace definitions for HDF5 export."""
        rows: list[dict[str, Any]] = []
        for sensor in self._sensor_components():
            for condition in getattr(sensor, "conditions", ()) or ():
                trace = getattr(condition, "trace", None)
                if trace is None:
                    continue
                rows.append(
                    {
                        "sensor": getattr(sensor, "name", "sensor"),
                        "trace": getattr(trace, "name", "condition"),
                        "role": getattr(condition, "role", getattr(trace, "role", "")),
                        "action": getattr(condition, "action", ""),
                        "trigger_all": bool(getattr(condition, "trigger_all", False)),
                        "x": getattr(trace, "x", []),
                        "y": getattr(trace, "y", []),
                    }
                )
        return rows

    def _sequence_components(self) -> list[Any]:
        """Return registered Sequence-like components without dynamic attribute lookup."""
        return [
            component
            for component in self.component_list
            if callable(getattr(type(component), "_command_trace_records", None))
        ]

    def _sequence_command_trace_records(self) -> list[dict[str, Any]]:
        """Return Sequence command trace definitions for HDF5 export."""
        rows: list[dict[str, Any]] = []
        for sequence in self._sequence_components():
            _command_trace_records = getattr(type(sequence), "_command_trace_records", None)
            if callable(_command_trace_records):
                rows.extend(_command_trace_records(sequence) or [])
        return rows

    def _activate_sequence_conditions(self, events: list[Any]) -> None:
        """Activate Sequence commands and abort rules that depend on Sensor events."""
        if not events:
            return

        for sequence in self._sequence_components():
            activate = getattr(type(sequence), "_activate_condition_commands", None)
            if callable(activate):
                activate(sequence, events)

            activate_abort = getattr(type(sequence), "_activate_condition_aborts", None)
            if callable(activate_abort):
                activate_abort(sequence, events)

    def _reset_sequence_aborts(self, commands: bool = True) -> None:
        """Reset one-run Sequence command and abort history before a transient run.

        ``commands`` False is for a run that goes on from the last one: its aborts stay as
        they were, and one that ended the last run is due again, so that it ends this one.
        """
        for sequence in self._sequence_components():
            if not commands:
                go_on = getattr(type(sequence), "_go_on_aborts", None)
                if callable(go_on):
                    go_on(sequence)
                continue
            reset_commands = getattr(type(sequence), "_reset_command_history", None)
            if callable(reset_commands):
                reset_commands(sequence)

            reset_aborts = getattr(type(sequence), "_reset_abort_history", None)
            if callable(reset_aborts):
                reset_aborts(sequence)

    def _next_sequence_abort_time(self, current_time: float | None = None) -> float | None:
        """Return the next clean abort time requested by any Sequence."""
        if current_time is None:
            current_time = float(self.time.value)

        candidates: list[float] = []
        for sequence in self._sequence_components():
            _next_abort_time = getattr(type(sequence), "_next_abort_time", None)
            if not callable(_next_abort_time):
                continue
            value = _next_abort_time(sequence, float(current_time))
            if value is None:
                continue
            try:
                value = float(value)
            except Exception:
                continue
            candidates.append(value)

        if not candidates:
            return None
        return min(candidates)

    def _check_sequence_abort(self, time_value: float | None = None) -> dict[str, Any] | None:
        """Return a clean abort record if any Sequence abort rule is due."""
        if time_value is None:
            time_value = float(self.time.value)

        abort_records: list[dict[str, Any]] = []
        for sequence in self._sequence_components():
            _check_abort = getattr(type(sequence), "_check_abort", None)
            if not callable(_check_abort):
                continue
            record = _check_abort(sequence, float(time_value))
            if record:
                abort_records.append(dict(record))

        if not abort_records:
            return None
        return min(abort_records, key=lambda row: float(row.get("time", time_value)))

    def track(
        self,
        name: str,
        value: Any,
        attributes: str | list[str] | tuple[str, ...] | dict[str, str] | None = None,
        items: str | list[str] | tuple[str, ...] | dict[str, str] | None = None,
        minimum: float | None = None,
        maximum: float | None = None,
        max_items: int | None = None,
        flatten: bool = True,
    ) -> Any:
        """Register a state-like object for named export and plotting."""
        if any(safe_group_name(track["name"]) == safe_group_name(name) for track in self.tracked_state_list):
            raise ValueError(f"{self.name}: duplicate track name {name!r}.")
        label_state_refs(value, f"track:{name}")

        # A new track changes the export layout, not what the running model has seen.
        continuing = self.__dict__.get("_run_ended") is not None and self._goes_on()
        self.tracked_state_list.append(
            {
                "name": name,
                "value": value,
                "attributes": attributes,
                "items": items,
                "minimum": minimum,
                "maximum": maximum,
                "max_items": max_items,
                "flatten": flatten,
            }
        )
        self._mark_structure_changed()
        if continuing:
            self._ended_run(True)
        return value

    @property
    def components(self) -> list[str]:
        return [component.name for component in self.component_list]

    @property
    def balances(self) -> list[str]:
        return [balance.name for balance in self.balance_list]

    @staticmethod
    def _safe_value(value: Any) -> Any:
        kind = type(value)
        if kind in _PLAIN_EXPORT_TYPES:
            return value
        if kind is State:
            if value._expr is None and value._value is None:
                return "<uninitialized>"
            try:
                inner = value.value
                if type(inner) in _PLAIN_EXPORT_TYPES:
                    return inner
                return Network._safe_value(inner)
            except Exception:
                return "<unavailable>"
        if isinstance(value, Component):
            return f"<{type(value).__name__}: {value.name}>"
        if is_state_like(value):
            if not value.is_assigned:
                return "<uninitialized>"
            try:
                inner = value.value
                if type(inner) in _PLAIN_EXPORT_TYPES:
                    return inner
                from fullflow.Solvers.state_copy import model_object

                # What a Lookup gives, as a fluid, is held as it always was.
                return inner if model_object(inner) else Network._safe_value(inner)
            except Exception:
                return "<unavailable>"

        if isinstance(value, list):
            return [Network._safe_value(item) for item in tuple(value)]

        if isinstance(value, tuple):
            return tuple(Network._safe_value(item) for item in value)

        if isinstance(value, dict):
            return {
                key: Network._safe_value(item)
                for key, item in tuple(value.items())
            }

        from fullflow.Solvers.state_copy import held_copy, model_object

        # An object of the model's own may be changed in place: the record holds what it holds now.
        return held_copy(value) if model_object(value) else value

    @staticmethod
    def _selection_map(
        selection: str | list[str] | tuple[str, ...] | dict[str, str] | None,
    ) -> dict[str, str]:
        if selection is None:
            return {}

        if isinstance(selection, str):
            return {selection: selection}

        if isinstance(selection, dict):
            return dict(selection)

        return {name: name for name in selection}

    @staticmethod
    def _object_attribute(value: Any, attribute: str) -> Any:
        current = value

        for name in attribute.split("."):
            current = getattr(current, name)

        return current

    @staticmethod
    def _filtered_items(
        values: Any,
        minimum: float | None = None,
        maximum: float | None = None,
        max_items: int | None = None,
    ) -> dict[Any, Any]:
        if isinstance(values, Mapping):
            items = dict(values)
        else:
            items = dict(values)

        if minimum is not None or maximum is not None:
            filtered_items = {}

            for key, value in items.items():
                try:
                    if minimum is not None and value < minimum:
                        continue

                    if maximum is not None and value > maximum:
                        continue
                except Exception:
                    continue

                filtered_items[key] = value

            items = filtered_items

        def sort_key(pair: tuple[Any, Any]) -> float:
            try:
                return abs(float(pair[1]))
            except Exception:
                return 0.0

        items = dict(
            sorted(
                items.items(),
                key=sort_key,
                reverse=True,
            )
        )

        if max_items is not None:
            items = dict(list(items.items())[:max_items])

        return items

    def _tracked_value(self, tracked: dict[str, Any]) -> Any:
        source = tracked["value"]
        value = self._safe_value(source)
        attributes = tracked["attributes"]
        items = tracked["items"]

        if attributes is None and items is None:
            return value

        if is_state_like(source):
            try:
                source = source.value
            except Exception:
                pass
        attribute_source = source if isinstance(source, Component) else value
        data: dict[str, Any] = {}

        for label, attribute in self._selection_map(attributes).items():
            try:
                data[label] = self._safe_value(self._object_attribute(attribute_source, attribute))
            except Exception:
                data[label] = "<unavailable>"

        for label, attribute in self._selection_map(items).items():
            try:
                item_values = self._object_attribute(attribute_source, attribute)
                data[label] = self._filtered_items(
                    item_values,
                    minimum=tracked["minimum"],
                    maximum=tracked["maximum"],
                    max_items=tracked["max_items"],
                )
            except Exception:
                data[label] = "<unavailable>"

        return data

    @staticmethod
    def _append_record(
        records: list[dict[str, Any]],
        owner_name: str,
        owner_type: str,
        attribute: str,
        value: Any,
    ) -> None:
        records.append(
            {
                "component_name": owner_name,
                "component_type": owner_type,
                "attribute": attribute,
                "value": value,
            }
        )

    def _append_tracked_records(
        self,
        records: list[dict[str, Any]],
        name: str,
        value: Any,
        flatten: bool,
        prefix: str | None = None,
    ) -> None:
        attribute = name if prefix is None else f"{prefix}.{name}"

        if flatten and isinstance(value, dict):
            for key, item in tuple(value.items()):
                self._append_tracked_records(
                    records,
                    str(key),
                    item,
                    flatten=True,
                    prefix=attribute,
                )
            return

        self._append_record(
            records,
            self.name,
            "TrackedState",
            attribute,
            self._safe_value(value),
        )

    def _export_owners(self):
        """Each Component and Balance with the attributes its records leave out, in record order."""
        from fullflow.Solvers.said import NAME, says

        for component in self.component_list:
            ignored = {"name", "network"} | component.ignored_export_attributes
            if says(component):
                # What a component says at a point is told when the solve ends, and not kept.
                ignored.add(NAME)
            yield component, ignored
        for balance in self.balance_list:
            yield balance, {"name", "network"}

    @staticmethod
    def _export_items(owner: Any, ignored_attributes: set[str]):
        """``(attribute, value, listed)`` for each record of ``owner``; listed ones come from ``_export_attributes``."""
        for attr_name, attr_value in tuple(owner.__dict__.items()):
            if attr_name in ignored_attributes or attr_name.startswith("_"):
                continue
            yield attr_name, attr_value, False

        # Include virtual attributes supplied specifically for export.
        _export_attributes = getattr(owner, "_export_attributes", {})
        if callable(_export_attributes):
            _export_attributes = _export_attributes()

        for attr_name, attr_value in dict(_export_attributes).items():
            if attr_name in ignored_attributes or attr_name.startswith("_"):
                continue
            yield str(attr_name), attr_value, True

    @staticmethod
    def _held(value: Any) -> Any:
        """What a record of ``value`` is made of: the value of a State that holds one, or ``value`` itself."""
        if type(value) is State and value._expr is None and value._array_shape is None:
            return value._value
        return value

    def _export_owner(
        self,
        owner: Any,
        records: list[dict[str, Any]],
        ignored_attributes: set[str],
        kept=None,
    ) -> None:
        owner_name = owner.name
        owner_type = owner.__class__.__name__
        safe_value = self._safe_value
        append = records.append
        tables = ()
        if kept is not None:
            # The attributes that held a list, a tuple or a dictionary when the run first came by: one
            # that is as it was at the point before is not gone through again.
            tables = kept.owners.get(id(owner))
            if tables is None:
                tables = kept.owners[id(owner)] = frozenset(
                    name for name, value in owner.__dict__.items() if type(self._held(value)) in _KEPT_KINDS)
        # The loop of ``_export_items``, written out: this runs for every step that Python takes.
        for attr_name, attr_value in tuple(owner.__dict__.items()):
            if attr_name in ignored_attributes or attr_name.startswith("_"):
                continue
            if attr_name in tables:
                held = self._held(attr_value)
                value = kept.copy((id(owner), attr_name), held) if type(held) in _KEPT_KINDS else None
                if value is None:
                    value = safe_value(attr_value)
            else:
                value = safe_value(attr_value)
            append({
                "component_name": owner_name,
                "component_type": owner_type,
                "attribute": attr_name,
                "value": value,
            })

        _export_attributes = getattr(owner, "_export_attributes", {})
        if callable(_export_attributes):
            _export_attributes = _export_attributes()

        for attr_name, attr_value in dict(_export_attributes).items():
            if attr_name in ignored_attributes or attr_name.startswith("_"):
                continue
            append({
                "component_name": owner_name,
                "component_type": owner_type,
                "attribute": str(attr_name),
                "value": safe_value(attr_value),
            })

    def _tracked_records(self) -> list[dict[str, Any]]:
        """Return only user-tracked records for transient history export."""
        records: list[dict[str, Any]] = []

        for tracked in self.tracked_state_list:
            self._append_tracked_records(
                records,
                tracked["name"],
                self._tracked_value(tracked),
                flatten=tracked["flatten"],
            )

        return records

    @_clock.timed(_clock.SAVING)
    def _save_records(
        self,
        filename: str | None = None,
        group_path: str = "steady_state",
        metadata: dict[str, Any] | None = None,
        kept=None,
    ):
        """Write network, steady-state, or transient results to an HDF5 file.

        ``kept`` holds one copy of a plain list, tuple or dictionary for the points at which it is the same.
        """
        self._validate_export_names()
        records: list[dict[str, Any]] = []

        for owner, ignored in self._export_owners():
            self._export_owner(owner, records, ignored, kept)

        records.extend(self._tracked_records())

        if filename is not None:
            write_solution(
                filename,
                records,
                network_name=self.name,
                group_path=group_path,
                metadata=metadata,
            )

        return records

    def load(self, filename, time: float | None = None) -> int:
        """Load matching States at the end of a run or a saved time. Count each State once, apart from the clock."""
        from fullflow.Exports.loading import load

        return load(self, filename, time)

    def save(
        self,
        filename: str | None = None,
        group_path: str = "steady_state",
        metadata: dict[str, Any] | None = None,
    ):
        """Export the current network and return its organized values."""
        from fullflow.Solvers.results import steady_result

        records = self._save_records(filename=filename, group_path=group_path, metadata=metadata)
        result = steady_result(records, network=self, metadata=metadata)
        result["history"] = "snapshot"
        result["solver"]["success"] = None
        result["solver"]["message"] = "Current network values (no solve performed)"
        return result

    def __str__(self) -> str:
        lines = [
            f"Network: {self.name}",
            f"Components ({len(self.component_list)}):",
        ]
        lines.extend(
            f"  ├─ [{component.__class__.__name__}]: {component.name}"
            for component in self.component_list
        )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"Network(name={self.name!r}, components={len(self.component_list)})"
