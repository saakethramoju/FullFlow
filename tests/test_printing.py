"""A printed Component is a table of its attributes, whatever they hold.

Each row has the name of an attribute, its kind and its value. The rows are the
attributes that a result holds for the component, so its name, its network and what it
keeps for itself are left out. Printing reads the model and changes nothing in it.
"""

import collections
import io
import sys

import numpy as np
import pytest

from fullflow import Component, Lookup, Network, State, StateArray, Transient
from fullflow.Engine import runtime
from fullflow.System import Display


class Gas:
    pass


class Everything(Component):
    """One attribute of every kind."""

    def __init__(
        self,
        name: str,
        network: Network,
        pressure: State,
        temperature: State = 293.15,
        mass_flow: State = None,
        open: State = True,
        label: State = "oxidizer line",
        position: StateArray[3] = (0.0, 0.0, 1.2),
        force: StateArray[3] = None,
        inertia: StateArray[3, 3] = None,
        partly: StateArray[3] = None,
        cells: StateArray = None,
        rotation: State = None,
        speed: State = None,
        table: State = None,
        upstream: Component = None,
        parts: list = None,
        ports: list = None,
        settings: dict = None,
        gas: State = None,
        curve: State = None,
        broken: State = None,
        hidden: State = 1.0,
    ):
        self.setup()
        self.area = 1.0e-4
        self.steps = 12
        self.note = "set after setup()"
        self.weights = np.linspace(0.0, 1.0, 5)
        self.history = collections.deque([1.0, 2.0, 3.0], maxlen=5)
        self.unset = None
        self._private = "kept to itself"

    @property
    def ignored_export_attributes(self):
        return {"hidden"}

    @property
    def export_attributes(self):
        return {"margin": State(0.25)}


def table(time):
    return {"gain": 2.0 * time}


def model():
    network = Network("Feed System")
    tank = Everything("Tank A", network, pressure=State(2.5e6))
    velocity = StateArray.full(3, 2.0)
    lookup = Lookup("Table", network, table, time=State(0.5), outputs=("gain",))
    line = Everything(
        "Main Line", network,
        pressure=State(2.5e6, bounds=(0.0, 1.0e7)),
        mass_flow=State(bounds=(0.0, None)),
        force=2.0 * velocity,
        inertia=np.diag([120.5, 120.5, 3.25]),
        partly=StateArray([State(1.0), State(), State(3.0)]),
        cells=np.linspace(280.0, 320.0, 40),
        rotation=State(np.eye(3)),
        speed=velocity.norm(),
        table=np.arange(1000.0).reshape(50, 20),
        upstream=tank,
        parts=[tank, tank],
        ports=[(State(0.12), StateArray([0.0, 0.0, 1.2])), (State(0.3), np.array([0.0, 0.1, 0.0]))],
        settings={"mode": "blowdown", "limits": (0.0, 1.0), "tank": tank, "many": list(range(20))},
        gas=State(Gas()),
        curve=lookup.gain,
        broken=State(1.0) / State(0.0),
    )
    return network, tank, line, lookup


def cells(component):
    return {name: (kind, value, bounds) for name, kind, value, bounds in Display.rows(component)}


def test_every_kind_of_attribute_has_a_row():
    _, tank, line, _ = model()
    assert cells(line) == {
        "pressure": ("State", "2.5e+06", "0 to 1e+07"),
        "temperature": ("State", "293.15", ""),
        "mass_flow": ("State", "empty", "at least 0"),
        "open": ("State", "True", ""),
        "label": ("State of text", "'oxidizer line'", ""),
        "position": ("StateArray[3]", "[0, 0, 1.2]", ""),
        "force": ("StateArray[3], derived", "[4, 4, 4]", ""),
        "inertia": ("StateArray[3, 3]", "[[120.5,     0,     0],\n [    0, 120.5,     0],\n [    0,     0,  3.25]]", ""),
        "partly": ("StateArray[3]", "[1, empty, 3]", ""),
        "cells": ("StateArray[40]", "min 280, max 320, mean 300", ""),
        "rotation": ("State of array[3, 3]", "[[1, 0, 0],\n [0, 1, 0],\n [0, 0, 1]]", ""),
        "speed": ("State, derived", "3.4641", ""),
        "table": ("State of array[50, 20]", "min 0, max 999, mean 499.5", ""),
        "upstream": ("Component", "Tank A (Everything)", ""),
        "parts": ("list", "[Tank A, Tank A]", ""),
        "ports": ("State of list", "[(0.12, [0, 0, 1.2]), (0.3, [0, 0.1, 0])]", ""),
        "settings": (
            "dict",
            "{'mode': 'blowdown', 'limits': (0, 1), 'tank': Tank A, 'many': [0, 1, 2, 3, 4, 5, ... 14 more]}",
            "",
        ),
        "gas": ("State of Gas", "Gas", ""),
        "curve": ("State, derived", "1", ""),
        "broken": ("State, derived", "cannot be read (ZeroDivisionError)", ""),
        "area": ("float", "0.0001", ""),
        "steps": ("int", "12", ""),
        "note": ("text", "'set after setup()'", ""),
        "weights": ("array[5]", "[0, 0.25, 0.5, 0.75, 1]", ""),
        "history": ("deque", "[1, 2, 3]", ""),
        "unset": ("None", "None", ""),
        "margin": ("State", "0.25", ""),
    }

    # What was left out is empty, with the size it was written with
    left_out = cells(tank)
    assert left_out["force"] == ("StateArray[3]", "empty", "")
    assert left_out["inertia"] == ("StateArray[3, 3]", "empty", "")
    assert left_out["cells"] == ("State", "empty", "")
    assert left_out["upstream"] == ("State", "empty", "")


def test_the_name_the_network_and_what_a_component_keeps_for_itself_are_left_out():
    _, tank, line, _ = model()
    for component in (tank, line):
        printed = str(component)
        names = [row[0] for row in Display.rows(component)]
        assert not {"name", "network", "hidden", "_private", "_transient_dt"} & set(names)
        assert "_transient_dt" not in printed and "_private" not in printed and "network" not in printed
        assert printed.splitlines()[0].strip() == f"Component {component.name} (Everything)"

    printed = str(line)
    for words in ("Attribute", "Kind", "Value", "Bounds", "StateArray[3, 3]", "at least 0", "Tank A (Everything)"):
        assert words in printed
    # No column for bounds where no attribute has any
    assert "Bounds" not in str(tank)


def test_a_component_with_no_attributes_is_its_first_line():
    assert str(Component("Bare", Network("Bare"))) == "Component Bare (Component)"


def test_printing_does_not_fail_where_a_value_cannot_be_read():
    network = Network("Early")
    rotation = State()
    arm = StateArray([State(), State(), State()])
    turned = Everything("Turned", network, pressure=rotation.T @ arm, speed=arm.norm(), force=rotation @ arm)

    printed = cells(turned)
    assert printed["pressure"] == ("State, derived", "empty", "")
    assert printed["speed"] == ("State, derived", "empty", "")
    assert printed["force"] == ("StateArray[3], derived", "empty", "")
    assert "empty" in str(turned)


@pytest.mark.parametrize("value, kind, text", [
    (np.float64(2.5), "State", "2.5"),
    (7, "State", "7"),
    (float("nan"), "State", "nan"),
    (-0.0, "State", "0"),
    (float("inf"), "State", "inf"),
    (1.0e-12, "State", "1e-12"),
    (123456789.0, "State", "1.23457e+08"),
    ("x" * 200, "State of text", "'" + "x" * 56 + "..."),
    (b"abc", "State of bytes", "3 bytes"),
    (np.array([1 + 2j, 3 - 1j]), "State of array[2]", "[1+2j, 3-1j]"),
    (np.zeros((2, 2, 2)), "State of array[2, 2, 2]", "min 0, max 0, mean 0"),
    (np.array([1.0, np.nan] * 20), "State of array[40]", "min 1, max 1, mean 1, 20 not finite"),
    (np.array([]), "State of array[0]", "[]"),
    ([], "State of list", "[]"),
    ((1.0,), "State of tuple", "(1,)"),
    ({1.0}, "State of set", "{1}"),
    ({"a": {"b": {"c": [1, 2, 3]}}}, "State of dict", "{'a': {'b': {1 item}}}"),
    ([[[1, 2, 3], [4, 5]]], "State of list", "[[[3 items], [2 items]]]"),
    (len, "State of function", "len()"),
    (Gas, "State of class", "Gas"),
    (range(3), "State of range", "range(0, 3)"),
], ids=lambda value: type(value).__name__ if not isinstance(value, str) else value[:8])
def test_what_a_state_holds_is_written_in_a_few_words(value, kind, text):
    network = Network("Kinds")
    made = Everything("Made", network, pressure=State(value))
    assert cells(made)["pressure"][:2] == (kind, text)
    assert str(made)


def test_a_state_array_tells_its_size_and_what_is_empty():
    network = Network("Arrays")
    large = StateArray([State() if index % 4 == 0 else State(float(index)) for index in range(40)])
    bounded = StateArray([State(1.0, bounds=(0.0, 2.0)), State(1.0, bounds=(0.0, 2.0))])
    mixed = StateArray([State(1.0, bounds=(0.0, 2.0)), State(1.0)])
    for array, expected in (
        (large, ("StateArray[40]", "10 of 40 empty", "")),
        (StateArray(5.0), ("StateArray[]", "5", "")),
        (StateArray([]), ("StateArray[0]", "[]", "")),
        (StateArray(np.zeros((2, 0))), ("StateArray[2, 0]", "[]", "")),
        (bounded, ("StateArray[2]", "[1, 1]", "0 to 2")),
        (mixed, ("StateArray[2]", "[1, 1]", "differ")),
    ):
        made = Everything("Made", network, pressure=1.0, cells=array)
        assert cells(made)["cells"] == expected
        network.remove_component(made)


def test_a_lookup_is_printed_with_what_it_calls_and_what_comes_out():
    network, _, _, lookup = model()
    assert cells(lookup) == {
        "function": ("function", "table()", ""),
        "time": ("State", "0.5", ""),
        "gain": ("State, derived", "1", ""),
    }
    before = set(lookup._attribute_cache), set(lookup._output_states)
    str(lookup)
    assert (set(lookup._attribute_cache), set(lookup._output_states)) == before

    made = Lookup("Made", network, Gas)
    assert cells(made) == {"function": ("class", "Gas", ""), "output": ("State of Gas, derived", "Gas", "")}
    later = Lookup("Later", network, table, time=State(), outputs=("gain",))
    assert cells(later)["gain"] == ("State, derived", "empty", "")


class Own(Component):
    def __str__(self):
        return f"Own [{self.name}]"


def test_rich_prints_the_same_table_and_a_component_that_writes_itself_out_keeps_its_own_way():
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text

    network, tank, _, _ = model()
    assert isinstance(tank.__rich__(), Table)
    page = io.StringIO()
    Console(file=page, width=140, color_system=None).print(tank)
    assert "\n".join(line.rstrip() for line in page.getvalue().splitlines()).strip("\n") == str(tank)

    own = Own("Mine", network)
    assert str(own) == "Own [Mine]"
    assert isinstance(own.__rich__(), Text) and own.__rich__().plain == "Own [Mine]"


def test_plain_values_that_are_not_states():
    network = Network("Plain")
    made = Everything("Made", network, pressure=1.0)
    made.names = np.array(["a", "b"])
    made.flag = True
    made.kinds = frozenset({"a"})
    made.other = made
    printed = cells(made)
    assert printed["names"] == ("array[2]", "2 values of type <U1", "")
    assert printed["flag"] == ("bool", "True", "")
    assert printed["kinds"] == ("frozenset", "{'a'}", "")
    assert printed["other"] == ("Component", "Made (Everything)", "")


class Screen(io.StringIO):
    """A terminal, as far as printing can tell."""

    def isatty(self):
        return True


def test_a_terminal_gets_color_and_anything_else_plain_text(monkeypatch):
    _, _, line, _ = model()
    plain = str(line)
    assert "\x1b" not in plain
    # Outside of a terminal there is no width to fit in, and no line ends in spaces
    assert max(len(text) for text in plain.splitlines()) <= 140
    assert all(text == text.rstrip() for text in plain.splitlines())

    monkeypatch.setattr(sys, "stdout", Screen())
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLUMNS", "90")
    monkeypatch.delenv("NO_COLOR", raising=False)
    colored = str(line)
    monkeypatch.undo()
    if sys.platform != "win32":
        assert "\x1b[1m" in colored and "\x1b[2m" in colored and "\x1b[33m" in colored
        import re

        shown = re.sub("\x1b\\[[0-9;]*m", "", colored)
        assert max(len(text.rstrip()) for text in shown.splitlines()) <= 90
        assert "cannot be read (ZeroDivisionError)" in shown and "StateArray[3, 3]" in shown


@pytest.mark.parametrize("encoding", ["cp1252", "ascii", "cp437"])
def test_a_screen_that_cannot_show_lines_gets_plain_characters(monkeypatch, encoding):
    _, _, line, _ = model()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding=encoding))
    printed = str(line)
    monkeypatch.undo()
    printed.encode(encoding)
    assert printed.isascii() or encoding == "cp437"
    assert not str(line).isascii()


def test_names_with_brackets_are_printed_as_they_are():
    network = Network("Units [SI]")
    made = Everything("Thrust [N]", network, pressure=1.0)
    made.__dict__["flow [kg/s]"] = State(2.0)
    printed = str(made)
    assert "Component Thrust [N] (Everything)" in printed and "flow [kg/s]" in printed


def test_printing_reads_the_model_and_changes_nothing():
    pytest.importorskip("llvmlite")
    import importlib

    models = importlib.import_module("models")
    saved = runtime.COMPILED
    runtime.COMPILED = True
    try:
        results = []
        for printed in (False, True):
            network = models.coupled_tanks()[0]
            solver = Transient(network)
            start = network.snapshot()
            first = solver.solve(dt=0.01, t_final=0.2, history="tracked")
            code = solver._cache().__dict__.get("_compiled_transient")
            if printed:
                assert all(str(component) for component in network.component_list)
            network.restore(start)
            second = solver.solve(dt=0.01, t_final=0.2, history="tracked")
            # The same code takes the second solve
            assert solver._cache().__dict__.get("_compiled_transient") is code and code is not None
            results.append({name: np.asarray(track["values"]) for name, track in second["tracked"].items()})
            for name, track in first["tracked"].items():
                assert np.array_equal(np.asarray(track["values"]), results[-1][name])
    finally:
        runtime.COMPILED = saved
    assert results[0].keys() == results[1].keys() and results[0]
    for name in results[0]:
        assert np.array_equal(results[0][name], results[1][name])
