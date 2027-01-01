"""How a Component is written out when it is printed."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from itertools import islice
from typing import Any

import numpy as np

from fullflow.Exceptions import UnassignedStateError

from .Component import Component
from .State import State, is_state_like

__all__: list[str] = []

EMPTY = "empty"
UNREAD = "cannot be read"

_ITEMS = 6  # Items of a list, tuple, set or dict that are written out
_NUMBERS = 16  # Numbers of an array that are written out
_TEXT = 60  # Characters of text, or of what an object says about itself
_DEPTH = 2  # Lists inside lists that are written out


def _number(value: Any) -> str | None:
    """A number as text, or None for anything else."""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        # Adding zero leaves no negative zero
        return format(float(value) + 0.0, ".6g")
    if isinstance(value, (complex, np.complexfloating)):
        return format(complex(value), ".6g")
    return None


def _clipped(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _TEXT else text[: _TEXT - 3] + "..."


def _is_array(value: Any) -> bool:
    return bool(getattr(type(value), "_fullflow_state_array", False))


def _grid(texts: np.ndarray) -> str:
    """Texts laid out as the array they came from, with the columns of a matrix lined up."""
    if texts.size == 0:
        return "[]"
    if texts.ndim >= 2:
        width = max(len(text) for text in texts.flat)
        texts = np.array([text.rjust(width) for text in texts.flat], dtype=object).reshape(texts.shape)
    return np.array2string(texts, separator=", ", formatter={"all": str}, max_line_width=1_000_000)


def _numbers(values: np.ndarray) -> str:
    """A small array number by number, a large one by its smallest, largest and mean."""
    if values.dtype.kind not in "biufc":
        return f"{values.size} values of type {values.dtype}"
    if values.size == 0:
        return "[]"
    if values.size <= _NUMBERS and values.ndim <= 2:
        texts = np.array([_number(number) for number in values.flat], dtype=object).reshape(values.shape)
        return _grid(texts)
    if values.dtype.kind == "c":
        return f"{values.size} complex numbers"
    finite = values[np.isfinite(values)] if values.dtype.kind == "f" else values
    if finite.size == 0:
        return "no finite numbers"
    text = f"min {_number(finite.min())}, max {_number(finite.max())}, mean {_number(float(finite.mean()))}"
    missing = values.size - finite.size
    return text if missing == 0 else f"{text}, {missing} not finite"


def _held(state: Any) -> tuple[bool, Any]:
    """Whether a State can be read, and its value, or the words to write where it cannot."""
    try:
        return True, state.value
    except UnassignedStateError:
        return False, EMPTY
    except Exception as exc:
        try:
            assigned = bool(state.is_assigned)
        except Exception:
            assigned = True
        return False, f"{UNREAD} ({type(exc).__name__})" if assigned else EMPTY


def _members(array: Any) -> str:
    """The values of a StateArray, where any of its members may be empty."""
    shape = tuple(array.shape)
    size = int(np.prod(shape, dtype=int))
    if size > _NUMBERS or len(shape) > 2:
        read, values = _held(array)
        if read:
            return _numbers(np.asarray(values))
        if values != EMPTY:
            return values
        empty = sum(1 for index in np.ndindex(shape) if not _held(array.at(index))[0])
        return EMPTY if empty == size else f"{empty} of {size} empty"

    texts = np.empty(shape, dtype=object)
    for index in np.ndindex(shape):
        read, value = _held(array.at(index))
        texts[index] = (_number(value) or _clipped(repr(value))) if read else value
    if size and all(text == EMPTY for text in texts.flat):
        return EMPTY
    return _grid(texts)


def _value(value: Any, depth: int = 0) -> str:
    """A value in a few words."""
    number = _number(value)
    if number is not None:
        return number
    if value is None:
        return "None"
    if isinstance(value, str):
        return _clipped(repr(value))
    if isinstance(value, (bytes, bytearray)):
        return f"{len(value)} bytes"
    if isinstance(value, Component):
        return f"{value.name} ({type(value).__name__})" if depth == 0 else str(value.name)
    if depth > _DEPTH + 1:
        return "..."
    if isinstance(value, np.ndarray):
        text = _numbers(value)
    elif _is_array(value):
        text = _members(value)
    elif is_state_like(value):
        # A State may hold another one
        for _ in range(_DEPTH + 2):
            read, held = _held(value)
            if not read:
                return str(held)
            if _is_array(held) or not is_state_like(held):
                return _value(held, depth)
            value = held
        return "..."
    elif isinstance(value, (Mapping, list, tuple, set, frozenset, deque)):
        return _items(value, depth)
    elif isinstance(value, type):
        return value.__name__
    elif callable(value) and hasattr(value, "__name__"):
        return f"{value.__name__}()"
    else:
        text = repr(value)
        if type(value).__repr__ is object.__repr__:
            text = type(value).__name__
        return _clipped(text)
    # Inside a list, a matrix is written on one line
    return text if depth == 0 else " ".join(text.split())


def _items(value: Any, depth: int) -> str:
    """The first items of a list, tuple, set or dict, and how many more there are."""
    opening, closing = ("(", ")") if isinstance(value, tuple) else ("{", "}") if isinstance(value, (Mapping, set, frozenset)) else ("[", "]")
    count = len(value)
    if depth >= _DEPTH and count:
        return f"{opening}{count} item{'s' if count != 1 else ''}{closing}"
    if isinstance(value, Mapping):
        shown = [f"{_value(key, _DEPTH)}: {_value(item, depth + 1)}" for key, item in islice(tuple(value.items()), _ITEMS)]
    else:
        shown = [_value(item, depth + 1) for item in islice(tuple(value), _ITEMS)]
    if count > len(shown):
        shown.append(f"... {count - len(shown)} more")
    if isinstance(value, tuple) and count == 1:
        shown.append("")
    return opening + ", ".join(shown).rstrip() + closing


def _size(shape: tuple) -> str:
    return "[" + ", ".join(str(length) for length in shape) + "]"


def _holds(value: Any) -> str:
    """What kind of thing a value is, as the last words of `State of ...`."""
    if _number(value) is not None or value is None:
        return ""
    if isinstance(value, np.ndarray):
        return f"array{_size(value.shape)}"
    if isinstance(value, str):
        return "text"
    if isinstance(value, (Mapping, list, tuple, set, frozenset, deque)):
        return type(value).__name__
    if isinstance(value, type):
        return "class"
    if callable(value) and hasattr(value, "__name__"):
        return "function"
    return type(value).__name__


def _kind(value: Any) -> str:
    """The kind of an attribute: a State, a StateArray and its size, a Component, or a plain value."""
    if isinstance(value, Component):
        return "Component"
    if _is_array(value):
        derived = _derived(value)
        return f"StateArray{_size(tuple(value.shape))}" + (", derived" if derived else "")
    if is_state_like(value):
        read, held = _held(value)
        holds = _holds(held) if read else ""
        return "State" + (f" of {holds}" if holds else "") + (", derived" if _derived(value) else "")
    if isinstance(value, bool):
        return "bool"
    holds = _holds(value)
    return holds or ("None" if value is None else type(value).__name__)


def _derived(value: Any) -> bool:
    try:
        return bool(value.is_derived)
    except Exception:
        return False


def _limits(lower: float, upper: float) -> str:
    if lower == -np.inf and upper == np.inf:
        return ""
    if upper == np.inf:
        return f"at least {_number(lower)}"
    if lower == -np.inf:
        return f"at most {_number(upper)}"
    return f"{_number(lower)} to {_number(upper)}"


def _bounds(value: Any) -> str:
    """The bounds of a State in words, or of a StateArray where its members share them."""
    try:
        if _is_array(value):
            found = {tuple(value.at(index).bounds) for index in np.ndindex(tuple(value.shape))}
            if len(found) > 1:
                return "differ"
            return _limits(*found.pop()) if found else ""
        if is_state_like(value) and value.has_bounds:
            return _limits(*value.bounds)
    except Exception:
        pass
    return ""


def rows(component: Component) -> list[tuple[str, str, str, str]]:
    """Name, kind, value and bounds of each attribute that is written out."""
    try:
        printed = component._printed_attributes()
    except Exception:
        printed = {name: value for name, value in component.__dict__.items() if not str(name).startswith("_")}
    return [(str(name), _kind(value), _value(value), _bounds(value)) for name, value in printed.items()]


def table(component: Component):
    """A component as a table of its attributes."""
    from rich import box
    from rich.table import Table
    from rich.text import Text

    found = rows(component)
    # Text() keeps rich from reading the [m] in a name as formatting
    title = Text(f"Component {component.name} ({type(component).__name__})")
    if not found:
        return title

    bounded = any(bounds for *_, bounds in found)
    written = Table(title=title, box=box.SIMPLE_HEAVY, header_style="bold", min_width=len(title.plain))
    written.add_column("Attribute", no_wrap=True)
    written.add_column("Kind", style="dim")
    written.add_column("Value")
    if bounded:
        written.add_column("Bounds")
    for name, kind, value, bounds in found:
        style = "dim" if value == EMPTY else "yellow" if value.startswith(UNREAD) else ""
        written.add_row(Text(name), Text(kind), Text(value, style=style), *([Text(bounds)] if bounded else []))
    return written


def text(component: Component) -> str:
    """The table as text: in color in a terminal, and plain anywhere else."""
    from rich.console import Console

    console = Console(force_jupyter=False, highlight=False)
    if console.legacy_windows:
        # An old Windows console shows the codes of a color as characters
        console = Console(force_jupyter=False, highlight=False, color_system=None)
    if not console.is_terminal:
        # Outside of a terminal, such as in a log file, there is no width to fit in
        console.width = 140
    with console.capture() as capture:
        console.print(table(component))
    return "\n".join(line.rstrip() for line in capture.get().splitlines()).strip("\n")
