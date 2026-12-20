"""Tables that compiled code reads where they lie.

A table read through ``table`` is not copied into the code and its numbers
never decide what the code does, apart from being read. Another array of the
same shape can therefore take its place between two solves, and the code that
was made stays as it is: ``moved`` points it at the new array.
"""

from __future__ import annotations

import weakref


def table(owner, name, index=None):
    """The numeric array ``owner.name``, or item ``index`` of the tuple of arrays there."""
    value = getattr(owner, name)
    return value if index is None else value[index]


# id(owner) -> (a reference to the owner, {(name, index): [(a reference to the compiled function, its number
# for the table, the shape it was made for)]}). An owner that is gone takes its entry along.
_readers: dict[int, tuple] = {}


def reads(owner, name, index, function, place, shape) -> None:
    """Remember that compiled ``function`` reads this table through its pointer ``place``."""
    key = id(owner)
    entry = _readers.get(key)
    if entry is None or entry[0]() is not owner:
        try:
            reference = weakref.ref(owner, lambda _, key=key: _readers.pop(key, None))
        except TypeError:
            return
        entry = _readers[key] = (reference, {})
    users = entry[1].setdefault((name, index), [])
    users[:] = [user for user in users if user[0]() is not None]
    users.append((weakref.ref(function), place, tuple(shape)))


def moved(owner, name, index=None) -> None:
    """Point the code that reads the table at ``owner.name`` at the array that is there now.

    Code made for another shape is left alone; it no longer fits, and is made
    again when it is next checked.
    """
    entry = _readers.get(id(owner))
    if entry is None or entry[0]() is not owner:
        return
    array = table(owner, name, index)
    for reference, place, shape in entry[1].get((name, index), ()):
        function = reference()
        if function is not None and array.shape == shape and function.tables[place][3] is not array:
            function.point(place, array)
