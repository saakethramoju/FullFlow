"""Tables that compiled code reads where they lie.

A table read through ``table`` is not copied into the code and its numbers
never decide what the code does, apart from being read. Another array of the
same shape can therefore take its place between two solves, and the code that
was made stays as it is: it is pointed at the array that is there when its
assumptions are next checked.
"""

from __future__ import annotations


def table(owner, name, index=None):
    """The numeric array ``owner.name``, or item ``index`` of the tuple of arrays there."""
    value = getattr(owner, name)
    return value if index is None else value[index]
