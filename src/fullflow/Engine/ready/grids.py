"""How the reader reads arrays: the numbers of a ``StateArray``, arrays that a component holds, and NumPy's functions.

An array is a ``_Box`` of numbers and a grid that says which of them it shows.
A slice shows some of the numbers of the same box, so what is put into it is
there for whoever holds the array. The numbers of a box lie in places, or are
known, or lie in an array that the model holds and are read where they are
asked for.
"""

from __future__ import annotations

import ast
import math
import types

import numpy as np

from . import arrays, ops
from ..shared_arrays import mixes
from .arrays import Cells
from .reader import _NUMPY
from .values import (
    Unread, _Again, _MISSING, _NONE, _Value, _is_number, _items, _join, _kind, _truth, _whole, array_of,
    kind_of,
)

# How many numbers an array may have that is taken apart into its numbers.
_LARGE = 4096
# And how many the array of a State may have to be read with the other States, not as a table.
_TABLE = 128


class _Box:
    """The numbers of one array."""

    __slots__ = ("at", "kind", "known", "table", "size", "maker", "homed", "closed", "taken", "varies", "loaded", "name",
                 "ordered")

    def __init__(self, kind, size, at=None, known=None, table=None, maker=None, homed=False, closed=None, varies=True):
        self.kind = kind            # "f", "i" or "b"
        self.size = size
        self.at = at                # where each number lies, or None
        self.known = known          # the numbers themselves, in a row, where the code names them
        self.table = table          # the number of the table that they lie in, or None
        self.maker = maker          # the part of the code that made the array
        self.homed = homed          # whether the places are its own, so that others can be put into them
        self.closed = closed        # why no number may be put into it
        self.taken = False          # whether something else may hold it, as a name does
        self.varies = varies        # whether the run of the model gives its numbers
        self.loaded = {}            # of a table: what was read of it already
        self.name = None            # the name that keeps its numbers here on every way through the code
        self.ordered = False        # whether NumPy surely has the numbers in this order too, without gaps


def _whole_grid(shape):
    return np.arange(math.prod(shape), dtype=np.int64).reshape(shape)


class Grids:
    """What ``_Reader`` does with arrays."""

    def given_arrays(self, names, given):
        """The arguments of a function of which some are arrays: each number of one is an argument of its own."""
        if len(names) < len(given):
            raise Unread("a function that takes other values than it is given")
        count = 0
        for index, name in enumerate(names):
            what = given[index] if index < len(given) else None
            size = 1 if what is None else math.prod(what[0])
            if what is None:
                self.names[name] = _Value(place=self.result.place("argument", count), varies=True,
                                          origin=(("argument", count),))
            else:
                shape, own = what
                self.names[name] = self.given_array(range(count, count + size), shape, ("given", index),
                                                    None if own else "the array that a State holds")
            count += size
        self.result.arguments = count

    def given_array(self, numbers, shape, maker, closed=None):
        """An array of ``shape`` whose numbers are the arguments ``numbers``."""
        cells = Cells(np.array([self.result.place("argument", number) for number in numbers], dtype=np.int64))
        changed = ("own", maker) in self.mixed
        if changed:
            # The function puts others in the place of its numbers: they need places of their own.
            cells = arrays.copied(self, cells)
            self.item_homes.update(cells.at.tolist())
        box = _Box("f", len(numbers), at=cells.at, maker=maker, homed=changed, closed=closed)
        box.taken, box.ordered = True, True
        return _Value(thing=("array", box, _whole_grid(shape)), numpy=True)

    # ---- Where their numbers lie -------------------------------------------------------------
    def block(self, count):
        return np.array([self.result.temporary() for _ in range(count)], dtype=np.int64)

    def add(self, op, a=0, b=0, c=0, d=0):
        self.stretch.add(op, int(a), int(b), int(c), int(d))

    def each(self, op, columns, extra=None):
        """One operation for each row of ``columns``."""
        columns = [np.asarray(column, dtype=np.int64) for column in columns]
        if len(columns[0]) < 4:
            for row in zip(*columns):
                self.add(op, *row, *(() if extra is None else (extra,)))
            return
        self.result.groups.append(np.array(columns))
        self.stretch.add(ops.EACH, len(self.result.groups) - 1, op, 0 if extra is None else extra)

    def array(self, cells, fresh=True, closed=None, varies=True, ordered=False):
        """The value of an array whose numbers lie at ``cells``; ``fresh`` where nothing else lies there."""
        if not cells.at.ndim:
            return self.single(cells, varies)
        own = ("own", self.site) in self.mixed
        found = set(cells.at.ravel().tolist())
        if own and (not fresh or len(found) < cells.at.size
                    or any(self.result.places[place][0] != "temporary" for place in found)) \
                or not fresh and not all(map(self.stays, found)):
            cells = arrays.copied(self, cells)
        if own:
            self.item_homes.update(cells.at.ravel().tolist())
        box = _Box(cells.kind, cells.at.size, at=cells.at.ravel(), maker=self.site, homed=own, closed=closed,
                   varies=varies)
        box.ordered = ordered or cells.at.ndim == 1
        return _Value(thing=("array", box, _whole_grid(cells.shape)), numpy=True)

    def stays(self, place):
        """Whether the number at ``place`` is there for good."""
        kind = self.result.places[place][0]
        return kind == "constant" or kind == "temporary" and self.lasting(place)

    def single(self, cells, varies=True):
        """The one number of an array without axes: one of NumPy's."""
        return _Value(place=int(cells.at), numpy=True, truth=cells.kind == "b", whole=cells.kind == "i", varies=varies)

    def known_array(self, held):
        """The value of an array that the code names."""
        kind = kind_of(held)
        if kind is None:
            raise Unread(f"an array of {held.dtype}")
        if ("own", self.site) in self.mixed and held.ndim and held.size <= _LARGE:
            return self.array(arrays.constants(self, held), varies=False, ordered=held.flags.c_contiguous)
        box = _Box(kind, held.size, known=held.ravel(), maker=self.site, varies=False)
        box.ordered = held.flags.c_contiguous
        return _Value(thing=("array", box, _whole_grid(held.shape)), numpy=True)

    def from_known(self, held):
        """The value of what a function of NumPy gives for what reading knows."""
        if isinstance(held, np.ndarray) and held.ndim:
            return self.known_array(held)
        if isinstance(held, (np.ndarray, np.generic)):
            cells = arrays.constants(self, held)
            found = _Value(known=bool(held)) if cells.kind == "b" else self.single(cells, varies=False)
            return self.point(found) if isinstance(held, np.ndarray) else found
        if type(held) is list:
            return self.new_list([self.from_known(item) for item in held])
        if type(held) is tuple:
            return _Value(thing=("tuple", tuple(self.from_known(item) for item in held)))
        return self.kept(held)

    def known_of(self, value):
        """What ``value`` is, where the code names all of it; else ``_MISSING``."""
        if value.known is not None:
            return value.known
        if value.thing is _NONE:
            return None
        if isinstance(value.thing, type):
            return value.thing
        kind = _kind(value)
        if kind in ("text", "member"):
            return value.thing[1]
        if kind == "array":
            _, box, grid = value.thing
            return _MISSING if box.known is None else box.known[grid]
        items = value.thing[1] if kind == "zipped" else _items(value)
        if items is None:
            return _MISSING
        found = [self.known_of(item) for item in items]
        if any(item is _MISSING for item in found):
            return _MISSING
        return found if kind in ("list", "row") else tuple(found)

    def cells(self, value):
        """The places of the numbers of an array, or of a number, as an array without axes."""
        kind = _kind(value)
        if kind == "states":
            value = self.states_value(value)
            kind = "array"
        if kind == "array":
            _, box, grid = value.thing
            if grid.size > _LARGE:
                raise Unread(f"arithmetic with an array of more than {_LARGE} numbers")
            if box.at is not None:
                return Cells(box.at[grid], box.kind)
            if box.known is not None:
                return arrays.constants(self, box.known[grid])
            return Cells(self.fetched(box, grid), box.kind)
        if kind == "choice":
            return self.chosen_cells(value)
        if _is_number(value):
            truth, whole = _truth(value), _whole(value)
            if truth is None or whole is None:
                raise Unread("arithmetic of an array with a number that is of one kind on one way only")
            self.floats(value)
            return Cells(np.array(self.number(value)), "b" if truth else "i" if whole else "f")
        items = _items(self.row(value))
        if items is not None:
            return self.nested(items)
        raise Unread("arithmetic with something that is no array and no number")

    def command_cells(self, value):
        """The numbers of an array or a list that a ``Sequence`` is given as commands, which it takes as floats."""
        if _kind(value) == "choice":
            return self.chosen_cells(value, self.command_cells)
        return Cells(self.cells(value).at)

    def chosen_cells(self, value, cells=None):
        """The numbers of the one of two arrays that a test chooses."""
        cells = self.cells if cells is None else cells
        _, test, first, second = value.thing
        known, sides = self.decided, []
        for side, held in ((True, first), (False, second)):
            self.decided = {**known, test: side}
            try:
                sides.append(cells(self.resolved(held)))
            finally:
                self.decided = known
        one, other = sides
        if one.shape != other.shape or one.kind != other.kind:
            raise Unread("arithmetic with an array of one shape or kind on one way and of another on the other")
        at = self.block(one.at.size)
        for place, taken, left in zip(at, one.at.flat, other.at.flat):
            self.add(ops.MOV, place, left)
            self.add(ops.PICK, place, test, taken)
        return Cells(at.reshape(one.shape), one.kind)

    def nested(self, items):
        """The numbers of an array that is made of rows of numbers."""
        if not items:
            return Cells(np.zeros(0, dtype=np.int64))
        parts = [self.cells(item) for item in items]
        if len({part.shape for part in parts}) > 1:
            raise Unread("an array of rows of different lengths")
        kinds = {part.kind for part in parts}
        return Cells(np.array([part.at for part in parts]), "f" if "f" in kinds else "b" if kinds == {"b"} else "i")

    def fetched(self, box, grid):
        """The places of numbers of an array that the model holds, read here."""
        key = grid.tobytes(), grid.shape
        found = box.loaded.get(key)
        if found is not None and self.always(found[0]):
            return found[1]
        flat = grid.ravel()
        at = self.block(len(flat))
        starts = [0] + (np.nonzero(np.diff(flat) != 1)[0] + 1).tolist() + [len(flat)]
        for start, stop in zip(starts, starts[1:]):
            if stop > start:
                self.add(ops.LOAD, at[start], flat[start], box.table, stop - start)
        at = at.reshape(grid.shape)
        box.loaded[key] = self.here(), at
        return at

    def varying(self, *values):
        """Whether the run of the model gives one of the numbers of ``values``."""
        for value in values:
            kind = _kind(value)
            if value.varies or kind == "states" or kind == "array" and value.thing[1].varies:
                return True
            items = _items(value)
            if items is not None and self.varying(*items):
                return True
        return False

    def worked(self, function, *values, **how):
        """The array, or the number, that ``function`` of ``arrays`` gives for the numbers of ``values``."""
        cells = [self.cells(value) for value in values]
        found = function(self, *cells, **how)
        if len(self.stretch) > 100_000:
            raise Unread("arithmetic with arrays that comes to too many operations")
        return self.array(found, varies=self.varying(*values))

    # ---- What the model holds ------------------------------------------------------------------
    def held_array(self, path, held):
        """An array that lies at ``path`` from the component, which the code reads and does not change."""
        found = array_of(held)
        if found is None or found[1] is None:
            raise Unread("an array of something other than numbers, or without axes")
        shape, kind = found
        self.fact("array", path, found)
        if not held.size:
            return self.known_array(np.zeros(shape, dtype={"f": float, "i": np.int64, "b": bool}[kind]))
        box = _Box(kind, held.size, table=self.table(("held", path, shape)), closed="an array that the model holds")
        box.taken = True
        return _Value(thing=("array", box, _whole_grid(shape)), numpy=True)

    def table(self, what):
        """The number of a table of this code: an array that the model holds, or numbers among its places."""
        if what not in self.result.tables:
            self.result.tables.append(what)
        return self.result.tables.index(what)

    def group(self, path, held):
        """A ``StateArray`` that lies at ``path``."""
        self.fact("array", path, array_of(held))
        return _Value(thing=("states", path, _whole_grid(held.shape)))

    def member(self, path, index):
        return _join(path, ("member", int(index)))

    def shown(self, thing):
        """What part of a ``StateArray`` is: a State, or some of its States."""
        _, path, grid = thing
        return _Value(thing=("state", self.member(path, grid))) if not grid.ndim else _Value(thing=thing)

    def noted(self, path):
        """Note that the State at ``path`` is read as part of an array."""
        self.result.reads.add(path)
        self.result.floats.add(path)
        self.first.setdefault(path, "read")
        self.gridded.add(path)
        if self.gave or self.loops or self.repeats:
            self.result.late.add(path)

    def states_value(self, value):
        """``StateArray.value``: an array of the numbers that its States have now."""
        from .reader import at

        _, path, grid = value.thing
        held = at(self.component, path)
        members = [held._flat_members[index] for index in grid.flat]
        if not all(state.is_assigned for state in members):
            # Python stops here with an error.
            self.fact("assigned", path, False)
            self.stretch.add(ops.FAIL, ops.ERROR)
            return self.known_array(np.zeros(grid.shape))
        paths = [self.member(path, index) for index in grid.flat]
        for one in paths:
            self.noted(one)
        places = np.array([self.result.place("state", one) for one in paths], dtype=np.int64)
        return self.read_here(Cells(places.reshape(grid.shape)))

    def read_here(self, cells):
        """An array of numbers of States: where they lie, or copied where a State is given another one later."""
        if "copy" in self.mixed or self.careful or ("own", self.site) in self.mixed:
            return self.array(cells, fresh=False)
        box = _Box(cells.kind, cells.at.size, at=cells.at.ravel(), maker=self.site)
        return _Value(thing=("array", box, _whole_grid(cells.shape)), numpy=True)

    def state_array(self, path, held):
        """The value of a State that holds an array."""
        shape, kind = array_of(held)
        self.fact("array", path, (shape, kind))
        if kind != "f" or math.prod(shape) > _TABLE and held._expr is None:
            # Read where it lies: such a table is one that no component gives.
            box = _Box(kind, math.prod(shape), table=self.table(("state", path, shape)), closed="the array of a State")
            box.taken = True
            return _Value(thing=("array", box, _whole_grid(shape)), numpy=True)
        if math.prod(shape) > _LARGE:
            raise Unread("a formula that gives a large array")
        self.noted(path)
        places = [self.result.place("element", path, index) for index in range(math.prod(shape))]
        found = self.read_here(Cells(np.array(places, dtype=np.int64).reshape(shape)))
        if found.thing[1].closed is None:
            found.thing[1].closed = "the array that a State holds"
        return found

    def past_array(self, thing):
        """``StateArray.previous``: what its States were at the last step that was kept."""
        _, path, grid = thing
        places = [self.result.place("before", self.member(path, index)) for index in grid.flat]
        out = self.block(len(places))
        self.each(ops.PAST, [out, np.array(places, dtype=np.int64)])
        return self.array(Cells(out.reshape(grid.shape)))

    def give_states(self, thing, value):
        """``StateArray.value = value``."""
        from .reader import at

        _, path, grid = thing
        held = at(self.component, path)
        cells = self.cells(value)
        if cells.shape != grid.shape:
            raise Unread("a StateArray that is given an array of another shape")
        if cells.kind != "f":
            raise Unread("a StateArray that is given whole numbers or truth values")
        chosen = [held._flat_members[index] for index in grid.flat]
        if len({id(state) for state in chosen}) != len(chosen):
            raise Unread("a StateArray that has one State twice and is given values")
        paths = [self.member(path, index) for index in grid.flat]
        for one in paths:
            self.written_state(one)
        places = np.array([self.result.place("state", one) for one in paths], dtype=np.int64)
        self.each(ops.MOV, [places, self.apart_from(cells, places)])
        self.written += 1
        self.gave = True
        for one in paths:
            if one in self.result.truths:
                raise Unread("a State that is given a truth value in one place and a number in another")
            if self.first.setdefault(one, "given") == "read":
                self.result.lagged.add(one)
            if one not in self.written_paths:
                self.written_paths.add(one)
                self.result.writes.append(one)

    def give_array(self, path, held, value):
        """``State.value = value`` for an array: the State then holds that very array."""
        found = array_of(held)
        cells = self.cells(value)
        if held._expr is not None or found is None or found != (cells.shape, "f") or cells.kind != "f" \
                or cells.at.size > _LARGE:
            raise Unread("a State that is given an array of another kind than the one it holds")
        self.fact("array", path, found)
        self.written_state(path)
        if value.thing[1].closed is None:
            value.thing[1].closed = "an array that a State was given"
        places = np.array([self.result.place("element", path, index) for index in range(cells.at.size)], dtype=np.int64)
        self.each(ops.MOV, [places, self.apart_from(cells, places)])
        self.written += 1
        self.gave = True
        if self.first.setdefault(path, "given") == "read":
            self.result.lagged.add(path)
        if path not in self.result.writes:
            self.result.writes.append(path)

    def apart_from(self, cells, places):
        """The places of ``cells``, copied first where some of them lie among ``places``."""
        flat = cells.at.ravel()
        if np.array_equal(flat, places) or not np.isin(flat, places).any():
            return flat
        return arrays.copied(self, Cells(flat, cells.kind)).at

    # ---- Under a name -----------------------------------------------------------------------------
    def bind_array(self, name, value):
        """Give a local name an array: the array itself, or a copy where the ways of the code ask for one place."""
        _, box, grid = value.thing
        hint = ("array", id(self.function), name)
        if hint not in self.mixed:
            if box.name is not None:
                # The name that it has now may stand for another array later.
                box.closed = "an array under two names"
                value = self.array(arrays.copied(self, self.cells(value)), closed=box.closed)
                box = value.thing[1]
            box.taken = True
            self.names[name] = value
            return
        cells = self.cells(value)
        home = self.array_homes.get(name)
        if home is None:
            at = self.block(cells.at.size)
            self.item_homes.update(at.tolist())
            home = _Box(cells.kind, cells.at.size, at=at, maker=box.maker, homed=True)
            home.name, home.taken, home.ordered = name, True, True
            self.array_homes[name] = home, cells.shape
        else:
            home, shape = home
            if shape != cells.shape or home.kind != cells.kind:
                raise Unread(f"{name}, an array of one shape on one way and of another on the other")
        home.ordered = home.ordered and box.ordered and np.array_equal(grid, _whole_grid(cells.shape))
        if box is not home or not np.array_equal(grid, _whole_grid(cells.shape)):
            if box.taken and box is not home:
                # Two arrays here stand for one of Python's: neither is changed from here on.
                home.closed = box.closed = "an array under two names"
            self.each(ops.MOV, [home.at, self.apart_from(cells, home.at)])
            self.written += 1
        self.names[name] = _Value(thing=("array", home, _whole_grid(cells.shape)), numpy=True)

    # ---- Parts of an array ---------------------------------------------------------------------------
    def selection(self, node):
        """What stands between the brackets: a list of whole numbers, slices and arrays, and numbers of the run."""
        parts = node.elts if type(node) is ast.Tuple else [node]
        found = []
        for part in parts:
            if type(part) is ast.Slice:
                ends = [None if item is None else self.known_of(self.expression(item))
                        for item in (part.lower, part.upper, part.step)]
                if any(end is not None and type(end) is not int for end in ends):
                    raise Unread("a slice whose ends only the run of the model gives")
                found.append(slice(*ends))
            else:
                found.extend(self.chosen(self.expression(part), alone=len(parts) == 1))
        return found

    def chosen(self, value, alone=True):
        """What a value between the brackets chooses: several things where it is a tuple and stands there alone."""
        known = self.known_of(value)
        if known is _MISSING:
            if _kind(value) == "tuple" and alone:
                return [part for item in value.thing[1] for part in self.chosen(item, alone=False)]
            if not _is_number(value):
                raise Unread("a choice of numbers that only the run of the model gives")
            if value.place is not None and self.result.places[value.place][0] == "global":
                _, name, module = self.result.places[value.place]
                held = self.result.names_of(self.module)[name]
                if type(held) is int:
                    self.assume("value", name, held, module)
                    return [held]
            if _whole(value) is not True or _truth(value) is not False:
                raise Unread("an item whose number is no whole number")
            return [value]
        if type(known) is tuple and alone:
            return list(known)
        if known is Ellipsis or known is None or type(known) in (int, tuple, list, np.ndarray, slice):
            return [known]
        raise Unread("an item whose number is no whole number")

    def part(self, owner, chosen):
        """``owner[chosen]`` for an array, or for a ``StateArray``."""
        kind, held, grid = owner.thing
        running = [index for index, item in enumerate(chosen) if type(item) is _Value]
        if not running:
            at = grid[tuple(chosen)]
            if kind == "states":
                return self.shown((kind, held, np.asarray(at)))
            if not np.ndim(at):
                if Ellipsis in chosen:
                    raise Unread("a part of an array that has no axes")
                return self.element(held, at)
            if any(type(item) in (list, np.ndarray) for item in chosen):
                # Another array, with numbers of its own.
                view = _Value(thing=("array", held, at))
                found = self.array(self.cells(view), fresh=False, varies=held.varies)
                self.picked = found.thing[1]
                return found
            return _Value(thing=("array", held, at), numpy=True)
        if kind == "states":
            raise Unread("a State whose place in a StateArray only the run of the model gives")
        if held.table is None and self.repeats:
            raise Unread("an item of an array in a loop that counts")
        if any(item is None or item is Ellipsis or type(item) in (list, np.ndarray) for item in chosen):
            raise Unread("this choice of numbers of an array")
        # The first number of the run is looked up; the others in what that gives.
        axis = running[0]
        grid = np.moveaxis(grid, axis, 0)
        index, rest = chosen[axis], chosen[:axis] + chosen[axis + 1:]
        count, shape = grid.shape[0], grid.shape[1:]
        width = math.prod(shape)
        if not count or not width:
            raise Unread("an item of an array without numbers")
        view = _Value(thing=("array", held, grid))
        number = self.row_table(view, (count, width))
        out = self.block(width)
        self.add(ops.FETCH, out[0], self.number(index), number)
        found = self.array(Cells(out.reshape(shape), held.kind))
        if not self.is_array(found):
            return found
        # In Python it is a part of the array, and here a copy: neither may be changed while both are there.
        reason = "an array of which the run of the model chooses a part"
        found.thing[1].closed, found.thing[1].taken = reason, True
        found = self.part(found, rest) if rest else found
        if self.is_array(found):
            held.closed = held.closed or reason
        return found

    def shown_again(self, owner, function):
        """What ``ravel`` and the like give: the numbers of ``owner`` themselves, or a copy where NumPy makes one."""
        kind, box, grid = owner.thing
        found = function(grid)
        if kind != "array":
            raise Unread("a StateArray in another shape")
        # The grid was cut out of the numbers of the array in their order, as NumPy cuts the array itself.
        alike = box.ordered and all(
            count < 2 or step == 8 * int(grid.take(1, axis).flat[0] - grid.flat[0])
            for axis, (count, step) in enumerate(zip(grid.shape, grid.strides))) if grid.size else True
        if alike and np.shares_memory(found, grid) or not grid.size:
            return _Value(thing=(kind, box, found), numpy=True)
        if alike:
            return self.array(arrays.copied(self, self.cells(_Value(thing=(kind, box, found)))), varies=box.varies)
        if box.taken:
            box.closed = box.closed or "an array that NumPy may have copied to show it in another shape"
        return _Value(thing=(kind, box, found), numpy=True)

    def row_table(self, value, shape=None):
        """The number of a table with the numbers of an array in a row, as ``shape`` says."""
        _, box, grid = value.thing
        shape = shape or (grid.size,)
        if box.table is not None and np.array_equal(grid.ravel(), np.arange(box.size)):
            what = self.result.tables[box.table]
            return self.table(what[:2] + (shape,))
        if box.known is not None:
            return self.table(("known", box.known[grid].astype(float).tobytes(), shape))
        return self.table(("block", int(arrays.in_a_row(self, self.cells(value))[0]), shape))

    def element(self, box, index):
        """One number of a box."""
        varies = box.varies
        if box.at is None:
            return self.single(self.cells(_Value(thing=("array", box, np.asarray(index)))), varies)
        found = self.single(Cells(box.at[index], box.kind), varies)
        return self.moved(found) if self.careful and self.live(found) else found

    def elements(self, value):
        """The numbers of an array, or its rows, as a loop goes through them."""
        kind, held, grid = value.thing
        if kind == "array" and held.table is not None and grid.ndim == 1:
            # Read at once, in a row.
            cells = self.cells(value)
            return tuple(self.single(cells.view(place), held.varies) for place in cells.at)
        return tuple(self.part(value, [index]) for index in range(len(grid)))

    def put_part(self, owner, chosen, value):
        """``owner[chosen] = value``: into the places of the array, for whoever holds it."""
        kind, box, grid = owner.thing
        if kind == "states":
            raise Unread("an item given to a StateArray")
        if box.closed is not None:
            raise Unread(f"a number put into {box.closed}")
        if not box.homed:
            if ("own", box.maker) in self.mixed:
                raise Unread("a number put into an array that has no places of its own")
            raise _Again(("own", box.maker))
        cells = self.cells(value)
        if cells.kind != box.kind and box.kind != "f":
            raise Unread("a number of another kind put into an array")
        running = [item for item in chosen if type(item) is _Value]
        self.written += 1
        if running:
            if self.repeats:
                raise Unread("an item given to an array in a loop that counts")
            if len(chosen) > 1 or grid.ndim != 1 or cells.at.ndim or not np.all(np.diff(box.at[grid]) == 1):
                raise Unread("this choice of numbers of an array")
            self.add(ops.PUT, box.at[grid][0], self.number(running[0]), cells.at, grid.size)
            return
        at = np.asarray(box.at[grid[tuple(chosen)]])
        if at.ndim == 1 and _kind(value) == "array" and value.thing[1] is box and cells.shape == at.shape:
            if mixes(at, cells.at):
                raise Unread("a part of an array that is given another part of it which it shares numbers with")
        try:
            given = np.broadcast_to(cells.at, at.shape)
        except ValueError:
            shape = cells.shape
            while shape and shape[0] == 1 and len(shape) > at.ndim:
                shape = shape[1:]
            try:
                given = np.broadcast_to(cells.at.reshape(shape), at.shape)
            except ValueError as error:
                raise Unread(str(error)) from None
        places = at.ravel()
        self.each(ops.MOV, [places, self.apart_from(Cells(given, cells.kind), places)])

    def changed_where_it_lies(self, current, value):
        """``current += value`` and the like, once worked out: the numbers go into the places of the array."""
        _, box, grid = current.thing
        if value.thing[2].shape != grid.shape:
            raise Unread("an array that is changed to another shape")
        self.put_part(current, [Ellipsis], value)

    # ---- Attributes, methods and functions --------------------------------------------------------
    def array_attribute(self, owner, name):
        kind, held, grid = owner.thing
        if name == "shape":
            return self.kept(grid.shape)
        if name in ("size", "ndim"):
            return _Value(known=getattr(grid, name))
        if kind == "states":
            if name == "value":
                return self.states_value(owner)
            if name == "previous":
                return self.past_array(owner.thing)
            if name == "derivative":
                if not np.array_equal(grid, _whole_grid(grid.shape)):
                    raise Unread("the rates of some of the States of a StateArray")
                return _Value(thing=(kind, _join(held, name), grid))
            if name == "is_assigned":
                from .reader import at

                found = bool(at(self.component, held).is_assigned)
                self.fact("assigned", held, found)
                return _Value(known=found)
            if name == "at":
                return _Value(thing=("ask array", name, owner))
            raise Unread(f"{name} of a StateArray")
        if name == "T":
            return _Value(thing=(kind, held, grid.T), numpy=True)
        if name in _METHODS or name in _VIEWS or name in ("copy", "item", "tolist", "astype", "fill", "flatten"):
            return _Value(thing=("ask array", name, owner))
        raise Unread(f"{name} of an array")

    def array_method(self, node, owner, name, arguments, named):
        """A method of an array, called."""
        kind, box, grid = owner.thing
        if kind == "states":
            # ``StateArray.at``.
            if len(arguments) != 1 or named:
                raise Unread("at with other than one value")
            known = self.known_of(arguments[0])
            if known is _MISSING:
                raise Unread("a State whose place in a StateArray only the run of the model gives")
            return self.part(owner, list(known) if type(known) is tuple else [known])
        if name in _VIEWS:
            known = [self.known_of(item) for item in arguments]
            if named or any(item is _MISSING for item in known):
                raise Unread(f"{name} with something that only the run of the model gives")
            if name in ("ravel", "reshape"):
                return self.shown_again(owner, lambda grid: getattr(grid, name)(*known))
            return _Value(thing=(kind, box, getattr(grid, name)(*known)), numpy=True)
        if name in ("copy", "flatten") and not arguments and not named:
            cells = self.cells(owner)
            if name == "flatten":
                cells = cells.view(cells.at.ravel())
            if box.known is not None:
                return self.known_array(box.known[grid] if name == "copy" else box.known[grid].ravel())
            return self.array(arrays.copied(self, cells), varies=box.varies)
        if name == "astype" and len(arguments) == 1:
            return self.converted(owner, arguments[0], True)
        if name == "item" and grid.size == 1 and not arguments:
            found = self.element(box, grid.flat[0])
            found.numpy = False
            return found
        if name == "tolist" and not arguments:
            def listed(value):
                if self.is_array(value):
                    return self.new_list([listed(item) for item in self.elements(value)])
                value.numpy = False
                return value
            return listed(owner)
        if name == "fill" and len(arguments) == 1:
            self.put_part(owner, [Ellipsis], arguments[0])
            return _Value(thing=_NONE)
        if name in _METHODS:
            return self.numpy_call(_METHODS[name], [owner] + arguments, named)
        raise Unread(f"{name} of an array")

    def converted(self, value, wanted, copy):
        """An array as one of another kind of number."""
        cells = self.cells(value)
        kind = {float: "f", np.float64: "f", int: "i", np.int64: "i", bool: "b", np.bool_: "b"}.get(wanted.thing)
        if kind is None or kind != cells.kind and kind != "f":
            raise Unread("an array that is made into one of another kind of number")
        if kind == cells.kind and not copy:
            return value
        return self.array(arrays.copied(self, Cells(cells.at, kind)))

    def numpy_call(self, function, arguments, named):
        """A function of NumPy for arrays, or for rows of numbers."""
        if function in _KNOWN_ONLY or function in _FUNCTIONS or function in _JOINS or function in _SPLITS \
                or function in _SHAPES:
            known = [self.known_of(item) for item in arguments]
            known_named = {name: self.known_of(item) for name, item in named.items()}
            # What shows the numbers of an array again is no array of its own.
            shows = arguments and _kind(arguments[0]) == "array" and (
                function in _SPLITS or function in (np.asarray, np.asanyarray, np.ascontiguousarray)
                or function is np.diag and arguments[0].thing[2].ndim == 2)
            if not shows and not any(item is _MISSING for item in [*known, *known_named.values()]):
                try:
                    return self.from_known(function(*known, **known_named))
                except np.linalg.LinAlgError:
                    raise Unread("a system of equations that cannot be solved") from None
            if function in _SHAPES:
                return self.known_of_shape(function, arguments)
        if function in _JOINS:
            if type(function) is not types.BuiltinFunctionType and function is np.block:
                return self.blocked(arguments)
            rows = _items(self.row(arguments[0])) if len(arguments) else None
            if rows is None:
                raise Unread(f"{function.__name__} of something that the code does not name item by item")
            cells = [self.cells(item) for item in rows]
            kinds = {item.kind for item in cells}
            if len(kinds) > 1 and "b" in kinds:
                raise Unread("arrays of numbers and of truth values put together")
            rest = [self.known_of(item) for item in arguments[1:]]
            options = {name: self.known_of(item) for name, item in named.items()}
            if any(item is _MISSING for item in rest + list(options.values())) or set(options) - {"axis"}:
                raise Unread(f"{function.__name__} with these options")
            return self.array(Cells(function([item.at for item in cells], *rest, **options),
                                    "f" if "f" in kinds else kinds.pop()), fresh=False)
        if function in _SPLITS:
            owner = arguments[0]
            if _kind(owner) == "states":
                owner = self.states_value(owner)
            if _kind(owner) != "array":
                raise Unread(f"{function.__name__} of something that is no array")
            rest = [self.known_of(item) for item in arguments[1:]]
            options = {name: self.known_of(item) for name, item in named.items()}
            if any(item is _MISSING for item in rest + list(options.values())):
                raise Unread(f"{function.__name__} where only the run of the model says how")
            if function in (np.ravel, np.reshape):
                if "copy" in options:
                    raise Unread(f"{function.__name__} with these options")
                return self.shown_again(owner, lambda grid: function(grid, *rest, **options))
            kind, box, grid = owner.thing
            found = function(grid, *rest, **options)
            if type(found) in (list, tuple):
                return self.new_list([_Value(thing=(kind, box, part), numpy=True) for part in found])
            return _Value(thing=(kind, box, found), numpy=True)
        maker = _FUNCTIONS.get(function)
        if maker is None:
            raise Unread(f"a call of {getattr(function, '__name__', function)!r}")
        return maker(self, *arguments, **named)

    def known_of_shape(self, function, arguments):
        value = arguments[0]
        grid = value.thing[2] if self.is_array(value) else self.cells(value).at
        return self.kept(function(grid))

    def blocked(self, arguments):
        """``numpy.block``."""
        kinds = set()

        def places(value):
            items = _items(value)
            if items is not None and _kind(value) == "list":
                return [places(item) for item in items]
            cells = self.cells(value)
            kinds.add(cells.kind)
            return cells.at

        found = np.block(places(arguments[0]))
        if len(kinds) > 1 and "b" in kinds:
            raise Unread("arrays of numbers and of truth values put together")
        return self.array(Cells(found, "f" if "f" in kinds else kinds.pop()), fresh=False)

    def array_ufunc(self, function, arguments):
        """A function of NumPy that works number by number, for arrays of numbers."""
        name = _ONE.get(function)
        if name is not None and len(arguments) == 1:
            return self.worked(lambda to, cells: arrays.math1(to, name, cells), *arguments)
        if function is np.power and len(arguments) == 2:
            return self.array_power(*arguments)
        maker = _UFUNCS.get(function)
        if maker is None or len(arguments) != (1 if function in _OF_ONE else 2):
            raise Unread(f"{function.__name__} of an array")
        return self.worked(maker, *arguments)

    def array_binary(self, operation, left, right):
        if "states" in (_kind(left), _kind(right)):
            raise Unread("arithmetic with a StateArray, which gives a formula")
        return self.worked(lambda to, a, b: arrays.binary(to, operation, a, b), left, right)

    def array_power(self, base, exponent):
        if "states" in (_kind(base), _kind(exponent)):
            raise Unread("arithmetic with a StateArray, which gives a formula")
        known = self.known_of(exponent)
        known = known if type(known) in (int, float) else None
        if known is None and not self.varying(exponent):
            raise Unread("a power whose exponent is worked out from numbers that the model holds")
        if known is None:
            self.result.powers = True
        return self.worked(lambda to, a, b: arrays.power(to, a, b, known), base, exponent)

    # ---- The functions of NumPy ----------------------------------------------------------------
    def _axis(self, named, arguments, allowed=("axis",)):
        """The axis that a reduction is asked for, and nothing else."""
        if set(named) - set(allowed) or len(arguments) > 1:
            raise Unread("a function of an array with these options")
        given = arguments[0] if arguments else named.get("axis")
        axis = None if given is None else self.known_of(given)
        if axis is _MISSING or type(axis) not in (int, type(None)):
            raise Unread("a function of an array with these options")
        return axis

    def _reduced(name):
        def reduced(self, value, *arguments, **named):
            axis = self._axis(named, arguments)
            return self.worked(lambda to, cells: arrays.reduce(to, name, cells, axis), value)
        return reduced

    def _array(copy):
        def array(self, value, dtype=None, copy_=copy, **named):
            if set(named) - {"copy"}:
                raise Unread("an array that is made with these options")
            wanted = named.get("copy")
            again = copy if wanted is None else self.known_of(wanted)
            if again is not None and type(again) is not bool:
                raise Unread("an array that is made with these options")
            if _kind(value) == "states":
                value, again = self.states_value(value), False
            if dtype is not None and dtype.thing is not _NONE:
                if self.is_array(value):
                    return self.converted(value, dtype, again)
                return self.converted(self.array(self.cells(value), fresh=False), dtype, False) \
                    if self.cells(value).at.ndim else self.point(self.numpy_number(value))
            if _kind(value) == "array":
                if not again:
                    return value
                return self.array_method(None, value, "copy", [], {})
            if _is_number(value):
                if not again and value.place in self.points:
                    return value
                return self.point(self.numpy_number(value))
            return self.array(self.cells(value), fresh=False, varies=self.varying(value), ordered=True)
        return array

    def _in_a_row(self, value, dtype=None, **named):
        if named or dtype is not None and dtype.thing is not _NONE:
            raise Unread("an array that is made with these options")
        if _kind(value) == "array":
            return self.shown_again(value, np.ascontiguousarray)
        if _is_number(value):
            raise Unread("an array of one number made of a number")
        return self.array(self.cells(value), fresh=False, varies=self.varying(value), ordered=True)

    def point(self, value):
        """``value`` as an array without axes, which ``+=`` changes for whoever holds it."""
        if value.known is not None:
            return value
        value = self.moved(value)
        self.points[value.place] = set()
        return value

    def numpy_number(self, value):
        """``value`` as one of NumPy's numbers."""
        self.floats(value)
        if _truth(value) is not False or _whole(value) is not False:
            raise Unread("one of NumPy's numbers made of a whole number")
        return _Value(place=self.number(value), numpy=True, varies=value.varies)

    def _filled(number):
        def filled(self, like, *arguments, **named):
            wanted = arguments[0] if arguments else named.get("dtype")
            grid = like.thing[2] if self.is_array(like) else self.cells(like).at
            kind = "f" if _kind(like) == "states" else like.thing[1].kind if self.is_array(like) else self.cells(like).kind
            kinds = {"f": float, "i": np.int64, "b": bool}
            dtype = kinds[kind] if wanted is None or wanted.thing is _NONE else wanted.thing
            if number is None or set(named) - {"dtype"} or not isinstance(dtype, type):
                raise Unread("an array that is made with these options")
            return self.known_array(np.full(grid.shape, number, dtype=dtype))
        return filled

    def _full(self, shape, fill, *arguments, **named):
        if arguments or named:
            raise Unread("an array that is made with these options")
        known = self.known_of(shape)
        cells = self.cells(fill)
        if known is _MISSING or cells.at.ndim:
            raise Unread("an array whose shape only the run of the model gives")
        return self.array(Cells(np.full(known, int(cells.at), dtype=np.int64), cells.kind), fresh=False,
                          varies=fill.varies)

    def _full_like(self, like, fill):
        grid = like.thing[2] if self.is_array(like) else self.cells(like).at
        kind = "f" if _kind(like) == "states" else like.thing[1].kind if self.is_array(like) else self.cells(like).kind
        cells = self.cells(fill)
        if cells.at.ndim or kind != "f":
            raise Unread("an array that is made with these options")
        return self.array(Cells(np.full(grid.shape, int(cells.at), dtype=np.int64)), fresh=False, varies=fill.varies)

    def _clip(self, value, lower=None, upper=None, **named):
        lower = named.pop("a_min", named.pop("min", lower))
        upper = named.pop("a_max", named.pop("max", upper))
        if named:
            raise Unread("clip with these options")
        ends = [None if end is None or end.thing is _NONE else self.cells(end) for end in (lower, upper)]
        return self.array(arrays.clip(self, self.cells(value), *ends),
                          varies=self.varying(value, *(end for end in (lower, upper) if end is not None)))

    def _where(self, test, *values):
        if len(values) != 2:
            raise Unread("numpy.where with one value")
        known = self.known_of(test)
        if type(known) is bool:
            test = _Value(place=self.constant(known), truth=True, numpy=True)
        found = self.worked(arrays.where, test, *values)
        return found if self.is_array(found) else self.point(found)

    def _norm(self, value, order=None, axis=None, **named):
        if named:
            raise Unread("a norm with these options")
        order, axis = (None if item is None else self.known_of(item) for item in (order, axis))
        if order is _MISSING or axis is _MISSING:
            raise Unread("a norm with these options")
        return self.worked(lambda to, cells: arrays.norm(to, cells, axis, order), value)

    def _close(everywhere):
        def close(self, left, right, relative=None, absolute=None, equal_nan=None, **named):
            relative, absolute = named.pop("rtol", relative), named.pop("atol", absolute)
            equal_nan = False if equal_nan is None else self.known_of(equal_nan)
            if named or type(equal_nan) is not bool:
                raise Unread("a comparison with these options")
            relative = _Value(known=1e-05) if relative is None else relative
            absolute = _Value(known=1e-08) if absolute is None else absolute

            def told(to, *cells):
                found = arrays.close(to, *cells, equal_nan=equal_nan)
                return arrays.reduce(to, "all", found) if everywhere else found

            found = self.worked(told, left, right, relative, absolute)
            if everywhere:
                found.numpy = False
            return found
        return close

    def _equal(self, left, right, equal_nan=None):
        equal_nan = False if equal_nan is None else self.known_of(equal_nan)
        if type(equal_nan) is not bool:
            raise Unread("a comparison with these options")
        if left.thing is _NONE or right.thing is _NONE:
            return _Value(known=False)
        first, second = self.cells(left), self.cells(right)
        if first.shape != second.shape:
            return _Value(known=False)
        if not first.at.size:
            return _Value(known=True)
        found = arrays.compare(self, ops.EQ, first, second)
        if equal_nan:
            found = arrays.both(self, found, arrays.both(self, arrays.missing(self, first),
                                                         arrays.missing(self, second)), either=True)
        place = int(arrays.reduce(self, "all", found).at)
        return _Value(place=place, truth=True, varies=self.varying(left, right))

    def _interp(self, x, xp, fp):
        ends = [self.states_value(item) if _kind(item) == "states" else item for item in (xp, fp)]
        ends = [item if _kind(item) == "array" else self.array(self.cells(item), fresh=False) for item in ends]
        if any(not self.is_array(item) or item.thing[2].ndim != 1 for item in ends) \
                or ends[0].thing[2].shape != ends[1].thing[2].shape or not ends[0].thing[2].size:
            raise Unread("an interpolation in something other than two rows of numbers")
        if any(item.thing[1].table is None and item.thing[1].known is None for item in ends) and self.repeats:
            raise Unread("an interpolation in a loop that counts")
        numbers = [self.row_table(item) for item in ends]
        cells = self.cells(x)
        out = self.block(cells.at.size)
        for place, source in zip(out, cells.at.ravel()):
            self.add(ops.INTERP, place, source, *numbers)
        return self.array(Cells(out.reshape(cells.shape)), varies=self.varying(x, *ends))

    def _searchsorted(self, row, values, side=None):
        side = "left" if side is None else self.known_of(side)
        if side not in ("left", "right"):
            raise Unread("a search with these options")
        if _kind(row) == "states":
            row = self.states_value(row)
        elif _kind(row) != "array":
            row = self.array(self.cells(row), fresh=False)
        if row.thing[2].ndim != 1:
            raise Unread("a search in something other than a row of numbers")
        if row.thing[1].table is None and row.thing[1].known is None and self.repeats:
            raise Unread("a search in a loop that counts")
        number = self.row_table(row)
        cells = self.cells(values)
        out = self.block(cells.at.size)
        for place, source in zip(out, cells.at.ravel()):
            self.add(ops.SEARCH, place, source, number, int(side == "right"))
        return self.array(Cells(out.reshape(cells.shape), "i"), varies=self.varying(values, row))

    def _diff(self, value):
        cells = self.cells(value)
        if cells.at.ndim != 1:
            raise Unread("the differences of something other than a row")
        return self.array(arrays.binary(self, ops.SUB, cells.view(cells.at[1:]), cells.view(cells.at[:-1])),
                          varies=self.varying(value))

    def _diag(self, value):
        cells = self.cells(value)
        if cells.at.ndim == 2:
            if _kind(value) == "states":
                value = self.states_value(value)
            # A part of the matrix, into which NumPy puts no number.
            found = self.array(cells.view(np.diagonal(cells.at)), fresh=False, varies=self.varying(value),
                               closed="the diagonal of a matrix")
            found.thing[1].taken = True
            if _kind(value) == "array":
                value.thing[1].closed = value.thing[1].closed or "a matrix whose diagonal is read"
            return found
        if cells.at.ndim != 1:
            raise Unread("the diagonal of something other than a row or a matrix")
        found = np.full((cells.at.size,) * 2, self.constant(0.0), dtype=np.int64)
        np.fill_diagonal(found, cells.at)
        return self.array(cells.view(found), fresh=False, varies=self.varying(value))

    def _inverse(self, matrix):
        count = self.cells(matrix).shape[0]
        return self.worked(arrays.solve, matrix, self.known_array(np.eye(count)))

    def _of(function, **how):
        def called(self, *values):
            return self.worked(lambda to, *cells: function(to, *cells, **how), *values)
        return called

    def _length(self, value, axis=None):
        axis = None if axis is None else self.known_of(axis)
        return self.kept(np.size(value.thing[2] if self.is_array(value) else self.cells(value).at, axis))


_METHODS = {"sum": np.sum, "mean": np.mean, "max": np.max, "min": np.min, "prod": np.prod, "any": np.any, "all": np.all,
            "dot": np.dot, "cumsum": np.cumsum, "clip": np.clip, "argmax": np.argmax, "argmin": np.argmin,
            "trace": np.trace, "searchsorted": np.searchsorted}
_VIEWS = ("reshape", "ravel", "transpose", "squeeze", "swapaxes")
# These put arrays together: the same function puts the grids of their places together.
_JOINS = (np.concatenate, np.hstack, np.vstack, np.stack, np.column_stack, np.block)
# These show the numbers of one array in another way.
_SPLITS = (np.split, np.array_split, np.transpose, np.reshape, np.ravel, np.squeeze, np.expand_dims, np.atleast_1d,
           np.atleast_2d, np.moveaxis, np.swapaxes, np.flip)
_SHAPES = (np.shape, np.ndim)
_KNOWN_ONLY = (np.linspace, np.arange, np.eye, np.identity, np.zeros, np.ones, np.empty, np.geomspace, np.logspace,
               np.tile, np.repeat, np.diag, np.full)
_FUNCTIONS = {
    np.array: Grids._array(True), np.asarray: Grids._array(False), np.asanyarray: Grids._array(False),
    np.ascontiguousarray: Grids._in_a_row,
    np.sum: Grids._reduced("sum"), np.mean: Grids._reduced("mean"), np.max: Grids._reduced("max"),
    np.min: Grids._reduced("min"), np.prod: Grids._reduced("prod"), np.all: Grids._reduced("all"),
    np.any: Grids._reduced("any"), np.argmax: Grids._of(lambda to, cells: arrays.largest(to, "argmax", cells)),
    np.argmin: Grids._of(lambda to, cells: arrays.largest(to, "argmin", cells)),
    np.dot: Grids._of(arrays.matmul, dot=True), np.outer: Grids._of(arrays.outer),
    np.cross: Grids._of(arrays.cross), np.trace: Grids._of(arrays.trace), np.cumsum: Grids._of(arrays.running),
    np.linalg.solve: Grids._of(arrays.solve), np.linalg.inv: Grids._inverse, np.linalg.norm: Grids._norm,
    np.zeros_like: Grids._filled(0), np.ones_like: Grids._filled(1), np.empty_like: Grids._filled(0),
    np.full: Grids._full, np.full_like: Grids._full_like, np.clip: Grids._clip, np.where: Grids._where,
    np.isclose: Grids._close(False), np.allclose: Grids._close(True), np.array_equal: Grids._equal,
    np.interp: Grids._interp, np.searchsorted: Grids._searchsorted, np.diff: Grids._diff, np.diag: Grids._diag,
    np.size: Grids._length,
}
_ONE = _NUMPY
_OF_ONE = (np.negative, np.isfinite, np.isnan, np.logical_not, np.square)
_UFUNCS = {
    np.add: lambda to, a, b: arrays.binary(to, ops.ADD, a, b), np.subtract: lambda to, a, b: arrays.binary(to, ops.SUB, a, b),
    np.multiply: lambda to, a, b: arrays.binary(to, ops.MUL, a, b), np.divide: lambda to, a, b: arrays.binary(to, ops.DIV, a, b),
    np.matmul: arrays.matmul, np.maximum: arrays.larger,
    np.minimum: lambda to, a, b: arrays.larger(to, a, b, ops.NMIN2), np.negative: arrays.negative,
    np.arctan2: lambda to, a, b: arrays.two(to, ops.ATAN2, a, b), np.hypot: lambda to, a, b: arrays.two(to, ops.HYPOT, a, b),
    np.isfinite: arrays.finite, np.isnan: arrays.missing, np.logical_not: arrays.turned,
    np.logical_and: arrays.both, np.logical_or: lambda to, a, b: arrays.both(to, a, b, True),
    np.square: lambda to, a: arrays.binary(to, ops.MUL, a, a),
}


def is_function(held):
    """Whether ``held`` is a function of NumPy that is read here, whatever kind of object it is."""
    try:
        return held in _FUNCTIONS or held in _JOINS or held in _SPLITS or held in _SHAPES or held in _KNOWN_ONLY
    except TypeError:
        return False
