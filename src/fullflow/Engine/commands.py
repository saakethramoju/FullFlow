"""The numbers of a command that sets a ``StateArray``, each as a Sequence of one number.

Compiled code, and the search for switches, hold one number for each command.
A Sequence that sets a ``StateArray`` stands there as one ``CommandNumber`` for
each value of its target. What they hold is what the Sequence itself holds:
Python can take the next step at any time, and the other way about.
"""

from __future__ import annotations

import weakref

import numpy as np

# Sequence -> its numbers, the same objects as long as it lives. It is not held by the Sequence:
# a copy of a network makes its own.
_numbers = weakref.WeakKeyDictionary()


class _Column:
    """One column of a table of commands, as the table holds it now."""

    __slots__ = ("number",)

    def __init__(self, number):
        self.number = number

    @property
    def _value(self):
        number = self.number
        rows = np.asarray(number.sequence.values.value, dtype=float)
        return np.ascontiguousarray(rows.reshape(len(rows), -1)[:, number.place])


def _shared(name):
    """An attribute that is the Sequence's own, the same for every number of its command."""

    def given(self):
        return getattr(self.sequence, name)

    def give(self, value):
        setattr(self.sequence, name, value)

    return property(given, give)


def _part(name):
    """An attribute that holds a whole command: this number of it."""

    def given(self):
        command = getattr(self.sequence, name)
        return None if command is None else float(command.flat[self.place])

    def give(self, value):
        sequence = self.sequence
        command = getattr(sequence, name)
        if value is None:
            # None yet: so is every number of it.
            setattr(sequence, name, None)
            return
        command = np.array(sequence.target.value if command is None else command, dtype=float)
        command.flat[self.place] = value
        command.flags.writeable = False
        setattr(sequence, name, command)

    return property(given, give)


class CommandNumber:
    """Number ``place`` of the commands of a Sequence, in the place of a Sequence of one number."""

    _holds_no_states = True
    # An abort and a command from a trace belong to the Sequence, and a jump needs a target of one number.
    _command_entries = _abort_entries = _jumps = ()

    def __init__(self, sequence, place, given):
        self._of = weakref.ref(sequence)
        self.place = place
        self._given = given     # what the function gave last, for all the numbers of the command: see ``_once``
        self.values = _Column(self)

    @property
    def sequence(self):
        return self._of()

    @property
    def target(self):
        return self.sequence.target._flat_members[self.place]

    _event_command = _part("_event_command")
    _sample_command = _part("_sample_command")
    _sample_memory = _shared("_sample_memory")
    _sample_index = _shared("_sample_index")
    _sample_origin = _shared("_sample_origin")
    _step_held = _shared("_step_held")

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.sequence, name)

    # ---- What Python asks of a Sequence between steps ------------------------------------
    def _once(self, asked, work):
        """What ``work`` gives the Sequence, worked out once for all the numbers of one command.

        ``asked`` says what for. A number that asks for the same again has it worked out again,
        as a Sequence of one number calls its function each time.
        """
        given = self._given
        if not given or self.place in given[2] or not _same(given[0], asked):
            command = work()
            given[:] = asked, command, set()
        given[2].add(self.place)
        return given[1]

    def _event_request_from_inputs(self, time_value, values):
        values = tuple(values)
        command = self._once(("event", float(time_value), *values),
                             lambda: self.sequence._event_request_from_inputs(time_value, values))
        return float(command.flat[self.place])

    def _event_request(self, time_value):
        sequence = self.sequence
        command = self._once(("event now", float(time_value), *sequence._event_probe_inputs()),
                             lambda: sequence._event_request(time_value))
        return float(command.flat[self.place])

    def _initialize_event(self):
        if self.place == 0:
            self.sequence._initialize_event()

    def _accept_event(self, command):
        self._event_command = command
        self.target.value = float(command)

    def _sample_from_inputs(self, time_value, measured):
        command, memory = self._once(("sample", float(time_value), self._sample_index, *measured),
                                     lambda: self.sequence._sample_from_inputs(time_value, measured))
        return float(command.flat[self.place]), memory


def _same(first, second):
    """Whether two rows of numbers are the same ones; anything that is no number has to be the same object."""
    return len(first) == len(second) and all(
        a is b or (type(a) is type(b) and type(a) in (float, int, bool, str, np.float64) and a == b)
        for a, b in zip(first, second))


def numbers_of(sequence):
    """The Sequences of one number that ``sequence`` stands for: itself, or one for each value of its target."""
    if type(sequence) is CommandNumber or getattr(sequence, "_shape", None) is None:
        return (sequence,)
    found = _numbers.get(sequence)
    if found is None:
        given = []
        found = _numbers[sequence] = tuple(CommandNumber(sequence, place, given)
                                           for place in range(len(sequence.target._flat_members)))
    return found


def each_number(sequences):
    """``numbers_of`` each of ``sequences``, in a row."""
    return tuple(number for sequence in sequences for number in numbers_of(sequence))


def owners(sequences):
    """The Sequences that ``sequences`` are or are numbers of, each once."""
    found = {}
    for sequence in sequences:
        owner = sequence.sequence if type(sequence) is CommandNumber else sequence
        found[id(owner)] = owner
    return tuple(found.values())


def whole(changed):
    """``changed``, (object, {name: value}) of what a step changed, with the numbers of a command put together."""
    if not any(type(item) is CommandNumber for item, _ in changed):
        return changed
    found, places = [], {}
    for item, fields in changed:
        if type(item) is not CommandNumber:
            found.append((item, fields))
            continue
        sequence = item.sequence
        for name, value in fields.items():
            place = places.get((id(sequence), name))
            if place is None:
                place = places[(id(sequence), name)] = len(found)
                found.append((sequence, {name: value}))
            if name in ("_event_command", "_sample_command"):
                held = found[place][1]
                if type(held[name]) is not np.ndarray:
                    held[name] = np.full(sequence._shape, np.nan)
                held[name].flat[item.place] = value
    return tuple(found)


def recorded(previous):
    """``previous``, (Sequence, old command, new command) of each switch, with one entry for each Sequence.

    Its commands are given as a record holds them: a number, or a list for a StateArray. The new
    commands are in force already, so the old ones are those but for the numbers that switched.
    """
    found, arrays = [], {}
    for sequence, old, new in previous:
        if type(sequence) is not CommandNumber:
            found.append((sequence, as_held(old), as_held(new)))
            continue
        owner = sequence.sequence
        if id(owner) not in arrays:
            arrays[id(owner)] = (np.array(owner._event_command), np.array(owner._event_command))
            found.append((owner, None, None))
        before, after = arrays[id(owner)]
        before.flat[sequence.place], after.flat[sequence.place] = old, new
    return [(sequence, *(part.tolist() for part in arrays[id(sequence)])) if id(sequence) in arrays
            else (sequence, old, new) for sequence, old, new in found]


def as_held(command):
    """A command of a Sequence as its records hold it: a number, or a list for a StateArray."""
    return command.tolist() if type(command) is np.ndarray else float(command)
