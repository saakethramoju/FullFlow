"""What code does with Python's own constructs, each compared with Python.

A component is evaluated beside a clock that counts from 0 to 1. Its code is read once
into compiled code, and where a value of the solve decides which way the code goes, both
ways are read. Each case here is a construct for which reading it that way has to
be told from running it: a loop's ``else``, ``finally``, an iterator that gives its
items once, a name given inside an expression, a list that changes while it is gone
through, the kind of a number, an operator that changes its object, an array that
two hold. Where the code cannot do what Python does, the component is left to Python;
either way the numbers are Python's, with the value only saved and with it used
by an equation of another component.
"""

import collections
import math
import types

import numpy as np
import pytest

from fullflow import Component, Network, State, Transient
from fullflow.Engine import runtime


class Clock(Component):
    """x counts the time: 0 at the start, 1 at the end of the solve."""

    def __init__(self, name, network, x, x_dot=None):
        self.setup()

    def evaluate_states(self):
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


class Follower(Component):
    """A level that follows what the part gives, so that the value is used by an equation."""

    def __init__(self, name, network, source, level, level_dot=None):
        self.setup()

    def evaluate_states(self):
        self.level_dot.value = self.source.value - self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


class Part(Component):
    def __init__(self, name, network, x, out=None):
        self.setup()


def solved(kind, compiled, followed):
    """(the saved values of ``out`` and of the follower's level, the code of the model or None) for one ``kind`` beside the clock."""
    saved = runtime.COMPILED
    runtime.COMPILED = compiled
    try:
        network = Network("Check")
        x = State(0.0)
        Clock("Clock", network, x=x)
        if issubclass(kind, Holds):
            part = kind("Part", network, x=x, flows=State(np.zeros(3)), other=State(np.zeros(3)))
        else:
            part = kind("Part", network, x=x)
        network.track("out", part.out)
        if followed:
            network.track("level", Follower("Follower", network, source=part.out, level=State(0.5)).level)
        solver = Transient(network)
        tracked = solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]
        entry = solver._cache().__dict__.get("_compiled_transient")
    finally:
        runtime.COMPILED = saved
    return {name: np.array(found["values"]) for name, found in tracked.items()}, entry[1] if entry is not None else None


# ---- ``break`` and ``continue`` in the ``else`` of a loop --------------------------------------------

class LeaveTwoLoops(Part):
    def __init__(self, name, network, x, out=None):
        self.rows = ((0.2, 0.9), (0.5, 0.6), (0.3, 0.4))
        self.setup()

    def evaluate_states(self):
        found = -1.0
        for row in self.rows:
            for limit in row:
                if limit < self.x.value:
                    found = limit
                    break
            else:
                continue
            break
        self.out.value = found


class ElseContinue(Part):
    def evaluate_states(self):
        total = 0.0
        for i in range(3):
            for j in range(3):
                if j > 3.0 * self.x.value:
                    break
                total += 1.0
            else:
                total += 10.0
                continue
            total += 100.0
        self.out.value = total


class ElseBreak(Part):
    def evaluate_states(self):
        total = 0.0
        for i in range(3):
            for j in range(3):
                if j > 3.0 * self.x.value:
                    break
                total += 1.0
            else:
                total += 10.0
                break
            total += 100.0
        self.out.value = total


class ElseContinueKnown(Part):
    """Which way the loops go is known when the code is read: only the sum is a value of the solve."""

    def evaluate_states(self):
        total = 0.0
        for i in range(3):
            for j in range(3):
                if j > i:
                    break
                total += self.x.value
            else:
                total += 10.0
                continue
            total += 100.0
        self.out.value = total


class ElseContinueInWhile(Part):
    def evaluate_states(self):
        total = 0.0
        i = 0
        while i < 3:
            i += 1
            for j in range(3):
                if j > 3.0 * self.x.value:
                    break
                total += 1.0
            else:
                total += 10.0
                continue
            total += 100.0
        self.out.value = total


class ElseAlone(Part):
    def evaluate_states(self):
        total = 0.0
        for i in range(3):
            for j in range(3):
                if j > 3.0 * self.x.value:
                    break
                total += 1.0
            else:
                total += 10.0
            total += 100.0
        self.out.value = total


_CASES_C = [
    (ElseAlone, "an else without break or continue (for comparison)"),
    (LeaveTwoLoops, "else: continue, then break: leaving two loops at once"),
    (ElseContinue, "continue in the else of the inner loop"),
    (ElseBreak, "break in the else of the inner loop"),
    (ElseContinueKnown, "continue in the else, with nothing but a sum that depends on the solve"),
    (ElseContinueInWhile, "continue in the else of a for loop inside a while loop"),
]


# ---- ``finally`` on the ways out of a handler --------------------------------------------------------

class TabledD(Part):
    def __init__(self, name, network, x, out=None):
        self.table = {"a": 1.0}
        self.items = [1.0, 2.0]
        self.setup()


class Falls(TabledD):
    """For comparison: the handler ends, and finally follows."""

    def evaluate_states(self):
        self.out.value = 1.0 + self.x.value
        try:
            value = self.table["missing"]
        except KeyError:
            value = 2.0
        finally:
            self.out.value = 7.0 + self.x.value


class HandlerReturns(TabledD):
    def evaluate_states(self):
        self.out.value = 1.0 + self.x.value
        try:
            value = self.table["missing"]
        except KeyError:
            return
        finally:
            self.out.value = 7.0 + self.x.value


class ElseReturns(TabledD):
    def evaluate_states(self):
        self.out.value = 1.0 + self.x.value
        try:
            value = self.table["a"]
        except KeyError:
            value = 0.0
        else:
            return
        finally:
            self.out.value = 7.0 + self.x.value


class HandlerContinues(TabledD):
    def evaluate_states(self):
        total = 0.0
        for key in ("a", "b", "a", "c"):
            try:
                value = self.table[key]
            except KeyError:
                continue
            finally:
                total += 100.0
            total += value * self.x.value
        self.out.value = total


class HandlerFails(TabledD):
    """The handler fails itself: the inner finally runs before the outer handler takes the error."""

    def evaluate_states(self):
        self.out.value = 1.0 + self.x.value
        try:
            try:
                value = self.table["missing"]
            except KeyError:
                value = self.items[5]
            finally:
                self.out.value = 5.0 + self.x.value
        except IndexError:
            pass


class NoHandlerFits(TabledD):
    def evaluate_states(self):
        self.out.value = 1.0 + self.x.value
        try:
            try:
                value = self.table["missing"]
            except IndexError:
                value = 2.0
            finally:
                self.out.value = 5.0 + self.x.value
        except KeyError:
            pass


class Releases(TabledD):
    """What `finally` is for: a count that is put back however the block is left."""

    def evaluate_states(self):
        depth = 1.0
        for key in ("a", "missing"):
            depth += 1.0
            try:
                gain = self.table[key]
            except KeyError:
                break
            finally:
                depth -= 1.0
        self.out.value = depth + self.x.value


_CASES_D = [
    (Falls, "a handler that ends (for comparison)"),
    (HandlerReturns, "a handler that returns"),
    (ElseReturns, "an else that returns"),
    (HandlerContinues, "a handler that goes on with its loop"),
    (Releases, "a handler that leaves its loop"),
    (HandlerFails, "a handler that fails itself, inside another try"),
    (NoHandlerFits, "no handler that fits, inside another try"),
]


# ---- ``zip``, ``enumerate``, ``map``, ``filter``, ``reversed`` and generators give their items once ----

def twice(value):
    return 2.0 * value


def positive(value):
    return value > 0.0


class TabledE(Part):
    def __init__(self, name, network, x, out=None):
        self.table = {"a": 1.0}
        self.setup()


class ListTwice(Part):
    """For comparison: a list is there again."""

    def evaluate_states(self):
        pairs = list(zip((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)))
        first = sum(a * b for a, b in pairs)
        second = sum(a + b for a, b in pairs)
        self.out.value = first + 100.0 * second + self.x.value


class ZipTwice(Part):
    def evaluate_states(self):
        pairs = zip((1.0, 2.0, 3.0), (4.0, 5.0, 6.0))
        first = sum(a * b for a, b in pairs)
        second = sum(a + b for a, b in pairs)
        self.out.value = first + 100.0 * second + self.x.value


class ZipGoesOn(Part):
    def evaluate_states(self):
        pairs = zip((1.0, 2.0, 3.0), (4.0, 5.0, 6.0))
        total = 0.0
        for a, b in pairs:
            total += a * b * self.x.value
            break
        for a, b in pairs:
            total += a + b
        self.out.value = total


class EnumerateGoesOn(Part):
    def evaluate_states(self):
        numbered = enumerate((1.0, 2.0, 3.0))
        total = 0.0
        for index, value in numbered:
            if index == 1:
                break
            total += value * self.x.value
        for index, value in numbered:
            total += 10.0 * value
        self.out.value = total


class MapTwice(Part):
    def evaluate_states(self):
        doubled = map(twice, (1.0, self.x.value))
        self.out.value = sum(doubled) + 100.0 * sum(doubled)


class FilterTwice(Part):
    def evaluate_states(self):
        kept = filter(positive, (1.0, -2.0, 3.0))
        self.out.value = sum(kept) + 100.0 * sum(kept) + self.x.value


class ReversedTwice(Part):
    def evaluate_states(self):
        back = reversed((1.0, 2.0, self.x.value))
        first = list(back)
        self.out.value = float(len(first)) + 100.0 * len(list(back)) + first[0]


class GeneratorTwice(Part):
    def evaluate_states(self):
        squares = (v * v * self.x.value for v in (1.0, 2.0, 3.0))
        self.out.value = sum(squares) + 100.0 * sum(squares)


class GeneratorLate(Part):
    """The items are worked out when they are asked for, with the names as they are then."""

    def evaluate_states(self):
        gain = 1.0
        scaled = (gain * v for v in (1.0, 2.0, 3.0))
        gain = 2.0 + self.x.value
        self.out.value = sum(scaled)


class GeneratorPairs(Part):
    """zip(g, g) takes the items of one generator two at a time."""

    def evaluate_states(self):
        numbers = (v * self.x.value for v in (1.0, 2.0, 3.0, 4.0))
        self.out.value = sum(10.0 * a + b for a, b in zip(numbers, numbers))


class GeneratorSearched(Part):
    """``value in generator`` uses it up as far as the value."""

    def evaluate_states(self):
        numbers = (v for v in (1.0, 2.0, 3.0, 4.0))
        found = 2.0 in numbers
        self.out.value = sum(numbers) + self.x.value + 100.0 * found


class GeneratorFirstOnly(TabledE):
    """The loop leaves at the first item: the second, which would fail, is never worked out."""

    def evaluate_states(self):
        first = 0.0
        try:
            for value in (self.table[key] for key in ("a", "missing")):
                first = value + self.x.value
                break
        except KeyError:
            first = -1.0
        self.out.value = first


class MapNeverAsked(Part):
    def evaluate_states(self):
        try:
            roots = map(math.sqrt, (1.0, -1.0))
            y = 1.0 + self.x.value
        except ValueError:
            y = -1.0
        self.out.value = y


_CASES_E = [
    (ListTwice, "a list gone through twice (for comparison)"),
    (ZipTwice, "zip gone through twice"),
    (ZipGoesOn, "zip: a loop that leaves, and another that goes on"),
    (EnumerateGoesOn, "enumerate: a loop that leaves, and another that goes on"),
    (MapTwice, "map summed twice"),
    (FilterTwice, "filter summed twice"),
    (ReversedTwice, "reversed made into a list twice"),
    (GeneratorTwice, "a generator summed twice"),
    (GeneratorLate, "a generator that uses a name given another value before it is summed"),
    (GeneratorPairs, "zip(g, g) of one generator"),
    (GeneratorSearched, "`in` a generator, then its sum"),
    (GeneratorFirstOnly, "a generator whose second item would fail, left after the first"),
    (MapNeverAsked, "map of a function that would fail, never gone through"),
]


# ---- Names given with ``:=`` inside an expression ----------------------------------------------------

class InIfTest(Part):
    """For comparison: a name given in the test of an if is given on both sides."""

    def evaluate_states(self):
        if (y := 2.0 * self.x.value) > 0.9:
            y = y + 10.0
        self.out.value = y


class InArmF(Part):
    def evaluate_states(self):
        t = 1.0
        y = (t := 2.0) if self.x.value > 0.45 else 3.0
        self.out.value = t + 10.0 * y


class AfterAnd(Part):
    def evaluate_states(self):
        t = 1.0
        flag = self.x.value > 0.45 and (t := 5.0) > 0.0
        self.out.value = t + self.x.value


class AfterOr(Part):
    def evaluate_states(self):
        t = 1.0
        flag = self.x.value > 0.45 or (t := 5.0) > 0.0
        self.out.value = t + self.x.value


class InChain(Part):
    def evaluate_states(self):
        t = 1.0
        flag = 0.45 < self.x.value < (t := 5.0)
        self.out.value = t + self.x.value


class InComprehension(Part):
    def evaluate_states(self):
        total = 0.0
        running = [(total := total + v * self.x.value) for v in (1.0, 2.0, 3.0)]
        self.out.value = total + 100.0 * running[0]


class InGenerator(Part):
    def evaluate_states(self):
        last = -1.0
        count = sum(1 for v in (1.0, 2.0, 3.0, 4.0) if (last := v) > 0.0)
        self.out.value = last + count + self.x.value


_CASES_F = [
    (InIfTest, "a name given in the test of an if (for comparison)"),
    (InArmF, "a name given in one arm of `a if c else b`"),
    (AfterAnd, "a name given after `and`"),
    (AfterOr, "a name given after `or`"),
    (InChain, "a name given at the end of `a < b < c`"),
    (InComprehension, "a running sum kept with := in a list comprehension"),
    (InGenerator, "a name given with := in the test of a generator"),
]


# ---- Lists, dictionaries and objects that a function makes -------------------------------------------

class Grows(Part):
    def evaluate_states(self):
        items = [1.0, 2.0]
        total = 0.0
        for value in items:
            total += value
            if len(items) < 4:
                items.append(10.0 * value)
        self.out.value = total + self.x.value


class Shrinks(Part):
    def evaluate_states(self):
        items = [1.0, 2.0, 3.0, 4.0]
        total = 0.0
        for value in items:
            total += value
            items.pop()
        self.out.value = total + self.x.value


class ValuesLater(Part):
    def evaluate_states(self):
        found = {"a": 1.0}
        values = found.values()
        found["b"] = self.x.value + 1.0
        self.out.value = float(sum(values)) + len(values)


class KeysLater(Part):
    def evaluate_states(self):
        found = {"a": 1.0}
        keys = found.keys()
        found["b"] = self.x.value + 1.0
        self.out.value = float(len(keys)) + self.x.value


class TimesInPlace(Part):
    def evaluate_states(self):
        a = [1.0, self.x.value]
        b = a
        a *= 3
        self.out.value = float(len(b)) + float(sum(b))


class OrInPlace(Part):
    def evaluate_states(self):
        seen = {1.0}
        other = seen
        seen |= {2.0}
        self.out.value = float(len(other)) + self.x.value


class PlusInPlace(Part):
    """For comparison: `+=` on a list is followed."""

    def evaluate_states(self):
        a = [1.0]
        b = a
        a += [self.x.value]
        self.out.value = float(sum(b)) + len(b)


class DefaultRead(Part):
    def evaluate_states(self):
        found = collections.defaultdict(float)
        if self.x.value > 0.45:
            value = found["a"]
        self.out.value = float(len(found)) + self.x.value


class DefaultAdded(Part):
    def evaluate_states(self):
        found = collections.defaultdict(float)
        if self.x.value > 0.45:
            found["a"] += 2.0
        self.out.value = float(len(found)) + self.x.value


class NamespaceSide(Part):
    def evaluate_states(self):
        box = types.SimpleNamespace(a=1.0)
        if self.x.value < 0.45:
            box.a = 5.0
        self.out.value = box.a + self.x.value


class IndexOnce(Part):
    def evaluate_states(self):
        slots = [0.0, 0.0, 0.0]
        order = [2, 0, 1]
        slots[order.pop()] = self.x.value + 1.0
        self.out.value = slots[1] + 10.0 * len(order) + 100.0 * slots[0]


class IndexNext(Part):
    def evaluate_states(self):
        slots = [0.0, 0.0, 0.0]
        places = iter((1, 2, 0))
        slots[next(places)] = self.x.value + 1.0
        self.out.value = slots[1] + 10.0 * next(places) + 100.0 * slots[2]


class ValueFirst(Part):
    """Python works the value out before the place it goes to."""

    def evaluate_states(self):
        slots = [0.0, 0.0, 0.0]
        order = [2, 0, 1]
        slots[order.pop()] = float(order.pop()) + self.x.value
        self.out.value = slots[0] + 10.0 * slots[1] + 100.0 * slots[2] + 1000.0 * len(order)


_CASES_G = [
    (PlusInPlace, "`a += [...]` seen through another name of the list (for comparison)"),
    (Grows, "1. a list appended to while it is gone through"),
    (Shrinks, "1. a list made shorter while it is gone through"),
    (ValuesLater, "2. values() of a dictionary, taken before a key is put in"),
    (KeysLater, "2. keys() of a dictionary, taken before a key is put in"),
    (TimesInPlace, "3. `a *= 3` seen through another name of the list"),
    (OrInPlace, "3. `seen |= {...}` seen through another name of the set"),
    (DefaultRead, "4. a defaultdict read on one side of a test"),
    (DefaultAdded, "4. a defaultdict added to on one side of a test"),
    (NamespaceSide, "5. a namespace made in the function, given a number on one side of a test"),
    (IndexOnce, "6. `slots[order.pop()] = value`"),
    (IndexNext, "6. `slots[next(places)] = value`"),
    (ValueFirst, "6. `slots[order.pop()] = order.pop() + value`"),
]


# ---- The kind of a number that depends on the way the code took --------------------------------------

class OneKind(Part):
    """For comparison: the kind is the same on both ways."""

    def evaluate_states(self):
        y = 1 if self.x.value > 0.45 else 2
        self.out.value = (10.0 if isinstance(y, int) else 20.0) + y


class InArmK(Part):
    def evaluate_states(self):
        y = 1 if self.x.value > 0.45 else 2.5
        self.out.value = (10.0 if isinstance(y, int) else 20.0) + y


class InType(Part):
    def evaluate_states(self):
        y = 1 if self.x.value > 0.45 else 2.5
        self.out.value = (10.0 if type(y) is int else 20.0) + y


class InIf(Part):
    def evaluate_states(self):
        if self.x.value > 0.45:
            y = 3
        else:
            y = 2.5
        self.out.value = (10.0 if isinstance(y, float) else 20.0) + y


class FromMax(Part):
    def evaluate_states(self):
        y = max(1, 3.0 * self.x.value)
        self.out.value = (10.0 if isinstance(y, int) else 20.0) + y


class FromOr(Part):
    def evaluate_states(self):
        y = int(3.0 * self.x.value) or 2.5
        self.out.value = (10.0 if isinstance(y, int) else 20.0) + y


class TruthOrNumber(Part):
    def evaluate_states(self):
        y = True if self.x.value > 0.45 else 2.5
        self.out.value = (10.0 if isinstance(y, bool) else 20.0) + y


class TupleAndList(Part):
    def evaluate_states(self):
        low, high = 0.2, self.x.value
        self.out.value = (5.0 if (low, high) == [low, high] else 1.0) + (7.0 if [low, high] != (low, high) else 0.0) + self.x.value


_CASES_K = [
    (OneKind, "isinstance of a number that is whole on both ways (for comparison)"),
    (InArmK, "isinstance(y, int) for y = 1 if ... else 2.5"),
    (InType, "type(y) is int for y = 1 if ... else 2.5"),
    (InIf, "isinstance(y, float) for y = 3 on one side of an if and 2.5 on the other"),
    (FromMax, "isinstance(y, int) for y = max(1, 3 x)"),
    (FromOr, "isinstance(y, int) for y = int(3 x) or 2.5"),
    (TruthOrNumber, "isinstance(y, bool) for y = True if ... else 2.5"),
    (TupleAndList, "(low, high) == [low, high], which Python never finds equal"),
]


# ---- Operators written with ``=``, comparisons of a class's own, and texts ---------------------------

class Total:
    """A sum whose `+=` counts what is added twice, to tell it from `+`."""

    def __init__(self, value):
        self.value = value

    def __add__(self, other):
        return self.value + other

    def __iadd__(self, other):
        return self.value + 2.0 * other


class Limit:
    """A limit with a margin: a value is below it only when it is below by the margin."""

    def __init__(self, value, margin):
        self.value = value
        self.margin = margin

    def __float__(self):
        return float(self.value)

    def __gt__(self, other):
        return self.value - self.margin > other

    def __lt__(self, other):
        return self.value + self.margin < other

    def __le__(self, other):
        return self.value + self.margin <= other

    def __ge__(self, other):
        return self.value - self.margin >= other


class Held(Part):
    def __init__(self, name, network, x, out=None):
        self.total = Total(1.0)
        self.limit = Limit(0.5, 0.2)
        self.setup()


class Added(Held):
    """For comparison: `+` calls __add__."""

    def evaluate_states(self):
        total = self.total
        total = total + self.x.value
        self.out.value = total


class AddedInPlace(Held):
    def evaluate_states(self):
        total = self.total
        total += self.x.value
        self.out.value = total


class Below(Held):
    def evaluate_states(self):
        self.out.value = (1.0 if self.x.value < self.limit else 2.0) + self.x.value


class LimitAbove(Held):
    def evaluate_states(self):
        self.out.value = (1.0 if self.limit > self.x.value else 2.0) + (4.0 if self.limit <= self.x.value else 0.0) + self.x.value


class TextWithoutTry(Part):
    """For comparison: no try, so the component runs in Python."""

    def evaluate_states(self):
        text = f"{self.x.value:.3f}".strip()
        self.out.value = float(len(text)) + self.x.value


class TextInTry(Part):
    def evaluate_states(self):
        try:
            text = f"{self.x.value:.3f}".strip()
            y = float(len(text))
        except Exception:
            y = -1.0
        self.out.value = y + self.x.value


class TextInTryAttribute(Part):
    def evaluate_states(self):
        try:
            label = "p=" + f"{self.x.value:.1f}".upper()
            y = 1.0
        except AttributeError:
            y = -1.0
        self.out.value = y + self.x.value


_CASES_L = [
    (Added, "1. total = total + value (for comparison)"),
    (AddedInPlace, "1. total += value, on a class with __iadd__"),
    (Below, "2. value < limit, where the limit's class has __gt__ and __float__"),
    (LimitAbove, "2. limit > value and limit <= value"),
    (TextWithoutTry, "3. f'{value:.3f}'.strip() with no try (for comparison)"),
    (TextInTry, "3. f'{value:.3f}'.strip() inside try ... except Exception"),
    (TextInTryAttribute, "3. f'{value:.1f}'.upper() inside try ... except AttributeError"),
]


# ---- An array that a State holds and a name still stands for -----------------------------------------

class Holds(Component):
    """A part with two States that hold arrays."""

    def __init__(self, name, network, x, flows, other, out=None):
        self.setup()


class FilledBefore(Holds):
    """For comparison: filled first, then given to the State."""

    def evaluate_states(self):
        flows = np.zeros(3)
        for index in range(3):
            flows[index] = (index + 1.0) * self.x.value
        self.flows.value = flows
        self.out.value = float(self.flows.value.sum())


class FilledAfter(Holds):
    def evaluate_states(self):
        flows = np.zeros(3)
        self.flows.value = flows
        for index in range(3):
            flows[index] = (index + 1.0) * self.x.value
        self.out.value = float(self.flows.value.sum())


class AddedAfter(Holds):
    def evaluate_states(self):
        flows = np.array([1.0, 2.0, 3.0]) * self.x.value
        self.flows.value = flows
        flows += 1.0
        self.out.value = float(self.flows.value.sum())


class ThroughTheState(Holds):
    """Written through the State, read through the name."""

    def evaluate_states(self):
        flows = np.zeros(3)
        self.flows.value = flows
        self.flows.value[1] = 4.0 + self.x.value
        self.out.value = float(flows[1])


class TwoStates(Holds):
    """One array given to two States."""

    def evaluate_states(self):
        shared = np.zeros(3)
        self.flows.value = shared
        self.other.value = shared
        self.flows.value[0] = self.x.value + 1.0
        self.out.value = float(self.other.value[0])


class StateToState(Holds):
    """One State given the array of another."""

    def evaluate_states(self):
        self.flows.value = np.array([1.0, 2.0, 3.0]) * (1.0 + self.x.value)
        self.other.value = self.flows.value
        self.flows.value[1] = 50.0
        self.out.value = float(self.other.value[1])


_CASES_P = [
    (FilledBefore, "an array filled, then given to a State (for comparison)"),
    (FilledAfter, "an array given to a State, then filled"),
    (AddedAfter, "an array given to a State, then added to in place"),
    (ThroughTheState, "an array given to a State, written through the State, read through its name"),
    (TwoStates, "one array given to two States, written through one, read through the other"),
    (StateToState, "a State given the array of another State, which is then written"),
]


_CASES = _CASES_C + _CASES_D + _CASES_E + _CASES_F + _CASES_G + _CASES_K + _CASES_L + _CASES_P


@pytest.mark.parametrize("followed", [False, True], ids=["only saved", "used by an equation"])
@pytest.mark.parametrize("kind", [kind for kind, _ in _CASES], ids=[what for _, what in _CASES])
def test_the_code_gives_what_python_gives(kind, followed):
    pytest.importorskip("llvmlite")
    python, _ = solved(kind, False, followed)
    compiled, code = solved(kind, True, followed)
    for name in python:
        assert np.allclose(python[name], compiled[name], rtol=1e-7, atol=1e-9, equal_nan=True), name
    # The model has code: at most the part itself is left to Python.
    assert code is not None


# ---- A function that runs in Python and gives a name ----------------------------------------------

def unread(value):
    """Stands for a package the reader does not read: a loop of this kind is left to Python."""
    k = 0
    while True:
        k += 1
        if k > 2:
            break
    return value


def fluid(level):
    """Stands for a property package: what it gives says in a name which phase the fluid is in."""
    return unread(types.SimpleNamespace(phase="vapor" if level > 1.5 else "liquid",
                                        quality=None if level <= 1.5 else 0.5 * level,
                                        wet=True if level > 1.5 else 0.5, density=1.5 * level))


class Rises(Component):
    """A level that rises at a rate set by what it takes."""

    def __init__(self, name, network, level, density, phase, level_dot=None, taken=None):
        self.setup()

    def take(self):
        return (2.0 if self.phase.value == "vapor" else 1.0) + self.density.value

    def evaluate_states(self):
        self.taken.value = self.take()
        self.level_dot.value = 0.8 - 0.05 * self.taken.value

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


class RisesMaybe(Rises):
    def take(self):
        quality = self.phase.value
        return 2.25 if quality is None else 3.0 * quality


class RisesWet(Rises):
    def take(self):
        wet = self.phase.value
        return (5.0 if wet is True else 1.0) + wet + self.density.value


@pytest.mark.parametrize("kind, output", [(Rises, "phase"), (RisesMaybe, "quality"), (RisesWet, "wet")],
                         ids=["a name", "None or a number", "a float or True"])
def test_what_a_function_in_python_gives_that_is_no_number_is_followed(kind, output):
    """The phase turns in the middle of the solve: the name the code was read with is not the name for good."""
    pytest.importorskip("llvmlite")
    from fullflow import Lookup

    found = {}
    for compiled in (False, True):
        saved = runtime.COMPILED
        runtime.COMPILED = compiled
        try:
            network = Network("Phase")
            level = State(1.0)
            gas = Lookup("Fluid", network, fluid, level=level)
            tank = kind("Tank", network, level=level, density=gas.density, phase=getattr(gas, output))
            network.track("level", level)
            network.track("taken", tank.taken)
            tracked = Transient(network).solve(dt=0.05, t_final=2.0, history="tracked")["tracked"]
            found[compiled] = {name: np.array(entry["values"]) for name, entry in tracked.items()}
        finally:
            runtime.COMPILED = saved
    assert found[False]["level"][-1] > 1.5 > found[False]["level"][0]
    for name in found[False]:
        assert np.allclose(found[True][name], found[False][name], rtol=1e-9, atol=0.0), name


# ---- With ``accuracy``, a side that is left to Python ---------------------------------------------

class Vessel(Component):
    """Pressure relaxes to a rising supply; the instants it passes through a window are noted."""

    def __init__(self, name, network, time, pressure, low, high, time_dot=None, pressure_dot=None):
        self.passed = []
        self.setup()

    def evaluate_states(self):
        self.time_dot.value = 1.0
        if self.low.value < self.pressure.value < self.high.value:
            self.passed.append(self.time.value)
        self.pressure_dot.value = 3.0 * (1.0 + 2.0 * self.time.value * self.time.value - self.pressure.value)

    @property
    def dynamics(self):
        return [(self.time, self.time_dot), (self.pressure, self.pressure_dot)]


@pytest.mark.parametrize("window", [(0.2, 0.25), (0.9, 0.95)])
def test_a_substep_that_meets_a_side_left_to_python_is_not_one_that_cannot_be_solved(window):
    """Python takes the step, with the accuracy asked for: no warning, and the exact answer as closely."""
    pytest.importorskip("llvmlite")
    import warnings

    def exact(t):
        # p' = 3 (1 + 2 t^2 - p), p(0) = 0.
        return 13.0 / 9.0 - 4.0 / 3.0 * t + 2.0 * t * t - 13.0 / 9.0 * np.exp(-3.0 * t)

    errors = {}
    for compiled in (False, True):
        saved = runtime.COMPILED
        runtime.COMPILED = compiled
        try:
            network = Network("Vessel")
            pressure = State(0.0)
            Vessel("Vessel", network, time=State(0.0), pressure=pressure, low=State(window[0]), high=State(window[1]))
            network.track("pressure", pressure)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                result = Transient(network).solve(dt=0.05, t_final=1.0, history="tracked", accuracy=1e-6)
            values = np.asarray(result["tracked"]["pressure"]["values"])
            errors[compiled] = float(np.max(np.abs(values - exact(np.asarray(result["time"])))))
        finally:
            runtime.COMPILED = saved
    assert errors[True] <= max(10.0 * errors[False], 1e-5)


# ---- What a module or a class holds under a name ---------------------------------------------------

LAW = math.cos


def gentle(value):
    return 0.5 * value


class ByLaw(Part):
    """Uses the law that the module holds under a name."""

    def evaluate_states(self):
        self.out.value = LAW(self.x.value) + 1.0


class ByClassLaw(Part):
    """Uses the law that its class holds under a name."""

    law = math.cos

    def evaluate_states(self):
        self.out.value = type(self).law(self.x.value) + 1.0


def study(kind, changes, compiled):
    """The last value of ``out`` after each of ``changes``, each made before a solve of the same network."""
    saved = runtime.COMPILED
    runtime.COMPILED = compiled
    try:
        network = Network("Study")
        x = State(0.0)
        Clock("Clock", network, x=x)
        part = kind("Part", network, x=x)
        network.track("out", part.out)
        solver = Transient(network)
        start = network.snapshot()
        found = []
        for change in changes:
            network.restore(start)
            change(part)
            found.append(float(solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]["out"]["values"][-1]))
    finally:
        runtime.COMPILED = saved
    return found, solver


@pytest.mark.parametrize("kind", [ByLaw, ByClassLaw], ids=["a name of the module", "a name of the class"])
def test_a_built_in_function_under_a_name_of_the_models_own_is_followed(kind, monkeypatch):
    """A study gives the name another law before a solve: the code is made for the law that is there."""
    pytest.importorskip("llvmlite")
    import sys

    module = sys.modules[__name__]

    def give(law):
        def change(part):
            if kind is ByLaw:
                monkeypatch.setattr(module, "LAW", law)
            else:
                monkeypatch.setattr(ByClassLaw, "law", law)
        return change

    changes = [give(law) for law in (math.cos, math.sin, math.exp, gentle, math.cos)]
    python, _ = study(kind, changes, False)
    compiled, _ = study(kind, changes, True)
    assert len(set(python)) == 4
    assert compiled == pytest.approx(python, rel=1e-12)


# ---- NumPy told to raise ---------------------------------------------------------------------------

class RootRaises(Part):
    def evaluate_states(self):
        try:
            with np.errstate(invalid="raise"):
                margin = float(np.sqrt(0.45 - self.x.value))
        except FloatingPointError:
            margin = -1.0
        self.out.value = margin


def test_numpy_told_to_raise_inside_a_with_is_left_to_python():
    pytest.importorskip("llvmlite")
    python, _ = solved(RootRaises, False, False)
    compiled, code = solved(RootRaises, True, False)
    assert np.any(python["out"] == -1.0)
    assert np.array_equal(python["out"], compiled["out"])
    assert code is not None and code.python_steps


class Root(Part):
    def evaluate_states(self):
        self.out.value = float(np.sqrt(np.float64(2.0 - self.x.value)))


def test_nothing_is_compiled_while_numpy_is_told_to_raise():
    """``np.seterr(invalid="raise")`` makes an error in Python of what the code would give as NaN."""
    pytest.importorskip("llvmlite")
    before = np.seterr(invalid="raise")
    try:
        assert runtime.numpy_raises() and not runtime.compiling()
        values, code = solved(Root, True, False)
        assert code is None
    finally:
        np.seterr(**before)
    assert not runtime.numpy_raises()
    again, code = solved(Root, True, False)
    assert code is not None and np.array_equal(values["out"], again["out"])


# ---- Code of the model's own that sorts and formats ------------------------------------------------

class Stage:
    def __init__(self, name, weight):
        self.name, self.weight = name, weight

    def __format__(self, spec):
        return self.name

    def __lt__(self, other):
        return self.weight < other.weight


def by_weight(stage):
    return stage.weight


class Lightest(Part):
    def __init__(self, name, network, x, out=None):
        self.stages = [Stage("first", 3.0), Stage("second", 2.0), Stage("third", 5.0)]
        self.gains = {"first": 1.0, "second": 10.0, "third": 100.0}
        self.setup()

    def evaluate_states(self):
        first = sorted(self.stages, key=by_weight)[0]
        self.out.value = self.gains[f"{first}"] * (1.0 + self.x.value)


class LightestByItself(Lightest):
    def evaluate_states(self):
        first = sorted(self.stages)[0]
        self.out.value = self.gains[f"{first}"] * (1.0 + self.x.value)


@pytest.mark.parametrize("kind", [Lightest, LightestByItself], ids=["a key function", "the comparison of the class"])
def test_what_a_sort_and_a_text_read_is_followed(kind):
    """The weights change between two solves: the order is that of the weights that are there."""
    pytest.importorskip("llvmlite")

    def weights(*values):
        def change(part):
            for stage, value in zip(part.stages, values):
                stage.weight = value
        return change

    changes = [weights(3.0, 2.0, 5.0), weights(1.0, 2.0, 5.0), weights(9.0, 8.0, 5.0), weights(3.0, 2.0, 5.0)]
    python, _ = study(kind, changes, False)
    compiled, _ = study(kind, changes, True)
    assert python == pytest.approx([20.0, 2.0, 200.0, 20.0])
    assert compiled == pytest.approx(python, rel=1e-12)


# ---- A study that makes its settings anew for every solve ------------------------------------------

class Settings:
    def __init__(self, gain, steps):
        self.gain, self.steps = gain, steps


class Configured(Part):
    def __init__(self, name, network, x, out=None):
        self.settings = Settings(1.0, [0.1, 0.2])
        self.setup()

    def evaluate_states(self):
        self.out.value = self.settings.gain * (self.settings.steps[0] + self.settings.steps[1] * self.x.value)


def law(value, gain=1.0):
    return gain * value


class Defaulted(Part):
    def evaluate_states(self):
        self.out.value = law(1.0 + self.x.value)


@pytest.fixture
def programs(monkeypatch):
    """One entry for each time code is made for a model."""
    pytest.importorskip("llvmlite")
    from fullflow.Engine.compiler import program as compiler

    made = []
    original = compiler.CompiledTransient.__init__

    def counting(self, *arguments, **named):
        made.append(1)
        original(self, *arguments, **named)

    monkeypatch.setattr(compiler.CompiledTransient, "__init__", counting)
    return made


def test_a_settings_object_made_anew_with_another_list_is_read_as_the_code_runs(programs):
    changes = [lambda part, k=k: setattr(part, "settings", Settings(1.0 + k, [0.1 * k, 0.2 + k])) for k in range(12)]
    python, _ = study(Configured, changes, False)
    del programs[:]
    compiled, solver = study(Configured, changes, True)
    assert compiled == pytest.approx(python, rel=1e-12)
    assert len(programs) <= 3
    assert solver._cache().__dict__["_compiled_transient"][1] is not None


def test_the_default_of_an_argument_that_a_study_changes_is_read_as_the_code_runs(programs, monkeypatch):
    def give(gain):
        def change(part):
            monkeypatch.setattr(law, "__defaults__", (gain,))
        return change

    changes = [give(1.0 + 0.5 * k) for k in range(12)]
    python, _ = study(Defaulted, changes, False)
    del programs[:]
    compiled, solver = study(Defaulted, changes, True)
    assert len(set(python)) == 12
    assert compiled == pytest.approx(python, rel=1e-12)
    assert len(programs) <= 3


# ---- A ``raise`` that its own ``try`` takes --------------------------------------------------------

class Unknown(KeyError):
    pass


def gain_of(table, key):
    if key not in table:
        raise Unknown(key)
    return table[key]


class Helped(Part):
    def __init__(self, name, network, x, out=None):
        self.table = {"plain": 2.0}
        self.setup()

    def evaluate_states(self):
        try:
            gain = gain_of(self.table, "boost")
        except Unknown:
            gain = 3.0
        self.out.value = gain * (1.0 + self.x.value)


def test_a_raise_that_its_own_try_takes_ends_no_evaluation():
    """Python gets to the ``raise`` at every evaluation, and to the handler after it: so does the code."""
    pytest.importorskip("llvmlite")
    python, _ = solved(Helped, False, True)
    saved = runtime.COMPILED
    runtime.COMPILED = True
    try:
        network = Network("Check")
        x = State(0.0)
        Clock("Clock", network, x=x)
        part = Helped("Part", network, x=x)
        network.track("out", part.out)
        network.track("level", Follower("Follower", network, source=part.out, level=State(0.5)).level)
        solver = Transient(network)
        tracked = solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]
    finally:
        runtime.COMPILED = saved
    for name in python:
        assert np.allclose(python[name], np.array(tracked[name]["values"]), rtol=1e-9, atol=0.0)
    code = solver._cache().__dict__["_compiled_transient"][1]
    assert code is not None and not code.python_steps and not code.python_branches
    assert solver.step_solver.engine_statistics["python_points"] == 0


# ---- A State that two components write --------------------------------------------------------------

class Gives(Component):
    def __init__(self, name, network, x, value=None):
        self.setup()

    def evaluate_states(self):
        self.value.value = 3.0 + 2.0 * self.x.value


class Overrides(Component):
    """Writes the same State, above a mark."""

    def __init__(self, name, network, x, target):
        self.setup()

    def evaluate_states(self):
        if self.x.value > 0.45:
            self.target.value = 10.0


class Reads(Component):
    def __init__(self, name, network, source, out=None):
        self.setup()

    def evaluate_states(self):
        self.out.value = self.source.value


@pytest.mark.parametrize("order", ["Gives Overrides Reads", "Gives Reads Overrides", "Overrides Gives Reads",
                                   "Overrides Reads Gives", "Reads Gives Overrides", "Reads Overrides Gives"])
def test_a_reader_stays_where_python_keeps_it_among_two_that_write_one_state(order):
    """What the second one writes on one side of a test does not move the reader behind it."""
    pytest.importorskip("llvmlite")
    found = {}
    for compiled in (False, True):
        saved = runtime.COMPILED
        runtime.COMPILED = compiled
        try:
            network = Network("Order")
            x = State(0.0)
            Clock("Clock", network, x=x)
            shared = State(0.0)
            out = State(0.0)
            for name in order.split():
                if name == "Gives":
                    Gives("Gives", network, x=x, value=shared)
                elif name == "Overrides":
                    Overrides("Overrides", network, x=x, target=shared)
                else:
                    Reads("Reads", network, source=shared, out=out)
            network.track("out", out)
            solver = Transient(network)
            found[compiled] = np.array(solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]["out"]["values"])
        finally:
            runtime.COMPILED = saved
    assert np.array_equal(found[True], found[False])
    assert solver._cache().__dict__["_compiled_transient"][1] is not None
