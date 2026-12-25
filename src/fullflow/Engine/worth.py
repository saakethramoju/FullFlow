"""Whether making code for a network's transient solves pays: Python runs them until it does."""

from __future__ import annotations

import hashlib
import os
import sys

# A build is expected to take this long on the first run of a model, and this much longer
# for each State and attribute its components read or write; measured over the examples
# when a build also made the loop that takes the steps. That loop is one program for every
# model now, and a small model's build takes 0.08 to 0.18 s. The numbers are left as they
# were all the same: what a build takes goes by more than the count of States (a model
# with many Sequences took 0.3 s for 21 of them), and lower numbers sent solves to compiled
# code that then took longer than in Python.
_BUILD_SECONDS = 0.22
_BUILD_SECONDS_AN_ITEM = 0.0006
# Steps timed in Python before the rest of a solve is forecast from them: this many where
# the forecast is several times the cost of a build, and more where it is close.
_PROBE = 2
_SETTLED = 8
_SURE = 4.0
# Before the first step the time in Python is only known from below; it has to be this many
# builds' time for code to be made then.
_AHEAD = 1.5
# A solve that has run this many builds' time in Python gets its code whatever the forecast.
_PATIENCE = 10.0
# Later steps are often shorter than the first ones, and a build that does not pay makes a
# first solve slower than it was: the rest of a solve has to promise this many builds' time.
_TWICE = 2.0
# A step evaluates the network about this often, and once more for each unknown in this
# share of the steps, where the matrix is made again. With the time of one evaluation, which
# is known before the first step, that is what sends a large model's solve to compiled code
# from its start.
_EVALUATIONS = 3
_MATRIX_SHARE = 0.15
# Step times the forecast is made from.
_RECENT = 8


# What a script's earlier runs showed is kept with the compiled code, under a name for the
# model. A solve in Python is worth adding up between runs when it took this share of a build:
_KEEP = 0.5
# and a run on compiled code is repeated when it took less than this share of a run in Python.
_FASTER = 0.9
# Past this many runs in a row that a time with a build in it sent to Python, they are counted from one again.
_SENT = 1024.0


def _times(kept, found):
    """What a note says of earlier runs: its times, each a number, and whether code was made.

    Anything else in the file is left out, so that a note of another make, or one that
    another tool wrote under this name, only means that the runs are timed again.
    """
    note = {}
    for name in ("python", "compiled", "spent", "again", "sent"):
        value = kept.number(found, name)
        if value is not None:
            note[name] = value
    if "sent" in note and not (note["sent"].is_integer() and note["sent"] < _SENT):
        # No count of runs: they are counted anew.
        del note["sent"]
    for name in ("made", "tried"):
        if found.get(name) is True:
            note[name] = True
    return note


def _mark(cache):
    """A name for the model of ``cache`` that is the same at every run of its script.

    It is made of the script and of the kinds of the components, so that it stays
    the same when numbers in the script are edited.
    """
    main = getattr(sys.modules.get("__main__"), "__file__", None)
    kinds = [type(component).__module__ + "." + type(component).__qualname__ for component in cache.component_list]
    text = repr((os.path.abspath(main) if main else "", kinds, len(cache.iteration_variables),
                 len(cache.transient_items)))
    return hashlib.sha256(text.encode()).hexdigest()


def worth_of(network):
    """The ``Worth`` of ``network``, made when first asked for."""
    worth = network.__dict__.get("_transient_worth")
    if worth is None:
        worth = network._transient_worth = Worth()
    return worth


class Worth:
    """Whether code is made for one network's transient solves, kept from one solve to the next.

    Making code takes a few tenths of a second for a small model and more for a
    large one, which is longer than many solves take in Python. A solve therefore
    starts in Python, as it always ran, and code is made

    - before its first step, when the steps to come would take several times as long
      in Python as the build, by the time of the evaluations they need alone;
    - after its first steps, when their times show that the rest of the solve would take
      twice as long in Python as the build;
    - in the middle of a solve that has run ten builds' time in Python whatever was forecast,
      so that a wrong forecast costs a tenth at most;
    - at the start of a later solve, once the solves so far have taken as long in Python
      as a build: more of them are then likely to follow.

    A first solve is so never made slower by a build that does not pay for itself.

    A script that is run again and again makes one solve each time. What its runs took is
    therefore kept with the compiled code: the time in Python adds up from run to run as
    it does from solve to solve, and once a run on compiled code and a run in Python have
    both been timed, later runs take the faster way from their start.
    """

    # Network snapshots need not look inside.
    _holds_no_states = True

    def __init__(self):
        self.open = False           # code is made from now on
        self.python_seconds = 0.0   # time the network's solves have run in Python
        self.recent = []            # how long the last steps took in Python
        self.left = None            # steps this solve still has to take, when that is known
        self.cost = _BUILD_SECONDS  # seconds a build is expected to take
        self.version = None         # the network's structure when the time was added up
        self.mark = None            # the model's name among what earlier runs left
        self.note = {}              # what they left
        self.noted = False          # this run has left its own
        self.started = None         # whether this run's first solve started on compiled code
        self.kept_before = 0        # programs kept on disk when it started
        self.sent = 0.0             # how many runs in a row a time with a build in it has sent to Python
        self.trying = False         # this run tries the code again all the same,
        self.tried = False          # as the run before did, which had to make it
        self.before = 0.0           # time in Python before this solve
        # Seconds in Python below which this solve stays there, because earlier runs showed a
        # solve of the script to be no faster on compiled code; 0 when they showed no such thing.
        self.declined = 0.0

    def __reduce__(self):
        # A copy of a network starts as a new one.
        return Worth, ()

    def begin(self, cache, left):
        """A solve starts with about ``left`` steps to take; None when that is not known."""
        if self.version is not None and self.version != cache.version:
            # Another structure than the time was added up for.
            self.open = False
            self.python_seconds = 0.0
        self.version = cache.version
        self.left = left
        self.recent = []
        self.cost = self.expected(cache)
        self.before = self.python_seconds
        self.declined = 0.0
        if self.open:
            return
        if self.python_seconds >= self.cost:
            # The solves so far took as long as a build: this one starts on compiled code.
            self.open = True
            return
        if not self.noted and self._earlier_runs(cache):
            # Also for ``initialize()``, which a script calls before the solve those runs timed.
            return
        self.ahead(cache, left)

    def ahead(self, cache, left):
        """Before a step is taken: make code when the evaluations of the steps to come already cost more.

        Called when a solve starts and again when its start has been made consistent, which
        evaluates the network several times.
        """
        if self.open or left is None:
            return
        timed = cache.__dict__.get("_evaluation_seconds")
        # The first evaluations of a network also fill caches and read data: only the shortest
        # of several says what one costs.
        if timed is None or timed[0] < _SETTLED:
            return
        evaluations = _EVALUATIONS + _MATRIX_SHARE * (len(cache.iteration_variables) + 1)
        seconds = left * evaluations * timed[1]
        if seconds >= _AHEAD * self.cost and seconds >= self.declined:
            # The shortest evaluation, the fewest of them a step makes and nothing for the solver
            # around them: Python takes longer than this. Where it is closer, the first steps are timed.
            self.open = True

    def _earlier_runs(self, cache):
        """Start on compiled code where earlier runs of the script showed that it pays; True when so."""
        try:
            from .compiler import cache as kept
        except ImportError:
            return False
        if self.mark is None:
            self.mark = _mark(cache)
            self.note = _times(kept, kept.note(self.mark) or {})
            self.kept_before = kept.saved
        python, compiled = self.note.get("python"), self.note.get("compiled")
        if python and compiled:
            # A run in Python and a run on compiled code were both timed: the faster way is taken.
            self.open = compiled < _FASTER * python
            if not self.open and self.note.get("again"):
                # The time for compiled code is that of a run which made its code, as the runs of
                # a model that is being edited do: a run on kept code may be far shorter. The
                # second, fourth and eighth run that this sends to Python try the code again, and
                # every eighth after that; and where such a try had to make the code, the run
                # after it tries too, which finds it in the folder unless the model was edited
                # once more.
                self.sent = self.note.get("sent", 0.0) + 1.0
                if self.sent > _SENT:
                    self.sent = 1.0
                self.tried = bool(self.note.get("tried"))
                self.open = self.tried or self.sent in (2.0, 4.0) or self.sent % 8.0 == 0.0
                self.trying = self.open
            if not self.open:
                # Python it is, unless this solve turns out much longer than the one that was timed.
                self.declined = _TWICE * python
        elif self.note.get("spent", 0.0) >= self.cost:
            # The runs so far took as long in Python as a build.
            self.open = True
        self.started = "compiled" if self.open else "python"
        return self.open

    def ended(self, cache, seconds, compiled):
        """A solve ended after ``seconds``; ``compiled`` says whether it ended on compiled code.

        The first solve of a run is what a later run of the script will make again. Only times
        that were measured are kept: no solve is sent back to Python on a forecast.
        """
        if self.noted or self.mark is None:
            return
        self.noted = True
        try:
            from .compiler import cache as kept
        except ImportError:
            return
        note = dict(self.note)
        if self.sent:
            note["sent"] = self.sent
            note.pop("tried", None)
            if self.trying and not self.tried and compiled and kept.saved != self.kept_before:
                # This try made its code: the next run tries what it kept.
                note["tried"] = True
        if self.started == "python" and not compiled:
            note["python"] = seconds
            if seconds >= _KEEP * self.cost:
                note["spent"] = note.get("spent", 0.0) + seconds
        elif self.started == "python" and compiled:
            # Code was made part of the way: a later run starts on it. A time in Python that an
            # earlier, shorter solve left no longer stands for this one.
            note["spent"] = max(note.get("spent", 0.0), self.cost)
            note.pop("python", None)
        elif compiled:
            if kept.saved == self.kept_before:
                # The code was loaded from disk, as it will be at later runs.
                note["compiled"] = seconds
                note.pop("again", None)
                note.pop("sent", None)
                note.pop("tried", None)
            elif note.get("made"):
                # It was made again although an earlier run made it. Once, that is what a new
                # FullFlow or a model that was edited asks for, and says nothing of the runs to
                # come; twice in a row, it is what the runs of this script do.
                note["again"] = note.get("again", 0.0) + 1.0
                if note["again"] >= 2.0:
                    note["compiled"] = seconds
            note["made"] = True
        if note != self.note:
            self.note = note
            kept.keep_note(self.mark, note)

    def stepped(self, seconds, left):
        """Python took one step in ``seconds``; about ``left`` are still to come."""
        self.python_seconds += seconds
        self.left = left
        recent = self.recent
        recent.append(seconds)
        if len(recent) > _RECENT:
            del recent[0]
        if not self.open:
            here = self.python_seconds - self.before
            forecast = self.forecast()
            if forecast >= _TWICE * self.cost and here + forecast >= self.declined:
                self.open = True
            elif here >= max(_PATIENCE * self.cost, self.declined):
                # Whatever the forecasts said, this solve has taken many builds' time in Python.
                # Code is made now: if little is left, that costs a tenth more at most, and if
                # much is left, the forecasts were wrong and the rest is not spent in Python.
                self.open = True

    def spent(self, seconds):
        """Python spent ``seconds`` on this network outside its steps, as at the start of a solve."""
        self.python_seconds += seconds

    def forecast(self):
        """Seconds the steps still to come are expected to take in Python; 0 while too few were timed."""
        if self.left is None or len(self.recent) < _PROBE:
            return 0.0
        # The first step of a solve also sets the solver up; the shortest of the rest stands for a step.
        seconds = self.left * min(self.recent[1:])
        if len(self.recent) < _SETTLED and seconds < _SURE * self.cost:
            # One step in a few takes much longer than the others: wait for more of them.
            return 0.0
        return seconds

    def expected(self, cache):
        """Seconds a build for the network of ``cache`` is expected to take."""
        entry = cache.__dict__.get("_engine_evaluation")
        items = 0
        if entry is not None:
            trace = entry[1].trace
            items = sum(map(len, trace.reads.values())) + sum(map(len, trace.writes.values()))
        return _BUILD_SECONDS + _BUILD_SECONDS_AN_ITEM * items
