"""Whether making code for a network's transient solves pays: Python runs them until it does."""

from __future__ import annotations

import hashlib
import os
import sys

# A build is expected to take this long on the first run of a model, and this much longer
# for each State and attribute its components read or write; measured over the examples.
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
        self.before = 0.0           # time in Python before this solve
        self.estimate = None        # what this solve was expected to take in Python, when code was made for it
        self.declined = False       # earlier runs showed this solve to be no faster on compiled code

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
        self.estimate = None
        self.declined = False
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
        if self.open or self.declined or left is None:
            return
        timed = cache.__dict__.get("_evaluation_seconds")
        # The first evaluations of a network also fill caches and read data: only the shortest
        # of several says what one costs.
        if timed is None or timed[0] < _SETTLED:
            return
        evaluations = _EVALUATIONS + _MATRIX_SHARE * (len(cache.iteration_variables) + 1)
        seconds = left * evaluations * timed[1]
        if seconds >= _AHEAD * self.cost:
            # The shortest evaluation, the fewest of them a step makes and nothing for the solver
            # around them: Python takes longer than this. Where it is closer, the first steps are timed.
            self.open = True
            self.estimate = seconds

    def _earlier_runs(self, cache):
        """Start on compiled code where earlier runs of the script showed that it pays; True when so."""
        try:
            from .compiler import cache as kept
        except ImportError:
            return False
        if self.mark is None:
            self.mark = _mark(cache)
            self.note = kept.note(self.mark) or {}
            self.kept_before = kept.saved
        python, compiled = self.note.get("python"), self.note.get("compiled")
        if python and compiled:
            # Both ways were timed: the faster one is taken, for the whole of this solve.
            self.open = compiled < _FASTER * python
            self.declined = not self.open
        elif self.note.get("spent", 0.0) >= self.cost:
            # The runs so far took as long in Python as a build.
            self.open = True
        self.started = "compiled" if self.open else "python"
        return self.open

    def ended(self, cache, seconds, compiled):
        """A solve ended after ``seconds``; ``compiled`` says whether it ended on compiled code.

        The first solve of a run is what a later run of the script will make again.
        """
        if self.noted or self.mark is None:
            return
        self.noted = True
        try:
            from .compiler import cache as kept
        except ImportError:
            return
        note = dict(self.note)
        if self.started == "python" and not compiled:
            note["python"] = seconds
            if seconds >= _KEEP * self.cost:
                note["spent"] = note.get("spent", 0.0) + seconds
        elif self.started == "python" and compiled:
            # Code was made part of the way: a later run starts on it. What the solve was expected
            # to take in Python stands for a run in Python until one is timed.
            note["spent"] = max(note.get("spent", 0.0), self.cost)
            if self.estimate is not None and "python" not in note:
                note["python"] = self.estimate
        elif compiled:
            if kept.saved == self.kept_before or note.get("made"):
                # The code was loaded from disk, as it will be at later runs; or it was made
                # again although an earlier run made it, which later runs will do too.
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
        if not self.open and not self.declined:
            forecast = self.forecast()
            if forecast >= _TWICE * self.cost:
                self.open = True
                self.estimate = self.python_seconds - self.before + forecast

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
