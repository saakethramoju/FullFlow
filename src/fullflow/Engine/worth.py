"""Whether making code for a network's transient solves pays: Python runs them until it does."""

from __future__ import annotations

# A build is expected to take this long on the first run of a model, and this much longer
# for each State and attribute its components read or write; measured over the examples.
_BUILD_SECONDS = 0.22
_BUILD_SECONDS_AN_ITEM = 0.0006
# Steps timed in Python before the rest of a solve is forecast from them: this many where
# the forecast is several times the cost of a build, and more where it is close.
_PROBE = 2
_SETTLED = 8
_SURE = 4.0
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
        if self.open:
            return
        if self.python_seconds >= self.cost:
            # The solves so far took as long as a build: this one starts on compiled code.
            self.open = True
            return
        timed = cache.__dict__.get("_evaluation_seconds")
        # The first evaluations of a network also fill caches and read data: only the shortest
        # of several says what one costs.
        if left is not None and timed is not None and timed[0] >= _SETTLED:
            evaluations = _EVALUATIONS + _MATRIX_SHARE * (len(cache.iteration_variables) + 1)
            if left * evaluations * timed[1] >= _SURE * self.cost:
                # The steps to come take several times as long in Python as a build, by their
                # evaluations alone. Where it is closer than that, the first steps are timed.
                self.open = True

    def stepped(self, seconds, left):
        """Python took one step in ``seconds``; about ``left`` are still to come."""
        self.python_seconds += seconds
        self.left = left
        recent = self.recent
        recent.append(seconds)
        if len(recent) > _RECENT:
            del recent[0]
        if not self.open and self.forecast() >= _TWICE * self.cost:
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
