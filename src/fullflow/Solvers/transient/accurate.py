"""Steps of a chosen accuracy.

``Transient.solve(accuracy=...)`` takes its own steps between the times results are
kept at, and holds the error of each below the accuracy. ``Control`` chooses the
steps and judges them. A step is taken by stages (``stages.Stages``) where the model
allows it. Where it does not, as where a component reads the step size, and where
the stages get nowhere, the step is worked out with 1, 2, 3 and more backward Euler
substeps whose answers are combined so that their errors cancel.

The model is evaluated on the compiled buffers where the network allows it
(``switching.Switching``) and by the general solver where it does not
(``AccurateSteps``). Both are a route that ``Control`` drives in the same way, so a
run goes from one to the other between steps and keeps what it has learned.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from fullflow.Exceptions import SensorDataStop, TransientStepError
from fullflow.Solvers.rates import _current, _zero_like
from fullflow.System.State import State

from .stages import ITERATIONS, REAL, Stages

# The substeps of each row. The error of a row falls in whole powers of the substep, so
# combining the rows cancels one power after another.
SUBSTEPS = (1, 2, 3, 4, 5, 6, 7, 8)

# How an attempt ended. SHORT: its rows stopped where their substeps would be shorter than
# rates that feed back allow, before two of them were there to compare.
ACCEPTED, REJECTED, UNSOLVED, SHORT = 1, 2, 3, 4


# What a component in Python keeps from call to call goes with the calls that are made: those
# of a step by stages are at times that go back and forth.
REMEMBERS = "a component in Python keeps values from call to call"


def remembers(compiled):
    """Whether a component that runs in Python gives itself a plain attribute, which it can keep from call to call."""
    return any(not type(slot.owner).__module__.startswith("fullflow.")
               for index in compiled.python_steps for slot in compiled.python_io[index][1])


# How far a point is moved, against the size of each unknown, to see whether rows hold the last
# step: less where the model cannot be evaluated that far off.
_MOVED = (1.0e-4, 1.0e-6, 1.0e-8)


def _differ(first, second):
    """Whether two sets of rows differ by more than rounding."""
    return bool(np.max(np.abs(first - second), initial=0.0)
                > 1.0e-9 * (np.max(np.abs(first), initial=0.0) + np.max(np.abs(second), initial=0.0)))


def least_substep(context):
    """The shortest substep that backward differences can take in a model with the rates of ``context``.

    Zero where no rate feeds back into what it is the rate of. Where rates do, a difference
    over less than a few times their feedback has no sensible solution
    (``RateContext.closing``), and where that feedback could not be measured, a probe step
    is the shortest that is known to be safe.
    """
    from fullflow.Solvers import rates

    if context is None or rates.FEEDBACK_TIMES is None or not context.stepped:
        return 0.0
    if context.feedback is None:
        return rates.PROBE_FRACTION * context.nominal_dt if context.nominal_dt else 0.0
    return rates.FEEDBACK_TIMES * context.feedback


class Control:
    """The steps of one solve of a chosen accuracy: how large they are and how each is judged.

    A route gives it:

    - ``mark()``: the point an attempt starts from, to return to;
    - ``again(start)`` before another row and ``back(start)`` when the attempt is given up;
    - ``substeps(start, now, h, end, count)``: ``count`` accepted backward Euler substeps, False
      when one does not converge;
    - ``numbers()``: the numbers to combine at the point reached, ``unknowns()``: the ones
      that are judged, ``judged``: where those are among the numbers, and ``smooth()``:
      which numbers are combined (None for all);
    - ``place(numbers, end)``: the combined answer made consistent, False when it cannot be;
    - ``single(end, h)``: one accepted backward Euler step of ``h`` as the last resort.

    For steps by stages it gives what ``stages.Stages`` asks for, and:

    - ``by_stages()``: why its steps cannot be taken by stages, or None where they can;
    - ``arrive(start, unknowns, stored, end)``: the end of a step by stages made the accepted
      point, consistent; False when it cannot be.
    """

    # A value that stays below this is held to an absolute error, of this times the accuracy.
    SMALL = 1.0e-3
    # The least closely a stretch is followed before it is taken as one backward Euler step.
    COARSEST = 1.0e-2
    # Accepted steps for which a step that could not be solved stays out of reach.
    PATIENCE = 8
    # Steps, each a quarter of the last, that are tried where a step is shorter than a substep may be.
    TRIES = 4
    # The same where a substep does not converge: down to a thousandth of the first. A model
    # that Newton solves only in steps shorter than that would take them by the thousand.
    DEPTH = 6
    # The share of the accuracy that the error of one step by stages is held to.
    SHARE = 0.25
    # How far the stages of a step may be from solved at the most, as a share of that.
    CLOSE = 0.03
    # The share of a step that Newton could not solve which the next ones may take, and the
    # most steps for which that holds.
    REACH = 0.7
    LONGEST = 512
    # Steps by stages between two results at the most, before substeps take the rest; and
    # the steps among them that Newton could not solve with matrices made where they start,
    # once those are more than one for every four that were taken.
    MOST = 5000
    STALLS = 32
    # Substeps solved less closely than this share of the accuracy leave too much in their combined answer.
    LOOSE = 0.01
    # Steps by stages from one point that may fail, other than in Newton, before substeps take the rest.
    FAILURES = 6
    # Results that are kept by substeps, at the most, after a step in which the stages got nowhere.
    REST = 64

    def __init__(self, accuracy):
        self.accuracy = float(accuracy)
        self.reach = None       # the step the last stretch showed can be taken
        self.peaks = None       # the largest size each unknown has had
        self.tight = None       # how closely substeps are solved
        self.barrier = None     # [a step too large to solve, accepted steps it still holds for]
        self.judged_against = None      # what each unknown is judged against in the attempt at hand
        self.stages = Stages()
        self.stride = None      # the step by stages the last stretch showed can be taken
        self.before = None      # (error, step) of the last step by stages that was taken
        self.lid = None         # [step that Newton could not solve, steps it stays out of reach, as many again]
        self.brief = False      # whether the stages stopped at a stretch too short for them
        self.lagged = None      # whether the equations change with the step before, where a component reads it
        self.stuck = 0          # steps in a row, between results, in which the stages got nowhere
        self.rest = 0           # such steps still to take by substeps before the stages are tried again
        self.why = None         # why the steps of this run are not taken by stages, where they are not
        self.taken = [0, 0]     # steps taken by stages and by substeps, for the statistics
        # What the run says when it ends: how many stretches could not be followed as closely as
        # asked, the first time that happened, and the least closely one of them was followed
        # (inf for one backward Euler step).
        self.misses = 0
        self.missed = None
        self.loose = 0          # steps whose substeps could not be solved as closely as the accuracy needs
        self.loosest = None     # the loosest they were solved
        self.coarsest = None

    def report(self):
        return self.misses, self.missed, self.coarsest, self.loose, self.loosest, tuple(self.taken)

    def set_report(self, kept):
        """What the run has to say as it was at ``kept``: a step that is not taken leaves nothing to say."""
        self.misses, self.missed, self.coarsest, self.loose, self.loosest, taken = kept
        self.taken = list(taken)

    def state(self):
        """What the run has learned and has to say, to put back where a step is given to another route.

        The other route then takes the step as it would have from the start, whatever
        the tries before it found out.
        """
        return (self.reach, self.peaks, self.tight, None if self.barrier is None else list(self.barrier),
                self.report(), (self.stride, self.before, self.stuck, self.rest, list(self.taken),
                                None if self.lid is None else list(self.lid)))

    def set_state(self, kept):
        self.reach, self.peaks, self.tight, barrier, report, staged = kept
        self.barrier = None if barrier is None else list(barrier)
        self.set_report(report)
        self.stride, self.before, self.stuck, self.rest, taken, lid = staged
        self.taken = list(taken)
        self.lid = None if lid is None else list(lid)

    def rows(self, allowed):
        """More rows for a smaller error: each row cancels one more power of the step."""
        return int(min(max(math.ceil(-0.75 * math.log10(allowed)) + 1, 3), len(SUBSTEPS)))

    def sizes(self, *points):
        """What each unknown is judged against: the largest it has been, and not less than ``SMALL``."""
        size = self.peaks
        for point in points:
            size = np.maximum(size, np.abs(point))
        return np.maximum(size, self.SMALL * np.maximum(size, 1.0))

    def fine(self):
        """How far each unknown may still move where Newton stops on a substep of this attempt.

        The tolerance of a substep is one on its rows, which can leave more in an unknown
        than the answers are combined to reach: Newton goes on until its next step would
        move no unknown by more than ``tight`` of what the unknown is judged against.
        """
        return None if self.judged_against is None else self.tight * self.judged_against

    def error(self, fine, coarse, start, allowed):
        """How many times the allowed error two answers for the unknowns differ by."""
        scale = self.sizes(fine, start)
        error = np.abs(fine - coarse) / (allowed * scale)
        if not np.all(np.isfinite(error)):
            return math.inf
        return float(np.max(error, initial=0.0))

    @staticmethod
    def _hopeless(errors, row, most):
        """Whether the rows still to come cannot bring the error within reach.

        Where the rows converge, each new one divides the error by a factor that
        grows with its number of substeps. The factor between the last two rows,
        carried on in that way, says where the last row would end.
        """
        ratio = errors[-1] / errors[-2]
        expected = errors[-1]
        for later in range(row + 1, most):
            expected *= ratio * (row + 1) / (later + 1)
        return not expected <= 10.0

    def attempt(self, route, now, size, end, allowed, most, wanted=0):
        """One step from ``now`` to ``end``: (outcome, error against the allowed one, rows, closest).

        ACCEPTED leaves the route at ``end`` with the combined answer, made consistent;
        otherwise the route is as it was. REJECTED: the rows that were worked out do
        not agree closely enough, and ``closest`` is (the smallest error among them,
        the rows that took). UNSOLVED: a substep did not converge before two rows were
        there to compare; ``rows`` is then the row that stopped. SHORT: the same, where
        the row that stopped is one whose substeps are too short to take. ``wanted``
        rows are worked out whatever the first ones show.
        """
        judged = route.judged
        smooth = route.smooth()
        start = route.mark()
        first = route.unknowns()
        self.judged_against = self.sizes(first)
        table, errors = [], []
        accepted = short = False
        least = route.least()
        for j in range(most):
            count = SUBSTEPS[j]
            if size / count < least:
                # Substeps too short for backward differences of rates that feed back are not taken.
                short = True
                break
            if j:
                route.again(start)
            if not route.substeps(start, now, size / count, end, count):
                break
            row = [route.numbers()]
            if j and row[0].shape != table[0][0].shape:
                break
            for k in range(1, j + 1):
                finer, coarser = row[k - 1], table[j - 1][k - 1]
                with np.errstate(invalid="ignore", over="ignore"):
                    change = (finer - coarser) / (count / SUBSTEPS[j - k] - 1.0)
                # Whole numbers and flags are not combined: they keep the finest answer.
                combine = np.isfinite(change) if smooth is None else smooth & np.isfinite(change)
                row.append(np.where(combine, finer + change, finer))
            table.append(row)
            if j:
                errors.append(self.error(row[j][judged], row[j - 1][judged], first, allowed))
                if errors[-1] <= 1.0:
                    accepted = True
                    break
                if wanted <= j + 1 < most and j > 1 and self._hopeless(errors, j, most):
                    # More rows would not bring this within reach. A smaller step will.
                    break
        if accepted:
            if route.place(table[-1][-1], end):
                self.peaks = np.maximum(self.peaks, np.abs(route.unknowns()))
                return ACCEPTED, errors[-1], len(table), None
            route.back(start)
            return UNSOLVED, math.inf, 1, None
        route.back(start)
        if not errors:
            return (SHORT if short else UNSOLVED), math.inf, len(table), None
        best = int(np.argmin(errors))
        return REJECTED, errors[-1], len(table), (errors[best], best + 2)

    def advance(self, route, now, t_new, dt, rtol):
        """Take the way from ``now`` to ``t_new`` in steps whose error is held below the accuracy.

        True leaves the route at ``t_new``, consistent, with that point as its
        history. False when no step could be solved; the caller puts the route back.
        """
        if self.peaks is None or np.shape(self.peaks) != np.shape(route.unknowns()):
            self.peaks = np.abs(route.unknowns())
        # Substeps are solved more closely than the error they are combined to reach.
        if self.tight is None:
            self.tight = max(min(rtol, 1.0e-3 * self.accuracy), 1.0e-13)
        # Where no step can be solved, the run has learned nothing: the route that takes the
        # step next takes it as this one found it.
        begun = self.state()
        self.why = route.by_stages()
        if self.why is None and self.rest:
            self.rest -= 1
        elif self.why is None:
            now = self._staged(route, now, t_new, dt)
            if now >= t_new:
                self.stuck = 0
                return True
            if not self.brief:
                # The stages got no further: substeps take the rest, and the next steps too.
                self.stuck += 1
                self.rest = min(2 ** (self.stuck - 1), self.REST)
        if self._substeps(route, now, t_new, dt, rtol):
            return True
        # Nothing was learned of the steps, but where the stages got nowhere they are not
        # tried again at once for the same stretch.
        stuck, rest = self.stuck, self.rest
        self.set_state(begun)
        self.stuck, self.rest = stuck, rest
        return False

    def _staged(self, route, now, t_new, dt):
        """Take the way from ``now`` towards ``t_new`` in steps by stages; the time they got to.

        The route is left at that time, consistent, with that point as its history.
        """
        stages = self.stages
        # No step shorter than the clock can tell from none. Where a rate feeds back into its
        # own quantity, none so short that the slopes of the stages are taken over less than
        # a substep may be; see ``least_substep``.
        smallest = max(1.0e-12 * max(abs(now), abs(t_new), 1.0e-300), REAL * route.least())
        stride = self.stride if self.stride is not None else dt
        # The error of one step is held to a share of the accuracy: the errors of the steps add up.
        held = self.SHARE * self.accuracy
        # The stages are solved more closely than the error they are held to, and the more so
        # the smaller that is: what Newton leaves in them adds up over the steps too.
        close = max(10.0 * 2.220446049250313e-16 / held, min(self.CLOSE, math.sqrt(held)))
        failures = taken = stalls = 0
        # Whether what is left of the way is shorter than a step by stages may be: substeps
        # take that, and it says nothing against the stages.
        self.brief = False
        # Whether a rate feeds back into its own quantity; see ``Stages.attempt``.
        fed = route.least() > 0.0
        if route.reads_last():
            # A component reads the values of the last accepted step. Where its equations
            # change with the place of that step, they take the step for a substep: a rate
            # that lags a step behind is right only as the substeps get shorter. It is
            # looked at where the run starts and wherever no step by stages led to.
            if self.lagged is None or stages.arrived != now:
                start = route.mark()
                self.lagged = route.lagged(now, self.sizes(route.unknowns()))
                route.back(start)
            if self.lagged:
                self.why = "the equations of a component change with the step before"
                self.brief = True
                return now
        while now < t_new:
            left = t_new - now
            if left < smallest:
                self.brief = True
                break
            if taken >= self.MOST or (stalls > self.STALLS and 4 * stalls > taken):
                # A model that cannot be followed, as one whose rate goes to and fro at every
                # step: substeps take the rest, and say where they get no further either.
                break
            if self.lid is not None and self.lid[1] > 0:
                # Newton could not solve a step of this size a few steps ago.
                stride = min(stride, self.REACH * self.lid[0])
            # The rest of the way in one step, or in two equal ones, rather than a sliver at the end.
            whole = stride >= left * (1.0 - 1.0e-9)
            size = left if whole else (0.5 * left if stride > 0.5 * left else stride)
            if size < smallest or failures > self.FAILURES:
                break
            start = route.mark()
            self.judged_against = self.sizes(route.unknowns())
            anew = stages.mass is None
            found = stages.attempt(route, now, size, self.judged_against, held, close, self.CLOSE, fed)
            if found is None:
                route.back(start)
                if anew and not stages.fresh:
                    # No matrices could be made here, or the model could not be evaluated: a
                    # shorter step is tried a few times.
                    failures += 1
                    stride = 0.25 * size
                elif stages.fresh:
                    # Newton fails with matrices made here: the step is too long for it. How
                    # fast it closes in goes with the square of the step where the rates bend.
                    opening = stages.opening
                    shorter = 0.25 if opening is None or not opening > 0.0 else math.sqrt(0.1 / opening)
                    stride = size * min(max(shorter, 0.1), 0.5)
                    stalls += 1
                    # A step of this size stays out of reach for some steps, and for twice as
                    # many where it was tried again as soon as it could be and failed again.
                    again = self.lid is not None and self.lid[1] <= 0 and size >= self.REACH * self.lid[0]
                    wait = min(2 * self.lid[2], self.LONGEST) if again else self.PATIENCE
                    self.lid = [size, wait, wait]
                else:
                    stages.mass = None
                continue
            unknowns, stored, error, iterations, rate, slopes, quantities = found
            safety = 0.9 * (2 * ITERATIONS + 1) / (2 * ITERATIONS + iterations)
            factor = error ** -0.25 if error > 0.0 else math.inf
            if self.before is not None and error > 0.0:
                # A step that follows a far better one is not trusted to keep its error.
                factor *= min(1.0, size / self.before[1] * (self.before[0] / error) ** 0.25)
            end = t_new if whole else now + size
            if not error <= 1.0 or not route.arrive(start, unknowns, stored, end, slopes, quantities):
                route.back(start)
                failures += error <= 1.0
                stride = size * (max(0.2, safety * factor) if error > 1.0 else 0.5)
                continue
            stages.accepted(route, end)
            if iterations > 2 and rate is not None and rate > 1.0e-3:
                # Newton needed long with these matrices: the next step makes its own.
                stages.mass = None
            self.before = (max(error, 1.0e-10), size)
            self.peaks = np.maximum(self.peaks, np.abs(route.unknowns()))
            self.taken[0] += 1
            taken += 1
            if self.lid is not None:
                self.lid[1] -= 1
                if self.lid[1] < -1:
                    # Larger steps were solved since: the size is forgotten.
                    self.lid = None
            now, failures = end, 0
            factor = min(10.0, max(0.2, safety * factor))
            # A step cut short by where it has to end says nothing against the last size.
            grown = size if factor < 1.2 and stages.mass is not None else size * factor
            stride = max(grown, stride) if whole else grown
        if now < t_new and not self.brief:
            # Where the steps got no further, the next ones begin as a run does.
            self.stride = self.lid = None
        else:
            self.stride = stride
        return now

    def _substeps(self, route, now, t_new, dt, rtol):
        """``advance`` with every step worked out with backward Euler substeps whose answers are combined."""
        begun = self.state()
        allowed = self.accuracy
        # Two rows are the least to compare, and the second halves the step.
        least = route.least()
        smallest = max(1.0e-6 * max(abs(dt), 1.0e-300), 2.0 * least)
        reach = self.reach if self.reach is not None else dt
        short = 0           # steps in a row from this point that are shorter than a substep may be
        unsolved = 0        # steps in a row from this point in which a substep did not converge
        tried = []          # (accuracy reached, step, rows) of the attempts from this point that gave rows to compare
        large = None        # the smallest step from this point that could not be solved, when no larger one had been
        forced = 0          # rows the next attempt may use beyond what its accuracy asks for
        stuck = False       # one backward Euler step of the whole way was tried from here and failed
        firm = None         # the largest step from this point whose first row was solved
        dead = {}           # steps from this point in which a substep did not converge, and the row
        while now < t_new:
            most = max(self.rows(allowed), forced)
            left = t_new - now
            if left < 2.0 * least:
                # Too short to be cut in two: the rest of the way is one step, and the run says so.
                if not route.single(t_new, left):
                    self.set_state(begun)
                    return False
                self.misses += 1
                if self.missed is None:
                    self.missed = now
                self.coarsest = math.inf
                self.peaks = np.maximum(self.peaks, np.abs(route.unknowns()))
                now = t_new
                break
            # The rest of the way in one step, or in two equal ones, rather than a sliver at the end.
            whole = reach >= left * (1.0 - 1.0e-9)
            size = left if whole else (0.5 * left if reach > 0.5 * left else reach)
            if size in dead:
                # Tried from this point already; how closely the rows must agree changes nothing in it.
                (outcome, used), error, best = dead[size], math.inf, None
            else:
                outcome, error, used, best = self.attempt(route, now, size, t_new if whole else now + size,
                                                          allowed, most, forced)
                if outcome in (UNSOLVED, SHORT):
                    dead[size] = outcome, used
            if outcome in (ACCEPTED, REJECTED) and large is not None and size < large:
                # A smaller step from the same point could be solved: that one was too large, and
                # is not tried again at once.
                self.barrier = [large, self.PATIENCE]
                large = None
            if outcome == ACCEPTED:
                now = t_new if whole else now + size
                self.taken[1] += 1
                if self.tight > self.LOOSE * allowed:
                    # The substeps were solved no closer than this: their combined answer
                    # cannot be trusted to the accuracy. The run says so when it ends.
                    self.loose += 1
                    self.loosest = self.tight if self.loosest is None else max(self.loosest, self.tight)
                if used < most:
                    # Fewer rows were enough: the step was smaller than this accuracy needs.
                    grown = 4.0 * size
                else:
                    grown = size * min(4.0, max(0.5, 0.9 * max(error, 1.0e-12) ** (-1.0 / most)))
                # A step cut short by where it has to end says nothing against the last size.
                reach = max(grown, reach) if whole else grown
                if self.barrier is not None:
                    # A step that could not be solved a moment ago is not tried again at once.
                    reach = min(reach, 0.5 * self.barrier[0])
                    self.barrier[1] -= 1
                    if not self.barrier[1]:
                        self.barrier = None
                if allowed > self.accuracy:
                    self.coarsest = max(self.coarsest or 0.0, allowed)
                # Past a stretch that could not be followed closely, the accuracy asked for is tried again.
                allowed = self.accuracy
                short, tried, large, forced, stuck, firm, dead = 0, [], None, 0, False, None, {}
                unsolved = 0
                continue
            if outcome == REJECTED or used:
                firm = size if firm is None else max(firm, size)
            if outcome in (UNSOLVED, SHORT):
                stuck = stuck or (whole and used == 0)
                if outcome == SHORT and (tried or used):
                    # A step from this point was taken, this one or a larger one, and a
                    # shorter one has substeps that are shorter still: nothing closer can be.
                    short = self.TRIES
                else:
                    # A substep that does not converge says nothing of shorter ones: they are
                    # tried before the stretch is followed less closely.
                    short += outcome == SHORT
                    unsolved += outcome == UNSOLVED
                    reach = 0.25 * size
                    large = size
            else:
                short = unsolved = 0
                reach = size * max(0.1, 0.9 * error ** (-1.0 / used))
                tried.append((allowed * best[0], size, best[1]))
            if reach < smallest or short >= self.TRIES or unsolved >= self.DEPTH:
                # No step small enough can be solved here, as where a switch starts a change too
                # fast to follow. The run says so when it ends.
                if allowed == self.accuracy:
                    self.misses += 1
                    if self.missed is None:
                        self.missed = now
                short = unsolved = 0
                if allowed < self.COARSEST:
                    # This stretch is followed ten times less closely.
                    allowed = min(float(f"{10.0 * allowed:.12g}"), self.COARSEST)
                    within = [item for item in tried if item[0] <= allowed]
                    if within:
                        # The largest step tried from here that came this close is taken again.
                        _, reach, forced = max(within, key=lambda item: item[1])
                    else:
                        reach, forced = left, 0
                    continue
                # At the coarsest it is one backward Euler step: of the whole way, or where that
                # one failed, of the largest step from here that was solved.
                step = firm if stuck else left
                if step is None or not route.single(t_new if step == left else now + step, step):
                    self.set_state(begun)
                    return False
                self.coarsest = math.inf
                self.taken[1] += 1
                self.peaks = np.maximum(self.peaks, np.abs(route.unknowns()))
                now = t_new if step == left else now + step
                reach = dt if step == left else step
                allowed = self.accuracy
                short, tried, large, forced, stuck, firm, dead = 0, [], None, 0, False, None, {}
                unsolved = 0
        self.reach = reach
        return True


class AccurateSteps:
    """The route of ``Control`` through the general solver, for a network or a step that is solved in Python.

    Its ``run_once`` is to a step of a chosen accuracy what
    ``TransientStepSolve.run_once`` is to one backward Euler step.
    """

    def __init__(self, solver, switches, accuracy):
        self.solver = solver
        self.switches = switches
        self.control = Control(accuracy)
        self.held = []          # Sequences whose commands are held through a step for this run
        self.settings = None    # the settings of the step under way
        self.state_settings = None
        self.last = None        # diagnostics of the last substep
        self.rate_nodes = []    # (derivative, shape of its quantity) of the rates a step by stages gives the model
        self.keeps = None       # whether a component keeps plain numbers from call to call, where no code says
        self.general = False    # whether the general solver takes a substep that Newton cannot solve
        self.far = False        # whether the last substep started far from what it had stored
        self.starts = {}        # the same for the first substep from each point of the step under way
        self.judged = slice(0, 0)
        self._rates = None      # the stored rates at the accepted point the step under way left
        self._report = None     # what the run had to say at that point

    # ---- The run -------------------------------------------------------------------------
    def begin(self):
        """Hold the command of each Sequence that acts on accepted values through a whole step.

        Such a Sequence is a controller that acts once for each step. Here it acts
        once for each time results are kept at, however many substeps lie between,
        and it gives its first command now.
        """
        for sequence in self.solver.network.sequence_components():
            if getattr(sequence, "_function_sequence", False) and sequence._has_primary_sequence \
                    and not (sequence._event_enabled or sequence._continuous_feedback
                             or sequence._sample_enabled or sequence._step_held) \
                    and any(type(item) is State for item in sequence._input_list):
                sequence._step_held = True
                self.held.append(sequence)
        for sequence in self.held:
            sequence.target.value = float(sequence._sequenced_value())
            sequence.target.store_previous()

    def hold(self):
        """Compiled steps of the same run give the Sequences back as they found them."""
        for sequence in self.held:
            sequence._step_held = True

    def end(self):
        """The network gets its Sequences back as they are: only the run held their commands."""
        for sequence in self.held:
            sequence._step_held = False
        self.held = []

    # ---- What a step may change beyond the network's States --------------------------------
    def _context(self):
        from fullflow.Solvers import rates

        context = rates.context_for(self.solver.network)
        return context if context is not None and context.nodes else None

    def _keep_rates(self):
        context = self._context()
        if context is None:
            return None
        return dict(context.history), dict(context.known), context.h, context.trial, dict(context.hold)

    def _put_rates(self, kept):
        context = self._context()
        if context is not None and kept is not None:
            context.history, context.known, context.h, context.trial, context.hold = (
                dict(kept[0]), dict(kept[1]), kept[2], kept[3], dict(kept[4]))

    def restore_rates(self):
        """Stored rates as at the accepted point; a checkpoint of the network does not hold them.

        A trial step that is put back also leaves the run nothing to say.
        """
        self._put_rates(self._rates)
        if self._report is not None:
            self.control.set_report(self._report)

    # What the step solver holds about the accepted steps behind a point: where the next
    # step is predicted to end, and what the last ones taught it about the equations.
    _LEARNED = (
        "_previous_step_x", "_accepted_step_x", "_accepted_step_time", "_accepted_step_dt",
        "_accepted_step_ids", "_accepted_step_version", "_accepted_residual_count", "_older_step",
        "_accepted_control_values", "_accepted_equation_scales", "_one_sided_recovery_steps",
        "_newton_jacobian", "_newton_jacobian_scale", "_newton_jacobian_method", "_newton_cache_id",
        "_newton_control_values", "_scipy_refinement", "_jacobian_structure",
        "_jacobian_structure_version", "_engine_colored", "_control_source_key", "_control_sources",
    )

    def _checkpoint(self):
        from fullflow.Solvers.linearization.checkpoints import OperatingCheckpoint

        step = self.solver.step_solver
        return (OperatingCheckpoint(self.solver.network, self.solver._cache(), capture_signature=False),
                self._keep_rates(), {name: getattr(step, name) for name in self._LEARNED})

    def _restore(self, kept):
        """The network, the stored rates and the step solver as they were at ``kept``.

        A step that is tried again from the same point then starts as the first try
        did: a hard step may only be solved from where the last steps point to.
        """
        step = self.solver.step_solver
        kept[0].restore()
        step.discard_trial()
        for name, value in kept[2].items():
            setattr(step, name, value)
        self.solver._cache().clear_sequence_command_pending()
        self._put_rates(kept[1])

    # ---- The route -----------------------------------------------------------------------------
    @staticmethod
    def smooth():
        return None

    def mark(self):
        """The point an attempt starts from, and the matrix Newton has for it."""
        step = self.solver.step_solver
        model = step._engine_jacobian
        return (self._checkpoint(), None if model is None else model.copy(),
                getattr(step, "_engine_scale_step", None))

    def again(self, start):
        """Another row from the point of ``start``, with the matrix the last row left."""
        self._restore(start[0])

    def back(self, start):
        self._restore(start[0])
        self._matrix(start)

    def _matrix(self, start):
        """Newton's matrix as it was at ``start``, as the compiled buffers keep it for an attempt."""
        step = self.solver.step_solver
        step._engine_jacobian = None if start[1] is None else start[1].copy()
        step._engine_scale_step = start[2]

    def unknowns(self):
        return self.solver._cache().iteration_value_array().copy()

    # What ``stages.Stages`` asks of a route, on the network.
    def by_stages(self):
        """Why the steps of this network are not taken by stages, or None where they can be."""
        from .stages import LARGEST

        cache = self.solver._cache()
        count = cache.iteration_count
        if self.solver.step_solver._reads_step_size(cache):
            return "a component reads the step size"
        made = cache.__dict__.get("_compiled_transient")
        if made is not None and made[1] is not None:
            if remembers(made[1]):
                return REMEMBERS
        else:
            # No code says what the components keep: they are evaluated once, a little later.
            if self.keeps is None:
                self.keeps = self._keeps()
            if self.keeps:
                return REMEMBERS
        context = self._context()
        self.rate_nodes = []
        if context is not None:
            for node in context.nodes:
                chain = context._chain(node)
                if chain is None:
                    continue
                if chain[1] != 1:
                    return "the rate of a rate is read"
                try:
                    self.rate_nodes.append((node, np.shape(_current(node.source))))
                except Exception:
                    return "a quantity whose rate is read has no value"
        size = sum(int(np.prod(shape)) if shape else 1 for _, shape in self.rate_nodes)
        if not count or count + size > LARGEST:
            return f"it has more than {LARGEST} unknowns" if count else "it has no unknown"
        if any(cache._is_sensor_anchor_owner(component) for component in cache.component_list):
            return "a Sensor holds a value to its data"
        return None

    def _keeps(self):
        """Whether a component of the model holds a plain number that it works out from what that number was.

        Each such number is moved, and the model evaluated a little later: a number that is
        only given anew comes out the same.
        """
        cache = self.solver._cache()
        step = self.solver.step_solver

        def held():
            return [(component, name, value) for component in cache.component_list
                    if not type(component).__module__.startswith("fullflow.")
                    for name, value in vars(component).items()
                    if type(value) in (float, int, bool) and name != "_transient_dt"]

        def later():
            step._stage_code = None
            at = float(self.solver.network.time.value) + 1.0e-3 * (step.nominal_dt or 1.0)
            step.rates_at(cache.iteration_value_array().copy(), at, self.state_settings)
            return {(id(component), name): value for component, name, value in held()}

        before, mark = held(), self._checkpoint()
        if not before:
            return False
        try:
            first = later()
            # The numbers that the evaluation gave anew.
            given = [(component, name, value) for component, name, value in before
                     if first.get((id(component), name)) != value]
            if len(first) != len(before):
                return True
            if not given:
                return False
            self._restore(mark)
            for component, name, value in given:
                setattr(component, name, (not value) if type(value) is bool else value + 1)
            second = later()
            return any(second.get((id(component), name)) != first[(id(component), name)]
                       for component, name, _ in given)
        finally:
            self._restore(mark)

    def rated(self):
        return sum(int(np.prod(shape)) if shape else 1 for _, shape in self.rate_nodes)

    def reads_last(self):
        step = self.solver.step_solver
        return step._reads_last(self.solver._cache())

    def lagged(self, now, against):
        """Whether the rows change when the point they are taken at is made the last accepted step."""
        cache = self.solver._cache()
        x = cache.iteration_value_array().copy()
        lower, upper = self.bounds()
        rates = self.rates() if self.rate_nodes else None
        self.ready(rates is not None)
        mark = self._checkpoint()
        for moved in _MOVED:
            point = np.clip(x + moved * against, lower, upper)
            first = self.evaluate(point, now, rates)
            if first is not None:
                cache.store_previous_values()
                second = self.evaluate(point, now, rates)
                if second is not None:
                    return _differ(first[0], second[0])
            self._restore(mark)
        # The model cannot be evaluated beside the point: nothing says that it does not lag.
        return True

    def ready(self, given):
        """A step by stages begins: compiled code evaluates its rows where there is some, as for a substep."""
        step = self.solver.step_solver
        step.stage_code(step.nominal_dt or 1.0, self.state_settings)

    def sources(self):
        return np.concatenate([np.ravel(np.asarray(_current(node.source), dtype=float))
                               for node, _ in self.rate_nodes])

    def rates(self):
        known = self._context().known
        return np.concatenate([
            np.ravel(np.asarray(known[id(node)], dtype=float)) if id(node) in known
            else np.zeros(int(np.prod(shape)) if shape else 1) for node, shape in self.rate_nodes])

    def _give(self, rates):
        """Each rate that the model reads, from the numbers a step by stages has for them."""
        given, position = {}, 0
        for node, shape in self.rate_nodes:
            size = int(np.prod(shape)) if shape else 1
            part = rates[position:position + size]
            given[id(node)] = float(part[0]) if not shape else np.array(part, dtype=float).reshape(shape)
            position += size
        return given

    def integrated(self):
        cache = self.solver._cache()
        found = np.zeros(cache.iteration_count, dtype=bool)
        found[[row for row, item in enumerate(cache.transient_items) if not item.force_steady]] = True
        return found

    def amounts(self):
        return np.array([float(item.state.value) for item in self.solver._cache().transient_items
                         if not item.force_steady], dtype=float)

    def bounds(self):
        cache = self.solver._cache()
        return cache.lower_bound_array(), cache.upper_bound_array()

    def evaluate(self, x, time, rates=None):
        """The rates of the integrated States and the other rows at ``x`` and ``time``, and the stored values there.

        With ``rates``, the model reads them as the rates of its quantities, and those quantities come third.
        """
        if rates is not None:
            self._context().known.update(self._give(rates))
        rows = self.solver.step_solver.rates_at(x, time, self.state_settings)
        if rows is None or len(rows) != len(x):
            return None
        try:
            return rows, self.amounts(), self.sources() if rates is not None else None
        except SensorDataStop:
            raise
        except Exception:
            return None

    def worked(self, evaluations, matrices, iterations):
        work = self.solver.step_solver.work_statistics
        work["implicit_step_calls"] += 1
        work["newton_jacobian_builds"] += matrices

    def arrive(self, start, unknowns, stored, end, rates=None, sources=None):
        # The network holds the last evaluation of a stage: the accepted point first, then the end.
        self._restore(start[0])
        parts = [unknowns, stored]
        context = self._context()
        if context is not None:
            # ``place`` takes the rate of every derivative: those of the step, and the others as they are.
            given = self._give(rates) if rates is not None else {}
            for node in context.nodes:
                rate = given.get(id(node), context.known.get(id(node)))
                if rate is None:
                    rate = _zero_like(_current(node.source))
                parts.append(np.ravel(np.asarray(rate, dtype=float)))
        placed = self.place(np.concatenate(parts), end)
        if placed:
            # What the step solver remembers of its last steps is of another point.
            self.solver.step_solver.discard_trial()
            self.last = self._arrived(end, len(unknowns))
        return placed

    def _arrived(self, end, count):
        """Diagnostics of a step by stages, in place of those of its last substep."""
        from .operations import StepDiagnostics

        cache = self.solver._cache()
        return StepDiagnostics(time=float(end), dt=0.0, x0=cache.iteration_value_array().copy(), sol=None,
                               residual=np.zeros(count), elapsed_time=0.0)

    def numbers(self):
        """(unknowns, integrated States, stored rates) at the network's point, as one array."""
        from fullflow.Solvers.rates import _current, _zero_like

        cache = self.solver._cache()
        parts = [cache.iteration_value_array()]
        parts.append(np.array([float(item.state.value) for item in cache.transient_items
                               if not item.force_steady], dtype=float))
        context = self._context()
        if context is not None:
            for node in context.nodes:
                rate = context.known.get(id(node))
                if rate is None:
                    rate = _zero_like(_current(node.source))
                parts.append(np.ravel(np.asarray(rate, dtype=float)))
        return np.concatenate(parts)

    def substeps(self, start, now, h, end, count):
        control, settings = self.control, self.settings
        step = self.solver.step_solver
        for index in range(count):
            t_sub = end if index == count - 1 else now + (index + 1) * h
            if not index:
                # Every row begins at the same point: as the first substep from it was found to start.
                self.far = self.starts.get(now, False)
            closely = control.tight
            while True:
                tight = settings if control.tight >= settings.rtol else dataclasses.replace(
                    settings, rtol=control.tight)
                try:
                    self.last = self._substep(t_sub, h, tight, fine=control.fine())
                    if not index:
                        self.starts[now] = self.far
                    break
                except SensorDataStop:
                    raise
                except Exception:
                    # A step that fails leaves the network where it started.
                    if control.tight >= settings.rtol or (not self.general and step.stalled is False):
                        # No tolerance solves it, or Newton did not get as far as rounding: the
                        # substep is too long, and the ones after it are held as closely as before.
                        control.tight = closely
                        return False
                    # Newton stops where rounding stops it. Where a looser tolerance solves the
                    # substep, substeps are solved that closely for the rest of the run.
                    control.tight = min(settings.rtol, 10.0 * control.tight)
                    self._matrix(start)
        return True

    def least(self):
        """The shortest substep backward differences can take here; see ``least_substep``."""
        from fullflow.Solvers.rates import context_for

        return least_substep(context_for(self.solver.network))

    def _substep(self, t_sub, h, settings, long_rates=False, fine=None):
        """One backward Euler substep, accepted: histories and rates move on, commands do not."""
        step = self.solver.step_solver
        step.started_far = False
        try:
            diagnostics = step.run_once(t_new=t_sub, dt=h, least_squares_settings=settings,
                                        state_settings=self.state_settings, commit=False, long_rates=long_rates,
                                        fine=fine, far=True, general=self.general, single=True, expected=self.far)
        finally:
            # The compiled code hands a step with such a substep to Python, so what follows it
            # in the step is Python's on either route.
            self.far = step.started_far
        step.accept_trial(commands=False)
        return diagnostics

    def place(self, numbers, end):
        """Put the combined answer in the network and make it consistent."""
        from fullflow.Solvers.rates import _current

        cache = self.solver._cache()
        n = cache.iteration_count
        references = []
        position = n
        for item in cache.transient_items:
            if item.force_steady:
                references.append(None)
            else:
                references.append(float(numbers[position]))
                position += 1
        context = self._context()
        rates = {}
        if context is not None:
            for node in context.nodes:
                shape = np.shape(_current(node.source))
                size = int(np.prod(shape)) if shape else 1
                part = numbers[position:position + size]
                rates[id(node)] = float(part[0]) if not shape else part.reshape(shape).copy()
                position += size
        try:
            cache.assign_iteration_values(numbers[:n])
            if context is not None:
                context.known.update(rates)
                context.trial = False
            self.solver.network.time.value = end
            # The combined answer meets the algebraic equations only to its own accuracy.
            self.switches.consistency.solve(cache, end, self.settings, self.state_settings, tuple(references))
        except SensorDataStop:
            raise
        except Exception:
            return False
        if context is not None:
            # The consistency solve restarted the histories; the rates of this point stay.
            context.known.update(rates)
        # The point before this one is a substep away, not a step: nothing may take it for the last step.
        for state in cache._history_state_refs:
            state._second_previous = None
        return True

    def single(self, t_new, left):
        try:
            # The one step left to take where nothing closer can be: with its rates over a
            # probe step where it is too short for backward differences.
            self.last = self._substep(t_new, left, self.settings, long_rates=True)
        except SensorDataStop:
            raise
        except Exception:
            return False
        return True

    # ---- One step ---------------------------------------------------------------------------
    def run_once(self, *, t_new, dt, least_squares_settings, state_settings, commit=True,
                 trial_guess=None, event_jacobian_seed=None):
        """``TransientStepSolve.run_once`` with the error of the step held below the accuracy.

        The way from the accepted point to ``t_new`` is taken in as many steps as
        the accuracy needs. The network is left at ``t_new``, consistent, as a
        solved trial that ``accept`` commits.
        """
        solver = self.solver
        step = solver.step_solver
        self.settings, self.state_settings = least_squares_settings, state_settings
        self.hold()
        cache = solver._cache()
        self.judged = slice(0, cache.iteration_count)
        self._rates = self._keep_rates()
        self._report = self.control.report()
        begun = self._checkpoint()
        start_x = cache.iteration_value_array().copy()
        self.last = None
        try:
            # With Newton alone first, as the compiled steps are taken: a substep it cannot
            # solve is one to make shorter. The general solver takes what Newton cannot only
            # where no step from here is one that Newton solves.
            for self.general in (False, True):
                self.far, self.starts = False, {}
                solved = self.control.advance(self, t_new - dt, t_new, dt, least_squares_settings.rtol)
                if solved:
                    break
                self._restore(begun)
        except BaseException:
            self._restore(begun)
            self.control.set_report(self._report)
            raise
        if not solved:
            raise TransientStepError(
                f"A step of accuracy {self.control.accuracy:g} to t = {t_new:.9g} could not be solved.")
        cache = solver._cache()
        diagnostics = dataclasses.replace(self.last, time=float(t_new), dt=float(dt), x0=start_x)
        step._pending_trial = (cache, start_x, float(t_new), float(dt), len(diagnostics.residual), {}, None)
        if commit:
            self.accept()
        return diagnostics

    def accept(self):
        """Commit the solved step. Its substeps moved the histories on; the commands act now."""
        self.solver.step_solver.accept_trial(histories=False)

    # ---- The trial step that showed a switch -----------------------------------------------
    # A step of a chosen accuracy is not taken the same way twice, so the point that showed a
    # switch is kept: solving to it again may stop just short of it.
    def keep_trial(self, diagnostics):
        return self._checkpoint(), self.solver.step_solver._pending_trial, diagnostics, self.control.report()

    def use_trial(self, kept):
        self._restore(kept[0])
        self.solver.step_solver._pending_trial = kept[1]
        self.control.set_report(kept[3])
        return kept[2]
