"""Steps of a chosen accuracy.

``Transient.solve(accuracy=...)`` works a step out with 1, 2, 3 and more backward
Euler substeps and combines the answers so that their errors cancel. ``Control``
chooses the steps and judges them. The substeps themselves are taken on the
compiled buffers where the network allows it (``switching.Switching``) and by
the general solver where it does not (``AccurateSteps``). Both are a route that
``Control`` drives in the same way, so a run goes from one to the other between
steps and keeps what it has learned.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from fullflow.Exceptions import SensorDataStop, TransientStepError
from fullflow.System.State import State

# The substeps of each row. The error of a row falls in whole powers of the substep, so
# combining the rows cancels one power after another.
SUBSTEPS = (1, 2, 3, 4, 5, 6, 7, 8)

# How an attempt ended. SHORT: its rows stopped where their substeps would be shorter than
# rates that feed back allow, before two of them were there to compare.
ACCEPTED, REJECTED, UNSOLVED, SHORT = 1, 2, 3, 4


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

    def __init__(self, accuracy):
        self.accuracy = float(accuracy)
        self.reach = None       # the step the last stretch showed can be taken
        self.peaks = None       # the largest size each unknown has had
        self.tight = None       # how closely substeps are solved
        self.barrier = None     # [a step too large to solve, accepted steps it still holds for]
        self.judged_against = None      # what each unknown is judged against in the attempt at hand
        # What the run says when it ends: how many stretches could not be followed as closely as
        # asked, the first time that happened, and the least closely one of them was followed
        # (inf for one backward Euler step).
        self.misses = 0
        self.missed = None
        self.coarsest = None

    def report(self):
        return self.misses, self.missed, self.coarsest

    def set_report(self, kept):
        """What the run has to say as it was at ``kept``: a step that is not taken leaves nothing to say."""
        self.misses, self.missed, self.coarsest = kept

    def state(self):
        """What the run has learned and has to say, to put back where a step is given to another route.

        The other route then takes the step as it would have from the start, whatever
        the tries before it found out.
        """
        return (self.reach, self.peaks, self.tight, None if self.barrier is None else list(self.barrier),
                self.report())

    def set_state(self, kept):
        self.reach, self.peaks, self.tight, barrier, report = kept
        self.barrier = None if barrier is None else list(barrier)
        self.set_report(report)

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
        allowed = self.accuracy
        # Substeps are solved more closely than the error they are combined to reach.
        if self.tight is None:
            self.tight = max(min(rtol, 1.0e-3 * allowed), 1.0e-13)
        # Where no step can be solved, the run has learned nothing: the route that takes the
        # step next takes it as this one found it.
        begun = self.state()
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
