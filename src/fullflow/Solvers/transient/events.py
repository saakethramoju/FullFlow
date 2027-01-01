"""Discrete command boundaries and zero-duration consistency solves."""

from __future__ import annotations

import copy
import math

import numpy as np

from fullflow.Engine.commands import each_number, owners, recorded
from fullflow.Exceptions import DerivativeError, SensorDataStop, SolverSetupError, TransientStepError
from fullflow.Solvers.linearization.checkpoints import OperatingCheckpoint
from fullflow.Solvers.state_copy import copy_state_value as cache_copy, field_names
from . import onward
from .consistency import ConsistencySolver


# Times closer than this many times their size are one time.
_RESOLUTION = 64.0 * float(np.finfo(float).eps)
# A run takes no step of its own choosing shorter than this part of its step, the precision a
# switch is located with, nor shorter than rounding lets an integrated State meet the tolerance over.
_SHORTEST = 1.0e-6
_ROUNDING = 4.0 * float(np.finfo(float).eps)


# How often a point is made consistent with the rates that were worked out for it after a sample.
_AGAIN = 4


def shortest_step(nominal, rtol):
    """The shortest step a run of step ``nominal`` and tolerance ``rtol`` chooses to take."""
    return max(_SHORTEST * nominal, _ROUNDING / rtol)


def _from_a_rate(state, seen=None):
    """Whether ``state`` is a rate of change, or a formula of one."""
    from fullflow.Engine.expressions import BinaryExpression, ValueReference
    from fullflow.Solvers.rates import DerivativeNode

    seen = set() if seen is None else seen
    if id(state) in seen:
        return False
    seen.add(id(state))
    if getattr(state, "_fullflow_state_array", False):
        return any(_from_a_rate(member, seen) for member in state._flat_members)
    expression = getattr(state, "_expr", None)
    if type(expression) is DerivativeNode:
        return True
    if isinstance(expression, ValueReference):
        return _from_a_rate(expression.source, seen)
    if isinstance(expression, BinaryExpression):
        return _from_a_rate(expression.left, seen) or _from_a_rate(expression.right, seen)
    return False


def rate_readers(network):
    """(Sequence, the target it was given) for each Sequence whose function acts on a rate of change.

    Asked before anything is evaluated: a Sequence gives its first command at the first
    evaluation, when no rate is known yet, and takes it again once one is.
    """
    return tuple(
        (component, component.target.value) for component in network.component_list
        if getattr(component, "_function_sequence", False) and component._has_primary_sequence
        and not component._sample_enabled and not component._continuous_feedback
        and any(_from_a_rate(item) for item in component._input_list))



# A reading that the rates of the model move by less than this share of its size is as the step left it.
_MOVED = 1.0e-6


def readings_moved(pairs):
    """Whether one of the readings, each as a step left it and with the rates of the model, is another number."""
    for one, other in pairs:
        try:
            one, other = float(one), float(other)
        except (TypeError, ValueError):
            return True
        if one != other and not abs(one - other) <= _MOVED * max(abs(one), abs(other)):
            return True
    return False


def _switching_for_ever(switched):
    """The message where commands still change after 32 rounds at one instant, with the Sequences that did."""
    names = list(dict.fromkeys(getattr(sequence, "name", str(sequence)) for sequence in switched[-32:]))
    if not names:
        return "More than 32 command changes at one timestep boundary."
    return ("More than 32 command changes at one timestep boundary: "
            + ", ".join(repr(name) for name in names)
            + (" switch each other" if len(names) > 1 else " switches") + " again and again at this instant. "
            "A switch that its own change sets back, as two relays on one pressure, never settles: "
            "give it a band that the change does not cross, or a delay.")

class SwitchSearch:
    """Where between ``start`` and ``end`` a switch comes that the guards at ``end`` ask for.

    ``next`` gives the time of the next trial step, None once the instant is found, and ``found``
    takes the guards there and whether they ask for the switch. The switch is then taken at
    ``high``, the earliest time that was seen to ask for it.

    ``close`` is for steps of a chosen accuracy, each of which takes many evaluations. The guards
    are followed on the parabola through three points in place of a line through two, and trials
    aim just after the instant. Once a trial there asks for the switch, and the parabola through it
    still puts the instant where it was before the trial, one more trial just before it has to ask for
    nothing: a guard that stops at its limit tells nothing of when it got there. Where that one asks
    too, the instant is halved in on.
    """

    # In tolerances: how far past the instant that was put a trial aims, and how near it has to come.
    PAST = 0.02
    NEAR = 0.1

    def __init__(self, switches, start, end, start_guards, end_guards, tolerance, least, first, close):
        self.switches, self.start, self.end = switches, start, end
        self.low, self.high = start, end
        self.low_guards, self.high_guards = start_guards, end_guards
        self.tolerance, self.least, self.first, self.close = tolerance, least, first, close
        self.trials = 0
        # The point that a trial last took the place of, and where the instant was last put.
        self.third = self.put = None
        self.checked = False        # whether the trial just before the instant was made

    def _bend(self):
        """How far each guard input lies from its line at the third point, over ``f * (1 - f)`` there."""
        if self.third is None:
            return {}
        time, guards = self.third
        f = (time - self.low) / (self.high - self.low)
        bend = {}
        for sequence, a in self.low_guards.items():
            b, c = self.high_guards.get(sequence), guards.get(sequence)
            try:
                found = tuple((float(z) - (float(x) + f * (float(y) - float(x)))) / (f * (1.0 - f))
                              for x, y, z in zip(a, b, c))
            except (TypeError, ValueError, OverflowError):
                continue
            if all(math.isfinite(value) for value in found):
                bend[sequence] = found
        return bend

    def next(self):
        low, high = self.low, self.high
        if (self.trials >= 40 or high - low <= self.tolerance or self.end - low <= self.least
                or high - self.start <= self.first or self.end - self.start < 2.0 * self.least):
            return None
        if self.trials >= 8 or self.checked:
            candidate = 0.5 * (low + high)
        elif not self.close:
            candidate = self.switches._predict_time(self.low_guards, self.high_guards, low, high)
        else:
            put = self.switches._predict_time(self.low_guards, self.high_guards, low, high, self._bend())
            if (self.put is not None and high - put <= self.NEAR * self.tolerance
                    and abs(put - self.put) <= self.tolerance):
                candidate, self.checked = high - 0.5 * self.tolerance, True
            else:
                candidate = put + self.PAST * self.tolerance
                if candidate >= high:
                    candidate = put - self.PAST * self.tolerance
                if not low < candidate < high:
                    candidate = 0.5 * (low + high)
            self.put = put
        candidate = min(max(candidate, self.start + self.first), self.end - self.least)
        if not low < candidate < high:
            return None
        self.trials += 1
        return candidate

    def found(self, time, guards, asks):
        if asks:
            self.third = self.high, self.high_guards
            self.high, self.high_guards = time, guards
        else:
            self.third = self.low, self.low_guards
            self.low, self.low_guards = time, guards


class SequenceSwitches:
    """Probe discontinuous controllers outside the implicit residual evaluation."""

    def __init__(self, solver):
        self.solver = solver
        # One that sets a StateArray switches as a Sequence for each number would.
        self.sequences = each_number(
            component for component in solver.network.component_list
            if getattr(component, '_event_enabled', False)
        )
        self._command_version = None
        self._commands = ()
        self._starts = ()
        self._pending_sensor_commands = False
        self.records = []
        self._right_limits = {}
        self.probes = 0
        self._guard_history = None
        self._readers = ()
        # The commands of the readers that the start was made with, where they are no longer
        # what their targets hold.
        self.made_with = None
        # The shortest step the run chooses to take; see ``shortest_step``.
        self.shortest = 0.0
        # The time the run ends at.
        self.t_final = math.inf
        # The end of the step that the run planned from where it is, before a switch that is
        # foreseen cut it short: nothing that is known changes the model before it.
        self.holds = None
        self.consistency = ConsistencySolver(solver)
        # Takes steps of a chosen accuracy in place of single backward Euler steps, for a run that asks.
        self.accurate = None
        # Sequences that make values jump, and the times of their last jumps.
        self.jumpers = tuple(component for component in solver.network.component_list
                             if getattr(component, "_jumps", ()))
        # For each of them, the time of its last jump and how many in a row came too close together.
        self._jump_times = {}
        # Why the run has to stop, where jumps come closer together than it can follow.
        self.faster = None
        # The time of a point that was kept as the one before the jumps that are due there.
        self._kept_before = None
        # The point before the switches of an instant that set off jumps there, and its time.
        self._taken_before = None
        # The instant at which commands were taken that make values jump, which is not solved
        # until they have; see ``_jumps_follow``.
        self._jumps_wait = None
        # For the instant ``_jumps_at``: the value that each jump of the model gives its State (or the
        # error that says why it gives none), worked out before any of them was made and before the
        # commands that set them off were taken; and, for each State that jumped there, the place of
        # the jump it has its value from among all that were given. See ``_values_before``.
        self._jumps_at = None
        self._jump_values = {}
        self._jumps_made = {}
        # The start of a new run that was not made consistent: what its unknowns hold there was
        # given, and is not a value of the run.
        self.unsettled = None
        self._unsettled_switches = 0
        # The start at which switches were taken from the values that the first step reached.
        self._jumped = None
        # Whether samples leave the rates that are read as they are.
        self.onward = onward.Onward()
        # For a sample that moves nothing, see ``_stands``: (when, 1 where a step left them and 2 where they were
        # worked out there, the length of that step, the rates) that the last step left; and how often in a row
        # the rates were not kept, and samples since.
        self.left = None
        self.missed = [0, 0]
        self.peak = {}          # the largest that each rate has been where a controller sampled

    def initialize(self, held=False):
        """``held`` keeps the targets as they were given, for a start that is solved before the
        Sequences take their first commands from it, as ``Transient.initialize()`` does: what
        its unknowns hold before is only a guess."""
        self._readers = getattr(self.solver, "_given", ())
        # A target that the run was given as 0 and that is 1 at its start went from 0 to 1 there:
        # its jumps are due at the start.
        given = getattr(self.solver, "_targets_given", {})
        t = float(self.solver.network.time.value)
        # A command that is held is that of the whole Sequence: all its numbers together.
        for sequence in owners(self.sequences) if held else self.sequences:
            if held:
                sequence._event_command = None
                sequence._event_command = sequence._held_command(t)
                sequence.target.value = sequence._event_command
            else:
                sequence._initialize_event()
        if self.jumpers:
            self._check_jumps(self.solver._cache())
        for sequence in self.jumpers:
            sequence._jump_armed = sequence.target.value == 0 or given.get(id(sequence)) == 0
        self._jump_times = {}
        self.faster = None
        self._kept_before = None
        self._taken_before = self._jumps_wait = self._jumps_at = None
        self._jump_values, self._jumps_made = {}, {}

    # ---- Jumps ---------------------------------------------------------------------------
    @staticmethod
    def _label(cache, state):
        labels = getattr(state, "_all_labels", None)
        if labels:
            return str(tuple(labels)[0])
        found = cache.find_variable_labels(state)
        return found[0] if found and found[0] != str(state) else "a State"

    def _check_jumps(self, cache):
        """Only an integrated State can jump: say which to set in place of any other."""
        items = [item for item in cache.transient_items if not item.force_steady and item.state._expr is None]
        integrated = {id(item.state) for item in items}
        for sequence in self.jumpers:
            for state in (jump.state for jump in sequence._jumps):
                if id(state) in integrated:
                    continue
                label = self._label(cache, state)
                follows = [item for item in items if item.variable is state]
                if state._expr is not None:
                    sources = [item for item in items if id(item.state) in self._sources(state)]
                    why = "it is a formula of other States"
                elif follows:
                    sources = follows
                    why = f"it follows from what {follows[0].owner.name} integrates"
                elif any(item.variable is state for item in cache.transient_items):
                    sources = []
                    why = ("it follows from a formula of other States that its component integrates, and no "
                           "State of a formula can jump. Let the component integrate a State of its own, such "
                           "as a mass, and make that jump")
                elif any(item.state is state for item in cache.transient_items):
                    sources = []
                    why = "it is held steady in this run"
                else:
                    owners = [owner for owner in cache.component_list
                              if any(value is state for value in owner.__dict__.values())]
                    sources = [item for item in items
                               if any(value is item.state for owner in owners for value in owner.__dict__.values())]
                    why = "it is worked out from other values" if owners else "no component integrates it"
                names = ", ".join(dict.fromkeys(self._label(cache, item.state) for item in sources[:5]))
                instead = (f" Make {names} jump instead." if names else
                           " Only a State that a component integrates can jump.")
                raise SolverSetupError(f"Sequence {sequence.name!r} cannot make {label} jump: {why}.{instead}")

    @staticmethod
    def _sources(state, seen=None):
        """The ids of the States that the formula of ``state`` reads."""
        from fullflow.Engine.expressions import BinaryExpression, ValueReference

        seen = set() if seen is None else seen
        expression = state._expr
        if expression is None:
            seen.add(id(state))
        elif isinstance(expression, ValueReference):
            SequenceSwitches._sources(expression.source, seen)
        elif isinstance(expression, BinaryExpression):
            for side in (expression.left, expression.right):
                if getattr(side, "_expr", False) is not False:
                    SequenceSwitches._sources(side, seen)
        return seen

    def _jumps_follow(self, previous, t, settle=None):
        """Whether values jump at ``t`` once the commands of ``previous`` are taken: they are about to be.

        Between a command and the jump it makes, the model holds what it never is, as a canopy
        that is out and still lies where it was stowed. Nothing is solved at such a point, no
        rate is asked for and no Sensor looks at it: the instant is solved once, by ``_jump``,
        with the new values. Those are worked out here, from the values just before the
        instant, and the point before the commands is taken, to be kept as the one before the
        jump. The other Sequences are asked as at any switch: one of them may take the
        command back, and then nothing jumps. ``settle`` gives the point before the commands
        its rates first, where a step has just ended there; see ``_settle_before``.
        """
        if self._jumps_wait == t:
            return True
        jumping = self._jumping(previous)
        if not jumping:
            return False
        if self._kept_before != t:
            if settle is not None:
                settle(previous)
            self._taken_before = self.solver.history.take(
                self.solver.network, t, self.solver._cache(), "Values jumped at this instant.")
        self._values_before(self.solver._cache(), t)
        for sequence in jumping:
            for jump in sequence._jumps:
                self._value_before(jump)
        return True

    def _values_before(self, cache, t):
        """Work out what every jump of the model gives at ``t``, from what the network holds, once for the instant.

        All jumps of one instant are worked out from the values just before it, whatever
        their order: also one that another jump of the instant sets off, as where a Sequence
        reads what jumped, and also one whose command follows that of another. So the first
        time that a jump is about to be made at an instant, all of them are worked out, before
        any command of the instant is taken and before any value is set. One that cannot be
        worked out there says so only where it is made.
        """
        if self._jumps_at == t:
            return
        self._jumps_at, self._jumps_made, values = t, {}, {}
        for sequence in self.jumpers:
            for jump in sequence._jumps:
                try:
                    values[id(jump)] = self._jump_value(cache, jump, t)
                except TransientStepError as error:
                    values[id(jump)] = error
        self._jump_values = values

    def _value_before(self, jump):
        """What ``jump`` gives its State at the instant of ``_values_before``."""
        value = self._jump_values[id(jump)]
        if isinstance(value, TransientStepError):
            raise value
        return value

    def _jumping(self, previous):
        """The Sequences among ``previous``, each with its command and the one it asks for, whose values jump once
        those commands are taken."""
        if self.faster is not None:
            return []
        return [sequence for sequence, _, value in previous
                if sequence._jumps and sequence._jump_armed and value == 1]

    # What a rate context holds of a point, beside what a checkpoint of the network does.
    _OF_A_POINT = ("history", "known", "hold", "h", "trial", "over", "before", "nested", "deep", "probed")

    def _moving_rates(self):
        """The rates of the run, where they move with each other and the steps are plain ones; else None.

        The rates of a step are differences over it. What reads the rate of a quantity that
        itself reads a rate is far off after a step of another length than the one before, as
        the one that a located switch or a sample shortens: a value that the model never has.
        Elsewhere a step leaves its end as right as any other point.
        """
        from fullflow.Solvers import rates

        context = rates.context_for(self.solver.network)
        if (self.accurate is not None or context is None or not context.nodes or not context.solving
                or context.allow_unknown or not context.deep):
            return None
        return context

    def _with_rates(self, cache, t, settings, state_settings, references):
        """Give the point that a step ended at the rates it was reached with; what puts it back, or None.

        It is made consistent with the rates that the model has there under the commands of
        the step, as the point of a switch is with those that go on from it. None where rates
        do not move with each other, and where that cannot be done: the point is then as the
        step left it.
        """
        context = self._moving_rates()
        if context is None:
            return None
        checkpoint = OperatingCheckpoint(self.solver.network, cache, capture_signature=False)
        held = {name: getattr(context, name) for name in self._OF_A_POINT}
        held.update({name: dict(held[name]) for name in ("history", "known", "hold", "probed")})
        # What was learned of the rates after a sample belongs to the points it was learned at.
        learned = copy.deepcopy(self.onward.__dict__)

        def back():
            self._restore(checkpoint)
            for name, value in held.items():
                setattr(context, name, value)
            self.onward.__dict__.clear()
            self.onward.__dict__.update(learned)

        try:
            self._reconcile(cache, t, settings, state_settings, references, ())
        except (TransientStepError, DerivativeError):
            back()
            return None
        return back

    def _settle_before(self, cache, t, settings, state_settings, references, asked):
        """Give the point before the commands of ``t``, after which values jump, the rates it was reached with.

        A located switch ends a shortened step there; see ``_moving_rates``. The point before a
        jump is kept, so it is given the rates of the way there, under the commands before.
        It is kept as the step left it where that cannot be done, and where the Sequences
        would no longer ask for the commands ``asked`` (each a Sequence, its command and the
        one it asked for): a switch on what reads a rate was found with the rates of the step.
        Whether it has those rates now.
        """
        back = self._with_rates(cache, t, settings, state_settings, references)
        if back is None:
            return False
        try:
            now = {id(sequence): value for sequence, value in self._requests(t)}
            same = len(now) == len(asked) and all(
                id(sequence) in now and not self._changed(now[id(sequence)], value) for sequence, _, value in asked)
        except (TransientStepError, DerivativeError):
            same = False
        if not same:
            back()
        return same

    def _look(self, cache, t, settings, state_settings, acts, held):
        """The Sensors look at the point that a step ended at: (their events, whether other than as the step left it).

        ``acts`` says that a located switch, a sample or a command that begins acts there:
        the point is solved again where a command changes, and what the step left is then
        not kept. Where a Sensor would trip on that, and rates move with each other
        (``_moving_rates``), the Sensors look at the point with the rates it was reached with
        instead: they do not trip on a value that the model never has and no result shows.
        The point is then put back as the step left it, so that all that follows is what it
        would be without a Sensor. ``held`` says that the commands of the step still hold
        just after the point: where a command begins there, steps ahead would not find the
        rates of the way to it, and the Sensors look only once it is solved again. Where
        no command changes after all, the point stays as the step left it, and they look
        at that; see ``run_step``.
        """
        network = self.solver.network
        sensors = network._sensor_components() if acts and self._moving_rates() is not None else ()
        if not sensors or not all(hasattr(sensor, "conditions") for sensor in sensors):
            return network._check_sensor_conditions(t), False
        conditions = [condition for sensor in sensors for condition in sensor.conditions]

        def memory():
            return [{name: getattr(condition, name) for name in field_names(condition)} for condition in conditions]

        def remember(fields):
            for condition, kept in zip(conditions, fields):
                for name, value in kept.items():
                    setattr(condition, name, value)

        count = len(network.sensor_event_list)
        before = memory()
        events = network._check_sensor_conditions(t)
        if not events:
            return events, False
        left, as_left = events, memory()
        # As if they had not looked yet.
        del network.sensor_event_list[count:]
        remember(before)
        if not held:
            return [], True
        back = self._with_rates(cache, t, settings, state_settings, self.consistency.references(cache))
        if back is None:
            return network._check_sensor_conditions(t), False
        events = network._check_sensor_conditions(t)
        seen = memory()
        back()
        if not readings_moved([(fields.get("previous_reading"), kept.get("previous_reading"))
                               for fields, kept in zip(as_left, seen)]):
            # The rates of the model leave what the Sensors read as the step left it: that is what
            # they looked at, to the last digit.
            events, seen, looked = left, as_left, False
        else:
            looked = True
        remember(seen)
        network.sensor_event_list[count:] = events
        return events, looked

    def _jump_value(self, cache, jump, t):
        """The value that ``jump`` gives its State, from what the network holds."""
        try:
            value = float(jump.value.value) if hasattr(jump.value, "value") else jump.value
        except (ArithmeticError, TypeError, ValueError) as error:
            raise TransientStepError(
                f"The jump of {self._label(cache, jump.state)} at t={t:.9g} could not be worked out: "
                f"{type(error).__name__}: {error}") from error
        if not math.isfinite(value):
            raise TransientStepError(
                f"A jump of {self._label(cache, jump.state)} at t={t:.9g} gives {value}, which is not a finite number.")
        return value

    def jump(self, t, settings, state_settings, history):
        """Make the values jump that are due at the accepted point ``t``; whether any did.

        The point before the jump is kept in ``history``, and the one after it is left for
        the caller to keep, at the same time. The steps after it start as a run does.
        """
        jumped = False
        for _ in range(self._CLOSE + 1):
            due = [sequence for sequence in self.jumpers if sequence._jumps_due()]
            if not due or self.faster is not None:
                if self._jumps_wait is not None:
                    # The commands were taken, and their jumps are not made after all: the instant
                    # that waited for them is solved now.
                    self._jumps_wait = self._taken_before = None
                    references = self.consistency.references(self.solver._cache())
                    self._reconcile(self.solver._cache(), t, settings, state_settings, references, self.jumpers)
                break
            self._jump(t, due, settings, state_settings, history)
            jumped = True
            self._kept_before = None
            # Commands that read what jumped, or the commands that follow it, settle at this instant.
            switched = []
            for _ in range(32):
                switches = self._requests(t)
                if not switches:
                    break
                switched.extend(sequence for sequence, _ in switches)
                self._accept_switches(switches, t, t, settings, state_settings)
            else:
                raise TransientStepError(_switching_for_ever(switched))
        return jumped

    def _jump(self, t, due, settings, state_settings, history):
        """Make the values of the Sequences ``due`` jump at ``t``."""
        cache = self.solver._cache()
        # All values of one instant are worked out before any of them is set, and before the command
        # that makes them jump was taken, where a switch did; see ``_values_before``. They are set in
        # the order they were given: of two for one State, the one given last is kept, also where
        # the other one was set off later at the same instant.
        self._values_before(cache, t)
        values, made = [], self._jumps_made
        for jump in sorted((jump for sequence in due for jump in sequence._jumps), key=lambda jump: jump.order):
            value = self._value_before(jump)
            if made.get(id(jump.state), -1) <= jump.order:
                values.append((jump.state, value))
                made[id(jump.state)] = jump.order
        taken, self._taken_before = self._taken_before, None
        if self._kept_before != t:
            if taken is not None and taken[0] == t:
                # The switch that set the jumps off is part of the same instant: the point before
                # them holds the commands before it.
                history.put(taken)
            else:
                history.append(self.solver.network, t, cache, "Values jumped at this instant.")
        for state, value in values:
            state.value = value
        self._jumps_wait = None
        references = self.consistency.references(cache)
        self._reconcile(cache, t, settings, state_settings, references, due, jumped=True)
        self.solver.step_solver._reset_prediction_history()
        if self.accurate is not None:
            self.accurate.control.restart()
        self.reset_prediction()
        # Jumps that come closer together than steps can follow, as the bounces of a ball that comes
        # to rest do, would go on without end.
        limit = 64.0 * self.shortest
        for sequence in due:
            last, close = self._jump_times.get(sequence, (None, 0))
            close = close + 1 if last is not None and t - last < limit else 0
            self._jump_times[sequence] = (t, close)
            if close >= self._CLOSE and self.faster is None:
                self.faster = (
                    f"The jumps of Sequence {sequence.name!r} came {close} times in a row less than {limit:.3g} s "
                    f"apart, up to t={t:.9g}: closer together than the run can follow, as the bounces of a ball "
                    "that comes to rest do, and the run stops here. Stop it before then with Sequence.abort, "
                    "or let the jumps end, as when a bounce is too small to matter.")

    # Jumps in a row too close together for the run to go on.
    _CLOSE = 8

    def read_again(self, cache, t):
        """The first commands of the Sequences that act on a rate, taken with the rates at the start.

        How far the command that moved most moved, against its size and not less than one;
        0.0 where each is the command it was.
        """
        if not self._readers:
            return 0.0
        before = self.made_with or [sequence._command(sequence.target.value) for sequence, _ in self._readers]
        self.made_with = None
        for sequence, given in self._readers:
            sequence.target.value = given
            if sequence._event_enabled:
                sequence._event_command = None
        # A Sequence acts on what the network holds at its start: its target as it was given,
        # and the rates as they were found.
        cache.clear_previous_values()
        cache.store_previous_values()
        for sequence, _ in self._readers:
            if sequence._event_enabled:
                sequence._initialize_event()
            else:
                sequence._apply_due_commands(t)
        return max((self._moved(old, sequence.target.value) for old, (sequence, _) in zip(before, self._readers)
                    if self._changed(old, sequence.target.value)), default=0.0)

    @staticmethod
    def _moved(a, b):
        """How far a command moved from ``a`` to ``b``, against its size and not less than one."""
        if np.shape(a) != np.shape(b):
            return math.inf
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        return float(np.max(np.abs(b - a) / np.maximum(np.maximum(np.abs(a), np.abs(b)), 1.0), initial=0.0))

    @staticmethod
    def _changed(a, b):
        if type(a) is np.ndarray or type(b) is np.ndarray:
            # The command of a Sequence that sets a StateArray.
            return np.shape(a) != np.shape(b) or not np.allclose(a, b, rtol=1e-12, atol=1e-12)
        return not math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)

    @staticmethod
    def _time_resolution(*values):
        """Tolerance for representing one physical time with floating-point values."""
        scale = 1.0
        for value in values:
            size = abs(float(value))
            if size > scale:
                scale = size
        return _RESOLUTION * scale

    def _requests(self, time_value):
        requests = []
        for sequence in self.sequences:
            evaluation_time = time_value
            right_limit = self._right_limits.get(sequence)
            if right_limit is not None:
                event_time, probe_time = right_limit
                if abs(time_value - event_time) <= self._time_resolution(time_value, event_time):
                    evaluation_time = max(time_value, probe_time)
            requested = sequence._event_request(evaluation_time)
            if self._changed(requested, sequence._event_command):
                requests.append((sequence, requested))
        return requests

    def _guards(self):
        return {sequence: sequence._event_probe_inputs() for sequence in self.sequences}

    def _requests_from(self, time_value, guards):
        """``_requests`` for the guard inputs ``guards`` instead of the network's."""
        requests = []
        for sequence in self.sequences:
            evaluation_time = time_value
            right_limit = self._right_limits.get(sequence)
            if right_limit is not None:
                event_time, probe_time = right_limit
                if abs(time_value - event_time) <= self._time_resolution(time_value, event_time):
                    evaluation_time = max(time_value, probe_time)
            requested = sequence._event_request_from_inputs(evaluation_time, guards[sequence])
            if self._changed(requested, sequence._event_command):
                requests.append((sequence, requested))
        return requests

    def _event_trials(self, t_start, t_end, settings):
        """Trial steps from ``t_start`` in the compiled buffers, or None."""
        entry = self.solver._cache().__dict__.get("_plain_steps")
        lane = entry[1] if entry is not None else None
        if lane is None or getattr(lane, "switches", None) is not self or self.accurate is not None:
            return None
        return lane.event_trials(t_start, t_end, settings.rtol)

    def _predict_time(self, left, right, t_left, t_right, bend=None):
        """Estimate a switching instant using cheap pure-function evaluations.

        The guard inputs go from one point to the other on a line, or on the parabola that ``bend``
        gives; see ``SwitchSearch``.
        """
        least, most = (0.01, 0.99) if bend is None else (0.0, 1.0)
        entry = self.solver._cache().__dict__.get("_plain_steps")
        lane = entry[1] if entry is not None else None
        if lane is not None and getattr(lane, "switches", None) is self:
            # The same search, run by the compiled functions of the Sequences.
            fraction = lane.switch_fraction(left, right, t_left, t_right, bend)
            if fraction is not None:
                return t_left + min(most, max(least, fraction)) * (t_right-t_left)
        fractions = []
        for sequence, a in left.items():
            b = right.get(sequence)
            if b is None or len(a) != len(b):
                continue
            try:
                x0 = tuple(float(value) for value in a)
                x1 = tuple(float(value) for value in b)
                if not all(math.isfinite(x) for x in (*x0, *x1)):
                    continue
                if self._changed(sequence._event_request_from_inputs(t_left, x0), sequence._event_command):
                    continue
                if not self._changed(sequence._event_request_from_inputs(t_right, x1), sequence._event_command):
                    continue
                curve = (0.0,) * len(x0) if bend is None else bend.get(sequence, (0.0,) * len(x0))
                low, high = 0.0, 1.0
                for _ in range(24):
                    fraction = (low + high) * 0.5
                    share = fraction * (1.0 - fraction)
                    values = tuple(x + fraction * (y-x) + share * z for x, y, z in zip(x0, x1, curve))
                    if self._changed(
                        sequence._event_request_from_inputs(t_left + fraction*(t_right-t_left), values),
                        sequence._event_command,
                    ):
                        high = fraction
                    else:
                        low = fraction
                fractions.append(high)
            except (ValueError, TypeError, OverflowError):
                continue
        fraction = min(fractions) if fractions else 0.5
        return t_left + min(most, max(least, fraction)) * (t_right-t_left)

    def reset_prediction(self):
        self._guard_history = None

    def limit_timestep(self, time_value, dt, minimum_dt=0.0, inputs=None):
        """Shorten a trial step near a predicted discrete transition.

        ``inputs`` gives the guard inputs of each event Sequence when the network does not hold them.
        The step is not shortened to less than ``self.shortest``, nor so as to leave less than that.
        """
        if not self.sequences:
            return dt
        if self.solver._cache().force_steady is not None:
            # A quasi-steady sweep keeps its steps and its switches: a step that ends before a
            # switch only keeps a point that nobody asked for, and the switch is found all the same.
            return dt

        guards = {}
        for sequence in self.sequences:
            try:
                values = tuple(float(value) for value in (
                    sequence._event_probe_inputs() if inputs is None else inputs[sequence]))
                if all(math.isfinite(value) for value in values):
                    guards[sequence] = values
            except Exception:
                continue

        previous = self._guard_history
        self._guard_history = (time_value, guards)
        if previous is None:
            return dt
        previous_time, previous_guards = previous
        elapsed = time_value - previous_time
        if elapsed <= self._time_resolution(time_value, previous_time):
            return dt

        projected = {}
        for sequence, values in guards.items():
            old = previous_guards.get(sequence)
            if old is None or len(old) != len(values):
                continue
            try:
                end = tuple(x + (x-y)*dt/elapsed for x, y in zip(values, old))
                if not all(math.isfinite(value) for value in end):
                    continue
                if self._changed(sequence._event_request_from_inputs(time_value, values),
                                 sequence._event_command):
                    continue
                if self._changed(sequence._event_request_from_inputs(time_value+dt, end),
                                 sequence._event_command):
                    projected[sequence] = end
            except Exception:
                continue

        if not projected:
            return dt
        try:
            event_time = self._predict_time(
                {sequence: guards[sequence] for sequence in projected},
                projected, time_value, time_value + dt,
            )
        except Exception:
            return dt
        floor = max(minimum_dt, self.shortest, self._time_resolution(time_value, time_value+dt))
        limited = max(floor, 1.25 * (event_time-time_value))
        return limited if dt - limited >= self.shortest else dt

    def _stored_rates(self):
        """The rate context with what it stores at the accepted point, which a checkpoint of the network does not hold."""
        from fullflow.Solvers import rates

        context = rates.context_for(self.solver.network)
        if context is None or not context.nodes:
            return None
        return context, (dict(context.history), dict(context.known), dict(context.hold))

    def _restore(self, checkpoint):
        checkpoint.restore()
        self.solver.step_solver.discard_trial()
        self.solver._cache().clear_sequence_command_pending()
        if self.accurate is not None:
            self.accurate.restore_rates()

    def _step(self, **options):
        """``TransientStepSolve.run_once``, or the step of a chosen accuracy the run asks for."""
        if self.accurate is not None:
            return self.accurate.run_once(**options)
        step, network, cache = self.solver.step_solver, self.solver.network, self.solver._cache()
        if options.get("trial_guess") is None and self.onward.found == float(network.time.value):
            # From where the point goes after the sample, and as any other step where that does not do.
            guess = self.onward.reached(self.onward.found, cache.iteration_value_array(), options["dt"])
            if (guess is not None and np.all(np.isfinite(guess)) and np.all(guess >= cache.lower_bound_array())
                    and np.all(guess <= cache.upper_bound_array())):
                checkpoint = OperatingCheckpoint(network, cache, capture_signature=False)
                try:
                    return step.run_once(**{**options, "trial_guess": guess}, general=False)
                except TransientStepError:
                    self._restore(checkpoint)
        return step.run_once(**options)

    def _accept(self):
        """Commit the solved trial step."""
        if self.accurate is not None:
            self.accurate.accept()
        else:
            self.solver.step_solver.accept_trial()

    def _accept_switches(self, switches, event_time, evaluation_time, settings, state_settings, references=None):
        """Commit simultaneous commands and reconcile at one physical instant."""
        if references is None:
            references = self.consistency.references(self.solver._cache())
        previous = [(sequence, sequence._event_command, value) for sequence, value in switches]
        follow = self._jumps_follow(previous, event_time)
        for sequence, _, value in previous:
            sequence._accept_event(value)
        self.solver.network.time.value = event_time
        if follow:
            # Values jump at this instant: it is solved once they have; see ``_jumps_follow``.
            self._jumps_wait = event_time
        else:
            self._reconcile(self.solver._cache(), event_time, settings, state_settings, references,
                            [sequence for sequence, _ in switches])
        self._record_switches(previous, event_time, evaluation_time)

    def _reconcile(self, cache, t, settings, state_settings, references, acted, jumped=False):
        """Make the network consistent at ``t``, with the rates it has from there."""
        from fullflow.Solvers import rates

        context = rates.context_for(self.solver.network)
        read = dict(context.known) if context is not None else {}
        self.consistency.solve(cache, t, settings, state_settings, references)
        self._probe_rates(t, settings, state_settings, references, acted, read, jumped)

    def _probe_rates(self, t, settings, state_settings, references, acted, read, jumped=False, tried=False):
        """Right-hand rates after a reconciliation restarted the derivative histories.

        ``Switching._rates`` on the network, after the Sequences ``acted``.

        The reconciled point read left-hand rates, ``read``, so it is re-solved with the
        probed rates until both agree. The probe steps go past the end of the run as past
        any other time. Only where the model has nothing there, as a schedule that ends with
        the run does not, are they taken again so that they end with it; at the end itself,
        where there is no room for them, the point keeps the rates it was solved with.
        """
        from fullflow.Solvers import rates

        if self.accurate is not None:
            self.accurate.control.stages.turned()
        context = rates.context_for(self.solver.network)
        if context is None or not context.nodes or not context.solving or context.allow_unknown:
            return
        if self.accurate is not None and self.accurate.worked_out_rates(state_settings, context.nominal_dt or 1.0, changed=True):
            return
        cache = self.solver._cache()
        point = cache.iteration_value_array()
        stored = self._stored_rates()[1]

        def resolve():
            self.consistency.solve(cache, t, settings, state_settings, references, again=True)

        # In the finest runs it was not tried yet.
        tried = tried and onward.closeness(self._accuracy()) is not None
        # Where a quantity moved with the rates in this run before, steps ahead would only be where the search
        # begins: it begins at the rates of the last step, and the steps are taken where it finds nothing. Not
        # with an accuracy; see ``Switching._rates``.
        first = context.deep and not tried and not jumped and self._accuracy() is None
        if first and self._onward(t, acted, state_settings, read, resolve, nested=True, closing=True):
            context.nested = True
            return
        try:
            rates.initialize(context, self.solver, settings, state_settings, resolve,
                             always=True, jumped=jumped)
        except DerivativeError:
            if not self.probe_passes_end(context, t) or not np.array_equal(point, cache.iteration_value_array()):
                raise
            # The steps past the end of the run found nothing of the model there: the point has
            # the rates and the differences it had before them.
            context.history, context.known, context.hold = stored
            if t < self.t_final - self.shortest:
                rates.initialize(context, self.solver, settings, state_settings, resolve,
                                 always=True, jumped=jumped, end=self.t_final)
            else:
                # Nothing of the model follows the end of the run to take rates from, as with a
                # schedule that ends there: the point keeps the rates of the step that reached
                # it, and a run that goes on finds those after the change as a start does.
                context.known, context.before = read, True
                return
        if context.nested and not tried and not first:
            self._onward(t, acted, state_settings, dict(context.known), resolve, nested=True)

    def probe_passes_end(self, context, t):
        """Whether the probe steps from ``t`` go past the end of the run; see ``rates.probe_step``."""
        from fullflow.Solvers import rates

        nominal = context.nominal_dt
        return bool(nominal) and t + 2 * rates.probe_step(nominal, t) > self.t_final

    def _accuracy(self):
        return None if self.accurate is None else self.accurate.control.accuracy

    # ---- The rates after a sample or a switch, worked out from the model; see ``onward`` ----
    def _onward(self, t, due, state_settings, last, settle, nested=False, start=False, closing=False):
        """``Switching._onward`` on the network, from the rates ``last`` of the last step; ``settle`` makes it
        consistent once more. ``nested`` where a quantity moves with the rates, ``start`` at the start of a run.
        ``closing`` where how the rates feed back is taken from the model with them; see ``Switching._closing``."""
        from fullflow.Solvers import rates

        context = rates.context_for(self.solver.network)
        cache = self.solver._cache()
        accuracy = self._accuracy()
        accuracy = onward.FINEST if start else onward.finest(accuracy) if nested else accuracy
        if (onward.closeness(accuracy) is None
                or context is None or not context.nodes or not context.solving or context.allow_unknown
                or not context.nominal_dt or cache.wide is not None
                or self.solver.step_solver._reads_step_size(cache)):
            return False
        chains = [(id(node),) + chain for node in context.nodes for chain in [context._chain(node)] if chain is not None]
        if (not chains or any(order != 1 for _, _, order in chains)
                or any(last.get(key) is None for key, _, _ in chains)
                or not self.onward.asked(map(id, due))):
            return False
        code = self.solver._single_steps(cache, self) if self.solver._has_steps(cache) else None
        if code is not None:
            # The rates in the order of the compiled code, so that both find the same way.
            order = {key: place for place, (key, _, _) in enumerate(code.chains)}
            if set(order) == {key for key, _, _ in chains}:
                chains.sort(key=lambda chain: order[chain[0]])
            else:
                code = None
        checkpoint = OperatingCheckpoint(self.solver.network, cache, capture_signature=False)
        before = context.history, dict(context.known), context.h, context.trial, dict(context.hold)
        context.known = {**context.known, **last}
        known = rates_now = None
        for _ in range(_AGAIN):
            found = self._rates_onward(t, context, cache, chains, state_settings, accuracy, code)
            if found is None and (nested or start):
                found = self._rates_onward(t, context, cache, chains, state_settings, accuracy, code, onward.CLOSER)
            if found is None:
                break
            # Once the point no longer moves the rates, they are those of the point.
            done = known is not None and self.onward.same(found[1], rates_now)
            if not done:
                known, rates_now, point = found
                context.known = dict(known)
                settle()
                context.known = dict(known)
                done = self.onward.leaves(cache.iteration_value_array() - point, point)
            if done:
                context.known, context.trial, context.over = dict(known), False, None
                if self.accurate is not None:
                    self.accurate.control.stages.turned()
                    self.accurate.control.given = t
                self.onward.answered(map(id, due), True)
                self.onward.found = t
                if closing:
                    self._closing(t, context, cache, chains, last, rates_now, settle)
                return True
        checkpoint.restore()
        context.history, context.known, context.h, context.trial, context.hold = before
        cache.clear_sequence_command_pending()
        self.onward.answered(map(id, due), False)
        return False

    # ---- A sample that moves nothing; see ``onward.stands`` and ``straight_on`` in ``director.c`` ----
    def _model_at(self, t, context, cache, chains, state_settings, points, stay=False):
        """The model at each of ``points`` (the unknowns, seconds after ``t``, the rates in the order of
        ``chains``): its rows with the rates of the integrated States in them, what each integrated State stores,
        and the quantities whose rates are read; None for one that cannot be evaluated. The network ends as it
        was, or with ``stay`` where the last of them left it."""
        from fullflow.Solvers import rates

        step = self.solver.step_solver
        kept = dict(context.known)
        shapes = [np.shape(kept[key]) for key, _, _ in chains]
        checkpoint = OperatingCheckpoint(self.solver.network, cache, capture_signature=False)
        held = context.history, context.h, context.trial, context.hold
        code, step._stage_code = step._stage_code, None
        found = []
        try:
            for x, ahead, given in points:
                context.known = dict(kept)
                at = 0
                for (key, _, _), shape in zip(chains, shapes):
                    size = int(np.prod(shape))
                    context.known[key] = given[at:at + size].reshape(shape).copy() if shape else float(given[at])
                    at += size
                rows = step.rates_at(x, t + ahead, state_settings)
                try:
                    found.append(None if rows is None else (
                        np.array(rows, dtype=float),
                        np.array([float(item.state.value) for item in cache.transient_items], dtype=float),
                        np.concatenate([np.ravel(np.asarray(rates._current(base), dtype=float))
                                        for _, base, _ in chains])))
                except Exception:
                    found.append(None)
        finally:
            if not stay or not found or found[-1] is None:
                checkpoint.restore()
            step._stage_code = code
            context.known = kept
            context.history, context.h, context.trial, context.hold = held
            cache.clear_sequence_command_pending()
        return found

    def _seen(self, t, state_settings):
        """What ``_stands`` goes by, taken before the commands of the sample at ``t`` change: the rates in order,
        those that the step left, and the model at its point. None where a sample cannot go straight on."""
        from fullflow.Solvers import rates

        context = rates.context_for(self.solver.network)
        cache = self.solver._cache()
        step = self.solver.step_solver
        if (self.accurate is not None or context is None or not context.nodes or not context.solving
                or context.allow_unknown or not context.nominal_dt or not math.isfinite(context.nominal_dt)
                or cache.wide is not None or step._reads_step_size(cache) or self.onward.inverse is None
                or any(item.force_steady or item.size is not None for item in cache.transient_items)):
            return None
        chains = [(id(node),) + chain for node in context.nodes for chain in [context._chain(node)] if chain is not None]
        if (not chains or len(chains) > 64 or any(order != 1 for _, _, order in chains)
                or any(context.known.get(key) is None for key, _, _ in chains)):
            return None
        code = self.solver._single_steps(cache, self) if self.solver._has_steps(cache) else None
        if code is not None:
            # The rates in the order of the compiled code, as ``_onward`` has them.
            order = {key: place for place, (key, _, _) in enumerate(code.chains)}
            if set(order) == {key for key, _, _ in chains}:
                chains.sort(key=lambda chain: order[chain[0]])
        stepped = np.concatenate([np.ravel(np.asarray(context.known[key], dtype=float)) for key, _, _ in chains])
        for key, _, _ in chains:
            size = np.abs(np.asarray(context.known[key], dtype=float))
            self.peak[key] = np.maximum(self.peak[key], size) if key in self.peak else size
        last = step._accepted_step_x
        if last is None or not np.array_equal(last, cache.iteration_value_array()):
            return None
        old = self._model_at(t, context, cache, chains, state_settings, [(last, 0.0, stepped)])[0]
        return None if old is None else (context, cache, chains, stepped, old)

    def _stands(self, t, state_settings, seen, began, others):
        """``Switching._stands`` on the network: whether the sample at ``t`` moves nothing, and the rates that the
        step left are those that the model goes on with. ``seen`` is what ``_seen`` gave before the commands
        changed, ``began`` what ``left`` held as the step began, and ``others`` the commands that changed and are
        those of no controller that sampled.

        In which derivative the new commands are first felt is found from the model itself here, as
        ``Engine.ready.leads`` finds it in the operations of compiled code: by what changes to the last bit with
        the commands, then with the unknowns whose rates changed, and with those whose rates changed with these.
        """
        context, cache, chains, stepped, old = seen
        step, found = self.solver.step_solver, self.onward
        last, prior, dt = step._accepted_step_x, step._previous_step_x, step._accepted_step_dt
        model = step._engine_jacobian
        scale = getattr(model, "row_scale", None)
        if (others or prior is None or not dt or np.shape(prior) != np.shape(last) or scale is None
                or len(scale) != len(last) or not np.array_equal(last, cache.iteration_value_array())):
            return False
        items = len(cache.transient_items)
        position = {id(state): j for j, state in enumerate(cache.iteration_variables)}
        own_of = {row: position[id(item.state)] for row, item in enumerate(cache.transient_items)
                  if item.variable is item.state and id(item.state) in position}
        follows = np.array([row not in own_of for row in range(items)], dtype=bool)
        own = np.array(sorted(own_of.values()), dtype=np.intp)

        def at(x, ahead, rates_there, stay=False):
            return self._model_at(t, context, cache, chains, state_settings, [(x, ahead, rates_there)], stay)[0]

        def felt(one, other):
            """Whether something that is worked out at the instant differs between the two, and whether the
            rate of an integrated State that follows from the unknowns does."""
            now = (not np.array_equal(one[2], other[2]) or not np.array_equal(one[1][follows], other[1][follows])
                   or not np.array_equal(one[0][items:], other[0][items:]))
            return now, not np.array_equal(one[0][:items][follows], other[0][:items][follows])

        new = at(last, 0.0, stepped)
        if new is None:
            return False
        need, level, reference, moved = (3 if found.depth else 2), 0, old, set()
        while level < need:
            now, later = felt(reference, new)
            if now or later and level + 1 < need:
                return False
            jumps = {own_of[row] for row in own_of if reference[0][row] != new[0][row]} - moved
            if later or not jumps:
                break
            # The unknowns whose rates changed jump one derivative later: the model with them moved a little.
            level, moved, reference = level + 1, moved | jumps, at(last, 0.0, stepped)
            point = last.copy()
            for unknown in jumps:
                point[unknown] += onward.SHIFT * max(abs(point[unknown]), 1.0)
            new = at(point, 0.0, stepped)
            if new is None or reference is None:
                return False
        # Where the rates were not kept time after time, it is tried again only now and then.
        if self.missed[0] > onward.MISSES:
            self.missed[1] += 1
            if self.missed[1] < 8:
                return False
        self.missed[1] = 0
        began_rates = None
        if began is not None and all(began[3].get(key) is not None for key, _, _ in chains):
            began_rates = np.concatenate([np.ravel(np.asarray(began[3][key], dtype=float)) for key, _, _ in chains])
            if len(began_rates) != len(stepped):
                began_rates = None
        older = step._older_step
        from fullflow.Solvers import rates

        nodes = {id(node): node for node in context.nodes}
        wholes = rates.wholes([nodes[key] for key, _, _ in chains], [np.size(self.peak[key]) for key, _, _ in chains])
        looks = []

        def evaluate(x, ahead, rates_there):
            looks.append(at(x, ahead, rates_there, stay=ahead == 0.0))
            return looks[-1]

        kept = onward.stands(
            evaluate, last, prior, older[0] if older is not None and np.shape(older[0]) == np.shape(last) else None,
            dt, older[1] if older is not None else 0.0, context.nominal_dt, stepped,
            began_rates if began_rates is not None else stepped, began[1] if began_rates is not None else 0,
            began[2] if began_rates is not None else 0.0, np.arange(len(stepped)), own, follows,
            np.asarray(scale, dtype=float), cache.lower_bound_array(), cache.upper_bound_array(), old[2], old[1],
            found.rough if found.rough is not None and len(found.rough) == len(stepped) else None, True,
            np.concatenate([np.ravel(self.peak[key]) for key, _, _ in chains]),
            wholes)
        if kept is None:
            kept = False
        self.missed[0] = 0 if kept else self.missed[0] + 1
        return bool(kept)

    def _closing(self, t, context, cache, chains, last, found, settle):
        """``Switching._closing`` on the network, which ends as it was: how the rates feed back after a switch
        whose rates ``found`` were worked out from the model, in the order of ``chains``. ``last`` are the rates
        before it, and ``settle`` makes the point consistent once more."""
        from fullflow.Solvers import rates

        keys = [key for key, _, _ in chains]
        kept = dict(context.known)
        shapes = [np.shape(kept[key]) for key in keys]

        def quantities(given):
            moved, at = dict(kept), 0
            for key, shape in zip(keys, shapes):
                size = int(np.prod(shape))
                moved[key] = given[at:at + size].reshape(shape).copy() if shape else float(given[at])
                at += size
            context.known = dict(moved)
            settle()
            context.known = moved
            return np.concatenate([np.ravel(np.asarray(rates._current(base), dtype=float)) for _, base, _ in chains])

        consistency = self.consistency
        names = ("_found", "_kept", "_entry", "_valid", "_held_point", "_formula_values", "let_go", "firm",
                 "max_residual", "max_scaled_residual")
        solved = [getattr(consistency, name) for name in names], dict(consistency._asking)
        checkpoint = OperatingCheckpoint(self.solver.network, cache, capture_signature=False)
        held = context.history, context.h, context.trial, dict(context.hold)
        floor = context.floors(keys, shapes, context.sizes())
        before = np.concatenate([np.ravel(np.asarray(last[key], dtype=float)) for key in keys])
        try:
            here = np.concatenate([np.ravel(np.asarray(rates._current(base), dtype=float)) for _, base, _ in chains])
            shown = onward.closing(before, found, here, quantities, rates.probe_step(context.nominal_dt, t), floor,
                                   self.onward.feeds)
        except SensorDataStop:
            raise
        except Exception:
            shown = None
        finally:
            checkpoint.restore()
            context.known = kept
            context.history, context.h, context.trial, context.hold = held
            cache.clear_sequence_command_pending()
            for name, value in zip(names, solved[0]):
                setattr(consistency, name, value)
            consistency._asking.clear()
            consistency._asking.update(solved[1])
        if shown is not None:
            context.closing(*shown, floor, t, shapes)

    def _known_rates(self):
        """The rates that the last step left."""
        from fullflow.Solvers import rates

        context = rates.context_for(self.solver.network)
        return {} if context is None else dict(context.known)

    def _rates_onward(self, t, context, cache, chains, state_settings, accuracy, code=None, share=1.0):
        """``Onward.rates`` on the network, which ends as it was: (what ``context.known`` holds then, the same as
        one array, the unknowns), or None. On the compiled ``code`` where that serves."""
        from fullflow.Solvers import rates
        from .switching import Leave

        if code is not None:
            try:
                return code.rates_onward_here(t, self.onward, accuracy, share)
            except Leave:
                pass
        step = self.solver.step_solver
        kept = dict(context.known)
        shapes = [np.shape(kept[key]) for key, _, _ in chains]
        integrated = np.zeros(cache.iteration_count, dtype=bool)
        integrated[[row for row, item in enumerate(cache.transient_items) if not item.force_steady]] = True

        def put(given):
            context.known = dict(kept)
            at = 0
            for (key, _, _), shape in zip(chains, shapes):
                size = int(np.prod(shape))
                context.known[key] = given[at:at + size].reshape(shape).copy() if shape else float(given[at])
                at += size
            return context.known

        def evaluate(x, ahead, given):
            put(given)
            rows = step.rates_at(x, t + ahead, state_settings)
            if rows is None:
                return None
            try:
                stored = np.array([float(item.state.value) for item in cache.transient_items
                                   if not item.force_steady], dtype=float)
                return (np.array(rows, dtype=float), stored, np.concatenate(
                    [np.ravel(np.asarray(rates._current(base), dtype=float)) for _, base, _ in chains]))
            except Exception:
                return None

        checkpoint = OperatingCheckpoint(self.solver.network, cache, capture_signature=False)
        held = context.history, context.h, context.trial, context.hold
        code, step._stage_code = step._stage_code, None
        try:
            nodes = {id(node): node for node in context.nodes}
            self.onward.wholes = rates.wholes([nodes[key] for key, _, _ in chains], [int(np.prod(shape)) for shape in shapes])
            now = np.concatenate([np.ravel(np.asarray(kept[key], dtype=float)) for key, _, _ in chains])
            found = self.onward.rates(
                evaluate, cache.iteration_value_array().copy(), now, np.arange(len(now)),
                share * context.nominal_dt, integrated,
                cache.lower_bound_array(), cache.upper_bound_array(), accuracy, t)
        finally:
            checkpoint.restore()
            step._stage_code = code
            context.known = kept
            context.history, context.h, context.trial, context.hold = held
            cache.clear_sequence_command_pending()
        if found is None:
            return None
        known = put(found[0])
        context.known = kept
        return known, *found

    def _record_switches(self, previous, event_time, evaluation_time):
        for sequence, _, _ in previous:
            last = self._right_limits.get(sequence)
            if last is not None and abs(last[0] - event_time) <= self._time_resolution(last[0], event_time):
                # A second switch of the instant is asked for where the first was found, just after
                # it: at the instant itself a command in time has not changed yet, and would be
                # taken back and given again without end.
                evaluation_time = max(float(evaluation_time), last[1])
            self._right_limits[sequence] = (float(event_time), float(evaluation_time))
        for sequence, old_value, value in recorded(previous):
            self.records.append({
                'time': float(event_time), 'sequence': sequence.name,
                'previous_value': old_value, 'value': value,
            })

    def _apply_boundary_switches(self, checkpoint, time_value, probe_time, settings, state_settings):
        """Check a one-sided command change without integrating the plant."""
        self._restore(checkpoint)
        cache = self.solver._cache()
        references = self.consistency.references(cache)
        self.solver.network.time.value = probe_time
        cache.set_transient_context(dt=0.0)
        cache.apply_sequence_commands(probe_time)
        self.solver.evaluator.run(
            max_passes=state_settings.max_passes,
            tolerance=state_settings.tolerance, cache=cache,
        )
        switches = self._requests(probe_time)
        if not switches:
            self._restore(checkpoint)
            return False
        self._accept_switches(switches, time_value, probe_time, settings, state_settings, references)
        self.solver.network.time.value = time_value
        return True

    def _came_with_jump(self, switches, start, short, end, t_start, t_short, t_end):
        """Whether ``switches``, shown at the end of a step to ``t_short`` and of one to ``t_end``,
        came with the jump of the values at a start that was not made consistent.

        Each of them reads a value that moved by more than half as much in the short step,
        which is no more than a quarter of the long one, as in the long one. A switch in time, or
        one that reads a value that moves steadily, has not; nor has one that ends the run.
        """
        if not switches or t_short - t_start > 0.25 * (t_end - t_start):
            return False
        targets = {id(sequence.target) for sequence, _ in switches}
        for component in self.solver.network.component_list:
            for entry in getattr(component, "_abort_entries", ()):
                if id(getattr(entry, "condition_state", None)) in targets:
                    return False
        for sequence, _ in switches:
            try:
                x0, x1, x2 = (np.asarray(guards[sequence], dtype=float).ravel()
                              for guards in (start, short, end))
            except (KeyError, TypeError, ValueError):
                return False
            if not (len(x0) == len(x1) == len(x2)) or not np.all(np.isfinite(np.r_[x0, x1, x2])):
                return False
            moved = np.abs(x2 - x0)
            if not np.any((moved > 0.0) & (np.abs(x1 - x0) >= 0.5 * moved)):
                return False
        return True

    def _switch_at_start(self, switches, t_start):
        """Take ``switches`` at a start that was not made consistent, as if the run began with them.

        Nothing is solved there: the first step makes the values fit, as it does for the values
        that the run was given.
        """
        self._unsettled_switches = getattr(self, "_unsettled_switches", 0) + 1
        if self._unsettled_switches > 32:
            raise TransientStepError(_switching_for_ever([sequence for sequence, _ in switches]))
        previous = [(sequence, sequence._event_command, value) for sequence, value in switches]
        for sequence, _, value in previous:
            sequence._accept_event(value)
        self.solver._cache().apply_sequence_commands(t_start)
        self._record_switches(previous, t_start, t_start)
        # What the Sequences read at the start is not asked again: it is what the run was given.
        self._jumped = t_start
        diagnostics, localized, _ = self._after_start_switch(t_start)
        return diagnostics, localized, ()

    def _after_start_switch(self, t_start):
        """Return the reconciled point before advancing time, for history and aborts."""
        from .operations import StepDiagnostics

        jumping = any(sequence._jump_armed and sequence.target.value == 1 for sequence in self.jumpers)
        if jumping:
            self._kept_before = t_start
        # The commands that follow at this instant are taken before any value jumps, as at a switch
        # that a step was shortened to: one of them may take the command of a jump back, or move it
        # on, and then nothing jumps, and the jumps that they set off are those of the same instant.
        pending = self._requests(t_start)
        x = self.solver._cache().iteration_value_array().copy()
        return StepDiagnostics(time=t_start, dt=0.0, x0=x, sol=None, residual=np.zeros(0),
                               elapsed_time=0.0), True, pending

    def _refresh_commands(self, cache):
        self._command_version = cache.version
        self._commands = tuple(c for c in cache.component_list if getattr(c, '_command_entries', ()))
        self._primaries = tuple(c for c in cache.component_list if getattr(c, '_has_primary_sequence', False)
                                and getattr(c, 'target', None) is not None)
        self._starts = tuple((c, start) for c in self._commands for start in c._command_start_times())
        self._pending_sensor_commands = any(entry.condition_terms and not entry.is_active
                                            for c in self._commands for entry in c._command_entries)

    @staticmethod
    def _target_changed(before, after):
        try:
            return not np.allclose(before, after, rtol=1e-12, atol=1e-12, equal_nan=True)
        except (TypeError, ValueError):
            return not np.array_equal(before, after)

    def run_step(self, t_new, dt, settings, state_settings, sampled=(), guess=None):
        """Integrate the left limit, then resolve accepted boundary commands.

        ``guess`` is the unknowns to start the step from, where they are known.
        """
        cache = self.solver._cache()
        if self._command_version != cache.version:
            self._refresh_commands(cache)
        t_start = float(self.solver.network.time.value)
        began = self.left if self.left is not None and self.left[0] == t_start else None
        worked = False
        commands = self._commands
        boundary = tuple(dict.fromkeys(c for c, start in self._starts
                         if start > t_start + self._time_resolution(start, t_start)
                         and abs(start-t_new) <= self._time_resolution(start, t_new)))
        pending_sensors = self._pending_sensor_commands
        _sample_due = any(c._sample_due(t_new) for c in sampled)
        start_x = cache.iteration_value_array().copy() if _sample_due else None
        checkpoint = (OperatingCheckpoint(self.solver.network, cache, capture_signature=False)
                      if self.sequences or boundary or pending_sensors or _sample_due else None)
        record_count = len(self.records)
        prior_right_limits = self._right_limits.copy()
        sensor_count = len(self.solver.network.sensor_event_list)
        stored = self._stored_rates() if checkpoint is not None else None
        try:
            for component in boundary:
                component._command_left_boundary = t_new
            try:
                diagnostics, localized, pending_switches = self._run_event_step(
                    t_new, dt, settings, state_settings,
                    checkpoint=None if boundary else checkpoint, guess=guess,
                )
            finally:
                for component in boundary:
                    component._command_left_boundary = None

            t = diagnostics.time
            cache = self.solver._cache()
            due = tuple(c for c in sampled if c._sample_due(t))
            # Whether the network is as a step left it, with no rates of the point yet.
            stepped = diagnostics.dt > 0.0
            # The point before a jump is kept: it is given its rates before the Sensors look at it.
            asked = [(seq, seq._event_command, value) for seq, value in pending_switches]
            settle = stepped and self._kept_before != t and bool(self._jumping(asked))
            settled = settle and self._settle_before(
                cache, t, settings, state_settings, self.consistency.references(cache), asked)
            at_boundary = bool(boundary and abs(t-t_new) <= self._time_resolution(t, t_new))
            step_events, looked = self._look(
                cache, t, settings, state_settings,
                stepped and not settled and bool(pending_switches or due or at_boundary), not at_boundary)
            events = list(step_events)
            switched = []
            for _ in range(32):
                activate = bool(events and self._pending_sensor_commands)
                if events:
                    self.solver.network._activate_sequence_conditions(events)
                    self._refresh_commands(cache)
                    self.solver.step_solver.invalidate_equation_scales()
                if not (at_boundary or activate or due or pending_switches):
                    break

                references = self.consistency.references(cache)
                targets = {id(entry.target): entry.target for c in commands for entry in c._command_entries}
                # Every command that is in force from here on, as compiled code compares them: a
                # controller that runs once a step has its new command at this point too.
                targets.update({id(c.target): c.target for c in self._primaries})
                targets.update({id(c.target): c.target for c in due})
                before = {key: cache._snapshot_value(state.value) if state.is_assigned else None
                          for key, state in targets.items()}
                alone = bool(due) and not (at_boundary or activate or pending_switches or localized)
                # The model as the step left it, before the commands change; see ``_stands``.
                seen = self._seen(t, state_settings) if alone else None
                previous = [(seq, seq._event_command, value) for seq, value in pending_switches]
                switched.extend(seq for seq, _, _ in previous)
                follow = self._jumps_follow(previous, t, (lambda asked: self._settle_before(
                    cache, t, settings, state_settings, references, asked)) if stepped and not settle else None)
                # A law that is due here reads the point before the jump as it is kept.
                pending = [(c, c._prepare_sample(t)) for c in due]
                for seq, _, value in previous:
                    seq._accept_event(value)
                for c, prepared in pending:
                    if prepared is not None:
                        c._accept_sample(*prepared)
                if pending:
                    # A law may give anything of the model another value, as a valve that fails does.
                    from fullflow.Engine import runtime
                    runtime.laws_ran(cache, [c for c, prepared in pending if prepared is not None])
                cache.apply_sequence_commands(t)
                changed = bool(previous) or any(
                    self._target_changed(before[key], state.value if state.is_assigned else None)
                    for key, state in targets.items()
                )
                if not changed:
                    for c in commands:
                        for entry in c._command_entries:
                            entry.commit()
                    if looked:
                        # The point stays as the step left it: that is the result, and what the Sensors go by.
                        looked = False
                        events = self.solver.network._check_sensor_conditions(t)
                        step_events.extend(events)
                        if events:
                            at_boundary, due, pending_switches = False, (), ()
                            continue
                    break

                acted = [*due, *(sequence for sequence, _ in pending_switches)]
                localized = True
                at_boundary = False
                due = ()
                looked = False
                if follow:
                    # Values jump at this instant: it is solved once they have, and the Sensors
                    # look at it then; see ``_jumps_follow``.
                    self._jumps_wait = t
                    events = []
                elif seen is not None and self._stands(t, state_settings, seen, began, {
                        key for key, state in targets.items()
                        if self._target_changed(before[key], state.value if state.is_assigned else None)
                } - {id(c.target) for c in acted}):
                    # A sample that moves nothing goes straight on, with the rates that the step left.
                    events = self.solver.network._check_sensor_conditions(t)
                    step_events.extend(events)
                else:
                    worked = True
                    last = self._known_rates()
                    self.consistency.solve(cache, t, settings, state_settings, references)
                    if not (alone and self._onward(t, acted, state_settings, last, lambda: self.consistency.solve(
                            cache, t, settings, state_settings, references, again=True))):
                        self._probe_rates(t, settings, state_settings, references, acted, last, tried=alone)
                    events = self.solver.network._check_sensor_conditions(t)
                    step_events.extend(events)
                    stepped = False
                self._record_switches(previous, t, t)
                pending_switches = self._requests(t)
            else:
                raise TransientStepError(_switching_for_ever(switched))
            # The rates that the next step begins with: those that this one left, or those worked out after it.
            taken = self.solver.step_solver._accepted_step_dt
            self.left = (t, 2 if worked or localized and not due else 1, taken or 0.0, self._known_rates())
            return diagnostics, localized, step_events
        except Exception:
            self._taken_before = self._jumps_wait = None
            if not self._jumps_made:
                # No value has jumped at the instant yet: its jumps are worked out again where it is come to again.
                self._jumps_at, self._jump_values = None, {}
            if checkpoint is not None:
                del self.records[record_count:]
                self._right_limits = prior_right_limits
                del self.solver.network.sensor_event_list[sensor_count:]
                self._restore(checkpoint)
                if stored is not None:
                    # Where the step was accepted and what followed at its point failed, the
                    # start has the rates and the differences it had, not those of that point.
                    context, kept = stored
                    context.history, context.known, context.hold = kept
                self._refresh_commands(self.solver._cache())
            raise

    def _run_event_step(self, t_new, dt, settings, state_settings, checkpoint=None,
                        guess=None):
        if not self.sequences:
            return self._step(
                t_new=t_new, dt=dt,
                least_squares_settings=settings, state_settings=state_settings, trial_guess=guess,
            ), False, ()

        cache = self.solver._cache()
        original = checkpoint or OperatingCheckpoint(self.solver.network, cache, capture_signature=False)
        initial_record_count = len(self.records)
        prior_right_limits = self._right_limits.copy()
        t_start = original.time
        if self.accurate is not None:
            # The commands in force hold until the step that was planned ends, also past this one
            # where it was cut short before a switch, and past each step that looks for it; see
            # ``Control._inside``.
            self.accurate.control.holds = t_new if self.holds is None else max(self.holds, t_new)
        # Commands that were set from the values after the jump at a start are not set back
        # from the values the run was given there; see ``_switch_at_start``.
        jumped = self._jumped is not None and self._jumped == t_start
        try:
            # An already-due switch is a zero-time mode change, not a transient step.
            if not jumped and self._requests(t_start):
                if not self._apply_boundary_switches(
                    original, t_start, t_start, settings, state_settings,
                ):
                    raise TransientStepError(
                        f'Sequence command changed during the boundary check at t={t_start:.9g}.'
                    )
                return self._after_start_switch(t_start)

            start_x = cache.iteration_value_array()
            start_guards = self._guards()
            start_report = self.accurate.control.report() if self.accurate is not None else None
            start_peaks = self.accurate.control.peaks if self.accurate is not None else None
            diagnostics = self._step(
                t_new=t_new, dt=dt, least_squares_settings=settings,
                state_settings=state_settings, commit=False, trial_guess=guess,
            )
            shown = self._requests(t_new)
            if not shown:
                self._accept()
                return diagnostics, False, ()
            end_guards = self._guards()
            end_x = cache.iteration_value_array()
            prior_jacobian = self.solver.step_solver.event_jacobian_seed()
            # A step of a chosen accuracy is kept as it showed the switch; see ``AccurateSteps.keep_trial``.
            kept = self.accurate.keep_trial(diagnostics) if self.accurate is not None else None
            # What each trial of the search begins with, and the end of the shortest one so far; see
            # ``Control.learned``.
            learned = self.accurate.control.learned(start_report, start_peaks) if self.accurate is not None else None
            shortest_trial = math.inf
            self._restore(original)
            low_x, high_x = start_x, end_x
            tolerance = max(1e-10, abs(dt) * 1e-6)
            if self.jumpers and self.accurate is not None:
                # A value that jumps carries the error of the instant on: it is located as closely as
                # the steps are followed.
                tolerance = max(self._time_resolution(t_start, t_new),
                                abs(dt) * min(1e-6, self.accurate.control.accuracy))
            boundary_resolution = self._time_resolution(t_start, t_new)
            # Probe the right limit at the frozen accepted plant state first.
            # A known-time setpoint jump must not enter the integration search.
            boundary_time = min(t_new, t_start + boundary_resolution)
            if not jumped and boundary_time > t_start and self._apply_boundary_switches(
                original, t_start, boundary_time, settings, state_settings,
            ):
                if self.accurate is not None:
                    # The switch is taken where the step began: so are the sizes of the run.
                    self.accurate.control.peaks = start_peaks
                return self._after_start_switch(t_start)
            # The same trial steps, solved in the compiled buffers while they can be.
            trials = self._event_trials(t_start, t_new, settings)
            # From a start that was not made consistent, its values jump in the first step. A
            # switch that a short step shows as a long one does, from values that moved in it as
            # far as in the long one, came with that jump: where a shorter step cannot be solved,
            # it is taken at the start; see ``_came_with_jump``.
            unsettled = self.unsettled is not None and self.unsettled == t_start
            at_start = False
            # No step shorter than ``least`` is taken to a switch or left after one: a switch in
            # the last of the step is taken at its end, one right after its start that much later.
            least = first = self.shortest
            if self.jumpers and self.accurate is not None:
                # Where values jump, one right after the start is found to ``tolerance`` too, by
                # shorter steps as far as they can be solved over.
                first = min(least, tolerance)
            search = SwitchSearch(self, t_start, t_new, start_guards, end_guards, tolerance, least, first,
                                  self.accurate is not None)
            while (candidate_time := search.next()) is not None:
                low, high = search.low, search.high
                self.probes += 1
                if self.accurate is not None:
                    self.accurate.control.stages.again()
                fraction = (candidate_time - low) / (high - low)
                guess = low_x + fraction * (high_x - low_x)
                found = trials(candidate_time, guess) if trials is not None else None
                if found is not None:
                    guards, candidate_x = found
                    requested = self._requests_from(candidate_time, guards)
                else:
                    trials = None
                    self._restore(original)
                    # From a start that was not made consistent, Newton tries such a step first:
                    # where it cannot, and the switch came with the jump, it is taken at the start.
                    jump = unsettled and low == t_start and self._came_with_jump(
                        shown, start_guards, search.high_guards, end_guards, t_start, high, t_new)
                    trial = None
                    for general in ((False, True) if jump and self.accurate is None else (True,)):
                        self._restore(original)
                        if learned is not None:
                            self.accurate.control.set_state(learned)
                        try:
                            trial = self._step(
                                t_new=candidate_time, dt=candidate_time-t_start,
                                least_squares_settings=settings,
                                state_settings=state_settings, commit=False,
                                trial_guess=guess,
                                event_jacobian_seed=prior_jacobian,
                                **({} if general else {"general": False}),
                            )
                            break
                        except TransientStepError:
                            if jump:
                                at_start = True
                                break
                            if candidate_time - t_start >= least:
                                raise
                    if trial is None:
                        # Too short to be solved over: the switch is taken where it was found.
                        self._restore(original)
                        break
                    prior_jacobian = self.solver.step_solver.event_jacobian_seed()
                    guards = self._guards()
                    candidate_x = cache.iteration_value_array()
                    requested = self._requests(candidate_time)
                    if requested and self.accurate is not None:
                        kept = self.accurate.keep_trial(trial)
                    if learned is not None and candidate_time < shortest_trial:
                        shortest_trial, learned = candidate_time, self.accurate.control.learned(start_report, start_peaks)
                search.found(candidate_time, guards, bool(requested))
                if requested:
                    high_x = candidate_x
                    if unsettled:
                        shown = requested
                else:
                    low_x = candidate_x
            high = search.high
            if self.accurate is not None:
                # The sizes of the run where the step began: those of the point that is kept follow with it.
                self.accurate.control.peaks = start_peaks

            if at_start:
                self._restore(original)
                return self._switch_at_start(shown, t_start)

            # A jump in external time-dependent commands can be bracketed right
            # beside an accepted step. Confirm it with frozen plant states before
            # treating it as a zero-duration event.
            if not jumped and high - t_start <= boundary_resolution and self._apply_boundary_switches(
                original, t_start, high, settings, state_settings,
            ):
                return self._after_start_switch(t_start)

            self._restore(original)
            if kept is not None:
                diagnostics = self.accurate.use_trial(kept)
            else:
                diagnostics = self._step(
                    t_new=high, dt=high-t_start,
                    least_squares_settings=settings,
                    state_settings=state_settings, commit=False,
                    trial_guess=high_x,
                    event_jacobian_seed=prior_jacobian,
                )
            switches = self._requests(high)
            if not switches:
                raise TransientStepError(f'Could not reproduce Sequence switch at t={high:.9g}.')
            self._accept()
            return diagnostics, True, switches
        except Exception:
            del self.records[initial_record_count:]
            self._right_limits = prior_right_limits
            self._restore(original)
            raise
        finally:
            if self.accurate is not None:
                self.accurate.control.holds = None
