"""Taylor coefficients of opaque evaluations along a known trajectory."""

from __future__ import annotations

import numpy as np

from fullflow.Exceptions import DerivativeError


_EPS = np.finfo(float).eps
_FORWARD = np.array([0.25, 0.5, 0.75, 1.0])


class _Unreadable(Exception):
    pass


def _extrapolation_weights(nodes):
    """Weights that extrapolate samples at ``nodes`` to zero."""
    nodes = np.asarray(nodes, dtype=float)
    weights = np.ones(len(nodes))
    for i in range(len(nodes)):
        for j in range(len(nodes)):
            if i != j:
                weights[i] *= nodes[j] / (nodes[j] - nodes[i])
    return weights


def curve_coefficient(read, known, order, radius, demanded, accepted, magnitude=None):
    """Return the next Taylor coefficient of ``read(t)`` given all lower ones.

    Central samples with Richardson extrapolation resolve smooth quantities.
    At a kink or jump, samples on one side select the branch entered as time
    increases. Quantities that are not ``demanded`` use the same samples and are
    returned as NaN when those do not resolve them. ``accepted`` remembers errors
    that smaller steps could not reduce. ``magnitude`` is the scale of each
    element's quantity, by default its own value.
    """
    from .coupled import RatesChanged

    center = known[0]
    if not len(center):
        return center
    if magnitude is None:
        magnitude = np.abs(center)

    def remainder(step):
        try:
            values, actual = read(step)
        except RatesChanged:
            raise
        except Exception as error:
            raise _Unreadable(str(error)) from error
        for k, coefficient in enumerate(known):
            values = values - coefficient * actual ** k
        return values / actual ** order, actual

    ratios = (1.0, 0.5) if order <= 2 else (1.0, 0.75, 0.5)
    reach = _EPS ** (1.0 / (order + 2 * len(ratios)))
    result = np.full(len(center), np.nan)
    best = np.full(len(center), np.inf)
    broken = np.zeros(len(center), dtype=bool)
    allowed = accepted.get(order)
    if allowed is None or len(allowed) != len(center):
        allowed = accepted[order] = np.zeros(len(center))
    # Successive points of one trajectory usually need similar steps.
    start = accepted.get(('start', order), 0)
    flagged = np.zeros(len(center), dtype=bool)
    tolerance = np.full(len(center), np.inf)
    inaccurate = np.ones(len(center), dtype=bool)
    floor = np.maximum(1e-8 * magnitude / radius ** order, 1e-300)
    failure = None
    resolved = start
    for attempt in range(start, start + 5):
        size = reach * radius * 0.125 ** attempt
        try:
            pairs = []
            for ratio in ratios:
                plus, positive = remainder(size * ratio)
                minus, negative = remainder(-size * ratio)
                pairs.append((0.5 * (plus + minus), 0.5 * (plus - minus), 0.5 * (positive - negative)))
        except _Unreadable as error:
            failure = error
            continue
        steps = np.array([pair[2] for pair in pairs])
        estimate = _combine(_extrapolation_weights(steps ** 2), [pair[0] for pair in pairs])
        error = np.abs(pairs[0][0] - pairs[-1][0])
        # One-sided limits differ when the odd part does not decrease with the step.
        wide, narrow = np.abs(pairs[0][1]), np.abs(pairs[-1][1])
        kinked = (narrow > 0.75 * wide) & (narrow > 5.0 * error) & (narrow > 1e-6 * np.abs(estimate))
        kinked &= narrow * steps[-1] ** order > 1e-13 * magnitude
        jumped = (narrow > 1.5 * wide) & (narrow * steps[-1] ** order > 1e-7 * magnitude)
        # A kink farther away than the step no longer affects smaller steps.
        flagged = kinked | jumped
        improved = ~(error >= best) & ~flagged
        result[improved] = estimate[improved]
        best[improved] = error[improved]
        noise = 64.0 * _EPS * magnitude / steps[-1] ** order
        # Coefficients that vanish are resolved relative to the quantity's own scale.
        tolerance = np.maximum(np.maximum(1e-4 * np.abs(result), noise), floor)
        inaccurate = best > tolerance
        unfinished = (inaccurate | flagged) & demanded & (best > allowed * magnitude)
        if not np.any(unfinished):
            resolved = attempt
            break
        shrinking = flagged & demanded & (attempt - start < 2)
        if attempt > start and not np.any(improved & unfinished) and not np.any(shrinking):
            stuck = unfinished & ~flagged
            allowed[stuck] = 4.0 * best[stuck] / np.maximum(magnitude[stuck], 1e-300)
            break
    finished = demanded & ~flagged & np.isfinite(best)
    if resolved == start and start and np.all(best[finished] <= tolerance[finished] / 256.0):
        resolved -= 1
    # Steps limited by noise rather than truncation are not remembered.
    accepted[('start', order)] = min(resolved, 6)
    broken = flagged.copy()
    result[(broken | inaccurate if failure is None else ~demanded) & ~demanded] = np.nan
    broken &= demanded
    if np.all(np.isnan(result[demanded])) and not np.all(np.isnan(center[demanded])):
        broken[:] = demanded
    # Errors that one-sided samples could not reduce are accepted again until the element resolves.
    sided = accepted.get(('one-sided', order))
    if sided is None or len(sided) != len(center):
        sided = accepted[('one-sided', order)] = np.zeros(len(center))
    sided[finished & ~inaccurate] = 0.0
    if np.any(broken):
        best = _one_sided(remainder, broken, result, order, reach * radius * 0.125 ** start, failure,
                          np.maximum(floor, sided * magnitude))
        unresolved = broken & (best > np.maximum(1e-4 * np.abs(result), floor))
        sided[unresolved] = 4.0 * best[unresolved] / np.maximum(magnitude[unresolved], 1e-300)
    return result


def _combine(weights, samples):
    return sum(weight * sample for weight, sample in zip(weights, samples))


def _one_sided(remainder, selected, result, order, size, failure, floor):
    """Use samples after the operating point, or before it if only they connect to it."""
    best = np.full(len(result), np.inf)
    for scale in (1.0, 0.1, 0.01):
        for sign in (1.0, -1.0):
            try:
                samples = [remainder(sign * scale * size * ratio) for ratio in _FORWARD]
            except _Unreadable as error:
                failure = error
                continue
            steps = [step for _, step in samples]
            values = [value for value, _ in samples]
            estimate = _combine(_extrapolation_weights(steps), values)
            error = np.abs(estimate - _combine(_extrapolation_weights(steps[1:]), values[1:]))
            improved = selected & (error < 0.1 * best)
            result[improved] = estimate[improved]
            best[improved] = error[improved]
            if not np.any(selected & (best > np.maximum(1e-4 * np.abs(result), floor))):
                return best
    if np.any(np.isinf(best[selected])):
        raise DerivativeError(f'The network could not be evaluated near the operating point: {failure}') from failure
    return best


def forward_coefficient(read, order, radius):
    """Return a coefficient of outputs that advance from their own accepted value."""
    from .coupled import RatesChanged

    if order > 1:
        raise DerivativeError(
            'Component outputs that depend on their own previous value provide only first derivatives.'
        )
    failure = None
    for scale in (1.0, 0.1, 0.01):
        size = _EPS ** (1.0 / (1 + len(_FORWARD))) * radius * scale
        try:
            samples = np.array([read(size * ratio)[0] for ratio in _FORWARD])
        except RatesChanged:
            raise
        except Exception as error:
            failure = error
            continue
        powers = np.vander(_FORWARD, increasing=True)
        return np.linalg.solve(powers, samples - samples[0])[order] / size ** order + (samples[0] if order == 0 else 0.0)
    raise DerivativeError(f'The network could not be evaluated near the operating point: {failure}') from failure


def directional_derivative(read, center, size, one_sided=False):
    """Return a central directional derivative, or a one-sided one at a domain edge."""
    from .coupled import RatesChanged

    failure = None
    for scale in (1.0, 0.01):
        step = size * scale
        samples = []
        for sign in (1.0, -1.0):
            try:
                samples.append((sign * step, read(sign * step)))
            except RatesChanged:
                raise
            except Exception as error:
                failure = error
            if one_sided and samples:
                break
        if len(samples) == 2:
            return (samples[0][1] - samples[1][1]) / (2.0 * step)
        if samples:
            return (samples[0][1] - (center() if callable(center) else center)) / samples[0][0]
    raise DerivativeError(f'The network could not be evaluated near the operating point: {failure}') from failure
