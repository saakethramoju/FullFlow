"""Linearization of equations that read the rates of changing quantities.

Let ``q`` be the quantities whose ``.derivative`` the equations read, other
than integrated States and constants, and ``r`` their rates. Each evaluation
receives ``r`` as values, so with the algebraic unknowns eliminated

    xdot = f(x, u, t, r),   y = g(x, u, t, r),   q = Q(x, u, t, r),

and along any trajectory ``r = Q_x xdot + Q_u udot + Q_t + Q_r rdot``. The
operating-point rates solve that relation with ``udot = 0``. Perturbing it,

    dr = Q_x dxdot + Q_r drdot + H_x dx + H_u du + H_r dr,

where ``H`` is the derivative of ``Q_x xdot0 + Q_t + Q_r rdot0`` along the
operating trajectory. Rates that ``Q`` itself depends on (``Q_r != 0``) become
additional states of the linear model.
"""

from __future__ import annotations

import numpy as np

from .solver import LinearizationError, _column, _solve, _step

# Relative size below which a coupling is treated as roundoff.
_NEGLIGIBLE = 1e-7
# Largest accepted condition number of the scaled rate system.
_RATE_CONDITION = 1e10
_PATH_FRACTION = 1e-3


class _Free:
    """Unbounded finite-difference variable with a label."""

    lower_bound = -np.inf
    upper_bound = np.inf

    def __init__(self, label):
        self.label = label


class RateProblem:
    """Evaluations and partial derivatives with supplied rates and time."""

    def __init__(self, evaluate, sizes, variables, inputs, time, transient):
        self.evaluate = evaluate
        self.n, self.k, self.ny, self.nq = sizes
        self.variables = variables
        self.inputs = inputs
        self.t0 = time
        self.transient = transient
        n, k, ny = self.n, self.k, self.ny
        self.X = slice(0, n)
        self.F = slice(n, 2 * n)
        self.G = slice(2 * n, 2 * n + k)
        self.Y = slice(2 * n + k, 2 * n + k + ny)
        self.Q = slice(2 * n + k + ny, 2 * n + k + ny + self.nq)

    def sample(self, w, u, r, t=None):
        return self.evaluate(w, u, r, self.t0 if t is None else t)

    def columns(self, w, u, r, t, which, checked=True, steps=None, indices=None):
        """Raw derivative columns of ``which`` ('w', 'u' or 'r') at a point."""
        values = {"w": w, "u": u, "r": r}[which]
        labels = {"w": self.variables, "u": self.inputs}.get(which)
        result = []
        for position, i in enumerate(range(len(values)) if indices is None else indices):
            value = values[i]
            def evaluate(v, i=i):
                trial = values.copy()
                trial[i] = v
                args = {"w": w, "u": u, "r": r}
                args[which] = trial
                return self.sample(args["w"], args["u"], args["r"], t)

            state = labels[i] if labels is not None else _Free(f"rate {i}")
            step = None if steps is None else steps[position]
            if checked:
                result.append(_column(evaluate, value, state, step=step))
            else:
                h = _step(value, state) if step is None else step
                result.append((evaluate(value + h) - evaluate(value - h)) / (2 * h))
        if not result:
            return np.zeros((2 * self.n + self.k + self.ny + self.nq, 0))
        return np.column_stack(result)

    def time_column(self, w, u, r, base, step):
        """Forward difference in time: the side on which a transient continues."""
        last = None
        for _ in range(40):
            try:
                half = self.sample(w, u, r, self.t0 + 0.5 * step)
                full = self.sample(w, u, r, self.t0 + step)
                double = self.sample(w, u, r, self.t0 + 2 * step)
                coarse = (-3 * base + 4 * full - double) / (2 * step)
                fine = (-3 * base + 4 * half - full) / step
                error = np.abs(coarse - fine)
                scale = np.maximum(np.maximum(np.abs(coarse), np.abs(fine)), 1e-8)
                roundoff = 1e3 * np.finfo(float).eps * np.maximum(np.abs(base), np.abs(double)) / step
                if np.any(error > 5e-3 * scale + roundoff):
                    raise LinearizationError("Time derivatives are not consistent at this operating point.")
                return fine
            except Exception as error:
                last = error
                step *= 0.5
        raise LinearizationError(
            "The rates of time-driven quantities could not be calculated consistently at "
            f"t={self.t0:.9g}: {last}") from last


def _reduce(J, P, columns):
    """Eliminate the algebraic unknowns: reduced partials of F, Y and Q rows.

    ``J['w']`` holds the raw columns of the solve variables; ``columns`` names the
    other raw column blocks to reduce. Returns the reduced blocks, the solve
    sensitivities (``dw``) and the condition number.
    """
    W = J["w"]
    system = np.vstack((W[P.X], W[P.G]))
    if system.shape[0] != system.shape[1]:
        raise LinearizationError("The physical states and algebraic balances do not form a square system.")
    blocks = [np.vstack((np.eye(P.n), np.zeros((P.k, P.n))))]
    for name in columns:
        blocks.append(-np.vstack((J[name][P.X], J[name][P.G])))
    widths = [b.shape[1] for b in blocks]
    solution, condition = _solve(system, np.hstack(blocks))
    dw = {}
    start = 0
    for name, width in zip(("x",) + tuple(columns), widths):
        dw[name] = solution[:, start:start + width]
        start += width
    reduced = {}
    for row in ("F", "Y", "Q"):
        rows = getattr(P, row)
        reduced[row, "x"] = W[rows] @ dw["x"]
        for name in columns:
            reduced[row, name] = J[name][rows] + W[rows] @ dw[name]
    return reduced, dw, condition


def _scales(P, J, base, w, u):
    """Typical magnitudes of states, rates of states, outputs and quantities."""
    sw = np.maximum(np.abs(w), 1e-3)
    su = np.maximum(np.abs(u), 1e-3)
    W, U = J["w"], J["u"]
    sx = np.maximum(np.abs(base[P.X]), np.abs(W[P.X]) @ sw)
    sq = np.maximum(np.abs(base[P.Q]), np.abs(W[P.Q]) @ sw + np.abs(U[P.Q]) @ su)
    sy = np.maximum(np.abs(base[P.Y]), np.abs(W[P.Y]) @ sw + np.abs(U[P.Y]) @ su)
    return sw, su, _positive(sx), _positive(sq), _positive(sy)


def _positive(scale):
    """Zero scales fall back to 1e-3, the scale finite-difference steps use for zero values."""
    return np.where(scale > 0, scale, 1e-3)


class RateLinearization:
    """Linear model of equations that read rates of changing quantities."""

    def __init__(self, problem, w0, u0, r0, labels, row_check):
        self.P = problem
        self.u = np.asarray(u0, dtype=float)
        self.w = np.asarray(w0, dtype=float).copy()
        self.r = np.asarray(r0, dtype=float).copy()
        self.labels = labels
        self.row_check = row_check

    def _jacobian(self, w, r, base, t=None, checked=True, steps=None):
        P = self.P
        t = P.t0 if t is None else t
        J = {
            "w": P.columns(w, self.u, r, t, "w", checked, None if steps is None else steps["w"]),
            "u": P.columns(w, self.u, r, t, "u", checked, None if steps is None else steps["u"]),
        }
        if steps is not None and len(self.S):
            J["r"] = P.columns(w, self.u, r, t, "r", checked, steps["r"], self.S)
        return J

    def _correct(self, w, r, x_target, t, inverse):
        """Re-solve the solve variables for the given states, rates and time."""
        P = self.P
        sw = np.maximum(np.abs(w), 1e-3)
        for _ in range(12):
            value = P.sample(w, self.u, r, t)
            residual = np.concatenate((value[P.X] - x_target, value[P.G]))
            step = inverse(residual)
            w = w - step
            if np.max(np.abs(step) / sw, initial=0.0) <= 1e-13:
                return w, P.sample(w, self.u, r, t)
        if np.max(np.abs(step) / sw, initial=0.0) > 1e-8:
            raise LinearizationError("The algebraic balances could not be re-solved near the operating point.")
        return w, P.sample(w, self.u, r, t)

    def _inverse(self, J):
        P = self.P
        W = J["w"]
        system = np.vstack((W[P.X], W[P.G]))

        def apply(vector):
            return _solve(system, np.asarray(vector, dtype=float)[:, None])[0][:, 0]
        return apply

    def run(self):
        P = self.P
        base = P.sample(self.w, self.u, self.r)
        x0 = base[P.X].copy()
        # Rates of the rates that become states (nonzero only in entries of S).
        self.rdot = np.zeros(P.nq)
        for _ in range(8):
            J = self._jacobian(self.w, self.r, base)
            self.row_check(J["w"], self.w, base)
            self.frequency = self._frequency(J)
            columns = ["u"]
            if P.transient:
                step = max((P.t0 + 1e-4 / self.frequency) - P.t0, 4 * np.spacing(P.t0))
                J["t"] = P.time_column(self.w, self.u, self.r, base, step)[:, None]
                columns.append("t")
            reduced, dw, _ = _reduce(J, P, columns)
            # Rate scale from how fast the states and time-driven quantities can move.
            sw, su, sx, sq, sy = _scales(P, J, base, self.w, self.u)
            f, Qx = base[P.F], reduced["Q", "x"]
            Qt = reduced["Q", "t"][:, 0] if P.transient else np.zeros(P.nq)
            sxdot = _positive(np.maximum(np.abs(f), np.abs(reduced["F", "x"]) @ sx))
            sr = np.maximum.reduce([np.abs(self.r), np.abs(Qx) @ sxdot, np.abs(Qt)])
            sr = np.where(sr > 0, sr, sq)
            J["r"] = P.columns(self.w, self.u, self.r, P.t0, "r", True, 1e-5 * sr)
            sq = np.maximum(sq, np.abs(J["r"][P.Q]) @ sr)
            sy = np.maximum(sy, np.abs(J["r"][P.Y]) @ sr)
            columns.insert(1, "r")
            reduced, dw, condition = _reduce(J, P, columns)
            self.J, self.reduced, self.dw, self.base = J, reduced, dw, base
            self.scales = (sw, su, sx, sq, sy, sr, sxdot)
            self._structure()
            # Operating-point rates: r = Q_x f + Q_t + Q_r rdot with inputs held.
            residual = self._operating_residual()
            if np.all(np.abs(residual) <= 1e-10 * sr[self.K]):
                break
            M = self._rate_matrix()
            step = self._solve_rates(M, np.concatenate((np.zeros(P.n), -residual)))
            step_N = step[P.n:P.n + len(self.N)]
            self.rdot[self.S] += step[P.n + len(self.N):]
            self.r[self.N] += step_N
            self.w = self.w + dw["r"][:, self.N] @ step_N
            self.w, base = self._correct(self.w, self.r, x0, P.t0, self._inverse(J))
        else:
            raise LinearizationError(
                "The rates at the operating point did not converge. The equations may not "
                "determine the rates of the quantities they read.")
        self.condition = condition
        return self._assemble(x0)

    def _structure(self):
        """Rates kept (K); of those, rates that become states (S) and the rest (N).

        Without rates of rates every rate is kept and none becomes a state.
        Otherwise only rates the dynamics or outputs use, and the rates those
        quantities depend on, are kept.
        """
        P = self.P
        sw, su, sx, sq, sy, sr, sxdot = self.scales
        red = self.reduced
        depends = np.abs(red["Q", "r"]) * sr[None, :] / sq[:, None] > 1e-6
        if not depends.any():
            self.K = self.N = np.arange(P.nq)
            self.S = np.zeros(0, dtype=int)
            return
        used = (np.any(np.abs(red["F", "r"]) * sr[None, :] / sxdot[:, None] > _NEGLIGIBLE, axis=0)
                | np.any(np.abs(red["Y", "r"]) * sr[None, :] / _positive(sy)[:, None] > _NEGLIGIBLE, axis=0))
        kept = used.copy()
        while True:
            grown = kept | np.any(depends[kept], axis=0)
            if np.array_equal(grown, kept):
                break
            kept = grown
        state = np.any(depends[kept], axis=0)
        self.K = np.flatnonzero(kept)
        self.S = np.flatnonzero(state)
        self.N = np.flatnonzero(kept & ~state)

    def _operating_residual(self):
        P = self.P
        red = self.reduced
        Qt = red["Q", "t"][:, 0] if P.transient else np.zeros(P.nq)
        rate = red["Q", "x"] @ self.base[P.F] + Qt + red["Q", "r"][:, self.S] @ self.rdot[self.S]
        return (self.r - rate)[self.K]

    def _frequency(self, J):
        """Fastest rate of the state dynamics, or 1 / max(|t0|, 1 s) without dynamics."""
        P = self.P
        reduced, _, _ = _reduce(J, P, ["u"])
        A = reduced["F", "x"]
        radius = float(np.max(np.abs(np.linalg.eigvals(A)), initial=0.0)) if A.size else 0.0
        return radius if radius > 0 else 1.0 / max(abs(P.t0), 1.0)

    def _rate_matrix(self):
        """Unknowns (dxdot, dr_N, drdot_S); rows: dynamics, then the kept rates."""
        P = self.P
        K, N, S = self.K, self.N, self.S
        f_r = self.reduced["F", "r"]
        Q = self.reduced["Q", "x"][K]
        Qr = self.reduced["Q", "r"][np.ix_(K, S)]
        identity = np.eye(P.nq)[np.ix_(K, N)]
        return np.block([
            [np.eye(P.n), -f_r[:, N], np.zeros((P.n, len(S)))],
            [-Q, identity, -Qr],
        ])

    def _solve_rates(self, M, rhs):
        rhs = np.asarray(rhs, dtype=float)
        single = rhs.ndim == 1
        if single:
            rhs = rhs[:, None]
        try:
            solution, condition = _solve(M, rhs)
        except LinearizationError:
            condition = np.inf
        if not np.isfinite(condition) or condition > _RATE_CONDITION:
            names = ", ".join(dict.fromkeys(self.labels[k] for k in self.K))
            raise LinearizationError(
                f"The equations do not determine the rates of {names} at this operating point: "
                "solving them for those rates is singular or badly conditioned. Make the "
                "quantity an integrated State, or change the equations so its rate is set "
                "explicitly.")
        return solution[:, 0] if single else solution

    def _path(self):
        """H = d/ds [Q_x, Q_u, Q_rS] along (x0 + s xdot0, t0 + s, r_S + s rdot_S), or zeros.

        Taken as the sum of a derivative along the states and rates at fixed time
        and one along time at fixed states, each with a path length suited to it.
        """
        P = self.P
        S = self.S
        nu = len(self.u)
        zero = np.zeros((P.nq, P.n + nu + len(S)))
        if not P.transient:
            return zero
        sw, su, sx, sq, sy, sr, sxdot = self.scales
        reduced = self.reduced
        f = self.base[P.F]
        rdot = self.rdot
        Qx, Qt, Qr = reduced["Q", "x"], reduced["Q", "t"][:, 0], reduced["Q", "r"]
        steps = {
            "w": [_step(v, s) for v, s in zip(self.w, P.variables)],
            "u": [_step(v, s) for v, s in zip(self.u, P.inputs)],
            "r": 1e-5 * sr[S],
        }
        scale_columns = np.concatenate((sx, su, sr[S]))
        H = zero.copy()
        phi = np.abs(Qx) @ np.abs(f) + np.abs(Qt) + np.abs(Qr[:, S]) @ np.abs(rdot[S])
        speed = max(np.max(np.abs(f) / sx, initial=0.0), np.max(np.abs(rdot[S]) / sr[S], initial=0.0))
        if speed > 0.0:
            wdot = self.dw["x"] @ f + self.dw["r"][:, S] @ rdot[S]
            H += self._directional(f, rdot, 0.0, wdot, _PATH_FRACTION / speed, steps, scale_columns, phi)
        rate = max(self.frequency, np.max((np.abs(Qt) / sq)[self.K], initial=0.0))
        H += self._directional(np.zeros(P.n), np.zeros(P.nq), 1.0, self.dw["t"][:, 0],
                               _PATH_FRACTION / rate, steps, scale_columns, phi)
        return H

    def _directional(self, xdir, rdir, tdir, wdir, sigma, steps, scale_columns, phi_scale):
        """Forward derivative of [Q_x, Q_u, Q_rS] along (x0, r, t0) + s (xdir, rdir, tdir)."""
        P = self.P
        S = self.S
        x0 = self.base[P.X]
        inverse = self._inverse(self.J)
        last = None
        # Few halvings: the path must stay long compared with the Jacobian steps,
        # or a kink at the operating point would pass as a smooth change.
        for _ in range(4):
            try:
                J = {}
                for s in (0.0, 0.5 * sigma, sigma, 2.0 * sigma):
                    t = P.t0 + s * tdir
                    r = self.r + s * rdir
                    w, value = self._correct(self.w + s * wdir, r, x0 + s * xdir, t, inverse)
                    Js = self._jacobian(w, r, value, t=t, checked=False, steps=steps)
                    red, _, _ = _reduce(Js, P, ["u", "r"] if len(S) else ["u"])
                    blocks = [red["Q", "x"], red["Q", "u"]]
                    if len(S):
                        blocks.append(red["Q", "r"])
                    J[s] = np.hstack(blocks)
                coarse = (-3 * J[0.0] + 4 * J[sigma] - J[2.0 * sigma]) / (2 * sigma)
                fine = (-3 * J[0.0] + 4 * J[0.5 * sigma] - J[sigma]) / sigma
                a, b = coarse * scale_columns, fine * scale_columns
                size = np.maximum(np.abs(a), np.abs(b))
                allowed = 5e-3 * size + 1e-6 * np.maximum(np.max(size, axis=1, initial=0.0), phi_scale)[:, None]
                if np.any((np.abs(a - b) > allowed)[self.K]):
                    raise LinearizationError("inconsistent path derivative")
                return fine
            except Exception as error:
                last = error
                sigma *= 0.5
        raise LinearizationError(
            "How the rates of the quantities read by the equations change along the operating "
            f"trajectory could not be calculated consistently: {last}") from last

    def _assemble(self, x0):
        P = self.P
        K, N, S = self.K, self.N, self.S
        red = self.reduced
        n, nu, ns = P.n, len(self.u), len(S)
        H = self._path()[K]
        Hx, Hu, Hs = H[:, :n], H[:, n:n + nu], H[:, n + nu:]
        M = self._rate_matrix()
        selected = np.eye(P.nq)[np.ix_(K, S)]
        rhs = np.vstack((
            np.hstack((red["F", "x"], red["F", "r"][:, S], red["F", "u"])),
            np.hstack((Hx, Hs - selected, Hu)),
        ))
        solution = self._solve_rates(M, rhs)
        rows_x, rows_N, rows_S = solution[:n], solution[n:n + len(N)], solution[n + len(N):]
        state, inputs = slice(0, n + ns), slice(n + ns, n + ns + nu)
        A = np.vstack((rows_x[:, state], rows_S[:, state]))
        B = np.vstack((rows_x[:, inputs], rows_S[:, inputs]))
        g_N = red["Y", "r"][:, N]
        C = np.hstack((red["Y", "x"], red["Y", "r"][:, S])) + g_N @ rows_N[:, state]
        D = red["Y", "u"] + g_N @ rows_N[:, inputs]
        self._check_input_rates(M, nu)
        return {
            "A": A, "B": B, "C": C, "D": D,
            "x0": np.concatenate((x0, self.r[S])),
            "xdot0": np.concatenate((self.base[P.F], self.rdot[S])),
            "y0": self.base[P.Y].copy(),
            "extra_states": tuple(f"{self.labels[k]}.derivative" for k in S),
            "condition": self.condition,
            "rate_condition": float(np.linalg.cond(M)),
        }

    def _check_input_rates(self, M, nu):
        """Raise when the model depends on how fast an input changes."""
        if nu == 0:
            return
        P = self.P
        K, N, S = self.K, self.N, self.S
        sw, su, sx, sq, sy, sr, sxdot = self.scales
        Qu = self.reduced["Q", "u"][K]
        if not np.any(np.abs(Qu) * su[None, :] / sq[K][:, None] > _NEGLIGIBLE):
            return
        response = self._solve_rates(M, np.vstack((np.zeros((P.n, nu)), Qu)))
        Kx = response[:P.n]
        Ks = response[P.n + len(N):]
        Ky = self.reduced["Y", "r"][:, N] @ response[P.n:P.n + len(N)]
        relative = np.vstack((np.abs(Kx) * su[None, :] / sx[:, None],
                              np.abs(Ks) * su[None, :] / sr[S][:, None],
                              np.abs(Ky) * su[None, :] * self.frequency / _positive(sy)[:, None]))
        if not np.any(relative > _NEGLIGIBLE):
            return
        _, j = np.unravel_index(np.argmax(relative), relative.shape)
        k = K[int(np.argmax(np.abs(Qu[:, j]) * su[j] / sq[K]))]
        raise LinearizationError(
            f"The model depends on how fast input {P.input_labels[j]} changes, through the rate "
            f"of {self.labels[k]}. A state-space model cannot represent that. Give the input a "
            "short first-order lag, so the quantity becomes a state that the input drives, and "
            "linearize with the lag's input instead.")
