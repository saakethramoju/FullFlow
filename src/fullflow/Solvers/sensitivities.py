"""Scaled sensitivity solves and local numerical derivatives."""
import warnings
from functools import lru_cache

import numpy as np
from scipy.linalg import LinAlgWarning, lu_factor, lu_solve, qr, solve_triangular


class SensitivityError(ValueError):
    pass


class SensitivityFactor:
    def __init__(self, matrix):
        matrix = np.asarray(matrix, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] < matrix.shape[1] or not np.all(np.isfinite(matrix)):
            raise SensitivityError('A finite, sufficiently determined sensitivity system is required.')
        self.rows, self.size = matrix.shape
        if not self.size:
            self.condition = 1.0
            return
        self.row = np.maximum(np.max(np.abs(matrix), axis=1), 1e-30)
        scaled = matrix / self.row[:, None]
        self.col = np.maximum(np.max(np.abs(scaled), axis=0), 1e-30)
        scaled /= self.col[None, :]
        self.condition = float(np.linalg.cond(scaled))
        if not np.isfinite(self.condition) or self.condition > 1e12:
            raise SensitivityError('The state transformation or algebraic balances are singular or ill-conditioned.')
        with warnings.catch_warnings():
            warnings.simplefilter('error', LinAlgWarning)
            try:
                if self.rows == self.size:
                    self.factor = lu_factor(scaled, check_finite=True)
                else:
                    self.factor = qr(scaled, mode='economic', check_finite=True)
                    self.scaled = scaled
            except (ValueError, np.linalg.LinAlgError, LinAlgWarning) as error:
                raise SensitivityError(f'Sensitivity system could not be factored: {error}') from error

    def solve(self, right):
        right = np.asarray(right, dtype=float)
        if right.ndim != 2 or right.shape[0] != self.rows or not np.all(np.isfinite(right)):
            raise SensitivityError('A finite sensitivity right-hand side is required.')
        if not self.size:
            if np.any(right != 0.):
                raise SensitivityError('Sensitivity equations are inconsistent.')
            return np.empty((0, right.shape[1]))
        scaled_right = right / self.row[:, None]
        if self.rows == self.size:
            scaled_solution = lu_solve(self.factor, scaled_right, check_finite=True)
        else:
            q, r = self.factor
            scaled_solution = solve_triangular(r, q.T @ scaled_right, check_finite=True)
            error = self.scaled @ scaled_solution - scaled_right
            scale = np.maximum(1., np.max(np.abs(scaled_right), axis=0))
            if np.any(np.max(np.abs(error), axis=0) > 1e-7*scale):
                raise SensitivityError('Sensitivity equations are inconsistent.')
        result = scaled_solution / self.col[:, None]
        if not np.all(np.isfinite(result)):
            raise SensitivityError('Sensitivity solution is non-finite.')
        return result


def solve_sensitivities(matrix, right):
    factor = SensitivityFactor(matrix)
    return factor.solve(right), factor.condition


def local_difference(sample, base, step, side=0):
    if step <= 0 or not np.isfinite(step):
        raise SensitivityError('No valid local perturbation.')
    if side:
        h = side * step
        result = (4*(sample(h/2)-base)-(sample(h)-base))/h
    else:
        result = (sample(step)-sample(-step))/(2*step)
    if not np.all(np.isfinite(result)):
        raise SensitivityError('Local sensitivity is non-finite.')
    return result


@lru_cache(maxsize=64)
def _coefficient_basis(order, side):
    from numpy.polynomial.chebyshev import chebvander
    from numpy.polynomial import Polynomial, Chebyshev
    degree = order + 6
    if degree % 2:
        degree += 1
    nodes = np.cos(np.pi * np.arange(degree+1)/degree)
    nodes[degree//2] = 0.
    if side:
        nodes = side*(nodes+1)/2
    matrix = chebvander(nodes if not side else 2*side*nodes-1, degree)
    conversion = np.zeros((order+1, degree+1))
    for j in range(degree+1):
        poly = Chebyshev.basis(j).convert(kind=Polynomial)
        if side:
            poly = poly(Polynomial([-1., 2.*side]))
        conversion[:min(order+1, len(poly.coef)), j] = poly.coef[:order+1]
    for array in (nodes, matrix, conversion):
        array.setflags(write=False)
    return nodes, matrix, conversion


def coefficient_samples(order, sample, step, side=0):
    """Recover local Taylor coefficients on scaled interpolation nodes."""
    nodes, matrix, conversion = _coefficient_basis(order, side)
    base = np.asarray(sample(0.), dtype=float)
    values = np.stack([np.asarray(sample(float(z*step)), dtype=float)-base if z != 0 else np.zeros_like(base) for z in nodes])
    shape = base.shape
    coefficients = np.linalg.solve(matrix, values.reshape(len(nodes), -1))
    result = (conversion @ coefficients).reshape((order+1, *shape))
    result[0] = base
    for j in range(1, order+1):
        result[j] /= step**j
    if not np.all(np.isfinite(result)):
        raise SensitivityError('Local Taylor coefficients are non-finite.')
    return result
