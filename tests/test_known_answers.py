"""Backward Euler results against answers worked out by hand."""

import math

import numpy as np
import pytest

from fullflow import Transient

import models


def tracked(result, name):
    return np.asarray(result["tracked"][name]["values"], dtype=float)


def test_decay_matches_backward_euler():
    network, x = models.decay(x0=2.0, rate=3.0)
    result = Transient(network).solve(dt=0.05, t_final=1.0)
    steps = np.arange(21)
    expected = 2.0 / (1.0 + 3.0 * 0.05) ** steps
    np.testing.assert_allclose(result["time"], 0.05 * steps, atol=1e-12)
    np.testing.assert_allclose(tracked(result, "x"), expected, rtol=1e-7)


def test_decay_error_falls_with_dt_at_first_order():
    errors = []
    for dt in (0.02, 0.01, 0.005):
        network, x = models.decay(x0=1.0, rate=2.0)
        Transient(network).solve(dt=dt, t_final=1.0)
        errors.append(abs(x.value - math.exp(-2.0)))
    assert 1.8 < errors[0] / errors[1] < 2.2
    assert 1.8 < errors[1] / errors[2] < 2.2


def test_oscillator_matches_backward_euler():
    network, x, v = models.oscillator(frequency=2.0)
    result = Transient(network).solve(dt=0.01, t_final=2.0)
    expected = models.backward_euler_linear([[0.0, 1.0], [-4.0, 0.0]], [1.0, 0.0], 0.01, 200)
    np.testing.assert_allclose(tracked(result, "x"), expected[:, 0], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(tracked(result, "v"), expected[:, 1], rtol=1e-6, atol=1e-8)


def test_coupled_tanks_match_backward_euler():
    network, h1, h2 = models.coupled_tanks(a=0.7, b=0.3)
    result = Transient(network).solve(dt=0.1, t_final=5.0)
    matrix = [[-0.7, 0.7], [0.7, -1.0]]
    expected = models.backward_euler_linear(matrix, [3.0, 1.0], 0.1, 50)
    np.testing.assert_allclose(tracked(result, "h1"), expected[:, 0], rtol=1e-7)
    np.testing.assert_allclose(tracked(result, "h2"), expected[:, 1], rtol=1e-7)


def test_draining_tank_matches_backward_euler():
    network, h = models.draining_tank(h0=4.0, k=0.5)
    dt = 0.1
    result = Transient(network).solve(dt=dt, t_final=3.0)
    # Each step solves h = h_n - dt k sqrt(h), a quadratic in sqrt(h).
    expected = [4.0]
    for _ in range(30):
        s = (-dt * 0.5 + math.sqrt((dt * 0.5) ** 2 + 4.0 * expected[-1])) / 2.0
        expected.append(s * s)
    np.testing.assert_allclose(tracked(result, "height"), expected, rtol=1e-7)


def test_stiff_pair_with_algebraic_mean():
    network, x, y, mean = models.stiff_pair(fast=1000.0, slow=1.0)
    result = Transient(network).solve(dt=0.01, t_final=0.5)
    n = np.arange(51)
    fast = 1.0 / (1.0 + 10.0) ** n
    slow = 1.0 / (1.0 + 0.01) ** n
    np.testing.assert_allclose(tracked(result, "x"), fast, rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(tracked(result, "y"), slow, rtol=1e-7)
    np.testing.assert_allclose(tracked(result, "mean"), 0.5 * (fast + slow), rtol=1e-6)


def test_stored_quantity_differs_from_variable():
    network, p = models.gas_bottle(p0=2.0e6, volume=0.05, gas_constant=287.0, temperature=300.0, k=1.0e-7)
    dt = 1.0
    result = Transient(network).solve(dt=dt, t_final=20.0)
    # m = c p with c = V / (R T), so c (p - p_n) = -dt k p.
    c = 0.05 / (287.0 * 300.0)
    expected = 2.0e6 / (1.0 + dt * 1.0e-7 / c) ** np.arange(21)
    np.testing.assert_allclose(tracked(result, "pressure"), expected, rtol=1e-7)
    np.testing.assert_allclose(tracked(result, "mass"), c * expected, rtol=1e-7)


def test_conserved_mass_between_coupled_tanks():
    network, h1, h2 = models.coupled_tanks(a=0.7, b=0.0)
    result = Transient(network).solve(dt=0.1, t_final=5.0)
    total = tracked(result, "h1") + tracked(result, "h2")
    np.testing.assert_allclose(total, 4.0, rtol=1e-8)
