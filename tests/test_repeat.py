"""A solve repeated from a restored snapshot gives exactly the first answer."""

import numpy as np

from fullflow import Transient

import models


def flatten(value, name="", out=None):
    out = {} if out is None else out
    if isinstance(value, dict):
        for key, item in value.items():
            if key not in {"solver", "metadata", "events"}:
                flatten(item, f"{name}/{key}", out)
        return out
    try:
        out[name] = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        pass
    return out


def assert_same(first, second):
    a, b = flatten(first), flatten(second)
    assert a.keys() == b.keys()
    for key in a:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)


def test_repeat_after_restore():
    network, h1, h2 = models.coupled_tanks()
    solver = Transient(network)
    start = network.snapshot()
    first = solver.solve(dt=0.1, t_final=2.0)
    network.restore(start)
    second = solver.solve(dt=0.1, t_final=2.0)
    assert_same(first, second)


def test_two_solvers_on_one_network():
    network, x = models.decay()
    start = network.snapshot()
    first = Transient(network).solve(dt=0.1, t_final=1.0)
    network.restore(start)
    second = Transient(network).solve(dt=0.1, t_final=1.0)
    assert_same(first, second)


def test_two_networks_in_turn():
    a, xa = models.decay(x0=1.0)
    b, xb = models.decay(x0=5.0)
    ra = Transient(a).solve(dt=0.1, t_final=1.0)
    rb = Transient(b).solve(dt=0.1, t_final=1.0)
    np.testing.assert_allclose(np.asarray(rb["tracked"]["x"]["values"]), 5.0 * np.asarray(ra["tracked"]["x"]["values"]), rtol=1e-9)


def test_continue_a_solve():
    network, x = models.decay(x0=1.0, rate=1.0)
    solver = Transient(network)
    solver.solve(dt=0.1, t_final=0.5)
    solver.solve(dt=0.1, t_final=1.0)
    np.testing.assert_allclose(x.value, 1.0 / 1.1 ** 10, rtol=1e-8)
