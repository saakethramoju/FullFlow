"""Analytic derivative acceptance cases for the public API."""
import unittest
import numpy as np
from fullflow import Balance, Component, Network, State, StateArray, Transient


class Motion(Component):
    def __init__(self, name, network, x, v):
        self.setup()

    @property
    def dynamics(self):
        return [(self.x, self.v), (self.v, -self.x)]


class Rate(Component):
    def __init__(self, name, network, x, rate):
        self.setup()

    @property
    def dynamics(self):
        return [(self.x, self.rate)]


def advance(network):
    Transient(network).solve(dt=0.01, t_final=0.1, history='summary')


class DirectRates(unittest.TestCase):
    def test_scalar_chain(self):
        n = Network('Scalar')
        x, v = State(1.0), State(0.0)
        Motion('Motion', n, x=x, v=v)
        d1 = x.derivative
        d2 = State()
        d2 <<= d1.derivative
        d3 = x.derivative.derivative.derivative
        advance(n)
        self.assertAlmostEqual(d1.value, v.value, places=8)
        self.assertAlmostEqual(d2.value, -x.value, places=8)
        self.assertAlmostEqual(d3.value, -v.value, places=7)
        self.assertAlmostEqual(n.time.derivative.value, 1.0, places=8)

    def test_group(self):
        n = Network('Group')
        x = StateArray([State(1.0), State(2.0), State(3.0)])
        v = StateArray.full((3,), 0.0)
        Motion('Motion', n, x=x, v=v)
        d = x.derivative
        a = StateArray.full((3,), 0.0)
        a <<= d.derivative
        advance(n)
        np.testing.assert_allclose(d.value, v.value, atol=1e-8, rtol=1e-8)
        np.testing.assert_allclose(a.value, -x.value, atol=1e-8, rtol=1e-8)
        self.assertEqual(np.shape(a.value), (3,))

    def test_expression(self):
        n = Network('Expression')
        x, v = State(1.0), State(0.0)
        Motion('Motion', n, x=x, v=v)
        y = x*x + n.time
        d1, d2 = y.derivative, y.derivative.derivative
        advance(n)
        self.assertAlmostEqual(d1.value, 2*x.value*v.value+1, places=7)
        self.assertAlmostEqual(d2.value, 2*(v.value**2-x.value**2), places=6)


class ImplicitRates(unittest.TestCase):
    def test_algebraic_tangent(self):
        n = Network('Implicit')
        x, z = State(0.5), State(0.25)
        Rate('Rate', n, x=x, rate=z)
        Balance('Constraint', n, variable=z, function=z-x*x)
        d1, d2 = z.derivative, z.derivative.derivative
        advance(n)
        self.assertAlmostEqual(z.value, x.value**2, places=7)
        self.assertAlmostEqual(d1.value, 2*x.value**3, places=6)
        self.assertAlmostEqual(d2.value, 6*x.value**4, places=5)

    def test_rate_feedback(self):
        n = Network('Feedback')
        x = State(0.0)
        y = 2*x
        d = y.derivative
        Rate('Rate', n, x=x, rate=1+0.25*d)
        advance(n)
        self.assertAlmostEqual(x.value, 0.2, places=6)
        self.assertAlmostEqual(d.value, 4.0, places=6)


if __name__ == '__main__':
    unittest.main()
