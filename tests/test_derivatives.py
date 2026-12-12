"""Time derivatives of States compared with analytic solutions."""

import math
import unittest

import numpy as np

from fullflow import (
    Balance, Component, DerivativeError, Network, State, StateArray, SteadyState, Transient,
)


class Oscillator(Component):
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


class Tanks(Component):
    def __init__(self, name, network, volume, flow):
        self.setup()

    @property
    def dynamics(self):
        return [(self.volume, -self.flow)]


class Moments(Component):
    """Opaque output computed from integrated volumes."""

    def __init__(self, name, network, volume, arm, moment, mass):
        self.setup()

    def evaluate_states(self):
        volume = np.asarray(self.volume.value)
        self.moment.value = volume * self.arm
        self.mass.value = 1.0 + float(np.sum(volume))


class Momentum(Component):
    """Opaque evaluation that reads the derivative of another component's output."""

    def __init__(self, name, network, momentum, moment, mass, velocity, rate, flow, arm, derived):
        self.setup()

    @property
    def ignored_export_attributes(self):
        return {'arm', 'derived'}

    def evaluate_states(self):
        if self.derived:
            moment_rate = np.asarray(self.moment.derivative.value)
        else:
            moment_rate = -np.asarray(self.flow.value) * self.arm
        velocity = (np.asarray(self.momentum.value) - moment_rate) / float(self.mass.value)
        self.velocity.value = velocity
        self.rate.value = 0.5 - 0.3 * velocity

    @property
    def dynamics(self):
        return [(self.momentum, self.rate)]


class Position(Component):
    def __init__(self, name, network, position, velocity):
        self.setup()

    @property
    def dynamics(self):
        return [(self.position, self.velocity)]


def advance(network, dt=0.01, t_final=0.1, history='summary'):
    Transient(network).solve(dt=dt, t_final=t_final, history=history)


def coupled_network(size, derived):
    network = Network(f'Coupled {size} {derived}')
    area, coefficient = 0.5, 0.02
    arm = np.linspace(1.0, 2.0, size)
    states = dict(
        volume=StateArray([State(1.0 + 0.1 * i / size) for i in range(size)]),
        flow=StateArray([State(0.02) for _ in range(size)]),
        moment=StateArray.full((size,), 0.0),
        mass=State(1.0),
        momentum=StateArray.full((size,), 0.1),
        velocity=StateArray.full((size,), 0.0),
        rate=StateArray.full((size,), 0.0),
        position=StateArray.full((size,), 0.0),
    )
    s = states
    Tanks('Tanks', network, volume=s['volume'], flow=s['flow'])
    Balance('Outlet', network, variable=s['flow'],
            function=s['flow'] - coefficient * (s['volume'] / area) ** 0.5)
    Moments('Moments', network, volume=s['volume'], arm=arm, moment=s['moment'], mass=s['mass'])
    Momentum('Momentum', network, momentum=s['momentum'], moment=s['moment'], mass=s['mass'],
             velocity=s['velocity'], rate=s['rate'], flow=s['flow'], arm=arm, derived=derived)
    Position('Position', network, position=s['position'], velocity=s['velocity'])
    return network, s, arm, area, coefficient


def coupled_acceleration(s, arm, area, coefficient):
    volume, flow, momentum = (np.asarray(s[k].value) for k in ('volume', 'flow', 'momentum'))
    mass = float(s['mass'].value)
    moment_rate = -flow * arm
    velocity = (momentum - moment_rate) / mass
    flow_rate = coefficient / (2.0 * np.sqrt(volume / area)) * (-flow / area)
    return ((0.5 - 0.3 * velocity) + flow_rate * arm) / mass + velocity * np.sum(flow) / mass


class DirectRates(unittest.TestCase):
    def test_successive_derivatives(self):
        network = Network('Oscillator')
        x, v = State(1.0), State(0.0)
        Oscillator('Oscillator', network, x=x, v=v)
        velocity = x.derivative
        acceleration = State()
        acceleration <<= x.derivative.derivative
        jerk = x.derivative.derivative.derivative
        snap = jerk.derivative
        advance(network)
        self.assertAlmostEqual(velocity.value, v.value, places=10)
        self.assertAlmostEqual(acceleration.value, -x.value, places=10)
        self.assertAlmostEqual(jerk.value, -v.value, places=9)
        self.assertAlmostEqual(snap.value, x.value, places=8)
        self.assertAlmostEqual(network.time.derivative.value, 1.0, places=12)
        self.assertEqual(network.time.derivative.derivative.value, 0.0)

    def test_state_array_and_expressions(self):
        network = Network('Arrays')
        x = StateArray([State(1.0), State(2.0), State(3.0)])
        v = StateArray.full((3,), 0.0)
        Oscillator('Oscillator', network, x=x, v=v)
        acceleration = StateArray.full((3,), 0.0)
        acceleration <<= x.derivative.derivative
        energy = (x * x).sum() + network.time
        advance(network)
        np.testing.assert_allclose(x.derivative.value, v.value, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(acceleration.value, -x.value, rtol=1e-10, atol=1e-12)
        self.assertAlmostEqual(energy.derivative.value, 2 * float(np.dot(x.value, v.value)) + 1, places=9)
        self.assertEqual(np.shape(acceleration.value), (3,))
        self.assertAlmostEqual(x[1].derivative.value, v.value[1], places=10)

    def test_functions(self):
        network = Network('Functions')
        x, v = State(0.5), State(0.2)
        Oscillator('Oscillator', network, x=x, v=v)
        y = x.sin() * x.exp() + (x * x + 1.0).sqrt()
        advance(network)
        a, b = x.value, v.value
        expected = (math.cos(a) * math.exp(a) + math.sin(a) * math.exp(a) + a / math.sqrt(a * a + 1)) * b
        self.assertAlmostEqual(y.derivative.value, expected, places=9)


class ImplicitRates(unittest.TestCase):
    def test_algebraic_constraint(self):
        network = Network('Constraint')
        x, z = State(0.5), State(0.25)
        Rate('Rate', network, x=x, rate=z)
        Balance('Constraint', network, variable=z, function=z - x * x)
        advance(network)
        self.assertAlmostEqual(z.derivative.value, 2 * x.value ** 3, places=7)
        self.assertAlmostEqual(z.derivative.derivative.value, 6 * x.value ** 4, places=6)

    def test_rate_feedback(self):
        network = Network('Feedback')
        x = State(0.0)
        rate = (2 * x).derivative
        Rate('Rate', network, x=x, rate=1 + 0.25 * rate)
        advance(network)
        self.assertAlmostEqual(x.value, 0.2, places=7)
        self.assertAlmostEqual(rate.value, 4.0, places=7)

    def test_steady_state_rates_vanish(self):
        network = Network('Steady')
        x, z = State(1.0), State(1.0)
        Rate('Rate', network, x=x, rate=1.0 - z)
        Balance('Constraint', network, variable=z, function=z - x * x)
        SteadyState(network).solve()
        self.assertAlmostEqual(x.derivative.value, 0.0, places=9)
        self.assertAlmostEqual(z.derivative.value, 0.0, places=9)


class OpaqueFeedback(unittest.TestCase):
    def test_component_output_derivative_feedback(self):
        for size in (1, 3):
            with self.subTest(size=size):
                derived, s, arm, area, coefficient = coupled_network(size, True)
                acceleration = StateArray.full((size,), 0.0)
                acceleration <<= s['velocity'].derivative
                derived.track('Acceleration', acceleration)
                advance(derived, dt=0.05, t_final=0.3, history='tracked')
                manual, m, *_ = coupled_network(size, False)
                advance(manual, dt=0.05, t_final=0.3)
                for key in ('volume', 'momentum', 'position'):
                    np.testing.assert_allclose(s[key].value, m[key].value, rtol=1e-9, atol=1e-11)
                np.testing.assert_allclose(acceleration.value, coupled_acceleration(s, arm, area, coefficient),
                                           rtol=1e-7, atol=1e-10)
                np.testing.assert_allclose(s['moment'].derivative.value, -np.asarray(s['flow'].value) * arm,
                                           rtol=1e-8, atol=1e-11)
                volume, flow = np.asarray(s['volume'].value), np.asarray(s['flow'].value)
                flow_rate = coefficient / (2.0 * np.sqrt(volume / area)) * (-flow / area)
                np.testing.assert_allclose(s['moment'].derivative.derivative.value, -flow_rate * arm,
                                           rtol=1e-6, atol=1e-10)

    def test_repeated_solves_and_restore(self):
        network, s, arm, area, coefficient = coupled_network(2, True)
        initial = network.snapshot()
        advance(network, dt=0.05, t_final=0.2)
        first = np.array(s['position'].value)
        network.restore(initial)
        advance(network, dt=0.05, t_final=0.2)
        np.testing.assert_allclose(s['position'].value, first, rtol=1e-12, atol=1e-14)

    def test_independent_networks(self):
        a, sa, *_ = coupled_network(1, True)
        b, sb, *_ = coupled_network(2, True)
        advance(a, dt=0.05, t_final=0.1)
        advance(b, dt=0.05, t_final=0.2)
        np.testing.assert_allclose(sa['moment'].derivative.value, -np.asarray(sa['flow'].value) * np.array([1.0]),
                                   rtol=1e-8)
        np.testing.assert_allclose(sb['moment'].derivative.value,
                                   -np.asarray(sb['flow'].value) * np.linspace(1.0, 2.0, 2), rtol=1e-8)


class Failures(unittest.TestCase):
    def test_no_operating_point(self):
        x = State(1.0)
        with self.assertRaises(DerivativeError):
            x.derivative.value

    def test_read_only(self):
        x = State(1.0)
        with self.assertRaises(AttributeError):
            x.derivative.derive_from(2.0)


if __name__ == '__main__':
    unittest.main()
