"""Scalable generic coupled fixture: opaque output derivative feedback, algebraic flows,
array states, tracked output-only derivatives. Manual twin uses explicit rates."""
import argparse, json, statistics, sys, time
import numpy as np
from fullflow import Balance, Component, Network, State, StateArray, Transient


class Tanks(Component):
    def __init__(self, name, network, volume, flow):
        self.setup()

    @property
    def dynamics(self):
        return [(self.volume, -self.flow)]


class Properties(Component):
    def __init__(self, name, network, volume, arm, moment, mass):
        self.setup()

    def evaluate_states(self):
        V = np.asarray(self.volume.value)
        self.moment.value = V * self.arm
        self.mass.value = 1.0 + float(np.sum(V))


class Kinetics(Component):
    def __init__(self, name, network, momentum, moment, mass, velocity, rate, force, flow, arm, derived):
        self.setup()

    @property
    def ignored_export_attributes(self):
        return {'derived', 'arm'}

    def evaluate_states(self):
        if self.derived:
            hdot = np.asarray(self.moment.derivative.value)
        else:
            hdot = -np.asarray(self.flow.value) * self.arm
        v = (np.asarray(self.momentum.value) - hdot) / float(self.mass.value)
        self.velocity.value = v
        self.rate.value = self.force - 0.3 * v

    @property
    def dynamics(self):
        return [(self.momentum, self.rate)]


class Kinematics(Component):
    def __init__(self, name, network, position, velocity):
        self.setup()

    @property
    def dynamics(self):
        return [(self.position, self.velocity)]


def build(n, derived, track=True):
    net = Network(f'Fixture{n}')
    area, c = 0.5, 0.02
    arm = np.linspace(1.0, 2.0, n)
    V = StateArray([State(1.0 + 0.1 * i / n) for i in range(n)])
    q = StateArray([State(0.02) for _ in range(n)])
    h = StateArray.full((n,), 0.0)
    M = State(1.0)
    P = StateArray.full((n,), 0.1)
    v = StateArray.full((n,), 0.0)
    rate = StateArray.full((n,), 0.0)
    X = StateArray.full((n,), 0.0)
    Tanks('Tanks', net, volume=V, flow=q)
    Balance('Outlet', net, variable=q, function=q - c * (V / area) ** 0.5)
    Properties('Properties', net, volume=V, arm=arm, moment=h, mass=M)
    Kinetics('Kinetics', net, momentum=P, moment=h, mass=M, velocity=v, rate=rate,
             force=np.full(n, 0.5), flow=q, arm=arm, derived=derived)
    Kinematics('Kinematics', net, position=X, velocity=v)
    out = {}
    if track:
        net.track('Velocity', v)
        if derived:
            acc = StateArray.full((n,), 0.0)
            acc <<= v.derivative
            net.track('Acceleration', acc)
            net.track('Moment Rate', h.derivative)
            out['acc'] = acc
    return net, dict(V=V, q=q, h=h, M=M, P=P, v=v, X=X, arm=arm, c=c, area=area, **out)


def analytic_acc(s):
    V, q, P, M, arm, c, A = (np.asarray(s[k].value) if hasattr(s[k], 'value') else s[k]
                            for k in ('V', 'q', 'P', 'M', 'arm', 'c', 'area'))
    M = float(M)
    hdot = -q * arm
    v = (P - hdot) / M
    Pdot = 0.5 - 0.3 * v
    qdot = c / (2.0 * np.sqrt(V / A)) * (-q / A)
    hddot = -qdot * arm
    Mdot = -np.sum(q)
    return (Pdot - hddot) / M - (P - hdot) * Mdot / M**2


def run(n, derived, dt, end, track=True):
    t0 = time.perf_counter()
    net, s = build(n, derived, track)
    solver = Transient(net)
    t1 = time.perf_counter()
    solver.solve(dt=dt, t_final=end, history='tracked' if track else 'summary', verbose=False)
    t2 = time.perf_counter()
    res = {'setup': t1 - t0, 'solve': t2 - t1,
           'X': np.asarray(s['X'].value).tolist(), 'P': np.asarray(s['P'].value).tolist(),
           'V': np.asarray(s['V'].value).tolist()}
    if derived and track:
        res['acc_err'] = float(np.max(np.abs(np.asarray(s['acc'].value) - analytic_acc(s))))
    rs = net.__dict__.get('_rates')
    if rs is not None:
        res['stats'] = dict(rs.statistics)
    return res


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--sizes', type=int, nargs='+', default=[1, 4, 16])
    p.add_argument('--dt', type=float, default=0.05)
    p.add_argument('--end', type=float, default=1.0)
    p.add_argument('--repeat', type=int, default=1)
    p.add_argument('--no-track', action='store_true')
    p.add_argument('--derived-only', action='store_true')
    a = p.parse_args()
    for n in a.sizes:
        rows = {}
        for mode in ([True] if a.derived_only else [False, True]):
            rs = [run(n, mode, a.dt, a.end, not a.no_track) for _ in range(a.repeat)]
            rows[mode] = rs
            med = statistics.median(r['solve'] for r in rs)
            extra = f" acc_err={rs[0].get('acc_err', float('nan')):.2e} stats={rs[0].get('stats')}" if mode else ''
            print(f"n={n} {'derived' if mode else 'manual '} setup={rs[0]['setup']:.3f}s solve={med:.3f}s{extra}", flush=True)
        if len(rows) == 2:
            err = max(float(np.max(np.abs(np.asarray(rows[False][0][k]) - np.asarray(rows[True][0][k])))) for k in 'XPV')
            r = statistics.median(x['solve'] for x in rows[True]) / statistics.median(x['solve'] for x in rows[False])
            print(f"n={n} ratio={r:.2f} state_diff={err:.2e}", flush=True)
