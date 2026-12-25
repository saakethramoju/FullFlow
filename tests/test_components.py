"""The built-in physics components against numbers worked out from their sources.

Each table is evaluated in Python and on compiled code. A sweep then takes every
component from no flow to full flow, or through the point where its flow turns
about, and looks for a value that is not finite or has the wrong sign.
"""

import itertools
import math
import warnings

import numpy as np
import pytest

import fullflow
from fullflow import (
    AmbientRadiation,
    Bartz,
    CavitatingVenturi,
    Component,
    CompressibleOrifice,
    ConstantDensityPump,
    DittusBoelter,
    FlowTube,
    GasTurbine,
    Gnielinski,
    HorizontalPlateConvection,
    IsentropicDiffuser,
    Miropolskii,
    Network,
    Petukhov,
    PolytropicPump,
    Radiation,
    SiederTate,
    SpecificImpulse,
    State,
    Transient,
    VerticalPlateConvection,
)
from fullflow.Engine import runtime

_names = itertools.count()


@pytest.fixture(params=["python", "compiled"])
def route(request, monkeypatch):
    """Evaluations in Python, or on compiled code."""
    if request.param == "compiled":
        pytest.importorskip("llvmlite")
    else:
        monkeypatch.setattr(runtime, "COMPILED", False)
    return request.param


class Clock(Component):
    """Something to integrate, so that a network of correlations can be solved in time."""

    def __init__(self, name: str, network: Network, level: State = 0.0, rate: State = 1.0):
        self.setup()

    @property
    def dynamics(self):
        return [(self.level, self.rate)]


class Sweep(Component):
    """A value that goes from ``first`` to ``last`` in a straight line over the first second."""

    def __init__(self, name: str, network: Network, first: State, last: State, value: State = None):
        self.setup()

    def evaluate_states(self):
        self.value.value = self.first.value + (self.last.value - self.first.value) * self.network.time.value


def name():
    return f"Part {next(_names)}"


def network():
    made = Network(f"Components {next(_names)}")
    Clock("Clock", made)
    return made


def sweep(net, first, last):
    return Sweep(name(), net, first=first, last=last).value


def solved(net, route, t_final=0.1, dt=0.1):
    """One or more steps of ``net``; on the compiled route every component has to be compiled."""
    solver = Transient(net)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = solver.solve(dt=dt, t_final=t_final, history="tracked")
    if route == "compiled":
        compiled = solver._compiled_code()
        assert compiled is not None and not compiled.python_steps
    return result


def tracked(result, label):
    return np.asarray(result["tracked"][label]["values"], dtype=float)


# ---- Bartz ----------------------------------------------------------------------------------

def bartz(net, diameter, flow=1.5, **more):
    return Bartz(
        name(), net, mass_flow=State(flow) if isinstance(flow, float) else flow, hydraulic_diameter=diameter,
        chamber_specific_heat_cp=State(2200.0), chamber_prandtl_number=State(0.6),
        chamber_dynamic_viscosity=State(8e-5), local_freestream_density=State(3.0),
        mean_temperature_density=State(4.0), mean_temperature_dynamic_viscosity=State(6e-5), **more)


BARTZ = [(0.045, 6238.8579, 6497.0203), (0.1, 1482.1345, 1543.4649), (0.12, 1067.4840, 1111.6562)]


def test_bartz_with_the_radius_of_the_throat_and_without(route):
    net = network()
    parts = [(bartz(net, diameter), bartz(net, diameter, throat_converging_radius=0.03, throat_diameter=0.045))
             for diameter, _, _ in BARTZ]
    solved(net, route)
    for (plain, curved), (_, without, with_radius) in zip(parts, BARTZ):
        assert plain.convection_coefficient.value == pytest.approx(without, abs=6e-5)
        assert curved.convection_coefficient.value == pytest.approx(with_radius, abs=6e-5)


def test_bartz_asks_for_the_throat_diameter_that_goes_with_a_radius():
    with pytest.raises(ValueError, match="throat_diameter"):
        bartz(network(), 0.1, throat_converging_radius=0.03)
    # A radius that is given later is asked about where it is used.
    part = bartz(network(), 0.1, throat_converging_radius=State())
    part.evaluate_states()
    part.throat_converging_radius.value = 0.03
    with pytest.raises(ValueError, match="throat_diameter"):
        part.evaluate_states()


# ---- Pipe correlations ----------------------------------------------------------------------

def pipe(kind, net, reynolds, prandtl, **more):
    """A pipe in units in which the flow is the Reynolds number and the specific heat the Prandtl number."""
    flow = reynolds if isinstance(reynolds, State) else State(float(reynolds))
    given = dict(mass_flow=flow, hydraulic_diameter=1.0, fluid_conductivity=State(1.0),
                 fluid_specific_heat=State(float(prandtl)), cross_sectional_area=1.0)
    if kind is SiederTate:
        given.update(bulk_fluid_dynamic_viscosity=State(1.0), wall_fluid_dynamic_viscosity=State(1.0))
    else:
        given.update(fluid_dynamic_viscosity=State(1.0))
    if kind in (Gnielinski, Petukhov):
        given.update(friction_factor=more.pop("friction_factor", 0.03))
    return kind(name(), net, **given, **more)


PIPES = (Gnielinski, Petukhov, SiederTate, DittusBoelter)
# Prandtl number, Reynolds number, and the Nusselt number of each correlation in ``PIPES``.
NUSSELT = [
    (0.7, 0.0, (3.66, 3.66, 3.66, 3.66)),
    (7.0, 1000.0, (3.66, 3.66, 3.66, 3.66)),
    (0.7, 2300.0, (3.66, 3.66, 3.66, 3.66)),
    (0.7, 3000.0, (4.7406, 5.7343, 8.1243, 7.1202)),
    (0.7, 20000.0, (59.7008, 57.9844, 66.1536, 55.0289)),
    (7.0, 3000.0, (9.1987, 12.4858, 15.0179, 14.6300)),
    (7.0, 20000.0, (162.5558, 167.2946, 142.5237, 138.2264)),
]


def test_pipe_correlations_from_laminar_to_turbulent_flow(route):
    net = network()
    parts = [[pipe(kind, net, reynolds, prandtl) for kind in PIPES] for prandtl, reynolds, _ in NUSSELT]
    solved(net, route)
    for row, (prandtl, reynolds, expected) in zip(parts, NUSSELT):
        for part, value in zip(row, expected):
            assert part.nusselt_number.value == pytest.approx(value, abs=6e-5), type(part).__name__
            # The diameter and the conductivity are both 1.
            assert part.convection_coefficient.value == part.nusselt_number.value
            stanton = value / (reynolds * prandtl) if reynolds else 0.0
            assert part.stanton_number.value == pytest.approx(stanton, rel=2e-5, abs=1e-12)


def test_dittus_boelter_for_a_fluid_that_is_cooled(route):
    net = network()
    cooled = pipe(DittusBoelter, net, 20000.0, 7.0, fluid_is_heated=False)
    heated = pipe(DittusBoelter, net, 20000.0, 7.0, fluid_is_heated=True)
    solved(net, route)
    assert cooled.nusselt_number.value == pytest.approx(113.7840, abs=6e-5)
    assert heated.nusselt_number.value == pytest.approx(138.2264, abs=6e-5)


def test_a_laminar_nusselt_number_of_ones_own(route):
    net = network()
    parts = [pipe(kind, net, 1000.0, 0.7, laminar_nusselt_number=4.36) for kind in PIPES]
    between = pipe(Gnielinski, net, 3000.0, 0.7, laminar_nusselt_number=4.36)
    solved(net, route)
    for part in parts:
        assert part.nusselt_number.value == 4.36
    # 4.7406 with 3.66: the laminar share at a Reynolds number of 3,000 is 1,000 / 1,700.
    assert between.nusselt_number.value == pytest.approx(4.7406 + (4.36 - 3.66) * 1000.0 / 1700.0, abs=6e-5)


def test_pipe_correlations_with_a_friction_factor_that_is_huge_at_no_flow(route):
    # A friction factor of 64 / Re is without end at no flow; the laminar value does not read it.
    net = network()
    parts = [pipe(kind, net, 0.0, 0.7, friction_factor=State(math.inf)) for kind in (Gnielinski, Petukhov)]
    solved(net, route)
    for part in parts:
        assert part.nusselt_number.value == 3.66 and part.stanton_number.value == 0.0


# ---- Miropolskii ----------------------------------------------------------------------------

def miropolskii(net, quality, liquid_density, flow=0.05):
    return Miropolskii(
        name(), net, mass_flow=flow if isinstance(flow, State) else State(flow), hydraulic_diameter=0.01,
        cross_sectional_area=math.pi / 4.0 * 0.01**2,
        quality=quality if isinstance(quality, State) else State(float(quality)),
        vapor_density=State(1.3), vapor_specific_heat=State(1.0e4), vapor_dynamic_viscosity=State(1.0e-6),
        vapor_conductivity=State(0.02), liquid_density=State(float(liquid_density)))


MIROPOLSKII = [(0.0, 71.0, 0.50828, 100.155), (0.5, 71.0, 0.62735, 1767.699), (1.0, 71.0, 1.0, 4835.261),
               (0.1, 2.6, 0.90413, 2709.814)]


def test_miropolskii_factor_and_nusselt_number(route):
    net = network()
    parts = [miropolskii(net, quality, density) for quality, density, _, _ in MIROPOLSKII]
    # A quality beyond its ends counts as the end, and equal densities give a factor of 1.
    above, below, critical = miropolskii(net, 1.3, 71.0), miropolskii(net, -0.2, 71.0), miropolskii(net, 0.4, 1.3)
    still = miropolskii(net, 0.5, 71.0, flow=0.0)
    solved(net, route)
    for part, (_, _, factor, nusselt) in zip(parts, MIROPOLSKII):
        assert part.correction_factor.value == pytest.approx(factor, abs=6e-6)
        assert part.nusselt_number.value == pytest.approx(nusselt, abs=6e-4)
    assert above.nusselt_number.value == parts[2].nusselt_number.value
    assert below.nusselt_number.value == parts[0].nusselt_number.value
    assert critical.correction_factor.value == 1.0
    assert still.nusselt_number.value == 0.0 and still.stanton_number.value == 0.0
    assert still.convection_coefficient.value == 0.0


# ---- Cavitating venturi ---------------------------------------------------------------------

def venturi(net, downstream, **more):
    return CavitatingVenturi(
        name(), net, upstream_pressure=State(30.0e5),
        downstream_pressure=downstream if isinstance(downstream, State) else State(downstream),
        density=State(1000.0), throat_area=1.0e-5, vapor_pressure=State(1.0e5), **more)


VENTURI = [(29.9e5, 0.10854, False), (29.0e5, 0.34324, False), (26.0e5, 0.68648, False), (25.65e5, 0.71588, True),
           (10.0e5, 0.71588, True)]


def test_cavitating_venturi_has_one_flow_where_it_starts_to_cavitate(route):
    net = network()
    parts = [venturi(net, pressure) for pressure, _, _ in VENTURI]
    just_above = venturi(net, 25.65e5 + 1.0)
    back = venturi(net, 31.0e5)
    given = venturi(net, 29.0e5, noncavitating_discharge_coefficient=0.6)
    solved(net, route)
    for part, (_, flow, cavitating) in zip(parts, VENTURI):
        assert part.mass_flow.value == pytest.approx(flow, abs=6e-6)
        assert bool(part.is_cavitating.value) is cavitating
    assert just_above.mass_flow.value == pytest.approx(parts[3].mass_flow.value, rel=5e-6)
    assert not just_above.is_cavitating.value
    assert back.mass_flow.value == pytest.approx(-0.34324, abs=6e-6)
    # A coefficient that is given is used as before.
    assert given.mass_flow.value == pytest.approx(0.6 * 1.0e-5 * math.sqrt(2.0 * 1000.0 * 1.0e5), rel=1e-12)


def test_cavitating_venturi_flow_never_jumps(route):
    net = network()
    part = venturi(net, sweep(net, 31.0e5, 20.0e5))
    net.track("flow", part.mass_flow)
    flow = tracked(solved(net, route, t_final=1.0, dt=0.001), "flow")
    assert np.all(np.isfinite(flow))
    assert np.all(np.diff(flow) >= 0.0)
    # The pressure moves by 1,100 a step; no step changes the flow by more than the steepest part does.
    assert np.max(np.diff(flow)) < 0.05
    assert flow[0] < 0.0 and flow[-1] == pytest.approx(0.71588, abs=6e-6)


# ---- Natural convection at plates -----------------------------------------------------------

def plate(kind, net, rayleigh, wall=400.0, fluid=300.0, expands=1.0, prandtl=0.7, **more):
    """A plate in units in which the expansion coefficient sets the Rayleigh number."""
    wall = wall if isinstance(wall, State) else State(wall)
    coefficient = expands * rayleigh / (100.0 * prandtl)
    return kind(
        name(), net, wall_temperature=wall, fluid_temperature=State(fluid), characteristic_length=1.0,
        fluid_density=State(1.0), fluid_specific_heat=State(prandtl), fluid_dynamic_viscosity=State(1.0),
        fluid_conductivity=State(1.0), thermal_expansion_coefficient=State(coefficient), gravity=1.0, **more)


PLATES = [(1.0e6, 17.076, 8.538, 16.530), (1.0e9, 150.000, 48.014, 122.615)]


def test_horizontal_and_vertical_plates(route):
    net = network()
    rows = []
    for rayleigh, _, _, _ in PLATES:
        rows.append({
            "hot up": plate(HorizontalPlateConvection, net, rayleigh),
            "hot down": plate(HorizontalPlateConvection, net, rayleigh, faces_up=False),
            "cold up": plate(HorizontalPlateConvection, net, rayleigh, wall=200.0),
            "cold down": plate(HorizontalPlateConvection, net, rayleigh, wall=200.0, faces_up=False),
            "hot up, shrinks": plate(HorizontalPlateConvection, net, rayleigh, expands=-1.0),
            "hot down, shrinks": plate(HorizontalPlateConvection, net, rayleigh, expands=-1.0, faces_up=False),
            "vertical": plate(VerticalPlateConvection, net, rayleigh),
            "vertical, cold": plate(VerticalPlateConvection, net, rayleigh, wall=200.0),
            "vertical, shrinks": plate(VerticalPlateConvection, net, rayleigh, expands=-1.0),
        })
    solved(net, route)
    for row, (rayleigh, stirred, held, vertical) in zip(rows, PLATES):
        for label, expected in (("hot up", stirred), ("hot down", held), ("cold up", held), ("cold down", stirred),
                                ("hot up, shrinks", held), ("hot down, shrinks", stirred), ("vertical", vertical),
                                ("vertical, cold", vertical), ("vertical, shrinks", vertical)):
            part = row[label]
            assert part.nusselt_number.value == pytest.approx(expected, abs=6e-4), label
            assert part.rayleigh_number.value == pytest.approx(rayleigh, rel=1e-12)
            assert part.convection_coefficient.value == part.nusselt_number.value


def test_the_horizontal_plate_changes_its_law_at_a_rayleigh_number_of_ten_million(route):
    net = network()
    below, above = plate(HorizontalPlateConvection, net, 1.0e7), plate(HorizontalPlateConvection, net, 1.0001e7)
    solved(net, route)
    assert below.nusselt_number.value == pytest.approx(0.54 * 1.0e7**0.25, rel=1e-10)
    assert above.nusselt_number.value == pytest.approx(0.15 * 1.0001e7**(1.0 / 3.0), rel=1e-10)


def test_the_old_natural_convection_components_are_gone():
    assert not hasattr(fullflow, "NaturalConvection")
    assert not hasattr(fullflow, "ChurchillChu")


# ---- Flow that goes backwards ---------------------------------------------------------------

def orifice(net, upstream, downstream, **more):
    return CompressibleOrifice(
        name(), net, upstream_total_pressure=State(upstream),
        downstream_pressure=downstream if isinstance(downstream, State) else State(downstream),
        upstream_total_temperature=State(300.0), discharge_coefficient=0.8, cross_sectional_area=1.0e-4,
        gas_constant=287.0, specific_heat_ratio=State(1.4), upstream_static_enthalpy=State(3.0e5),
        upstream_static_temperature=State(299.0), **more)


def test_gas_that_flows_back_through_an_orifice_has_the_temperature_of_its_own_side(route):
    hot = dict(downstream_total_temperature=State(3000.0), downstream_static_enthalpy=State(3.2e6),
               downstream_static_temperature=State(2990.0))
    net = network()
    forward = orifice(net, 2.0e5, 1.0e5)
    forward_hot = orifice(net, 2.0e5, 1.0e5, **hot)
    back = orifice(net, 1.0e5, 2.0e5)
    back_hot = orifice(net, 1.0e5, 2.0e5, **hot)
    back_temperature = orifice(net, 1.0e5, 2.0e5, downstream_total_temperature=State(3000.0))
    solved(net, route)
    specific_heat = 1.4 * 287.0 / 0.4
    # Forward flow does not look at the downstream side.
    assert forward_hot.mass_flow.value == forward.mass_flow.value > 0.0
    assert forward_hot.total_enthalpy.value == forward.total_enthalpy.value == 3.0e5 + specific_heat
    # Without the new inputs, flow back is what it was: gas of the upstream side.
    assert back.mass_flow.value == -forward.mass_flow.value
    assert back.total_enthalpy.value == forward.total_enthalpy.value
    # With them it is gas at 3,000 K: less of it by the root of ten, with the enthalpy it has.
    assert back_hot.mass_flow.value == pytest.approx(back.mass_flow.value / math.sqrt(10.0), rel=1e-12)
    assert back_hot.total_enthalpy.value == pytest.approx(3.2e6 + specific_heat * 10.0, rel=1e-12)
    assert back_temperature.mass_flow.value == back_hot.mass_flow.value
    assert back_temperature.total_enthalpy.value == forward.total_enthalpy.value


def tube(net, flow, **more):
    return FlowTube(
        name(), net, mass_flow=State(flow), upstream_static_pressure=State(2.0e5),
        downstream_static_pressure=State(2.0e5), length=2.0, hydraulic_diameter=0.02,
        upstream_density=State(1000.0), friction_factor=0.02, upstream_static_enthalpy=State(1.0e5), **more)


def test_a_tube_takes_the_density_and_the_enthalpy_of_the_side_its_flow_comes_from():
    net = Network("Tubes")
    area = math.pi / 4.0 * 0.02**2
    friction = lambda flow, density: 0.02 * 2.0 / (2.0 * density * 0.02 * area**2) * flow * abs(flow) * area
    forward = tube(net, 3.0, downstream_density=State(500.0), downstream_static_enthalpy=State(4.0e5))
    back = tube(net, -3.0, downstream_density=State(500.0), downstream_static_enthalpy=State(4.0e5))
    back_plain = tube(net, -3.0)
    back_no_enthalpy = tube(net, -3.0, downstream_density=State(500.0))
    for part in (forward, back, back_plain, back_no_enthalpy):
        part.evaluate_states()
    speed = 3.0 / (1000.0 * area)
    # Forward: the upstream side, as before.
    inertia = 3.0 * (3.0 / (500.0 * area) - speed)
    assert forward.momentum_error == pytest.approx(-friction(3.0, 1000.0) - inertia, rel=1e-12)
    assert forward.total_enthalpy.value == pytest.approx(1.0e5 + 0.5 * speed**2, rel=1e-12)
    # Back: friction with the downstream density, and the downstream enthalpy.
    inertia = -3.0 * (-3.0 / (500.0 * area) + speed)
    assert back.momentum_error == pytest.approx(-friction(-3.0, 500.0) - inertia, rel=1e-12)
    assert back.total_enthalpy.value == pytest.approx(4.0e5 + 0.5 * (2.0 * speed)**2, rel=1e-12)
    # Without the downstream inputs nothing changes.
    assert back_plain.momentum_error == pytest.approx(-friction(-3.0, 1000.0), rel=1e-12)
    assert back_plain.total_enthalpy.value == pytest.approx(1.0e5 + 0.5 * speed**2, rel=1e-12)
    assert back_no_enthalpy.total_enthalpy.value == pytest.approx(1.0e5 + 0.5 * speed**2, rel=1e-12)


class Ends(Component):
    """The two ends of a tube: the downstream pressure goes from below the upstream one to above it."""

    def __init__(self, name: str, network: Network, upstream: State = 2.0e5, downstream: State = None):
        self.setup()

    def evaluate_states(self):
        self.downstream.value = self.upstream.value * (0.9 + 0.2 * self.network.time.value)


def test_a_tube_whose_flow_turns_about_is_the_same_in_python_and_on_compiled_code():
    pytest.importorskip("llvmlite")
    runs = {}
    for compiled in (False, True):
        before = runtime.COMPILED
        runtime.COMPILED = compiled
        try:
            net = Network("Turning Tube")
            ends = Ends("Ends", net)
            part = FlowTube(
                "Tube", net, mass_flow=State(0.0), upstream_static_pressure=ends.upstream,
                downstream_static_pressure=ends.downstream, length=2.0, hydraulic_diameter=0.02,
                upstream_density=State(1000.0), downstream_density=State(600.0), friction_factor=0.02,
                upstream_static_enthalpy=State(1.0e5), downstream_static_enthalpy=State(4.0e5))
            net.track("flow", part.mass_flow)
            net.track("enthalpy", part.total_enthalpy)
            solver = Transient(net)
            result = solver.solve(dt=0.01, t_final=1.0, history="tracked")
            if compiled:
                code = solver._compiled_code()
                assert code is not None and not code.python_steps
            runs[compiled] = tracked(result, "flow"), tracked(result, "enthalpy")
        finally:
            runtime.COMPILED = before
    flow, enthalpy = runs[True]
    np.testing.assert_allclose(flow, runs[False][0], rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(enthalpy, runs[False][1], rtol=1e-7)
    assert flow[5] > 0.0 > flow[-1]
    assert np.all(np.isfinite(flow)) and np.all(np.isfinite(enthalpy))
    # The stream has the enthalpy of the side it comes from, and the speed it has there.
    assert np.all(enthalpy[flow > 0.0] < 2.0e5) and np.all(enthalpy[flow < 0.0] > 3.9e5)


# ---- Nothing flows, or nothing turns --------------------------------------------------------

def turbine(net, flow_parameter, downstream, torque=40.0, **more):
    return GasTurbine(
        name(), net, rotor_speed=State(30000.0), torque=State(torque),
        flow_parameter=flow_parameter if isinstance(flow_parameter, State) else State(flow_parameter),
        upstream_total_pressure=State(50.0e5), upstream_total_temperature=State(900.0),
        downstream_pressure=downstream if isinstance(downstream, State) else State(downstream),
        gas_constant=300.0, specific_heat_ratio=1.3, upstream_total_enthalpy=State(1.2e6), **more)


def test_a_turbine_with_no_flow_or_no_pressure_to_expand_from(route):
    net = network()
    running = turbine(net, 1.0e-4, 10.0e5)
    still = turbine(net, 0.0, 10.0e5)
    level = turbine(net, 1.0e-4, 50.0e5)
    given = turbine(net, 0.0, 10.0e5, ideal_total_enthalpy_change=3.0e5)
    solved(net, route)
    flow = 1.0e-4 * 50.0e5 / math.sqrt(300.0 * 900.0)
    power = 40.0 * math.pi / 30.0 * 30000.0
    ideal = 1.3 * 300.0 / 0.3 * 900.0 * (1.0 - 0.2 ** (0.3 / 1.3))
    assert running.mass_flow.value == pytest.approx(flow, rel=1e-12)
    assert running.efficiency.value == pytest.approx(power / flow / ideal, rel=1e-12)
    assert running.discharge_total_enthalpy.value == pytest.approx(1.2e6 - power / flow, rel=1e-12)
    for part in (still, given):
        assert part.mass_flow.value == 0.0 and part.efficiency.value == 0.0
        assert part.discharge_total_enthalpy.value == 1.2e6
        assert part.shaft_power.value == pytest.approx(power, rel=1e-12)
    assert level.efficiency.value == 0.0
    assert level.discharge_total_enthalpy.value == pytest.approx(1.2e6 - power / flow, rel=1e-12)


def pump(kind, flow, head, torque, **more):
    given = dict(mass_flow=State(flow), rotor_speed=State(12000.0), head_rise=State(head),
                 upstream_pressure=State(3.0e5), discharge_pressure=State(3.0e5), torque=State(torque),
                 upstream_total_enthalpy=State(2.0e5), **more)
    if kind is ConstantDensityPump:
        given.update(density=State(1000.0))
    else:
        given.update(upstream_density=State(1000.0), discharge_density=State(1000.0))
    part = kind(name(), Network(name()), **given)
    part.evaluate_states()
    return part


@pytest.mark.parametrize("kind", [ConstantDensityPump, PolytropicPump])
def test_a_pump_at_rest_gives_the_enthalpy_it_was_given(kind):
    power = 5.0 * math.pi / 30.0 * 12000.0
    still = pump(kind, 0.0, 0.0, 0.0)
    assert still.discharge_total_enthalpy.value == 2.0e5 and still.efficiency.value == 0.0
    # Turning with no flow: still the inlet's.
    assert pump(kind, 0.0, 0.0, 5.0).discharge_total_enthalpy.value == 2.0e5
    # Flow and head: the power of the shaft goes into the fluid.
    running = pump(kind, 2.0, 100.0, 5.0)
    assert running.discharge_total_enthalpy.value == pytest.approx(2.0e5 + power / 2.0, rel=1e-12)
    assert running.efficiency.value == pytest.approx(2.0 * 9.80665 * 100.0 / power, rel=1e-12)
    # Flow and no head: the power is not lost.
    churning = pump(kind, 2.0, 0.0, 5.0)
    assert churning.discharge_total_enthalpy.value == pytest.approx(2.0e5 + power / 2.0, rel=1e-12)
    assert churning.efficiency.value == 0.0


class Curve(Component):
    """A pump curve: the head falls with the flow and grows with the square of the speed."""

    def __init__(self, name: str, network: Network, flow: State, speed: State = None, head: State = None,
                 torque: State = None):
        self.setup()

    def evaluate_states(self):
        turning = self.network.time.value
        self.speed.value = 12000.0 * turning
        self.head.value = 200.0 * turning**2 - 40.0 * self.flow.value
        self.torque.value = 6.0 * turning**2


@pytest.mark.parametrize("kind", [ConstantDensityPump, PolytropicPump])
def test_a_pump_that_starts_from_rest(route, kind):
    net = Network(f"Pump From Rest {next(_names)}")
    flow = State(0.0)
    curve = Curve("Curve", net, flow=flow)
    given = dict(mass_flow=flow, rotor_speed=curve.speed, head_rise=curve.head, upstream_pressure=State(3.0e5),
                 discharge_pressure=State(3.0e5), torque=curve.torque, upstream_total_enthalpy=State(2.0e5))
    if kind is ConstantDensityPump:
        given.update(density=State(1000.0))
    else:
        given.update(upstream_density=State(1000.0), discharge_density=State(1000.0))
    part = kind("Pump", net, **given)
    Clock("Clock", net)
    net.track("flow", flow)
    net.track("enthalpy", part.discharge_total_enthalpy)
    net.track("efficiency", part.efficiency)
    result = solved(net, route, t_final=1.0, dt=0.1)
    time = np.asarray(result["time"], dtype=float)
    found, enthalpy = tracked(result, "flow"), tracked(result, "enthalpy")
    # No pressure rise is asked for, so the flow is where the head is zero: 5 times the speed squared.
    np.testing.assert_allclose(found, 5.0 * time**2, rtol=1e-6, atol=1e-7)
    assert enthalpy[0] == 2.0e5
    power = 6.0 * time[1:]**2 * math.pi / 30.0 * 12000.0 * time[1:]
    np.testing.assert_allclose(enthalpy[1:], 2.0e5 + power / found[1:], rtol=1e-6)
    assert np.all(np.isfinite(tracked(result, "efficiency")))


def test_specific_impulse_with_no_flow(route):
    net = network()
    running = SpecificImpulse(name(), net, thrust=State(3000.0), mass_flow=State(1.2))
    still = SpecificImpulse(name(), net, thrust=State(0.0), mass_flow=State(0.0))
    solved(net, route)
    assert running.specific_impulse.value == pytest.approx(3000.0 / (1.2 * 9.80665), rel=1e-12)
    assert still.specific_impulse.value == 0.0


def diffuser(net, downstream, name_="Diffuser"):
    return IsentropicDiffuser(
        name_, net, upstream_static_pressure=State(1.0e5), upstream_static_temperature=State(300.0),
        downstream_static_pressure=State(downstream), inlet_cross_sectional_area=1.0e-3,
        outlet_cross_sectional_area=2.0e-3, specific_heat_ratio=1.4, gas_constant=287.0)


def test_a_diffuser_says_which_pressures_it_cannot_have(route):
    net = network()
    part = diffuser(net, 1.05e5)
    solved(net, route)
    assert part.upstream_mach_number.value == pytest.approx(0.302539706870696, rel=1e-10)
    # The pressure cannot fall where the passage widens.
    net = network()
    diffuser(net, 0.9e5, name_="Inlet Diffuser")
    with pytest.raises(Exception) as caught:
        Transient(net).solve(dt=0.1, t_final=0.1)
    text = str(caught.value)
    assert "Inlet Diffuser" in text and "widens" in text and "math domain error" not in text


def test_a_diffuser_says_so_when_it_is_evaluated_by_itself():
    part = diffuser(Network("Alone"), 0.9e5, name_="Inlet Diffuser")
    with pytest.raises(ValueError, match="Inlet Diffuser: no flow without losses"):
        part.evaluate_states()


# ---- Smaller things -------------------------------------------------------------------------

def test_radiation_in_other_units(route):
    net = network()
    plain = Radiation(name(), net, temperature1=State(300.0), temperature2=State(800.0), emissivity1=0.8,
                      emissivity2=0.6, radiative_area1=2.0)
    # Btu/h-ft2-R4, with temperatures in degrees Rankine and the area in square feet.
    imperial = Radiation(name(), net, temperature1=State(540.0), temperature2=State(1440.0), emissivity1=0.8,
                         emissivity2=0.6, radiative_area1=2.0 / 0.3048**2, stefan_boltzmann_constant=0.1714e-8)
    ambient = AmbientRadiation(name(), net, solid_temperature=State(800.0), ambient_temperature=300.0,
                               emissivity=0.8, radiative_area=2.0)
    ambient_imperial = AmbientRadiation(name(), net, solid_temperature=State(1440.0), ambient_temperature=540.0,
                                        emissivity=0.8, radiative_area=2.0 / 0.3048**2,
                                        stefan_boltzmann_constant=0.1714e-8)
    solved(net, route)
    sigma = 5.670374419e-8
    assert plain.heat_rate.value == pytest.approx(
        sigma * (800.0**4 - 300.0**4) / (0.2 / 1.6 + 0.5 + 0.4 / 1.2), rel=1e-12)
    assert ambient.heat_rate.value == pytest.approx(sigma * 2.0 * 0.8 * (300.0**4 - 800.0**4), rel=1e-12)
    # 1 Btu/h is 0.29307107 W, and the constant in those units is rounded to four digits.
    assert imperial.heat_rate.value * 0.29307107 == pytest.approx(plain.heat_rate.value, rel=2e-3)
    assert ambient_imperial.heat_rate.value * 0.29307107 == pytest.approx(ambient.heat_rate.value, rel=2e-3)


def test_the_performance_components_can_be_imported():
    from fullflow import IdealCharacteristicVelocity, SpecificImpulse    # noqa: F401

    part = IdealCharacteristicVelocity("C Star", Network("Performance"), total_temperature=State(3500.0),
                                       gas_constant=380.0, specific_heat_ratio=1.2)
    part.evaluate_states()
    expected = math.sqrt(1.2 * 380.0 * 3500.0) / (1.2 * (2.0 / 2.2) ** (2.2 / 0.4))
    assert part.characteristic_velocity.value == pytest.approx(expected, rel=1e-12)


# ---- From no flow to full flow ----------------------------------------------------------------

def test_every_correlation_from_no_flow_to_full_flow():
    """Finite and not below zero all the way, and the same in Python and on compiled code."""
    pytest.importorskip("llvmlite")
    runs = {}
    for compiled in (False, True):
        before = runtime.COMPILED
        runtime.COMPILED = compiled
        try:
            net = network()
            flow = sweep(net, 0.0, 0.4)
            wall = sweep(net, 250.0, 350.0)
            water = dict(hydraulic_diameter=0.01, fluid_conductivity=State(0.6), fluid_specific_heat=State(4180.0),
                         cross_sectional_area=math.pi / 4.0 * 0.01**2)
            air = dict(fluid_temperature=State(300.0), characteristic_length=0.2, fluid_density=State(1.2),
                       fluid_specific_heat=State(1005.0), fluid_dynamic_viscosity=State(1.8e-5),
                       fluid_conductivity=State(0.026), thermal_expansion_coefficient=State(1.0 / 300.0))
            parts = {
                "Gnielinski": Gnielinski(name(), net, mass_flow=flow, friction_factor=0.03,
                                         fluid_dynamic_viscosity=State(1.0e-3), **water),
                "Petukhov": Petukhov(name(), net, mass_flow=flow, friction_factor=0.03,
                                     fluid_dynamic_viscosity=State(1.0e-3), **water),
                "SiederTate": SiederTate(name(), net, mass_flow=flow, bulk_fluid_dynamic_viscosity=State(1.0e-3),
                                         wall_fluid_dynamic_viscosity=State(0.6e-3), **water),
                "DittusBoelter": DittusBoelter(name(), net, mass_flow=flow, fluid_dynamic_viscosity=State(1.0e-3),
                                               **water),
                "Miropolskii": miropolskii(net, sweep(net, -0.1, 1.1), 71.0, flow=flow),
                "Bartz": bartz(net, 0.1, flow=flow, throat_converging_radius=0.03, throat_diameter=0.045),
                "Vertical": VerticalPlateConvection(name(), net, wall_temperature=wall, **air),
                "Up": HorizontalPlateConvection(name(), net, wall_temperature=wall, **air),
                "Down": HorizontalPlateConvection(name(), net, wall_temperature=wall, faces_up=False, **air),
            }
            for label, part in parts.items():
                net.track(label, part.convection_coefficient)
            turning = turbine(net, sweep(net, 0.0, 1.0e-4), sweep(net, 50.0e5, 10.0e5))
            net.track("Turbine", turning.efficiency)
            net.track("Turbine enthalpy", turning.discharge_total_enthalpy)
            gas = orifice(net, 2.0e5, sweep(net, 3.0e5, 0.5e5), downstream_total_temperature=State(900.0),
                          downstream_static_enthalpy=State(9.0e5), downstream_static_temperature=State(890.0))
            net.track("Orifice", gas.mass_flow)
            net.track("Orifice enthalpy", gas.total_enthalpy)
            result = solved(net, "compiled" if compiled else "python", t_final=1.0, dt=0.02)
            runs[compiled] = {label: tracked(result, label) for label in result["tracked"]}
        finally:
            runtime.COMPILED = before
    for label, values in runs[True].items():
        assert np.all(np.isfinite(values)), label
        np.testing.assert_allclose(values, runs[False][label], rtol=1e-12, atol=1e-12, err_msg=label)
        if "enthalpy" not in label and label != "Orifice":
            assert np.all(values >= 0.0), label
    values = runs[True]
    # No flow: the laminar value of a pipe, and nothing where a correlation is all there is.
    for label in ("Gnielinski", "Petukhov", "SiederTate", "DittusBoelter"):
        assert values[label][0] == pytest.approx(3.66 * 0.6 / 0.01, rel=1e-12)
        assert np.all(np.diff(values[label]) >= 0.0), label
    assert values["Miropolskii"][0] == 0.0 and values["Bartz"][0] == 0.0
    # The plates carry nothing where the wall is as warm as the air: half way.
    for label in ("Vertical", "Up", "Down"):
        assert values[label][25] < values[label][0] and values[label][25] < values[label][-1]
    # A cold plate that faces down is stirred as a hot one that faces up is.
    assert values["Down"][0] > values["Up"][0] and values["Up"][-1] > values["Down"][-1]
    assert values["Turbine"][0] == 0.0 and values["Turbine"][-1] > 0.0
    assert values["Turbine enthalpy"][0] == 1.2e6
    # The orifice flows back at first, as gas of the downstream side, and forward at the end.
    assert values["Orifice"][0] < 0.0 < values["Orifice"][-1]
    assert values["Orifice enthalpy"][0] > 9.0e5 and values["Orifice enthalpy"][-1] < 4.0e5
