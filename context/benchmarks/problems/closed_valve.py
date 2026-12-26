"""Item 34: a DischargeCoefficient with a length, whose valve closes during the run."""

from fullflow import DischargeCoefficient, Network, Sequence, State, Transient


def close(coefficient, area):
    """Flow at the end, for a valve that goes to these values at 0.1 s."""
    network = Network("Valve")
    cd, opening, flow = State(0.6), State(1e-4), State(2.6832815729997477)
    Sequence("Coefficient", network, target=cd, function=lambda t: 0.6 if t < 0.1 else coefficient)
    Sequence("Area", network, target=opening, function=lambda t: 1e-4 if t < 0.1 else area)
    DischargeCoefficient(
        "Valve", network,
        upstream_pressure=State(2e6), downstream_pressure=State(1e6), density=State(1000.0),
        discharge_coefficient=cd, cross_sectional_area=opening, length=1.0, mass_flow=flow,
    )
    Transient(network).solve(dt=0.01, t_final=0.5)
    return flow.value


for name, coefficient, area in (
    ("half open", 0.3, 1e-4),
    ("nearly closed", 1e-9, 1e-4),
    ("closed by coefficient", 0.0, 1e-4),
    ("closed by area", 0.6, 0.0),
):
    try:
        print(f"{name:22s} flow {close(coefficient, area):.6g}")
    except Exception as error:
        print(f"{name:22s} stops: {type(error).__name__}: {str(error).strip().splitlines()[-1].strip()[:80]}")
