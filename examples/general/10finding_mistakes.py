"""
Finding mistakes example.

A model that does not solve, or that solves to something odd, usually has a
small mistake in it. This example builds one with a mistake on purpose, and shows
three ways to find out more:

    1. network.check() reads the equations and says what is wrong with them.
    2. solve(compile=False) runs every component in plain Python, so a print or
       a breakpoint inside one is reached each time it is evaluated.
    3. self.warning lets a component say that a result is outside of what it is
       good for.

The model is a Wheatstone bridge, the circuit inside most scales and pressure
sensors:

                 top, 5 V
                /        \\
            R1 /          \\ R2
              /            \\
         left ---- meter --- right
              \\            /
            R3 \\          / R4
                \\        /
                 ground, 0 V

What flows into the left and the right corner must flow out again. That is two
equations, for the two voltages that are not known. The reading of the bridge is
the voltage between the two corners, and is zero where R1 / R3 = R2 / R4.
"""

from fullflow import *


# ---------------------------------------------------------------------------
# Resistor
# ---------------------------------------------------------------------------

class Resistor(Component):
    """A resistor that says so when it gets too hot."""

    talk = False    # print each evaluation

    def __init__(
        self,
        name,
        network,
        from_voltage,
        to_voltage,
        resistance,
        largest_power=0.25,
        current=None,
        power=None,
    ):
        self.setup()

    def evaluate_states(self):
        drop = self.from_voltage.value - self.to_voltage.value
        self.current.value = drop / self.resistance.value
        self.power.value = drop * self.current.value

        if self.talk:
            print(f"    {self.name}: {drop:.4f} V, {1000 * self.current.value:.4f} mA")

        if self.power.value > self.largest_power.value:
            self.warning = "More power than this resistor can take."


# ---------------------------------------------------------------------------
# Bridge
# ---------------------------------------------------------------------------

def bridge(supply, with_mistake=False):
    """A bridge whose fourth resistor is the one that senses something."""
    network = Network("Wheatstone Bridge")
    top, left, right = State(supply), State(0.5 * supply), State(0.5 * supply)
    ground = State(0.0)

    r1 = Resistor("R1", network, top, left, 350.0)
    r2 = Resistor("R2", network, top, right, 350.0)
    r3 = Resistor("R3", network, left, ground, 350.0)
    r4 = Resistor("R4", network, right, ground, 353.5)
    meter = Resistor("Meter", network, left, right, 1.0e6)

    Balance("Left Corner", network, variable=left, function=r1.current - r3.current - meter.current)

    if with_mistake:
        # Written for the left corner a second time, where the right one was meant.
        Balance("Right Corner", network, variable=right, function=r3.current + meter.current - r1.current)
    else:
        Balance("Right Corner", network, variable=right, function=r2.current + meter.current - r4.current)

    return network, left, right, r4


# ---------------------------------------------------------------------------
# 1. Ask what is wrong
# ---------------------------------------------------------------------------

print("The bridge with a mistake:")
network, left, right, sensor = bridge(supply=5.0, with_mistake=True)
network.check()

print("\nThe bridge as it should be:")
network, left, right, sensor = bridge(supply=5.0)
network.check()


# ---------------------------------------------------------------------------
# 2. Watch the components while they are solved
# ---------------------------------------------------------------------------

# Without compile=False, a solve may run on compiled code, where nothing is printed.
print("\nWhat R4 is asked while the bridge is solved:")
sensor.talk = True
SteadyState(network).solve(compile=False)

reading = right.value - left.value
exact = 5.0 * (353.5 / (350.0 + 353.5) - 0.5)
print(f"\nReading: {1000 * reading:.3f} mV, and {1000 * exact:.3f} mV for a perfect meter")


# ---------------------------------------------------------------------------
# 3. Let the components speak up
# ---------------------------------------------------------------------------

# A higher voltage gives a larger reading, until the resistors get too hot. Each
# one that does is named in a warning when the solve ends.
print("\nThe same bridge at 24 V:")
network, left, right, sensor = bridge(supply=24.0)
SteadyState(network).solve()
print(f"Reading: {1000 * (right.value - left.value):.1f} mV, but see the warnings")
