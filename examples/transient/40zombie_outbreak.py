"""
Zombie outbreak: save a run, and start several futures from it.

Population layout
-----------------

    +-----------+    bitten     +-----------+    knocked out   +-----------+
    |  Humans H | ------------> | Zombies Z | ---------------> |  At rest  |
    +-----------+               +-----------+                  +-----------+
          |                                                          ^
          +---- meet, and the human wins: fight * H * Z -------------+


Model notes
-----------

Time is in days and people are in thousands. Every time a human meets a zombie,
either the human is bitten or the zombie is knocked out:

    human rate  = -bite * H * Z
    zombie rate = (bite - fight) * H * Z

While `fight` is smaller than `bite` the zombies win. The sign of bite - fight
decides who is left at the end, whatever the number of either.

The first ten days are solved once and saved to a file. `load` fills a network
with the same components from that file, the clock included, so each future goes
on from the same day without solving the first days again:

    load(file)             starts at the end of the saved run
    load(file, time=6.0)   starts at an earlier day that the run kept

The last lines check that a run in two parts gives the numbers of one that was
never stopped.
"""

import fullflow.plotting as fplt

from fullflow import *


# -----------------------------------------------------------------------------
# Run options
# -----------------------------------------------------------------------------

dt = 0.05                 # days
saved_days = 10.0
t_final = 40.0            # days
filename = "40zombie_outbreak"
saved_file = "40zombie_outbreak_first_days.h5"


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

humans_at_first = 100.0   # thousands
zombies_at_first = 0.01   # thousands
bite = 0.011              # 1/(day * thousand)
surprised = 0.003         # 1/(day * thousand), how well people fight at first
organized = 0.016         # 1/(day * thousand), how well they fight once they work together


# -----------------------------------------------------------------------------
# Network
# -----------------------------------------------------------------------------

class Outbreak(Component):
    """Humans and zombies that meet in proportion to the number of each."""

    def __init__(self, name, network, humans, zombies, at_rest, fight):
        self.setup()

    @property
    def dynamics(self):
        meetings = self.humans.value * self.zombies.value
        fight = self.fight.value
        return [
            (self.humans, -bite * meetings),
            (self.zombies, (bite - fight) * meetings),
            (self.at_rest, fight * meetings),
        ]


def town():
    """A new network of the town, as it is on the first day."""
    network = Network("Zombie Outbreak")
    outbreak = Outbreak(
        "Outbreak",
        network,
        humans=State(humans_at_first),
        zombies=State(zombies_at_first),
        at_rest=State(0.0),
        fight=State(surprised),
    )
    network.track("Humans [thousands]", outbreak.humans)
    network.track("Zombies [thousands]", outbreak.zombies)
    return network, outbreak


# -----------------------------------------------------------------------------
# The first days, saved to a file
# -----------------------------------------------------------------------------

network, outbreak = town()
Transient(network).solve(dt=dt, t_final=saved_days, filename=saved_file)
print(f"Day {saved_days:.0f}: {outbreak.humans.value:.1f} thousand humans, {outbreak.zombies.value:.1f} thousand zombies\n")


# -----------------------------------------------------------------------------
# Three futures
# -----------------------------------------------------------------------------

futures = {
    "nobody_helps": (surprised, None),
    "organized_on_day_10": (organized, None),
    "organized_on_day_6": (organized, 6.0),
}

for group, (fight, day) in futures.items():
    network, outbreak = town()
    network.load(saved_file, time=day)
    outbreak.fight.value = fight
    Transient(network).solve(dt=dt, t_final=t_final, filename=filename, group=group)
    print(f"{group:<22}{outbreak.humans.value:6.1f} thousand humans left,{outbreak.zombies.value:6.1f} thousand zombies")


# -----------------------------------------------------------------------------
# A run in two parts against one that was never stopped
# -----------------------------------------------------------------------------

network, whole = town()
Transient(network).solve(dt=dt, t_final=t_final)

network, parts = town()
network.load(saved_file)
Transient(network).solve(dt=dt, t_final=t_final)

print(f"\nIn two parts or in one: {abs(parts.humans.value - whole.humans.value):.1e} thousand humans apart")


# -----------------------------------------------------------------------------
# Plot
# -----------------------------------------------------------------------------

first = fplt.open(saved_file).at("Zombie_Outbreak/transient/tracks")
file = fplt.open(filename + ".h5")
traces = [first.trace(y="Humans [thousands]", x="time", name="The first days")]
for group in futures:
    tracks = file.at(f"Zombie_Outbreak/{group}/transient/tracks")
    traces.append(tracks.trace(y="Humans [thousands]", x="time", name=group.replace("_", " ").capitalize()))

first.plot(
    y=traces,
    xlabel="Time [days]",
    ylabel="Humans [thousands]",
    title="Three Futures of One Outbreak",
)
fplt.show()
