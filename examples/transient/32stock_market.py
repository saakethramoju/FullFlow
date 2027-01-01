"""
Trend-following traders, market impact, oscillation and boom-bust cycles.

Market layout
-------------

    value investors  ---- buy below fair value, sell above ----+
                                                               |
    trend followers  ---- buy rising prices, sell falling  ----+--> net demand
                          (read price.derivative and           |
                           price.derivative.derivative)        v
                                                       +----------------+
                                                       |  market maker  |
                                                       |  inventory I   |
                                                       +----------------+
                                                               |
                                    price rises when inventory is short
                                                               v
                                                             price P

Model notes
-----------

Time is in trading days. The market maker absorbs the net demand of both
groups into its inventory, sheds inventory over a few days, and moves the
price against its position:

    inventory rate = -net demand - I / shedding_time
    price rate     = -impact * I

Value investors buy when the price is below the fair value F. Trend followers
look at the price trend and at how fast the trend is changing, so they can act
before a turn:

    trend signal = price.derivative + anticipation * price.derivative.derivative
    net demand   = value_strength * (F - P)
                   + trend_strength * tanh(trend signal / signal_scale)

For small moves the price obeys a damped oscillator,

    (1 - impact*k*anticipation) x'' + (1/shedding_time - impact*k) x'
        + impact*value_strength*x = 0,      k = trend_strength / signal_scale,

with x = P - F. With few trend followers the damping term is positive: good
news makes the price overshoot and ring down to the new fair value. When more
trend followers join, the damping turns negative, small swings grow into
bubbles and crashes, and the tanh limit on their orders holds the cycle at a
finite size.
"""

import fullflow.plotting as fplt

from fullflow import *


# -----------------------------------------------------------------------------
# Run options
# -----------------------------------------------------------------------------

dt = 0.1
t_final = 400.0
filename = "32stock_market"


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

impact = 0.05              # $/share per share of market-maker inventory per day
shedding_time = 5.0        # days
value_strength = 1.0       # shares/day per $ of mispricing
signal_scale = 1.0         # $/day
anticipation = 2.0         # days

news_day = 20.0
fair_value_before = 100.0  # $
fair_value_after = 110.0   # $
news_days = [0.0, news_day, news_day + 0.5, t_final]
news_values = [fair_value_before, fair_value_before, fair_value_after, fair_value_after]

crowd_days = [0.0, 150.0, 160.0, t_final]
crowd_strength = [2.0, 2.0, 6.0, 6.0]   # shares/day


# -----------------------------------------------------------------------------
# Network
# -----------------------------------------------------------------------------

Market = Network("Trend Following Market")

price = State(fair_value_before)
inventory = State(0.0)
fair_value = State(fair_value_before)
trend_strength = State(crowd_strength[0])

Sequence(
    "Good News",
    Market,
    target=fair_value,
    times=news_days,
    values=news_values,
)

Sequence(
    "Trend Followers Join",
    Market,
    target=trend_strength,
    times=crowd_days,
    values=crowd_strength,
)

trend = price.derivative
trend_change = price.derivative.derivative
trend_signal = trend + anticipation * trend_change

value_demand = value_strength * (fair_value - price)
trend_demand = trend_strength * (trend_signal / signal_scale).tanh()
net_demand = value_demand + trend_demand


class MarketMaker(Component):
    """Dealer that absorbs net demand and moves the price against its inventory."""

    def __init__(
        self,
        name,
        network,
        price,
        inventory,
        net_demand,
        price_rate=None,
        inventory_rate=None,
    ):
        self.setup()

    def evaluate_states(self):
        self.inventory_rate.value = (
            -self.net_demand.value - self.inventory.value / shedding_time
        )
        self.price_rate.value = -impact * self.inventory.value

    @property
    def dynamics(self):
        return [
            (self.inventory, self.inventory_rate),
            (self.price, self.price_rate),
        ]


MarketMaker(
    "Market Maker",
    Market,
    price=price,
    inventory=inventory,
    net_demand=net_demand,
)


# -----------------------------------------------------------------------------
# Outputs
# -----------------------------------------------------------------------------

Market.track("Price [$]", price)
Market.track("Fair Value [$]", fair_value)
Market.track("Trend [$/day]", trend)
Market.track("Trend Change [$/day^2]", trend_change)
Market.track("Value Investor Demand [shares/day]", value_demand)
Market.track("Trend Follower Demand [shares/day]", trend_demand)


# -----------------------------------------------------------------------------
# Transient solve
# -----------------------------------------------------------------------------

Transient(Market).solve(
    dt=dt,
    t_final=t_final,
    statistics=True,
    filename=filename,
)


# -----------------------------------------------------------------------------
# Plot
# -----------------------------------------------------------------------------

results = fplt.open(filename + ".h5").at("Trend_Following_Market/transient/tracks")

results.plot(
    y=[
        results.trace(y="Price [$]", x="time"),
        results.trace(y="Fair Value [$]", x="time"),
    ],
    y2=[
        results.trace(y="Value Investor Demand [shares/day]", x="time"),
        results.trace(y="Trend Follower Demand [shares/day]", x="time"),
    ],
    xlabel="Time [days]",
    title="Trend Followers, Market Impact and Boom-Bust Cycles",
)
fplt.show()
