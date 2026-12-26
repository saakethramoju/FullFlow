"""Item 36: what the kinks of a table with straight lines cost."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import Akima1DInterpolator, CubicSpline, PchipInterpolator

points = np.linspace(0.0, 10.0, 100)
values = np.sin(points)
lines, smooth = (lambda t: np.interp(t, points, values)), PchipInterpolator(points, values)

for method in ("Radau", "BDF"):
    for tolerance in (1e-5, 1e-7):
        work = []
        for table in (lines, smooth):
            answer = solve_ivp(lambda t, y: table(t) - y, (0.0, 10.0), [0.0], method, rtol=tolerance, atol=1e-2 * tolerance)
            work.append(answer.nfev + answer.njev)
        print(f"{method:6s} tolerance {tolerance:.0e}: straight lines {work[0]} evaluations, smooth {work[1]}")

print()
between = np.linspace(0.0, 10.0, 5001)
for name, table in (
    ("straight lines", lines),
    ("monotone cubic (PCHIP)", smooth),
    ("modified Akima", Akima1DInterpolator(points, values, method="makima")),
    ("cubic spline, which can overshoot", CubicSpline(points, values)),
):
    error = np.abs(table(between) - np.sin(between))
    print(f"{name:34s} worst error {error.max():.1e}, mean {error.mean():.1e}")
