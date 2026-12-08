"""Physical plausibility checks on absolute fixes.

Satellite signals do not reach tens of metres underground. A GNSS fix that arrives while
the robot is deep inside a tunnel is a repeater or a spoofer, however well it agrees with
the estimate. The chi-square gate in the EKF catches a fix that jumps; this catches the
slow-walk spoofer that the gate cannot (found by the test campaign: 0 of 24 rejected).
"""

from __future__ import annotations

import math


class SkyGate:
    def __init__(self, max_depth_m: float = 10.0):
        self.max_depth_m = max_depth_m
        self.entry: tuple[float, float] | None = None
        self.rejected = 0

    def set_entry(self, xy) -> None:
        self.entry = (float(xy[0]), float(xy[1]))

    def allow_gnss(self, est_xy) -> bool:
        """True if a satellite fix is physically possible at the estimated position."""
        if self.entry is None:
            return True
        ok = math.dist(self.entry, (float(est_xy[0]), float(est_xy[1]))) <= self.max_depth_m
        if not ok:
            self.rejected += 1
        return ok
