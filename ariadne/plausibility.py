"""Physical plausibility checks on absolute fixes.

Satellite signals do not reach tens of metres underground. A GNSS fix that arrives while
the robot is deep inside a tunnel is a repeater or a spoofer, however well it agrees with
the estimate. The chi-square gate in the EKF catches a fix that jumps; this catches the
slow-walk spoofer that the gate cannot (found by the test campaign: 0 of 24 rejected).

The depth must not be judged on the fused estimate alone. A spoofer that starts near the portal
can hold that estimate back while the robot drives on, so it never looks deep. ``propagate``
therefore keeps a second position from wheels and gyro that no satellite fix can move.
"""

from __future__ import annotations

import math

import numpy as np

from . import se2


class SkyGate:
    def __init__(self, max_depth_m: float = 10.0):
        self.max_depth_m = max_depth_m
        self.entry: tuple[float, float] | None = None
        self.rejected = 0
        self.dead_reckoned = np.zeros(3)  # relative to the entry

    def set_entry(self, xy) -> None:
        self.entry = (float(xy[0]), float(xy[1]))
        self.dead_reckoned = np.zeros(3)

    def propagate(self, dist: float, yaw_rate: float, dt: float) -> None:
        """Wheel distance (m) and bias-corrected yaw rate (rad/s) over dt."""
        self.dead_reckoned = se2.compose(self.dead_reckoned, np.array([dist, 0.0, yaw_rate * dt]))

    def reanchor(self, xy) -> None:
        """Correct the independent position from a trusted, non-satellite source (surveyed marker)."""
        if self.entry is not None:
            rel = np.array([float(xy[0]) - self.entry[0], float(xy[1]) - self.entry[1]])
            depth = float(np.hypot(*self.dead_reckoned[:2]))
            # only the depth matters here, and the two frames may differ in heading: keep the direction
            u = self.dead_reckoned[:2] / depth if depth > 1e-6 else np.array([1.0, 0.0])
            self.dead_reckoned[:2] = u * float(np.hypot(*rel))

    def allow_gnss(self, est_xy) -> bool:
        """True if a satellite fix is physically possible at the estimated position."""
        if self.entry is None:
            return True
        depth = max(math.dist(self.entry, (float(est_xy[0]), float(est_xy[1]))),
                    float(np.hypot(*self.dead_reckoned[:2])))
        ok = depth <= self.max_depth_m
        if not ok:
            self.rejected += 1
        return ok
