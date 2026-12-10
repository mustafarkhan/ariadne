"""Wheel-spin / stall detection from a range scan.

Tracks and wheels keep reporting distance when the robot is wedged against a wall or spinning
in mud. Wheels + gyro cannot see this (found by the test campaign and the Gazebo runs: the
estimate ran 13-30 m away while the robot sat still). A range scan can: if there is an obstacle
close ahead and the wheels say we drove towards it, its range must shrink. If it does not,
the wheels are lying.

The check is deliberately conservative. It only looks at returns inside the robot's own swept
path (a corridor as wide as the robot, straight ahead), so a side wall seen at a shallow angle,
whose range does not shrink as the robot drives alongside it, cannot fake a stall (it did, in the
first Gazebo runs). It only decides when something is close in that path, and it needs the
disagreement to last `hold_s` before it reports a stall.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class StallConfig:
    corridor_half_width: float = 0.35  # m, half the robot's swept width (tracks included)
    near_m: float = 1.5  # only decide when the nearest return ahead is closer than this
    min_wheel_m: float = 0.05  # wheels must claim at least this much travel over the window
    max_ratio: float = 0.25  # observed approach / wheel distance below this = not moving
    hold_s: float = 0.6  # disagreement must persist this long
    release_s: float = 0.4


class StallDetector:
    def __init__(self, cfg: StallConfig | None = None):
        self.cfg = cfg or StallConfig()
        self.prev = None  # (t, front_range)
        self.wheel_acc = 0.0
        self.bad_since = None
        self.good_since = None
        self.stalled = False
        self.events = 0

    def add_wheel(self, dist: float) -> None:
        """Signed wheel distance since the last call (m)."""
        self.wheel_acc += dist

    @staticmethod
    def front_range(ranges: np.ndarray, angles: np.ndarray, half_width: float) -> float:
        """Distance ahead to the nearest obstacle inside the robot's swept corridor."""
        r = np.asarray(ranges, float)
        a = np.asarray(angles, float)
        ok = np.isfinite(r) & (r > 0.05)
        x, y = r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])
        sel = (x > 0) & (np.abs(y) <= half_width)
        return float(np.percentile(x[sel], 10)) if sel.sum() >= 3 else float("inf")

    def update_scan(self, t: float, ranges, angles) -> bool:
        """Feed one scan (ranges and beam angles in the robot frame, 0 = forward). Returns stalled."""
        c = self.cfg
        fr = self.front_range(ranges, angles, c.corridor_half_width)
        if self.prev is None:
            self.prev = (t, fr)
            self.wheel_acc = 0.0
            return self.stalled
        t0, fr0 = self.prev
        wheel = self.wheel_acc
        decided = None
        if np.isfinite(fr) and np.isfinite(fr0) and min(fr, fr0) < c.near_m and wheel > c.min_wheel_m:
            approach = fr0 - fr
            decided = approach < c.max_ratio * wheel  # wheels say forward, the wall did not come closer
        elif abs(wheel) <= c.min_wheel_m / 2:
            decided = False  # not driving: nothing to contradict
        elif wheel > c.min_wheel_m and not (np.isfinite(fr) and fr < c.near_m) and not (np.isfinite(fr0) and fr0 < c.near_m):
            # driving with nothing close in the swept path: a wedge needs something to be wedged
            # against, so the stall cannot persist (it froze the estimate in open space otherwise)
            decided = False
        if decided is True:
            self.good_since = None
            self.bad_since = self.bad_since if self.bad_since is not None else t0
            if not self.stalled and t - self.bad_since >= c.hold_s:
                self.stalled = True
                self.events += 1
        elif decided is False:
            self.bad_since = None
            self.good_since = self.good_since if self.good_since is not None else t
            if self.stalled and t - self.good_since >= c.release_s:
                self.stalled = False
        # only advance the reference when the wheels have moved enough to judge (or time passed)
        if abs(wheel) > c.min_wheel_m or t - t0 > 1.0:
            self.prev = (t, fr)
            self.wheel_acc = 0.0
        return self.stalled
