"""Wheel slip seen by the accelerometer.

In a straight tunnel a laser scan shows no forward motion, so nothing contradicts wheels that spin.
But a robot that loses grip slows down while its wheels do not, and one that spins up on the spot has
wheels that speed up while it does not. Either way the change of speed felt by the accelerometer and
the one claimed by the wheels differ for a moment.

This only detects the onset. It cannot measure the distance lost, and it cannot see grip fading
over many seconds (see ``leak_s``). So it never moves the pose: ``OdometryCore`` uses it to let the
position sigma grow until the wheels have been confirmed again.

A collision can stop the robot within milliseconds. The IMU must therefore deliver at least about
200 Hz, or filter before it samples; 50 Hz point samples miss the stop.

Axes follow REP-103: x forward, y left; positive pitch rate = nose going down.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

G = 9.81


@dataclass
class SlipConfig:
    threshold: float = 0.15  # m/s of speed change the wheels do not show
    threshold_share: float = 0.3  # ... or this share of the wheel speed, if larger
    leak_s: float = 1.0  # memory of the speed difference; longer sees slower onsets and drifts more
    level_s: float = 5.0  # how fast sensor bias and slope errors are learned while driving normally
    level_still_s: float = 0.5  # the same at standstill
    pitch_bias_s: float = 20.0  # averaging time of the pitch gyro bias at standstill
    regain_share: float = 0.6  # grip is back once this share of the lost speed has returned
    stop_s: float = 1.0  # wheels at rest this long: the robot is at rest too


class SlipDetector:
    def __init__(self, cfg: SlipConfig | None = None):
        self.cfg = cfg or SlipConfig()
        self.slipping = False
        self.events = 0
        self._v: float | None = None  # wheel speed at the previous sample
        self._level: float | None = None  # accelerometer reading without acceleration: bias + gravity
        self._pitch_bias = 0.0
        self._pitch_t = 0.0  # standstill seen so far
        self._diff = 0.0  # speed felt minus speed claimed, leaky
        self._lost = 0.0
        self._rest = 0.0

    def confirm(self) -> None:
        """Something independent (a scan) agrees with the wheels."""
        self.slipping = False
        self._diff = self._lost = 0.0

    def update(self, dt: float, accel_x: float, pitch_rate: float, wheel_v: float) -> bool:
        c = self.cfg
        if not (math.isfinite(accel_x) and math.isfinite(pitch_rate) and 0 < dt < 1.0):
            return self.slipping
        if self._v is None or self._level is None:
            self._v, self._level = wheel_v, accel_x
            return self.slipping
        dv, self._v = wheel_v - self._v, wheel_v
        self._rest = self._rest + dt if abs(wheel_v) < 0.01 else 0.0
        if self._rest >= c.stop_s:
            k = min(1.0, dt / c.level_still_s)
            self._pitch_t = min(self._pitch_t + dt, c.pitch_bias_s)
            self._pitch_bias += dt / self._pitch_t * (pitch_rate - self._pitch_bias)
            self._level += k * (accel_x - self._level)
            self.confirm()
            return False
        self._level -= G * (pitch_rate - self._pitch_bias) * dt  # nose down: gravity pulls the reading back
        err = accel_x - self._level - dv / dt
        self._level += min(1.0, dt / c.level_s) * err
        self._diff += err * dt - self._diff * dt / c.leak_s
        forward = math.copysign(1.0, wheel_v) if abs(wheel_v) > 0.02 else 0.0
        if not self.slipping:
            limit = max(c.threshold, c.threshold_share * abs(wheel_v))
            if forward and self._diff * forward < -limit:
                self.slipping, self._lost, self._diff = True, -self._diff * forward, 0.0
                self.events += 1
        else:
            if self._diff * forward < 0:  # still losing speed
                self._lost, self._diff = self._lost - self._diff * forward, 0.0
            elif self._diff * forward > c.regain_share * self._lost:
                self.confirm()
        return self.slipping
