"""Everything the odometry node decides, without ROS: sensor timeouts, fallbacks, standstill,
stall handling and the checks on absolute fixes. The ROS node only converts messages.

Rule: a sensor that goes quiet must never leave a frozen pose with a small uncertainty behind,
because the link-loss supervisor uses that uncertainty to decide whether the robot may drive.

  gyro quiet     yaw comes from the wheel odometry's turn rate, with a much larger sigma
  wheels quiet   the robot may still be moving: the position sigma grows by an assumed speed x time
  stall          wheel distance is ignored, and half of it is added to the position sigma

Two clocks: ``now`` is the receiver's clock and is only used to notice silence; ``stamp`` is the
IMU message time and is used for integration.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .fusion import FusionConfig, PlanarEKF, UpdateResult
from .plausibility import SkyGate
from .stall import StallDetector


@dataclass
class OdometryConfig:
    wheel_timeout_s: float = 0.5
    imu_timeout_s: float = 0.3
    blind_speed: float = 0.5  # m/s assumed while the wheels are quiet (or the last speed, if higher)
    clock_jump_s: float = 5.0  # a larger step is a clock change, not elapsed time (tick runs at 20 Hz)
    standstill_speed: float = 0.01  # m/s and rad/s, from the wheels
    standstill_rate: float = 0.03  # rad/s: largest mean gyro reading still taken for bias
    standstill_s: float = 1.0
    gnss_max_depth_m: float = 10.0


class OdometryCore:
    def __init__(self, cfg: OdometryConfig | None = None, fusion: FusionConfig | None = None):
        self.cfg = cfg or OdometryConfig()
        self.ekf = PlanarEKF(fusion or FusionConfig())
        self.stall = StallDetector()
        self.sky = SkyGate(self.cfg.gnss_max_depth_m)
        self.sky.set_entry(self.ekf.pose[:2])  # where the node starts = the portal
        self.wheel_v = 0.0
        self.wheel_w = 0.0
        self.yaw_rate = 0.0  # best current turn rate, for the published twist
        self.rejected = 0
        self.vo_acc = np.zeros(2)  # (gyro dyaw, wheel dist) since the last VO keyframe
        self._wheel_now: float | None = None
        self._now: float | None = None  # receiver time up to which the state has been propagated
        self._stamp: float | None = None  # IMU time up to which the state has been propagated
        self._imu_now: float | None = None
        self._stall_dist = 0.0
        self._blind_dist = 0.0
        self._still_t = 0.0
        self._still_w: deque[tuple[float, float]] = deque()  # (dt, gyro) while the wheels stand still

    # ---------------------------------------------------------------- status
    @property
    def ready(self) -> bool:
        """False until wheel odometry has been seen: there is no pose worth publishing before."""
        return self._wheel_now is not None

    def wheels_ok(self, now: float) -> bool:
        return self._wheel_now is not None and now - self._wheel_now <= self.cfg.wheel_timeout_s

    def imu_ok(self, now: float) -> bool:
        return self._imu_now is not None and now - self._imu_now <= self.cfg.imu_timeout_s

    # ---------------------------------------------------------------- inputs
    def on_wheel(self, now: float, v: float, w: float = 0.0) -> None:
        if not (math.isfinite(v) and math.isfinite(w)):
            return  # treated as silence: the timeout takes over if it lasts
        self.wheel_v, self.wheel_w = v, w
        self._wheel_now = now
        if self._now is None:
            self._now = now

    def on_imu(self, now: float, stamp: float, gyro_z: float) -> None:
        if not (math.isfinite(gyro_z) and math.isfinite(stamp)):
            return
        self._imu_now = now
        last, self._now = self._stamp, now
        if last is None or not self.ready or not -1.0 < stamp - last < self.cfg.clock_jump_s:
            # first sample, or the clock changed
            self._stamp = stamp
            return
        dt = stamp - last
        if dt <= 0:
            return  # duplicate, or already covered by the fallback in tick()
        self._stamp = stamp
        # one sample cannot stand for a long gap
        self._propagate(now, dt, gyro_z if dt <= self.cfg.imu_timeout_s else None)

    def tick(self, now: float) -> None:
        """Call regularly (20 Hz). Takes over the propagation when the IMU has gone quiet."""
        if self._now is None or self.imu_ok(now):
            return
        dt = now - self._now
        if not 0 <= dt < self.cfg.clock_jump_s:  # e.g. sim time not received yet, or reset
            self._now = now
            return
        if dt == 0:
            return
        self._now = now
        if self._stamp is not None:
            self._stamp += dt  # late samples from this interval must not be integrated again
        self._propagate(now, dt, None)

    def on_scan(self, t: float, ranges, angles) -> bool:
        return self.stall.update_scan(t, ranges, angles)

    def on_fix(self, xy, sigma: float, is_gnss: bool) -> tuple[UpdateResult, str]:
        """Absolute fix. Returns the result and, when rejected, the reason."""
        if is_gnss and not self.sky.allow_gnss(self.ekf.pose[:2]):
            self.rejected += 1
            return UpdateResult(False, float("nan")), "satellite fix deep underground: repeater or spoofer"
        r = self.ekf.update_position(np.asarray(xy, float), np.eye(2) * sigma**2, position_only=is_gnss)
        if not r.accepted:
            self.rejected += 1
            return r, f"disagrees with odometry (NIS {r.nis:.1f}): jammed, spoofed or wrong marker?"
        if not is_gnss:
            self.sky.reanchor(self.ekf.pose[:2])  # a surveyed marker is trusted to correct the depth
        return r, ""

    # ---------------------------------------------------------------- propagation
    def _add_position_sigma(self, before: float, after: float) -> None:
        """Grow the position sigma from ``before`` to ``after`` metres (one systematic error, so the
        sigma grows with the distance and not with its square root)."""
        add = after**2 - before**2
        self.ekf.P[0, 0] += add
        self.ekf.P[1, 1] += add

    def _propagate(self, now: float, dt: float, gyro: float | None) -> None:
        wheels = self.wheels_ok(now)
        v = self.wheel_v if wheels else 0.0
        w = gyro if gyro is not None else (self.wheel_w if wheels else 0.0)
        dist = v * dt
        self.stall.add_wheel(dist, (w - float(self.ekf.x[3]) if gyro is not None else w) * dt)
        if self.stall.stalled:
            # up to half of the claimed distance may be real motion we cannot see
            d0, self._stall_dist = self._stall_dist, self._stall_dist + abs(dist)
            self._add_position_sigma(0.5 * d0, 0.5 * self._stall_dist)
            dist = 0.0
        else:
            self._stall_dist = 0.0
        if wheels:
            self._blind_dist = 0.0
        else:
            d0 = self._blind_dist
            self._blind_dist += max(abs(self.wheel_v), self.cfg.blind_speed) * dt
            self._add_position_sigma(d0, self._blind_dist)

        if gyro is None:
            self._reset_still()
            self.yaw_rate = w
            # skid makes the wheels' turn rate wrong for as long as a turn lasts, so its error does not
            # average out between steps: treat it as constant over about 1 s, whatever the step
            at_rest = wheels and self.wheel_v == 0.0 and self.wheel_w == 0.0
            sigma = 0.0 if at_rest else (0.15 * abs(w) + 0.05) * math.sqrt(1.0 / dt)
            self.ekf.predict(dist, w, dt, gyro_ok=False, yaw_rate_sigma=sigma)
        elif wheels and self._standing_still(dt, gyro):
            self.yaw_rate = 0.0
            g = np.array([x[1] for x in self._still_w])
            self.ekf.hold_still(gyro, dt, gyro_var=float(g.var()))
        else:
            self.yaw_rate = w - float(self.ekf.x[3])
            self.ekf.predict(dist, w, dt)
        self.sky.propagate(dist, self.yaw_rate, dt)
        self.vo_acc += (w * dt, dist)

    def _reset_still(self) -> None:
        self._still_t = 0.0
        self._still_w.clear()

    def _standing_still(self, dt: float, gyro: float) -> bool:
        """Wheels at rest for ``standstill_s`` and the *mean* gyro reading small. Single samples are
        far noisier than the bias, so they cannot be compared with the threshold."""
        c = self.cfg
        if abs(self.wheel_v) > c.standstill_speed or abs(self.wheel_w) > c.standstill_speed:
            self._reset_still()
            return False
        self._still_w.append((dt, gyro))
        self._still_t += dt
        while len(self._still_w) > 1 and self._still_t - self._still_w[0][0] >= c.standstill_s:
            self._still_t -= self._still_w.popleft()[0]
        if self._still_t < c.standstill_s - 1e-6:
            return False
        return abs(float(np.mean([x[1] for x in self._still_w]))) < c.standstill_rate
