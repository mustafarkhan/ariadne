"""Everything the odometry node decides, without ROS: sensor timeouts, fallbacks, standstill,
stall handling and the checks on absolute fixes. The ROS node only converts messages.

Rule: a sensor that goes quiet must never leave a frozen pose with a small uncertainty behind,
because the link-loss supervisor uses that uncertainty to decide whether the robot may drive.

  gyro quiet     yaw comes from the wheel odometry's turn rate, with a much larger sigma
  wheels quiet   the robot may still be moving: the position sigma grows by an assumed speed x time
  stall          wheel distance is ignored, and half of it is added to the position sigma
  slip           (accelerometer) wheel distance is kept, but most of it is added to the position
                 sigma until grip returns or a scan confirms the wheels

Laser scan matching (``on_scan`` with ``points``) measures the motion the wheels get wrong. It is
checked against the two sensors that fail differently before it may correct anything:
  turn           must agree with the gyro, otherwise the match is wrong and is dropped
  less distance  than the wheels claim is wheel spin: the scan is believed
  more distance  than the wheels claim cannot be spin (something large may be moving past the
                 robot): the position sigma grows by the difference, the position does not move

Two clocks: ``now`` is the receiver's clock and is only used to notice silence; ``stamp`` is the
IMU message time and is used for integration.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from . import se2
from .fusion import SCAN, FusionConfig, PlanarEKF, UpdateResult
from .plausibility import SkyGate
from .scan_match import ScanMatchConfig, ScanMatcher
from .slip import SlipConfig, SlipDetector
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
    slip_sigma_share: float = 0.6  # of the wheel distance claimed while the wheels slip
    # Grip that fades over many seconds escapes the slip detector. Set this above 0 to also distrust this
    # share of the wheel distance no scan or fix has confirmed; the robot then holds sooner in straight tunnels.
    unverified_sigma_share: float = 0.0
    # laser scan matching: a new keyframe after this much motion, or after key_s while the wheels turn
    # (few, long intervals: the errors that do not average out come once per keyframe)
    key_dist_m: float = 1.0
    key_yaw_rad: float = 0.5
    key_s: float = 3.0
    # the wheels are taken to be wrong when scan and wheels disagree by more than this ...
    slip_gap_m: float = 0.08
    slip_gap_per_m: float = 0.05  # ... plus this per metre the wheels claim
    scan_yaw_tol_rad: float = 0.05  # largest disagreement with the gyro over one keyframe interval
    scan_overshoot: float = 0.2  # share by which a match may exceed the wheel distance ...
    scan_overshoot_m: float = 0.08  # ... plus this
    scan_max_failures: int = 3  # in a row, then start again from a new keyframe


class OdometryCore:
    def __init__(self, cfg: OdometryConfig | None = None, fusion: FusionConfig | None = None,
                 matching: ScanMatchConfig | None = None,
                 slip: SlipConfig | None = None):
        self.cfg = cfg or OdometryConfig()
        self.ekf = PlanarEKF(fusion or FusionConfig())
        self.stall = StallDetector()
        self.slip = SlipDetector(slip)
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
        self._slip_dist = 0.0
        self.unverified_m = 0.0  # wheel distance since a scan or fix last confirmed the position
        self._blind_dist = 0.0
        self._still_t = 0.0
        self._still_w: deque[tuple[float, float]] = deque()  # (dt, gyro) while the wheels stand still
        self.matcher = ScanMatcher(matching)
        self.scan_updates = 0  # matches fused
        self.scan_slips = 0  # of those, how often the wheels had claimed too much
        self.scan_rejected = 0
        self.scan_note = "no scan yet"
        self._dr = np.zeros(3)  # wheels + gyro alone, to relate scan times to the present
        self._dr_log: deque[tuple[float, np.ndarray, float]] = deque(maxlen=100)  # (stamp, _dr, wheel path)
        self._gyro_used = False
        self._path = 0.0  # distance the wheels claim, stalled or not
        self._key: dict | None = None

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

    def on_imu(self, now: float, stamp: float, gyro_z: float, accel_x: float | None = None,
               pitch_rate: float = 0.0) -> None:
        """accel_x (m/s^2, forward, gravity included) and pitch_rate are optional: they enable slip detection."""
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
        if accel_x is not None and self.wheels_ok(now):
            self.slip.update(dt, accel_x, pitch_rate, self.wheel_v)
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

    def on_scan(self, t: float, ranges, angles, points=None) -> bool:
        """One laser scan. ``ranges``/``angles`` feed the stall detector (0 = forward); ``points``, the
        same returns in the base frame as (n, 2), also switch on scan matching. Returns stalled."""
        stalled = self.stall.update_scan(t, ranges, angles)
        if points is not None and self._stamp is not None:
            self._match_scan(t, points)
        return stalled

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
        self._stall_dist = self._slip_dist = self._blind_dist = self.unverified_m = 0.0
        return r, ""

    # ---------------------------------------------------------------- laser scan matching
    def _at(self, stamp: float) -> tuple[np.ndarray, float] | None:
        """Dead-reckoned pose and wheel path when the scan was taken (scans arrive late)."""
        log = self._dr_log
        if not log or stamp < log[0][0] - 0.1 or stamp > log[-1][0] + self.cfg.imu_timeout_s:
            return None
        for s, dr, path in reversed(log):
            if s <= stamp:
                return dr, path
        return log[0][1], log[0][2]

    def _set_key(self, stamp: float, points, dr: np.ndarray, path: float) -> None:
        self.ekf.clone(SCAN)
        scan = self.matcher.keyframe(points)
        self._key = None if scan is None else {
            "scan": scan, "t": stamp, "path": path, "lag": se2.between(self._dr, dr),
            "dr": dr, "last": np.zeros(3), "last_dr": dr, "failures": 0}
        if scan is None:
            self.scan_note = "too few walls in view"

    def _match_scan(self, stamp: float, points) -> None:
        c = self.cfg
        at = self._at(stamp)
        if at is None:
            self.scan_note = "scan time does not fit the IMU time"
            self._key = None
            return
        dr, path = at
        k = self._key
        if k is None or not 0 <= stamp - k["t"] < c.clock_jump_s:
            self._set_key(stamp, points, dr, path)
            return
        # start from the previous match, which stays right while the wheels are wrong
        guess = se2.compose(k["last"], se2.between(k["last_dr"], dr))
        m = self.matcher.match(k["scan"], points, guess)
        if not m.ok:
            self.scan_note = m.reason
            k["failures"] += 1
            if k["failures"] >= c.scan_max_failures:
                self.scan_rejected += 1
                self._set_key(stamp, points, dr, path)
            return
        k["failures"] = 0
        k["last"], k["last_dr"] = m.delta, dr
        claimed = path - k["path"]
        moved = math.hypot(m.delta[0], m.delta[1])
        dead_reckoned = se2.between(k["dr"], dr)
        agree = (math.dist(m.delta[:2], dead_reckoned[:2]) <= self._slip_gap(claimed)
                 and abs(se2.wrap(m.delta[2] - dead_reckoned[2])) <= c.scan_yaw_tol_rad)
        if agree and moved < c.key_dist_m and abs(m.delta[2]) < c.key_yaw_rad and claimed < 2 * c.key_dist_m and (
                stamp - k["t"] < c.key_s or claimed < 0.02):
            return
        self._fuse_match(m, claimed)
        self._set_key(stamp, points, dr, path)

    def _slip_gap(self, claimed: float) -> float:
        return self.cfg.slip_gap_m + self.cfg.slip_gap_per_m * claimed

    def _fuse_match(self, m, claimed: float) -> None:
        c = self.cfg
        # from "keyframe scan to this scan" to "clone to now": both scans are a little old
        delta = se2.compose(se2.compose(self._key["lag"], m.delta), se2.between(self._key["last_dr"], self._dr))
        pred = se2.between(self.ekf.x[SCAN:SCAN + 3], self.ekf.x[:3])
        if abs(se2.wrap(delta[2] - pred[2])) > c.scan_yaw_tol_rad and self._gyro_used:
            self.scan_rejected += 1
            self.scan_note = "turn disagrees with the gyro"
            return
        # what the walls can tell about the disagreement in distance
        seen = np.eye(2) if m.observed else self._seen(m.cov)
        gap = float(np.linalg.norm(seen @ (delta[:2] - pred[:2])))
        slip = gap > self._slip_gap(claimed)
        if slip:
            if float(np.linalg.norm(seen @ delta[:2])) > (1 + c.scan_overshoot) * claimed + c.scan_overshoot_m:
                self._add_position_sigma(0.0, gap)
                self.scan_rejected += 1
                self.scan_note = "walls moved more than the wheels"
                return
            self._add_position_sigma(0.0, 3 * gap)  # the prediction is void: let the scan decide
        if not self.ekf.update_scan(delta, m.cov).accepted:
            self._add_position_sigma(0.0, gap)
            self.scan_rejected += 1
            self.scan_note = "disagrees with the odometry"
            return
        self.scan_slips += slip
        self.scan_updates += 1
        self.scan_note = "ok" if m.observed else "ok, distance along the tunnel from the wheels"
        if m.observed and not slip:
            self.slip.confirm()
        if m.observed:  # the motion since the keyframe is known: nothing left to be unsure about
            self._stall_dist = self._slip_dist = self._blind_dist = self.unverified_m = 0.0

    @staticmethod
    def _seen(cov: np.ndarray) -> np.ndarray:
        """Projector onto the translation direction the walls do constrain."""
        _, v = np.linalg.eigh(cov[:2, :2])
        return np.outer(v[:, 0], v[:, 0])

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
        # while the wheels are silent, the most the robot may have moved: bounds what a scan may claim
        self._path += abs(dist) if wheels else max(abs(self.wheel_v), self.cfg.blind_speed) * dt
        self.stall.add_wheel(dist, (w - float(self.ekf.x[3]) if gyro is not None else w) * dt)
        if self.stall.stalled:
            # up to half of the claimed distance may be real motion we cannot see
            d0, self._stall_dist = self._stall_dist, self._stall_dist + abs(dist)
            self._add_position_sigma(0.5 * d0, 0.5 * self._stall_dist)
            dist = 0.0
        else:
            self._stall_dist = 0.0
        if self.slip.slipping:
            d0, self._slip_dist = self._slip_dist, self._slip_dist + abs(dist)
            self._add_distance_sigma(d0, self._slip_dist, self.cfg.slip_sigma_share)
        else:
            self._slip_dist = 0.0
        u0, self.unverified_m = self.unverified_m, self.unverified_m + abs(dist)
        self._add_distance_sigma(u0, self.unverified_m, self.cfg.unverified_sigma_share)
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
        self._dr = se2.compose(self._dr, np.array([dist, 0.0, self.yaw_rate * dt]))
        self._gyro_used = gyro is not None
        if self._stamp is not None:
            self._dr_log.append((self._stamp, self._dr, self._path))

    def _add_distance_sigma(self, before: float, after: float, share: float) -> None:
        """The same along the heading only: slip falsifies the distance, not the side."""
        th = float(self.ekf.x[2])
        u = np.array([math.cos(th), math.sin(th)])
        self.ekf.P[:2, :2] += share**2 * (after**2 - before**2) * np.outer(u, u)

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
