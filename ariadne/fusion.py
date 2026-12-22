"""Error-state-free planar EKF that fuses wheels, gyro, learned VO and absolute fixes.

State: x = [x, y, yaw, gyro_bias, cx, cy, cyaw, wheel_scale, sx, sy, syaw]. cx, cy, cyaw are a
*stochastic clone* of the pose at the previous VO keyframe, so a VO delta (a relative
measurement between two frames) is fused correctly with its cross-covariance
instead of being treated as an absolute fix. sx, sy, syaw are the same for the laser scan keyframe. wheel_scale is a correction factor on wheel
distance: a scale error is systematic, so treating it as white noise makes the filter
overconfident on long runs (found by the test campaign: NEES ~100 without it).

Sources and how they enter:
  wheels + gyro   prediction (translation from wheels, rotation from the gyro)
  learned VO      relative update between clone and current pose (``update_vo``)
  laser scans     relative update between scan keyframe and current pose (``update_scan``)
  GNSS            absolute x, y with a chi-square gate (``update_position``):
                  a jammed or spoofed fix that disagrees with odometry is rejected
  known marker    absolute x, y (surveyed point, cross-passage sign, entry gate)

The filter never invents position: ``position_std`` grows until something
absolute arrives, and the link-loss and return logic use it to decide when the
robot must stop instead of moving blind.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import se2

N = 11  # state size
VO, SCAN = 4, 8  # first index of the two pose clones

# chi-square 99 % quantiles, 2 and 3 degrees of freedom
CHI2_99 = {2: 9.21, 3: 11.34}


@dataclass
class FusionConfig:
    wheel_trans_sigma_per_m: float = 0.05  # 1-sigma translation error per metre driven (slip, scale)
    wheel_lat_sigma_per_m: float = 0.02  # lateral slip of tracks per metre
    gyro_noise_density: float = 0.003  # rad/s/sqrt(Hz)
    gyro_bias_walk: float = 1e-4  # rad/s/sqrt(s)
    init_bias_sigma: float = 0.003  # rad/s, before the standstill calibration
    init_pose_sigma: tuple[float, float, float] = (0.05, 0.05, 0.02)
    init_scale_sigma: float = 0.05  # wheel distance scale error (tyre/track wear, slip on the surface)
    scale_walk_per_sqrt_m: float = 0.003  # scale changes as the floor changes
    gate_absolute: bool = True  # reject absolute fixes that fail the chi-square test
    vo_gate: bool = True


@dataclass
class UpdateResult:
    accepted: bool
    nis: float  # normalised innovation squared


@dataclass
class PlanarEKF:
    cfg: FusionConfig = field(default_factory=FusionConfig)

    def __post_init__(self):
        self.x = np.zeros(N)
        s = self.cfg.init_pose_sigma
        self.P = np.diag([s[0] ** 2, s[1] ** 2, s[2] ** 2, self.cfg.init_bias_sigma**2, 0, 0, 0,
                          self.cfg.init_scale_sigma**2, 0, 0, 0]).astype(float)
        self.clone()
        self.clone(SCAN)
        self.distance = 0.0

    # -- state access ---------------------------------------------------------------------
    @property
    def pose(self) -> np.ndarray:
        return self.x[:3].copy()

    @property
    def pose_cov(self) -> np.ndarray:
        return self.P[:3, :3].copy()

    @property
    def position_std(self) -> float:
        """1-sigma radius of the worst direction of the position uncertainty (m)."""
        return float(math.sqrt(max(np.linalg.eigvalsh(self.P[:2, :2]).max(), 0.0)))

    def reset(self, pose: np.ndarray, sigma: tuple[float, float, float] | None = None):
        self.x[:3] = pose
        s = sigma or self.cfg.init_pose_sigma
        self.P[:3, :] = 0
        self.P[:, :3] = 0
        self.P[:3, :3] = np.diag(np.square(s))
        self.clone()
        self.clone(SCAN)

    def clone(self, slot: int = VO):
        """Start a new VO or scan interval: copy the current pose into that clone."""
        i = slice(slot, slot + 3)
        self.x[i] = self.x[:3]
        T = np.eye(N)
        T[i, :] = 0
        T[i, :3] = np.eye(3)
        self.P = T @ self.P @ T.T

    # -- prediction -----------------------------------------------------------------------
    def predict(self, wheel_dist: float, gyro_rate: float, dt: float, wheel_lat: float = 0.0,
                gyro_ok: bool = True, yaw_rate_sigma: float = 0.0):
        """Propagate with wheel distance (m, signed) and gyro yaw rate (rad/s) over dt.

        gyro_ok=False: the gyro has failed and gyro_rate is a fallback (track-differential yaw
        rate). The bias state is not applied and yaw_rate_sigma (rad/s, 1-sigma) is added."""
        c = self.cfg
        dyaw = (gyro_rate - (self.x[3] if gyro_ok else 0.0)) * dt
        raw = wheel_dist
        wheel_dist = raw * (1.0 + self.x[7])  # scale-corrected distance
        # translate along the mid-step heading
        delta = np.array([wheel_dist, wheel_lat, dyaw])
        mid = self.x[:3].copy()
        mid[2] += dyaw / 2
        new = se2.compose(mid, np.array([wheel_dist, wheel_lat, 0.0]))
        new[2] = se2.wrap(self.x[2] + dyaw)
        jx, ju = se2.compose_jacobians(mid, delta)
        F = np.eye(N)
        F[:3, :3] = jx
        if gyro_ok:
            F[2, 3] = -dt  # yaw depends on the bias
            F[0:2, 3] = jx[0:2, 2] * (-dt / 2)
        F[:3, 7] = ju[:, 0] * raw  # pose depends on the scale correction
        G = np.zeros((N, 3))
        G[:3, :] = ju
        d = abs(wheel_dist)
        Q_u = np.diag(
            [
                (c.wheel_trans_sigma_per_m**2) * max(d, 1e-6),
                (c.wheel_lat_sigma_per_m**2) * max(d, 1e-6),
                (c.gyro_noise_density**2) * dt + (yaw_rate_sigma * dt) ** 2,
            ]
        )
        self.x[:3] = new
        self.P = F @ self.P @ F.T + G @ Q_u @ G.T
        self.P[3, 3] += (c.gyro_bias_walk**2) * dt
        self.P[7, 7] += (c.scale_walk_per_sqrt_m**2) * abs(raw)
        self.distance += d

    # -- updates --------------------------------------------------------------------------
    def _update(self, r: np.ndarray, H: np.ndarray, R: np.ndarray, gate: bool, angle_rows=(),
                frozen=()) -> UpdateResult:
        for i in angle_rows:
            r[i] = se2.wrap(r[i])
        S = H @ self.P @ H.T + R
        Si = np.linalg.inv(S)
        nis = float(r @ Si @ r)
        if not math.isfinite(nis):  # NaN passes every comparison below and would destroy the state
            return UpdateResult(False, nis)
        if gate and nis > CHI2_99.get(len(r), 11.34):
            return UpdateResult(False, nis)
        K = self.P @ H.T @ Si
        K[list(frozen)] = 0.0  # states this measurement may not change; the Joseph form below stays valid
        self.x = self.x + K @ r
        self.x[2] = se2.wrap(self.x[2])
        I_KH = np.eye(N) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T  # Joseph form
        return UpdateResult(True, nis)

    def update_vo(self, delta: np.ndarray, cov: np.ndarray, restart: bool = True) -> UpdateResult:
        """Fuse a VO delta measured between the clone and now (in the clone's frame)."""
        res = self._update_relative(VO, delta, cov, self.cfg.vo_gate)
        if restart:
            self.clone()
        return res

    def update_scan(self, delta: np.ndarray, cov: np.ndarray) -> UpdateResult:
        """Fuse a scan-matching delta measured between the scan clone and now. Always gated."""
        return self._update_relative(SCAN, delta, cov, True)

    def _update_relative(self, slot: int, delta: np.ndarray, cov: np.ndarray, gate: bool) -> UpdateResult:
        cpose, pose = self.x[slot:slot + 3], self.x[:3]
        pred = se2.between(cpose, pose)
        th = cpose[2]
        cth, sth = math.cos(th), math.sin(th)
        Rt = np.array([[cth, sth], [-sth, cth]])
        d = pose[:2] - cpose[:2]
        dRt = np.array([[-sth, cth], [-cth, -sth]])
        H = np.zeros((3, N))
        H[0:2, 0:2] = Rt
        H[0:2, slot:slot + 2] = -Rt
        H[0:2, slot + 2] = dRt @ d
        H[2, 2] = 1.0
        H[2, slot + 2] = -1.0
        return self._update(np.asarray(delta, float) - pred, H, np.asarray(cov, float), gate, (2,))

    def hold_still(self, gyro_rate: float, dt: float, gyro_var: float = 0.0) -> UpdateResult:
        """Use instead of ``predict`` while the vehicle is known to stand still: the pose does not
        change (integrating the gyro would add heading noise), only the bias is updated."""
        self.P[3, 3] += (self.cfg.gyro_bias_walk**2) * dt
        return self.update_standstill(gyro_rate, dt, gyro_var)

    def update_standstill(self, gyro_rate: float, dt: float, gyro_var: float = 0.0) -> UpdateResult:
        """Zero-velocity update: while the vehicle is known to stand still, the gyro reads its bias.

        Used for the start-up calibration and again whenever the robot holds (e.g. after a
        link loss), which resets most of the heading drift a cheap MEMS gyro builds up.
        gyro_var: measured sample variance; used when the gyro is noisier than the configured density."""
        H = np.zeros((1, N))
        H[0, 3] = 1.0
        R = np.array([[max(self.cfg.gyro_noise_density**2 / dt, gyro_var)]])
        return self._update(np.array([gyro_rate - self.x[3]]), H, R, gate=False)

    def update_position(self, xy: np.ndarray, cov: np.ndarray, gate: bool | None = None,
                        position_only: bool = False) -> UpdateResult:
        """Absolute position fix (GNSS, surveyed marker, entry gate).

        position_only: for sources that can be spoofed. The fix may move x, y but not heading, gyro
        bias or wheel scale: an error put into those keeps growing after the source is shut out."""
        H = np.zeros((2, N))
        H[0, 0] = H[1, 1] = 1.0
        g = self.cfg.gate_absolute if gate is None else gate
        return self._update(np.asarray(xy, float) - self.x[:2], H, np.asarray(cov, float), g,
                            frozen=(2, 3, 7) if position_only else ())
