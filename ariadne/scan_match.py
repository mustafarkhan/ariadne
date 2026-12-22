"""Relative motion from two 2-D laser scans: point-to-line ICP that knows what it cannot see.

Wheels report distance that did not happen (spin) and stay silent about motion that did (sliding
along a wall). The walls themselves tell both cases apart. This module aligns the current scan with
an earlier one, the keyframe, and returns the motion between them with a covariance.

Between two straight parallel walls a scan looks the same anywhere along them, so the motion along
the tunnel cannot be measured. The matcher detects that from the wall directions it has matched,
leaves that direction at the initial guess and reports a very large variance for it, so that the
filter keeps using the wheels there. (Same idea as degeneracy-aware LiDAR registration, e.g.
X-ICP, https://arxiv.org/abs/2211.16335.)

Points are in the robot's base frame, metres. A result is a ``se2`` delta: the pose of the current
scan expressed in the keyframe's frame. No ROS and nothing beyond numpy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import se2

UNOBSERVED_VAR = 100.0  # m^2: "no information" along a direction the walls do not constrain


@dataclass
class ScanMatchConfig:
    max_points: int = 360  # denser scans are thinned out: bounds the run time
    min_points: int = 40
    normal_radius_m: float = 0.3  # neighbourhood for the wall direction at a point
    max_line_rms_m: float = 0.03  # neighbourhoods rougher than this are not walls (corners, clutter)
    max_pair_dist_m: tuple[float, float] = (0.6, 0.25)  # search radius in the first and the last iterations
    iterations: int = 20
    residual_scale_m: float = 0.04  # Cauchy weight scale
    range_sigma_m: float = 0.01  # smallest residual noise believed
    min_inlier_ratio: float = 0.6
    max_rms_m: float = 0.05
    min_information: float = 0.003  # mean squared wall-normal component (0..0.5) a direction needs
    # errors that do not average out over the points: beam spacing, scan distortion, uneven walls
    floor_xy_m: float = 0.005
    floor_yaw_rad: float = 0.01
    pattern_m: float = 0.01  # range error that moves with the scanner instead of staying on the wall
    scale_error: float = 0.01  # per metre of motion between the scans


@dataclass
class Keyframe:
    points: np.ndarray  # (n, 2)
    centre: np.ndarray  # (n, 2) a point on the fitted wall line
    normal: np.ndarray  # (n, 2)
    reach: np.ndarray  # (n,) half the spacing of the points on the wall: far walls are sampled thinly


@dataclass
class MatchResult:
    ok: bool
    reason: str = ""
    delta: np.ndarray | None = None
    cov: np.ndarray | None = None
    observed: bool = False  # both translation directions are constrained by the walls


def scan_to_points(ranges, angles, range_min: float = 0.05, range_max: float = math.inf) -> np.ndarray:
    """Valid returns of a scan as (n, 2) points in the scanner's own frame."""
    r, a = np.asarray(ranges, float), np.asarray(angles, float)
    ok = np.isfinite(r) & (r >= range_min) & (r < range_max)
    return np.stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])], 1)


class ScanMatcher:
    def __init__(self, cfg: ScanMatchConfig | None = None):
        self.cfg = cfg or ScanMatchConfig()

    def _thin(self, points: np.ndarray) -> np.ndarray:
        p = np.asarray(points, float).reshape(-1, 2)
        p = p[np.isfinite(p).all(1)]
        return p[:: max(1, math.ceil(len(p) / self.cfg.max_points))]

    def keyframe(self, points: np.ndarray) -> Keyframe | None:
        """Fit a wall line around every point (ordered by beam angle). None: too little to match."""
        c = self.cfg
        p = self._thin(points)
        n = len(p)
        if n < c.min_points:
            return None
        gap = np.linalg.norm(p - np.roll(p, 1, 0), axis=1)
        gap = np.minimum(gap, np.roll(gap, -1))  # spacing towards the closer neighbour
        radius = np.maximum(c.normal_radius_m, 1.5 * gap)
        d2 = ((p[:, None] - p[None]) ** 2).sum(2)
        w = (d2 <= radius[:, None] ** 2).astype(float)
        k = w.sum(1)
        m = w @ p / k[:, None]
        xx = w @ (p[:, 0] ** 2) / k - m[:, 0] ** 2
        yy = w @ (p[:, 1] ** 2) / k - m[:, 1] ** 2
        xy = w @ (p[:, 0] * p[:, 1]) / k - m[:, 0] * m[:, 1]
        half, diff = (xx + yy) / 2, np.hypot((xx - yy) / 2, xy)
        thick, length = np.maximum(half - diff, 0.0), half + diff  # variance across and along the line
        along = 0.5 * np.arctan2(2 * xy, xx - yy)
        ok = (k >= 3) & (np.sqrt(thick) <= c.max_line_rms_m) & (thick < 0.1 * length)
        if ok.sum() < c.min_points:
            return None
        normal = np.stack([-np.sin(along), np.cos(along)], 1)
        return Keyframe(p[ok], m[ok], normal[ok], 0.6 * gap[ok])

    def match(self, key: Keyframe, points: np.ndarray, guess: np.ndarray) -> MatchResult:
        c = self.cfg
        p = self._thin(points)
        if len(p) < c.min_points:
            return MatchResult(False, "too few returns")
        x = np.asarray(guess, float).copy()
        A = np.eye(3)
        for it in range(c.iterations):
            # shrink the search radius: wide enough for a wrong wheel distance first, then precise
            f = min(1.0, it / (c.iterations / 3))
            reach = c.max_pair_dist_m[0] * (1 - f) + c.max_pair_dist_m[1] * f
            cs, sn = math.cos(x[2]), math.sin(x[2])
            rp = np.stack([cs * p[:, 0] - sn * p[:, 1], sn * p[:, 0] + cs * p[:, 1]], 1)
            q = rp + x[:2]
            d2 = ((q[:, None] - key.points[None]) ** 2).sum(2)
            j = d2.argmin(1)
            pair = d2[np.arange(len(q)), j] <= np.maximum(reach, key.reach[j]) ** 2
            if pair.sum() < c.min_points:
                return MatchResult(False, "too little overlap")
            nrm = key.normal[j[pair]]
            r = ((q[pair] - key.centre[j[pair]]) * nrm).sum(1)
            w = 1.0 / (1.0 + (r / c.residual_scale_m) ** 2)
            # d(residual)/d(x, y, yaw); yaw turns the point about the current scan's origin
            J = np.stack([nrm[:, 0], nrm[:, 1], nrm[:, 1] * rp[pair, 0] - nrm[:, 0] * rp[pair, 1]], 1)
            A = (J * w[:, None]).T @ J
            g = J.T @ (w * r)
            if A[2, 2] < 1e-6:
                return MatchResult(False, "no walls to hold the heading")
            # information on the translation once the yaw has been estimated from the same points
            At = A[:2, :2] - np.outer(A[:2, 2], A[:2, 2]) / A[2, 2]
            lam, vec = np.linalg.eigh(At / w.sum())
            blind = vec[:, lam < c.min_information]
            if blind.shape[1] == 2:
                return MatchResult(False, "no walls to hold the position")
            U = np.zeros((3, 3))
            U[:2, :2] = blind @ blind.T
            step = np.linalg.solve(A + 1e9 * U, -g)  # no step along the blind direction
            x[:2] += step[:2]
            x[2] = se2.wrap(x[2] + step[2])
            if not np.isfinite(x).all():
                return MatchResult(False, "diverged")
            if f >= 1.0 and np.abs(step).max() < 1e-4:
                break
        good = np.abs(r) < 3 * c.residual_scale_m
        if good.sum() < c.min_inlier_ratio * len(p):
            return MatchResult(False, "scans do not agree")
        rms = float(np.sqrt(np.mean(r[good] ** 2)))
        if rms > c.max_rms_m:
            return MatchResult(False, "scans do not agree")
        cov = max(rms, c.range_sigma_m) ** 2 * np.linalg.inv(A + 1e9 * U)
        s2 = c.floor_xy_m**2 + (c.scale_error * math.hypot(x[0], x[1])) ** 2
        cov += np.diag([s2, s2, c.floor_yaw_rad**2]) + UNOBSERVED_VAR * U
        # An error pattern that travels with the scanner looks like "no motion". It is the same in every
        # scan, so it does not average out, and it weighs most where few walls oppose the motion.
        cov[:2, :2] += c.pattern_m**2 * (vec / np.maximum(lam, c.min_information)) @ vec.T
        return MatchResult(True, "", x, cov, observed=blind.shape[1] == 0)
