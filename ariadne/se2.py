"""Planar rigid-body geometry (SE(2)) for odometry, goal vectors and covariance.

Conventions follow ROS REP-103/REP-105: x forward, y left, yaw counter-clockwise,
all in metres and radians. A *delta* is the motion between two frames expressed
in the earlier frame: (dx, dy, dyaw).

PointNav-VO (Zhao et al., ICCV 2021, Apache-2.0) predicts deltas in Habitat's
camera convention (x right, z backward). ``from_habitat_delta`` converts them,
and ``goal_after_motion`` is the planar equivalent of its ``compute_goal_pos``.
"""

from __future__ import annotations

import math

import numpy as np


def wrap(a: float | np.ndarray) -> float | np.ndarray:
    """Wrap an angle to [-pi, pi)."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def compose(pose: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """pose (x, y, yaw) in the world, delta in the pose's frame -> new pose in the world."""
    x, y, th = pose
    dx, dy, dth = delta
    c, s = math.cos(th), math.sin(th)
    return np.array([x + c * dx - s * dy, y + s * dx + c * dy, wrap(th + dth)])


def between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Delta that takes pose a to pose b, expressed in a's frame (inverse of ``compose``)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([c * dx + s * dy, -s * dx + c * dy, wrap(b[2] - a[2])])


def compose_jacobians(pose: np.ndarray, delta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Jacobians of ``compose`` with respect to pose (J_x) and delta (J_u)."""
    th = pose[2]
    dx, dy = delta[0], delta[1]
    c, s = math.cos(th), math.sin(th)
    jx = np.array([[1.0, 0.0, -s * dx - c * dy], [0.0, 1.0, c * dx - s * dy], [0.0, 0.0, 1.0]])
    ju = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return jx, ju


def from_habitat_delta(dx_right: float, dz_back: float, dyaw: float) -> np.ndarray:
    """PointNav-VO / Habitat local delta (x right, z backward, yaw about up) -> REP-103 delta."""
    return np.array([-dz_back, -dx_right, dyaw])


def goal_after_motion(goal_xy: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Goal position in the robot frame after the robot moved by ``delta``.

    Planar form of PointNav-VO's ``compute_goal_pos``: g' = R(dyaw)^T (g - t).
    """
    dx, dy, dth = delta
    gx, gy = goal_xy[0] - dx, goal_xy[1] - dy
    c, s = math.cos(dth), math.sin(dth)
    return np.array([c * gx + s * gy, -s * gx + c * gy])


def to_polar(goal_xy: np.ndarray) -> tuple[float, float]:
    """Robot-frame goal -> (distance m, bearing rad, positive = to the left)."""
    return float(math.hypot(goal_xy[0], goal_xy[1])), float(math.atan2(goal_xy[1], goal_xy[0]))
