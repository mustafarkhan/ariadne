"""Laser scan geometry, without ROS imports so that it can be tested alone."""

from __future__ import annotations

import numpy as np


def to_base_frame(points: np.ndarray, translation, quaternion) -> np.ndarray:
    """Scanner-frame points (n, 2) -> base-frame points (n, 2), dropping height.

    Uses the full 3-D rotation (x, y, z, w), so a scanner mounted upside down is handled too."""
    x, y, z, w = quaternion
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z)]])
    return np.asarray(points, float).reshape(-1, 2) @ r.T + np.asarray(translation, float)[:2]
