"""Pick camera frame pairs for visual odometry.

A camera that stops must drop out. Comparing its last frame with itself looks like "the robot did
not move" and would be fused as a confident measurement of zero motion.
"""

from __future__ import annotations

import numpy as np


class FramePairer:
    def __init__(self):
        self.new: dict[str, np.ndarray] = {}  # frames received since the last keyframe
        self.prev: dict[str, np.ndarray] = {}
        self.active: list[str] = []  # modalities in the last keyframe

    def add(self, kind: str, frame: np.ndarray) -> None:
        self.new[kind] = frame

    def take(self) -> tuple[dict, dict] | None:
        """Close the interval: (prev, cur) for the modalities present at both ends, which may be
        empty. None if no camera delivered anything: the interval stays open, do not re-clone."""
        if not self.new:
            self.active = []
            return None
        cur, self.new = self.new, {}
        common = [k for k in cur if k in self.prev]
        pair = {k: self.prev[k] for k in common}, {k: cur[k] for k in common}
        self.prev, self.active = cur, sorted(cur)
        return pair
