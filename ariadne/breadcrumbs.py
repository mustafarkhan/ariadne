"""Breadcrumb trail: the robot's own estimated path, kept so it can drive back out.

A breadcrumb is dropped every ``spacing_m`` of travel. The return route is the
trail reversed, with loops cut out (if the robot came back near an earlier
crumb, the detour between them is skipped), so the way home is never longer
than the way in. In the odometry frame this needs no map and no GNSS: the same
frame the robot drove in is the frame it drives back in, so slowly growing
drift largely cancels over a short return (the robot retraces its own error).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import se2


@dataclass
class Breadcrumbs:
    spacing_m: float = 1.0
    loop_cut_m: float = 1.5  # crumbs closer than this to an earlier one close a loop
    crumbs: list[np.ndarray] = field(default_factory=list)

    def add(self, pose: np.ndarray) -> bool:
        p = np.asarray(pose[:2], float)
        if not self.crumbs or math.dist(p, self.crumbs[-1]) >= self.spacing_m:
            self.crumbs.append(p)
            return True
        return False

    def rejoin(self, remaining: list[np.ndarray], pose: np.ndarray) -> None:
        """A return was interrupted: forget the part of the trail already driven back over.

        ``remaining`` is the rest of the return route, entry last. Otherwise the next return
        would start by driving to the old far end again."""
        if remaining:
            self.crumbs = [np.asarray(p[:2], float) for p in reversed(remaining)]
        self.add(pose)

    @property
    def entry(self) -> np.ndarray | None:
        return self.crumbs[0] if self.crumbs else None

    @property
    def length_m(self) -> float:
        return float(sum(math.dist(a, b) for a, b in zip(self.crumbs, self.crumbs[1:])))

    def return_route(self, from_xy: np.ndarray | None = None) -> list[np.ndarray]:
        """Waypoints from the newest crumb back to the entry, loops removed."""
        if not self.crumbs:
            return []
        route = [self.crumbs[-1] if from_xy is None else np.asarray(from_xy, float)]
        i = len(self.crumbs) - 1
        while i > 0:
            # jump to the earliest crumb within loop_cut_m of where we are now
            here = route[-1]
            j = next((k for k in range(i) if math.dist(self.crumbs[k], here) < self.loop_cut_m), i - 1)
            i = j
            route.append(self.crumbs[i])
        return route

    def goal_vector(self, pose: np.ndarray) -> tuple[float, float]:
        """Entry point as PointNav's goal vector (distance m, bearing rad) from ``pose``."""
        if self.entry is None:
            return 0.0, 0.0
        rel = se2.between(pose, np.array([self.entry[0], self.entry[1], 0.0]))
        return se2.to_polar(rel[:2])
