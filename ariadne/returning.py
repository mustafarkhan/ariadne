"""Drives the return route through a goal server such as Nav2, without ROS.

The node sends what ``update`` returns and reports back what became of it. Every goal has a
sequence number, so an answer to an old goal, or one that arrives after the return was stopped,
is recognised and cancelled instead of driving the robot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Goal:
    seq: int
    x: float
    y: float
    yaw: float  # heading along the route, so the robot need not turn at each waypoint


@dataclass
class ReturnDriver:
    step: int = 5  # send every n-th breadcrumb
    reach_m: float = 2.0  # a waypoint this close counts as passed
    retry_s: float = 1.0
    accept_timeout_s: float = 5.0
    max_failures: int = 5  # in a row, without passing a waypoint
    route: list = field(default_factory=list)
    active: bool = False
    k: int = 0
    seq: int = 0
    failures: int = 0
    state: str = "idle"  # idle | pending (sent) | driving (accepted)

    def start(self, route: list) -> None:
        self.route = [np.asarray(p, float)[:2] for p in route]
        self.active = bool(self.route)
        self.k, self.failures, self.state = 0, 0, "idle"
        self._sent_k, self._t_sent, self._t_next = None, 0.0, -math.inf

    def stop(self) -> None:
        self.active = False
        self.state = "idle"

    @property
    def failed(self) -> bool:
        return self.failures >= self.max_failures

    def update(self, xy, t: float) -> Goal | None:
        """The goal to send now, or None if the current one stands."""
        if not self.active or self.failed:
            return None
        last, k = len(self.route) - 1, self.k
        while k < last and math.dist(self.route[k], xy[:2]) <= self.reach_m:
            k = min(last, k + max(1, self.step))
        if k != self.k:
            self.k, self.failures = k, 0
        if self.state == "pending" and t - self._t_sent > self.accept_timeout_s:
            self._fail(t)
            if self.failed:
                return None
        if self._sent_k == self.k and (self.state != "idle" or t < self._t_next):
            return None
        self.seq += 1
        self.state, self._sent_k, self._t_sent = "pending", self.k, t
        return Goal(self.seq, float(self.route[self.k][0]), float(self.route[self.k][1]), self._heading(self.k))

    def on_accepted(self, seq: int, accepted: bool, t: float) -> bool:
        """The server answered. False: this goal is not wanted (any more), cancel it."""
        if not self.active or seq != self.seq:
            return False
        if not accepted:
            self._fail(t)
            return False
        self.state = "driving"
        return True

    def on_result(self, seq: int, succeeded: bool, t: float) -> None:
        if not self.active or seq != self.seq:
            return  # replaced by a newer goal
        if not succeeded:
            self._fail(t)
            return
        self.state, self._t_next = "idle", t + self.retry_s
        if self.k < len(self.route) - 1:
            self.k, self.failures = min(len(self.route) - 1, self.k + max(1, self.step)), 0

    def remaining(self, xy) -> list:
        """The part of the route still ahead, starting at the crumb nearest to ``xy``."""
        if not self.route:
            return []
        lo = max(0, self.k - max(1, self.step))
        near = min(range(lo, self.k + 1), key=lambda i: math.dist(self.route[i], xy[:2]))
        return self.route[near:]

    def _fail(self, t: float) -> None:
        self.failures += 1
        self.state, self._t_next = "idle", t + self.retry_s

    def _heading(self, k: int) -> float:
        a, b = (k, k + 1) if k < len(self.route) - 1 else (k - 1, k)
        if a < 0:
            return 0.0
        d = self.route[b] - self.route[a]
        return math.atan2(d[1], d[0])
