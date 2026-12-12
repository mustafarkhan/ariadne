"""What the robot does when the radio link drops: a small, testable state machine.

It implements requirement AR-06/AR-07 in docs/SPEC.md ("stop within 1 s, hold
position, attempt re-link; never continue blind") and adds one optional, bounded step:
if the link stays down and the robot's own position is still trustworthy, it
retraces its breadcrumbs towards the last place the link was good, then to the
entry. "Trustworthy" is a number, not a feeling: the fused position 1-sigma must
stay under ``max_position_std_m``. If it does not, the robot holds and waits.

States
  NOMINAL      link up, operator in control
  STOPPING     link lost, commanding zero velocity (must reach standstill <= stop_deadline_s)
  HOLDING      stopped, waiting for the link (``hold_s``)
  RETURNING    driving back along breadcrumbs (only if allowed and the pose is healthy)
  HOLD_SAFE    stopped for good: pose too uncertain, return finished without link, or not allowed
Link back at any point -> NOMINAL (the operator takes over; nothing resumes on its own).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Mode(str, Enum):
    NOMINAL = "NOMINAL"
    STOPPING = "STOPPING"
    HOLDING = "HOLDING"
    RETURNING = "RETURNING"
    HOLD_SAFE = "HOLD_SAFE"


@dataclass
class LinkLossConfig:
    link_lost_after_s: float = 0.5  # no heartbeat for this long = link lost
    stop_deadline_s: float = 1.0  # AR-06
    standstill_speed: float = 0.02  # m/s
    hold_s: float = 30.0  # wait this long for a re-link before returning
    allow_return: bool = True  # operator/mission setting; False = stop and hold only
    max_position_std_m: float = 2.0  # never drive back with a worse position estimate
    return_tolerance_m: float = 1.0


@dataclass
class Command:
    mode: Mode
    stop: bool  # True: command zero velocity
    follow_route: bool  # True: drive the return route
    reason: str = ""


class LinkLossSupervisor:
    def __init__(self, cfg: LinkLossConfig | None = None):
        self.cfg = cfg or LinkLossConfig()
        self.mode = Mode.NOMINAL
        self.t_lost: float | None = None
        self.t_stopped: float | None = None
        self.last_heartbeat: float | None = None
        self.stop_violation = False  # set if standstill took longer than the deadline

    def heartbeat(self, t: float):
        self.last_heartbeat = t

    def step(self, t: float, speed: float, position_std: float, dist_to_target: float | None) -> Command:
        c = self.cfg
        link_up = self.last_heartbeat is not None and (t - self.last_heartbeat) <= c.link_lost_after_s
        if link_up:
            if self.mode != Mode.NOMINAL:
                self.mode, self.t_lost, self.t_stopped = Mode.NOMINAL, None, None
            return Command(Mode.NOMINAL, False, False, "link up")

        if self.mode == Mode.NOMINAL:
            self.mode, self.t_lost = Mode.STOPPING, t
        if self.mode == Mode.STOPPING:
            if abs(speed) <= c.standstill_speed:
                self.mode, self.t_stopped = Mode.HOLDING, t
                if t - self.t_lost > c.stop_deadline_s:
                    self.stop_violation = True
            else:
                return Command(Mode.STOPPING, True, False, "link lost: stopping")
        if self.mode == Mode.HOLDING:
            if t - self.t_stopped < c.hold_s:
                return Command(Mode.HOLDING, True, False, "holding for re-link")
            if not c.allow_return:
                self.mode = Mode.HOLD_SAFE
            elif position_std > c.max_position_std_m:
                self.mode = Mode.HOLD_SAFE
                return Command(Mode.HOLD_SAFE, True, False, f"position too uncertain ({position_std:.2f} m)")
            else:
                self.mode = Mode.RETURNING
        if self.mode == Mode.RETURNING:
            if position_std > c.max_position_std_m:
                self.mode = Mode.HOLD_SAFE
                return Command(Mode.HOLD_SAFE, True, False, f"position too uncertain ({position_std:.2f} m)")
            if dist_to_target is not None and dist_to_target <= c.return_tolerance_m:
                self.mode = Mode.HOLD_SAFE
                return Command(Mode.HOLD_SAFE, True, False, "reached return target, waiting for link")
            return Command(Mode.RETURNING, False, True, "returning along breadcrumbs")
        return Command(Mode.HOLD_SAFE, True, False, "holding safe")
