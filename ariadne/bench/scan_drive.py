"""Drives ``OdometryCore`` through a procedural tunnel with a simulated laser scanner.

The campaign (``ariadne.bench.sim``) tests the filter without a scanner. This one feeds the same
core that runs on the robot, at sensor rates and with late scans, and can make the wheels lie:

    python -m ariadne.bench.scan_drive --seeds 10

``slide`` is the case found in Gazebo: the robot scrapes along a wall slower than its wheels turn.
"""

from __future__ import annotations

import argparse
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .. import se2
from ..odometry import OdometryCore
from ..slip import SlipConfig
from ..render.world import World, _raycast, make_tunnel
from ..scan_match import scan_to_points
from .environments import ENVIRONMENTS

ANGLES = np.linspace(-math.pi, math.pi, 360)
FAULTS = {  # share of the claimed wheel distance that really happens, between 8 and 14 m
    "none": 1.0, "slide": 0.4, "wedged": 0.0, "fade": 0.4}  # fade: grip is lost over 5 s, not at once


@dataclass
class DriveResult:
    driven_m: float
    error_m: float
    std_m: float
    nees: float  # position, 2 degrees of freedom: 95 % of honest runs are below 5.99
    clearance_m: float  # closest the robot came to a wall
    core: OdometryCore


def simulate_scan(world: World, pose: np.ndarray, rng, max_range: float = 12.0, noise: float = 0.01) -> np.ndarray:
    a = pose[2] + ANGLES
    r, _, _ = _raycast(world, pose, np.stack([np.cos(a), np.sin(a)], 1))
    return np.where(r < max_range, r + rng.normal(0, noise, len(r)), np.inf)


def drive(seed: int, env: str = "service_tunnel", distance: float = 30.0, fault: str = "none", scan: bool = True,
          speed: float = 0.6, accel: bool = True, slip: SlipConfig | None = None, pitch_noise: float = 0.003, latency_s: float = 0.04, scan_hz: float = 10.0) -> DriveResult:
    rng = np.random.default_rng(seed)
    world = make_tunnel(seed, length_m=distance * 1.5 + 20, **ENVIRONMENTS[env].world)
    c = np.asarray(world.centerline)
    # follow the centreline closely: cutting a corner here would drive through a wall
    c = np.vstack([np.linspace(p, q, 9)[:-1] for p, q in zip(c[:-1], c[1:])] + [c[-1:]])
    d0 = c[1] - c[0]
    truth = np.array([*(c[0] + d0 / np.linalg.norm(d0)), math.atan2(d0[1], d0[0])])
    core = OdometryCore(slip=slip)
    core.ekf.reset(truth)
    core.sky.set_entry(truth[:2])
    scale, bias = 1 + rng.normal(0, 0.02), rng.normal(0, 0.002)
    dt, t, travelled, target, stuck_wheel = 0.02, 0.0, 0.0, 1, 0.0
    every, late = round(1 / scan_hz / dt), round(latency_s / dt)
    waiting: deque = deque()
    k, clearance, v_cmd = 0, math.inf, 0.0
    grip, v_true, a_felt, pitch, accel_bias, pitch_bias = 1.0, 0.0, 0.0, 0.0, rng.normal(0, 0.1), rng.normal(0, 0.003)
    while travelled < distance:
        v = w = 0.0
        if t > 5.0:  # stand still first: gyro calibration
            while target < len(c) - 1 and math.dist(truth[:2], c[target]) < 0.6:
                target += 1
            to = c[target] - truth[:2]
            b = float(se2.wrap(math.atan2(to[1], to[0]) - truth[2]))
            v_cmd += float(np.clip(speed * max(0.0, math.cos(b)) - v_cmd, -dt, dt))  # at most 1 m/s^2
            v, w = v_cmd, float(np.clip(2 * b, -0.8, 0.8))
        real = FAULTS[fault] if 8.0 <= travelled < 14.0 else 1.0
        if real == 0.0:  # wedged for 6 m of wheel distance, then free again
            stuck_wheel += v * dt
            real, w = (0.0, 0.0) if stuck_wheel < 6.0 else (1.0, w)
        # vehicles change speed over a few tenths of a second, or over seconds when grip fades
        tau = 2.0 if fault == "fade" else 0.15
        grip += (real - grip) * dt / tau
        if stuck_wheel and stuck_wheel < 6.0:
            grip = 0.0 if grip < 0.02 else grip
        real = grip
        v_new = v * real
        a_felt += ((v_new - v_true) / dt - a_felt) * dt / 0.05
        v_true = v_new
        # uneven floor: ramps up to about 5 degrees and small bumps
        new_pitch = (0.06 * math.sin(travelled / 3.0) * math.sin(travelled / 7.0) + 0.01 * math.sin(travelled * 9.0))
        pitch_rate, pitch = (new_pitch - pitch) / dt, new_pitch
        step = np.array([v * dt * real, rng.normal(0, 0.03) * v * dt, w * dt])
        truth = se2.compose(truth, step)
        travelled += abs(step[0])
        t += dt
        k += 1
        core.on_wheel(t, v * scale, w)
        core.on_imu(t, t, w + bias + rng.normal(0, 0.003 / math.sqrt(dt) * 0.3),
                    a_felt - 9.81 * math.sin(pitch) + accel_bias + rng.normal(0, 0.3) if accel else None,
                    pitch_rate + pitch_bias + rng.normal(0, pitch_noise))
        core.tick(t)
        if k % every == 0:
            clearance = min(clearance, world.dist_to_walls(truth[:2]))
            waiting.append((k + late, t, simulate_scan(world, truth, rng)))
        if waiting and waiting[0][0] <= k:
            _, stamp, r = waiting.popleft()
            core.on_scan(stamp, r, ANGLES, scan_to_points(r, ANGLES) if scan else None)
    e = truth[:2] - core.ekf.pose[:2]
    return DriveResult(travelled, float(np.linalg.norm(e)), core.ekf.position_std,
                       float(e @ np.linalg.solve(core.ekf.P[:2, :2], e)), clearance, core)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--distance", type=float, default=30.0)
    ap.add_argument("--scan-hz", type=float, default=5.0)
    ap.add_argument("--env", nargs="*", default=list(ENVIRONMENTS))
    a = ap.parse_args()
    print("| Environment | Wheels | Median error off, on (m) | Worst on (m) | Median std on (m) | NEES above 5.99, on |")
    print("|---|---|---|---|---|---|")
    for env in a.env:
        for fault in FAULTS:
            # a sharp bend in a narrow tunnel can take the centreline through a wall: not a fair run
            on = [r for r in (drive(s, env, a.distance, fault, True, scan_hz=a.scan_hz) for s in range(a.seeds))
                  if r.clearance_m > 0.3]
            off = [drive(s, env, a.distance, fault, False, scan_hz=a.scan_hz).error_m for s in range(a.seeds)]
            err = [r.error_m for r in on]
            print(f"| {env} | {fault} | {np.median(off):.2f}, {np.median(err):.2f} | {max(err):.2f} | "
                  f"{np.median([r.std_m for r in on]):.2f} | {sum(r.nees > 5.99 for r in on)}/{len(on)} |", flush=True)


if __name__ == "__main__":
    main()
