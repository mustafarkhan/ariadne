"""Closed-loop GNSS-denied mission in a held-out procedural tunnel.

One run:
  1. Portal: GNSS is good for the first ``gnss_portal_m`` metres, then gone.
  2. Outbound: an operator drives ``outbound_m`` metres into the tunnel along its
     centreline (the operator sees video, so the *true* pose steers). Ariadne
     estimates the pose the whole time and drops breadcrumbs.
  3. A spoofed GNSS fix 40 m off arrives mid-tunnel; the filter must reject it.
  4. Link lost at the far end: stop, hold, then return. On the way back the robot
     steers by its *estimated* pose along its own breadcrumbs.
  5. Done when the estimate says it is at the entry. Scored on the truth.

Sensors per 0.2 s step: wheel distance (scale error, noise), gyro (bias, noise),
camera frames (rendered at the true pose under the scenario's condition).
All noise figures are simulation assumptions (``MotionModel``), not hardware data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .. import se2
from ..breadcrumbs import Breadcrumbs
from ..fusion import FusionConfig, PlanarEKF
from ..linkloss import LinkLossConfig, LinkLossSupervisor, Mode
from ..render.world import Camera, World, make_tunnel, render
from ..vo.data import MotionModel


@dataclass
class RunConfig:
    outbound_m: float = 100.0
    speed: float = 0.8  # m/s
    dt: float = 0.2
    gnss_portal_m: float = 5.0
    gnss_sigma: float = 0.5
    spoof_at_m: float = 50.0
    spoof_offset_m: float = 40.0
    hold_s: float = 10.0
    calib_s: float = 10.0  # standstill gyro calibration at the portal
    bias_walk: float = 1e-4  # true gyro bias random walk, rad/s/sqrt(s)
    max_return_m_factor: float = 2.0  # give up if the return drives this much more than the way in
    lookahead: float = 1.5


@dataclass
class RunResult:
    seed: int
    condition: str
    config: str
    outbound_m: float
    outbound_err_m: float  # truth vs estimate at the far end
    return_err_m: float  # true distance to the entry when the robot thinks it is there
    collided: bool
    reached: bool
    spoof_rejected: bool
    final_std_m: float
    held_safe_reason: str = ""
    track_true: list = field(default_factory=list)
    track_est: list = field(default_factory=list)


def _step_truth(pose, v, w, dt, rng, slip_rng):
    """True motion of a tracked vehicle for commanded (v, w): skid on turns, lateral slip."""
    if v == 0.0 and w == 0.0:
        return pose, np.zeros(3)
    dx = v * dt * (1 + slip_rng["fwd"])
    dyaw = w * dt * (1 + slip_rng["yaw"]) + rng.normal(0, 0.002)
    dy = rng.normal(0, 0.004) + 0.05 * abs(dyaw) * np.sign(rng.normal())
    d = np.array([dx, dy, dyaw])
    return se2.compose(pose, d), d


def run_mission(seed: int, condition: str, vo=None, config_name: str = "wheel+gyro",
                rc: RunConfig | None = None, motion: MotionModel | None = None, keep_track: bool = False,
                ll: LinkLossConfig | None = None) -> RunResult:
    rc = rc or RunConfig()
    motion = motion or MotionModel()
    rng = np.random.default_rng(10_000 + seed)
    render_rng = np.random.default_rng(20_000 + seed)  # separate stream: runs with and without VO see the same noise
    world: World = make_tunnel(seed, length_m=rc.outbound_m * 1.6)
    cam = Camera()
    c = world.centerline
    d0 = c[1] - c[0]
    truth = np.array([*(c[0] + 0.5 * d0 / np.linalg.norm(d0) * 2), math.atan2(d0[1], d0[0])])
    wheel_scale = 1 + rng.normal(0, motion.wheel_scale_sigma)
    gyro_bias = rng.uniform(-motion.gyro_bias, motion.gyro_bias)
    slip = {"fwd": rng.normal(0, 0.01), "yaw": rng.normal(0, 0.03)}

    ekf = PlanarEKF(FusionConfig())
    ekf.reset(truth + np.array([rng.normal(0, 0.3), rng.normal(0, 0.3), rng.normal(0, 0.02)]),
              sigma=(0.5, 0.5, 0.05))
    crumbs = Breadcrumbs()
    sup = LinkLossSupervisor(ll or LinkLossConfig(hold_s=rc.hold_s, max_position_std_m=3.0))
    prev_frame = render(world, truth, cam, condition, render_rng) if vo is not None else None
    t, travelled = 0.0, 0.0
    spoof_done, spoof_rejected = False, True
    collided = False
    true_entry = None
    tt, te = [], []

    def sense_and_fuse(true_delta):
        nonlocal prev_frame, gyro_bias
        gyro_bias += rng.normal(0, rc.bias_walk * math.sqrt(rc.dt))
        wheel = true_delta[0] * wheel_scale + rng.normal(0, motion.wheel_noise)
        gyro_rate = true_delta[2] / rc.dt + gyro_bias + rng.normal(0, motion.gyro_white / math.sqrt(rc.dt))
        ekf.predict(wheel, gyro_rate, rc.dt)
        if abs(true_delta[0]) < 1e-6 and abs(true_delta[2]) < 1e-6:  # standing still (commanded stop)
            ekf.update_standstill(gyro_rate, rc.dt)
        if vo is not None:
            cur = render(world, truth, cam, condition, render_rng)
            prior = np.array([gyro_rate * rc.dt, wheel, 1.0, 1.0])
            delta, cov = vo.step(prev_frame, cur, prior)
            ekf.update_vo(delta, cov)
            prev_frame = cur
        else:
            ekf.clone()

    # ---------------- standstill calibration at the portal
    for _ in range(int(rc.calib_s / rc.dt)):
        sense_and_fuse(np.zeros(3))
        sup.heartbeat(t)
        t += rc.dt

    # ---------------- outbound (operator steers on truth along the centreline)
    target_i = 1
    while travelled < rc.outbound_m:
        if target_i < len(c) - 1 and math.dist(truth[:2], c[target_i]) < 3.0:
            target_i += 1
        rel = se2.between(truth, np.array([*c[target_i], 0.0]))
        bearing = math.atan2(rel[1], rel[0])
        w = float(np.clip(1.5 * bearing, -0.8, 0.8))
        v = rc.speed * max(0.2, math.cos(bearing))
        truth, td = _step_truth(truth, v, w, rc.dt, rng, slip)
        travelled += abs(td[0])
        sense_and_fuse(td)
        if travelled <= rc.gnss_portal_m:
            ekf.update_position(truth[:2] + rng.normal(0, rc.gnss_sigma, 2), np.eye(2) * rc.gnss_sigma**2)
        if not spoof_done and travelled >= rc.spoof_at_m:
            spoof_done = True
            fake = truth[:2] + np.array([rc.spoof_offset_m, 0.0])
            spoof_rejected = not ekf.update_position(fake, np.eye(2) * rc.gnss_sigma**2).accepted
        if crumbs.add(ekf.pose) and true_entry is None:
            true_entry = truth[:2].copy()
        sup.heartbeat(t)
        t += rc.dt
        if world.dist_to_centerline(truth[:2]) > world.width / 2:
            collided = True
        if keep_track:
            tt.append(truth[:2].copy())
            te.append(ekf.pose[:2].copy())
    out_err = math.dist(truth[:2], ekf.pose[:2])

    # ---------------- link lost: stop, hold, return on the estimate
    route = crumbs.return_route(ekf.pose[:2])
    ri = 0
    returned, reason = 0.0, ""
    reached = False
    v_now = rc.speed
    while returned < rc.max_return_m_factor * rc.outbound_m:
        dist_entry = math.dist(ekf.pose[:2], crumbs.entry)
        cmd = sup.step(t, v_now, ekf.position_std, dist_entry)
        if cmd.mode == Mode.HOLD_SAFE:
            reason = cmd.reason
            reached = "reached" in cmd.reason
            break
        if cmd.stop:
            v, w = 0.0, 0.0
        else:
            while ri < len(route) - 1 and math.dist(ekf.pose[:2], route[ri]) < rc.lookahead:
                ri += 1
            rel = se2.between(ekf.pose, np.array([*route[ri], 0.0]))
            bearing = math.atan2(rel[1], rel[0])
            w = float(np.clip(1.5 * bearing, -0.8, 0.8))
            v = rc.speed * max(0.0, math.cos(bearing))
        v_now = v
        truth, td = _step_truth(truth, v, w, rc.dt, rng, slip)
        returned += abs(td[0])
        sense_and_fuse(td)
        t += rc.dt
        if world.dist_to_centerline(truth[:2]) > world.width / 2:
            collided = True
        if keep_track:
            tt.append(truth[:2].copy())
            te.append(ekf.pose[:2].copy())
    # the entry crumb lives in the estimate's frame; score against where the robot truly was
    ret_err = math.dist(truth[:2], true_entry)
    return RunResult(seed, condition, config_name, travelled, out_err, ret_err,
                     collided, reached, spoof_rejected, ekf.position_std, reason, tt, te)
