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
from ..plausibility import SkyGate
from ..render.world import Camera, World, _raycast, make_tunnel, render
from ..vo.data import MotionModel


ROBOT_RADIUS = 0.35  # m, TREC-SAR-sized tracked UGV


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
    # --- campaign options (defaults reproduce the v0.1 benchmark)
    local_planner: bool = False  # return with a range-scan corridor follower, like Nav2's local planner
    slip_burst: tuple | None = None  # (start_m, length_m, extra): wheels over-report by `extra` (0.3 = 30 %)
    gyro_fail_at_m: float | None = None  # gyro dead from here on; yaw from track differential
    spoof_mode: str = "jump"  # "jump": one fix 40 m off; "drift": fixes every 1 s, offset growing 0.1 m/s
    spoof_on: bool = True
    gnss_outside: bool = True
    sky_gate: bool = True  # refuse GNSS fixes deep underground (ariadne.plausibility.SkyGate)
    world_kwargs: dict = field(default_factory=dict)  # make_tunnel shape parameters (environment)
    gyro_bias_walk_mult: float = 1.0  # >1: degraded gyro (e.g. radiation dose, heat)
    slip_extra_sigma: float = 0.0  # extra per-run forward slip (mud, water, rubble), 1-sigma  # a real fix comes back once the robot is out of the portal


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
    std_at_loss_m: float = float("nan")
    nees_at_loss: float = float("nan")  # position NEES at link loss (2 dof; mean should be ~2)
    min_clearance_m: float = float("nan")  # closest approach to a wall on the way back
    stalled: bool = False  # the return never reached its goal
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
    world: World = make_tunnel(seed, length_m=rc.outbound_m * 1.6 + 20, **rc.world_kwargs)
    cam = Camera()
    c = world.centerline
    d0 = c[1] - c[0]
    truth = np.array([*(c[0] + 0.5 * d0 / np.linalg.norm(d0) * 2), math.atan2(d0[1], d0[0])])
    wheel_scale = 1 + rng.normal(0, motion.wheel_scale_sigma)
    gyro_bias = rng.uniform(-motion.gyro_bias, motion.gyro_bias)
    slip = {"fwd": rng.normal(0, 0.01) - abs(rng.normal(0, rc.slip_extra_sigma)), "yaw": rng.normal(0, 0.03)}
    track_yaw_err = rng.normal(0, 0.1)

    ekf = PlanarEKF(FusionConfig())
    ekf.reset(truth + np.array([rng.normal(0, 0.3), rng.normal(0, 0.3), rng.normal(0, 0.02)]),
              sigma=(0.5, 0.5, 0.05))
    crumbs = Breadcrumbs()
    sky = SkyGate()
    sky.set_entry(truth[:2])  # the portal, where the operator starts the mission
    sup = LinkLossSupervisor(ll or LinkLossConfig(hold_s=rc.hold_s, max_position_std_m=3.0))
    prev_frame = render(world, truth, cam, condition, render_rng) if vo is not None else None
    t, travelled = 0.0, 0.0
    spoof_done, spoof_rejected = False, True
    collided = False
    true_entry = None
    tt, te = [], []

    fault = {"travelled": 0.0}

    def sense_and_fuse(true_delta, wheel_override=None):
        nonlocal prev_frame, gyro_bias
        gyro_bias += rng.normal(0, rc.bias_walk * rc.gyro_bias_walk_mult * math.sqrt(rc.dt))
        wheel = true_delta[0] * wheel_scale + rng.normal(0, motion.wheel_noise)
        if wheel_override is not None:
            wheel = wheel_override
        sb = rc.slip_burst
        if sb and sb[0] <= fault["travelled"] < sb[0] + sb[1]:
            wheel += abs(true_delta[0]) * sb[2]  # tracks spin on mud or rubble: wheels over-report
        gyro_rate = true_delta[2] / rc.dt + gyro_bias + rng.normal(0, motion.gyro_white / math.sqrt(rc.dt))
        gyro_ok = rc.gyro_fail_at_m is None or fault["travelled"] < rc.gyro_fail_at_m
        still = gyro_ok and abs(true_delta[0]) < 1e-6 and abs(true_delta[2]) < 1e-6 and wheel_override is None
        if still:
            ekf.hold_still(gyro_rate, rc.dt)
            wheel = 0.0
        elif gyro_ok:
            ekf.predict(wheel, gyro_rate, rc.dt)
        else:  # track-differential yaw: skid makes it poor on turns
            gyro_rate = yr = true_delta[2] / rc.dt * (1 + track_yaw_err) + rng.normal(0, 0.05)
            ekf.predict(wheel, yr, rc.dt, gyro_ok=False, yaw_rate_sigma=0.15 * abs(yr) + 0.05)
        sky.propagate(wheel, 0.0 if still else gyro_rate - (ekf.x[3] if gyro_ok else 0.0), rc.dt)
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
        fault["travelled"] = travelled
        sense_and_fuse(td)
        if travelled <= rc.gnss_portal_m:
            ekf.update_position(truth[:2] + rng.normal(0, rc.gnss_sigma, 2), np.eye(2) * rc.gnss_sigma**2, position_only=True)
        if rc.spoof_on and rc.spoof_mode == "jump" and not spoof_done and travelled >= rc.spoof_at_m:
            spoof_done = True
            fake = truth[:2] + np.array([rc.spoof_offset_m, 0.0])
            if rc.sky_gate and not sky.allow_gnss(ekf.pose[:2]):
                spoof_rejected = True
            else:
                spoof_rejected = not ekf.update_position(fake, np.eye(2) * rc.gnss_sigma**2, position_only=True).accepted
        if rc.spoof_on and rc.spoof_mode == "drift" and rc.spoof_at_m - 20 <= travelled < rc.spoof_at_m + 20:
            # a spoofer that captures the receiver with a good fix, then walks it away slowly
            k = int(round(t / rc.dt))
            if k % int(round(1.0 / rc.dt)) == 0:
                t_sp = travelled - (rc.spoof_at_m - 20)
                fake = truth[:2] + np.array([0.1 * t_sp / rc.speed, 0.0])
                if rc.sky_gate and not sky.allow_gnss(ekf.pose[:2]):
                    acc = False
                else:
                    acc = ekf.update_position(fake + rng.normal(0, rc.gnss_sigma, 2), np.eye(2) * rc.gnss_sigma**2, position_only=True).accepted
                spoof_rejected = spoof_rejected and not (acc and t_sp > 5)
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
    e2 = truth[:2] - ekf.pose[:2]
    nees = float(e2 @ np.linalg.solve(ekf.P[:2, :2], e2))
    std_loss = ekf.position_std
    min_clear = float("inf")
    contacts = 0
    lp_state: dict = {}

    # ---------------- link lost: stop, hold, return on the estimate
    route = crumbs.return_route(ekf.pose[:2])
    ri = 0
    returned, reason = 0.0, ""
    reached = False
    v_now = rc.speed
    # the time limit ends a run that turns on the spot for ever: that adds no distance
    t_end = t + rc.hold_s + 10 * rc.max_return_m_factor * rc.outbound_m / rc.speed
    while returned < rc.max_return_m_factor * rc.outbound_m and t < t_end:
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
            if rc.local_planner:
                v, w = _local_planner(world, truth, rc.speed, w, rng, bearing, lp_state)
                if lp_state.get("dead_end"):
                    reason = "boxed in: stopped and holding"
                    break
        v_now = v
        new, td = _step_truth(truth, v, w, rc.dt, rng, slip)
        if world.dist_to_walls(new[:2]) < ROBOT_RADIUS:
            # bumper contact: the hull stops against the wall, tracks keep turning (and slip)
            collided = True
            contacts += 1
            td = np.array([0.0, 0.0, td[2]])
            new = np.array([truth[0], truth[1], se2.wrap(truth[2] + td[2])])
            sense_and_fuse(np.array([0.0, 0.0, td[2]]), wheel_override=abs(v) * rc.dt)  # tracks spin in place
            truth = new
            t += rc.dt
            lp_state["recover"] = 8  # Nav2-style recovery: back up, then try again
            if contacts > 50:  # wedged: a real robot would be stuck here
                reason = "wedged against a wall"
                break
            continue
        truth = new
        returned += abs(td[0])
        fault["travelled"] += abs(td[0])
        sense_and_fuse(td)
        # out of the portal: the sky is visible again and GNSS returns (gated like any fix)
        if rc.gnss_outside and _outside(world, truth[:2]) and int(round(t / rc.dt)) % 5 == 0:
            ekf.update_position(truth[:2] + rng.normal(0, rc.gnss_sigma, 2), np.eye(2) * rc.gnss_sigma**2, position_only=True)
        t += rc.dt
        min_clear = min(min_clear, world.dist_to_walls(truth[:2]) - ROBOT_RADIUS)
        if keep_track:
            tt.append(truth[:2].copy())
            te.append(ekf.pose[:2].copy())
    # the entry crumb lives in the estimate's frame; score against where the robot truly was
    ret_err = math.dist(truth[:2], true_entry)
    stalled = not reason or "wedged" in reason
    if "wedged" in reason:
        reached = False
    return RunResult(seed, condition, config_name, travelled, out_err, ret_err,
                     collided, reached, spoof_rejected, ekf.position_std, reason,
                     std_at_loss_m=std_loss, nees_at_loss=nees, min_clearance_m=min_clear, stalled=stalled,
                     track_true=tt, track_est=te)


def _outside(world: World, xy: np.ndarray) -> bool:
    """Behind the portal plane (the tunnel's first centreline point, facing in)."""
    c = world.centerline
    d = (c[1] - c[0]) / np.linalg.norm(c[1] - c[0])
    return float((xy - c[0]) @ d) < 0.0


def _local_planner(world: World, truth: np.ndarray, v: float, w: float, rng, bearing: float = 0.0,
                   st: dict | None = None) -> tuple[float, float]:
    """Corridor follower standing in for Nav2's local planner on a range scan (depth camera or LiDAR
    sees the walls even when the position estimate is wrong). It steers along the open direction of
    the tunnel and keeps to the middle; the estimate only says which way is home (turn around first)
    and when to stop, so along-track error remains. Assumes no junctions (true of these tunnels)."""
    st = st if st is not None else {}
    if st.get("recover", 0) > 0:  # back up straight after a bumper contact
        st["recover"] -= 1
        return -0.2, 0.0
    if not st.get("turned"):  # home is behind: turn on the spot (a tracked vehicle can)
        if abs(bearing) > 0.5:
            st.setdefault("dir", 1.0 if bearing > 0 else -1.0)
            return 0.0, 0.8 * st["dir"]
        st["turned"] = True
    ang = np.linspace(-math.pi / 2, math.pi / 2, 37)
    a = truth[2] + ang
    r, _, _ = _raycast(world, truth, np.stack([np.cos(a), np.sin(a)], 1))
    r = np.minimum(r, 10.0) + rng.normal(0, 0.02, len(r))
    fwd = np.abs(ang) <= 0.9
    if r.max() < 1.0:  # boxed in (a pocket at a sharp bend): turn towards home on the spot
        return 0.0, 0.8 if bearing > 0 else -0.8
    # open direction: range-weighted mean bearing of the far-reaching forward rays
    rf, af = r[fwd], ang[fwd]
    wts = np.maximum(rf - 0.6 * rf.max(), 0.0) ** 2 + 1e-9
    open_dir = float((wts * af).sum() / wts.sum())
    openness = float(np.mean(r >= 9.5))  # share of rays seeing no wall: 1 in the open, ~0 in a tunnel
    goal = (1 - openness) * (0.8 * open_dir + 0.2 * float(np.clip(bearing, -0.5, 0.5))) + openness * bearing
    left, right = r[ang > 1.2].min(), r[ang < -1.2].min()
    centre = (left - right) / max(left + right, 1e-3)  # >0: more room on the left
    side = min(left, right)
    gain = 0.8 + 3.0 * max(0.0, 0.9 - side)  # push harder off a close wall
    w = float(np.clip(1.5 * goal + gain * centre, -0.8, 0.8))
    front = r[np.abs(ang) < 0.35].min()
    if side < 0.5:
        v *= 0.3
    v = v * float(np.clip((front - 0.6) / 1.5, 0.1, 1.0))
    if front < 0.7:
        v = 0.0
    return v, w
