"""Training pairs for AnySensorVO.

Two sources share one on-disk format (``.npz`` with arrays rgb_prev, rgb_cur,
depth_prev, depth_cur, thermal_prev, thermal_cur, delta, prior, condition):

  * ``synth_pairs`` here: the procedural tunnel renderer (CPU, seconds, for CI
    and for the benchmark in this repository).
  * ``ariadne.habitat.gen_pairs``: Habitat-Sim scenes (Gibson/HM3D) at UGV camera
    height with continuous motion, the PointNav-VO data path (needs habitat-sim).
  * WP3: real recordings, labelled with surveyed markers and VGGT poses.

Motion model (assumptions, not measurements; change them in ``MotionModel``)
  forward  -0.05 .. 0.35 m per frame (5 Hz -> up to 1.75 m/s), tracks
  lateral  N(0, 0.02) m slip
  yaw      -0.30 .. 0.30 rad per frame, incl. turning on the spot
  wheel    per-pair scale error N(0, 3 %) + N(0, 0.01 m); missing with p = 0.15
  gyro     bias U(-0.002, 0.002) rad/s + white N(0, 0.003/sqrt(dt)); missing with p = 0.15
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..render.world import Camera, World, make_tunnel, render
from .. import se2

CONDITIONS = ("lit", "dark", "smoke")


@dataclass
class MotionModel:
    dt: float = 0.2
    fwd: tuple[float, float] = (-0.05, 0.35)
    lat_sigma: float = 0.02
    yaw: tuple[float, float] = (-0.30, 0.30)
    wheel_scale_sigma: float = 0.03
    wheel_noise: float = 0.01
    gyro_bias: float = 0.002
    gyro_white: float = 0.003
    p_missing: float = 0.15

    def sample_delta(self, rng) -> np.ndarray:
        if rng.random() < 0.15:  # turn on the spot
            return np.array([rng.normal(0, 0.01), rng.normal(0, 0.005), rng.uniform(*self.yaw)])
        return np.array([rng.uniform(*self.fwd), rng.normal(0, self.lat_sigma), rng.uniform(*self.yaw) * 0.6])

    def prior(self, delta: np.ndarray, rng, wheel_scale: float | None = None, bias: float | None = None) -> np.ndarray:
        ws = 1 + rng.normal(0, self.wheel_scale_sigma) if wheel_scale is None else wheel_scale
        b = rng.uniform(-self.gyro_bias, self.gyro_bias) if bias is None else bias
        wheel = delta[0] * ws + rng.normal(0, self.wheel_noise)
        gyro = delta[2] + (b + rng.normal(0, self.gyro_white / math.sqrt(self.dt))) * self.dt
        wp = float(rng.random() > self.p_missing)
        gp = float(rng.random() > self.p_missing)
        return np.array([gyro * gp, wheel * wp, gp, wp], dtype=np.float32)


def random_pose(world: World, rng, margin: float = 0.5) -> np.ndarray:
    c = world.centerline
    i = rng.integers(1, len(c) - 2)
    t = rng.random()
    p = c[i] + t * (c[i + 1] - c[i])
    d = c[i + 1] - c[i]
    n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    p = p + n * rng.uniform(-1, 1) * (world.width / 2 - margin)
    heading = math.atan2(d[1], d[0]) + rng.normal(0, 0.5) + (math.pi if rng.random() < 0.3 else 0)
    return np.array([p[0], p[1], se2.wrap(heading)])


def synth_pairs(seeds, n: int, rng, cam: Camera | None = None, motion: MotionModel | None = None,
                conditions=CONDITIONS, p_cond=(0.5, 0.25, 0.25)) -> dict[str, np.ndarray]:
    cam = cam or Camera()
    motion = motion or MotionModel()
    worlds = [make_tunnel(int(s)) for s in seeds]
    out: dict[str, list] = {k: [] for k in
                            ("rgb_prev", "rgb_cur", "depth_prev", "depth_cur", "thermal_prev", "thermal_cur",
                             "delta", "prior", "condition")}
    while len(out["delta"]) < n:
        w = worlds[rng.integers(len(worlds))]
        a = random_pose(w, rng)
        d = motion.sample_delta(rng)
        b = se2.compose(a, d)
        if w.dist_to_centerline(b[:2]) > w.width / 2 - 0.35:
            continue
        ci = rng.choice(len(conditions), p=np.array(p_cond) / sum(p_cond))
        cond = conditions[ci]
        fa, fb = render(w, a, cam, cond, rng), render(w, b, cam, cond, rng)
        out["rgb_prev"].append((fa["rgb"] * 255).astype(np.uint8))
        out["rgb_cur"].append((fb["rgb"] * 255).astype(np.uint8))
        out["depth_prev"].append(fa["depth"].astype(np.float16))
        out["depth_cur"].append(fb["depth"].astype(np.float16))
        out["thermal_prev"].append((fa["thermal"] * 255).astype(np.uint8))
        out["thermal_cur"].append((fb["thermal"] * 255).astype(np.uint8))
        out["delta"].append(d.astype(np.float32))
        out["prior"].append(motion.prior(d, rng))
        out["condition"].append(ci)
    return {k: np.stack(v) for k, v in out.items()}


def to_torch_batch(arrs: dict[str, np.ndarray], idx, modalities=("rgb", "depth", "thermal"), device="cpu"):
    """Slice arrays to a model batch; depth scaled to ~[0,1] by /10 m."""
    import torch

    b = {}
    for m in modalities:
        for s in ("prev", "cur"):
            x = arrs[f"{m}_{s}"][idx].astype(np.float32)
            x = x / 10.0 if m == "depth" else x / 255.0
            b[f"{m}_{s}"] = torch.from_numpy(x).to(device)
    b["prior"] = torch.from_numpy(arrs["prior"][idx]).to(device)
    return b, torch.from_numpy(arrs["delta"][idx]).to(device)
