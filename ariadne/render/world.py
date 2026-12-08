"""Procedural underground worlds and a fast ray-cast renderer (RGB, depth, thermal).

This is a *stand-in* for Habitat/Gazebo so the whole pipeline (data, training,
fusion, return-to-entry) can be built, tested and measured on a laptop CPU and
in CI. It is deliberately simple: 2.5D corridors (vertical walls, flat floor and
ceiling), a headlight on the robot, value-noise textures on walls and floor, and
a thermal channel with a smooth temperature field and hot pipes. It is not a
substitute for real data: WP3 replaces it with recorded runs.

Conditions model what matters underground:
  lit     headlight on, clean air
  dark    headlight off: RGB is almost pure sensor noise; depth and thermal unaffected
  smoke   light scattered and absorbed: RGB and depth fade with range and depth drops
          out; thermal (long-wave IR) mostly passes
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# ------------------------------------------------------------------ value noise


def _hash(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    h = (ix.astype(np.int64) * 73856093) ^ (iy.astype(np.int64) * 19349663) ^ (seed * 83492791)
    h = (h ^ (h >> 13)) * 1274126177
    return ((h ^ (h >> 16)) & 0xFFFF).astype(np.float32) / 65535.0


def value_noise(x: np.ndarray, y: np.ndarray, seed: int, octaves: int = 3) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float32)
    amp, freq, norm = 1.0, 1.0, 0.0
    for o in range(octaves):
        xf, yf = x * freq, y * freq
        ix, iy = np.floor(xf), np.floor(yf)
        fx, fy = xf - ix, yf - iy
        fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
        s = seed + 1013 * o
        a, b = _hash(ix, iy, s), _hash(ix + 1, iy, s)
        c, d = _hash(ix, iy + 1, s), _hash(ix + 1, iy + 1, s)
        out += amp * ((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy)
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return out / norm


# ------------------------------------------------------------------ worlds


@dataclass
class World:
    centerline: np.ndarray  # (N, 2) metres
    width: float
    walls: np.ndarray  # (S, 4) segments x1 y1 x2 y2
    wall_u0: np.ndarray  # (S,) texture coordinate at segment start (m along the wall)
    pipes: np.ndarray  # (S,) height of a hot pipe on the segment, or -1
    seed: int
    ceiling: float = 3.2

    def dist_to_centerline(self, xy: np.ndarray) -> float:
        a, b = self.centerline[:-1], self.centerline[1:]
        ab = b - a
        t = np.clip(((xy - a) * ab).sum(1) / (ab * ab).sum(1).clip(1e-9), 0, 1)
        return float(np.min(np.linalg.norm(a + ab * t[:, None] - xy, axis=1)))

    def dist_to_walls(self, xy: np.ndarray) -> float:
        return _dist_to_walls(self, xy)


def _dist_to_walls(world: "World", xy: np.ndarray) -> float:
    a, b = world.walls[:, :2], world.walls[:, 2:]
    ab = b - a
    t = np.clip(((xy - a) * ab).sum(1) / (ab * ab).sum(1).clip(1e-9), 0, 1)
    return float(np.min(np.linalg.norm(a + ab * t[:, None] - xy, axis=1)))


def make_tunnel(seed: int, length_m: float = 220.0, width: float | None = None, step: float = 4.0,
                width_range: tuple = (3.0, 4.5), roughness: float = 0.15, turn_sigma: float = 0.12,
                sharp_p: float = 0.05) -> World:
    """A winding tunnel: random-walk centreline, constant width, rough walls.

    width_range, roughness (wall jitter, m), turn_sigma (rad per step) and sharp_p (chance of a
    sharp bend per step) let the campaign build pipes, metro tunnels, mine drifts and rubble."""
    rng = np.random.default_rng(seed)
    width = width or float(rng.uniform(*width_range))
    pts = [np.zeros(2)]
    heading = 0.0
    turn = 0.0
    for _ in range(int(length_m / step)):
        turn = 0.7 * turn + rng.normal(0, turn_sigma)
        if rng.random() < sharp_p:  # occasional sharp bend (junction, rock fall bypass)
            turn += rng.choice([-1, 1]) * rng.uniform(0.4, 0.8)
        heading += float(np.clip(turn, -0.7, 0.7))
        pts.append(pts[-1] + step * np.array([math.cos(heading), math.sin(heading)]))
    c = np.array(pts)
    # offset polylines (mitre-free: per-segment normals, joined at averaged normals)
    d = np.diff(c, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], 1) / np.linalg.norm(d, axis=1, keepdims=True)
    nv = np.vstack([n[:1], (n[:-1] + n[1:]) / 2, n[-1:]])
    nv /= np.linalg.norm(nv, axis=1, keepdims=True)
    walls, u0, pipes = [], [], []
    for side in (1, -1):
        jitter = rng.normal(0, roughness, size=len(c))  # rough rock walls
        off = c + side * nv * (width / 2 + jitter[:, None])
        u = 0.0
        for i in range(len(off) - 1):
            walls.append([*off[i], *off[i + 1]])
            u0.append(u)
            u += float(np.linalg.norm(off[i + 1] - off[i]))
            pipes.append(float(rng.uniform(1.0, 2.4)) if rng.random() < 0.35 else -1.0)
    # end cap at the far end only: the near end is the portal, open to the outside
    for end, k in ((-1, len(c) - 1),):
        a = c[k] + nv[k] * width / 2
        b = c[k] - nv[k] * width / 2
        walls.append([*a, *b])
        u0.append(0.0)
        pipes.append(-1.0)
    return World(c, width, np.array(walls), np.array(u0), np.array(pipes), seed)


# ------------------------------------------------------------------ renderer


@dataclass
class Camera:
    width: int = 64
    height: int = 48
    hfov: float = 1.2  # rad, as the TREC-SAR mast camera
    cam_height: float = 0.6  # m above the floor
    max_range: float = 20.0

    @property
    def f(self) -> float:
        return (self.width / 2) / math.tan(self.hfov / 2)


def _raycast(world: World, pose: np.ndarray, dirs: np.ndarray):
    """Horizontal rays from pose; dirs (W,2) world-frame unit vectors -> t, seg, along."""
    p = pose[:2]
    a, b = world.walls[:, :2], world.walls[:, 2:]
    e = b - a  # (S,2)
    # solve p + t d = a + s e
    d = dirs[:, None, :]  # (W,1,2)
    denom = d[..., 0] * e[None, :, 1] - d[..., 1] * e[None, :, 0]  # (W,S)
    ap = a[None] - p[None, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (ap[..., 0] * e[None, :, 1] - ap[..., 1] * e[None, :, 0]) / denom
        s = (ap[..., 0] * d[..., 1] - ap[..., 1] * d[..., 0]) / denom
    ok = (np.abs(denom) > 1e-9) & (t > 1e-3) & (s >= 0) & (s <= 1)
    t = np.where(ok, t, np.inf)
    seg = np.argmin(t, axis=1)
    tt = t[np.arange(len(dirs)), seg]
    seglen = np.linalg.norm(e[seg], axis=1)
    along = world.wall_u0[seg] + s[np.arange(len(dirs)), seg] * seglen
    return tt, seg, along


def render(world: World, pose: np.ndarray, cam: Camera, condition: str = "lit", rng=None):
    """Render one frame. Returns dict rgb (3,H,W) [0,1], depth (1,H,W) metres (0 = invalid),
    thermal (1,H,W) normalised."""
    rng = rng or np.random.default_rng()
    W, H, f = cam.width, cam.height, cam.f
    u = (np.arange(W) + 0.5 - W / 2) / f  # left is +y => negate
    v = (np.arange(H) + 0.5 - H / 2) / f
    yl = -u  # camera y (left) per column
    zl = -v  # camera z (up) per row
    ang = np.arctan2(yl, 1.0) + pose[2]
    dirs = np.stack([np.cos(ang), np.sin(ang)], 1)
    t_wall, seg, along = _raycast(world, pose, dirs)
    hnorm = np.sqrt(1 + yl**2)  # horizontal length per unit forward depth
    s_wall = (t_wall / hnorm)[None, :].repeat(H, 0)  # (H,W) forward depth to wall
    Z = zl[:, None].repeat(W, 1)
    with np.errstate(divide="ignore"):
        s_floor = np.where(Z < 0, -cam.cam_height / Z, np.inf)
        s_ceil = np.where(Z > 0, (world.ceiling - cam.cam_height) / Z, np.inf)
    s_plane = np.minimum(s_floor, s_ceil)
    is_wall = s_wall <= s_plane
    depth = np.where(is_wall, s_wall, s_plane)
    # world coordinates of each pixel
    Yl = yl[None, :].repeat(H, 0)
    cx, sx = math.cos(pose[2]), math.sin(pose[2])
    wx = pose[0] + depth * (cx - sx * Yl)
    wy = pose[1] + depth * (sx + cx * Yl)
    wz = cam.cam_height + depth * Z
    seed = world.seed
    # texture
    alongH = along[None, :].repeat(H, 0)
    segH = seg[None, :].repeat(H, 0)
    tex_wall = value_noise(alongH * 1.7 + segH * 0.0, wz * 1.7, seed) * 0.6 + value_noise(
        alongH * 6.0, wz * 6.0, seed + 7, 2
    ) * 0.4
    floor = Z < 0
    tex_plane = value_noise(wx * 1.5, wy * 1.5, seed + 11) * 0.5 + value_noise(wx * 5.0, wy * 5.0, seed + 13, 2) * 0.5
    tex = np.where(is_wall, tex_wall, np.where(floor, tex_plane, tex_plane * 0.6))
    rng_d = np.sqrt(depth**2 * (1 + Yl**2 + Z**2))
    # headlight: inverse-square-ish falloff
    light = 1.0 / (1.0 + 0.08 * rng_d**2)
    base = np.stack([tex * 0.9 + 0.1, tex * 0.8 + 0.12, tex * 0.7 + 0.15])  # rock-ish tint
    rgb = base * light[None]
    # thermal: smooth field, hot pipes, floor cooler
    temp = 0.4 + 0.25 * value_noise(wx * 0.15, wy * 0.15, seed + 21, 2) - 0.1 * floor
    pipe_h = world.pipes[segH]
    hot = is_wall & (pipe_h > 0) & (np.abs(wz - pipe_h) < 0.12)
    temp = np.where(hot, 0.95, temp)
    thermal = temp + rng.normal(0, 0.01, temp.shape)

    valid = depth < cam.max_range
    if condition == "dark":
        rgb = rgb * 0.02 + rng.normal(0, 0.03, rgb.shape)
    elif condition == "smoke":
        att = np.exp(-0.35 * rng_d)
        rgb = rgb * att[None] + 0.25 * (1 - att[None]) + rng.normal(0, 0.02, rgb.shape)
        valid &= (rng_d < 4.0) & (rng.random(depth.shape) > 0.15)
        thermal = thermal * np.exp(-0.02 * rng_d) + rng.normal(0, 0.01, temp.shape)
    else:
        rgb = rgb + rng.normal(0, 0.01, rgb.shape)
    depth = np.where(valid, depth + rng.normal(0, 0.01, depth.shape) * depth, 0.0)
    return {
        "rgb": np.clip(rgb, 0, 1).astype(np.float32),
        "depth": depth[None].astype(np.float32),
        "thermal": np.clip(thermal, 0, 1)[None].astype(np.float32),
    }
