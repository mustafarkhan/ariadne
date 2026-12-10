"""Procedural PBR textures for the demo worlds: concrete walls, floor and ceiling (albedo + normal map).

Only numpy and PIL, so the world generator stays self-contained. Deterministic per seed.
"""
import os

import numpy as np
from PIL import Image


def _noise(rng, n, octaves=6, base=4, persistence=0.55):
    """Tileable fractal value noise in [0, 1]."""
    out = np.zeros((n, n))
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        k = base * 2 ** o
        g = rng.random((k, k))
        g = np.pad(g, ((0, 1), (0, 1)), mode="wrap")
        xs = np.linspace(0, k, n, endpoint=False)
        i = xs.astype(int)
        f = xs - i
        f = f * f * (3 - 2 * f)
        a = g[i][:, i] * (1 - f)[None, :] + g[i][:, i + 1] * f[None, :]
        b = g[i + 1][:, i] * (1 - f)[None, :] + g[i + 1][:, i + 1] * f[None, :]
        out += amp * (a * (1 - f)[:, None] + b * f[:, None])
        tot += amp
        amp *= persistence
    return out / tot


def _normal_map(h, strength=4.0):
    gy, gx = np.gradient(h)
    nx, ny, nz = -gx * strength * h.shape[0] / 64, -gy * strength * h.shape[0] / 64, np.ones_like(h)
    L = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
    return np.stack([(nx / L + 1) / 2, (ny / L + 1) / 2, (nz / L + 1) / 2], -1)


def _save(a, path):
    Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(path)


def make_textures(out_dir, seed, wall_rgb, floor_rgb, wet=False, soot=0.0, n=1024):
    """Write wall/floor/ceiling albedo and normal PNGs; return {name: (albedo_path, normal_path)}."""
    rng = np.random.default_rng(seed + 1000)
    os.makedirs(out_dir, exist_ok=True)
    res = {}
    yy, xx = np.mgrid[0:n, 0:n] / n

    # walls: cast concrete, pour lines, form-tie holes, rust/water streaks, grime toward the floor
    h = 0.6 * _noise(rng, n, 7, 4) + 0.4 * _noise(rng, n, 4, 16)
    pores = (rng.random((n, n)) < 0.004).astype(float)
    pores = np.clip(pores + np.roll(pores, 1, 0) + np.roll(pores, 1, 1), 0, 1)
    h -= 0.25 * pores
    pour = np.exp(-((yy * 3 % 1 - 0.5) ** 2) / 0.0002) * 0.15  # three horizontal pour joints
    h -= pour
    ties = np.zeros((n, n))
    for cx in (0.25, 0.75):
        for cy in (0.2, 0.55, 0.85):
            ties += np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / 0.00004))
    h -= 0.5 * np.clip(ties, 0, 1)
    streak = _noise(rng, n, 3, 8)[:, :1].T.repeat(n, 0)  # vertical streaks: depend on x only
    streak = np.clip((streak - 0.55) * 4, 0, 1) * (0.3 + 0.7 * yy)
    grime = np.clip((yy - 0.6) * 2.5, 0, 1) * (0.6 + 0.4 * _noise(rng, n, 4, 8))
    base = np.array(wall_rgb)[None, None, :]
    alb = base * (0.72 + 0.5 * h[..., None])
    alb = alb * (1 - 0.35 * streak[..., None] * np.array([0.6, 0.8, 1.0]))  # rust-brown streaks
    alb = alb * (1 - 0.45 * grime[..., None])
    if soot:
        alb *= 1 - soot * np.clip(1.2 - yy, 0, 1)[..., None] * _noise(rng, n, 4, 4)[..., None]
    _save(alb, f"{out_dir}/wall_albedo.png")
    _save(_normal_map(h, 5), f"{out_dir}/wall_normal.png")
    res["wall"] = (f"{out_dir}/wall_albedo.png", f"{out_dir}/wall_normal.png")

    # floor: worn concrete with cracks, tyre polish and (optionally) wet patches
    h = 0.55 * _noise(rng, n, 7, 4) + 0.45 * _noise(rng, n, 4, 32)
    crack = np.zeros((n, n))
    for _ in range(5):
        p = rng.random(2) * n
        ang = rng.uniform(0, np.pi)
        for _ in range(600):
            ang += rng.normal(0, 0.25)
            p = (p + np.array([np.cos(ang), np.sin(ang)]) * 1.5) % n
            crack[int(p[1]), int(p[0])] = 1
    crack = np.clip(crack + np.roll(crack, 1, 1), 0, 1)
    h -= 0.4 * crack
    alb = np.array(floor_rgb)[None, None, :] * (0.7 + 0.55 * h[..., None])
    alb *= 1 - 0.5 * crack[..., None]
    if wet:
        puddle = np.clip((_noise(rng, n, 4, 4) - 0.5) * 5, 0, 1)
        alb *= 1 - 0.35 * puddle[..., None]
    _save(alb, f"{out_dir}/floor_albedo.png")
    _save(_normal_map(h, 3), f"{out_dir}/floor_normal.png")
    res["floor"] = (f"{out_dir}/floor_albedo.png", f"{out_dir}/floor_normal.png")

    # ceiling: darker, smoother, with soot
    h = _noise(rng, n, 6, 4)
    alb = np.array(wall_rgb)[None, None, :] * (0.45 + 0.3 * h[..., None])
    _save(alb, f"{out_dir}/ceil_albedo.png")
    _save(_normal_map(h, 2), f"{out_dir}/ceil_normal.png")
    res["ceil"] = (f"{out_dir}/ceil_albedo.png", f"{out_dir}/ceil_normal.png")
    return res


def pbr(tex, roughness=0.9, metal=0.0, tint=(1, 1, 1)):
    alb, nrm = tex
    t = f"{tint[0]} {tint[1]} {tint[2]} 1"
    return (f"<material><ambient>{t}</ambient><diffuse>{t}</diffuse><specular>0.05 0.05 0.05 1</specular>"
            f"<pbr><metal><albedo_map>{alb}</albedo_map><normal_map>{nrm}</normal_map>"
            f"<roughness>{roughness}</roughness><metalness>{metal}</metalness></metal></pbr></material>")
