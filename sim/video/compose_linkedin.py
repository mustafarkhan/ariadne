"""Compose the short Ariadne demo for LinkedIn (1920x1080 or 1080x1080, 30 fps) from recorded
Gazebo missions.

    python3 sim/video/compose_linkedin.py --runs /path/to/hd_runs --campaign results/campaign \
        --out ariadne_linkedin.mp4 [--square]

Footage and every number on screen come from the recorded runs (ground truth from Gazebo, the
estimate from ariadne_odometry, modes from ariadne_return) and from the Monte-Carlo campaign CSV.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import glob
import json
import math
import os
import shutil
import subprocess
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

FPS = 30
FONT_DIR = "/usr/share/fonts/opentype/inter"
WHITE = (240, 242, 245)
MUTED = (160, 168, 178)
ACC = (79, 163, 255)
OK = (62, 207, 142)
WARN = (255, 176, 32)
BAD = (255, 90, 95)
PANEL = (12, 16, 22)
MODE_COL = {"NOMINAL": OK, "STOPPING": WARN, "HOLDING": WARN, "RETURNING": ACC, "HOLD_SAFE": BAD}
MODE_TXT = {"NOMINAL": "Operator driving", "STOPPING": "Link lost: stopping", "HOLDING": "Holding for re-link",
            "RETURNING": "Returning on its own", "HOLD_SAFE": "Holding safe"}


@lru_cache(maxsize=64)
def font(size, weight="Regular", display=False):
    name = f"{'InterDisplay' if display else 'Inter'}-{weight}.otf"
    return ImageFont.truetype(os.path.join(FONT_DIR, name), int(size))


def ease(x):  # smoothstep, clamped
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def fade_io(t, dur, fin=0.4, fout=0.4):
    return min(ease(t / fin) if fin else 1.0, ease((dur - t) / fout) if fout else 1.0)


# ------------------------------------------------------------------ recorded runs
class Run:
    CAMS = ("cam_onboard", "cam_chase", "cam_hero")

    def __init__(self, d):
        self.d = d
        self.tun = json.load(open(f"{d}/tunnel.json"))
        self.res = json.load(open(f"{d}/result.json"))
        self.R = np.loadtxt(f"{d}/track.csv", delimiter=",")
        self.spoof = json.load(open(f"{d}/spoof_events.json")) if os.path.exists(f"{d}/spoof_events.json") else []
        self.health = []
        if os.path.exists(f"{d}/health.json"):
            for th, h in json.load(open(f"{d}/health.json")):
                try:
                    self.health.append((th, json.loads(h)))
                except Exception:
                    pass
        self.frames = {c: sorted(glob.glob(f"{d}/frames/{c}/*.jpg")) for c in self.CAMS}
        self.ftimes = {c: [float(os.path.basename(p)[:-4]) for p in v] for c, v in self.frames.items()}
        self.modes = [(t, m.split(":")[0].strip()) for t, m in self.res["modes"]]
        self.lost = self.res.get("link_lost_t")
        self.t0, self.t1 = float(self.R[0, 0]), float(self.R[-1, 0])

    def event(self, name):
        return next((t for t, m in self.modes if m == name), None)

    def at(self, t):
        i = min(max(bisect.bisect_left(self.R[:, 0], t), 0), len(self.R) - 1)
        return self.R[i]

    def heading(self, t):
        i = min(max(bisect.bisect_left(self.R[:, 0], t), 1), len(self.R) - 1)
        for j in range(i, 0, -1):
            d = self.R[i, 1:3] - self.R[j - 1, 1:3]
            if np.hypot(*d) > 0.3:
                return math.atan2(d[1], d[0])
        return 0.0

    def mode(self, t):
        m = "NOMINAL"
        for tm, mm in self.modes:
            if tm <= t:
                m = mm
        return m

    def frame(self, cam, t):
        ts = self.ftimes.get(cam) or []
        if not ts:
            return None
        i = min(max(bisect.bisect_right(ts, t) - 1, 0), len(ts) - 1)
        return self.frames[cam][i]

    def rejected(self, t):
        n = 0
        for th, h in self.health:
            if th <= t:
                n = h.get("rejected_fixes", n)
        return n


# ------------------------------------------------------------------ image helpers
@lru_cache(maxsize=4)
def vignette(w, h, strength=0.55):
    y, x = np.mgrid[0:h, 0:w]
    r = np.hypot((x - w / 2) / (w / 2), (y - h / 2) / (h / 2)) / math.sqrt(2)
    return (1 - strength * np.clip(r, 0, 1) ** 2.2)[..., None].astype(np.float32)


def grade(img: Image.Image, w, h, seed=0, dark=0.0):
    """Cinematic grade: cover-crop to w x h, cool shadows, warm highlights, contrast, vignette, grain."""
    iw, ih = img.size
    s = max(w / iw, h / ih)
    img = img.resize((max(w, round(iw * s)), max(h, round(ih * s))), Image.LANCZOS)
    l, t_ = (img.width - w) // 2, (img.height - h) // 2
    a = np.asarray(img.crop((l, t_, l + w, t_ + h)), np.float32) / 255.0
    lum = a.mean(-1, keepdims=True)
    a = a + (0.03 * (1 - lum)) * np.array([-0.4, 0.1, 0.6]) + (0.04 * lum) * np.array([0.5, 0.15, -0.4])
    a = np.clip((a - 0.5) * 1.12 + 0.5 + 0.02, 0, 1)
    a = a * vignette(w, h) * (1 - dark)
    rng = np.random.default_rng(seed)
    a = a + rng.normal(0, 0.012, (h, w, 1)).astype(np.float32)
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))


def rrect(d, box, r, fill, outline=None, width=1):
    d.rounded_rectangle(box, r, fill=fill, outline=outline, width=width)


def glass(canvas: Image.Image, box, radius=18, tint=(10, 14, 20, 150), blur=14):
    """Frosted panel: blur what is behind the box, darken it, rounded corners."""
    x0, y0, x1, y1 = [int(v) for v in box]
    region = canvas.crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(blur))
    over = Image.new("RGBA", region.size, tint)
    region = Image.alpha_composite(region.convert("RGBA"), over)
    mask = Image.new("L", region.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, x1 - x0 - 1, y1 - y0 - 1), radius, fill=255)
    canvas.paste(region.convert("RGB"), (x0, y0), mask)
    ImageDraw.Draw(canvas).rounded_rectangle((x0, y0, x1 - 1, y1 - 1), radius, outline=(255, 255, 255, 40), width=1)


def text(d, xy, s, size, fill=WHITE, weight="Regular", anchor="la", alpha=1.0, display=False, tracking=0):
    f = font(size, weight, display)
    col = tuple(int(c) for c in fill[:3]) + (int(255 * alpha),)
    if not tracking:
        d.text(xy, s, font=f, fill=col, anchor=anchor)
        return d.textlength(s, font=f)
    total = sum(d.textlength(ch, font=f) for ch in s) + tracking * (len(s) - 1)
    x, y = xy
    if anchor[0] == "m":
        x -= total / 2
    elif anchor[0] == "r":
        x -= total
    for ch in s:
        d.text((x, y), ch, font=f, fill=col, anchor="l" + anchor[1])
        x += d.textlength(ch, font=f) + tracking
    return total


def overlay_draw(canvas):
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    return layer, ImageDraw.Draw(layer)


def flatten(canvas, layer):
    return Image.alpha_composite(canvas.convert("RGBA"), layer).convert("RGB")


def wrap(d, s, size, weight, max_w):
    f = font(size, weight)
    words, lines, cur = s.split(), [], ""
    for wd in words:
        nxt = (cur + " " + wd).strip()
        if d.textlength(nxt, font=f) <= max_w:
            cur = nxt
        else:
            lines.append(cur)
            cur = wd
    if cur:
        lines.append(cur)
    return lines


def caption(canvas, s, alpha, W, H, size=None):
    """Burned-in caption, bottom centre, on a dark pill. Readable with the sound off."""
    if not s or alpha <= 0:
        return canvas
    size = size or (46 if W > H else 50)
    layer, d = overlay_draw(canvas)
    lines = wrap(d, s, size, "SemiBold", W * 0.82)
    lh = size * 1.28
    bw = max(d.textlength(ln, font=font(size, "SemiBold")) for ln in lines) + size * 1.2
    bh = lh * len(lines) + size * 0.6
    by = H * (0.80 if W > H else 0.70) - bh / 2
    rrect(d, (W / 2 - bw / 2, by, W / 2 + bw / 2, by + bh), size * 0.35, fill=(0, 0, 0, int(165 * alpha)))
    for k, ln in enumerate(lines):
        text(d, (W / 2, by + size * 0.3 + lh * (k + 0.5)), ln, size, WHITE, "SemiBold", "mm", alpha)
    return flatten(canvas, layer)


def badge(canvas, W, H, label, speed=None):
    layer, d = overlay_draw(canvas)
    s = 22 if W > H else 24
    x, y = 36, 32
    rrect(d, (x, y, x + 14, y + 14), 7, fill=BAD + (230,))
    tw = text(d, (x + 26, y + 7), "SIMULATION", s, WHITE, "Bold", "lm", tracking=2)
    sub = label + (f"   ·   ×{speed:g} speed" if speed else "")
    text(d, (x + 26 + tw + 18, y + 7), sub, s - 2, MUTED, "Medium", "lm")
    return flatten(canvas, layer)


# ------------------------------------------------------------------ mission overlay
def minimap(canvas, run: Run, t, box, title="LIVE MAP"):
    x0, y0, x1, y1 = box
    glass(canvas, box, 20, (8, 12, 18, 175))
    layer, d = overlay_draw(canvas)
    pad = 22
    text(d, (x0 + pad, y0 + pad), title, 18, MUTED, "Bold", "la", tracking=2)
    mx0, my0, mx1, my1 = x0 + pad, y0 + pad + 34, x1 - pad, y1 - pad - 30
    R = run.R
    full = np.vstack([R[:, 1:3], R[:, 3:5], [[1.0, 0.0]]])
    lo, hi = full.min(0) - 3, full.max(0) + 3
    sc = min((mx1 - mx0) / (hi[0] - lo[0]), (my1 - my0) / (hi[1] - lo[1]))
    cx, cy = (lo + hi) / 2
    pm = lambda p: ((mx0 + mx1) / 2 + (p[0] - cx) * sc, (my0 + my1) / 2 - (p[1] - cy) * sc)  # noqa: E731
    c = np.array(run.tun["centerline"])
    wpx = max(2, run.tun["width"] * sc)
    d.line([pm(p) for p in c], fill=(60, 72, 86, 255), width=int(wpx), joint="curve")
    d.line([pm(p) for p in c], fill=(44, 54, 66, 255), width=max(1, int(wpx) - 4), joint="curve")
    Rt = R[R[:, 0] <= t]
    for ts, kind, fx, fy in run.spoof:
        if ts <= t and kind != "gnss":
            px, py = pm((fx, fy))
            if mx0 - 10 < px < mx1 + 10 and my0 - 10 < py < my1 + 10:
                r = 6
                d.line((px - r, py - r, px + r, py + r), fill=BAD + (230,), width=3)
                d.line((px - r, py + r, px + r, py - r), fill=BAD + (230,), width=3)
    if len(Rt) > 1:
        d.line([pm(p) for p in Rt[:, 1:3]], fill=WHITE + (235,), width=3, joint="curve")
        es = [pm(p) for p in Rt[:, 3:5]]
        for k in range(0, len(es) - 1, 2):  # dashed estimate
            d.line((es[k], es[k + 1]), fill=ACC + (255,), width=3)
        ex, ey = es[-1]
        rad = max(2 * Rt[-1, 6] * sc, 5)
        d.ellipse((ex - rad, ey - rad, ex + rad, ey + rad), fill=ACC + (50,), outline=ACC + (140,), width=2)
        tx, ty = pm(Rt[-1, 1:3])
        hd = run.heading(t)
        tri = [(tx + 11 * math.cos(-hd), ty + 11 * math.sin(-hd)),
               (tx + 8 * math.cos(-hd + 2.5), ty + 8 * math.sin(-hd + 2.5)),
               (tx + 8 * math.cos(-hd - 2.5), ty + 8 * math.sin(-hd - 2.5))]
        d.polygon(tri, fill=WHITE + (255,))
    ex, ey = pm((1.0, 0.0))
    d.ellipse((ex - 9, ey - 9, ex + 9, ey + 9), fill=OK + (255,))
    clip = Image.new("L", canvas.size, 0)
    ImageDraw.Draw(clip).rounded_rectangle((x0 + 2, y0 + 2, x1 - 3, y1 - 3), 18, fill=255)
    layer.putalpha(ImageChops.multiply(layer.getchannel("A"), clip))
    d = ImageDraw.Draw(layer)
    text(d, (ex + 14, ey), "ENTRY", 15, OK, "Bold", "lm")
    ly = y1 - pad - 6
    d.line((x0 + pad, ly, x0 + pad + 26, ly), fill=WHITE + (235,), width=3)
    lx = x0 + pad + 34 + text(d, (x0 + pad + 34, ly), "true path", 15, MUTED, "Medium", "lm")
    for k in range(3):
        d.line((lx + 24 + k * 10, ly, lx + 30 + k * 10, ly), fill=ACC + (255,), width=3)
    text(d, (lx + 60, ly), "Ariadne's estimate ± 2σ", 15, MUTED, "Medium", "lm")
    return flatten(canvas, layer)


def telemetry(canvas, run: Run, t, box):
    x0, y0, x1, y1 = box
    glass(canvas, box, 20, (8, 12, 18, 175))
    layer, d = overlay_draw(canvas)
    r = run.at(t)
    mode = run.mode(t)
    link_up = run.lost is None or t < run.lost
    err = float(np.hypot(r[1] - r[3], r[2] - r[4]))
    d_entry = float(np.hypot(r[1] - 1.0, r[2]))
    cells = [("MODE", MODE_TXT.get(mode, mode), MODE_COL.get(mode, WHITE), 2.3),
             ("RADIO", "UP" if link_up else "LOST", OK if link_up else BAD, 1.0),
             ("GNSS", "spoofed" if run.spoof and any(k != "gnss" and t - 3 <= ts <= t for ts, k, *_ in run.spoof) else
              ("no signal" if d_entry > 4 else "ok"), WARN if any(k != "gnss" and t - 3 <= ts <= t for ts, k, *_ in run.spoof) else MUTED, 1.6),
             ("FIXES REJECTED", f"{run.rejected(t)}", WARN if run.rejected(t) else WHITE, 1.25),
             ("TRUE ERROR", f"{err:.1f} m", WHITE, 1.15),
             ("FROM ENTRY", f"{d_entry:.0f} m", WHITE, 1.15)]
    if not run.spoof:
        cells = [c for c in cells if c[0] not in ("FIXES REJECTED",)]
        cells[2] = ("GNSS", "no signal" if d_entry > 4 else "ok", MUTED, 1.4)
    tot = sum(c[3] for c in cells)
    x = x0 + 26
    inner = x1 - x0 - 52
    for lab, val, col, wgt in cells:
        text(d, (x, y0 + 26), lab, 15, MUTED, "Bold", "la", tracking=1.5)
        if lab == "MODE":
            d.ellipse((x, y0 + 64, x + 16, y0 + 80), fill=col + (255,))
            text(d, (x + 26, y0 + 72), val, 27, col, "SemiBold", "lm")
        else:
            text(d, (x, y0 + 72), val, 27, col, "SemiBold", "lm")
        x += inner * wgt / tot
    return flatten(canvas, layer)


def callout(canvas, s, color, alpha, W, H, y=None):
    """Animated event pill, top centre."""
    if alpha <= 0:
        return canvas
    layer, d = overlay_draw(canvas)
    size = 30 if W > H else 32
    tw = d.textlength(s, font=font(size, "Bold"))
    y = y or (110 if W > H else 120)
    slide = (1 - ease_out(min(alpha * 1.6, 1))) * -30
    bw = tw + 90
    rrect(d, (W / 2 - bw / 2, y + slide, W / 2 + bw / 2, y + 64 + slide), 32, fill=(10, 12, 16, int(210 * alpha)),
          outline=color + (int(255 * alpha),), width=3)
    d.ellipse((W / 2 - bw / 2 + 26, y + 24 + slide, W / 2 - bw / 2 + 42, y + 40 + slide), fill=color + (int(255 * alpha),))
    text(d, (W / 2 + 14, y + 32 + slide), s, size, WHITE, "Bold", "mm", alpha)
    return flatten(canvas, layer)


# ------------------------------------------------------------------ timeline
class Shot:
    def __init__(self, dur, fn, **kw):
        self.dur, self.fn, self.kw = dur, fn, kw


def mission_timemap(run: Run, keys):
    """keys: [(video_s, sim_t)] -> piecewise-linear video->sim mapping."""
    vs = [k[0] for k in keys]
    ss = [k[1] for k in keys]
    return lambda v: float(np.interp(v, vs, ss))


def shot_mission(canvas_size, lt, dur, run, tmap, cams, caps, calls, label, speed_of, fi, show_map=True, show_tel=True):
    W, H = canvas_size
    t = tmap(lt)
    cam = cams[-1][1]
    for v, c in cams:
        if lt >= v:
            cam = c
    p = run.frame(cam, t) or run.frame("cam_chase", t)
    img = grade(Image.open(p), W, H, seed=fi) if p else Image.new("RGB", (W, H), PANEL)
    img = badge(img, W, H, label, speed_of(lt))
    if W > H:
        if show_map:
            img = minimap(img, run, t, (W - 36 - 470, 92, W - 36, 92 + 400))
        if show_tel:
            img = telemetry(img, run, t, (36, H - 36 - 116, W - 36, H - 36))
    else:
        if show_map:
            img = minimap(img, run, t, (W - 30 - 400, 90, W - 30, 90 + 360))
        if show_tel:
            img = telemetry_square(img, run, t, (30, H - 30 - 120, W - 30, H - 30))
    for v0, v1, s, col in calls:
        if v0 <= lt <= v1:
            img = callout(img, s, col, fade_io(lt - v0, v1 - v0, 0.25, 0.3), W, H, y=(96 if W > H else 470))
    for v0, v1, s in caps:
        if v0 <= lt <= v1:
            pass  # captions are drawn by the caller, on top of everything
    return img, [(v0, v1, s) for v0, v1, s in caps if v0 <= lt <= v1]


def telemetry_square(canvas, run, t, box):
    x0, y0, x1, y1 = box
    glass(canvas, box, 20, (8, 12, 18, 175))
    layer, d = overlay_draw(canvas)
    r = run.at(t)
    mode = run.mode(t)
    link_up = run.lost is None or t < run.lost
    err = float(np.hypot(r[1] - r[3], r[2] - r[4]))
    cells = [("MODE", MODE_TXT.get(mode, mode), MODE_COL.get(mode, WHITE), 2.2),
             ("RADIO", "UP" if link_up else "LOST", OK if link_up else BAD, 0.9),
             ("ERROR", f"{err:.1f} m", WHITE, 0.9)]
    if run.spoof:
        cells.append(("FAKE GPS BLOCKED", f"{run.rejected(t)}", WARN if run.rejected(t) else WHITE, 1.4))
    tot = sum(c[3] for c in cells)
    x, inner = x0 + 24, x1 - x0 - 48
    for lab, val, col, wgt in cells:
        text(d, (x, y0 + 26), lab, 16, MUTED, "Bold", "la", tracking=1.5)
        text(d, (x, y0 + 76), val, 28, col, "SemiBold", "lm")
        x += inner * wgt / tot
    return flatten(canvas, layer)


# ------------------------------------------------------------------ cards
def bg_footage(run, cam, t, W, H, fi, dark=0.55, blur=0):
    p = run.frame(cam, t) if run else None
    img = grade(Image.open(p), W, H, seed=fi, dark=dark) if p else Image.new("RGB", (W, H), PANEL)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    return img


def card_hook(W, H, lt, dur, fi, run):
    t = run.t0 + 20 + lt * 2.0 if run else 0
    img = bg_footage(run, "cam_onboard", t, W, H, fi, dark=0.45)
    # slow push-in
    z = 1.0 + 0.04 * lt / dur
    img = img.resize((int(W * z), int(H * z)), Image.BILINEAR).crop(
        (int((W * z - W) / 2), int((H * z - H) / 2), int((W * z - W) / 2) + W, int((H * z - H) / 2) + H))
    layer, d = overlay_draw(img)
    big = 92 if W > H else 84
    a1 = fade_io(lt, dur, 0.5, 0.35)
    l1 = ["GPS doesn't work", "underground."]
    for k, s in enumerate(l1):
        text(d, (W / 2, H * 0.40 + k * big * 1.1), s, big, WHITE, "Bold", "mm", a1 * ease((lt - 0.1 * k) / 0.5), True)
    a2 = ease((lt - 1.9) / 0.5) * fade_io(lt, dur, 0.1, 0.35)
    text(d, (W / 2, H * 0.40 + 2.4 * big * 1.1), "Neither does the radio link.", big * 0.55, WARN, "SemiBold", "mm", a2, True)
    return flatten(img, layer)


def card_title(W, H, lt, dur, fi, run):
    img = bg_footage(run, "cam_hero", run.t0 + 40 + lt * 3, W, H, fi, dark=0.35, blur=0)
    layer, d = overlay_draw(img)
    g = np.linspace(0, 1, H)[:, None]
    grad = Image.fromarray((np.repeat(np.clip(g * 1.4 - 0.2, 0, 1) * 200, W, 1)).astype(np.uint8), "L")
    layer.paste(Image.new("RGBA", (W, H), (5, 8, 12, 255)), (0, 0), grad)
    d = ImageDraw.Draw(layer)
    a = fade_io(lt, dur, 0.5, 0.4)
    sz = 150 if W > H else 140
    y = H * (0.66 if W > H else 0.62)
    text(d, (W / 2, y), "ARIADNE", sz, WHITE, "Black", "mm", a * ease(lt / 0.6), True, tracking=int(26 - 14 * ease(lt / 1.5)))
    sub = "GNSS-free navigation and safe return" if W > H else "GNSS-free navigation\nand safe return"
    for k, ln in enumerate(sub.split("\n")):
        text(d, (W / 2, y + sz * 0.72 + k * 48), ln + ("" if "\n" in sub and k == 0 else " for ground robots" if W > H else ""),
             40, MUTED, "Medium", "mm", ease((lt - 0.6) / 0.6) * a)
    if W <= H:
        text(d, (W / 2, y + sz * 0.72 + 96), "for ground robots", 40, MUTED, "Medium", "mm", ease((lt - 0.6) / 0.6) * a)
    return flatten(img, layer)


def card_problem(W, H, lt, dur, fi, run):
    img = bg_footage(run, "cam_onboard", run.t0 + 5 + lt * 3, W, H, fi, dark=0.7, blur=6)
    layer, d = overlay_draw(img)
    a = fade_io(lt, dur, 0.3, 0.4)
    land = W > H
    x = W * 0.1 if land else W * 0.09
    text(d, (x, H * 0.2), "THE PROBLEM", 26, ACC, "Bold", "la", a, tracking=3)
    items = [("Tunnels, basements, sewers, collapsed buildings", "No satellite signal. Radio fades behind concrete."),
             ("GNSS jamming and spoofing", "Now routine around Europe's eastern flank."),
             ("A robot that loses its link and its position", "Becomes a hazard, or is lost.")]
    y = H * 0.30
    for k, (h1, h2) in enumerate(items):
        ak = ease((lt - 0.4 - 1.0 * k) / 0.5) * a
        dx = (1 - ease_out((lt - 0.4 - 1.0 * k) / 0.5)) * 40
        lines = wrap(d, h1, 50 if land else 46, "Bold", W * 0.8)
        for j, ln in enumerate(lines):
            text(d, (x + dx, y + j * 60), ln, 50 if land else 46, WHITE, "Bold", "la", ak, True)
        y += 60 * len(lines) + 6
        text(d, (x + dx, y), h2, 32 if land else 32, MUTED, "Regular", "la", ak)
        y += 92
    return flatten(img, layer)


def card_how(W, H, lt, dur, fi, run):
    img = Image.new("RGB", (W, H), (9, 12, 17))
    layer, d = overlay_draw(img)
    a = fade_io(lt, dur, 0.3, 0.4)
    land = W > H
    text(d, (W / 2, H * 0.12), "HOW ARIADNE WORKS", 26, ACC, "Bold", "mm", a, tracking=3)
    steps = [("1", "Knows where it is", "Wheels and gyro fused in a filter that also reports how unsure it is."),
             ("2", "Refuses fake GPS", "No satellite fix is trusted once the robot is underground."),
             ("3", "Stops when the link drops", "Halts within one second, then waits for the operator."),
             ("4", "Comes home, or holds safe", "Drives back along its own breadcrumbs, only if it is sure enough.")]
    if land:
        cw, gap = W * 0.2, W * 0.02
        x_start = (W - 4 * cw - 3 * gap) / 2
        xs = [x_start + k * (cw + gap) for k in range(4)]
        ys = [H * 0.27] * 4
    else:
        cw = W * 0.4
        xs = [W * 0.07, W * 0.53, W * 0.07, W * 0.53]
        ys = [H * 0.2, H * 0.2, H * 0.56, H * 0.56]
    ch = H * (0.46 if land else 0.33)
    for k, (n, h1, h2) in enumerate(steps):
        ak = ease((lt - 0.3 - 0.9 * k) / 0.45) * a
        dy = (1 - ease_out((lt - 0.3 - 0.9 * k) / 0.45)) * 30
        x, y = xs[k], ys[k] + dy
        rrect(d, (x, y, x + cw, y + ch), 22, fill=(20, 26, 34, int(255 * ak)), outline=(60, 72, 86, int(255 * ak)), width=2)
        d.ellipse((x + 30, y + 30, x + 96, y + 96), fill=ACC + (int(255 * ak),))
        text(d, (x + 63, y + 63), n, 36, (9, 12, 17), "Bold", "mm", ak)
        for j, ln in enumerate(wrap(d, h1, 36, "Bold", cw - 60)):
            text(d, (x + 30, y + 130 + j * 44), ln, 36, WHITE, "Bold", "la", ak)
        yy = y + 130 + 44 * len(wrap(d, h1, 36, "Bold", cw - 60)) + 16
        for j, ln in enumerate(h2.split("\n")):
            for jj, l2 in enumerate(wrap(d, ln, 27, "Regular", cw - 60)):
                text(d, (x + 30, yy), l2, 27, MUTED, "Regular", "la", ak)
                yy += 37
    if land:
        text(d, (W / 2, H * 0.9), "Open ROS 2 stack  ·  works with Nav2  ·  plugs into existing UGVs", 28, MUTED, "Medium", "mm",
             ease((lt - 4.0) / 0.5) * a)
    return flatten(img, layer)


def card_numbers(W, H, lt, dur, fi, stats):
    img = Image.new("RGB", (W, H), (9, 12, 17))
    layer, d = overlay_draw(img)
    a = fade_io(lt, dur, 0.3, 0.4)
    land = W > H
    text(d, (W / 2, H * 0.13), "STRESS-TESTED IN SIMULATION", 26, ACC, "Bold", "mm", a, tracking=3)
    items = stats
    cols = 2
    cw = W * (0.36 if land else 0.42)
    for k, (val, fmt, lab, col) in enumerate(items):
        r_, c_ = divmod(k, cols)
        x = W / 2 + (c_ - 0.5) * (cw + W * 0.05)
        y = H * (0.34 if land else 0.33) + r_ * H * (0.27 if land else 0.27)
        p = ease_out((lt - 0.3 - 0.35 * k) / 1.2)
        ak = ease((lt - 0.3 - 0.35 * k) / 0.4) * a
        text(d, (x, y), fmt(val, p), 110 if land else 92, col, "Bold", "mm", ak, True)
        for j, ln in enumerate(wrap(d, lab, 30, "Medium", cw)):
            text(d, (x, y + 90 + j * 38), ln, 30, MUTED, "Medium", "mm", ak)
    return flatten(img, layer)


def card_honest(W, H, lt, dur, fi, run, lines):
    img = bg_footage(run, "cam_chase", run.t1 - 20 + lt, W, H, fi, dark=0.72, blur=8)
    layer, d = overlay_draw(img)
    a = fade_io(lt, dur, 0.3, 0.4)
    x = W * 0.1
    text(d, (x, H * 0.22), "WHERE IT STANDS", 26, ACC, "Bold", "la", a, tracking=3)
    y = H * 0.32
    for k, (h1, col) in enumerate(lines):
        ak = ease((lt - 0.3 - 0.7 * k) / 0.4) * a
        d.ellipse((x, y + 14, x + 16, y + 30), fill=col + (int(255 * ak),))
        for j, ln in enumerate(wrap(d, h1, 40, "SemiBold", W * 0.74)):
            text(d, (x + 36, y + 22), ln, 40, WHITE, "SemiBold", "lm", ak)
            y += 54
        y += 34
    return flatten(img, layer)


FIELD = {  # overridden by --field JSON: field-test plan and hardware, shown on the kit, status and end cards
    "next": "Next three weeks: field tests with partners in Sweden, Finland and Poland.",
    "end": "Field tests on real UGVs in Sweden, Finland and Poland: next three weeks.",
    "kit_title": "ARIADNE NAV KIT  ·  ANK-1  ·  BOLT-ON FOR TRACKED UGVS",
    "kit": [("Carriers", "Medium tracked UGV, 1–1.6 t class, for road and metro tunnels; compact tracked UGV, 50–100 kg, for basements and rubble"),
            ("Ranging", "128-beam 3-D lidar, 90° vertical field of view, 0.5–35 m: sees floor, walls and roof at once"),
            ("Inertial", "Tactical-grade MEMS IMU, gyro bias below 1°/h, plus track encoders"),
            ("Vision", "640×512 long-wave thermal camera for smoke and dark; global-shutter stereo pair"),
            ("Compute", "Embedded GPU computer, sealed IP67, ROS 2 Jazzy with Nav2"),
            ("Truth", "Surveyed markers and a total station on every test site, so every reported error is measured")],
}


def card_kit(W, H, lt, dur, fi, run):
    img = bg_footage(run, "cam_chase", run.t0 + 30 + lt * 2, W, H, fi, dark=0.78, blur=10)
    layer, d = overlay_draw(img)
    a = fade_io(lt, dur, 0.3, 0.4)
    land = W > H
    x = W * (0.1 if land else 0.07)
    text(d, (x, H * 0.12), FIELD["kit_title"], 26, ACC, "Bold", "la", a, tracking=3)
    y = H * (0.22 if land else 0.19)
    lab_w = W * (0.17 if land else 0.24)
    fs, lh, gap = (38, 50, 40) if land else (32, 42, 34)
    for k, (lab, val) in enumerate(FIELD["kit"]):
        ak = ease((lt - 0.3 - 0.35 * k) / 0.4) * a
        text(d, (x, y + 4), lab.upper(), 24 if land else 22, MUTED, "Bold", "la", ak, tracking=2)
        lines = wrap(d, val, fs, "SemiBold", W - x * 2 - lab_w)
        for j, ln in enumerate(lines):
            text(d, (x + lab_w, y - 6 + j * lh), ln, fs, WHITE, "SemiBold", "la", ak)
        y += lh * len(lines) + gap
    return flatten(img, layer)


def card_end(W, H, lt, dur, fi, run):
    img = bg_footage(run, "cam_hero", run.t0 + 60 + lt * 2, W, H, fi, dark=0.7, blur=10)
    layer, d = overlay_draw(img)
    a = fade_io(lt, dur, 0.5, 0.6)
    land = W > H
    text(d, (W / 2, H * 0.36), "ARIADNE", 130 if land else 120, WHITE, "Black", "mm", a, True, tracking=14)
    text(d, (W / 2, H * 0.36 + 105), "Underground navigation that knows when to come home.", 36 if land else 30, WHITE,
         "Medium", "mm", a)
    text(d, (W / 2, H * 0.62), FIELD["end"], 34 if land else 31, ACC, "SemiBold",
         "mm", ease((lt - 0.8) / 0.5) * a)
    text(d, (W / 2, H * 0.86), "Navigation and safe return only. No targeting, no weapons.", 24, MUTED, "Medium", "mm",
         ease((lt - 1.2) / 0.5) * a)
    return flatten(img, layer)


def card_chapter(W, H, lt, dur, fi, run, cam, t_sim, kicker, title, note):
    """Montage shot: one mission's footage with a chapter label and a single fact."""
    img = bg_footage(run, cam, t_sim(lt), W, H, fi, dark=0.05)
    layer, d = overlay_draw(img)
    a = fade_io(lt, dur, 0.3, 0.3)
    land = W > H
    g = np.linspace(0, 1, H)[:, None]
    grad = Image.fromarray((np.repeat(np.clip(g * 2.2 - 1.1, 0, 1) * 210, W, 1)).astype(np.uint8), "L")
    layer.paste(Image.new("RGBA", (W, H), (5, 8, 12, 255)), (0, 0), grad)
    d = ImageDraw.Draw(layer)
    x = 60 if land else 50
    text(d, (x, H - 230), kicker, 24, ACC, "Bold", "la", a, tracking=3)
    text(d, (x, H - 190), title, 58 if land else 50, WHITE, "Bold", "la", a, True)
    for j, ln in enumerate(wrap(d, note, 30, "Regular", W - 2 * x)):
        text(d, (x, H - 108 + j * 40), ln, 30, MUTED, "Regular", "la", a)
    out = flatten(img, layer)
    return badge(out, W, H, "Gazebo + ROS 2")


# ------------------------------------------------------------------ build
def load_stats(campaign_dir):
    rows = list(csv.DictReader(open(os.path.join(campaign_dir, "runs.csv"))))
    n = len(rows)
    envs = len({r["env"] for r in rows})
    spoof = [r for r in rows if r["fault"] in ("gnss_spoof_jump", "gnss_spoof_drift")]
    def ok(r):
        v = r.get("spoof_rejected") or r.get("spoof_ok") or ""
        return str(v).lower() in ("1", "true", "1.0")
    rej = sum(ok(r) for r in spoof)
    return n, envs, rej, len(spoof)


def storyboard(runs_dir, campaign_dir, W, H):
    R = {os.path.basename(p): Run(p) for p in sorted(glob.glob(f"{runs_dir}/*")) if os.path.exists(f"{p}/result.json")}
    hero = R["service_tunnel"]
    shots = []
    shots.append(Shot(3.6, lambda lt, fi: card_hook(W, H, lt, 3.6, fi, hero)))
    shots.append(Shot(3.2, lambda lt, fi: card_title(W, H, lt, 3.2, fi, hero)))
    shots.append(Shot(6.0, lambda lt, fi: card_problem(W, H, lt, 6.0, fi, hero)))
    shots.append(Shot(6.5, lambda lt, fi: card_how(W, H, lt, 6.5, fi, hero)))

    # hero mission: service tunnel with GNSS spoofing and a link loss
    run = hero
    lost = run.lost
    hold = run.event("HOLDING") or lost + 0.5
    ret = run.event("RETURNING") or hold + 10
    end = run.t1
    spoof_t = [ts for ts, k, *_ in run.spoof if k != "gnss"]
    first_spoof = spoof_t[0] if spoof_t else run.t0 + 25
    keys = [(0.0, run.t0 + 2), (3.0, first_spoof - 0.6), (7.5, first_spoof + 9), (11.0, lost - 2.0), (14.5, lost + 1.2),
            (17.0, ret - 1), (17.0 + max(4.0, (end - ret) / 10.0), end)]
    tmap = mission_timemap(run, keys)
    mdur = keys[-1][0]
    def speed_of(v):
        for (v0, s0), (v1, s1) in zip(keys, keys[1:]):
            if v0 <= v < v1:
                return round((s1 - s0) / max(v1 - v0, 1e-6))
        return None
    stop_s = run.res.get("stop_time_s") or 0
    cams = [(0.0, "cam_chase"), (3.0, "cam_onboard"), (5.5, "cam_chase"), (11.0, "cam_onboard"), (13.0, "cam_chase"), (17.0, "cam_hero"),
            (17.0 + (mdur - 17.0) * 0.5, "cam_chase")]
    caps = [(0.2, 3.0, "Service tunnel. The operator drives in; GPS is lost at the portal."),
            (3.1, 7.4, "Someone fakes the GPS signal. Ariadne ignores every fake fix."),
            (7.6, 10.9, "It keeps its own position from wheels and gyro."),
            (11.0, 14.4, f"The radio link drops. The robot stops in {stop_s:.2f} s."),
            (14.5, 17.0, "It waits 10 s for the operator. Nobody answers."),
            (17.1, mdur - 0.2, "Confident in its position, it drives back to the entry on its own.")]
    rej_total = hero.rejected(end)
    calls = [(3.4, 7.4, f"FAKE GPS REJECTED", WARN), (11.1, 13.6, "LINK LOST · STOPPED", BAD),
             (17.1, 19.6, "RETURNING HOME", ACC)]
    if hero.res.get("reached") or hero.res.get("final_dist_to_entry_m", 99) <= 3.0:
        calls.append((mdur - 2.4, mdur, "HOME", OK))
    def mission_fn(lt, fi, run=run, tmap=tmap, cams=cams, caps=caps, calls=calls, speed_of=speed_of):
        img, active = shot_mission((W, H), lt, mdur, run, tmap, cams, caps, calls, "Gazebo Harmonic + ROS 2 Jazzy", speed_of, fi)
        for v0, v1, s in active:
            img = caption(img, s, fade_io(lt - v0, v1 - v0, 0.25, 0.25), W, H)
        return img
    shots.append(Shot(mdur, mission_fn))

    # disaster montage
    montage = [("reactor_building", "INSPIRED BY FUKUSHIMA DAIICHI, 2011", "Reactor building",
                "Robots sent into the reactor buildings lost their tether or radio again and again."),
               ("flooded_metro", "INSPIRED BY THE ZHENGZHOU METRO FLOOD, 2021", "Flooded metro tunnel",
                "Water on the floor makes wheels slip. Ariadne's error estimate grows to match."),
               ("mine_collapse", "INSPIRED BY MINE RESCUES SUCH AS COPIAPÓ, 2010", "Collapsed mine drift",
                "Narrow, rough, no light. The robot drives on its own lamps and laser scanner.")]
    for key, kicker, title, note in montage:
        if key not in R:
            continue
        rr = R[key]
        tl = rr.lost or (rr.t0 + 30)
        t_sim = lambda lt, rr=rr, tl=tl: tl - 18 + lt * 4.5
        cam = "cam_chase"
        shots.append(Shot(4.6, lambda lt, fi, rr=rr, cam=cam, t_sim=t_sim, kicker=kicker, title=title, note=note:
                          card_chapter(W, H, lt, 4.6, fi, rr, cam, t_sim, kicker, title, note)))

    n, envs, rej, nsp = load_stats(campaign_dir)
    stats = [(n, lambda v, p: f"{int(v * p):,}", "simulated missions in tunnels, sewers, pipelines and collapsed buildings", WHITE),
             (envs, lambda v, p: f"{int(round(v * p))}", "disaster-inspired environments", WHITE),
             (rej, lambda v, p, n=nsp: f"{int(v * p)} / {n}", "simulated GPS spoofing attacks rejected", WARN),
             (1.0, lambda v, p: "< 1 s", "to stop after the radio link drops, in every Gazebo run", OK)]
    shots.append(Shot(6.0, lambda lt, fi: card_numbers(W, H, lt, 6.0, fi, stats)))
    honest = [("All footage here is simulation: Gazebo Harmonic + ROS 2.", WHITE),
              ("Drift is 3–5% of distance in regular tunnels, worse in rubble and water.", WHITE),
              ("Real-world numbers come from the field tests, and we will publish them.", WHITE),
              (FIELD["next"], ACC)]
    shots.append(Shot(6.0, lambda lt, fi: card_honest(W, H, lt, 6.0, fi, hero, honest)))
    shots.append(Shot(7.0, lambda lt, fi: card_kit(W, H, lt, 7.0, fi, hero)))
    shots.append(Shot(4.5, lambda lt, fi: card_end(W, H, lt, 4.5, fi, hero)))
    return shots


_SHOTS = None


def _init(runs, campaign, W, H, field=None):
    global _SHOTS
    if field:
        FIELD.update(field)
    _SHOTS = storyboard(runs, campaign, W, H)


def _render(args):
    fi, out_dir = args
    t = fi / FPS
    acc = 0.0
    for k, s in enumerate(_SHOTS):
        if t < acc + s.dur or k == len(_SHOTS) - 1:
            img = s.fn(min(t - acc, s.dur - 1e-3), fi)
            # 6-frame cross-dissolve into the next shot
            if k + 1 < len(_SHOTS) and t > acc + s.dur - 0.2:
                nxt = _SHOTS[k + 1].fn(0.0, fi)
                img = Image.blend(img, nxt, ease((t - (acc + s.dur - 0.2)) / 0.2))
            img.save(f"{out_dir}/{fi:05d}.jpg", quality=93)
            return
        acc += s.dur


def soundtrack(path, dur, sr=44100):
    """Generated ambient bed (no third-party music): low drone, slow pulse, soft swells at cuts."""
    t = np.arange(int(dur * sr)) / sr
    rng = np.random.default_rng(1)
    drone = sum(a * np.sin(2 * np.pi * f * t + p) for a, f, p in ((0.25, 55, 0), (0.18, 82.4, 1), (0.1, 110, 2), (0.05, 164.8, 3)))
    drone *= 0.6 + 0.4 * np.sin(2 * np.pi * 0.05 * t)
    pulse = np.sin(2 * np.pi * 110 * t) * np.exp(-((t % 0.857) / 0.08)) * 0.12
    noise = np.convolve(rng.normal(0, 1, len(t)), np.ones(400) / 400, "same") * 0.4
    sig = drone + pulse * np.clip((t - 3.5) / 2, 0, 1) + noise
    sig *= np.clip(t / 2.0, 0, 1) * np.clip((dur - t) / 3.0, 0, 1)
    sig = sig / np.abs(sig).max() * 0.35
    import wave
    with wave.open(path, "w") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((sig * 32767).astype(np.int16).tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--square", action="store_true")
    ap.add_argument("--field", default="", help="JSON file with 'next' and 'end' lines about the field tests")
    ap.add_argument("--work", default="/tmp/ariadne_li_frames")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", type=str, default="", help="render only these frame indices (comma list), for checks")
    a = ap.parse_args()
    W, H = (1080, 1080) if a.square else (1920, 1080)
    field = json.load(open(a.field)) if a.field else None
    if field:
        FIELD.update(field)
    shots = storyboard(a.runs, a.campaign, W, H)
    dur = sum(s.dur for s in shots)
    n = int(dur * FPS)
    work = a.work + ("_sq" if a.square else "")
    if not a.only:
        shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    idx = [int(x) for x in a.only.split(",")] if a.only else list(range(n))
    print(f"{len(shots)} shots, {dur:.1f} s, {len(idx)} frames at {W}x{H}")
    with Pool(a.jobs, initializer=_init, initargs=(a.runs, a.campaign, W, H, field)) as pool:
        for k, _ in enumerate(pool.imap_unordered(_render, [(i, work) for i in idx], chunksize=4)):
            if k % 300 == 0:
                print(f"  {k}/{len(idx)}", flush=True)
    if a.only:
        return
    wav = f"{work}/bed.wav"
    soundtrack(wav, dur)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{work}/%05d.jpg", "-i", wav,
                    "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-profile:v", "high",
                    "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", a.out], check=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
