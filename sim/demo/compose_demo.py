"""Edit the detailed demo video (1920x1080, 25 fps) from recorded demo runs.

    python3 compose_demo.py --runs <runs_dir> --out demo.mp4 [--at 12,40.5]   # --at: only stills at these seconds

Footage, maps and numbers come from the runs (frames/, demo.jsonl, result.json) and from results/. No figure is typed
into this file except limits quoted from docs/TEST_CAMPAIGN.md and the kit specification from docs/HARDWARE.md.
"""
import argparse
import bisect
import glob
import json
import math
import os
import shutil
import subprocess
import sys
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "video"), HERE]
import compose_linkedin as cl  # noqa: E402
from pack_replay import stop_after_cut, table  # noqa: E402

FPS, W, H = 25, 1920, 1080
INK, YE, WHITE, MUTED = (16, 20, 24), (255, 216, 74), (243, 245, 246), (178, 188, 197)
BLUE, GREEN, RED, PINK = (124, 196, 255), (125, 219, 163), (255, 122, 107), (200, 100, 170)
AVENIR = "/System/Library/Fonts/Avenir Next.ttc"
FACES = {"Bold": 0, "SemiBold": 2, "Medium": 5, "Regular": 7, "Black": 8}


@lru_cache(maxsize=128)
def font(size, weight="Regular", display=False):
    if os.path.exists(AVENIR):
        return ImageFont.truetype(AVENIR, int(size), index=FACES[weight])
    return ImageFont.truetype(f"{cl.FONT_DIR}/Inter-{weight}.otf", int(size))


cl.font = font
text, wrap, ease = cl.text, cl.wrap, cl.ease


def layer_of(img):
    lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    return lay, ImageDraw.Draw(lay)


def merge(img, lay):
    return Image.alpha_composite(img.convert("RGBA"), lay).convert("RGB")


class Run:
    def __init__(self, d):
        self.rec = [json.loads(x) for x in open(f"{d}/demo.jsonl")]
        self.ts = [r["t"] for r in self.rec]
        self.res = json.load(open(f"{d}/result.json"))
        self.frames = {c: sorted(glob.glob(f"{d}/frames/{c}/*.jpg")) for c in ("cam_chase", "cam_onboard", "cam_hero")}
        self.ft = {c: [float(os.path.basename(p)[:-4]) for p in v] for c, v in self.frames.items()}
        self.move = next(r["t"] for r in self.rec if abs(r["v"]) > 0.1)
        self.cut = next((r["t"] for r in self.rec if r["t"] > self.move and not r["link"]), None)
        self.end = self.ts[-1]
        self.stop = stop_after_cut(self.rec)
        self.walls, seen, last = [], {}, None  # (t, x, y) of each new 10 cm wall cell
        for r in self.rec:
            x, y, a = r["est"]
            if "scan" in r and (last is None or abs(a - last) < 0.04):
                s = np.array(r["scan"]) / 100.0
                b = a - math.pi + np.arange(len(s)) * 2 * (2 * math.pi / 359)
                ok = (s > 0) & (s < 9)
                for px, py in zip(x + .12 * math.cos(a) + s[ok] * np.cos(b[ok]), y + .12 * math.sin(a) + s[ok] * np.sin(b[ok])):
                    k = (round(px * 10), round(py * 10))
                    seen[k] = seen.get(k, 0) + 1
                    if seen[k] == 2:
                        self.walls.append((r["t"], px, py))
            last = a
        self.wt = [w[0] for w in self.walls]

    def i(self, t):
        return min(max(bisect.bisect_right(self.ts, t) - 1, 0), len(self.ts) - 1)

    def at(self, t):
        return self.rec[self.i(t)]

    def last(self, key, t):
        return next((self.rec[j][key] for j in range(self.i(t), -1, -1) if key in self.rec[j]), None)

    def mode_t(self, mode, after=0.0):
        return next((r["t"] for r in self.rec if r["mode"] == mode and r["t"] > max(after, self.move)), None)

    def bright(self, cam, a, b, dur):
        """Start of the best-lit stretch of `dur` seconds between a and b: not every moment in a dark tunnel shows much."""
        def light(t):
            return float(np.asarray(self.frame(cam, t).convert("L").resize((64, 36))).mean())
        return max(np.arange(a, max(b - dur, a + .1), 1.0), key=lambda t: min(light(t), light(t + dur / 2), light(t + dur)))

    def frame(self, cam, t):
        v = self.ft[cam]
        return Image.open(self.frames[cam][min(max(bisect.bisect_right(v, t) - 1, 0), len(v) - 1)])


def footage(run, cam, t, w=W, h=H, dark=0.0):
    im = run.frame(cam, t)
    s = max(w / im.width, h / im.height)
    im = im.resize((math.ceil(im.width * s), math.ceil(im.height * s)), Image.BICUBIC)
    a = np.asarray(im.crop(((im.width - w) // 2, (im.height - h) // 2, (im.width - w) // 2 + w, (im.height - h) // 2 + h)), np.float32)
    a = np.clip((a - 118) * 1.12 + 126, 0, 255) * cl.vignette(w, h, 0.4) * (1 - dark)
    return Image.fromarray(a.astype(np.uint8))


def dashed(d, pts, fill, width, on=3, off=2):
    for k in range(0, len(pts) - 1, on + off):
        if len(pts[k:k + on + 1]) > 1:
            d.line(pts[k:k + on + 1], fill=fill, width=width, joint="curve")


def draw_map(img, run, t, box, zoom=None, labels=True):
    """The console's map. zoom: metres across, centred on the robot; otherwise the whole mission."""
    x0, y0, x1, y1 = box
    S = 2
    w, h = (x1 - x0) * S, (y1 - y0) * S
    m = Image.new("RGB", (w, h), INK)
    d = ImageDraw.Draw(m, "RGBA")
    r = run.at(t)
    if zoom:
        cx, cy, k = r["est"][0], r["est"][1], w / zoom
    else:
        p = np.array([q["true"][:2] for q in run.rec])
        lo, hi = p.min(0) - 4.5, p.max(0) + 4.5
        k = min(w / (hi[0] - lo[0]), (h - 60 * S) / (hi[1] - lo[1]))
        cx, cy = (lo + hi) / 2
    P = lambda q: (w / 2 + (q[0] - cx) * k, h / 2 - (q[1] - cy) * k)  # noqa: E731
    cost = run.last("cost", t)
    if r["mode"] == "RETURNING" and cost:
        n, q, ca, sa = cost["n"], cost["res"], math.cos(cost["a"]), math.sin(cost["a"])
        cols = {"1": (108, 74, 132, 85), "2": (168, 80, 143, 140), "3": (224, 112, 157, 210)}
        for j, c in enumerate(cost["d"]):
            if c != "0":
                u, v = (j % n) * q, (j // n) * q
                d.polygon([P((cost["x"] + a * ca - b * sa, cost["y"] + a * sa + b * ca)) for a, b in
                           ((u, v), (u + q, v), (u + q, v + q), (u, v + q))], fill=cols[c])
    s = max(1.6 * S, 0.05 * k)
    for _, x, y in run.walls[:bisect.bisect_right(run.wt, t)]:
        a, b = P((x, y))
        d.rectangle((a - s, b - s, a + s, b + s), fill=(213, 221, 227, 235))
    hist = run.rec[:run.i(t) + 1]
    if len(hist) > 1:
        d.line([P(q["true"]) for q in hist], fill=WHITE + (255,), width=2 * S)
        dashed(d, [P(q["est"]) for q in hist], BLUE + (255,), 3 * S)
    plan = run.last("plan", t)
    if r["mode"] == "RETURNING" and plan and len(plan) > 1:
        d.line([P(q) for q in plan], fill=GREEN + (255,), width=5 * S, joint="curve")
    a, b = P((0, 0))
    d.ellipse((a - 7 * S, b - 7 * S, a + 7 * S, b + 7 * S), fill=YE)
    if labels:
        d.text((a, b + 14 * S), "Entry", font=font(20 * S, "SemiBold"), fill=YE, anchor="mt")
    if r["spoof"] and r.get("fake"):
        a, b = P(r["fake"])
        a, b = min(max(a, 20 * S), w - 20 * S), min(max(b, 20 * S), h - 20 * S)
        z = 9 * S
        d.line((a - z, b - z, a + z, b + z), fill=RED, width=4 * S)
        d.line((a - z, b + z, a + z, b - z), fill=RED, width=4 * S)
        right = a > w * 0.72
        d.text((a + (-16 if right else 16) * S, b), "Fake GNSS position", font=font(20 * S, "SemiBold"), fill=RED, anchor="rm" if right else "lm")
    c = r["cov"]
    vals, vecs = np.linalg.eigh([[c[0], c[1]], [c[1], c[2]]])
    ang = np.linspace(0, 2 * math.pi, 40)
    el = (vecs * (2 * np.sqrt(np.maximum(vals, 0)))) @ np.stack([np.cos(ang), np.sin(ang)])
    d.polygon([P((r["est"][0] + u, r["est"][1] + v)) for u, v in el.T], fill=BLUE + (60,), outline=BLUE + (255,))
    a, b = P(r["est"])
    th = r["est"][2]
    if zoom:  # to scale: 0.8 x 0.72 m with tracks
        ca, sa = math.cos(th), math.sin(th)
        d.polygon([P((r["est"][0] + u * ca - v * sa, r["est"][1] + u * sa + v * ca)) for u, v in
                   ((.4, .36), (.4, -.36), (-.4, -.36), (-.4, .36))], fill=(80, 92, 70), outline=YE, width=3 * S)
    d.polygon([(a + q * S * math.cos(th + f), b - q * S * math.sin(th + f)) for q, f in ((14, 0), (11, 2.5), (11, -2.5))], fill=YE)
    img.paste(m.resize((x1 - x0, y1 - y0), Image.LANCZOS), (x0, y0))
    return img


KEYS = (("Laser map", (213, 221, 227)), ("Ariadne's position", BLUE), ("True path", WHITE))
KEYS_NAV = KEYS + (("Nav2 plan", GREEN), ("Nav2 costmap", PINK))


def legend(img, x, y, keys, size=20):
    lay, d = layer_of(img)
    for name, col in keys:
        d.rounded_rectangle((x, y - 3, x + 26, y + 3), 3, fill=col)
        x += 36 + text(d, (x + 36, y), name, size, WHITE, "Medium", "lm") + 28
    return merge(img, lay)


MODES = {"NOMINAL": ("Operator driving", GREEN), "STOPPING": ("Stopping", RED), "HOLDING": ("Waiting for the link", YE),
         "RETURNING": ("Driving itself home", BLUE), "HOLD_SAFE": ("Holding safe", YE)}


def strip(img, run, t, speed=None):
    """Status strip along the bottom: the same values as the live console."""
    r = run.at(t)
    lay, d = layer_of(img)
    d.rectangle((0, H - 104, W, H), fill=INK + (255,))
    err = math.hypot(r["est"][0] - r["true"][0], r["est"][1] - r["true"][1])
    name, col = MODES.get(r["mode"], (r["mode"], WHITE))
    if r["mode"] == "NOMINAL" and not r["auto"]:
        name = "Operator in control"
    if run.rec[-1]["rej"] == run.rec[-1]["sent"]:  # the robot reports refusals once a second: do not show that delay as a fix let through
        r = {**r, "sent": max(r["rej"], 1) if r["sent"] else 0}
    cells = [("State", name, col, 430), ("Radio link", "Up" if r["link"] else "Lost", GREEN if r["link"] else RED, 220),
             ("Fake fixes refused", f"{r['rej']} of {r['sent']}" if r["sent"] else "none sent", WHITE, 280), ("Own uncertainty (1σ)", f"{r['std']:.2f} m", WHITE, 310),
             ("Real position error", f"{err:.2f} m", WHITE, 300), ("To entry", f"{math.hypot(*r['true'][:2]):.0f} m", WHITE, 190)]
    x = 40
    for lab, val, c, w in cells:
        text(d, (x, H - 84), lab, 21, MUTED, "Medium", "la")
        text(d, (x, H - 58), val, 33, c, "Bold", "la")
        x += w
    lab = "Gazebo simulation" + (f", {speed}× speed" if speed and speed > 1 else "")
    text(d, (W - 28, 34), lab, 22, WHITE, "SemiBold", "rm")
    return merge(img, lay)


def caption(img, s, a, y=None, x0=0, x1=W):
    if not s or a <= 0:
        return img
    lay, d = layer_of(img)
    size = 40
    lines = wrap(d, s, size, "SemiBold", (x1 - x0) * 0.84)
    lh, bw = size * 1.28, max(d.textlength(q, font=font(size, "SemiBold")) for q in lines) + 56
    y = (y or H - 140) - lh * len(lines) - 26
    cx = (x0 + x1) / 2
    d.rounded_rectangle((cx - bw / 2, y, cx + bw / 2, y + lh * len(lines) + 26), 8, fill=INK + (int(225 * a),))
    for k, q in enumerate(lines):
        text(d, (cx, y + 13 + lh * (k + .5)), q, size, WHITE, "SemiBold", "mm", a)
    return merge(img, lay)


def mission(run, keys, caps, cams):
    """keys: [(video s, sim t)]; caps: [(from s, to s, text)]; cams: [(from s, view)]. Views: chase, onboard, front, split, map."""
    dur = keys[-1][0]

    def fn(lt, fi):
        t = float(np.interp(lt, [k[0] for k in keys], [k[1] for k in keys]))
        sp = next((round((b[1] - a[1]) / max(b[0] - a[0], 1e-6)) for a, b in zip(keys, keys[1:]) if lt < b[0]), 1)
        view = [c for v, c in cams if lt >= v][-1]
        mapw = 700
        if view == "map":
            img = draw_map(Image.new("RGB", (W, H), INK), run, t, (0, 70, W, H - 104), zoom=15)
            img = legend(img, 40, 40, KEYS_NAV, 24)
        else:
            cam = {"split": "cam_chase", "chase": "cam_chase", "onboard": "cam_onboard", "front": "cam_hero"}[view]
            img = Image.new("RGB", (W, H), INK)
            img.paste(footage(run, cam, t, W - mapw, H - 104), (0, 0))
            img = draw_map(img, run, t, (W - mapw, 64, W, H - 104))
            img = legend(img, W - mapw + 22, H - 130, KEYS, 19)
        img = strip(img, run, t, sp)
        for a, b, s in caps:
            if a <= lt <= b:
                img = caption(img, s, cl.fade_io(lt - a, b - a, .25, .25), x1=W if view == "map" else W - mapw)
        return img
    return dur, fn


def card(fn, dur):
    return dur, fn


def bg(run, cam, t, dark):
    return footage(run, cam, t, dark=dark)


def build(runs_dir):
    R = {n: Run(f"{runs_dir}/{n}") for n in ("tunnel", "reactor", "mine", "metro") if os.path.exists(f"{runs_dir}/{n}/result.json")}
    tun, tab = R["tunnel"], table()
    shots = []

    def hook(lt, fi):
        img = bg(tun, "cam_onboard", tun.move + 6 + lt * 1.5, .25)
        lay, d = layer_of(img)
        for k, (s, col) in enumerate((("No GPS.", WHITE), ("No radio.", WHITE), ("The robot still comes home.", YE))):
            text(d, (110, 380 + k * 118), s, 104, col, "Bold", "lm", ease((lt - .2 - k * .9) / .4))
        text(d, (W - 28, 34), "Gazebo simulation", 22, WHITE, "SemiBold", "rm")
        return merge(img, lay)
    shots.append(card(hook, 5.0))

    def title(lt, fi):
        img = bg(tun, "cam_hero", tun.move + 28 + lt, .1)
        lay, d = layer_of(img)
        d.rectangle((0, H - 270, W, H), fill=YE + (255,))
        text(d, (110, H - 168), "Ariadne", 118, INK, "Bold", "lm")
        text(d, (640, H - 180), "Navigation and safe return for ground robots", 46, INK, "SemiBold", "lm")
        text(d, (640, H - 118), "Demonstrated in Gazebo with ROS 2 and the Nav2 planner", 34, INK, "Medium", "lm")
        return merge(img, lay)
    shots.append(card(title, 4.5))

    hz = {}
    for r in tun.rec:
        if tun.move < r["t"] < tun.cut and r.get("hz"):
            for k, v in r["hz"].items():
                hz.setdefault(k, []).append(v)
    hz = {k: float(np.median(v)) for k, v in hz.items()}

    def graph(lt, fi):
        img = Image.new("RGB", (W, H), INK)
        lay, d = layer_of(img)
        text(d, (110, 110), "What runs on the robot", 60, WHITE, "Bold", "lm")
        text(d, (110, 172), "Standard ROS 2 nodes and messages. Rates measured during the mission you are about to see.", 30, MUTED, "Medium", "lm")

        def box(k, x, y, w, h, head, sub, hot=False):
            a = ease((lt - .3 - k * .55) / .4)
            d.rounded_rectangle((x, y, x + w, y + h), 10, fill=(YE if hot else (38, 46, 54)) + (int(255 * a),))
            c = INK if hot else WHITE
            text(d, (x + 24, y + 40), head, 32, c, "Bold", "lm", a)
            for j, s in enumerate(wrap(d, sub, 27, "Medium", w - 44)):
                text(d, (x + 24, y + 84 + j * 36), s, 27, INK if hot else MUTED, "Medium", "lm", a)

        def arrow(k, pts, lab="", lx=0, ly=0, anchor="mm"):
            a = ease((lt - .3 - k * .55) / .4)
            col = MUTED + (int(255 * a),)
            d.line(pts, fill=col, width=4)
            (ax, ay), (bx, by) = pts[-2:]
            th = math.atan2(by - ay, bx - ax)
            d.polygon([(bx, by)] + [(bx - 18 * math.cos(th + f), by - 18 * math.sin(th + f)) for f in (.45, -.45)], fill=col)
            if lab:
                text(d, (lx, ly), lab, 22, WHITE, "Medium", anchor, a)
        sens = (("Tracks", "/odom"), ("Gyro", "/imu"), ("Laser scanner", "/scan"))
        for k, (n, top) in enumerate(sens):
            box(k * .4, 110, 260 + k * 190, 330, 130, n, f"{top}, {hz.get(top, 0):.0f} per second")
            arrow(1.6, [(440, 325 + k * 190), (560, 325 + k * 190)])
        box(1.6, 570, 260, 400, 510, "ariadne_odometry", "Works out where the robot is, and how sure it is. Checks tracks, gyro and laser against each other. "
            "Refuses satellite fixes that cannot be true underground.", True)
        arrow(3, [(970, 515), (1090, 515)], f"{hz.get('/ariadne_odometry/odometry', 0):.0f}/s", 1028, 490)
        box(3, 1100, 260, 330, 510, "ariadne_return", "Watches the radio. Stops when the link drops, waits, then decides: drive home along the recorded trail, or hold.", True)
        arrow(4.4, [(1430, 515), (1530, 515)], "goals", 1478, 490)
        box(4.4, 1540, 260, 270, 510, "Nav2", "Plans the path and steers around walls. A collision monitor has the last word on speed.")
        box(5.4, 1000, 850, 400, 120, "Operator's radio", f"Heartbeat, {hz.get('/ocu/heartbeat', 0):.0f} per second")
        arrow(5.4, [(1265, 850), (1265, 782)])
        arrow(6, [(1675, 770), (1675, 910), (1560, 910)], "", 0, 0)
        text(d, (1545, 910), "to tracks", 24, WHITE, "SemiBold", "rm", ease((lt - 3.6) / .4))
        return merge(img, lay)
    shots.append(card(graph, 11.0))

    # mission 1, in full
    c, ret, end = tun.cut, tun.mode_t("RETURNING", tun.cut), tun.end
    sp0 = next(r["t"] for r in tun.rec if r["spoof"])
    back, home = end - ret, tun.mode_t("HOLD_SAFE", ret)
    keys = [(0, tun.move - 1), (7, tun.move + 9), (7.01, sp0 - 1), (15, sp0 + 7), (22, c - 2), (28, c + 4), (32, ret - 1), (36, ret + 3),
            (46, ret + 3 + min(20, back * .35)), (55, home), (58, end)]
    stop = tun.stop
    rej, sent = tun.rec[-1]["rej"], tun.rec[-1]["sent"]
    caps = [(.4, 6.6, "The operator drives in. The robot maps the walls and keeps track of its own position."),
            (7.3, 14.6, "An attacker broadcasts a fake satellite position, 40 m to the side."),
            (15, 21.4, f"Ariadne refused {rej} of the {sent} fake fixes sent in this mission."),
            (22.6, 27.8, f"The radio link is cut. The robot stands still {stop:.1f} s later."),
            (28.2, 31.8, "It waits 10 seconds for the operator."),
            (32.4, 36, "Nobody answers, and it is sure enough of its position. It turns for home."),
            (36.4, 45.6, "Nav2 plans each leg from the live laser scan. No map was loaded beforehand."),
            (46.4, 54, "It follows the trail it recorded on the way in."),
            (55, 57.8, f"Stopped {tun.res['final_dist_to_entry_m']:.1f} m from the entry, waiting for its operator.")]
    shots.append(mission(tun, keys, caps, [(0, "chase"), (15, "onboard"), (22, "chase"), (32, "chase"), (36, "map"), (46, "chase"), (50, "front"), (53, "chase")]))

    def follow(name, head, sub, caps_fn, speeds=(6, 7, 14), lead=14):
        r = R[name]
        rt, cc = r.mode_t("RETURNING", r.cut), r.cut
        a, b, z = speeds
        t_in = r.bright("cam_chase", r.move + 3, cc, 3.5)

        def intro(lt, fi):
            img = bg(r, "cam_chase", t_in + lt, .1)
            lay, d = layer_of(img)
            d.rectangle((0, H - 220, W, H), fill=YE + (255,))
            text(d, (110, H - 138), head, 76, INK, "Bold", "lm")
            text(d, (110, H - 62), sub, 34, INK, "Medium", "lm")
            text(d, (W - 28, 34), "Gazebo simulation", 22, WHITE, "SemiBold", "rm")
            return merge(img, lay)
        shots.append(card(intro, 3.5))
        home = r.mode_t("HOLD_SAFE", rt)
        k = [(0, cc - lead), (a, cc - 1), (a + b, rt)] + ([(a + b + z - 2.5, home)] if home else []) + [(a + b + z, r.end)]
        cp, cm = caps_fn(r, a, b, z)
        shots.append(mission(r, k, cp, cm))

    if "reactor" in R:
        follow("reactor", "Reactor building", "Narrow, dark, full of bends. Modelled on conditions at Fukushima Daiichi.", lambda r, a, b, z: (
            [(.4, a - .3, "The robot's own lamps are the only light. The laser does not need any."),
             (a + .2, a + b - .3, f"Link lost. Stopped in {r.stop:.1f} s, then waiting."),
             (a + b + .3, a + b + z * .55, "On the way home Nav2 threads the bends."),
             (a + b + z - 3, a + b + z - .1, f"Stopped {r.res['final_dist_to_entry_m']:.1f} m from the entry. Position error at link loss: {r.res['error_at_link_loss_m']:.1f} m.")],
            [(0, "chase"), (a, "chase"), (a + b + 1, "map"), (a + b + z * .5, "chase")]), lead=7)
    if "mine" in R:
        r = R["mine"]
        rs = next(q["t"] for q in r.rec if q["t"] > r.cut and q["link"])
        rt = r.mode_t("RETURNING", r.cut)
        f0 = 11 + 9 * (rs - rt) / (r.end - rt)
        follow("mine", "Mine drift", "What happens when the radio comes back.", lambda r, a, b, z: (
            [(.4, a - .3, "Uneven rock walls, no light."), (a + .2, a + b - .3, f"The link drops. Stopped in {r.stop:.1f} s, then waiting."),
             (a + b + .3, f0 - .2, "It starts home on its own."),
             (f0 + .1, a + b + z - .1, "The link returns. The robot stops driving itself, and the operator has control again.")],
            [(0, "chase"), (a + b, "map"), (a + b + 4, "chase")]), (5, 6, 9))
    if "metro" in R:
        follow("metro", "Flooded metro", "A wide, dark tunnel with standing water.", lambda r, a, b, z: (
            [(.4, a - .3, "Few features for the laser, in a tunnel over 5 m wide."), (a + .2, a + b - .3, "Link lost, stopped, waiting."),
             (a + b + .3, a + b + z * .6, "It drives home past the standing water."),
             (a + b + z - 2.4, a + b + z - .1, f"Home again, {r.res['final_dist_to_entry_m']:.1f} m from the entry.")],
            [(0, "chase")]), (4, 4, 9))

    slow = json.load(open(f"{HERE}/../../results/demo/mine_collapse_9_relink_overloaded/result.json"))["stop_after_cut_s"]
    ms = sorted(tab["missions"], key=lambda q: q["error_at_link_loss_m"])
    names = {"service_tunnel": "Service tunnel", "mine_collapse": "Mine drift", "sewer_pipe": "Sewer pipe", "reactor_building": "Reactor building",
             "flooded_metro": "Flooded metro"}
    back = [q for q in ms if q["returned"]]
    home = sum(q["final_dist_to_entry_m"] <= 3 for q in back)
    step = min(100, 880 / len(ms))

    def results(lt, fi):
        img = Image.new("RGB", (W, H), INK)
        lay, d = layer_of(img)
        d.rectangle((0, 0, 620, H), fill=YE + (255,))
        text(d, (70, 330), f"{home} of {len(back)}", 104, INK, "Bold", "lm")
        for j, s in enumerate(wrap(d, "drives home ended at the entry", 38, "SemiBold", 480)):
            text(d, (70, 440 + j * 50), s, 38, INK, "SemiBold", "lm")
        for j, s in enumerate(wrap(d, f"Gazebo with the real Nav2 planner, recorded before slip detection was added. With it, {tab['newest'][0]} of {tab['newest'][1]} standard missions got home. The mine mission shown is not a drive home: the operator took over.", 26, "Medium", 480)):
            text(d, (70, 800 + j * 36), s, 26, INK, "Medium", "lm")
        text(d, (700, 120), "Position error when the link was cut", 44, WHITE, "Bold", "lm")
        top = max(q["error_at_link_loss_m"] for q in ms)
        for j, q in enumerate(ms):
            y, a = 205 + j * step, ease((lt - .3 - j * .15) / .6)
            text(d, (700, y), f"{names[q['env']]}, {q['outbound_m']:.0f} m in", 29, MUTED, "Medium", "lm")
            x = 1130 + 560 * q["error_at_link_loss_m"] / top * a
            d.rectangle((1130, y - step * .28, x, y + step * .28), fill=BLUE + (255,))
            text(d, (x + 18, y), f"{q['error_at_link_loss_m']:.2f} m", 31, WHITE, "Bold", "lm", a)
        return merge(img, lay)
    shots.append(card(results, 8.0))

    def points(head, items, yellow=False):
        def fn(lt, fi):
            img = Image.new("RGB", (W, H), INK)
            lay, d = layer_of(img)
            text(d, (110, 130), head, 60, WHITE, "Bold", "lm")
            y = 235
            for k, (h1, h2) in enumerate(items):
                a = ease((lt - .3 - k * .6) / .4)
                d.line((110, y - 14, W - 110, y - 14), fill=(74, 85, 96, int(255 * a)), width=2)
                text(d, (110, y + 32), h1, 36, YE if yellow else WHITE, "Bold", "lm", a)
                ls = wrap(d, h2, 33, "Medium", 1130)
                for j, s in enumerate(ls):
                    text(d, (680, y + 32 + j * 45), s, 33, (218, 224, 229), "Medium", "lm", a)
                y += 45 * max(1, len(ls)) + 52
            return merge(img, lay)
        return fn
    shots.append(card(points("What it cannot do yet", [
        ("Simulation only", f"Recorded in Gazebo. No figure comes from a real robot. One take on an overloaded computer, where commands arrived late and stopping took {slow:.1f} s, was discarded and filmed again."),
        ("Slipping in straight tunnels", "Sudden slip is noticed, but between smooth, parallel walls the lost distance usually cannot be measured, so the robot holds. If grip fades slowly, the position can be 7 to 9 m off without the robot knowing."),
        ("Fake GNSS at the entrance", "Within 10 m of the entry, satellite fixes are still allowed. In one test, 4 of 125 fake fixes, moving slowly, got through there and shifted the position by 0.3 m."),
        ("Longer trips", "These missions go 20 to 30 m in. In simpler simulations without the laser correction, returns from beyond 50 m often failed."),
        ("Navigation only", "No target detection, no tracking, no link to any weapon.")]), 11.0))
    shots.append(card(points("The field kit, by specification", [
        ("Carrier", "Tracked UGV, 1 to 1.6 t for road and metro tunnels, or 50 to 100 kg for basements and rubble"),
        ("Laser", "3D lidar, 128 beams, 90° vertical view, 0.5 to 35 m"),
        ("Inertial", "Tactical-grade unit, gyro bias below 1°/h, with track encoders"),
        ("Computer", "Sealed embedded GPU computer running ROS 2 Jazzy and Nav2"),
        ("Robot interface", "Track speed in, velocity commands out, emergency stop, 24 V")], True), 8.0))

    def close(lt, fi):
        img = Image.new("RGB", (W, H), YE)
        lay, d = layer_of(img)
        text(d, (110, 460), "Ariadne", 150, INK, "Bold", "lm")
        text(d, (118, 590), "When the link drops, the robot stops, waits and comes home.", 48, INK, "SemiBold", "lm")
        text(d, (118, 660), "If it is not sure enough of its position, it holds instead.", 48, INK, "SemiBold", "lm")
        return merge(img, lay)
    shots.append(card(close, 4.5))
    return shots


SHOTS = None


def init(runs):
    global SHOTS
    SHOTS = build(runs)


def frame(a):
    fi, dst = a
    t, acc = fi / FPS, 0.0
    for k, (dur, fn) in enumerate(SHOTS):
        if t < acc + dur or k == len(SHOTS) - 1:
            img = fn(min(t - acc, dur - 1e-3), fi)
            left = acc + dur - t
            if k + 1 < len(SHOTS) and left < .24:
                img = Image.blend(img, SHOTS[k + 1][1](0.0, fi), ease(1 - left / .24))
            img.save(f"{dst}/{fi:05d}.jpg", quality=93)
            return
        acc += dur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/tmp/ariadne_demo_frames")
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--at", default="", help="stills only, at these seconds")
    a = ap.parse_args()
    shots = build(a.runs)
    dur = sum(s[0] for s in shots)
    acc = 0.0
    for s in shots:
        print(f"{acc:6.1f} s  {s[1].__name__}  {s[0]:.1f}")
        acc += s[0]
    idx = [int(float(x) * FPS) for x in a.at.split(",")] if a.at else list(range(int(dur * FPS)))
    if not a.at:
        shutil.rmtree(a.work, ignore_errors=True)
    os.makedirs(a.work, exist_ok=True)
    with Pool(min(a.jobs, len(idx)), initializer=init, initargs=(a.runs,)) as p:
        for k, _ in enumerate(p.imap_unordered(frame, [(i, a.work) for i in idx], chunksize=1 if a.at else 8)):
            if k % 500 == 0:
                print(f"{k}/{len(idx)}", flush=True)
    if a.at:
        return
    cl.soundtrack(f"{a.work}/bed.wav", dur)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{a.work}/%05d.jpg", "-i", f"{a.work}/bed.wav",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                    "-shortest", "-movflags", "+faststart", a.out], check=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
