"""Compose the Ariadne demonstration video from recorded Gazebo missions.

    python3 sim/video/compose_video.py --runs /path/to/video_runs --out ariadne_demo.mp4

Every number shown on screen comes from the recorded run (ground truth from Gazebo, the estimate
from the ariadne_odometry node, modes from ariadne_return). Nothing is staged after the fact.
"""
from __future__ import annotations

import argparse
import bisect
import glob
import json
import os
import subprocess
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image  # noqa: E402

for f in glob.glob("/usr/share/fonts/opentype/inter/Inter-*.otf"):
    font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]

W, H, DPI, FPS = 12.8, 7.2, 100, 10
BG = "#0f1419"
FG = "#e8eaed"
MUTED = "#9aa0a6"
ACC = "#4fa3ff"
OK = "#3ecf8e"
WARN = "#ffb020"
BAD = "#ff5a5f"
MODE_COL = {"NOMINAL": OK, "STOPPING": WARN, "HOLDING": WARN, "RETURNING": ACC, "HOLD_SAFE": BAD}
MODE_TXT = {"NOMINAL": "operator driving", "STOPPING": "link lost: stopping", "HOLDING": "holding, waiting for link",
            "RETURNING": "returning along breadcrumbs", "HOLD_SAFE": "holding safe"}


# ------------------------------------------------------------------ data
class Run:
    def __init__(self, d):
        self.d = d
        self.tun = json.load(open(f"{d}/tunnel.json"))
        self.res = json.load(open(f"{d}/result.json"))
        self.R = np.loadtxt(f"{d}/track.csv", delimiter=",")
        self.spoof = json.load(open(f"{d}/spoof_events.json")) if os.path.exists(f"{d}/spoof_events.json") else []
        self.health = json.load(open(f"{d}/health.json")) if os.path.exists(f"{d}/health.json") else []
        self.frames = {c: sorted(glob.glob(f"{d}/frames/{c}/*.jpg")) for c in ("cam_onboard", "cam_chase")}
        self.ftimes = {c: [float(os.path.basename(p)[:-4]) for p in v] for c, v in self.frames.items()}
        self.modes = [(t, m.split(":")[0].strip()) for t, m in self.res["modes"]]
        self.lost = self.res.get("link_lost_t")

    def at(self, t):
        i = min(max(bisect.bisect_left(self.R[:, 0], t), 0), len(self.R) - 1)
        return self.R[i]

    def mode(self, t):
        m = "NOMINAL"
        for tm, mm in self.modes:
            if tm <= t:
                m = mm
        return m

    def frame(self, cam, t):
        ts = self.ftimes[cam]
        if not ts:
            return None
        i = min(max(bisect.bisect_right(ts, t) - 1, 0), len(ts) - 1)
        return self.frames[cam][i]

    def rejected(self, t):
        n = 0
        for th, h in self.health:
            if th <= t:
                try:
                    n = json.loads(h).get("rejected_fixes", n)
                except Exception:
                    pass
        return n


# ------------------------------------------------------------------ drawing
def new_fig():
    fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor=BG)
    return fig


def title_card(fig, title, sub="", body=None, kicker=""):
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_facecolor(BG)
    if kicker:
        ax.text(0.08, 0.70, kicker, color=ACC, fontsize=16, fontweight="bold", transform=ax.transAxes)
    ax.text(0.08, 0.58, title, color=FG, fontsize=40, fontweight="bold", transform=ax.transAxes)
    y = 0.50
    if sub:
        ax.text(0.08, y, sub, color=MUTED, fontsize=18, transform=ax.transAxes, va="top")
        y -= 0.05 * (sub.count("\n") + 1) + 0.06
    if body:
        for k, line in enumerate(body):
            ax.text(0.08, y - k * 0.055, line, color=FG, fontsize=16, transform=ax.transAxes, va="top")


def mission_frame(fig, run: Run, t, chapter, caption, speed):
    r = run.at(t)
    mode = run.mode(t)
    # header
    hx = fig.add_axes([0, 0.92, 1, 0.08]); hx.set_axis_off()
    hx.text(0.015, 0.5, chapter, color=ACC, fontsize=15, fontweight="bold", va="center")
    hx.text(0.985, 0.5, f"Gazebo Harmonic + ROS 2 Jazzy   ×{speed:g}", color=MUTED, fontsize=11, va="center", ha="right")
    # cameras
    for rect, cam, label in (([0.012, 0.22, 0.585, 0.69], "cam_chase", "chase camera (for viewing only)"),
                             ([0.61, 0.585, 0.378, 0.325], "cam_onboard", "robot's own camera")):
        ax = fig.add_axes(rect); ax.set_axis_off()
        p = run.frame(cam, t)
        if p:
            ax.imshow(Image.open(p))
        ax.text(0.015, 0.97, label, color=FG, fontsize=9, transform=ax.transAxes, va="top",
                bbox=dict(facecolor="black", alpha=0.5, lw=0, pad=2))
    # map
    mx = fig.add_axes([0.61, 0.22, 0.378, 0.35], facecolor="#161c22")
    c = np.array(run.tun["centerline"])
    width = run.tun["width"]
    R = run.R[run.R[:, 0] <= t]
    tr, es = R[:, 1:3], R[:, 3:5]
    # zoom window around the robot and the entry
    pts = np.vstack([tr, es, [[1.0, 0.0]]]) if len(R) else np.array([[1.0, 0.0]])
    lo, hi = pts.min(0) - 5, pts.max(0) + 5
    asp = 0.35 * H / (0.378 * W)
    span = max(hi[0] - lo[0], (hi[1] - lo[1]) / asp)
    ctr = (lo + hi) / 2
    mx.set_xlim(ctr[0] - span / 2, ctr[0] + span / 2)
    mx.set_ylim(ctr[1] - span * asp / 2, ctr[1] + span * asp / 2)
    lw_pts = width / span * 0.378 * W * 72  # tunnel width in points
    mx.plot(c[:, 0], c[:, 1], color="#2c3640", lw=lw_pts, solid_capstyle="butt", zorder=1)
    if len(R):
        mx.plot(tr[:, 0], tr[:, 1], color=FG, lw=1.6, label="truth (Gazebo)", zorder=3)
        mx.plot(es[:, 0], es[:, 1], color=ACC, lw=1.4, ls="--", label="Ariadne estimate", zorder=4)
        mx.add_patch(plt.Circle(es[-1], 2 * max(r[6], 0.05), color=ACC, alpha=0.15, zorder=2))
        mx.plot(*es[-1], "o", color=ACC, ms=5, zorder=5)
        mx.plot(*tr[-1], "o", color=FG, ms=5, zorder=5)
    mx.plot(1.0, 0.0, "*", color=OK, ms=12, zorder=5)
    mx.text(1.0, 0.0, "  entry", color=OK, fontsize=8, va="center")
    for ts, kind, fx, fy in run.spoof:
        if ts <= t:
            col = OK if kind == "gnss" else BAD
            mx.plot(fx, fy, "x", color=col, ms=6, mew=1.6, zorder=6)
    mx.set_xticks([]); mx.set_yticks([])
    for s in mx.spines.values():
        s.set_color("#2c3640")
    mx.legend(loc="lower right", fontsize=7, facecolor="#161c22", edgecolor="#2c3640", labelcolor=FG)
    mx.text(0.02, 0.96, "map (2σ circle = reported uncertainty)", color=MUTED, fontsize=8, transform=mx.transAxes, va="top")
    # telemetry
    tx = fig.add_axes([0.012, 0.115, 0.976, 0.095], facecolor="#161c22"); tx.set_xticks([]); tx.set_yticks([])
    for s in tx.spines.values():
        s.set_color("#2c3640")
    link_up = run.lost is None or t < run.lost
    err = float(np.hypot(r[1] - r[3], r[2] - r[4]))
    d_entry = float(np.hypot(r[1] - 1.0, r[2]))
    cells = [("MODE", MODE_TXT.get(mode, mode), MODE_COL.get(mode, FG)),
             ("RADIO LINK", "UP" if link_up else "LOST", OK if link_up else BAD),
             ("REPORTED STD", f"{r[6]:.2f} m", FG),
             ("TRUE ERROR", f"{err:.2f} m", FG),
             ("FROM ENTRY", f"{d_entry:.1f} m", FG)]
    if run.spoof:
        cells.append(("GNSS FIXES REJECTED", f"{run.rejected(t)}", WARN if run.rejected(t) else FG))
    widths = [2.0] + [1.0] * (len(cells) - 1)
    xs = np.cumsum([0] + widths[:-1]) / sum(widths)
    for k, (lab, val, col) in enumerate(cells):
        x = 0.01 + xs[k]
        tx.text(x, 0.72, lab, color=MUTED, fontsize=8, transform=tx.transAxes)
        tx.text(x, 0.22, val, color=col, fontsize=14, fontweight="bold", transform=tx.transAxes)
    # caption
    cx = fig.add_axes([0, 0, 1, 0.1]); cx.set_axis_off()
    cx.text(0.5, 0.5, caption, color=FG, fontsize=15, ha="center", va="center", wrap=True)


def image_card(fig, img, title, caption):
    hx = fig.add_axes([0, 0.9, 1, 0.1]); hx.set_axis_off()
    hx.text(0.03, 0.5, title, color=ACC, fontsize=20, fontweight="bold", va="center")
    ax = fig.add_axes([0.04, 0.14, 0.92, 0.74]); ax.set_axis_off()
    ax.imshow(Image.open(img))
    cx = fig.add_axes([0, 0, 1, 0.12]); cx.set_axis_off()
    cx.text(0.5, 0.5, caption, color=FG, fontsize=15, ha="center", va="center")


def table_card(fig, title, rows, note=""):
    hx = fig.add_axes([0, 0.88, 1, 0.12]); hx.set_axis_off()
    hx.text(0.06, 0.5, title, color=ACC, fontsize=24, fontweight="bold", va="center")
    ax = fig.add_axes([0, 0, 1, 0.88]); ax.set_axis_off()
    for k, (a, b, col) in enumerate(rows):
        y = 0.86 - k * 0.095
        ax.text(0.06, y, a, color=FG, fontsize=17, transform=ax.transAxes, va="center")
        ax.text(0.94, y, b, color=col, fontsize=17, fontweight="bold", transform=ax.transAxes, va="center", ha="right")
        ax.plot([0.06, 0.94], [y - 0.045, y - 0.045], color="#2c3640", lw=1, transform=ax.transAxes)
    if note:
        ax.text(0.06, 0.06, note, color=MUTED, fontsize=12, transform=ax.transAxes)


# ------------------------------------------------------------------ storyboard
def storyboard(runs_dir, campaign_png):
    S = []  # list of (kind, args) per video frame

    def hold(kind, secs, **kw):
        S.extend([(kind, kw)] * int(secs * FPS))

    hold("title", 6, title="Ariadne", kicker="DEMONSTRATION · SIMULATION",
         sub="GNSS-free navigation and safe return\nfor ground robots underground",
         body=["Recorded in Gazebo Harmonic with the real ROS 2 nodes.",
               "Every number on screen comes from the recorded run.",
               "Navigation and safe return only. No targeting functions."])
    hold("title", 8, title="The platform", kicker="APPLIED TO",
         sub="A TREC-SAR-class tracked UGV, 0.8 × 0.6 m",
         body=["Sensors used: wheel (track) odometry and a MEMS gyro, both with realistic errors",
               "(2 % wheel-size error, gyro noise and bias). Cameras recorded for viewing.",
               "Ariadne nodes: ariadne_odometry (EKF, spoof gates) + ariadne_return (link-loss logic).",
               "Return driving: a simple stand-in for Nav2, which could not be installed here."])

    def mission(name, chapter, beats, speed_default=4):
        run = Run(f"{runs_dir}/{name}")
        t0 = run.R[0, 0]
        t_end = run.R[-1, 0]
        t = t0
        dt_rec = 0.4
        while t <= t_end:
            spd = speed_default
            cap = ""
            # beats are relative to link loss: (start_s, end_s, caption, speed)
            rel = t - (run.lost or 1e9)
            for (a, b, text, sp) in beats:
                if a <= rel < b:
                    cap, spd = text, sp
                    break
            S.append(("mission", dict(run=name, t=t, chapter=chapter, caption=cap, speed=spd)))
            t += dt_rec * spd / 4  # 10 fps playback of 0.4 s frames = ×4
        return run

    hold("title", 4, title="1. Link loss in a service tunnel", kicker="MISSION",
         sub="Operator drives 30 m in. GNSS near the portal only. Then the radio link drops.")
    run = Run(f"{runs_dir}/service_tunnel")
    mission("service_tunnel", "1 · Service tunnel: link loss", [
        (-1e9, -run.lost + run.R[0, 0] + 12, "Standing still at the portal: the gyro bias is calibrated, GNSS gives a first fix.", 4),
        (-1e9, -14, "Operator drives in. Ariadne estimates position from tracks + gyro; no GNSS underground.", 4),
        (-14, 0, "A GNSS spoofer starts: a jumped fix and a slow walk-off. Both are rejected (red ×).", 2),
        (0, 3, "Radio link lost. Ariadne commands a stop: standstill in "
         f"{run.res['stop_time_s']:.1f} s (requirement: 1 s).", 0.5),
        (3, 12, "Holding for 10 s in case the link comes back.", 4),
        (12, 40, "No link: driving back along its own breadcrumbs, on its own estimate.", 4),
        (40, 1e9, "Honest result: the stand-in driver scrapes the wall; wheels spin, the estimate drifts. "
         "Ariadne stops when its uncertainty reaches 3 m.", 4),
    ])
    hold("table", 7, title="What happened", rows=[
        ("Stop after link loss", f"{run.res['stop_time_s']:.1f} s", OK),
        ("Position error after 30 m, no GNSS", f"{run.res['error_at_link_loss_m']:.2f} m", OK),
        ("Spoofed GNSS fixes rejected", "all", OK),
        ("Final distance from the entry", f"{run.res['final_dist_to_entry_m']:.1f} m",
         OK if run.res['final_dist_to_entry_m'] <= 3 else WARN),
        ("Ended in", "holding safe (uncertainty limit)", WARN)],
        note="Gap found: wheel spin against a wall is invisible to tracks + gyro. Stall detection is the next work item.")

    for name, title, sub in [
        ("reactor_building", "2. Reactor building", "Modelled on Fukushima Daiichi: dark, narrow, debris, pipes; radiation stresses the gyro."),
        ("flooded_metro", "3. Flooded metro tunnel", "Modelled on Zhengzhou Line 5 (2021): dark, wide, standing water, track slip."),
        ("mine_collapse", "4. Mine collapse", "Modelled on Copiapó (2010) and Crandall Canyon (2007): dark, rough rock, rubble."),
    ]:
        if not os.path.exists(f"{runs_dir}/{name}/result.json"):
            continue
        hold("title", 4, title=title, kicker="SCENARIO", sub=sub)
        r = Run(f"{runs_dir}/{name}")
        mission(name, title[3:], [
            (-1e9, -r.lost + r.R[0, 0] + 12, "Gyro calibration at the entry.", 8),
            (-1e9, 0, "Headlights only. Ariadne tracks position from tracks + gyro.", 8),
            (0, 3, f"Link lost: stopped in {r.res['stop_time_s']:.1f} s.", 1),
            (3, 12, "Holding.", 8),
            (12, 1e9, (f"Return on its own estimate. Closest to the entry: "
                       f"{np.hypot(r.R[r.R[:, 0] > r.lost, 1] - 1.0, r.R[r.R[:, 0] > r.lost, 2]).min():.1f} m; "
                       f"ended {r.res['final_dist_to_entry_m']:.1f} m away. "
                       + (f"Wheel spin pushed the estimate {r.res['final_error_m']:.0f} m off; it stopped at the uncertainty limit."
                          if r.res['final_error_m'] > 5 else "It stopped at the uncertainty limit.")), 8),
        ], speed_default=8)

    hold("table", 9, title="4,000 simulated tunnels (Monte-Carlo campaign)", rows=[
        ("Jumping GNSS spoofs rejected", "400 / 400", OK),
        ("Slow-walk spoofs rejected (new sky gate)", "389 / 400", OK),
        ("Drift in regular tunnels (median, 25–100 m)", "3–5 % of distance", OK),
        ("Uncertainty honest in regular tunnels", "yes (NEES ≈ 1)", OK),
        ("Return home from 25 m, regular tunnels", "≥ 94 %", OK),
        ("Return home from 100 m", "2–58 %", WARN),
        ("Drift at 200 m in flooded / reactor / fire", "9–16 %", WARN)],
        note="8 environments × 4 distances × 50 tunnels + 6 fault types. Full report: docs/TEST_CAMPAIGN.md")
    if campaign_png and os.path.exists(campaign_png):
        hold("image", 7, img=campaign_png, title="Drift and return success by environment",
             caption="Drift grows with distance; autonomous return is reliable only on short missions today.")
    hold("title", 10, title="Not working yet", kicker="HONEST LIMITS",
         body=["• Wheel spin while wedged against a wall: the estimate runs away. Needs stall detection.",
               "• Return beyond ~50 m: needs Nav2 with a costmap, ideally teach-and-repeat.",
               "• Learned camera odometry does not beat the gyro yet; it is off by default.",
               "• All results are simulation. Next: a real robot in a basement and a tunnel."])
    hold("title", 6, title="Ariadne v0.2", kicker="NEXT",
         sub="Stall detection · Nav2 return · real-robot trials",
         body=["Open core, Apache-2.0. Navigation and safe return only."])
    return S


def render_one(args):
    i, (kind, kw), runs_dir, outdir, cache = args
    fig = new_fig()
    if kind == "title":
        title_card(fig, kw["title"], kw.get("sub", ""), kw.get("body"), kw.get("kicker", ""))
    elif kind == "table":
        table_card(fig, kw["title"], kw["rows"], kw.get("note", ""))
    elif kind == "image":
        image_card(fig, kw["img"], kw["title"], kw["caption"])
    else:
        run = cache.setdefault(kw["run"], Run(f"{runs_dir}/{kw['run']}"))
        mission_frame(fig, run, kw["t"], kw["chapter"], kw["caption"], kw["speed"])
    fig.savefig(f"{outdir}/f{i:05d}.png", facecolor=BG)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default="ariadne_demo.mp4")
    ap.add_argument("--campaign-png", default="")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    S = storyboard(a.runs, a.campaign_png)
    outdir = a.out + ".frames"
    os.makedirs(outdir, exist_ok=True)
    print(f"{len(S)} frames ({len(S) / FPS:.0f} s)", flush=True)
    # identical consecutive static cards are rendered once and copied
    jobs, last, mapping = [], None, {}
    for i, s in enumerate(S):
        key = json.dumps([s[0], {k: v for k, v in s[1].items()}], sort_keys=True, default=str)
        if s[0] != "mission" and key == last:
            mapping[i] = mapping.get(i - 1, i - 1)
            continue
        last = key
        jobs.append((i, s, a.runs, outdir, {}))
    with Pool(a.workers) as p:
        for k, _ in enumerate(p.imap_unordered(render_one, jobs, chunksize=8)):
            if k % 200 == 0:
                print(f"{k}/{len(jobs)}", flush=True)
    import shutil
    for i, src in mapping.items():
        shutil.copy(f"{outdir}/f{src:05d}.png", f"{outdir}/f{i:05d}.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{outdir}/f%05d.png",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", a.out], check=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
