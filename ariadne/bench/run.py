"""Benchmark: Ariadne vs wheel+gyro dead reckoning in held-out tunnels.

    ariadne-bench --vo runs/vo.pt --seeds 8 --out results

Writes results/results.csv, results/summary.md and results/tracks.png. Metrics follow
the spirit of ISO/IEC 18305 (indoor localisation test and evaluation): horizontal
error statistics over many runs, reported as median and 95th percentile, plus
error as a share of distance travelled. Return-to-entry is scored on the truth.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from dataclasses import asdict

import numpy as np

from ..linkloss import LinkLossConfig
from .sim import RunConfig, run_mission

CONFIGS = {
    "wheel+gyro": None,  # dead reckoning baseline, no camera
    "ariadne rgb only": ("rgb",),
    "ariadne rgb+depth+thermal": ("rgb", "depth", "thermal"),
}


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def write_summary(rows, conds, seeds, outbound, first_seed, max_std, path):
    lines = [
        f"# Ariadne benchmark: {seeds} held-out tunnels per condition, {outbound:.0f} m in, link lost, return\n",
        "Procedural tunnels (seeds from %d), never used for training. Simulation only; sensor noise is assumed, "
        "see `ariadne/vo/data.py` (`MotionModel`) and `ariadne/bench/sim.py`.\n" % first_seed,
        "| Condition | Configuration | Position error after 100 m, median / 95th pct (m) | Drift, %% of distance (median) "
        "| Returned under the safety rule (std ≤ %.0f m) | Return error if forced back, median / 95th pct (m) "
        "| Wall contacts on forced return | Spoofed GNSS fix rejected |" % max_std,
        "|---|---|---|---|---|---|---|---|",
    ]
    for cond in conds:
        for name in CONFIGS:
            rs = [r for r in rows if r["condition"] == cond and r["config"] == name]
            oe = [r["outbound_err_m"] for r in rs]
            fe = [r["forced_return_err_m"] for r in rs]
            lines.append(
                f"| {cond} | {name} | {pct(oe, 50):.2f} / {pct(oe, 95):.2f} | {np.median([r['drift_pct'] for r in rs]):.1f} % "
                f"| {sum(r['returned_safe_policy'] for r in rs)}/{len(rs)} | {pct(fe, 50):.2f} / {pct(fe, 95):.2f} "
                f"| {sum(r['forced_collided'] for r in rs)}/{len(rs)} | {sum(r['spoof_rejected'] for r in rs)}/{len(rs)} |"
            )
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vo", default="runs/vo.pt")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--first-seed", type=int, default=2000)
    ap.add_argument("--outbound", type=float, default=100.0)
    ap.add_argument("--conditions", default="lit,dark,smoke")
    ap.add_argument("--max-std", type=float, default=3.0)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    from ..vo.infer import VOEstimator

    rows, tracks = [], {}
    for cond in a.conditions.split(","):
        for name, mods in CONFIGS.items():
            vo = None if mods is None else VOEstimator(a.vo, modalities=mods)
            for k in range(a.seeds):
                seed = a.first_seed + k
                rc = RunConfig(outbound_m=a.outbound)
                safe = LinkLossConfig(hold_s=rc.hold_s, max_position_std_m=a.max_std)
                r = run_mission(seed, cond, vo, name, rc, keep_track=(k == 0), ll=safe)
                # the same run, but forced to drive back whatever its uncertainty
                forced = LinkLossConfig(hold_s=rc.hold_s, max_position_std_m=1e9)
                f = run_mission(seed, cond, vo, name, rc, ll=forced)
                row = {k2: v for k2, v in asdict(r).items() if not k2.startswith("track")}
                row["returned_safe_policy"] = r.reached
                row["forced_return_err_m"] = f.return_err_m
                row["forced_collided"] = f.collided
                row["drift_pct"] = 100 * r.outbound_err_m / r.outbound_m
                row["safe_policy_ok"] = r.reached or r.final_std_m > a.max_std
                rows.append(row)
                if k == 0:
                    tracks[(cond, name)] = (r.track_true, r.track_est)
                print(cond, name, seed, f"out_err={r.outbound_err_m:.2f} forced_ret={f.return_err_m:.2f} "
                      f"std={r.final_std_m:.2f} reached={r.reached} spoof_rej={r.spoof_rejected}", flush=True)

    with open(os.path.join(a.out, "results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    write_summary(rows, a.conditions.split(","), a.seeds, a.outbound, a.first_seed, a.max_std, os.path.join(a.out, "summary.md"))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        conds = a.conditions.split(",")
        fig, axes = plt.subplots(1, len(conds), figsize=(5 * len(conds), 4.5))
        axes = np.atleast_1d(axes)
        for ax, cond in zip(axes, conds):
            for name, col in zip(CONFIGS, ("#d62728", "#ff7f0e", "#1f77b4")):
                tt, te = tracks.get((cond, name), ([], []))
                if not tt:
                    continue
                tt, te = np.array(tt), np.array(te)
                if name == "wheel+gyro":
                    ax.plot(tt[:, 0], tt[:, 1], color="0.6", lw=3, label="truth (baseline run)")
                ax.plot(te[:, 0], te[:, 1], color=col, lw=1.2, label=f"estimate: {name}")
            ax.set_title(f"{cond}: way in and way back")
            ax.set_aspect("equal")
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "tracks.png"), dpi=110)
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
