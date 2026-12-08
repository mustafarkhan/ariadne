"""Monte-Carlo test campaign: many procedural tunnels, eight environments, four mission lengths,
sensor faults and spoofing. Every run uses a tunnel generated from its own seed, never used in training.

    python -m ariadne.bench.campaign --seeds 50 --out results/campaign            # full (~30 min, 4 cores)
    python -m ariadne.bench.campaign --seeds 3 --out /tmp/smoke --quick           # CI smoke

Each run: standstill calibration at the portal, GNSS for the first 5 m, operator drives in, link lost,
10 s hold, then the robot is sent back (forced, so every run yields a return result). The safety rule
(return only if position std <= threshold) is then evaluated offline on the std the robot reported at
link loss. Outputs: runs.csv, summary.md, and plots.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import time
from multiprocessing import Pool

import numpy as np

from ..linkloss import LinkLossConfig
from .environments import ENVIRONMENTS
from .sim import RunConfig, run_mission

DISTANCES = (25.0, 50.0, 100.0, 200.0)
FAULTS = {
    "nominal": {},
    "wheel_slip_burst": {"slip_burst": (40.0, 15.0, 0.5)},
    "gyro_failure": {"gyro_fail_at_m": 30.0},
    "gnss_spoof_jump": {"spoof_on": True, "spoof_mode": "jump"},
    "gnss_spoof_drift": {"spoof_on": True, "spoof_mode": "drift"},
    "gnss_spoof_drift_no_skygate": {"spoof_on": True, "spoof_mode": "drift", "sky_gate": False},
    "combined_worst": {"slip_burst": (40.0, 15.0, 0.5), "gyro_fail_at_m": 30.0,
                       "spoof_on": True, "spoof_mode": "drift"},
}
HOME_TOL_M = 3.0  # "home": within 3 m of the entry point (operator can reach it from the portal)
THRESHOLDS = (2.0, 3.0, 5.0)


def _job(args):
    env_name, dist, fault, seed = args
    env = ENVIRONMENTS[env_name]
    kw = dict(outbound_m=dist, local_planner=True, world_kwargs=env.world,
              slip_extra_sigma=env.slip_extra_sigma, slip_burst=env.slip_burst,
              gyro_bias_walk_mult=env.gyro_bias_walk_mult, spoof_on=False, spoof_at_m=dist / 2)
    kw.update(FAULTS[fault])
    if "slip_burst" in FAULTS[fault]:  # scale the burst into the mission
        s0, ln, ex = FAULTS[fault]["slip_burst"]
        kw["slip_burst"] = (min(s0, dist * 0.4), min(ln, dist * 0.3), ex)
    if "gyro_fail_at_m" in FAULTS[fault]:
        kw["gyro_fail_at_m"] = min(30.0, dist * 0.3)
    rc = RunConfig(**kw)
    t0 = time.time()
    r = run_mission(seed, "lit", None, "wheel+gyro", rc, ll=LinkLossConfig(hold_s=rc.hold_s, max_position_std_m=1e9))
    home = r.return_err_m <= HOME_TOL_M
    row = dict(env=env_name, distance_m=dist, fault=fault, seed=seed,
               outbound_err_m=round(r.outbound_err_m, 3), drift_pct=round(100 * r.outbound_err_m / dist, 2),
               std_at_loss_m=round(r.std_at_loss_m, 3), nees=round(r.nees_at_loss, 3),
               return_err_m=round(r.return_err_m, 3), home=home, wall_contact=r.collided,
               end=(r.held_safe_reason or "gave up (2x distance)")[:40],
               spoof_rejected=r.spoof_rejected if FAULTS[fault].get("spoof_on") else "",
               min_clearance_m=round(r.min_clearance_m, 3), sec=round(time.time() - t0, 2))
    return row


def plan(seeds: int, quick: bool):
    jobs, k = [], 0
    envs = list(ENVIRONMENTS)
    dists = (50.0,) if quick else DISTANCES
    for e in envs:  # distance sweep, nominal
        for d in dists:
            for s in range(seeds):
                jobs.append((e, d, "nominal", 100_000 + k)); k += 1
    for e in envs:  # fault matrix at 100 m (50 m in quick mode)
        for f in FAULTS:
            if f == "nominal":
                continue
            for s in range(seeds):
                jobs.append((e, 100.0, f, 100_000 + k)); k += 1
    return jobs


def summarise(rows, out):
    def med(xs):
        return float(np.median(xs)) if xs else float("nan")

    def p95(xs):
        return float(np.percentile(xs, 95)) if xs else float("nan")

    L = [f"# Ariadne test campaign: {len(rows)} runs, {len(rows)} distinct procedural tunnels\n",
         "Simulation only. Wheels + calibrated gyro + gated fixes (camera odometry off, as shipped). "
         f"Return with a corridor-following local planner. 'Home' = stopped within {HOME_TOL_M:.0f} m of the entry.\n"]
    nom = [r for r in rows if r["fault"] == "nominal"]
    dists = sorted({r["distance_m"] for r in nom})
    L += ["## 1. Drift and return by environment and mission length (no faults)\n",
          "| Environment | " + " | ".join(f"{d:.0f} m: drift med / p95 (%)" for d in dists) + " | "
          + " | ".join(f"{d:.0f} m: home" for d in dists) + " |",
          "|---|" + "---|" * (2 * len(dists))]
    for e in ENVIRONMENTS:
        cells, homes = [], []
        for d in dists:
            rs = [r for r in nom if r["env"] == e and r["distance_m"] == d]
            cells.append(f"{med([r['drift_pct'] for r in rs]):.1f} / {p95([r['drift_pct'] for r in rs]):.1f}")
            homes.append(f"{sum(r['home'] for r in rs)}/{len(rs)}")
        L.append(f"| {e} | " + " | ".join(cells) + " | " + " | ".join(homes) + " |")

    flt = [r for r in rows if r["fault"] != "nominal"]
    fdist = sorted({r["distance_m"] for r in flt})
    if flt:
        fd = fdist[0]
        L += [f"\n## 2. Faults at {fd:.0f} m (all environments pooled, plus nominal for comparison)\n",
              "| Fault | Runs | Position error at link loss, med / p95 (m) | Home | Wall contact | Spoof rejected | NEES mean (ideal 2) |",
              "|---|---|---|---|---|---|---|"]
        for f in FAULTS:
            rs = [r for r in rows if r["fault"] == f and r["distance_m"] == fd]
            if not rs:
                continue
            sp = [r for r in rs if r["spoof_rejected"] != ""]
            spt = f"{sum(r['spoof_rejected'] is True or r['spoof_rejected'] == 'True' for r in sp)}/{len(sp)}" if sp else "—"
            L.append(f"| {f} | {len(rs)} | {med([r['outbound_err_m'] for r in rs]):.2f} / {p95([r['outbound_err_m'] for r in rs]):.2f} "
                     f"| {sum(r['home'] for r in rs)}/{len(rs)} | {sum(r['wall_contact'] for r in rs)}/{len(rs)} | {spt} "
                     f"| {np.mean([min(r['nees'], 1e4) for r in rs]):.1f} |")

    L += ["\n## 3. The safety rule: return only if reported std ≤ threshold (all runs)\n",
          "A good rule sends the robot back when it will make it and holds when it will not.\n",
          "| Threshold | Sent back and got home | Sent back and failed (bad) | Held, would have made it | Held, would have failed (good) |",
          "|---|---|---|---|---|"]
    for th in THRESHOLDS:
        go = [r for r in rows if r["std_at_loss_m"] <= th]
        hold = [r for r in rows if r["std_at_loss_m"] > th]
        L.append(f"| {th:.0f} m | {sum(r['home'] for r in go)} | {sum(not r['home'] for r in go)} "
                 f"| {sum(r['home'] for r in hold)} | {sum(not r['home'] for r in hold)} |")

    nees = np.array([r["nees"] for r in nom])
    L += ["\n## 4. Is the reported uncertainty honest? (no-fault runs)\n",
          f"Position NEES at link loss over {len(nees)} runs: median {np.median(nees):.2f}, "
          f"share above the 95 % bound (5.99): {100 * np.mean(nees > 5.99):.1f} % (ideal 5 %). "
          "Per environment:\n",
          "| Environment | NEES median | Above 95 % bound |", "|---|---|---|"]
    for e in ENVIRONMENTS:
        x = np.array([r["nees"] for r in nom if r["env"] == e])
        L.append(f"| {e} | {np.median(x):.2f} | {100 * np.mean(x > 5.99):.0f} % |")
    with open(os.path.join(out, "summary.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


def plots(rows, out):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # optional
        print("plots skipped:", e)
        return
    nom = [r for r in rows if r["fault"] == "nominal"]
    dists = sorted({r["distance_m"] for r in nom})
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for e in ENVIRONMENTS:
        ys = [np.median([r["outbound_err_m"] for r in nom if r["env"] == e and r["distance_m"] == d]) for d in dists]
        hs = [100 * np.mean([r["home"] for r in nom if r["env"] == e and r["distance_m"] == d]) for d in dists]
        ax[0].plot(dists, ys, marker="o", label=e)
        ax[1].plot(dists, hs, marker="o", label=e)
    ax[0].set(xlabel="distance into the tunnel (m)", ylabel="median position error at link loss (m)",
              title="Drift grows with distance")
    ax[1].set(xlabel="distance into the tunnel (m)", ylabel="returned home (%)", title="Autonomous return success",
              ylim=(0, 100))
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "drift_and_return.png"), dpi=110)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    x = np.array([r["std_at_loss_m"] for r in rows])
    y = np.array([r["return_err_m"] for r in rows])
    h = np.array([r["home"] for r in rows])
    ax.scatter(x[h], y[h], s=6, c="#1f77b4", label="got home")
    ax.scatter(x[~h], y[~h], s=6, c="#d62728", label="did not")
    for th in THRESHOLDS:
        ax.axvline(th, color="0.5", ls=":", lw=1)
    ax.set(xscale="log", yscale="log", xlabel="position std reported at link loss (m)",
           ylabel="true distance from entry when stopped (m)", title="Does reported uncertainty predict failure?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "safety_rule.png"), dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--out", default="results/campaign")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = plan(a.seeds, a.quick)
    print(f"{len(jobs)} runs on {a.workers} workers", flush=True)
    t0 = time.time()
    rows = []
    with Pool(a.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(_job, jobs, chunksize=4)):
            rows.append(row)
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(jobs)} runs, {time.time() - t0:.0f} s", flush=True)
    rows.sort(key=lambda r: (r["env"], r["fault"], r["distance_m"], r["seed"]))
    with open(os.path.join(a.out, "runs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summarise(rows, a.out)
    plots(rows, a.out)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
