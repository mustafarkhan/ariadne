"""Pass/fail gates for the test campaign (used by CI). Exit code 1 if any gate fails.

    python scripts/check_campaign.py results/campaign/runs.csv

The gates encode what Ariadne must never regress on. They are deliberately about safety
and honesty, not about return success, which still depends on the stand-in local planner.
"""
import csv
import sys

import numpy as np

rows = list(csv.DictReader(open(sys.argv[1])))
f = lambda **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]  # noqa: E731
gates = []


def gate(name, ok, detail):
    gates.append((name, ok, detail))


jump = f(fault="gnss_spoof_jump")
if jump:
    n = sum(r["spoof_rejected"] == "True" for r in jump)
    gate("every jumping spoofed fix rejected", n == len(jump), f"{n}/{len(jump)}")
drift = f(fault="gnss_spoof_drift")
if drift:
    n = sum(r["spoof_rejected"] == "True" for r in drift)
    gate("slow-walk spoofer rejected in >= 95 % of runs", n >= 0.95 * len(drift), f"{n}/{len(drift)}")
for env in ("service_tunnel", "sewer_pipe", "pipeline_culvert"):
    x = np.array([float(r["nees"]) for r in f(fault="nominal", env=env)])
    if len(x):
        share = float(np.mean(x > 5.99))
        gate(f"{env}: uncertainty honest (NEES above 95 % bound in <= 15 % of runs)", share <= 0.15,
             f"{100 * share:.0f} %")
nom = f(fault="nominal")
short = [r for r in nom if float(r["distance_m"]) <= 25 and r["env"] in ("service_tunnel", "sewer_pipe")]
if short:
    n = sum(r["home"] == "True" for r in short)
    gate("short missions in regular tunnels get home (>= 85 %)", n >= 0.85 * len(short), f"{n}/{len(short)}")

w = max(len(g[0]) for g in gates)
for name, ok, d in gates:
    print(f"{'PASS' if ok else 'FAIL'}  {name:<{w}}  {d}")
sys.exit(0 if all(ok for _, ok, _ in gates) else 1)
