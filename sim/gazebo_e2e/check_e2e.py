"""Fail if any end-to-end Gazebo run missed a check. Usage: check_e2e.py <run_dir>..."""
import json, sys

bad = 0
for d in sys.argv[1:]:
    try:
        r = json.load(open(f"{d}/result.json"))
    except FileNotFoundError:
        print(f"FAIL {d}: no result"); bad += 1; continue
    for k, ok in r["checks"].items():
        print(f"{'PASS' if ok else 'FAIL'} {d}: {k}")
        bad += not ok
sys.exit(1 if bad else 0)
