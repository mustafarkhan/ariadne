"""Turn recorded demo runs into the static replay page: data/<mission>.json, video/<mission>_{chase,onboard}.mp4.

    python3 pack_replay.py <runs_dir> <site_dir> tunnel reactor mine metro

Every number on the page is copied from the runs' demo.jsonl and result.json, or from results/gazebo_laser.
"""
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
LEAD = 3.0  # keep this many seconds before the robot first moves


def video(run, cam, t0, t1, size, crf, dst):
    fr = [(float(os.path.basename(p)[:-4]), p) for p in sorted(glob.glob(f"{run}/frames/{cam}/*.jpg"))]
    fr = [(t, p) for t, p in fr if t0 <= t <= t1 and os.path.getsize(p)]
    gap = max(b[0] - a[0] for a, b in zip(fr, fr[1:]))
    if gap > 1.0:  # the computer fell behind: commands may have arrived late too, so the run is no evidence
        sys.exit(f"{run}: {cam} has a {gap:.1f} s hole in its pictures. Film this mission again with nothing else running.")
    lst = f"{dst}.txt"
    with open(lst, "w") as f:  # real frame times, so the picture stays in step with the data
        for i, (t, p) in enumerate(fr):
            start = t0 if i == 0 else t
            end = fr[i + 1][0] if i + 1 < len(fr) else t1
            f.write(f"file '{os.path.abspath(p)}'\nduration {max(end - start, 0.001):.3f}\n")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-vf", f"scale={size},fps=12.5",
                    "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", "-g", "25", "-an",
                    "-movflags", "+faststart", dst], check=True)
    os.remove(lst)
    return len(fr)


def pack(runs, site, m):
    run = f"{runs}/{m}"
    rec = [json.loads(x) for x in open(f"{run}/demo.jsonl")]
    move = next(r["t"] for r in rec if abs(r["v"]) > 0.1)
    t0, t1 = max(rec[0]["t"], move - LEAD), rec[-1]["t"]
    early = [e for r in rec if r["t"] < t0 for e in r.get("ev", [])]
    rec = [r for r in rec if r["t"] >= t0]
    t0 = rec[0]["t"]
    rec[0]["ev"] = [[t0, k, s] for _, k, s in early if k != "mode"] + rec[0].get("ev", [])
    hz = None
    for i, r in enumerate(rec):
        if r.get("hz") == hz:
            r.pop("hz")
        else:
            hz = r["hz"]
        if i % 2 and "scan" in r:
            r.pop("scan")
        if i % 5 and "cost" in r:
            r.pop("cost")
    with open(f"{site}/data/{m}.json", "w") as f:
        f.write("[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in rec) + "\n]\n")
    n = [video(run, "cam_chase", t0, t1, "1280:720", 27, f"{site}/video/{m}_chase.mp4"),
         video(run, "cam_onboard", t0, t1, "960:540", 28, f"{site}/video/{m}_onboard.mp4")]
    res = json.load(open(f"{run}/result.json"))
    res["stop_after_cut_s"] = stop_after_cut(rec)
    return {"id": m, "t0": t0, "t1": t1, "frames": n, "result": {k: res.get(k) for k in (
        "outbound_m", "stop_after_cut_s", "error_at_link_loss_m", "std_at_link_loss_m", "final_dist_to_entry_m", "final_error_m")}}


def stop_after_cut(rec):
    """Seconds from the moment the radio is cut to standstill (0.2 s steps). result.json's stop_time_s starts later:
    when the robot has noticed, which takes it up to half a second."""
    cut = next(e[0] for r in rec for e in r.get("ev", []) if e[2] == "Radio link cut")
    return round(next(r["t"] for r in rec if r["t"] > cut and abs(r["v"]) < 0.02) - cut, 1)


def table():
    rows = []
    for p in sorted(glob.glob(f"{REPO}/results/gazebo_laser/*/result.json") + glob.glob(f"{REPO}/results/demo/*/result.json")):
        r, name = json.load(open(p)), os.path.basename(os.path.dirname(p))
        world = json.load(open(os.path.join(os.path.dirname(p), "tunnel.json")))
        if name.startswith("wheels_only") or name.endswith("_overloaded"):  # other software version; discarded take
            continue
        rows.append({"env": world["env"], "seed": world["seed"], "returned": r["returned"] and r["modes"][-1][1].startswith("HOLD_SAFE"), **{k: r[k] for k in (
            "outbound_m", "stop_time_s", "error_at_link_loss_m", "final_dist_to_entry_m")}})
    newest = [json.load(open(p)) for p in glob.glob(f"{REPO}/results/gazebo_slip/*/result.json") if "blocked" not in p]
    newest = [sum(r["final_dist_to_entry_m"] <= 3 for r in newest), len(newest)]  # the same standard missions with slip detection
    n = {}
    with open(f"{REPO}/results/campaign_2026-12-22/runs.csv") as f:
        for r in csv.DictReader(f):
            if r["fault"] in ("gnss_spoof_jump", "gnss_spoof_drift"):
                a = n.setdefault(r["fault"], [0, 0])
                a[1] += 1
                a[0] += str(r.get("spoof_rejected") or r.get("spoof_ok")).lower() in ("1", "true", "1.0")
    return {"missions": rows, "newest": newest, "spoof": n}


def main():
    runs, site, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    for d in ("data", "video"):
        os.makedirs(f"{site}/{d}", exist_ok=True)
    with ThreadPoolExecutor(4) as ex:
        metas = list(ex.map(lambda m: pack(runs, site, m), names))
    json.dump({"runs": metas, **table()}, open(f"{site}/data/summary.json", "w"), indent=1)
    for f in ("console.js", "console.css", "replay/index.html"):
        shutil.copy(f"{HERE}/{f}", site)
    print(json.dumps(metas, indent=1))


if __name__ == "__main__":
    main()
