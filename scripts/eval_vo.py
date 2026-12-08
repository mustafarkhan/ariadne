"""Held-out VO accuracy per condition and modality set, against the wheel+gyro prior alone.

    python scripts/eval_vo.py --ckpt runs/vo.pt --test data/test.npz
"""
import argparse, json
import numpy as np, torch
from ariadne.vo.model import AnySensorVO, VOConfig
from ariadne.vo.train import evaluate

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default="runs/vo.pt"); ap.add_argument("--test", default="data/test.npz")
a = ap.parse_args()
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
m = AnySensorVO(VOConfig(**ck["cfg"])); m.load_state_dict(ck["state_dict"])
arrs = dict(np.load(a.test))
cond = arrs["condition"]
out = []
for c in sorted(set(cond.tolist())):
    sel = {k: v[cond == c] for k, v in arrs.items()}
    pr, y = sel["prior"], sel["delta"]
    have_w, have_g = pr[:, 3] > 0.5, pr[:, 2] > 0.5
    # prior-only: wheel distance as dx, 0 lateral, gyro yaw; missing sensor -> 0
    e = np.stack([np.where(have_w, pr[:, 1], 0) - y[:, 0], -y[:, 1], np.where(have_g, pr[:, 0], 0) - y[:, 2]], 1)
    row = {"condition": str(c), "n": int(len(y)), "wheel+gyro": dict(zip(["rmse_dx_m", "rmse_dy_m", "rmse_dyaw_rad"], np.sqrt((e**2).mean(0)).round(4).tolist()))}
    for mods in [("rgb",), ("depth",), ("thermal",), ("rgb", "depth", "thermal")]:
        r = evaluate(m, sel, modalities=mods)
        row["+".join(mods)] = {k: round(v, 4) for k, v in r.items()}
    out.append(row); print(json.dumps(row), flush=True)
