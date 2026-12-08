"""Train AnySensorVO.

    python -m ariadne.vo.train --data data/train.npz --val data/val.npz --out runs/vo.pt --epochs 30

Loss = Gaussian NLL (mean + per-axis log-variance) + mirror consistency
(PointNav-VO's geometric invariance) on the left-right mirrored batch.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from .data import to_torch_batch
from .losses import gaussian_nll, mirror_consistency
from .model import AnySensorVO, VOConfig, mirror_batch

AXIS_SCALE = torch.tensor([0.1, 0.02, 0.1])  # normalise targets so the axes weigh alike


def evaluate(model, arrs, bs=256, modalities=("rgb", "depth", "thermal")) -> dict:
    model.eval()
    n = len(arrs["delta"])
    errs, nll = [], []
    with torch.no_grad():
        for i in range(0, n, bs):
            idx = np.arange(i, min(n, i + bs))
            b, y = to_torch_batch(arrs, idx, modalities)
            mean, logvar = model(b)
            mean = mean * AXIS_SCALE
            logvar = logvar + 2 * torch.log(AXIS_SCALE)
            errs.append((mean - y).numpy())
            nll.append((0.5 * (logvar + (y - mean) ** 2 * torch.exp(-logvar))).mean(1).numpy())
    e = np.concatenate(errs)
    return {
        "rmse_dx_m": float(np.sqrt((e[:, 0] ** 2).mean())),
        "rmse_dy_m": float(np.sqrt((e[:, 1] ** 2).mean())),
        "rmse_dyaw_rad": float(np.sqrt((e[:, 2] ** 2).mean())),
        "nll": float(np.concatenate(nll).mean()),
    }


def train(train_arrs, val_arrs, epochs=20, bs=128, lr=1e-3, mirror_w=0.5, seed=0, log=None) -> AnySensorVO:
    log = log or (lambda s: print(s, flush=True))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = AnySensorVO(VOConfig())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(train_arrs["delta"])
    steps = epochs * (n // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n)
        t0, tot = time.time(), 0.0
        for i in range(n // bs):
            idx = perm[i * bs:(i + 1) * bs]
            b, y = to_torch_batch(train_arrs, idx)
            yn = y / AXIS_SCALE
            mean, logvar = model(b)
            loss = gaussian_nll(mean, logvar, yn)
            if mirror_w > 0:
                mm, _ = model(mirror_batch(b))
                loss = loss + mirror_w * mirror_consistency(mean, mm)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += loss.item()
        m = evaluate(model, val_arrs)
        log(json.dumps({"epoch": ep, "loss": round(tot / max(1, n // bs), 4), "sec": round(time.time() - t0, 1), **m}))
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mirror", type=float, default=0.5)
    a = ap.parse_args()
    tr, va = dict(np.load(a.data)), dict(np.load(a.val))
    model = train(tr, va, a.epochs, a.bs, a.lr, a.mirror)
    torch.save({"state_dict": model.state_dict(), "cfg": model.cfg.__dict__}, a.out)


if __name__ == "__main__":
    main()
