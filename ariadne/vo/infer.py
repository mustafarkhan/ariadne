"""Run a trained AnySensorVO on frame pairs: the piece the ROS 2 node and the benchmark call."""

from __future__ import annotations

import numpy as np
import torch

from .model import MODALITIES, AnySensorVO, VOConfig
from .train import AXIS_SCALE


class VOEstimator:
    def __init__(self, ckpt: str, modalities=MODALITIES, cov_scale: float = 1.0, device: str = "cpu",
                 use_prior: bool = False):
        """use_prior=False (default) hides the wheel/gyro prior from the network, so its output is
        independent of the sensors the EKF already integrates in predict(). Feeding the prior and then
        fusing the result as an independent measurement counts the same gyro twice: the filter becomes
        overconfident and locks in gyro bias (seen in the v0.1 benchmark: up to 28 m return error).
        Set True only when the VO output replaces, rather than adds to, wheel/gyro propagation."""
        blob = torch.load(ckpt, map_location=device, weights_only=False)
        self.model = AnySensorVO(VOConfig(**blob["cfg"]))
        self.model.load_state_dict(blob["state_dict"])
        self.model.eval().to(device)
        self.modalities = tuple(m for m in modalities if m in MODALITIES)
        self.cov_scale = cov_scale
        self.device = device
        self.use_prior = use_prior

    @torch.no_grad()
    def step(self, prev: dict, cur: dict, prior: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """prev/cur: {'rgb': (3,H,W) [0,1], 'depth': (1,H,W) m, 'thermal': (1,H,W) [0,1]}.
        prior: [gyro_dyaw, wheel_dist, gyro_present, wheel_present]. Returns (delta (3,), cov (3,3))."""
        b = {}
        for m in self.modalities:
            if m not in prev or m not in cur:
                continue
            for s, f in (("prev", prev), ("cur", cur)):
                x = np.asarray(f[m], np.float32)
                if m == "depth":
                    x = x / 10.0
                b[f"{m}_{s}"] = torch.from_numpy(x)[None].to(self.device)
        p = np.asarray(prior, np.float32) if self.use_prior else np.zeros(4, np.float32)
        b["prior"] = torch.from_numpy(p)[None].to(self.device)
        mean, logvar = self.model(b)
        mean = (mean[0] * AXIS_SCALE).numpy()
        var = (torch.exp(logvar[0]) * AXIS_SCALE**2).numpy() * self.cov_scale
        return mean.astype(float), np.diag(var.astype(float))
